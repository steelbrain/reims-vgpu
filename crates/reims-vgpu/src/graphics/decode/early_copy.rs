//! A command buffer's upload chunks copied to the GPU while the host walks it.
//!
//! Where the GPU has memory of its own, the bytes a command buffer's `set*Bytes:` calls handed in
//! lie in `Managed` chunks, and its `UPLOADS_WRITTEN` names those it wrote
//! ([`GraphicsDecoder::uploads_written`]). The platform copies a named range into the buffer's GPU
//! copy in the first command buffer committed whose encoders name the buffer. That is the walked
//! buffer's own, so with nothing more the copy starts only once the walk is over: on an RTX 2080
//! (Linux), a WebGL frame of 30,000 indexed draws, each after 208 bytes of its own uniforms, took a
//! walk of 15.4 ms, then 6.6 ms for the copy of its 119 chunks, 7.6 MB, then 3.8 ms of drawing,
//! the GPU idle all through the walk (measured, medians, m3-max-108629).
//!
//! So at its begin, before its walk, the host commits a command buffer of its own on the same
//! queue, whose one compute encoder declares the chunks read (`useResources:count:usage:`) and
//! dispatches nothing ([`GraphicsDecoder::copy_uploads_early`]). The platform's runtime, which
//! copies the ranges a commit's encoders name with that commit, by a use as by a bind, copies them
//! there, and the buffer's own commit finds nothing left to copy. That is the runtime's rule, not
//! Metal's, whose `useResource:` is of residency alone; the Vulkan platform's test
//! `a_first_part_that_declares_the_buffers_a_command_buffer_reads_copies_them_in_on_vulkan` holds
//! it. Where the platform copied nothing at the early commit, the buffer's own commit copies the
//! ranges as before.
//!
//! **What it may overtake.** Everything: it is committed as the buffer begins, whatever the buffer
//! itself waits for, its turn on its queue, its tickets and its context's split gate among them.
//! The chunks' bytes are all written by then, and no other command buffer reads or writes them:
//! the bundle takes a chunk for one command buffer and gives it back to its pool once that has
//! completed. So the copy changes nothing another command buffer or the guest sees, whenever it
//! runs before the buffer's own work, which the queue's order holds.
//!
//! **What it gains** (measured on the RTX 2080 above, a macOS 26.7.2 guest, two boots each way in
//! turn, m3-max-109273 to m3-max-109276). At 30,000 fish the GPU started 0.7 ms after the buffer's
//! submission, not 6.6 ms, and the page went from 19.1-19.5 to 23.0-23.1 frames a second; at 20,000
//! from 28.1-28.5 to 32.5-32.7. The queue's submissions rose by one a frame there. At 500 fish no
//! buffer held enough, and the submissions a second stayed the same.
//!
//! **Which buffers.** One whose chunks hold [`EARLY_COPY_BYTES`] at least, on a GPU with memory of
//! its own: where the GPU shares the CPU's there is no copy. And only while the queue has at most
//! [`EARLY_COPY_OUT_MOST`] command buffers out, as the platform's runtime hands the driver no more
//! than a few of a queue's submissions at once: a copy behind them would start no sooner than the
//! buffer's own commit starts it.
//!
//! **What it is to the rest.** One of its queue's command buffers in flight
//! ([`QueueCounts::in_flight`]), so a queue at rest holds none, and its context's drain waits for
//! it. It isn't counted among the work a walk's parts queue behind ([`QueueCounts::out`]), as it
//! ends long before a walk worth cutting does. Its failure is the buffer's
//! ([`EarlyCopy::failing`]), whose draws would read what the copy didn't write.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use reims_vgpu_graphics::ops::RgfxUploadWritten;
use reims_vgpu_vulkan::core::num::ToU64 as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::ResourceRef;
use reims_vgpu_vulkan::core::platform::command::{
    CommandBuffer, CommandQueue, CompletedHandler, CompletedInfo, WorkNames,
};
use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder};
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsErrorText};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};
use reims_vgpu_vulkan::core::sync::Mutex;

use super::cmdbuf::{InFlight, TAKE_IN_FLIGHT_MAX};
use super::tables::QueueCounts;
use super::{Drain, GraphicsDecoder, ObjHandle, refusing};

/// The bytes a command buffer's upload chunks hold, at least, for their copy to be committed ahead
/// of its walk: the copy costs a command buffer and a submission of its own, which only a copy
/// worth starting early pays for. On an RTX 2080 (Linux; medians of three runs of the Vulkan
/// platform's ignored test `what_a_copy_of_upload_chunks_costs_on_vulkan`, m3-max-109081) that
/// command buffer took the committing thread 15 to 20 µs at this size, and the copy ended 260 to
/// 299 µs after an empty one would have: what starting it ahead can save. At 256 KiB it was 157 to
/// 198 µs, and at 64 KiB 93 to 132.
pub(super) const EARLY_COPY_BYTES: u64 = 512 * 1024;

/// The most command buffers a queue may have out, committed and not completed, for a copy to be
/// committed ahead: with it, one fewer than the submissions of a queue the platform's runtime
/// hands its driver before it holds the next until one ends.
const EARLY_COPY_OUT_MOST: usize = 1;

/// `MTLResourceUsageRead`.
const USAGE_READ: u64 = 1;

/// The copy of a command buffer's upload chunks committed ahead of its walk.
pub(super) struct EarlyCopy {
    /// The copy's error, once it completed with one.
    error: Arc<Mutex<Option<NsErrorText>>>,
}

impl EarlyCopy {
    /// `handler`, the command buffer's completion handler, handed the copy's failure as the
    /// buffer's where the copy failed. The platform runs a queue's completion handlers in its
    /// commit order, so the copy's has run.
    pub(super) fn failing(self, handler: CompletedHandler) -> CompletedHandler {
        Box::new(move |mut info: CompletedInfo| {
            if let Some(error) = self.error.lock().take() {
                info.error = Some(error);
                info.status = CommandBufferStatus::ERROR;
            }
            handler(info);
        })
    }
}

/// A copy's place in its queue's count of those out ([`QueueCounts::copies`]), which it leaves
/// when dropped.
struct CopyOut(Arc<AtomicUsize>);

impl CopyOut {
    fn new(count: &Arc<AtomicUsize>) -> CopyOut {
        count.fetch_add(1, Ordering::AcqRel);
        CopyOut(Arc::clone(count))
    }
}

impl Drop for CopyOut {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl<P: Platform> GraphicsDecoder<P> {
    /// Commits, on `queue`, the copy of a command buffer's upload chunks to the GPU, ahead of its
    /// walk (the module docs): `written` its `UPLOADS_WRITTEN` records, of which the host carried
    /// out `bytes`, `names` its work's names and `drain` its context's drain. `None` where it is
    /// not worth it, or where the platform refuses it (logged): the buffer's own commit then copies
    /// the chunks.
    pub(super) fn copy_uploads_early(
        &self,
        queue: &P::CommandQueue,
        counts: &QueueCounts,
        (written, bytes): (&[RgfxUploadWritten], u64),
        names: &Arc<WorkNames>,
        drain: Option<&Arc<Drain>>,
    ) -> Option<EarlyCopy> {
        if bytes < EARLY_COPY_BYTES || self.unified() {
            return None;
        }
        let out = counts.out.load(Ordering::Acquire) + counts.copies.load(Ordering::Acquire);
        if out > EARLY_COPY_OUT_MOST
            || counts.in_flight.load(Ordering::Acquire) >= TAKE_IN_FLIGHT_MAX
        {
            return None;
        }
        let chunks: Vec<_> = (written.iter())
            .filter(|w| w.length != 0 && self.managed_copy(w.buffer_obj_id).is_some())
            .filter_map(|w| match self.named(w.buffer_obj_id) {
                Some(ObjHandle::Buffer(buffer)) => Some(Some(ResourceRef::Buffer(buffer))),
                _ => None,
            })
            .collect();
        let error = Arc::new(Mutex::new(None));
        // Its places on the queue and its hold of the drain, let go of once it has completed, or
        // with its handler where it is never committed.
        let holds = (
            InFlight::new(&counts.in_flight, &counts.out),
            CopyOut::new(&counts.copies),
            drain.cloned(),
        );
        let found = Arc::clone(&error);
        let handler: CompletedHandler = Box::new(move |info: CompletedInfo| {
            *found.lock() = info.error;
            drop(holds);
        });
        match refusing(|| Self::commit_copy(queue, &chunks, names, handler)) {
            Ok(true) => {
                super::super::summary::managed::copied_early();
                // cbcopy: the command buffer, its chunks and their bytes, copied ahead of its walk
                reims_vgpu_vulkan::core::trace::event(
                    "cbcopy",
                    &[names.cb(), chunks.len().to_u64(), bytes],
                );
                Some(EarlyCopy { error })
            }
            Ok(false) => None,
            Err(raise) => {
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = raise;
                    "the copy of a command buffer's upload chunks ahead of its walk was not \
                     carried out, and goes with its own commit: the platform raised ({raise:?})"
                );
                None
            }
        }
    }

    /// Commits a command buffer on `queue` whose one encoder declares `chunks` read, `handler` its
    /// completion handler. False, with nothing committed, where the platform makes it no command
    /// buffer or encoder, or drops the declaration.
    fn commit_copy(
        queue: &P::CommandQueue,
        chunks: &[Option<ResourceRef<'_, P>>],
        names: &Arc<WorkNames>,
        handler: CompletedHandler,
    ) -> RaiseResult<bool> {
        let on = OnFault::Return;
        let Some(cb) = queue.command_buffer(on)? else {
            return Ok(false);
        };
        cb.holds_no_predication();
        cb.names_work(names);
        let Some(encoder) = cb.compute_encoder(on)? else {
            return Ok(false);
        };
        let declared = encoder.encode(
            on,
            ComputeCmd::UseResources {
                resources: chunks,
                usage: USAGE_READ,
            },
        );
        // Ended whatever became of the declaration, as Metal asserts on an encoder released
        // without its end.
        encoder.encode(on, ComputeCmd::EndEncoding)?.go_on();
        if !declared?.recorded() {
            return Ok(false);
        }
        cb.add_completion_seen_handler(on, handler)?;
        cb.commit(on)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_graphics::ops::{
        RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END,
        RGFX_OP_UPLOADS_WRITTEN, RgfxCommandBuffer, RgfxOpHeader,
    };
    use reims_vgpu_graphics::region::Region;
    use reims_vgpu_graphics::wire::{
        RGFX_CB_OK, RGFX_CB_PAGE_FAULT, RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CMD_COMMAND_BUFFER,
        RGFX_CMD_QUEUE_CREATE, RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CURSOR_SPAN,
        RgfxBufferOverHostMemory, RgfxMsgHeader, RgfxQueueCreate,
    };
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;
    use zerocopy::IntoBytes;

    use super::*;

    const QUEUE: u64 = 1;
    /// The first `Managed` chunk; the others follow it.
    const CHUNK: u64 = 10;
    const CHUNKS: u64 = 4;
    /// A chunk's bytes: as many chunks as there are hold [`EARLY_COPY_BYTES`].
    const LENGTH: u64 = EARLY_COPY_BYTES / CHUNKS;
    /// The selectors of a command buffer committed ahead, in order.
    const AHEAD: [&str; 4] = [
        "computeCommandEncoder",
        "useResources:count:usage:",
        "endEncoding",
        "commit",
    ];

    struct Rig {
        p: Arc<FakePlatform>,
        device: <FakePlatform as Platform>::Device,
        dec: GraphicsDecoder<FakePlatform>,
        /// Each `CB_COMPLETE`'s command buffer and status.
        done: Arc<Mutex<Vec<(u64, u32)>>>,
        /// The GPU start and end each gave.
        ran: Arc<Mutex<Vec<(u64, u64)>>>,
    }

    fn header(kind: u32, size: usize, seqno: u64) -> RgfxMsgHeader {
        RgfxMsgHeader {
            r#type: kind,
            size: size as u32,
            seqno,
        }
    }

    /// A decoder with a queue and [`CHUNKS`] `Managed` buffers of [`LENGTH`] bytes, on a GPU that
    /// shares the CPU's memory where `unified`.
    fn rig(unified: bool) -> Rig {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let size = RGFX_CONTEXT_ALLOCATIONS_OFFSET + CHUNKS * LENGTH + RGFX_CURSOR_SPAN;
        let region = Arc::new(Region::new(size as usize).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        dec.set_unified_memory(unified);
        let done = Arc::new(Mutex::new(Vec::new()));
        let ran = Arc::new(Mutex::new(Vec::new()));
        let (sink, times) = (Arc::clone(&done), Arc::clone(&ran));
        dec.set_completion_sink(Arc::new(move |record| {
            sink.lock().push((record.cb_obj_id, record.status));
            times.lock().push((record.gpu_start_ns, record.gpu_end_ns));
        }));
        let queue = RgfxQueueCreate {
            header: header(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: QUEUE,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        for n in 0..CHUNKS {
            let size = size_of::<RgfxBufferOverHostMemory>();
            let chunk = RgfxBufferOverHostMemory {
                header: header(RGFX_CMD_BUFFER_OVER_HOST_MEMORY, size, 0),
                obj_id: CHUNK + n,
                gpu_address: 0x1_0000_0000 + n * 0x10_0000,
                region_offset: RGFX_CONTEXT_ALLOCATIONS_OFFSET + n * LENGTH,
                length: LENGTH,
                options: 1 << 4,
                ..RgfxBufferOverHostMemory::default()
            };
            assert_eq!(dec.decode(&device, chunk.as_bytes()).unwrap(), Ok(()));
        }
        p.call_log().clear();
        Rig {
            p,
            device,
            dec,
            done,
            ran,
        }
    }

    impl Rig {
        /// Sends command buffer `cb`, whose every chunk holds `length` written bytes and whose
        /// one encoder is a blit's, and answers the encoders' and the commits' selectors it made.
        fn send(&mut self, cb: u64, length: u64) -> Vec<&'static str> {
            let op = |tag, body: &[u8]| {
                let header = RgfxOpHeader {
                    tag,
                    flags: 0,
                    len: (size_of::<RgfxOpHeader>() + body.len()) as u32,
                };
                [header.as_bytes(), body].concat()
            };
            let written: Vec<u8> = (0..CHUNKS)
                .map(|n| RgfxUploadWritten {
                    buffer_obj_id: CHUNK + n,
                    length,
                })
                .flat_map(|w| w.as_bytes().to_vec())
                .collect();
            let ops = [
                op(RGFX_OP_UPLOADS_WRITTEN, &written),
                op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
                op(RGFX_OP_ENCODER_END, &[]),
            ]
            .concat();
            let size = RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len();
            let message = RgfxCommandBuffer {
                header: header(RGFX_CMD_COMMAND_BUFFER, size, cb),
                queue_obj_id: QUEUE,
                cb_obj_id: cb,
                op_bytes: ops.len() as u64,
            };
            let message = [message.as_bytes(), &ops].concat();
            self.p.call_log().clear();
            assert_eq!(self.dec.decode(&self.device, &message).unwrap(), Ok(()));
            let mut sels = self.p.call_log().sels();
            sels.retain(|sel| AHEAD.contains(sel) || *sel == "blitCommandEncoder");
            sels
        }
    }

    /// A command buffer whose upload chunks hold [`EARLY_COPY_BYTES`] has a command buffer of the
    /// host's own committed before its walk, whose one encoder declares every chunk read, with
    /// every chunk's written bytes named before it; one of fewer bytes, and any on a GPU that
    /// shares the CPU's memory, is committed alone. The guest sees one completion of each.
    #[test]
    fn many_upload_bytes_are_copied_ahead_of_the_walk() {
        use reims_vgpu_vulkan::core::testkit::impls::resource::MODIFIED_ONLY;
        let alone = ["blitCommandEncoder", "endEncoding", "commit"];
        let mut r = rig(false);
        assert_eq!(r.send(100, LENGTH), [&AHEAD[..], &alone].concat());
        let sels = r.p.call_log().sels();
        let named = sels.iter().rposition(|sel| *sel == MODIFIED_ONLY);
        assert!(named < sels.iter().position(|sel| *sel == "computeCommandEncoder"));
        assert_eq!(r.p.call_log().count(MODIFIED_ONLY) as u64, CHUNKS);
        assert_eq!(r.p.world().committed().len(), 2);
        assert_eq!(r.dec.buffers_in_flight(), 2);
        assert!(r.done.lock().is_empty());
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(*r.done.lock(), [(100, RGFX_CB_OK)]);
        assert_eq!(r.dec.buffers_in_flight(), 0, "a queue at rest");

        assert_eq!(r.send(101, LENGTH - 1), alone, "too few bytes");
        let mut r = rig(true);
        assert_eq!(r.send(102, LENGTH), alone, "one memory");
    }

    /// The copy goes ahead behind one command buffer out on the queue, not behind two, a copy
    /// itself counted; and goes ahead again once they completed.
    #[test]
    fn no_copy_goes_ahead_behind_work_that_holds_it() {
        let ahead = |sels: Vec<&str>| sels.contains(&"computeCommandEncoder");
        let mut r = rig(false);
        assert!(!ahead(r.send(100, 16)));
        assert!(ahead(r.send(101, LENGTH)), "behind one");
        let first = r.p.world().committed()[0];
        let ok = CommandBufferStatus::COMPLETED;
        assert!((r.p.world()).complete(first, ok, None, CompleteOn::Caller));
        assert_eq!(r.p.world().committed().len(), 2);
        assert!(!ahead(r.send(102, LENGTH)), "behind one and its copy");
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(ahead(r.send(103, LENGTH)));
        let last = r.p.world().committed()[1];
        assert!((r.p.world()).complete(last, ok, None, CompleteOn::Caller));
        assert!(ahead(r.send(104, LENGTH)), "behind a copy alone");
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(r.dec.buffers_in_flight(), 0);
    }

    /// A copy that fails fails its command buffer, whose draws would read what it didn't write.
    #[test]
    fn a_copy_that_fails_fails_its_command_buffer() {
        let mut r = rig(false);
        r.send(100, LENGTH);
        let copy = r.p.world().committed()[0];
        let error = NsErrorText {
            domain: "MTLCommandBufferErrorDomain".to_owned(),
            code: 3,
            description: "Page Fault".to_owned(),
        };
        let failed = CommandBufferStatus::ERROR;
        assert!((r.p.world()).complete(copy, failed, Some(error), CompleteOn::Caller));
        assert!(r.done.lock().is_empty(), "the buffer has still to complete");
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(*r.done.lock(), [(100, RGFX_CB_PAGE_FAULT)]);
    }

    /// The guest's record holds its own command buffer's GPU times, with nothing of the copy's,
    /// and comes once, at that buffer's completion.
    #[test]
    fn the_guest_s_gpu_times_hold_nothing_of_the_copy() {
        let mut r = rig(false);
        r.send(100, LENGTH);
        let out = r.p.world().committed();
        assert_eq!(out.len(), 2);
        assert!(r.p.world().set_gpu_times(out[0], 10, 20));
        assert!(r.p.world().set_gpu_times(out[1], 25, 40));
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(*r.done.lock(), [(100, RGFX_CB_OK)]);
        assert_eq!(*r.ran.lock(), [(25, 40)]);
    }

    /// Where the platform refuses the copy its command buffer, its encoder, its declaration or its
    /// commit, nothing is lost: the guest's command buffer is committed alone, as with no copy, and
    /// completes with no error.
    #[test]
    fn a_copy_the_platform_refuses_leaves_the_command_buffer_as_it_was() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let raise = || Step::raise("NSInternalInconsistencyException", "scripted");
        let refuse: [(&str, u64, Step); 6] = [
            ("commandBuffer", 1, Step::Nil),
            ("commandBuffer", 1, raise()),
            ("computeCommandEncoder", 0, Step::Nil),
            ("computeCommandEncoder", 0, raise()),
            ("useResources:count:usage:", 0, raise()),
            ("commit", 0, raise()),
        ];
        for (sel, skip, step) in refuse {
            let mut r = rig(false);
            r.p.script().after(sel, skip, step);
            r.send(100, LENGTH);
            assert_eq!(r.p.world().committed().len(), 1, "{sel}");
            r.p.world().complete_all(CompleteOn::Caller);
            assert_eq!(*r.done.lock(), [(100, RGFX_CB_OK)], "{sel}");
            assert_eq!(r.dec.buffers_in_flight(), 0, "{sel}");
            assert!(r.send(101, LENGTH).contains(&"computeCommandEncoder"));
        }
    }
}
