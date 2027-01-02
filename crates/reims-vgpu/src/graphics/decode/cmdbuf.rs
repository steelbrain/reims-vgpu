//! The command-buffer decoder: it carries out one
//! [`RGFX_CMD_COMMAND_BUFFER`](reims_vgpu_graphics::wire::RGFX_CMD_COMMAND_BUFFER)
//! message (docs/graphics-kext/design.md, "Stage 3 wire protocol"). It resolves
//! the queue the buffer runs on, opens a `P::CommandBuffer`, walks the op stream
//! that follows the message, and at the end registers the completion path and
//! commits.
//!
//! **The op walk.** Each op is an [`RgfxOpHeader`] then its body. The walk reads
//! the header, checks its `len` (at least a header, a multiple of 8, and within
//! the remaining bytes), and dispatches by the op's group ([`op_group`]): the
//! framing group (encoder begin/end, and the buffer's event signals and waits) it
//! handles here; the render, compute and blit groups it hands to [`super::render`],
//! [`super::compute`] and [`super::blit`], one encoder held open at a time.
//!
//! **Events.** `SIGNAL_EVENT` and `WAIT_EVENT` come between encoders, as Metal's
//! `encodeSignalEvent:value:` and `encodeWaitForEvent:value:` do, and name an event
//! or a shared event. The value a buffer signals a shared event to goes to the guest
//! ([`RgfxEventSignalled`]) as the host's event
//! reaches it, where the buffer runs more work after the signal, else once the buffer
//! finishes, and always ahead of its completion record ([`Signals`]); a buffer that
//! waits is named in the log where its wait stands ([`open_wait::owed`]): Metal waits without end
//! for a value nothing reaches (measured on the M3 Max: the buffer stays `Committed`, never
//! `Scheduled`, until a CPU set reaches the value), and so does the host.
//!
//! **Submission.** A buffer committed by `commitAndWaitUntilSubmitted` asks for its `CB_SUBMITTED`
//! (`SUBMITTED`), at which that call returns in the guest. Metal's returns once the buffer is
//! submitted (measured on the 5300M, the 630 and the M3: about 0.3 ms behind a 100 ms buffer, the
//! buffer then `Committed` or `Scheduled` by a race, and at the signal for a buffer that waits on
//! an event or is behind one on its queue; docs/graphics-kext/dgpu-oracle.md, Q7). The host posts
//! it as soon as it takes a buffer with no outstanding event wait, no deferred copy of a device
//! cache to follow and no earlier buffer on its queue still held at such a wait
//! ([`Held`]), before it walks the buffer's ops ([`Take`]) and before the fills of device caches
//! its begin makes at once; a GPU wait for a buffer of another queue ([`super::surface_order`])
//! holds back neither its `CB_SUBMITTED` nor its `CB_SCHEDULED`, which then goes at its commit
//! ([`Line`]), as a Mac's order of IOSurface accesses holds back no record (Q16), and nor does a
//! fill made at once, which waits for nothing of the guest's to come (a new surface's first fill,
//! at its first use, takes milliseconds: WindowServer's capture of a window list for Dock waited
//! about 4 ms in `commitAndWaitUntilSubmitted` for one on the 780M host, 11-08). Its ticket in the
//! commit order is issued first ([`super::sequencer`]), so every command buffer its process sends
//! after it, on any queue, is committed after the buffer's commit, and the platform orders the
//! process's later work after it as it orders by commit; another process's buffers wait for no
//! ticket of its, as they name none of its tracked resources. A buffer whose walk then faults has
//! its failure at its completion, as Metal reports a command buffer's errors. Any other buffer gets
//! it at its scheduling, once the waits are satisfied: Metal orders a tracked resource across
//! queues behind what it has submitted, not behind a buffer its queue holds (measured on the M3
//! through the decoder, a later commit on another queue ran first), and a deferred copy of a device
//! cache waits for buffers begun before it, which may wait so. Either way it goes once, ahead of
//! the buffer's `CB_SCHEDULED` and `CB_COMPLETE` ([`Submitted`]).
//!
//! One compile is not waited for so: the runtime makes some states' Vulkan pipelines at a draw,
//! which the buffer's take does not know of (a texture bound in a 4:2:2 format, a viewport's depth
//! range past 0 to 1, a depth clip or fill mode the driver has no dynamic state for). A surface
//! handed over then waits on the GPU for that compile, seconds at most and once for a state while
//! the driver's cache holds it: to know it sooner would take each draw's bindings at the take.
//!
//! A buffer that uses an IOSurface (it holds a `SURFACE_ORDER`) and waits for a pipeline's compile
//! ([`super::super::compile`]), its own or that of a buffer before it on its queue
//! ([`super::tables::QueueCounts::compiles`]), waits as one does for an event: it gets both
//! records at its scheduling. Answered at its take, its process would hand the surface over, its
//! drawable's present among the ways, while the compile runs, and WindowServer's next frame,
//! which waits on the GPU for the surface's writer, would keep every app off the display until
//! the compile ends, minutes in a compile helper. On a Mac the pipeline's create returns once it
//! is compiled, so the surface is handed over after it. A render pipeline whose equal lives is no
//! such compile, though its store is still to come ([`super::super::compile`], "An equal create"):
//! nothing is compiled for it, and its buffer is answered at its take, where an OpenGL game's
//! frame, which names a state created anew for each copy of what it drew, else waits out the walk
//! of each copy's buffer. A buffer with a dispatch whose pipeline is not made yet
//! ([`super::prepass`], "Before the buffer is answered"), which a Mac makes at the state's create
//! too, waits so as well, and so does one behind such a buffer on its queue, as an app's that
//! computes an image in one buffer and draws it into its drawable in the next. Its process waits
//! for nothing of its own by it: both waits end by the host's compile alone, which needs no later
//! message of the guest's, and a buffer that waits for an event the process has yet to signal got
//! its records at its scheduling already. A buffer that follows an upload of its process's holds a
//! `SURFACE_ORDER` too, with no IOSurface used, and waits so as well: the op does not tell the two
//! apart. The process that draws the display is left out: its own frame waits either way, and its
//! thread goes on to the next.
//!
//! A wait for a shared event whose value has already reached the requested value holds up
//! neither record. Measured by the author of the change that made it so, on an Apple M4 Pro under
//! macOS 27.2.1 (docs/graphics-kext/dgpu-oracle.md, Q55), a blit waiting for 3 then 4
//! on a shared event at 4 returned from `commitAndWaitUntilSubmitted` in 0.06 ms (median
//! of 12), against 0.07 ms for a blit with no wait. Waiting for 3 then 5, it returned after
//! the CPU signalled 5 (58.5 ms median). A later blit on the same queue waited for that
//! signal too. The value only rises. The walk still encodes every wait.
//!
//! **An answer on the doorbell's thread.** A buffer that gets its `CB_SUBMITTED` at its take may
//! get it on the thread of the guest's doorbell write instead, before its queue's service thread
//! takes it off its ring (`reims_vgpu_graphics`'s `Device::mmio_write_taking`), where nothing need be
//! waited for or allocated there ([`Decoders::answer_at_doorbell`]): it waits for no copy of a
//! device cache it uses, and every lock the answer takes is tried. One whose begin fills a cache
//! is answered at its take, before the fill: a doorbell cannot know the fill will be made at once,
//! as another queue's begin before the take may count a use of the cache, which defers it. Its turn in its queue's lane
//! and its ticket in the commit order are taken there, in the order its begin would take them,
//! and kept on its queue with its mark in that order ([`Answered`]), then its `CB_SUBMITTED` is
//! posted. Its begin, on the service thread, takes them in place of its own
//! ([`GraphicsDecoder::begin_taken`]), makes its command buffer and hands its walk and commit to
//! the lane as it does any buffer's, and posts no second `CB_SUBMITTED`; so its commit, and every
//! commit it orders, comes where it would had the answer been posted at its begin. Buffers that do
//! not ask may lie ahead of it on the ring, still to be taken (macOS's OpenGL commits a compute
//! buffer that rewrites a draw's indices just ahead of the one that draws, and waits for the second
//! alone): each takes its turn and its ticket there first, in ring order, where none need wait for
//! anything at its take either, and its begin takes them the same way. A buffer no doorbell
//! answered gets its place the same way on the service thread as it takes it, and its
//! `CB_SUBMITTED` where it asks, before the rest of its begin ([`Decoders::place_at_take`]), so a
//! doorbell may answer the buffer behind it meanwhile. One never begun
//! (its queue gone, the device reset) lets them go with its queue's entry. A queue's command
//! buffers made and not completed are counted ([`InFlight`]), and one is answered there only while
//! its queue holds fewer than [`TAKE_IN_FLIGHT_MAX`], so the platform's `commandBuffer`, which
//! waits while a queue holds its count, more than that for every guest's queue, does not wait at
//! its begin.
//!
//! **A queue ahead of the GPU.** A begin never waits for the GPU to complete its own queue's
//! buffers, however many are committed and however old the oldest. The guest's queue holds its
//! `maxCommandBufferCount`, 64 by default, and past it the guest's `commandBuffer` waits, as Metal's
//! does (docs/graphics-kext/design.md, "Command buffers in flight"). A wait here would hold the
//! queue's service thread, and with it:
//! - the buffers behind it on the ring, whose walks would start only as the GPU runs out of work;
//! - the buffers of other queues that wait for its begin, WindowServer's next frame among them
//!   ([`super::commit_order`], [`super::surface_order`]);
//! - at worst its own end: the buffers committed may wait for an event that one of those signals.
//!
//! Nor is [`QueueCounts::out`] a count of the guest's buffers, as each part of one that is cut has a
//! place in it. A queue is bounded by the guest's count, by the runtime, which keeps at most three
//! of its submissions on the GPU, and by the limits of the memory the device holds
//! (docs/accuracy-ledger.md). A long walk is paced, on its lane ([`super::split`], "How far ahead
//! of the GPU").
//!
//! **Scheduling.** A buffer that gets its `CB_SUBMITTED` at its take (it asks for one and waits
//! for nothing) gets its `CB_SCHEDULED` there too, right after it, where no buffer begun before it
//! on its queue owes its own ([`Line::owes`]), so a queue's records keep their order; one answered
//! on a doorbell's thread gets it there where the same holds, and it then needs no submission
//! handler unless it holds something. A buffer that does not ask keeps its `CB_SCHEDULED` to its
//! scheduling: posted at its take, it would need its ticket in the commit order there, as a
//! `CB_SUBMITTED` there does, and a walk held on one of a process's queues would then hold up the
//! process's other queues' commits ([`Begun::scheduled_at_take`]). A thread that waits for it to
//! be scheduled asks for it (`SCHEDULED_ASK`), and where neither it nor a buffer before it on its
//! queue that owes its record waits for an event or a deferred copy, the ask posts the records of
//! those before it and then its own, each one's ticket issued first ([`Line::ask`]): then a held
//! walk holds up the process's other queues' later commits, as after a `CB_SUBMITTED`, only once a
//! thread waits for it or for a buffer behind it. Metal makes such a buffer `Scheduled` within a fraction of a millisecond of its
//! commit, whatever its queue runs on the GPU before it: on the M3 Max (macOS 27) the scheduled
//! handler of a buffer on an idle queue runs about 10 us after `commitAndWaitUntilSubmitted`
//! returns, and behind a 120 ms buffer `waitUntilScheduled` returns in 0.1 ms; commit to the
//! scheduled handler was 0.20 ms on the AMD 5300M and 0.05 ms on Apple's paravirtualized device
//! (11-03). Waiting for the platform's submission put it at 0.39 ms on the RTX 5080
//! host (car 12, `submit_probe`), 0.26 ms of it from the take (11-03). Any other buffer gets it at
//! its commit, behind an order on the GPU ([`Line`]), or at its scheduling.
//!
//! **At the platform's scheduling, not its submission.** The runtime can also run a handler as a
//! buffer is submitted, on its submit thread (`add_submitted_handler`), about 13,600 instructions
//! and one context switch cheaper a buffer (counted by metal2vulkan on a Radeon 780M). At 1,000
//! buffers a second that is well under 1% of a core, and the records stay where they are, as the
//! two points differ. The runtime runs a scheduled handler even while it holds the buffer back
//! because its queue has no room; it submits that buffer only once an earlier one completes.
//! - A buffer that waits for an event or a compile, and one behind it, would let its queue go, and
//!   post the `CB_SUBMITTED` its process waits for, up to a completion late. The stand-in of one
//!   that waits holds its queue too.
//! - One with a scheduled handler or waiter (`SCHEDULED_WANTED`, a present's handler among them)
//!   would run it as late.
//! - Any other could post there, but an app that reads its status would find it `Committed` for
//!   longer, and a queue's records, posted from two threads, would need an order between them.
//!
//! The runtime also drops a submitted handler unrun where the buffer ends before its submission.
//!
//! **Two kinds of failure.** A message or op that will not parse structurally — a
//! short message, a bad `len`, an op body too short for a header — is a protocol
//! error, reported as a [`DecodeError`] and the work abandoned. A structurally
//! valid stream the host cannot honour — an unknown op, an op with no matching
//! open encoder, a reference to an object the host does not hold — faults the exec
//! ([`op_fault`], [`bad_reference`](super)), since the stream is already running on
//! the GPU's queue; the ring loop's handler turns the fault into a command-buffer
//! error. Either way the buffer is stood in for on its queue by its event ops alone
//! ([`GraphicsDecoder::stand_in_for_failed`]), whose completion posts the buffer's
//! failure in the queue's order, with the shared event values it signals ahead of it.

use std::collections::VecDeque;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::DOORBELL_BUFFERS;
use reims_vgpu_graphics::open_wait::{self, OpenWait};
use reims_vgpu_graphics::ops::blit::{
    RGFX_BLIT_RESOURCE_TEXTURE, RGFX_OP_BLIT_COPY_INDIRECT_COMMAND_BUFFER,
    RGFX_OP_BLIT_OPTIMIZE_INDIRECT_COMMAND_BUFFER, RGFX_OP_BLIT_RESET_COMMANDS_IN_BUFFER,
    RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE, RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE, RGFX_OP_BLIT_UPDATE_FENCE,
    RGFX_OP_BLIT_WAIT_FOR_FENCE, RgfxBlitOpSynchronizeResource, RgfxBlitOpSynchronizeTexture,
};
use reims_vgpu_graphics::ops::compute::{
    RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RGFX_OP_COMPUTE_UPDATE_FENCE,
    RGFX_OP_COMPUTE_WAIT_FOR_FENCE,
};
use reims_vgpu_graphics::ops::render::{
    RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES, RGFX_OP_RENDER_DRAW_PRIMITIVES,
    RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER, RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
    RGFX_OP_RENDER_SET_FRAGMENT_BUFFER, RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET,
    RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES, RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
    RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, RGFX_OP_RENDER_SET_SCISSOR_RECT,
    RGFX_OP_RENDER_SET_VERTEX_BUFFER, RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET,
    RGFX_OP_RENDER_SET_VIEWPORT, RGFX_OP_RENDER_UPDATE_FENCE, RGFX_OP_RENDER_USE_RESOURCES,
    RGFX_OP_RENDER_USE_RESOURCES_STAGES, RGFX_OP_RENDER_WAIT_FOR_FENCE, RgfxOpBindRange,
    RgfxOpDrawIndexedPrimitives, RgfxOpDrawPrimitives, RgfxOpScissorRect, RgfxOpSetBuffer,
    RgfxOpSetBufferOffset, RgfxOpSetPipelineState, RgfxOpSetTexture, RgfxOpViewport,
    RgfxSamplerBinding,
};
use reims_vgpu_graphics::ops::{
    RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_COMPUTE_PASS_FLAG_DISPATCH_TYPE, RGFX_OP_BODY_OFFSET,
    RGFX_OP_COMMIT_ORDER, RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_BEGIN_COMPUTE,
    RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_BEGIN_VIDEO, RGFX_OP_ENCODER_END,
    RGFX_OP_GROUP_BLIT, RGFX_OP_GROUP_COMPUTE, RGFX_OP_GROUP_FRAMING, RGFX_OP_GROUP_RENDER,
    RGFX_OP_GROUP_VIDEO, RGFX_OP_GUEST_TIMES, RGFX_OP_PIECES_BEFORE, RGFX_OP_QUEUE_BARRIER,
    RGFX_OP_SCHEDULED_WANTED, RGFX_OP_SIGNAL_EVENT, RGFX_OP_SUBMITTED, RGFX_OP_SURFACE_ORDER,
    RGFX_OP_SURFACE_USE, RGFX_OP_UPLOADS_WRITTEN, RGFX_OP_WAIT_EVENT,
    RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT, RGFX_PASS_FLAG_OPENGL_MODE,
    RGFX_PASS_FLAG_RATE_MAP, RGFX_PASS_FLAG_RT_ARRAY_LENGTH, RGFX_PASS_FLAG_RT_SIZE,
    RGFX_PASS_FLAG_SAMPLE_POSITIONS, RGFX_PASS_FLAG_VISIBILITY_RESULT,
    RGFX_PASS_MAX_SAMPLE_POSITIONS, RGFX_RENDER_PASS_COLOR_OFFSET, RgfxCommandBuffer,
    RgfxComputePassDesc, RgfxOpEvent, RgfxOpHeader, RgfxOpQueueBarrier, RgfxOpSurfaceUse,
    RgfxOpVideoPass, RgfxRenderPassColorAttachment, RgfxRenderPassDesc, RgfxRenderPassRateMap,
    RgfxRenderPassSamplePositions, RgfxRenderPassVisibility, RgfxSurfaceOrderWait,
    RgfxUploadWritten, ends_in_ask, op_group,
};
use reims_vgpu_graphics::trip;
use reims_vgpu_graphics::wire::{
    RGFX_EVT_CB_SCHEDULED, RGFX_EVT_CB_SUBMITTED, RGFX_EVT_EVENT_SIGNALLED, RgfxCbScheduled,
    RgfxCbSubmitted, RgfxEventSignalled, RgfxMsgHeader,
};
use reims_vgpu_vulkan::core::num::ToU64 as _;
use reims_vgpu_vulkan::core::platform::Encoded;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder};
use reims_vgpu_vulkan::core::platform::caps::{DeviceCaps, SAMPLE_COUNTS};
use reims_vgpu_vulkan::core::platform::command::{
    CommandBuffer, CommandQueue, CompletedHandler, CompletedInfo, PassMoved, PassWhole,
    ScheduledHandler, WorkNames,
};
use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder};
use reims_vgpu_vulkan::core::platform::device::GpuDevice;
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent as _};
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, MonoTime};
use reims_vgpu_vulkan::core::platform::render::{
    RenderCmd, RenderEncoder, RunCmd, VertexDraw, Vertices,
};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::{ClearColor, MtlSamplePosition};
use reims_vgpu_vulkan::core::platform::values::{
    AttachmentDesc, COLOR_ATTACHMENTS, ComputePassDesc, RenderPassDesc, ResolveDesc,
};
use reims_vgpu_vulkan::core::raise::{Raise, RaiseId, RaiseResult};
use reims_vgpu_vulkan::core::sync::Mutex;
use zerocopy::{FromBytes, IntoBytes};

use super::super::completion::{
    cb_complete, cb_failed, cb_out_of_memory, cb_refused_named, cb_unlanded, cb_untold,
};
use super::super::standstill::{Committed, Standstill};
use super::super::{present, rt_now};
use super::commit_order::Until;
use super::completions::{CompletionTurn, Completions};
use super::early::{Early, Recording};
use super::early_copy::EarlyCopy;
use super::helpers::{Hand, Slots, WalkGuard};
use super::lane::{Lane, Turn};
use super::own_copy::Place;
use super::prepass::{Ahead, state_named, states_named};
use super::sequencer::Ticket;
use super::shares::FanOut;
use super::split::{PACE_WAIT_MOST, Part, Parts, Progress, QueueRate, SplitHold, Work};
use super::surface_cache::shapes::ShapeRef;
use super::surface_cache::{FENCE_REFUSED, Failure, Reach, SyncLanding, SyncsBefore, Uses};
use super::surface_order::{AheadEntry, Marks, Signalled};
use super::tables::{FOUND_A_HOLD, QueueCounts};
use super::{
    DecodeError, Decoders, Drain, FinishedSink, GraphicsDecoder, ObjHandle, ScheduledSink,
    SignalSink, SubmittedSink, Then, blit, compute, context_of, op_fault, read, refused, refusing,
    render, video,
};

/// How many names of its op stream that its view has not found yet a command buffer's walk finds
/// at its start ([`GraphicsDecoder::find_named`]): every object of a few dozen dispatches or draws,
/// and no more of a longer buffer's, whose walk finds the rest as it reaches them.
const NAMES_AT_ONCE: usize = 128;

/// How many names of its op stream, found already or not, a command buffer's walk reads at its
/// start at most ([`GraphicsDecoder::find_named`]): a render pass names its pipeline and buffers
/// again at each draw, and the read of a long one stops here.
const NAMES_READ: usize = 1024;

/// How many of the last names it read, each once, [`GraphicsDecoder::find_named`] keeps so as not
/// to look at one again: a draw names the pipeline and buffers the draw before it named.
const NAMES_RECENT: usize = 8;

/// `MTLRenderStageFragment`: a render encoder's update of the writers' fence covers its fragment
/// stage and every stage before it, its render targets' writes among them.
const RENDER_STAGE_FRAGMENT: u64 = 0x2;

/// Runs `end`, which posts a command buffer's end to the guest, once its synchronizes' staged
/// copies, `synced`, have landed, as its end with no error where `completed` says, and those that
/// were being landed as it completed, `before`: here where there are none.
fn posted_behind(
    synced: Option<SyncLanding>,
    completed: bool,
    before: SyncsBefore,
    end: impl FnOnce() + Send + 'static,
) {
    let after_sync = move || {
        if before.is_empty() {
            end();
        } else {
            before.then(Box::new(end));
        }
    };
    match synced {
        Some(synced) => synced.then(completed, Box::new(after_sync)),
        None => after_sync(),
    }
}

/// What a command buffer's op stream does with events: the shared events it signals, whose values
/// go to the guest as the GPU reaches them or once it finishes ([`Signals`]), the events it
/// waits for, and the decodes of its video encoders, whose sessions' events it waits for too.
#[derive(Default)]
pub(super) struct EventOps {
    /// Each (shared event, value) the buffer signals, in stream order.
    signals: Finisher,
    /// Each (event, value) the buffer waits for, in stream order.
    waits: Vec<(u64, u64)>,
    /// Whether each of its decodes' pictures landed: the buffer completes failed where one did
    /// not ([`video::Landed`]).
    landings: Vec<Arc<video::Landed>>,
    /// Its decodes whose pictures land by the host's own work, kept in its queue's marks from its
    /// walk until their sessions signal them ([`super::surface_order::Marks::landing`]).
    decodes: Vec<Arc<dyn super::surface_order::Landing>>,
    /// What lands its synchronizes' staged copies into surfaces' pages before its completion is
    /// posted ([`GraphicsDecoder::synchronize_surface`]).
    synced: Vec<SyncLanding>,
}

impl EventOps {
    /// These, whose synchronizes' staged copies, where there are some, begin to land as `cb`, the
    /// command buffer that holds them or its last part, completes, or before the handlers of one
    /// of another queue that completed behind it
    /// ([`super::surface_cache::SyncsLanding`]).
    fn owed_by<P: Platform>(mut self, cb: &P::CommandBuffer) -> EventOps {
        self.synced = Vec::from_iter(SyncLanding::join(self.synced));
        if let [synced] = &self.synced[..] {
            let synced = synced.clone();
            cb.owes(Box::new(move || synced.begin(true)));
        }
        self
    }
}

/// A buffer's [`Signals`], made at its first signal of a shared event and held for its completion
/// handler, which posts what is left of them ([`Signals::finish`]). Dropped without the handler
/// having run (a walk that faulted, which a stand-in replaces; a buffer never committed), it lets
/// their sink go, posting nothing more, so a notification that comes later posts nothing for the
/// buffer, and one never reached holds no ring.
#[derive(Default)]
struct Finisher(Option<Arc<Signals>>);

impl Finisher {
    /// The buffer's signals, made at the first, their values going to `sink`, and to the other
    /// holders of the events' names through `fan_out`.
    fn signals(&mut self, sink: Option<&SignalSink>, fan_out: &Arc<dyn FanOut>) -> &Arc<Signals> {
        self.0.get_or_insert_with(|| {
            Arc::new(Signals(Mutex::new(Posting {
                sink: sink.cloned(),
                fan_out: Arc::clone(fan_out),
                signals: Vec::new(),
            })))
        })
    }

    /// The buffer finished: what no notification posted goes now.
    fn finish(&self) {
        if let Some(signals) = &self.0 {
            signals.finish();
        }
    }
}

impl Drop for Finisher {
    fn drop(&mut self) {
        if let Some(signals) = &self.0 {
            signals.0.lock().sink = None;
        }
    }
}

/// The values a command buffer signals its shared events to, each posted to the guest once
/// ([`RgfxEventSignalled`]). A signal the buffer runs more work after (an encoder, or a wait for
/// an event: [`work_after`]) is posted by the platform's notification as the host's event reaches
/// its value
/// ([`notify_listener`](reims_vgpu_vulkan::core::platform::event::SharedEvent::notify_listener)): where
/// the GPU gets to it in the buffer, as Metal's value and listeners move there (measured:
/// docs/graphics-kext/dgpu-oracle.md, Q18). So a guest thread that waits on the CPU for it before
/// it sets a value the buffer waits for later is released, where a post at the buffer's end would
/// never come. The buffer's completion handler posts every one not yet posted, a signal at the
/// buffer's end among them, ahead of its completion and whatever its outcome, then lets the sink
/// go: a notification that comes later posts nothing. A value already reached when its
/// notification is asked for goes at once: the event is at it, whatever raised it. A signal of a
/// shared event whose create the host refused goes with the completion wherever it lies
/// ([`GraphicsDecoder::note_refused_signal`]). Each post goes to the other processes that hold
/// the event's name too, as it is posted ([`super::shares`]): whether the event has a name is
/// read then, so a buffer walked before the name was given posts its later values to them.
struct Signals(Mutex<Posting>);

/// [`Signals`]' state.
struct Posting {
    /// Where the values go: none without a sink, and none once the completion handler posted.
    sink: Option<SignalSink>,
    /// Where they go besides: the other holders of an event's name.
    fan_out: Arc<dyn FanOut>,
    /// Each (shared event, value), in stream order, and whether it is posted.
    signals: Vec<(u64, u64, bool)>,
}

impl Signals {
    /// Notes the signal of shared event `obj_id` to `value`: its place in the stream's signals.
    fn push(&self, obj_id: u64, value: u64) -> usize {
        let mut posting = self.0.lock();
        posting.signals.push((obj_id, value, false));
        posting.signals.len() - 1
    }

    /// Whether the values go anywhere, so a notification is worth asking for.
    fn posts(&self) -> bool {
        self.0.lock().sink.is_some()
    }

    /// The signal at `at` was reached: posts it, unless it is posted already or the buffer's
    /// completion handler has run.
    fn reached(&self, at: usize) {
        let mut posting = self.0.lock();
        let Posting {
            sink,
            fan_out,
            signals,
        } = &mut *posting;
        if let (Some(sink), Some((obj_id, value, posted))) = (sink.as_ref(), signals.get_mut(at))
            && !*posted
        {
            *posted = true;
            sink(
                event_signalled(*obj_id, *value),
                fanned(fan_out, *obj_id, *value),
            );
        }
    }

    /// The buffer finished: posts each signal not yet posted, in stream order, and lets the sink
    /// go.
    fn finish(&self) {
        let mut posting = self.0.lock();
        let Some(sink) = posting.sink.take() else {
            return;
        };
        let Posting {
            fan_out, signals, ..
        } = &mut *posting;
        for (obj_id, value, posted) in signals {
            if !*posted {
                *posted = true;
                sink(
                    event_signalled(*obj_id, *value),
                    fanned(fan_out, *obj_id, *value),
                );
            }
        }
    }
}

/// What follows the post of shared event `obj_id`'s `value` to its own holder: its post to the
/// other holders of the event's name through `fan_out`, once the guest's ring holds the holder's
/// own, so no other process has a value before the process that signalled it.
fn fanned(fan_out: &Arc<dyn FanOut>, obj_id: u64, value: u64) -> super::Then {
    let fan_out = Arc::clone(fan_out);
    Box::new(move || fan_out.reached(obj_id, value))
}

/// A command buffer's `CB_SUBMITTED`, posted once: by the first of the answer on a doorbell's
/// thread ([`Answered`]) or the host's take of it (for a buffer that waits for nothing), the
/// buffer's submission handler and its completion handler, each of which posts it ahead of its
/// own record, so it comes before them on the ring.
pub(crate) struct Submitted {
    sink: SubmittedSink,
    record: RgfxCbSubmitted,
    /// Whether it is posted, held across the post.
    posted: Mutex<bool>,
}

impl Submitted {
    /// Posts the record unless it is posted already.
    pub(crate) fn post(&self) {
        let mut posted = self.posted.lock();
        if !*posted {
            (self.sink)(self.record);
            *posted = true;
        }
    }
}

/// What a command buffer's completion handler posts and lets go where its submission handler has
/// not ([`submission_handler`]): its `CB_SUBMITTED`, its hold of its queue and its `CB_SCHEDULED`.
type Unposted = (
    Option<Arc<Submitted>>,
    Option<Arc<Held>>,
    Option<Arc<Scheduled>>,
);

/// A command buffer's `CB_SCHEDULED`, posted once: by the first of the answer on a doorbell's
/// thread or the host's take of it, for a buffer that gets its `CB_SUBMITTED` there and has none
/// before it on its queue that owes its own ([`Begun::post_at_take`]); its commit, behind an order on the GPU
/// ([`Line`]); its submission handler; or, for a buffer the platform failed before it took its
/// work, which runs no submission handler, its completion handler ahead of its completion, so each
/// buffer's comes before its `CB_COMPLETE`.
struct Scheduled {
    sink: ScheduledSink,
    record: RgfxCbScheduled,
    /// Whether it is posted, held across the post.
    posted: Mutex<bool>,
    /// Its queue's count of the begun buffers that owe their record ([`Line::owes`]), which it
    /// leaves once it is posted, or as it goes unposted; `None` where it was posted already as it
    /// was made.
    owed: Option<Arc<AtomicUsize>>,
}

impl Scheduled {
    /// Posts the record unless it is posted already, then leaves its queue's count of owed
    /// records: a buffer that finds none owed after it finds its record on the ring before its
    /// own.
    fn post(&self) {
        let mut posted = self.posted.lock();
        if !*posted {
            (self.sink)(self.record);
            *posted = true;
            if let Some(owed) = &self.owed {
                owed.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }

    /// Whether the record is posted.
    fn is_posted(&self) -> bool {
        *self.posted.lock()
    }
}

impl Drop for Scheduled {
    /// A record never posted (its buffer never committed, or failed before it was taken, its
    /// `CB_COMPLETE` standing for both) is owed no more.
    fn drop(&mut self) {
        if !*self.posted.get_mut()
            && let Some(owed) = &self.owed
        {
            owed.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// A committed command buffer's records in its queue's [`Line`]: its `CB_SUBMITTED`, where it asks
/// for one, and its `CB_SCHEDULED`.
type Records = (Option<Arc<Submitted>>, Arc<Scheduled>);

/// A queue's committed command buffers whose `CB_SCHEDULED` the host may post at their commit,
/// ahead of the platform's submission, and how many of them wait on the GPU for a buffer of another
/// queue ([`super::surface_order`]).
///
/// That wait is an order on the GPU, as a Mac's order of IOSurface accesses across queues and
/// processes is, and a Mac holds back no record for it: a buffer the GPU runs after another
/// process's or queue's 210 ms pass over the same surface returns from
/// `commitAndWaitUntilSubmitted` in 0.05 to 0.81 ms and is scheduled by 0.83 ms on the 5300M (0.57
/// to 4.65 ms on the 630; 0.04 to 0.14 ms on the M3, 1.7 to 4.7 ms in a run's first round), and
/// completes after the pass (docs/graphics-kext/dgpu-oracle.md, Q16). The platform may still hold
/// the buffer until the buffer it waits for finishes (the Vulkan platform holds a wait on a shared
/// event on the host until its value is reached), and the buffers behind it on its queue with it.
/// So such a buffer gets its `CB_SUBMITTED` at its take, as one that waits for nothing does, and
/// its `CB_SCHEDULED` there too where it gets that, else at its commit; so does every buffer of
/// its queue committed while one of them is not yet taken by the platform. A buffer that waits for
/// an event, or follows a deferred copy of a device cache, or is behind one on its queue, keeps
/// its records at its scheduling ([`Held`]).
///
/// The records of a queue go in its commit order: a buffer whose records go at its commit first
/// posts those of every buffer committed before it on its queue not yet posted, whose order on the
/// queue is fixed and none of which waits for anything by then ([`Line::post_through`]).
///
/// A buffer that asks for its `CB_SUBMITTED` and waits for nothing, and finds no buffer begun
/// before it on its queue that owes its `CB_SCHEDULED` ([`Self::owes`]), gets its records at its
/// take, or at its doorbell, whatever its queue's order on the GPU ([`Begun::post_at_take`]).
#[derive(Default)]
pub(crate) struct Line {
    /// The committed buffers' records not seen posted, oldest first.
    line: Mutex<VecDeque<Records>>,
    /// The begun buffers that owe their `CB_SCHEDULED`, which a waiting thread's ask may post
    /// ([`Self::ask`]), oldest first, each until its record is posted, or it ends uncommitted.
    asks: Mutex<VecDeque<Arc<Askable>>>,
    /// How many committed buffers of the queue that wait on the GPU for a buffer of another queue
    /// the platform has not yet taken.
    ordered: Arc<AtomicUsize>,
    /// How many begun buffers of the queue owe their `CB_SCHEDULED`: counted from the begin until
    /// the record is posted, or goes unposted ([`Scheduled`]).
    owed: Arc<AtomicUsize>,
}

impl Line {
    /// Whether a buffer begun before now on the queue owes its `CB_SCHEDULED`, so a later
    /// buffer's would come before it.
    pub(crate) fn owes(&self) -> bool {
        self.owed.load(Ordering::Acquire) > 0
    }

    /// How many committed buffers of the queue that wait on the GPU for a buffer of another queue
    /// the platform has not yet taken.
    #[cfg(test)]
    pub(crate) fn ordered(&self) -> usize {
        self.ordered.load(Ordering::Acquire)
    }

    /// The count of the queue's begun buffers that owe their `CB_SCHEDULED` ([`Self::owes`]).
    #[cfg(test)]
    pub(crate) fn owed(&self) -> &AtomicUsize {
        &self.owed
    }

    /// Whether a buffer committed now posts its records at its commit, having none of its own
    /// order: one before it on its queue waits on the GPU for a buffer of another queue and is not
    /// yet taken by the platform, which takes this one after it.
    fn behind_an_order(&self) -> bool {
        self.ordered.load(Ordering::Acquire) > 0
    }

    /// The count of the queue's ordered buffers not yet taken by the platform, as a hold that
    /// leaves it once, for a buffer that waits on the GPU for a buffer of another queue.
    fn ordered_hold(&self) -> Arc<Held> {
        Arc::new(Held {
            queue: Arc::clone(&self.ordered),
            whole: None,
            released: AtomicBool::new(false),
        })
    }

    /// Notes the records of a buffer just committed, last in the queue's commit order. Those at
    /// the front already posted (by their submission or completion handlers) leave.
    fn committed(&self, submitted: Option<Arc<Submitted>>, scheduled: Arc<Scheduled>) {
        let mut line = self.line.lock();
        while line.front().is_some_and(|(_, s)| s.is_posted()) {
            line.pop_front();
        }
        line.push_back((submitted, scheduled));
    }

    /// Notes `askable`, a buffer just begun that owes its `CB_SCHEDULED`, last in the queue's
    /// order; those at the front whose records went, or that ended uncommitted, leave first. A
    /// queue's records are posted in its order, so its asks close in it, but for a buffer that
    /// ends uncommitted, which leaves once those before it have: an ask of one that closed does
    /// nothing, here or gone ([`Askable::ask`]). Only the front is looked at: the retain over
    /// every open ask, which took each one's lock (and its record's) on every begin, took 0.47 µs
    /// of a Super Resolution buffer's begin on the Iris Xe host (**measured** 2026-11-14, laps of
    /// the begin, gpre job 31335).
    fn askable(&self, askable: Arc<Askable>) {
        let mut asks = self.asks.lock();
        while asks.front().is_some_and(|a| !a.open()) {
            asks.pop_front();
        }
        asks.push_back(askable);
    }

    /// How many asks the queue keeps (for the tests).
    #[cfg(test)]
    fn asks_kept(&self) -> usize {
        self.asks.lock().len()
    }

    /// A thread waits for the buffer at `seqno`, `cb_obj_id`, to be scheduled: posts the
    /// `CB_SCHEDULED` of each buffer up to it in the queue's order that owes it, then its own, each
    /// one's ticket in the commit order issued before its record is posted ([`Askable::ask`]). So
    /// the queue's records keep their order, and a small buffer sent right behind one whose walk is
    /// long, as WebKit's GPU process sends one that signals an event behind a frame's and waits for
    /// the small one, does not wait for that walk.
    ///
    /// Where one of them waits, for an event or a deferred copy of a device cache, or was begun
    /// behind one that did, and its record is still to come, the ask changes nothing: Metal
    /// schedules neither that buffer nor one behind it until its wait is met.
    fn ask(&self, seqno: u64, cb_obj_id: u64, sequencer: &Arc<super::sequencer::Sequencer>) {
        let through: Vec<_> = {
            let asks = self.asks.lock();
            let Some(at) = (asks.iter()).position(|a| a.seqno == seqno && a.cb_obj_id == cb_obj_id)
            else {
                return;
            };
            asks.iter().take(at + 1).cloned().collect()
        };
        if through.iter().any(|a| a.waits()) {
            return;
        }
        for askable in through {
            askable.ask(sequencer);
        }
    }

    /// Posts, in commit order, the records of every buffer up to and including `last` (one
    /// [`Self::committed`] noted), each `CB_SUBMITTED` ahead of its `CB_SCHEDULED`, and lets them
    /// leave. Posted at most once each, whoever posts them. Nothing where `last` left already: its
    /// record and those before it are posted, and those behind it may wait for an event.
    fn post_through(&self, last: &Arc<Scheduled>) {
        let mut line = self.line.lock();
        let Some(at) = (line.iter()).position(|(_, scheduled)| Arc::ptr_eq(scheduled, last)) else {
            return;
        };
        for (submitted, scheduled) in line.drain(..=at) {
            if let Some(submitted) = &submitted {
                submitted.post();
            }
            scheduled.post();
        }
    }
}

/// A begun command buffer that owes its `CB_SCHEDULED`, which a thread of its process that waits
/// for it, or for a buffer behind it on its queue, to be scheduled may ask for (`SCHEDULED_ASK`,
/// [`GraphicsDecoder::ask_scheduled`], [`Line::ask`]). The ask posts it at once, its ticket in the
/// commit order issued first and given back at its commit, as an answer at its take does: a buffer
/// its process sends once the record is posted is committed after it. So a walk held on one of a
/// process's queues holds up the process's other queues' commits only once a thread has asked to
/// wait for it or for one behind it; until then the buffer keeps its record to its scheduling,
/// holding none of them up.
pub(crate) struct Askable {
    /// Its message's seqno, and the guest's id of the buffer.
    seqno: u64,
    cb_obj_id: u64,
    /// Its context, its ticket's.
    context: Option<u32>,
    /// Where it is.
    state: Mutex<Asking>,
}

/// Where an [`Askable`] buffer is.
enum Asking {
    /// It waited for an event or a deferred copy of a device cache as it was begun, or was behind
    /// a buffer of its queue that did: its record goes at its scheduling, and no ask reaches it or
    /// a buffer behind it before that ([`Line::ask`]).
    Waits(Arc<Scheduled>),
    /// Begun and not yet committed, its record unposted.
    Begun(Arc<Scheduled>),
    /// Asked before its commit: its record posted, its ticket out until its commit. Nothing reads
    /// the ticket: it is held for its drop, which gives it back to the commit order where
    /// [`Askable::end`] leaves this state, at the buffer's commit or as it ends uncommitted.
    Asked { _ticket: Option<Ticket> },
    /// Its place in the commit order is taken, by its commit, or by the ticket issued as it was
    /// answered its `CB_SUBMITTED` at its take: an ask posts its record at once, with no ticket.
    Placed(Arc<Scheduled>),
    /// Ended: asked and committed, or never committed (its stand-in's completion stands for its
    /// record).
    Ended,
}

impl Askable {
    /// Whether an ask may still post its record, or it holds its ticket.
    fn open(&self) -> bool {
        match &*self.state.lock() {
            Asking::Begun(_) | Asking::Asked { .. } => true,
            Asking::Waits(scheduled) | Asking::Placed(scheduled) => !scheduled.is_posted(),
            Asking::Ended => false,
        }
    }

    /// Whether its record goes at its scheduling, which is still to come.
    fn waits(&self) -> bool {
        matches!(&*self.state.lock(), Asking::Waits(scheduled) if !scheduled.is_posted())
    }

    /// A thread waits for it, or for a buffer behind it on its queue, to be scheduled: where its
    /// place in the commit order is still to be taken, its ticket is issued, then its
    /// `CB_SCHEDULED` posted; where it is taken, its record is posted. Once asked, or once it
    /// ended, an ask does nothing.
    fn ask(&self, sequencer: &Arc<super::sequencer::Sequencer>) {
        let scheduled = {
            let mut state = self.state.lock();
            match std::mem::replace(&mut *state, Asking::Ended) {
                Asking::Begun(scheduled) => {
                    *state = Asking::Asked {
                        _ticket: sequencer.issue(self.context, false),
                    };
                    scheduled
                }
                Asking::Placed(scheduled) => scheduled,
                other => {
                    *state = other;
                    return;
                }
            }
        };
        scheduled.post();
    }

    /// Its commit is done (`committed`), or it ends uncommitted: a ticket an ask issued is given
    /// back, and an ask from now on posts its record only where it was committed.
    fn end(&self, committed: bool) {
        let mut state = self.state.lock();
        let ended = match std::mem::replace(&mut *state, Asking::Ended) {
            waits @ Asking::Waits(_) if committed => waits,
            Asking::Begun(scheduled) | Asking::Placed(scheduled) if committed => {
                Asking::Placed(scheduled)
            }
            _ => Asking::Ended,
        };
        *state = ended;
    }
}

/// The most command buffers a queue may hold made and not completed for its next to be answered
/// on a doorbell's thread ([`Decoders::answer_at_doorbell`]), for a buffer to be cut into parts
/// (`super::split`): Metal's `commandBuffer`, and the Vulkan platform's, wait while a queue holds
/// its `maxCommandBufferCount`, which for a guest's queue is the guest's count and this
/// many more (`super::host_queue_count`), and a buffer leaves the count as its completion handler
/// ends, which may come before the platform lets its place go.
pub(crate) const TAKE_IN_FLIGHT_MAX: usize = 48;

/// How long each slice of a begin's hold for a decode's planes lasts
/// ([`GraphicsDecoder::hold_for_decodes`]), between its looks at whether the queue waited for or
/// its own has ended, or the device resets; the session's signal ends a slice at once.
const LANDING_WAIT_SLICE_MS: u64 = 10;

/// A command buffer's place in its queue's count of the host's command buffers made on the queue
/// and not completed, which it leaves when dropped: with its completion handler, once that has run
/// ([`leaving`]), or with the buffer where it is never committed. From its commit on
/// ([`Self::commits`]) it holds a place in the queue's count of those committed too
/// ([`QueueCounts::out`](super::tables::QueueCounts::out)), which it leaves with the other.
pub(super) struct InFlight {
    count: Arc<AtomicUsize>,
    out: Arc<AtomicUsize>,
    /// What says that the GPU stands still ([`super::super::standstill`]).
    stands: Arc<Standstill>,
    /// Its number there from its commit, where it is a whole buffer's.
    stood: Option<u64>,
    /// The context whose buffer it is a part of, where it is one committed before the last.
    part_of: Option<u32>,
    committed: bool,
    /// Its queue's buffers committed and not completed as it was committed, for the trip
    /// ([`trip::idle`]).
    depth: usize,
}

impl InFlight {
    /// A place in `count`, a queue's count of command buffers made and not completed, whose count
    /// of those committed is `out`, its commit and completion told to `stands`.
    pub(super) fn new(
        count: &Arc<AtomicUsize>,
        out: &Arc<AtomicUsize>,
        stands: &Arc<Standstill>,
    ) -> InFlight {
        count.fetch_add(1, Ordering::AcqRel);
        InFlight {
            count: Arc::clone(count),
            out: Arc::clone(out),
            stands: Arc::clone(stands),
            stood: None,
            part_of: None,
            committed: false,
            depth: 0,
        }
    }

    /// The place, its command buffer about to be committed: in its queue's count of committed
    /// command buffers too, until dropped.
    fn commits(mut self) -> InFlight {
        if !self.committed {
            let before = self.out.fetch_add(1, Ordering::AcqRel);
            if trip::on() {
                trip::depth(before);
            }
            self.depth = before;
            self.committed = true;
        }
        self
    }

    /// [`Self::commits`], of a part before the last of a buffer of `context`'s: its completion is
    /// one of the context's.
    fn commits_part(mut self, context: u32) -> InFlight {
        self.part_of = Some(context);
        self.commits()
    }

    /// [`Self::commits`], of the guest's buffer `buffer` itself or its last part: from now on it is
    /// one of those the GPU stands still on ([`Standstill`]).
    fn commits_whole(mut self, buffer: Committed) -> InFlight {
        self.stood = Some(self.stands.committed(buffer));
        self.commits()
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if self.committed {
            self.out.fetch_sub(1, Ordering::AcqRel);
            self.stands.completed(self.stood, self.part_of);
        }
        self.count.fetch_sub(1, Ordering::AcqRel);
    }
}

/// `handler`, after which the buffer leaves its queue's count (`in_flight`). Where the trip is
/// timed, the GPU's idle before the buffer and its pickup go by its depth at its commit
/// ([`trip::idle`]). `drawn` is its queue's rate and its last part, whose render ops' GPU time the
/// rate notes ([`super::split::DrawnRate`]).
fn leaving(
    handler: CompletedHandler,
    in_flight: InFlight,
    drawn: Option<(Arc<QueueRate>, Part)>,
) -> CompletedHandler {
    Box::new(move |info: CompletedInfo| {
        if let (Some((rate, part)), Some(ran), None) = (&drawn, info.gpu_times_ns, &info.error) {
            rate.drawn.note(*part, ran);
        }
        if in_flight.committed
            && trip::on()
            && let Some((idle, pickup)) = reims_vgpu_vulkan::core::trip::gpu()
        {
            trip::idle(in_flight.depth, idle, pickup);
        }
        handler(info);
        drop(in_flight);
    })
}

/// A command buffer's walk where it may be committed in parts ([`super::split`]).
pub(super) struct Splitting {
    /// Its context.
    context: u32,
    /// Its queue's count of command buffers made and not completed ([`InFlight`]).
    in_flight: Arc<AtomicUsize>,
    /// Its queue's count of those committed ([`QueueCounts::out`](super::tables::QueueCounts::out)).
    out: Arc<AtomicUsize>,
    /// What its parts' completions are told to ([`InFlight`]).
    stands: Arc<Standstill>,
    /// When the walk of the part it is walking began.
    since: MonoTime,
    /// The dispatches of that part, for the estimate of its GPU time ([`Work`]).
    work: Work,
    /// Its context's gate, from its first part's commit to its last ([`SplitHold`]).
    hold: Option<SplitHold>,
    /// What its parts before the last found ([`Parts`]).
    parts: Option<Arc<Parts>>,
    /// The platform keeps it whole from now on.
    whole: bool,
    /// Its queue's rate of GPU time to walk time, which its parts' completions update.
    rate: Arc<QueueRate>,
    /// Its queue's marks: a wait for its parts ends as the queue ends.
    marks: Arc<Marks>,
    /// Its walk waits for its parts' completions where they run far ahead of the GPU
    /// ([`super::split`], "How far ahead of the GPU"): not once it waited for or signalled an
    /// event by an op, whose part's completion may wait for a buffer that is committed only after
    /// its last part, nor once a buffer of its context waited for its last commit, a wait was
    /// cut short or a part failed.
    paced: bool,
    /// Direct threads left when a peer needs the host commit. Distribute
    /// them across the queue's available slots without a wait here.
    queued_threads: Option<u64>,
}

/// A chunk of a command buffer dealt to two threads, walked ([`GraphicsDecoder::walk_dealt`]).
struct Walked<P: Platform> {
    /// The command buffer it was walked into, apart from the walk's current one, with its place
    /// among its queue's command buffers (none for the buffer's own, whose place goes on to its
    /// last part); `None` where it was walked into the walk's current one.
    cb: Option<(P::CommandBuffer, Option<InFlight>)>,
    /// The walk's outcome.
    outcome: RaiseResult<Result<(), DecodeError>>,
    /// The shapes the walk saw written ([`GraphicsDecoder::note_shape`]).
    shapes: Vec<(u64, ShapeRef)>,
    /// The shapes, by block and id, whose whole extent was already copied into their cache's
    /// buffer after their last write in this chunk ([`GraphicsDecoder::reconcile_shapes`]).
    shapes_in_buffer: Vec<(u64, u64)>,
    /// The shapes, by block and id, whose views the walk named ([`GraphicsDecoder::note_named`]).
    named: Vec<(u64, u64)>,
    /// The blocks whose caches' buffers the walk named an object over
    /// ([`GraphicsDecoder::note_over_cache`]).
    over: Vec<u64>,
    /// How what the host did for the walk fails the command buffer ([`GraphicsDecoder::failed`]).
    failure: Failure,
    /// What the walk named of objects whose create the host refused ([`GraphicsDecoder::told`]).
    told: Option<super::refused::Cause>,
    /// The first compute and render pipeline states its encoders set, 0 for none
    /// ([`GraphicsDecoder::pipeline_set`]).
    firsts: (u64, u64),
    /// From the hand-over to its walk's start.
    began: Duration,
    /// Its walk.
    walk: Duration,
}

impl<P: Platform> Walked<P> {
    /// Whether the whole chunk was carried out: no fault, and no stop at a malformed op.
    fn walked(&self) -> bool {
        matches!(self.outcome, Ok(Ok(())))
    }
}

/// A walk dealt to two threads, on the lane's thread ([`GraphicsDecoder::walk_dealt`]).
struct Deal<'a, P: Platform> {
    /// Its chunks, each a range of its op stream.
    chunks: &'a [Range<usize>],
    /// Which of them the helper walks ([`helper_chunks`]).
    helper: &'a [bool],
    /// The slots the helper publishes its chunks to.
    slots: &'a Slots<Walked<P>>,
    /// The helper's chunks, handed over.
    hand: &'a Hand,
    /// The command buffers of this thread's chunks after its first, each with its place among
    /// its queue's command buffers, in their order.
    ours: VecDeque<(P::CommandBuffer, InFlight)>,
    /// Its queue's count of command buffers made and not completed ([`InFlight`]).
    in_flight: Arc<AtomicUsize>,
    /// Its queue's count of those committed ([`QueueCounts::out`](super::tables::QueueCounts::out)).
    out: Arc<AtomicUsize>,
    /// What its parts' completions are told to ([`InFlight`]).
    stands: Arc<Standstill>,
    /// This thread's chunks walked and not yet committed, at their index.
    own: Vec<Option<Walked<P>>>,
    /// The next chunk to commit.
    next: usize,
    /// The place among its queue's command buffers of the walk's current one, but for the
    /// buffer's own, whose place goes on to its last part.
    place: Option<InFlight>,
    /// When the helper's chunks were handed over.
    handed: MonoTime,
    /// Its queue, for the trace.
    queue: u64,
    /// Its message's seqno, for the trace.
    seqno: u64,
    /// What the trace gives of it.
    stats: DealStats,
}

/// A chunk dealt to the helper ([`GraphicsDecoder::walk_chunks`]): its index among the buffer's,
/// its ops among those handed over, and its command buffer with its place among its queue's.
type Theirs<P> = (
    usize,
    Range<usize>,
    (<P as Platform>::CommandBuffer, InFlight),
);

/// What a walk dealt to two threads took, which the trace gives (`cbpar`).
#[derive(Default)]
struct DealStats {
    /// The helper's chunks were taken back.
    back: bool,
    /// This thread's walk of its chunks.
    walk_here: Duration,
    /// From the hand-over to the helper's walk of its first chunk.
    helper_began: Option<Duration>,
    /// The helper's walk of its chunks taken.
    walk_helper: Duration,
    /// This thread's waits for the helper's chunks.
    waited: Duration,
    /// The helper's chunks this thread waited for.
    waits: u64,
}

/// The op stream of the `COMMAND_BUFFER` `message` whose fixed part is `m`: all of the message's
/// ops, which its `op_bytes` must count. The bundle writes a buffer's message as its fixed part
/// and its whole op stream, `op_bytes` the stream's length (`RgfxEncoder::finish`), so a message
/// that disagrees is not one the guest made: carrying out the ops a shorter `op_bytes` covers
/// would drop the rest without a word and answer the buffer completed.
pub(super) fn ops_of<'m>(message: &'m [u8], m: &RgfxCommandBuffer) -> Option<&'m [u8]> {
    let ops = message.get(RGFX_COMMAND_BUFFER_OPS_OFFSET as usize..)?;
    (u64::try_from(ops.len()).ok()? == m.op_bytes).then_some(ops)
}

/// What a buffer's begin read of its dispatches, and its count among its queue's buffers that wait
/// for a compile ([`Begun::take_read`]).
type ReadAhead<P> = (Option<Ahead<P>>, Option<Arc<()>>);

/// A `COMMAND_BUFFER` begun ([`GraphicsDecoder::begin_command_buffer`]): its command buffer made on
/// its queue and the device caches it uses readied, before its walk
/// ([`GraphicsDecoder::finish_command_buffer`]).
pub(crate) struct Begun<P: Platform> {
    /// The queue it runs on.
    queue_obj_id: u64,
    /// The guest's id of the buffer.
    cb_obj_id: u64,
    /// Its message's seqno.
    seqno: u64,
    /// Its command buffer.
    cb: P::CommandBuffer,
    /// Its place in its queue's count.
    in_flight: InFlight,
    /// Its count among the users of the device caches it uses, until its commit.
    uses: Option<Uses<P>>,
    /// The uses of device caches counted when its begin ended
    /// ([`super::surface_cache::Begin::counted`]), for its walk's video waits.
    counted: u64,
    /// How a fill or a copy of a device cache its begin made fails it
    /// ([`super::surface_cache::Begin::failure`], [`GraphicsDecoder::failed`]).
    failure: Failure,
    /// It holds `SURFACE_ORDER`: it signals its queue's surface timeline as it ends.
    order: bool,
    /// Its queue's marks in the surface order.
    marks: Arc<Marks>,
    /// It waits on the GPU for a buffer of another queue that has not finished.
    waits_for_order: bool,
    /// Its queue's records the host may post at their commit.
    line: Arc<Line>,
    /// Its queue's rate of GPU time to walk time ([`super::split`], "How far ahead of the
    /// GPU").
    rate: Arc<QueueRate>,
    /// Its `CB_SUBMITTED`, where it asks for one.
    submitted: Option<Arc<Submitted>>,
    /// Its `CB_SCHEDULED`, where there is a sink.
    scheduled: Option<Arc<Scheduled>>,
    /// No buffer begun before it on its queue owed its `CB_SCHEDULED` as it was begun.
    first: bool,
    /// Its hold of its queue, where it waits.
    held: Option<Arc<Held>>,
    /// A buffer before it on its queue holds the queue.
    behind: bool,
    /// It is walked whole: it, or a buffer before it on its queue, waits for an event or a
    /// deferred copy of a device cache ([`super::split`], "Which buffers").
    whole: bool,
    /// Its context's drain.
    drain: Option<Arc<Drain>>,
    /// It holds a video encoder, so it is walked in its turn: its session's work starts as it is
    /// walked, and so in its queue's order.
    ordered: bool,
    /// Its queue's turns of their completion posts ([`super::completions`]).
    completions: Arc<Completions>,
    /// The blocks of its decode's output, where it is a decode alone that may post its completion
    /// at its decode ([`ahead_at_decode`]).
    ahead: Option<Vec<u64>>,
    /// It holds a compute encoder ([`Take::computes`]).
    computes: bool,
    /// Its dispatches, where they were read before it was answered ([`super::prepass`], "Before the
    /// buffer is answered"), and its count among its queue's buffers that wait for a compile, where
    /// one of them waits for a make, or may, unread: for the caller, which hands over the one and
    /// keeps the other until its work ends.
    read: Option<ReadAhead<P>>,
    /// Its stream may be cut into chunks dealt to two threads ([`Take::may_deal`]).
    may_deal: bool,
    /// The names of its work, which the platform keeps for the line of a lost device that loses
    /// it in flight ([`WorkNames`]), its walk noting the firsts of them.
    work_names: Arc<WorkNames>,
    /// The copy of its upload chunks committed ahead of its walk ([`super::early_copy`]).
    early_copy: Option<EarlyCopy>,
    /// Its command buffer holds what its begin put there: fills of device caches, copies into the
    /// textures it changed ([`super::own_copy`]), or waits for buffers of other queues.
    filled: bool,
    /// Its pieces, which came before it ([`super::early`]).
    early: Option<Arc<Early<P>>>,
}

/// A command buffer's turn of its completion post, taken by the first of its completion handler
/// and its post at its decode ([`video::Landed`]), which posts its record.
type TurnCell = Arc<Mutex<Option<CompletionTurn>>>;

/// The platform end owns the turn, except where a decode may post the record first.
enum EndTurn {
    Owned(CompletionTurn),
    Shared(TurnCell),
}

impl EndTurn {
    fn take(self) -> Option<CompletionTurn> {
        match self {
            Self::Owned(turn) => Some(turn),
            Self::Shared(cell) => cell.lock().take(),
        }
    }
}

/// What a command buffer's completion handler ends besides its record: its turn of its completion
/// post ([`EndTurn`]), and, where it may post its completion at its decode, its decode's place
/// among those completed ahead of their ends ([`super::surface_order::CompletedAhead`]) and what
/// its end tells once that post is on its ring ([`BothDone`], [`super::AheadSinks::finished`]).
struct Ending<P: Platform> {
    turn: EndTurn,
    entry: Option<AheadEntry<P>>,
    after: Option<(Arc<BothDone>, FinishedSink)>,
}

impl<P: Platform> Ending<P> {
    /// The ending of a command buffer whose turn is `turn`, and that holds no decode completed
    /// ahead.
    fn of(turn: CompletionTurn) -> Self {
        Ending {
            turn: EndTurn::Owned(turn),
            entry: None,
            after: None,
        }
    }
}

/// What runs once both a command buffer's completion posted at its decode is on its ring and its
/// platform end has come, run by the later of the two ([`GraphicsDecoder::post_at_decode`]): the
/// end's notice to what waits for the buffer, and the release of its context's drain, each after
/// the record, as for a buffer whose handler posts it.
#[derive(Default)]
struct BothDone(Mutex<Option<Option<Then>>>);

impl BothDone {
    /// One of the two came, with what it runs (`None` for the post): runs it and the other's,
    /// where the other came first.
    fn came(&self, then: Option<Then>) {
        let first = {
            let mut state = self.0.lock();
            match state.take() {
                Some(first) => first,
                None => {
                    *state = Some(then);
                    return;
                }
            }
        };
        for then in [first, then].into_iter().flatten() {
            then();
        }
    }
}

/// Whether the op stream `take` read may post its completion at its decode, ahead of its platform
/// end ([`video::Landed`]; the module docs of [`video`], "Completed at the decode"): a decode alone,
/// no other video op, no render, compute or blit work, and no event's wait or signal, so nothing
/// but the decode's picture is the guest's at its end.
fn ahead_at_decode(take: &Take) -> Option<(u64, u64)> {
    let alone = take.video
        && !take.work
        && !take.waits
        && !take.signals
        && take.video_ops == 1
        && take.decodes.len() == 1;
    alone.then(|| take.decodes[0])
}

impl<P: Platform> Begun<P> {
    /// Its first ops came before it, in `early`'s pieces ([`super::early`]): its walk goes on from
    /// what is recorded of them, on one thread.
    pub(crate) fn pieces(&mut self, early: Arc<Early<P>>) {
        self.may_deal = false;
        self.early = Some(early);
    }

    /// Its walk waits for no walk of its pieces', and has none of theirs to do.
    pub(crate) fn pieces_idle(&self) -> bool {
        self.early.as_ref().is_none_or(|early| early.idle())
    }

    /// It holds a video encoder, so it is walked in its turn.
    pub(crate) fn ordered(&self) -> bool {
        self.ordered
    }

    /// It holds a compute encoder, whose dispatches its pre-pass reads ([`super::prepass`]).
    pub(crate) fn computes(&self) -> bool {
        self.computes
    }

    /// Its dispatches, where they were read before it was answered, and its count among its queue's
    /// buffers that wait for a compile, where one waits for a make, or may, unread.
    pub(crate) fn take_read(&mut self) -> Option<ReadAhead<P>> {
        self.read.take()
    }

    /// Its `CB_SUBMITTED` at its take, where it asks for one, has no pending event wait,
    /// follows no deferred copy of a device cache and no earlier buffer holds the queue.
    /// A GPU wait for a buffer of another queue holds back nothing ([`Line`]). A fill made
    /// at its begin goes after its answer. Any other buffer gets it at its scheduling.
    pub(crate) fn submitted_at_take(&self) -> Option<&Arc<Submitted>> {
        (self.submitted.as_ref()).filter(|_| self.held.is_none() && !self.behind)
    }

    /// Its `CB_SCHEDULED`, where it gets it at its take: it gets its `CB_SUBMITTED` there
    /// ([`Self::submitted_at_take`]), and no buffer begun before it on its queue owed its own as
    /// it was begun, so the queue's records keep their order. Metal makes a buffer that waits for
    /// nothing `Scheduled` within a fraction of a millisecond of its commit, whatever runs on the
    /// GPU before it (the module doc). Any other gets it at its commit ([`Line`]), or at its
    /// scheduling: one that does not ask would need its ticket in the commit order at its take,
    /// as the `CB_SUBMITTED` there needs, so that another queue's buffer of its process begun
    /// after the record is committed after it, and a walk held on one queue would then hold up
    /// its process's other queues (`a_walk_held_in_a_draw_holds_up_no_other_queue`).
    fn scheduled_at_take(&self) -> Option<&Arc<Scheduled>> {
        (self.scheduled.as_ref()).filter(|_| self.first && self.submitted_at_take().is_some())
    }

    /// Where a thread's ask for its `CB_SCHEDULED` finds it ([`Askable`]): `None` where it gets the
    /// record at its take ([`Self::scheduled_at_take`]), or has none to post.
    fn asking(&self) -> Option<Asking> {
        let scheduled = Arc::clone(self.scheduled.as_ref()?);
        if self.scheduled_at_take().is_some() {
            return None;
        }
        Some(if self.held.is_some() || self.behind {
            Asking::Waits(scheduled)
        } else if self.posts_at_take() {
            // Its ticket is issued before its `CB_SUBMITTED` is posted there.
            Asking::Placed(scheduled)
        } else {
            Asking::Begun(scheduled)
        })
    }

    /// Whether it gets a record at its take ([`Self::post_at_take`]), so its ticket in the commit
    /// order is to be issued first: where it gets its `CB_SUBMITTED` there.
    pub(crate) fn posts_at_take(&self) -> bool {
        self.submitted_at_take().is_some()
    }

    /// Posts what it gets at its take: its `CB_SUBMITTED` ([`Self::submitted_at_take`]), unless
    /// an answer on a doorbell's thread posted it, then its `CB_SCHEDULED`
    /// ([`Self::scheduled_at_take`]), unless that answer posted it too.
    pub(crate) fn post_at_take(&self) {
        if let Some(submitted) = self.submitted_at_take() {
            submitted.post();
        }
        if let Some(scheduled) = self.scheduled_at_take() {
            scheduled.post();
        }
    }
}

/// Command buffer `cb_obj_id`'s `CB_SCHEDULED` record, at its message's `seqno`.
fn scheduled_record(cb_obj_id: u64, seqno: u64) -> RgfxCbScheduled {
    RgfxCbScheduled {
        header: RgfxMsgHeader::of(RGFX_EVT_CB_SCHEDULED, size_of::<RgfxCbScheduled>(), seqno),
        cb_obj_id,
    }
}

/// Commits a command buffer with `commit`, which holds its queue where it is `held` (counted since
/// its begin), letting the queue go where the commit fails.
fn commit_holding(
    held: Option<&Held>,
    commit: impl FnOnce() -> RaiseResult<()>,
) -> RaiseResult<()> {
    // The trip's stamps of a buffer this thread carries out ([`trip::set_job`]): its walk, and
    // the commit to rt's, with rt's call; and its way up, for its record on the card.
    let (taken, start) = trip::job();
    let before = if start != 0 { trip::now_ns() } else { 0 };
    if before != 0 {
        let chain = trip::chain();
        let chain = reims_vgpu_vulkan::core::trip::Chain {
            gpu_end: chain.gpu_end,
            raised: chain.raised,
            committed: chain.committed,
            taken: chain.taken,
        };
        reims_vgpu_vulkan::core::trip::set_chain(Some(chain));
    }
    let committed = commit();
    if before != 0 {
        reims_vgpu_vulkan::core::trip::set_chain(None);
    }
    if before != 0
        && let Some((called, ns)) = reims_vgpu_vulkan::core::trip::take_commit()
    {
        trip::count(trip::Count::Commits);
        trip::time(trip::Stage::Walk, before.saturating_sub(start));
        trip::time(trip::Stage::Commit, called.saturating_sub(before));
        trip::time(trip::Stage::RtCommit, ns);
        trip::time(trip::Stage::Up, called.saturating_sub(taken));
    }
    if committed.is_err()
        && let Some(held) = held
    {
        held.release();
    }
    committed
}

/// A command buffer's place in a count of its queue's: one that waits for an event, counted in its
/// queue's hold ([`QueueCounts`]'s `held`) from its begin until it is scheduled, or else finishes,
/// or goes uncommitted; or one that waits on the GPU for a buffer of another queue, counted in its
/// queue's [`Line`] from its commit until the platform takes it (its submission handler), or else
/// it finishes.
struct Held {
    /// The queue's count of such buffers not yet taken.
    queue: Arc<AtomicUsize>,
    /// The queue's count of those that wait for more than a compile, where it is one
    /// ([`QueueCounts`]'s `held_whole`).
    whole: Option<Arc<AtomicUsize>>,
    /// Whether it has left the counts.
    released: AtomicBool,
}

impl Held {
    /// Takes the buffer out of its queue's counts, once.
    fn release(&self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            if let Some(whole) = &self.whole {
                whole.fetch_sub(1, Ordering::AcqRel);
            }
            self.queue.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for Held {
    /// A buffer never committed, or whose handlers went unrun, lets its queue go.
    fn drop(&mut self) {
        self.release();
    }
}

/// The submission handler of a command buffer: once the platform has taken its work for the GPU,
/// it lets the buffer's queue go where the buffer `held` it, posts its `submitted` where not yet
/// posted, and then its `scheduled`, so the guest's command buffer becomes `Scheduled` and its
/// scheduled handlers and `waitUntilScheduled` go on then; nothing committed later on its queue
/// runs before it. `None` where it has nothing to do.
fn submission_handler(
    submitted: Option<Arc<Submitted>>,
    held: Option<Arc<Held>>,
    scheduled: Option<Arc<Scheduled>>,
) -> Option<ScheduledHandler> {
    if scheduled.is_none() && held.is_none() {
        return None;
    }
    Some(Box::new(move || {
        if let Some(held) = &held {
            held.release();
        }
        if let Some(submitted) = &submitted {
            submitted.post();
        }
        if let Some(scheduled) = &scheduled {
            scheduled.post();
        }
    }))
}

/// Whether the queue whose counts are `counts` is held, a buffer of it begun before that waits for
/// an event and is not yet scheduled; and, where the buffer begun now `waits` for an event (a
/// deferred copy of a device cache among them), its own hold of the queue, counted from now, which
/// keeps it and the queue's later buffers from being submitted before it is scheduled, as Metal
/// submits a queue's buffers in order. It is counted at the buffer's begin, not its commit, so a
/// buffer of the queue begun before this one commits (its lane walks several at once,
/// [`super::lane`]) is behind it, as one begun after its commit is. One that waits for a
/// pipeline's compile alone (`compiles`) holds the queue so too, but keeps no buffer whole: last,
/// whether this one is, as it or one before it waits for more.
fn hold(counts: &QueueCounts, waits: bool, compiles: bool) -> (bool, Option<Arc<Held>>, bool) {
    let behind = counts.held.load(Ordering::Acquire) > 0;
    let whole = waits || counts.held_whole.load(Ordering::Acquire) > 0;
    let held = (waits || compiles).then(|| {
        counts.held.fetch_add(1, Ordering::AcqRel);
        Arc::new(Held {
            queue: Arc::clone(&counts.held),
            whole: waits.then(|| {
                counts.held_whole.fetch_add(1, Ordering::AcqRel);
                Arc::clone(&counts.held_whole)
            }),
            released: AtomicBool::new(false),
        })
    });
    (behind, held, whole)
}

/// The event ops of the op stream `ops`, in stream order: whether each signals (else it waits),
/// and its body. The scan stops at an op it cannot step past, as the walk does.
fn event_ops(ops: &[u8]) -> Vec<(bool, RgfxOpEvent)> {
    (op_bodies(ops))
        .filter(|(tag, _)| matches!(*tag, RGFX_OP_SIGNAL_EVENT | RGFX_OP_WAIT_EVENT))
        .filter_map(|(tag, body)| Some((tag == RGFX_OP_SIGNAL_EVENT, read(body)?)))
        .collect()
}

/// Whether the op stream `ops`, what follows a signal in a buffer's, holds work the buffer runs
/// after the signal: an encoder, or a wait for an event, which its end comes after. The scan stops
/// at the first such op, which for a signal between encoders is the next one, or at an op it
/// cannot step past, as the walk does.
fn work_after(ops: &[u8]) -> bool {
    op_bodies(ops).any(|(tag, _)| {
        matches!(
            tag,
            RGFX_OP_ENCODER_BEGIN_RENDER
                | RGFX_OP_ENCODER_BEGIN_COMPUTE
                | RGFX_OP_ENCODER_BEGIN_BLIT
                | RGFX_OP_ENCODER_BEGIN_VIDEO
                | RGFX_OP_WAIT_EVENT
        )
    })
}

/// What the host reads of a command buffer's op stream as it takes the buffer, before its walk:
/// the IOSurface device caches it uses, filled first where the CPU wrote them since, and whether
/// it waits for an event and asks for its `CB_SUBMITTED`, which together decide whether it is
/// submitted at once.
#[derive(Default)]
struct Take {
    /// The `SURFACE_USE` ops, in stream order.
    uses: Vec<RgfxOpSurfaceUse>,
    /// The stream holds a `WAIT_EVENT`, of an event the host holds or not.
    waits: bool,
    /// At least one wait is for a value the host has not yet seen. It holds the queue.
    pending_wait: bool,
    /// The stream holds a `SIGNAL_EVENT`.
    signals: bool,
    /// The stream holds a `SUBMITTED`.
    asks: bool,
    /// The stream holds a `SCHEDULED_WANTED`: its `CB_SCHEDULED` raises on a quiet queue's ring
    /// (`CompletionPoster::want_scheduled`).
    wanted: bool,
    /// The buffers of other queues its first `SURFACE_ORDER` names, where it holds one.
    order: Option<Vec<RgfxSurfaceOrderWait>>,
    /// The buffers of its process's other queues its first `COMMIT_ORDER` names, which it is
    /// committed after ([`super::commit_order`]); empty where it holds none.
    commit_after: Vec<RgfxSurfaceOrderWait>,
    /// The stream holds a video encoder, whose session's work starts as it is walked.
    video: bool,
    /// The stream holds a render, compute or blit encoder, or an op of one.
    work: bool,
    /// How many render and blit encoders the stream holds ([`Self::may_deal`]).
    passes: usize,
    /// The stream holds a compute encoder, whose dispatches its pre-pass reads
    /// ([`super::prepass`]).
    computes: bool,
    /// It sets a compute state that never ran with nothing to make ([`super::prepass`], "Before
    /// the buffer is answered").
    unrun: bool,
    /// The luma and chroma textures of each of its decodes, in stream order.
    decodes: Vec<(u64, u64)>,
    /// The source luma and chroma textures of each of its encodes, in stream order.
    encodes: Vec<(u64, u64)>,
    /// How many video ops (decodes and encodes) it holds.
    video_ops: usize,
    /// The `Managed` buffers its first `UPLOADS_WRITTEN` names, with the bytes the buffer wrote
    /// in each, which its begin brings to their GPU copies ([`GraphicsDecoder::uploads_written`]);
    /// empty where it holds none.
    written: Vec<RgfxUploadWritten>,
}

impl Take {
    /// Whether [`deal`] may cut the stream, by what the take found in it: `deal` cuts no stream of
    /// fewer encoders than [`DEAL_MIN_ENCODERS`], nor one with a compute or video encoder or an
    /// event's signal or wait. So a buffer of one long pass, whose cut reads the header of its
    /// every op only to find a single encoder, is not read again for it.
    fn may_deal(&self) -> bool {
        self.passes >= DEAL_MIN_ENCODERS
            && !(self.computes || self.video || self.signals || self.waits)
    }
}

/// What the host takes of the op stream `ops` ([`Take`]). The scan stops at an op it cannot step
/// past, as the walk does. `reached` sees the waits until the first one still outstanding, and
/// `ran` the compute states it sets until the first that never ran.
fn take(ops: &[u8], reached: impl Fn(RgfxOpEvent) -> bool, ran: impl Fn(u64) -> bool) -> Take {
    let mut out = Take::default();
    for (tag, body) in op_bodies(ops) {
        match tag {
            RGFX_OP_SURFACE_USE => out.uses.extend(read::<RgfxOpSurfaceUse>(body)),
            RGFX_OP_WAIT_EVENT => {
                out.waits = true;
                if !out.pending_wait {
                    out.pending_wait = !read::<RgfxOpEvent>(body).is_some_and(&reached);
                }
            }
            RGFX_OP_SIGNAL_EVENT => out.signals = true,
            RGFX_OP_SUBMITTED => out.asks = true,
            RGFX_OP_SCHEDULED_WANTED => out.wanted = true,
            RGFX_OP_SURFACE_ORDER if out.order.is_none() => {
                out.order = Some(Glance::order_waits(body).collect());
            }
            RGFX_OP_COMMIT_ORDER if out.commit_after.is_empty() => {
                out.commit_after = Glance::order_waits(body).collect();
            }
            RGFX_OP_UPLOADS_WRITTEN if out.written.is_empty() => {
                let (written, _) = body.as_chunks::<{ size_of::<RgfxUploadWritten>() }>();
                out.written = (written.iter())
                    .filter_map(|w| RgfxUploadWritten::read_from_bytes(w).ok())
                    .collect();
            }
            RGFX_OP_ENCODER_BEGIN_VIDEO => out.video = true,
            RGFX_OP_ENCODER_BEGIN_COMPUTE => {
                out.work = true;
                out.computes = true;
            }
            RGFX_OP_ENCODER_BEGIN_RENDER | RGFX_OP_ENCODER_BEGIN_BLIT => {
                out.work = true;
                out.passes += 1;
            }
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE => {
                out.work = true;
                out.unrun = out.unrun || !state_named(body).is_none_or(&ran);
            }
            // The device's diagnostic, read as it took the buffer: no work, and nothing taken.
            RGFX_OP_GUEST_TIMES => {}
            tag => match op_group(tag) {
                RGFX_OP_GROUP_RENDER | RGFX_OP_GROUP_COMPUTE | RGFX_OP_GROUP_BLIT => {
                    out.work = true;
                }
                RGFX_OP_GROUP_VIDEO => {
                    out.decodes.extend(video::decode_textures(tag, body));
                    out.encodes.extend(video::encode_textures(tag, body));
                    out.video_ops += 1;
                }
                _ => {}
            },
        }
    }
    out
}

/// Whether the op stream `ops` holds a `SURFACE_ORDER`, as [`take`] finds it.
fn names_order(ops: &[u8]) -> bool {
    take(ops, |_| false, |_| true).order.is_some()
}

/// Each op of the op stream `ops`, in stream order: its tag and its body, read in place. It stops
/// at an op it cannot step past, as the walk does.
pub(super) fn op_bodies(mut ops: &[u8]) -> impl Iterator<Item = (u16, &[u8])> {
    std::iter::from_fn(move || {
        let (tag, body, len) = next_op(ops)?;
        ops = &ops[len..];
        Some((tag, body))
    })
}

/// What an answer on a doorbell's thread reads of a command buffer's op stream, in place and
/// allocating nothing, as [`take`] reads it: whether it asks for its `CB_SUBMITTED` and waits for
/// an event, its first `SURFACE_ORDER`'s and `COMMIT_ORDER`'s bodies, and the blocks its
/// `SURFACE_USE` ops name.
struct Glance<'o> {
    ops: &'o [u8],
    /// The first `SURFACE_USE` op through the last, with whatever stands between them: what
    /// [`Self::uses`] reads, which the surfaces' checks do with their locks held.
    surface_ops: &'o [u8],
    asks: bool,
    /// [`Take::wanted`].
    wanted: bool,
    waits: bool,
    /// [`Take::computes`].
    computes: bool,
    order: Option<&'o [u8]>,
    commit: Option<&'o [u8]>,
}

impl<'o> Glance<'o> {
    /// What the answer reads of `ops`.
    fn of(ops: &'o [u8]) -> Self {
        let mut glance = Glance {
            ops,
            surface_ops: &[],
            asks: false,
            wanted: false,
            waits: false,
            computes: false,
            order: None,
            commit: None,
        };
        let (mut at, mut first, mut end) = (0, ops.len(), 0);
        while let Some((tag, body, len)) = next_op(&ops[at..]) {
            match tag {
                RGFX_OP_SURFACE_USE => {
                    first = first.min(at);
                    end = at + len;
                }
                RGFX_OP_WAIT_EVENT => glance.waits = true,
                RGFX_OP_SUBMITTED => glance.asks = true,
                RGFX_OP_SCHEDULED_WANTED => glance.wanted = true,
                RGFX_OP_ENCODER_BEGIN_COMPUTE => glance.computes = true,
                RGFX_OP_SURFACE_ORDER if glance.order.is_none() => glance.order = Some(body),
                RGFX_OP_COMMIT_ORDER if glance.commit.is_none() => glance.commit = Some(body),
                _ => {}
            }
            at += len;
        }
        if end != 0 {
            glance.surface_ops = &ops[first..end];
        }
        glance
    }

    /// The stream's `SURFACE_USE` ops, in stream order.
    fn uses(&self) -> impl Iterator<Item = RgfxOpSurfaceUse> + 'o {
        (op_bodies(self.surface_ops))
            .filter(|&(tag, _)| tag == RGFX_OP_SURFACE_USE)
            .filter_map(|(_, body)| RgfxOpSurfaceUse::read_from_prefix(body).ok())
            .map(|(op, _)| op)
    }

    /// The blocks the stream's `SURFACE_USE` ops name, in stream order.
    fn used_blocks(&self) -> impl Iterator<Item = u64> + 'o {
        self.uses().map(|op| op.block_offset)
    }

    /// The buffers of other queues its first `SURFACE_ORDER` (or `COMMIT_ORDER`) names.
    fn order_waits(body: &'o [u8]) -> impl Iterator<Item = RgfxSurfaceOrderWait> + 'o {
        let (waits, _) = body.as_chunks::<{ size_of::<RgfxSurfaceOrderWait>() }>();
        (waits.iter()).filter_map(|w| RgfxSurfaceOrderWait::read_from_bytes(w).ok())
    }
}

/// A command buffer answered `CB_SUBMITTED` on a doorbell's thread before its queue's service
/// thread took it ([`Decoders::answer_at_doorbell`]), or ahead of one answered there on its ring,
/// kept on its queue until its begin takes it
/// ([`GraphicsDecoder::begin_taken`]): what the answer took for it in the orders its begin keeps.
/// Let go of unbegun (its queue's entry gone, the device reset), its turn passes and its ticket
/// is given back.
pub(crate) struct Answered {
    /// Its message's seqno, and the guest's id of the buffer.
    seqno: u64,
    cb_obj_id: u64,
    /// The device's resets at the answer ([`super::ClosedContexts::resets`]): one from before a
    /// reset is not taken.
    resets: u64,
    /// The commit order's mark at the answer: every ticket issued before its own.
    mark: u64,
    /// Its context's range messages that came before the answer, where any was still to be
    /// carried out ([`super::sequencer::Sequencer::ranges_asked`]).
    ranges: Option<u64>,
    /// Its ticket in the commit order, issued before its `CB_SUBMITTED` was posted; none where it
    /// asks for none, as no buffer of another queue is committed after it then.
    ticket: Option<Ticket>,
    /// Its turn in its queue's lane.
    turn: Turn,
    /// Its place among its process's command buffers ([`super::own_copy`]).
    place: Place,
    /// Its `CB_SUBMITTED` was posted; else it asks for none, or the queue's ring was busy or full,
    /// and its begin posts it.
    posted: bool,
    /// Its `CB_SCHEDULED` was posted after it, no buffer begun before it on its queue owing its
    /// own; else its begin posts it where it may ([`Begun::post_at_take`]).
    scheduled: bool,
    /// Its queue's service thread took it, and begins it now: the buffers behind it may be
    /// answered meanwhile ([`Decoders::place_at_take`]).
    taken: bool,
}

impl<P: Platform> Decoders<P> {
    /// A `SURFACE_DOWNLOAD` of the block at `block` on a doorbell's thread, the guest's vCPU
    /// (`reims_vgpu_graphics::Host::surface_downloaded`): whether it is carried out already, its
    /// `SURFACE_PAGES` settled ([`super::worker::Unsettled`]) and the caches answering it at once
    /// with nothing to copy and nothing to wait for ([`super::surface_cache`]), as
    /// [`super::GraphicsDecoder::try_surface_download`] would; each lock tried. Allocates and
    /// frees nothing.
    pub(crate) fn downloaded_at_doorbell(&self, block: u64) -> bool {
        let shared = &*self.0;
        shared.unsettled.try_any(std::iter::once(block)) == Some(false)
            && shared.surface_caches.try_downloaded(block)
    }

    /// Tests: [`Self::answer_at_doorbell`] of `message` alone, telling no one of a
    /// `SCHEDULED_WANTED`; whether it was answered.
    #[cfg(test)]
    pub(crate) fn answer_at_doorbell_unwanted(
        &self,
        context: u32,
        message: &[u8],
        post: impl FnMut(&[u8]) -> bool,
    ) -> bool {
        self.answer_at_doorbell(context, &[message], post, |_| {}) == Ok(1)
    }

    /// Gives the `COMMAND_BUFFER` `message`, of `context`'s, its place among its queue's buffers as
    /// the queue's service thread takes it, before the rest of its begin, and its `CB_SUBMITTED`
    /// where it asks for it: under [`Self::answer_at_doorbell`]'s conditions, but that it need not
    /// ask, and that one that names a compute state that never ran is left to its begin whatever
    /// it uses, as a buffer answered behind it reads nothing of it. The buffers behind it may then
    /// be answered while it is begun. Whether it has its place, given here or before, by an answer
    /// it had as it waited for ring 0, and owes no `CB_SUBMITTED`: one whose record the queue's
    /// ring had no room for has it posted by its begin, ahead of that of the buffer behind it.
    ///
    /// The rest of its begin may still fail once it is answered, its command buffer refused by a
    /// lost device: the guest then gets its `CB_SUBMITTED` and its failure after it, as it does
    /// for a buffer answered at its take whose walk fails.
    pub(crate) fn place_at_take(
        &self,
        context: u32,
        message: &[u8],
        post: impl FnMut(&[u8]) -> bool,
        want: impl FnMut(u64),
    ) -> bool {
        if !self.taken_answered(context, message) {
            let _ = self.answer(context, &[message], true, post, want);
        }
        self.taken_answered(context, message)
    }

    /// Whether the `COMMAND_BUFFER` `message`, of `context`'s, which its queue's service thread
    /// takes, has its place already ([`Answered`]): the first the queue keeps, begun next; and its
    /// `CB_SUBMITTED` where it asks for one.
    fn taken_answered(&self, context: u32, message: &[u8]) -> bool {
        let (Some(m), Some(contexts)) = (
            read::<RgfxCommandBuffer>(message),
            self.0.contexts.try_lock(),
        ) else {
            return false;
        };
        let state = contexts.get(&context);
        let taken = state.and_then(|state| {
            state.try_with_live(m.queue_obj_id, |entry| {
                let mut kept = entry.queue.as_ref()?.answered.try_lock()?;
                let first = (kept.front_mut())
                    .filter(|kept| kept.seqno == m.header.seqno)
                    .filter(|kept| kept.posted || kept.ticket.is_none())?;
                first.taken = true;
                Some(())
            })
        });
        taken.flatten().is_some()
    }

    /// Answers the last of the `COMMAND_BUFFER`s `messages`, of `context`'s, at the head of their
    /// queue's ring, in ring order,
    /// `CB_SUBMITTED` on a doorbell's thread, before its queue's service thread takes it (the
    /// module doc), where it gets that at its take ([`Begun::submitted_at_take`]) with nothing
    /// waited for or allocated on the way: its context's work is not refused, it names a command
    /// queue of its context, it asks for its `CB_SUBMITTED`, its last op, and waits for no event,
    /// nor for a copy of a device cache it uses (a fill it needs or one not yet done, or a copy
    /// asked before it that it follows, [`super::surface_cache::Caches::waits_for_nothing`]), it
    /// uses no block whose `SURFACE_PAGES` the surface worker is still carrying out
    /// ([`super::worker::Unsettled`]), which its begin waits for, waits for no buffer of another
    /// queue ([`super::surface_order`]) and uses no block of a decode completed ahead of its end,
    /// whose planes its begin may be held for ([`GraphicsDecoder::hold_for_decodes`]), names in
    /// its `COMMIT_ORDER` only buffers begun
    /// ([`super::commit_order`]), no buffer before it holds its queue, its queue holds fewer than
    /// [`TAKE_IN_FLIGHT_MAX`] command buffers made and not completed and no answered buffer not yet
    /// begun, and each lock it takes is free, each tried. The buffers ahead of it in `messages`,
    /// which ask for nothing, are held to the same: one that would wait at its take holds up the
    /// last, whose place is behind it. Each one's turn in its queue's lane and its
    /// ticket in the commit order are taken together, or neither, in ring order, and kept on its
    /// queue
    /// ([`Answered`]), and the last's answer is posted through `post`, which posts a record's bytes,
    /// waits for nothing and answers whether it posted it: its `CB_SUBMITTED`, then, where that
    /// was posted and no buffer before it on its queue owes its `CB_SCHEDULED`
    /// ([`Line::owes`], and each ahead of it here does), its `CB_SCHEDULED`, as its take would post
    /// it ([`Begun::post_at_take`]). How many of `messages`, from the first, took their places: all
    /// where the last is answered, and fewer where a lock was taken meanwhile. `Err`, with nothing
    /// taken, where it is not answered, with what kept it.
    ///
    /// `want` is told each buffer's submission seqno where it holds
    /// `SCHEDULED_WANTED` ([`Take::wanted`], [`super::WantedSink`]), before its records are posted.
    pub(crate) fn answer_at_doorbell(
        &self,
        context: u32,
        messages: &[&[u8]],
        post: impl FnMut(&[u8]) -> bool,
        want: impl FnMut(u64),
    ) -> Result<usize, trip::Count> {
        self.answer(context, messages, false, post, want)
    }

    /// [`Self::answer_at_doorbell`], or, `taken`, [`Self::place_at_take`] of `messages`' one.
    fn answer(
        &self,
        context: u32,
        messages: &[&[u8]],
        taken: bool,
        mut post: impl FnMut(&[u8]) -> bool,
        mut want: impl FnMut(u64),
    ) -> Result<usize, trip::Count> {
        let shared = &*self.0;
        let count = messages.len();
        if count == 0 || count > DOORBELL_BUFFERS {
            return Err(trip::Count::AskPlain);
        }
        let mut read: [Option<(RgfxCommandBuffer, Glance<'_>)>; DOORBELL_BUFFERS] =
            [const { None }; DOORBELL_BUFFERS];
        for (i, (message, read)) in messages.iter().zip(&mut read).enumerate() {
            let last = i + 1 == count;
            let m = self::read::<RgfxCommandBuffer>(message).ok_or(trip::Count::AskPlain)?;
            let ops = ops_of(message, &m).ok_or(trip::Count::AskPlain)?;
            // A stream that does not end in its ask is left to the take unread, so a buffer that
            // does not ask costs the doorbell no scan of its ops ([`ends_in_ask`]).
            let asks = last && ends_in_ask(ops);
            if last && !asks && !taken {
                return Err(trip::Count::AskPlain);
            }
            let glance = Glance::of(ops);
            if asks != glance.asks || context_of(m.queue_obj_id) != context {
                return Err(trip::Count::AskPlain);
            }
            if glance.waits {
                return Err(trip::Count::AskEvent);
            }
            if shared.surface_caches.waits_for_nothing(glance.uses()) != Some(true)
                || shared.unsettled.try_any(glance.used_blocks()) != Some(false)
                || shared.completed_ahead.try_none_of(glance.used_blocks()) != Some(true)
            {
                return Err(trip::Count::AskSurface);
            }
            for (body, commits) in [(glance.order, false), (glance.commit, true)] {
                let Some(body) = body else {
                    continue;
                };
                let order = (shared.surface_order.try_lock()).ok_or(trip::Count::AskOrder)?;
                let waits = Glance::order_waits(body);
                let free = match commits {
                    false => order.ready(m.queue_obj_id, waits),
                    true => order.commit_begun(m.queue_obj_id, waits),
                };
                if !free {
                    return Err(trip::Count::AskOrder);
                }
            }
            *read = Some((m, glance));
        }
        let read = || read.iter().flatten();
        let queue = read().next().map(|(m, _)| m.queue_obj_id);
        let queue = queue.ok_or(trip::Count::AskPlain)?;
        if read().any(|(m, _)| m.queue_obj_id != queue) {
            return Err(trip::Count::AskPlain);
        }
        let ranges = (shared.sequencer.ranges_asked(context, true)).ok_or(trip::Count::AskQueue)?;
        // The context's table as it is now, no view taken (a view's taking allocates), with the
        // contexts' lock held, so the context is not let go of here.
        let contexts = (shared.contexts.try_lock()).ok_or(trip::Count::AskQueue)?;
        let state = contexts.get(&context).ok_or(trip::Count::AskQueue)?;
        // One that uses an IOSurface and names a compute state that never ran with nothing to make,
        // or is behind one that does, is left to its take, which reads whether a dispatch waits for
        // a make ([`super::prepass`], "Before the buffer is answered").
        if (taken || read().any(|(_, glance)| glance.order.is_some()))
            && !(read().filter(|(_, glance)| glance.computes))
                .all(|(_, glance)| state.try_all_dispatched(states_named(glance.ops)) == Some(true))
        {
            return Err(trip::Count::AskCompile);
        }
        let placed = state.try_with_live(queue, |entry| {
            let (ObjHandle::CommandQueue(_), Some(counts)) = (&entry.handle, &entry.queue) else {
                return 0;
            };
            let Some(mut kept) = counts.answered.try_lock() else {
                return 0;
            };
            // Placed and not begun: none, or the one before these alone, which its queue's thread
            // begins now, not among those in flight yet.
            let begins = kept.len() + usize::from(counts.begins.load(Ordering::Acquire));
            if begins != 0 && (taken || begins > 1 || kept.iter().any(|kept| !kept.taken)) {
                return 0;
            }
            if counts.held.load(Ordering::Acquire) != 0
                || counts.compiles()
                || counts.in_flight.load(Ordering::Acquire) + begins + count > TAKE_IN_FLIGHT_MAX
            {
                return 0;
            }
            for (i, (m, glance)) in read().enumerate() {
                let issue = || match glance.asks {
                    true => (shared.sequencer.issue_marked(context))
                        .map(|(mark, ticket)| (mark, Some(ticket))),
                    false => Some((shared.sequencer.mark(), None)),
                };
                let Some((turn, (mark, ticket))) = counts.lane.try_turn_with(issue) else {
                    return i;
                };
                let place = state.places.take();
                // Its place in the commit order is taken: a buffer that names it may take its own
                // ([`super::commit_order`]).
                counts.order.commit.begin(m.header.seqno);
                if glance.wanted {
                    want(m.header.seqno);
                }
                let record = RgfxCbSubmitted {
                    header: RgfxMsgHeader::of(
                        RGFX_EVT_CB_SUBMITTED,
                        size_of::<RgfxCbSubmitted>(),
                        m.header.seqno,
                    ),
                    cb_obj_id: m.cb_obj_id,
                };
                let posted = glance.asks && post(record.as_bytes());
                // Every buffer of the queue taken before it is begun, and counted among the owed
                // ([`Line::owes`]) where its record is still to come; one ahead of it here, or
                // begun now, may owe its own.
                let scheduled = posted
                    && i + begins == 0
                    && !counts.line.owes()
                    && post(scheduled_record(m.cb_obj_id, m.header.seqno).as_bytes());
                kept.push_back(Answered {
                    seqno: m.header.seqno,
                    cb_obj_id: m.cb_obj_id,
                    resets: shared.closed.resets(),
                    mark,
                    ranges,
                    ticket,
                    turn,
                    place,
                    posted,
                    scheduled,
                    taken,
                });
            }
            count
        });
        match placed {
            Some(placed) if placed > 0 => Ok(placed),
            _ => Err(trip::Count::AskQueue),
        }
    }
}

/// `handler`, which first lets the buffer's queue's surface timeline know it finished, where it
/// `signalled` it ([`super::surface_order`]), so a buffer decoded once its completion is posted
/// waits for nothing of it.
fn signalling(handler: CompletedHandler, signalled: Option<Signalled>) -> CompletedHandler {
    match signalled {
        None => handler,
        Some(signalled) => Box::new(move |info: CompletedInfo| {
            signalled.finished();
            handler(info);
        }),
    }
}

/// `handler`, a command buffer's submission handler, which first lets the buffer's place among its
/// queue's ordered buffers go where it holds one ([`Line`]); `None` where neither has anything to
/// do.
fn taken_with(
    handler: Option<ScheduledHandler>,
    ordered: Option<Arc<Held>>,
) -> Option<ScheduledHandler> {
    let Some(ordered) = ordered else {
        return handler;
    };
    Some(Box::new(move || {
        ordered.release();
        if let Some(handler) = handler {
            handler();
        }
    }))
}

/// `handler`, a command buffer's completion handler, which first lets the buffer's place among its
/// queue's ordered buffers go where it holds one and its submission handler did not run
/// ([`Line`]).
fn completed_with(handler: CompletedHandler, ordered: Option<Arc<Held>>) -> CompletedHandler {
    match ordered {
        None => handler,
        Some(ordered) => Box::new(move |info: CompletedInfo| {
            ordered.release();
            handler(info);
        }),
    }
}

/// The encoder the walk currently holds open, one at a time, between an
/// `ENCODER_BEGIN_*` and the matching `ENCODER_END`.
pub(super) enum OpenEncoder<P: Platform> {
    /// A render encoder, and what its ops' checks read of its pass.
    Render(P::RenderEncoder, render::PassFacts),
    /// A compute encoder, and its slots that hold an object whose create the host refused.
    Compute(P::ComputeEncoder, refused::Marks),
    Blit(P::BlitEncoder),
    /// A video encoder: its session's work, placed in the command buffer itself; its hold lets
    /// the session go on the video worker ([`video::SessionHold`]).
    Video(video::SessionHold<P>),
    /// An encoder of the op group, skipped whole: its pass named an object whose create the host
    /// refused (an attachment, a video session), or the platform made no encoder of it
    /// ([`unmade`]). No platform encoder is open, and its ops up to its end are dropped
    /// ([`refused`]).
    Skipped(u16),
}

/// Whether Metal takes `positions` as a pass's sample positions, where `makes` answers whether
/// the device makes textures of a sample count. Metal's `setSamplePositions:count:` fails an
/// assertion at a count other than 2, 4 or 8 and at a coordinate outside [0, 1), and its render
/// pass validation at a count the device makes no texture of (measured on the M3 Max, macOS 27:
/// 8 there, whatever the attachments' sample count). Either ends the host's process, on the
/// Vulkan platform at the encoder's creation; the bundle sends none of them (its device answers
/// the host's sample counts, an arm64 guest's without those an Apple silicon Mac makes no texture
/// of, `device_info`'s `lane_sample_counts`, and the guest's own descriptor asserts at the rest),
/// so a pass that holds one faults.
fn sample_positions_taken(positions: &[MtlSamplePosition], makes: impl Fn(u32) -> bool) -> bool {
    let count = positions.len();
    matches!(count, 2 | 4 | 8)
        && makes(count as u32)
        && positions
            .iter()
            .all(|p| (0.0..1.0).contains(&p.x) && (0.0..1.0).contains(&p.y))
}

/// Whether a device of `caps` makes textures of `count` samples (`supportsTextureSampleCount:`).
fn makes_sample_count(caps: &DeviceCaps, count: u32) -> bool {
    SAMPLE_COUNTS
        .iter()
        .zip(&caps.sample_counts)
        .any(|(&n, makes)| n == u64::from(count) && matches!(makes, Ok(true)))
}

impl<P: Platform> GraphicsDecoder<P> {
    /// Carries out one `COMMAND_BUFFER` message (`decode`'s
    /// [`RGFX_CMD_COMMAND_BUFFER`](reims_vgpu_graphics::wire::RGFX_CMD_COMMAND_BUFFER)
    /// arm): opens a command buffer on the named queue, walks the op stream, and
    /// commits with a completion handler, which holds `drain` (its context's) until it has run.
    /// The tests' way: the device begins a buffer on its queue's service thread and walks it on
    /// its lane (`GraphicsControl::begin_command_buffer`). The IOSurfaces whose device caches it
    /// uses (its `SURFACE_USE` ops) are filled first where they hold an older generation, and it
    /// signals its queue's end event for their later copies ([`super::surface_cache`]). A buffer that asks for its `CB_SUBMITTED` and waits for nothing
    /// but fills made at its begin gets it before them and the walk, and its `CB_SCHEDULED` there
    /// too where none begun before it on its queue owes its own ([`Begun::post_at_take`]); any
    /// other at its scheduling.
    pub(super) fn decode_command_buffer(
        &self,
        device: &P::Device,
        message: &[u8],
        drain: Option<Arc<Drain>>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        let begun = self.begin_command_buffer(device, message, drain);
        // However far its begin got, a buffer that names it waits for it no more than its
        // prepared mark ([`super::commit_order::Until::Prepared`]).
        self.note_prepared();
        let begun = match begun? {
            Ok(begun) => begun,
            Err(e) => return Ok(Err(e)),
        };
        // Submitted and scheduled at once where it asks, unless it waits (for an event, or for a
        // deferred copy of a device cache) or a buffer before it on its queue does: then at its
        // scheduling; and scheduled at its take only where no buffer before it on its queue owes
        // its scheduling. Its begin posted them before its fills where it gets them here.
        // Its ticket in the commit order is issued first, so a buffer its process sends after the
        // answer is committed after this one ([`super::sequencer`]).
        if begun.posts_at_take() {
            self.issue_ticket();
            begun.post_at_take();
        }
        self.finish_command_buffer(device, message, begun)
    }

    /// Issues the message's command buffer its ticket in the commit order, before its
    /// `CB_SUBMITTED` is posted at its take ([`super::sequencer`]), where it holds none yet (one
    /// answered on a doorbell's thread holds the answer's).
    fn issue_ticket(&self) {
        if self.ticket.borrow().is_some() {
            return;
        }
        *self.ticket.borrow_mut() = self.shared.sequencer.issue(self.context, false);
    }

    /// The command buffer is committed (`committed`), or its message ends with it uncommitted: an
    /// ask of its `CB_SCHEDULED` gives its ticket back, and posts the record from now on only
    /// where it was committed ([`Askable`]).
    pub(super) fn end_ask(&self, committed: bool) {
        if let Some(asked) = self.asked.borrow_mut().take() {
            asked.end(committed);
        }
    }

    /// A `SCHEDULED_ASK` on the ring of queue `queue_obj_id`, taken by its service thread: a
    /// thread of the queue's process waits for the queue's command buffer `cb_obj_id`, at
    /// `cb_seqno`, to be scheduled. Where neither it nor one before it on its queue still waits for
    /// an event or a deferred copy, the records they owe are posted ([`Line::ask`]); any other
    /// buffer is scheduled as it would have been.
    pub(crate) fn ask_scheduled(&self, queue_obj_id: u64, cb_seqno: u64, cb_obj_id: u64) {
        let Some(counts) = self.queue_counts(queue_obj_id) else {
            return;
        };
        (counts.line).ask(cb_seqno, cb_obj_id, &self.shared.sequencer);
    }

    /// The command buffer's turn in the lane of the queue whose counts are `counts`
    /// ([`super::lane`]).
    fn turn_on(counts: &QueueCounts) -> Option<Turn> {
        counts.lane.turn(false)
    }

    /// What the answer on a doorbell's thread took for the `COMMAND_BUFFER` `message` of the
    /// queue whose counts are `counts`, where it answered it, or gave it its place ahead of the
    /// one it answered ([`Answered`]), taken off the queue.
    /// One kept for another buffer, or from before a reset of the device, is let go of, with those
    /// kept behind it: the
    /// answer is of the buffers at the head of its queue's ring, so no buffer of the queue is begun
    /// between it and their begins.
    fn answered_for(&self, counts: &QueueCounts, message: &[u8]) -> Option<Answered> {
        let mut kept = counts.answered.lock();
        let answered = kept.pop_front()?;
        let same = read::<RgfxCommandBuffer>(message)
            .is_some_and(|m| m.header.seqno == answered.seqno && m.cb_obj_id == answered.cb_obj_id);
        if same && answered.resets == self.shared.closed.resets() {
            counts.begins.store(true, Ordering::Release);
            return Some(answered);
        }
        let behind = std::mem::take(&mut *kept);
        drop(kept);
        drop((answered, behind));
        None
    }

    /// Begins the `COMMAND_BUFFER` `message` a queue's service thread takes off the ring of the
    /// queue `queue`, as [`Self::decode_command_buffer`] carries it out up to its walk, which
    /// [`Self::finish_command_buffer`] does on the queue's lane ([`super::lane`]). Its turn in the
    /// lane is taken first, after its drain and before anything of it can fail, so its commit,
    /// its stand-in's or the failure posted for it comes in the order the queue's buffers were
    /// taken: the turn, the mark and the ticket the answer on a doorbell's thread took for it,
    /// where it was answered there ([`Answered`]). A context closed before the buffer came gets
    /// [`DecodeError::ContextClosed`], with no turn taken; and where it gets its
    /// `CB_SUBMITTED` or its `CB_SCHEDULED` at its take, they are posted here, once its ticket in
    /// the commit order is issued, unless the answer posted them ([`Begun::post_at_take`]). Where
    /// the rest of its work goes to the lane (`to_lane`), the lane's idle thread is woken for it
    /// once its turn is taken ([`Lane::expect`]), so it wakes during the rest of the begin.
    pub(crate) fn begin_taken(
        &mut self,
        device: &P::Device,
        message: &[u8],
        queue: Option<u64>,
        to_lane: bool,
    ) -> RaiseResult<Result<Begun<P>, DecodeError>> {
        self.end_message();
        let drain = self.command_buffer_drain();
        if drain.is_none() && self.context_closed() {
            return Ok(Err(DecodeError::ContextClosed));
        }
        if let Some(counts) = queue.and_then(|queue| self.queue_counts(queue)) {
            match self.answered_for(counts, message) {
                Some(answered) => {
                    self.mark.set(Some(answered.mark));
                    self.ranges.set(Some(answered.ranges));
                    *self.ticket.borrow_mut() = answered.ticket;
                    *self.turn.borrow_mut() = Some(answered.turn);
                    *self.place.borrow_mut() = Some(answered.place);
                    self.posted_at_doorbell.set(answered.posted);
                    self.scheduled_at_doorbell.set(answered.scheduled);
                }
                None => *self.turn.borrow_mut() = Self::turn_on(counts),
            }
            if to_lane {
                counts.lane.expect();
            }
            // Its queue's commit marks rise to it, in its turn, whether it is committed, stood in
            // for or fails, however little of its message can be read ([`super::commit_order`]).
            if let Some(h) = read::<RgfxMsgHeader>(message) {
                *self.committed.borrow_mut() = Some((Arc::clone(&counts.order), h.seqno));
            }
        }
        let begun = self.begin_command_buffer(device, message, drain);
        if let Some(counts) = queue.and_then(|queue| self.queue_counts(queue)) {
            counts.begins.store(false, Ordering::Release);
        }
        // However far its begin got, a buffer that names it waits for it no more before its own
        // begin, only before its commit ([`super::commit_order`]); and one whose `SURFACE_ORDER`
        // names it waits no more than its prepared mark ([`Until::Prepared`]).
        self.note_begun();
        self.note_prepared();
        let begun = match begun? {
            Ok(begun) => begun,
            Err(e) => return Ok(Err(e)),
        };
        if begun.posts_at_take() {
            self.issue_ticket();
            begun.post_at_take();
        }
        Ok(Ok(begun))
    }

    /// Waits, with no lock held, for the turns in its queue's lane before the command buffer's
    /// (one taken before it), where it has one ([`super::lane`]), as a wait of its lane's job
    /// ([`Self::waiting`]).
    pub(crate) fn wait_turn(&self) {
        if let Some(turn) = self.turn.borrow().as_ref() {
            turn.lane().waiting(|| turn.wait());
        }
    }

    /// Runs `wait`, a wait of the command buffer's for what is committed before it, where it has a
    /// turn in its queue's lane as a wait of the lane's job ([`Lane::waiting`]): the lane starts
    /// its next buffer's walk meanwhile.
    pub(crate) fn waiting<R>(&self, wait: impl FnOnce() -> R) -> R {
        match self.lane() {
            Some(lane) => lane.waiting(wait),
            None => wait(),
        }
    }

    /// Whether the command buffer's turn in its queue's lane is next ([`Turn::is_next`]), so that
    /// it waits for no buffer of its queue; true where it has no turn.
    pub(crate) fn turn_is_next(&self) -> bool {
        self.turn.borrow().as_ref().is_none_or(Turn::is_next)
    }

    /// How many idle threads of queue `queue`'s lane a job woke as it came, how many a begin woke
    /// for a job about to come ([`Lane::expect`]), and how many wait for a job; `None` where
    /// `queue` is no command queue the current context may name (for the tests).
    #[cfg(test)]
    pub(crate) fn lane_wakes(&self, queue: u64) -> Option<(usize, usize, usize)> {
        let lane = &self.queue_counts(queue)?.lane;
        Some(lane.wakes())
    }

    /// The lane of the command buffer's queue, where it was given a turn there.
    pub(crate) fn lane(&self) -> Option<Arc<Lane>> {
        self.turn
            .borrow()
            .as_ref()
            .map(|turn| Arc::clone(turn.lane()))
    }

    /// The command buffer's turn in its queue's lane, taken out of the handle, so the caller lets
    /// go of the rest of what the message holds and keeps its place in its queue's order (a
    /// failure it posts after).
    pub(crate) fn take_turn(&mut self) -> Option<Turn> {
        self.turn.get_mut().take()
    }

    /// Waits, with no lock held, until each buffer of another queue that `order`, the
    /// `SURFACE_ORDER` of the buffer `m`, names and the host has not walked yet is prepared
    /// ([`Until::Prepared`]), or its queue or `m`'s ends, or the device resets
    /// ([`super::surface_order::SurfaceOrder::unwalked`]; the module doc of `surface_order`, "A
    /// buffer named before the host walks it"): counted, with the longest. One that stands is
    /// said in the log ([`OpenWait`]).
    fn wait_for_unwalked(&self, m: &RgfxCommandBuffer, order: &[RgfxSurfaceOrderWait]) {
        let (queue, seqno) = (m.queue_obj_id, m.header.seqno);
        let unwalked = (self.shared.surface_order.lock()).unwalked(queue, order.iter().copied());
        if unwalked.is_empty() {
            return;
        }
        let after: Vec<(Arc<Marks>, u64)> = (unwalked.iter())
            .map(|(_, marks, s)| (Arc::clone(marks), *s))
            .collect();
        let own = self.queue_counts(queue).map(|c| Arc::clone(&c.order));
        let clock = self.shared.platform.clock();
        let start = clock.now_mono();
        let what = "surface-order-begin";
        let mut open = OpenWait::new(what);
        let mut slept = |_: usize| {
            if !open.due() {
                return;
            }
            let waits: Vec<String> = (unwalked.iter())
                .filter(|(_, marks, s)| !marks.commit.reached(*s, Until::Prepared))
                .map(|(q, marks, s)| {
                    let (taken, committed, _) = marks.progress();
                    format!(
                        "queue {q:#x}'s buffer {s} (the host took that queue's buffers through \
                         {taken} and committed them through {committed})"
                    )
                })
                .collect();
            open.say(format!(
                "queue {queue:#x}'s buffer {seqno} waits at its begin for {}",
                waits.join(", ")
            ));
        };
        let cancel = &self.shared.commit_cancel;
        let until = (Until::Prepared, what);
        let waited =
            super::commit_order::wait_telling(&after, own.as_deref(), cancel, until, &mut slept);
        let took = clock.now_mono().saturating_duration_since(start);
        if waited.slept {
            self.shared.surface_order.lock().begin_waited(took);
        }
    }

    /// Holds the command buffer `m`, whose stream is `take`, at its begin until the decodes it
    /// comes after whose pictures land by the host's own work have their pictures' planes said
    /// written: the buffers of other queues its `SURFACE_ORDER` names, and the decodes completed
    /// ahead of their ends whose outputs it uses ([`super::surface_order::SurfaceOrder::after_decodes`];
    /// the module doc of `surface_order`, "A buffer named after a decode whose planes are not yet
    /// said written"). With no lock held, on its queue's thread: first until each such buffer
    /// its ring published is prepared (`Until::Prepared`), a buffer holding video work, or
    /// behind it, only once committed, so its walk has kept its decodes
    /// ([`super::surface_order::Marks::landing`]); then until each decode kept of it has its value
    /// signalled by its session; or until the queue waited for or `m`'s ends, or the device
    /// resets. Nothing times it out. Counted where it waited, with the longest; one that stands is
    /// said in the log ([`OpenWait`]).
    fn hold_for_decodes(&self, m: &RgfxCommandBuffer, take: &Take) {
        let (queue, seqno) = (m.queue_obj_id, m.header.seqno);
        let blocks = take.uses.iter().map(|u| u.block_offset);
        let ahead = self.shared.completed_ahead.decodes_for(queue, blocks);
        let named = take.order.iter().flatten().copied();
        let after = (self.shared.surface_order.lock()).after_decodes(queue, named.chain(ahead));
        if after.is_empty() {
            return;
        }
        let own = self.queue_counts(queue).map(|c| Arc::clone(&c.order));
        let cancel = &self.shared.commit_cancel;
        let begun = cancel.now();
        let clock = self.shared.platform.clock();
        let start = clock.now_mono();
        let what = "surface-order-decode";
        let mut open = OpenWait::new(what);
        let mut tell = |_: usize| {
            if !open.due() {
                return;
            }
            let waits: Vec<String> = (after.iter())
                .filter_map(|(q, marks, s, _)| {
                    if !marks.commit.committed_through(*s) {
                        let (taken, committed, _) = marks.progress();
                        return Some(format!(
                            "queue {q:#x}'s buffer {s}, not yet committed (the host took that \
                             queue's buffers through {taken} and committed them through \
                             {committed})"
                        ));
                    }
                    let values: Vec<String> = (marks.landings_at(*s).iter())
                        .map(|l| l.value().to_string())
                        .collect();
                    (!values.is_empty()).then(|| {
                        format!(
                            "queue {q:#x}'s buffer {s}'s decodes, whose sessions have not \
                             signalled {} (their pictures' planes not yet said written)",
                            values.join(", ")
                        )
                    })
                })
                .collect();
            open.say(format!(
                "queue {queue:#x}'s buffer {seqno} is held at its begin for {}",
                waits.join("; ")
            ));
        };
        // First, each buffer its ring published that is not yet prepared: its walk keeps its
        // decodes before its commit raises its queue's mark, and a buffer up to which its queue
        // holds a video op uncommitted is prepared only by its commit
        // ([`super::commit_order::CommitMark::prepare`]); one prepared holds no decode to keep.
        let uncommitted: Vec<(Arc<Marks>, u64)> = (after.iter())
            .filter(|(_, marks, s, published)| {
                *published && !marks.commit.reached(*s, Until::Prepared)
            })
            .map(|(_, marks, s, _)| (Arc::clone(marks), *s))
            .collect();
        let until = (Until::Prepared, what);
        let waited = super::commit_order::wait_telling(
            &uncommitted,
            own.as_deref(),
            cancel,
            until,
            &mut tell,
        );
        // Then each decode kept of those committed whose value has not come.
        let planes = !waited.cut_short
            && Self::wait_for_planes(
                (after.iter()).filter(|(_, marks, s, _)| marks.commit.committed_through(*s)),
                |marks| {
                    marks.commit.has_ended()
                        || own.as_ref().is_some_and(|own| own.commit.has_ended())
                        || cancel.cut_since(begun)
                },
                || tell(0),
            );
        let slept = waited.slept || planes;
        let took = clock.now_mono().saturating_duration_since(start);
        if slept {
            (self.shared.surface_order.lock()).landing_held(took, planes);
        }
    }

    /// Waits on the CPU, in slices, until each decode kept of the buffers `after` has its value
    /// signalled by its session, its picture's planes said written, or until `ended` of the
    /// buffer's queue's marks says that no wait for it is owed any more, which ends the whole wait;
    /// `tell` runs after each slice. Whether it waited for any.
    fn wait_for_planes<'a>(
        after: impl Iterator<Item = &'a (u64, Arc<Marks>, u64, bool)>,
        ended: impl Fn(&Marks) -> bool,
        mut tell: impl FnMut(),
    ) -> bool {
        let mut waited = false;
        for (_, marks, s, _) in after {
            for landing in marks.landings_at(*s) {
                if landing.over() {
                    continue;
                }
                waited = true;
                let began = reims_vgpu_vulkan::core::long_waits::begin();
                let mut cut = false;
                while !cut && !landing.wait(LANDING_WAIT_SLICE_MS) {
                    cut = ended(marks);
                    tell();
                }
                began.end("surface-order-planes");
                if cut {
                    return true;
                }
            }
        }
        waited
    }

    /// Holds this thread, which is about to have the device cache of the block at `block` copied
    /// into its pages (a lock's download, a release, the block named again), until the decode
    /// completed ahead of its end whose output lies there has its picture's planes said written
    /// ([`super::surface_order`], "A copy into the pages after a decode completed ahead"): the
    /// copy's command buffer, committed before that, would copy the picture the planes held
    /// before. No lock is held. It ends as the decode's queue does, or as the device resets, and
    /// is counted, with the longest; where no decode is out ahead it is an atomic load.
    pub(super) fn settle_decode(&self, block: u64) {
        if !self.shared.completed_ahead.any() {
            return;
        }
        // No queue is 0, so the decode is another queue's whichever it is.
        let ahead = (self.shared.completed_ahead).decodes_for(0, std::iter::once(block));
        if ahead.is_empty() {
            return;
        }
        let after = (self.shared.surface_order.lock()).after_decodes(0, ahead.into_iter());
        let cancel = &self.shared.commit_cancel;
        let begun = cancel.now();
        let clock = self.shared.platform.clock();
        let start = clock.now_mono();
        let mut open = OpenWait::new("surface-copy-decode");
        // The completion that has the guest ask came after the decode's walk, which kept it, so
        // the buffer's commit is not waited for.
        let waited = Self::wait_for_planes(
            after.iter(),
            |marks| marks.commit.has_ended() || cancel.cut_since(begun),
            || {
                if open.due() {
                    open.say(format!(
                        "a copy of the block at {block:#x}'s device cache into its pages is held \
                         for a decode whose picture's planes are not yet said written"
                    ));
                }
            },
        );
        if waited {
            let took = clock.now_mono().saturating_duration_since(start);
            (self.shared.surface_order.lock()).copy_held(took);
        }
    }

    /// Begins the `COMMAND_BUFFER` `message`, whose completion handler will hold `drain`: opens a
    /// command buffer on the named queue, readies the device caches its `SURFACE_USE` ops use
    /// (filling each that holds an older generation), has it wait on the GPU for the buffers of
    /// other queues its `SURFACE_ORDER` names that have not finished, once those the host had
    /// not walked are prepared ([`Self::wait_for_unwalked`]), and makes its
    /// `CB_SUBMITTED` and, where it waits for an event or a deferred copy of a cache, its hold of
    /// its queue ([`Begun`]); where it gets its records at its take, they are posted before its
    /// fills, its ticket in the commit order issued first
    /// ([`super::surface_cache::Caches::before_answering`]).
    pub(crate) fn begin_command_buffer(
        &self,
        device: &P::Device,
        message: &[u8],
        drain: Option<Arc<Drain>>,
    ) -> RaiseResult<Result<Begun<P>, DecodeError>> {
        // Only a shared event has a value the host can see. A private event, one the
        // host refused and a bad reference all keep the wait outstanding.
        let reached = |op: RgfxOpEvent| match self.named(op.event_obj_id) {
            Some(ObjHandle::SharedEvent(event)) => event.signaled_value() >= op.value,
            _ => false,
        };
        // Asked of the table as it is, no view of it taken for the look, and only where a
        // buffer's answer may wait for a make; a table another thread holds counts as never ran.
        let may_wait = self.hold_for_makes.get();
        let context = std::cell::OnceCell::new();
        let ran = |state: u64| {
            let of = || self.context.and_then(|context| self.context_state(context));
            !may_wait
                || (context.get_or_init(of).as_ref()).is_some_and(|context| {
                    context.try_all_dispatched(std::iter::once(state)) == Some(true)
                })
        };
        // The op stream follows the fixed part. `op_bytes` must count all of it.
        let parsed = read::<RgfxCommandBuffer>(message)
            .and_then(|m| ops_of(message, &m).map(|ops| (m, ops, take(ops, reached, ran))));
        // Whether its queue's prepared mark waits for its commit ([`Self::note_prepared`]).
        self.walks_video
            .set(parsed.as_ref().is_some_and(|(_, _, take)| take.video));
        // One that wants its `CB_SCHEDULED` raised tells its queue's ring before the record can
        // be posted ([`Take::wanted`]); told again after an answer on a doorbell's thread told
        // it, which raises nothing more.
        if let Some((m, _, take)) = &parsed
            && take.wanted
            && let Some(wanted) = &self.sinks.wanted
        {
            wanted(m.header.seqno);
        }
        // Past a recovery of the device, its process's two-copy `Managed` textures have their GPU
        // copies filled again first, before anything of the buffer reaches the platform
        // ([`GraphicsDecoder::refill_managed`]).
        if let Some((m, _, _)) = &parsed {
            self.refill_managed(device, context_of(m.queue_obj_id));
        }
        // The buffers of other queues its `SURFACE_ORDER` names that the host has not walked yet
        // are prepared before it begins, before its uses count among a device cache's users and
        // before it takes its ticket ([`Self::wait_for_unwalked`]).
        if let Some((m, _, take)) = &parsed
            && let Some(order) = take.order.as_deref()
        {
            self.wait_for_unwalked(m, order);
        }
        // Then the decodes it comes after whose pictures land by the host's own work: until their
        // planes are said written, so it is committed after the platform's acquire of what the
        // landing wrote ([`Self::hold_for_decodes`]). Not where an answer on a doorbell's thread
        // took its ticket already, which answers no buffer such a decode holds.
        if let Some((m, _, take)) = &parsed
            && self.mark.get().is_none()
            && (take.order.is_some() || !take.uses.is_empty())
        {
            self.hold_for_decodes(m, take);
        }
        // The buffers of its process's other queues it is committed after, as its `COMMIT_ORDER`
        // names them ([`super::commit_order`]).
        if let Some((m, _, take)) = &parsed
            && !take.commit_after.is_empty()
        {
            *self.commit_after.borrow_mut() = (self.shared.surface_order.lock())
                .commit_after(m.queue_obj_id, take.commit_after.iter().copied());
        }
        // It is committed after every buffer answered `CB_SUBMITTED` before now, and after its
        // context's range messages that came before now; and, before it takes that place, the
        // buffers it is committed after have taken theirs, so none of them waits for its ticket
        // or a later one ([`super::commit_order`]). An answer on a doorbell's thread took it
        // where they had.
        if self.mark.get().is_none() {
            let after = self.commit_after.borrow();
            if !after.is_empty() {
                let own = (self.committed.borrow().as_ref()).map(|(marks, _)| Arc::clone(marks));
                let cancel = &self.shared.commit_cancel;
                super::commit_order::wait(&after, own.as_deref(), cancel, Until::Begun);
            }
            self.mark.set(Some(self.shared.sequencer.mark()));
            let context = parsed
                .as_ref()
                .and_then(|(m, _, _)| self.context_state(context_of(m.queue_obj_id)));
            *self.place.borrow_mut() = context.map(|context| context.places.take());
        }
        if self.ranges.get().is_none() {
            let asked = (self.context)
                .and_then(|context| self.shared.sequencer.ranges_asked(context, false))
                .flatten();
            self.ranges.set(Some(asked));
        }
        let Some((m, _, take)) = parsed else {
            return Ok(Err(DecodeError::Malformed));
        };
        // Before anything of it names a texture: the textures its process's buffers before it gave
        // one of the platform's own, and those it gives one itself ([`super::own_copy`]).
        let waiting = self.decide_own_copies(device, m.queue_obj_id, take.pending_wait);
        // The queue the buffer runs on; a missing or wrong-kind queue is a
        // message-level bad reference (the op stream has not started).
        let Some(ObjHandle::CommandQueue(queue)) = self.named(m.queue_obj_id) else {
            return Ok(Err(DecodeError::BadReference));
        };
        let Some(counts) = self.queue_counts(m.queue_obj_id) else {
            return Ok(Err(DecodeError::BadReference));
        };
        // Counted where its process holds an escaped buffer over a copy of its pages, which the
        // runtime brings up to date at its commit ([`super::escape`]).
        self.escaped_copy_commit(context_of(m.queue_obj_id));
        // The bytes it wrote in its `Managed` chunks reach their GPU copies by its commit, before
        // its work, as a range message of each before it would bring them.
        let uploaded = self.uploads_written(&take.written);
        // Refused, the refills its uses ask, which the guest asks once, are owed to the next.
        let Some(cb) = queue.command_buffer() else {
            self.surface_caches.lost_refills(&take.uses);
            return Ok(Err(DecodeError::Refused));
        };
        // Its commits, and its parts', bring up to date its process's escaped copies, which its
        // work may reach through memory with no use naming them ([`super::escape`]).
        if let Some(escapes) = self.escapes(context_of(m.queue_obj_id)) {
            cb.reaches_escaped(&escapes);
        }
        self.seed_own_copies(&cb);
        // A lost device names it, and the first pipeline states its encoders set, where it loses
        // it in flight ([`WorkNames`]).
        let work_names = Arc::new(WorkNames::new(m.cb_obj_id));
        cb.names_work(&work_names);
        // Those bytes start for the GPU now, where they are many, rather than after its walk.
        let early_copy = self.copy_uploads_early(
            queue,
            counts,
            (&take.written, uploaded),
            &work_names,
            drain.as_ref(),
        );
        super::work::command_buffer(self.context);
        let in_flight = InFlight::new(&counts.in_flight, &counts.out, &self.shared.stands);
        // Its queue's commit marks rise to it, where its begin on a queue's service thread did
        // not note it already: begun now, and committed as the message ends
        // ([`super::commit_order`]).
        if self.committed.borrow().is_none() {
            *self.committed.borrow_mut() = Some((Arc::clone(&counts.order), m.header.seqno));
            self.note_begun();
        }
        self.walk_queue.set(m.queue_obj_id);
        // Each block it uses as its `SURFACE_PAGES` left it ([`super::surface_pages`]).
        for u in &take.uses {
            self.settle_surface(u.block_offset);
        }
        // What its work reaches of the caches beyond its uses: a decode's new output takes its
        // first fill as met, where the buffer holds no other work, and the caches' buffers its
        // video ops read or write take the pages first ([`Reach`]).
        let reach = Reach {
            context: self.context,
            work: take.work,
            video: take.video,
            decoded: match take.work {
                true => Vec::new(),
                false => self.decoded_whole(&take.decodes),
            },
            named: self.video_named(&take.decodes, &take.encodes),
        };
        let submitted = self.submitted(m.cb_obj_id, m.header.seqno, take.asks);
        // Owed by its queue from now until it is posted, after every buffer begun before it.
        let (scheduled, first) = self
            .scheduled(m.cb_obj_id, m.header.seqno, Some(&counts.line))
            .map_or((None, false), |(s, first)| (Some(s), first));
        // Where it gets its records at its take, they are posted before the fills its uses need,
        // once its ticket in the commit order is issued: a fill the host makes at once waits for
        // nothing of the guest's to come, so it holds back none of them, as a GPU wait for a
        // buffer of another queue does not ([`Begun::submitted_at_take`]). Only a buffer that
        // follows a deferred copy of a cache waits for buffers begun before it, which may wait
        // for the guest; the caches answer no such buffer here.
        // One that uses an IOSurface and waits for a pipeline's compile, its own or that of a
        // buffer before it on its queue, waits as one does for an event (the module doc,
        // "Submission").
        // Where it sets a compute state that never ran, its dispatches are read for one whose
        // pipeline is not made: it is counted among those buffers here, before they are asked for.
        // One that uses no IOSurface is answered either way: it is counted unread, for those that
        // use one behind it, and read where any buffer is.
        let dispatches = take.unrun.then(|| {
            let read = take.order.is_some().then(|| self.prepass(message));
            let unmade = read.as_ref().is_none_or(|read| read.unmade);
            (read, unmade.then(|| Arc::clone(&counts.compiling)))
        });
        let compiles = take.order.is_some() && counts.compiles();
        let waits = take.pending_wait || compiles;
        let early = submitted.is_some() && !waits && counts.held.load(Ordering::Acquire) == 0;
        let mut answer = || {
            self.issue_ticket();
            if let Some(submitted) = &submitted {
                submitted.post();
            }
            if first && let Some(scheduled) = &scheduled {
                scheduled.post();
            }
        };
        let answer = early.then_some(&mut answer as &mut dyn FnMut());
        let super::surface_cache::Begin {
            follows,
            failure,
            uses,
            counted,
            ..
        } = (self.surface_caches)
            .before_answering(device, &cb, &take.uses, &reach, answer)
            .inspect_err(|_| self.surface_caches.lost_refills(&take.uses))?;
        // The buffers of other queues it runs after, on the GPU, kept for the work the host starts
        // off it (`surface_order`): those its op names, and the decodes completed ahead of their
        // ends whose outputs it uses, which the guest's slots no longer name.
        let kept = &self.shared.completed_ahead;
        let order_waits = if take.order.is_some() || (kept.any() && !take.uses.is_empty()) {
            let now = self.shared.platform.clock().now_mono();
            let blocks = take.uses.iter().map(|u| u.block_offset);
            let ahead = kept.waits_for(m.queue_obj_id, blocks, now);
            if take.order.is_some() || !ahead.is_empty() {
                (self.shared.surface_order.lock()).before(
                    device,
                    m.queue_obj_id,
                    &cb,
                    (take.order.as_deref(), &ahead),
                    kept,
                    now,
                )?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let waits_for_order = !order_waits.is_empty();
        *self.order_waits.borrow_mut() = order_waits;
        // Those GPU waits hold back none of its records, nor its queue ([`Line`]), and nor do the
        // fills of caches made at its begin: only an event's wait, or a deferred copy's, does.
        let (behind, held, whole) = hold(counts, follows || take.pending_wait, compiles);
        drop(waiting);
        // A decode alone over device caches may post its completion at its decode.
        let ahead = (ahead_at_decode(&take))
            .filter(|_| uses.is_some() && self.sinks.ahead.is_some())
            .map(|(luma, chroma)| self.decode_blocks(luma, chroma))
            .filter(|blocks| !blocks.is_empty());
        let begun = Begun {
            queue_obj_id: m.queue_obj_id,
            cb_obj_id: m.cb_obj_id,
            seqno: m.header.seqno,
            cb,
            in_flight,
            uses,
            counted,
            failure,
            order: take.order.is_some(),
            marks: Arc::clone(&counts.order),
            waits_for_order,
            line: Arc::clone(&counts.line),
            rate: Arc::clone(&counts.rate),
            submitted,
            scheduled,
            first,
            held,
            behind,
            whole,
            drain,
            ordered: take.video,
            completions: Arc::clone(&counts.completions),
            ahead,
            computes: take.computes,
            read: dispatches,
            may_deal: take.may_deal(),
            work_names,
            early_copy,
            filled: !take.uses.is_empty() || waits_for_order || !self.seeds.is_empty(),
            early: None,
        };
        // A thread of its process that waits for it, or for a buffer behind it on its queue, to be
        // scheduled may ask for its record from now.
        if let Some(asking) = begun.asking() {
            let askable = Arc::new(Askable {
                seqno: m.header.seqno,
                cb_obj_id: m.cb_obj_id,
                context: self.context,
                state: Mutex::new(asking),
            });
            counts.line.askable(Arc::clone(&askable));
            *self.asked.borrow_mut() = Some(askable);
        }
        // cbbegun: queue, seqno: its begin is done, on the thread that began it (its queue's
        // service thread), before its walk there or on its lane (`cenc`)
        reims_vgpu_vulkan::core::trace::event("cbbegun", &[m.queue_obj_id, m.header.seqno]);
        Ok(Ok(begun))
    }

    /// Finishes the `COMMAND_BUFFER` `message` that `begun` began: walks its op stream into its
    /// command buffer, has it signal its queue's surface timeline where it is to
    /// ([`Self::order_signal`]), ends its use of the device caches, and commits it with its
    /// submission and completion handlers.
    pub(crate) fn finish_command_buffer(
        &self,
        device: &P::Device,
        message: &[u8],
        begun: Begun<P>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        let Begun {
            queue_obj_id,
            cb_obj_id,
            seqno,
            cb,
            in_flight,
            uses,
            counted,
            failure,
            order,
            marks,
            waits_for_order,
            line,
            rate,
            submitted,
            scheduled,
            held,
            behind,
            whole,
            drain,
            ordered,
            completions,
            ahead,
            may_deal,
            work_names,
            early_copy,
            filled,
            computes,
            early,
            ..
        } = begun;
        // Its walk notes the first pipeline states its encoders set in its names
        // ([`Self::pipeline_set`]).
        *self.work_names.borrow_mut() = Some(Arc::clone(&work_names));
        // Its video ops' waits on the CPU wait for no copy of a cache asked after its begin
        // ([`Self::wait_for_cache`]).
        self.walk_counted.set(counted);
        // Its encodes read the pages of the blocks its begin left their caches' fills owed for
        // ([`Self::plane_from_pages`]).
        *self.walk_pages.borrow_mut() =
            (uses.as_ref()).map_or_else(Vec::new, |uses| uses.pages_read().to_vec());
        let Some(ops) = read::<RgfxCommandBuffer>(message).and_then(|m| ops_of(message, &m)) else {
            return Ok(Err(DecodeError::Malformed));
        };
        // cenc: queue, seqno, its op bytes, then its ops, encoders, dispatches, fence updates and
        // fence waits ([`walk_counts`]): its walk's start, on the thread that walks it and commits
        // it, whose `cbcommit`s up to its `cbwalked` are its parts'
        if reims_vgpu_vulkan::core::trace::on() {
            let [n, encoders, dispatches, updates, waits] = walk_counts(ops);
            reims_vgpu_vulkan::core::trace::event(
                "cenc",
                &[
                    queue_obj_id,
                    seqno,
                    ops.len().to_u64(),
                    n,
                    encoders,
                    dispatches,
                    updates,
                    waits,
                ],
            );
        }
        // A structural malformation in the stream stops the walk and is reported;
        // everything else faults the exec and propagates.
        let mut events = EventOps::default();
        if ordered {
            self.wait_turn();
        }
        // What is recorded of its pieces ([`super::early`]), its command buffer the buffer's from
        // here on; its begin's, where that holds anything, goes ahead of it as a part of its own.
        self.pieces_held.set(early.is_some());
        let inspect = early.is_none()
            && !filled
            && early_copy.is_none()
            && uses.is_none()
            && !ordered
            && !order
            && !whole
            && !behind
            && held.is_none()
            && !waits_for_order
            && failure == Failure::None;
        // Recorded again, ahead of its own ops, where a texture was changed since.
        let again = (early.as_ref()).and_then(|early| early.outdated(self.own_changes.get()));
        let again = again.map(|first| [&first, ops].concat());
        let ops = again.as_deref().unwrap_or(ops);
        let mut recorded = early.and_then(|early| early.finish());
        let mut cb = cb;
        let mut ahead_of_pieces = None;
        if let Some(recorded) = recorded.as_mut() {
            match recorded.fault.take() {
                None => {}
                Some(Ok(e)) => return Ok(Err(e)),
                Some(Err(raise)) => return Err(raise),
            }
            if let (Some(its), Some(place)) = (recorded.cb.take(), recorded.place.take()) {
                if let Some(escapes) = self.escapes(context_of(queue_obj_id)) {
                    its.reaches_escaped(&escapes);
                }
                its.names_work(&work_names);
                let begun = std::mem::replace(&mut cb, its);
                ahead_of_pieces = filled.then_some((begun, place));
            }
        }
        // Committed in parts as it is walked, where it may be ([`super::split`]): a buffer of a
        // context whose walk is not ordered, that waits for no event and is behind none that does.
        // Not one whose begin's command buffer goes ahead of its pieces': that is its one part.
        let mut split = (!ordered && !whole && ahead_of_pieces.is_none())
            .then_some(self.context)
            .flatten()
            .map(|context| Splitting {
                context,
                in_flight: Arc::clone(&in_flight.count),
                out: Arc::clone(&in_flight.out),
                stands: Arc::clone(&in_flight.stands),
                // Its first part's walk is its pieces' too.
                since: MonoTime::from_nanos(
                    (self.shared.platform.clock().now_mono().as_nanos()).saturating_sub(
                        (recorded.as_ref()).map_or(0, |r| r.walked.as_nanos() as u64),
                    ),
                ),
                work: Work::default(),
                hold: None,
                parts: None,
                whole: false,
                rate: Arc::clone(&rate),
                marks: Arc::clone(&marks),
                paced: true,
                queued_threads: None,
            });
        // The ops its pieces hold are not counted here.
        if let (Some(s), Some(_)) = (&mut split, &recorded) {
            s.work.mix();
        }
        // Dealt to two threads at once, where it may be cut and its queue holds room for a command
        // buffer of each chunk but its first ([`super::split`], "Two threads at once"); in two
        // chunks, one a thread, where work its queue committed before is not yet complete
        // ([`DEALT_BEHIND_WORK`]). A stream its take found no deal cuts is not read for one.
        // Nor is one whose render ops are slow, whose passes a deal would keep whole.
        let may_deal = may_deal && !rate.drawn.most_in(ops.len() as u64);
        let cuts = (split.as_ref().filter(|_| may_deal))
            .map(|s| {
                let room = TAKE_IN_FLIGHT_MAX.saturating_sub(s.in_flight.load(Ordering::Acquire));
                let most = if self.behind_work(&s.out) {
                    DEALT_BEHIND_WORK
                } else {
                    usize::MAX
                };
                (room + 1).min(most)
            })
            .and_then(|most| {
                let chunks = [
                    self.deal_chunk_bytes(),
                    self.deal_later_bytes(ops.len(), &rate),
                ];
                deal(ops, self.deal_min_bytes(), chunks, most)
            });
        if let (Some(s), Some(_)) = (&mut split, &cuts) {
            s.work.mix();
        }
        let walked = match cuts {
            Some(cuts) => self.walk_dealt(
                ops,
                &cuts,
                (queue_obj_id, seqno),
                &mut cb,
                &mut events,
                &mut split,
            )?,
            None => match recorded {
                Some(recorded) => {
                    self.walk_after(recorded, ops, &mut cb, &mut events, &mut split)?
                }
                None => self.walk_ops(ops, &mut cb, &mut events, &mut split)?,
            },
        };
        // Its decodes that land by the host's own work, kept from now, before its commit raises
        // its queue's mark, for the buffers of other queues that come after it
        // ([`super::surface_order`], "A buffer named after a decode whose planes are not yet said
        // written"), its walk faulted or not: a decode handed over lands all the same.
        for landing in events.decodes.drain(..) {
            marks.landing(seqno, landing);
        }
        if let Err(e) = walked {
            return Ok(Err(e));
        }
        // What its last part's completion measures of its render ops ([`leaving`]).
        let drawn = (split.as_ref().map(|s| s.work.part(Duration::ZERO)))
            .filter(|part| part.drawn != 0)
            .map(|part| (Arc::clone(&rate), part));
        // Its parts' gate, held to its last commit, and their outcome, which its last part's
        // completion makes the buffer's.
        let (parts, split_hold) = split.map_or((None, None), |s| (s.parts, s.hold));
        // Or the part its begin's command buffer is, ahead of its pieces': committed right before
        // it, below.
        let (parts, ahead_of_pieces) = match ahead_of_pieces {
            None => (parts, None),
            Some((begun, place)) => {
                let parts = Arc::new(Parts::on(Arc::clone(&rate)));
                begun.add_completion_seen_handler(parts.part_handler(place.commits(), None));
                (Some(parts), Some(begun))
            }
        };
        // What it named of objects whose create the host refused, which its completion tells the
        // guest ([`GraphicsDecoder::told`]).
        let told = self.told.take();
        // After the buffers of its queue taken before it ([`super::lane`]): its signal of its
        // queue's surface timeline is decided in its ring's order ([`Self::order_signal`]), and
        // its turn of its completion post taken in its commit order.
        self.wait_turn();
        let turn = completions.turn();
        // A decode alone over device caches posts its completion at its decode where it waits
        // for nothing and is walked whole: it signals its queue's surface timeline, which the
        // buffers of other queues that use its output then wait for, as they would for a buffer
        // they named ([`super::surface_order`], "A decode completed ahead of its end"). Not one
        // the host already fails, whose completion says so at its end.
        let failure = self.failed.get().max(failure);
        let ahead = ahead.filter(|_| {
            failure == Failure::None
                && held.is_none()
                && !behind
                && told.is_none()
                && parts.is_none()
                && events.signals.0.is_none()
                && events.waits.is_empty()
                && events.landings.len() == 1
        });
        let names = order || ahead.is_some();
        let decodes = !events.landings.is_empty();
        let signalled = self.order_signal(device, queue_obj_id, &marks, seqno, names, &cb)?;
        let signal_committed = signalled.as_ref().map(Signalled::committed);
        let ahead = ahead.filter(|_| signalled.is_some());
        let landed = ahead
            .as_ref()
            .and_then(|_| events.landings.first().cloned());
        let entry = ahead.map(|blocks| {
            (self.shared.completed_ahead).enter(&self.shared.platform, blocks, queue_obj_id, seqno)
        });
        let after = (self.sinks.ahead.as_ref())
            .filter(|_| landed.is_some())
            .map(|sinks| (Arc::new(BothDone::default()), Arc::clone(&sinks.finished)));
        let (turn, at_decode) = match &after {
            Some((both, _)) => {
                let shared = Arc::new(Mutex::new(Some(turn)));
                let post = self.post_at_decode(
                    cb_obj_id,
                    seqno,
                    (&shared, both),
                    &line,
                    scheduled.clone(),
                );
                (EndTurn::Shared(shared), Some(post))
            }
            None => (EndTurn::Owned(turn), None),
        };
        let ending = Ending { turn, entry, after };
        // Register the submission and completion paths and commit: no scheduled or completed
        // handler, so the platform posts the buffer's records from the runtime's own threads, as
        // they tell of it, waking no handler thread; and none to submit where its records
        // went at its take and it holds nothing.
        // Its records go at its commit where the platform may hold it, or a buffer before it on
        // its queue, for a buffer of another queue on the GPU ([`Line`]); else at its scheduling,
        // where they did not go at its take.
        let early = held.is_none() && !behind && (waits_for_order || line.behind_an_order());
        let order_hold = waits_for_order.then(|| line.ordered_hold());
        let noted = scheduled.clone().map(|s| (submitted.clone(), s));
        let unposted = scheduled.clone().filter(|s| !s.is_posted());
        let submission = submission_handler(submitted.clone(), held.clone(), unposted);
        let submission = taken_with(submission, order_hold.clone());
        let inspect =
            inspect && !early && signalled.is_none() && told.is_none() && failure == Failure::None;
        let split_dispatch = computes && split_hold.is_some();
        let whole_render = !computes && parts.is_none() && split_hold.is_none();
        let handler = self.completed_handler(
            cb_obj_id,
            seqno,
            events.owed_by::<P>(&cb),
            drain,
            (false, told),
            (submitted, held.clone(), scheduled),
            ending,
        );
        let handler = signalling(handler, signalled);
        let handler = completed_with(handler, order_hold.clone());
        let handler = match early_copy {
            Some(copy) => copy.failing(handler),
            None => handler,
        };
        let handler = match parts {
            Some(parts) => parts.merged(handler),
            None => handler,
        };
        // A cache's buffer the platform refused its memory at a use the walk made, or at a fill
        // its begin made, fails the buffer, its last part's error its own, as Metal's fails with
        // `MTLCommandBufferErrorOutOfMemory`; a command the host added for itself that the
        // platform refused fails it with `MTLCommandBufferErrorInternal`
        // ([`GraphicsDecoder::failed`]).
        self.failed.take().max(failure).fail::<P>(&cb);
        self.name_firsts();
        let standing = Committed {
            buffer: cb_obj_id,
            queue: queue_obj_id,
            waits: held.is_some() || behind,
        };
        let commit = || {
            if let Some(submission) = submission {
                cb.add_submission_handler(submission);
            }
            let video = ordered || decodes;
            if let Some(taken) = (self.sinks.taken.as_ref()).and_then(|t| t.handler(seqno, video)) {
                cb.add_taken_handler(taken);
            }
            let in_flight = in_flight.commits_whole(standing);
            cb.add_completion_seen_handler(leaving(handler, in_flight, drawn));
            if let Some(order_hold) = &order_hold {
                order_hold.queue.fetch_add(1, Ordering::AcqRel);
            }
            let committed = commit_holding(held.as_deref(), || {
                if let Some(begun) = &ahead_of_pieces {
                    begun.commit_part()?;
                }
                cb.commit()
            });
            if committed.is_err()
                && let Some(order_hold) = &order_hold
            {
                order_hold.release();
            }
            if committed.is_ok()
                && let Some(signal) = &signal_committed
            {
                signal.note();
            }
            committed
        };
        // After every buffer answered `CB_SUBMITTED` before its begin, and its context's range
        // messages before it ([`Self::wait_to_commit`]); and after the last part of a buffer of
        // its context whose parts are out, where its own are not ([`super::split`]).
        self.wait_to_commit();
        let under_way = match (&split_hold, self.context) {
            (None, Some(context)) => Some(self.waiting(|| self.shared.split_gate.commit(context))),
            _ => None,
        };
        // Every ticket, named commit, range and split has been waited for
        // above. The platform can keep a committed dispatch in its queue
        // if a whole render cannot read or write any of its storage.
        if inspect {
            use reims_vgpu_vulkan::core::platform::command::SplitAccess;

            if split_dispatch && self.buffer_threads(ops).is_some() {
                cb.split_access(SplitAccess::Buffers);
            } else if whole_render && cb.check_images() && self.only_images(ops) {
                cb.split_access(SplitAccess::Images);
            }
        }
        match uses {
            // Its end event signalled for the caches' later copies under their lock, committed
            // with it let go, still among their users
            // ([`super::surface_cache::Caches::finish`]); the shapes its walk saw written, and the
            // blocks whose caches' buffers it named objects over told first.
            Some(mut uses) => {
                uses.saw_shapes_written(self.shapes_written.borrow_mut().drain(..));
                uses.saw_shapes_in_buffer(self.shapes_in_buffer.borrow_mut().drain(..));
                uses.saw_named(self.shapes_named.borrow_mut().drain(..));
                uses.saw_over_cache(self.over_caches.borrow_mut().drain(..));
                self.surface_caches
                    .finish(device, queue_obj_id, &cb, uses, commit)?
            }
            None => commit()?,
        }
        self.seeds.committed();
        // Committed: a buffer behind it in the commit order goes on, and so does its context's
        // next commit and its range messages held while its parts were out; so does one sent
        // after an ask's record ([`Askable`]).
        self.ticket.borrow_mut().take();
        self.end_ask(true);
        drop((under_way, split_hold));
        // Last in its queue's order: its records, and those before it, go now where they go at
        // its commit.
        if let Some((submitted, scheduled)) = noted {
            line.committed(submitted, Arc::clone(&scheduled));
            if early {
                line.post_through(&scheduled);
            }
        }
        // Its completion goes at its decode from now, where it goes there: at once where the
        // decode is done already.
        if let (Some(landed), Some(at_decode)) = (landed, at_decode) {
            landed.arm(at_decode);
        }
        // cbwalked: queue, seqno: its walk and its last commit are done (`cenc`)
        reims_vgpu_vulkan::core::trace::event("cbwalked", &[queue_obj_id, seqno]);
        Ok(Ok(()))
    }

    /// The post of command buffer `cb_obj_id`'s completion, at `seqno`, at its decode
    /// ([`video::Landed::arm`]), where it takes its `turn` before its completion handler: the
    /// records of its queue's buffers committed up to it that are not yet posted go first, in
    /// `line`'s order, its own `scheduled` among them, then its `CB_COMPLETE` in its turn, with no
    /// GPU times (0 for each), and failed where its picture failed already, through the sink of
    /// such posts ([`super::AheadSinks::post`]), telling `both` once it is on the ring. Its
    /// completion handler then posts no record ([`Self::completed_handler`]).
    fn post_at_decode(
        &self,
        cb_obj_id: u64,
        seqno: u64,
        (turn, both): (&TurnCell, &Arc<BothDone>),
        line: &Arc<Line>,
        scheduled: Option<Arc<Scheduled>>,
    ) -> video::EarlyPost {
        let turn = Arc::clone(turn);
        let both = Arc::clone(both);
        let line = Arc::clone(line);
        let sink = self.sinks.ahead.as_ref().map(|a| Arc::clone(&a.post));
        let kept = Arc::clone(&self.shared.completed_ahead);
        Box::new(move |landed: Arc<video::Landed>| {
            let Some(turn) = turn.lock().take() else {
                return;
            };
            let failed = landed.post().unwrap_or(false);
            if let Some(scheduled) = &scheduled {
                line.post_through(scheduled);
            }
            let record = match failed {
                true => cb_unlanded(cb_obj_id, seqno, 0, 0),
                false => cb_complete(cb_obj_id, seqno, 0, 0, None),
            };
            kept.posted();
            let post = move || match &sink {
                Some(sink) => sink(record, Box::new(move || both.came(None))),
                None => both.came(None),
            };
            turn.finish(post);
        })
    }

    /// The `CB_SUBMITTED` of command buffer `cb_obj_id`, at `seqno`, where it `asks` for one and
    /// there is a sink: posted already where the answer on a doorbell's thread posted it.
    fn submitted(&self, cb_obj_id: u64, seqno: u64, asks: bool) -> Option<Arc<Submitted>> {
        let sink = self.sinks.submitted.clone().filter(|_| asks)?;
        Some(Arc::new(Submitted {
            sink,
            record: RgfxCbSubmitted {
                header: RgfxMsgHeader::of(
                    RGFX_EVT_CB_SUBMITTED,
                    size_of::<RgfxCbSubmitted>(),
                    seqno,
                ),
                cb_obj_id,
            },
            posted: Mutex::new(self.posted_at_doorbell.get()),
        }))
    }

    /// Stands in for the `COMMAND_BUFFER` `message` the decoder could not carry out (refused, or
    /// faulted at an op: one naming an object its process does not hold among them; what names
    /// an object whose create the host refused is dropped instead, [`refused`]), as a buffer Metal
    /// could not run still finishes: a command buffer on its queue holding the buffer's event ops
    /// alone, each wait and signal of an event its process holds, in stream order, and, at its
    /// place among them, a wait for each video op's work its walk handed a session before it
    /// failed ([`video::HandOff`]), which writes or reads the guest's surfaces whatever becomes of
    /// the buffer. Its completion posts the shared event values signalled and then the buffer's
    /// failure ([`cb_failed`], or [`cb_out_of_memory`] where [`GraphicsDecoder::failed`] says
    /// memory ran out), so the failure comes in its queue's order, once the buffers committed
    /// before it finish and the work handed off is done, and nothing waiting for one of its values,
    /// on the GPU or in the guest, waits for good. `Ok(false)` where there is none, and the caller
    /// posts the failure at once, once the work handed off is done
    /// ([`GraphicsDecoder::wait_for_hand_offs`]): a message too short to name its queue, and a
    /// queue the process does not hold or that makes no command buffer. Where the platform refuses
    /// the stand-in's commit, as where memory runs out for the buffer and then for it, it ends in
    /// error in its place, its signals made and its completion posting them and the failure
    /// ([`CommandBuffer::commit_or_end`]); one that waits for work handed off is made again
    /// without that wait once the work is done. Where the platform refuses the stand-in before its
    /// commit (a raise at an op's encode or its signal), or it dies in its refusal scope, at its
    /// commit too, its raise is answered, and the caller posts the failure at once as where there
    /// is none; what a buffer of another queue may wait for of it on the GPU is signalled all the
    /// same, as for a buffer with no stand-in ([`Self::order_release`]): else that wait would last
    /// until a later buffer of the queue signals, the queue ends or the device resets.
    pub(crate) fn stand_in_for_failed(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<bool> {
        let Some(m) = read::<RgfxCommandBuffer>(message) else {
            return Ok(false);
        };
        // All of the message's ops, as the walk takes them ([`ops_of`]), whatever its `op_bytes`
        // read, so a wait or signal past a wrong count still runs.
        let ops = message
            .get(RGFX_COMMAND_BUFFER_OPS_OFFSET as usize..)
            .unwrap_or_default();
        // What other queues' buffers may wait for of it is signalled whatever becomes of it
        // (`surface_order`).
        let names = names_order(ops);
        let (queue_obj_id, seqno) = (m.queue_obj_id, m.header.seqno);
        // The buffer's context's drain, held until the stand-in's completion handler has run.
        let drain = self.command_buffer_drain();
        let Some(ObjHandle::CommandQueue(queue)) = self.named(queue_obj_id) else {
            return Ok(false);
        };
        let Some(counts) = self.queue_counts(queue_obj_id) else {
            return Ok(false);
        };
        let stand_in = || {
            let drain = drain.clone();
            refusing(|| self.stand_in(device, &m, ops, names, (queue, counts, drain)))
        };
        let mut stood_in = stand_in();
        if stood_in.is_err() && !self.handed_off.borrow().is_empty() {
            self.wait_for_hand_offs();
            stood_in = stand_in();
        }
        if stood_in.is_err() {
            // In its turn, as its own signal would have been decided: a signal the stand-in
            // encoded is decided again, as it was never committed ([`Marks::quiet`]).
            self.wait_turn();
            let marks = Some(&*counts.order);
            if let Err(raise) =
                self.order_release(device, queue_obj_id, marks, seqno, names, Some(queue))
            {
                log::warn!(
                    kind:% = raise;
                    "queue {queue_obj_id:#x}'s surface timeline was to be signalled for its \
                     buffer at seqno {seqno}, whose stand-in was refused, and the signal \
                     faulted: {raise}"
                );
            }
        }
        stood_in
    }

    /// [`Self::stand_in_for_failed`]'s stand-in for the buffer `m`, of `ops`, which `names` the
    /// order's op or not, on `queue`, whose counts are `counts`, holding `drain` (its context's)
    /// until its completion handler has run: `Ok(false)` where the queue makes no command buffer,
    /// with the release of what may be waited for of it made in its stead.
    fn stand_in(
        &self,
        device: &P::Device,
        m: &RgfxCommandBuffer,
        ops: &[u8],
        names: bool,
        (queue, counts, drain): (&P::CommandQueue, &QueueCounts, Option<Arc<Drain>>),
    ) -> RaiseResult<bool> {
        let (queue_obj_id, seqno) = (m.queue_obj_id, m.header.seqno);
        let Some(cb) = queue.command_buffer() else {
            let marks = Some(&*counts.order);
            self.wait_turn();
            self.order_release(device, queue_obj_id, marks, seqno, names, Some(queue))?;
            return Ok(false);
        };
        // A lost device names the guest's command buffer it stands for, where it loses it in
        // flight ([`WorkNames`]): no encoder of it sets a pipeline state.
        cb.names_work(&Arc::new(WorkNames::new(m.cb_obj_id)));
        // The bytes of the textures the buffer gave one of the platform's own, which the buffers
        // after it name ([`super::own_copy`]).
        self.seed_own_copies(&cb);
        let in_flight = InFlight::new(&counts.in_flight, &counts.out, &self.shared.stands);
        let mut events = EventOps::default();
        let carried = event_ops(ops);
        // The work its walk handed sessions, in stream order: each waited for after the event ops
        // before it.
        let handed = self.handed_off.borrow();
        let mut handed_waits = handed.iter().peekable();
        // A signal before a wait the stand-in carries, a hand-off's among them, is reached before
        // the stand-in's end ([`Signals`]).
        let last_wait = carried.iter().rposition(|(signal, op)| {
            !signal
                && matches!(
                    self.named(op.event_obj_id),
                    Some(ObjHandle::Event(_) | ObjHandle::SharedEvent(_))
                )
        });
        let last_handed = handed.last().map(|h| h.events_before);
        for (at, (signal, op)) in carried.into_iter().enumerate() {
            while let Some(h) = handed_waits.next_if(|h| h.events_before <= at) {
                cb.encode_wait(Some(h.event()), h.value)?;
            }
            let (event, shared) = match self.named(op.event_obj_id) {
                Some(ObjHandle::Event(e)) => (EventRef::Event(e), None),
                Some(ObjHandle::SharedEvent(e)) => (EventRef::Shared(e), Some(e)),
                // As the walk takes one whose create the host refused.
                Some(ObjHandle::Refused(r)) => {
                    if signal && r.shared_event() {
                        self.note_refused_signal(&mut events, op);
                    }
                    continue;
                }
                _ => continue,
            };
            if signal {
                cb.encode_signal(Some(event), op.value);
                if let Some(shared) = shared {
                    let mid = last_wait.is_some_and(|wait| wait > at)
                        || last_handed.is_some_and(|before| before > at);
                    self.note_signal(&mut events, shared, op, mid);
                }
            } else {
                cb.encode_wait(Some(event), op.value)?;
                events.waits.push((op.event_obj_id, op.value));
            }
        }
        for h in handed_waits {
            cb.encode_wait(Some(h.event()), h.value)?;
        }
        drop(handed);
        // It holds its queue as the buffer would have.
        let (behind, held, _) = hold(counts, !events.waits.is_empty(), false);
        if let Some(held) = &held {
            let held = Arc::clone(held);
            cb.add_submission_handler(Box::new(move || held.release()));
        }
        // In its queue's order ([`super::lane`]): its signals, its turn of its completion post,
        // and its commit.
        self.wait_turn();
        self.surface_caches.signal_end(queue_obj_id, &cb);
        let turn = counts.completions.turn();
        let signalled =
            self.order_signal(device, queue_obj_id, &counts.order, seqno, names, &cb)?;
        let signal_committed = signalled.as_ref().map(Signalled::committed);
        let memory = self.failed.get() == Failure::OutOfMemory;
        let handler = self.completed_handler(
            m.cb_obj_id,
            m.header.seqno,
            events,
            drain,
            (true, memory.then_some(super::refused::Cause::Memory)),
            (None, held.clone(), None),
            Ending::of(turn),
        );
        let handler = signalling(handler, signalled);
        let standing = Committed {
            buffer: m.cb_obj_id,
            queue: queue_obj_id,
            waits: held.is_some() || behind,
        };
        let in_flight = in_flight.commits_whole(standing);
        cb.add_completion_seen_handler(leaving(handler, in_flight, None));
        // In the commit order where the buffer was, after its context's range messages before it
        // ([`Self::wait_to_commit`]).
        self.wait_to_commit();
        if self.handed_off.borrow().is_empty() {
            // Its signals are made and its handler runs where the platform refuses it too.
            let ended = || cb.commit_or_end().map_or(Ok(()), Err);
            if let Err(raise) = commit_holding(held.as_deref(), ended) {
                log::warn!(
                    kind:% = raise;
                    "the platform refused the stand-in for queue {queue_obj_id:#x}'s buffer at \
                     seqno {seqno}, and ends it in error: {raise}"
                );
            }
        } else {
            // Ended in error, it would not wait for the work handed off.
            commit_holding(held.as_deref(), || cb.commit())?;
        }
        self.seeds.committed();
        if let Some(signal) = &signal_committed {
            signal.note();
        }
        // Its waits hold the work handed off: none is left for the failure's post to wait for.
        self.handed_off.borrow_mut().clear();
        Ok(true)
    }

    /// What comes before the post of the failure of `message`, a message the decoder did not carry
    /// out (its `outcome`), as both of the host's failure posts take it: a stand-in where it `may`
    /// have one, a command buffer of its process's own queue ([`Self::stand_in_for_failed`], in the
    /// lane's refusal scope), whose completion then posts the failure; and where none is made, a
    /// wait on the CPU for the video work its walk handed off ([`Self::wait_for_hand_offs`]), so
    /// the failure the caller posts at once still comes after that work. The stand-in's failure is
    /// Metal's out-of-memory error where the raise is memory's ([`RaiseId::Memory`]: a commit the
    /// platform had no memory for), its internal error otherwise. Whether the stand-in was made;
    /// nothing for a message carried out.
    pub(crate) fn stand_in_or_wait(
        &self,
        device: &P::Device,
        message: &[u8],
        outcome: &RaiseResult<Result<(), DecodeError>>,
        may: bool,
    ) -> bool {
        let failure = match outcome {
            Ok(Ok(())) => return false,
            Err(raise) if raise.id() == RaiseId::Memory => Failure::OutOfMemory,
            _ => Failure::Internal,
        };
        self.failed.set(failure);
        let stood_in = may
            && matches!(
                refusing(|| self.stand_in_for_failed(device, message)),
                Ok(true)
            );
        if !stood_in {
            // A reset that comes during this wait waits up to `HAND_OFF_WAIT` (15 s), which is
            // inside its `RESET_SETTLE_BOUND` (30 s), so neither is shortened or lengthened
            // without the other; a const assert by `HAND_OFF_WAIT` keeps the order.
            self.wait_for_hand_offs();
        }
        stood_in
    }

    /// Has `cb`, queue `queue_obj_id`'s buffer at `seqno` or its stand-in, signal the queue's
    /// surface timeline as it ends where it `names` the op or a buffer of another queue waits
    /// past what the queue signalled ([`super::surface_order::SurfaceOrder::signal`]); what its
    /// completed handler then calls. One that holds no op and is waited for by none takes no lock
    /// ([`Marks::quiet`]). Called in the buffer's turn in its queue's lane ([`super::lane`]), as
    /// [`Self::order_release`] is, so a queue's buffers note themselves taken in their ring's
    /// order whatever order their walks end in: the order reads a buffer taken past a seqno as
    /// every buffer up to it taken ([`super::surface_order`]).
    fn order_signal(
        &self,
        device: &P::Device,
        queue_obj_id: u64,
        marks: &Marks,
        seqno: u64,
        names: bool,
        cb: &P::CommandBuffer,
    ) -> RaiseResult<Option<Signalled>> {
        if !names && marks.quiet(seqno) {
            return Ok(None);
        }
        (self.shared.surface_order.lock()).signal(device, queue_obj_id, seqno, names, cb)
    }

    /// Queue `queue_obj_id`'s buffer at `seqno`, which `names` the op or not, will not run and
    /// has no stand-in: where a buffer of another queue may wait for it, a command buffer of
    /// `host_queue` (the queue's, where the host holds it) signals the queue's timeline to `seqno`
    /// after the queue's work before it, made once the order's lock is let go of; where it makes
    /// none, the timeline is set on the CPU ([`super::surface_order::Release`]).
    fn order_release(
        &self,
        device: &P::Device,
        queue_obj_id: u64,
        marks: Option<&Marks>,
        seqno: u64,
        names: bool,
        host_queue: Option<&P::CommandQueue>,
    ) -> RaiseResult<()> {
        if !names && marks.is_none_or(|m| m.quiet(seqno)) {
            return Ok(());
        }
        let release =
            (self.shared.surface_order.lock()).release(device, queue_obj_id, seqno, names);
        match release {
            Some(release) => release.signal(host_queue, &self.shared.commit_cancel),
            None => Ok(()),
        }
    }

    /// Count the direct threads only if the entire stream is confined to
    /// buffer slots of known pipelines. No event, fence, indirect dispatch,
    /// table, surface, upload or unknown op may be hidden in a later part.
    /// Use the same table view and op reader as the walk. Looking up a
    /// pipeline cannot force a late buffer's import.
    fn buffer_threads(&self, mut ops: &[u8]) -> Option<u64> {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, RGFX_OP_COMPUTE_DISPATCH_THREADS,
            RGFX_OP_COMPUTE_MEMORY_BARRIER_SCOPE, RGFX_OP_COMPUTE_SET_BUFFER_OFFSET,
            RGFX_OP_COMPUTE_SET_BUFFER_OFFSET_ATTRIBUTE_STRIDE, RGFX_OP_COMPUTE_SET_BUFFERS,
            RGFX_OP_COMPUTE_SET_BUFFERS_ATTRIBUTE_STRIDES, RGFX_OP_COMPUTE_SET_STAGE_IN_REGION,
            RGFX_OP_COMPUTE_SET_THREADGROUP_MEMORY_LENGTH,
        };
        use reims_vgpu_vulkan::core::platform::resource::ComputePipeline as _;

        let mut in_pass = false;
        let mut bound = false;
        let mut work = Work::default();
        let mut last = None;
        while !ops.is_empty() {
            let (tag, body, len) = next_op(ops)?;
            match tag {
                RGFX_OP_ENCODER_BEGIN_COMPUTE if !in_pass => {
                    in_pass = true;
                    bound = false;
                }
                RGFX_OP_ENCODER_END if in_pass => in_pass = false,
                RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE if in_pass => {
                    let state = state_named(body)?;
                    if last != Some(state) {
                        let Some(ObjHandle::ComputePipeline(pipeline)) =
                            self.entry_unforced(state).map(|e| &e.handle)
                        else {
                            return None;
                        };
                        if !pipeline.bound_buffers_only() {
                            return None;
                        }
                        last = Some(state);
                    }
                    bound = true;
                }
                RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS | RGFX_OP_COMPUTE_DISPATCH_THREADS
                    if in_pass && bound =>
                {
                    work.dispatch(tag, body);
                }
                RGFX_OP_COMPUTE_SET_BUFFERS
                | RGFX_OP_COMPUTE_SET_BUFFERS_ATTRIBUTE_STRIDES
                | RGFX_OP_COMPUTE_SET_BUFFER_OFFSET
                | RGFX_OP_COMPUTE_SET_BUFFER_OFFSET_ATTRIBUTE_STRIDE
                | RGFX_OP_COMPUTE_SET_THREADGROUP_MEMORY_LENGTH
                | RGFX_OP_COMPUTE_SET_STAGE_IN_REGION
                | RGFX_OP_COMPUTE_MEMORY_BARRIER_SCOPE
                    if in_pass => {}
                RGFX_OP_COMMIT_ORDER
                | RGFX_OP_SUBMITTED
                | RGFX_OP_SCHEDULED_WANTED
                | RGFX_OP_GUEST_TIMES
                    if !in_pass => {}
                _ => return None,
            }
            ops = &ops[len..];
        }
        if in_pass {
            return None;
        }
        work.part(Duration::ZERO).threads
    }

    /// All attachments, including resolves, must have their own storage.
    /// A Private texture placed in a heap can alias a buffer. A view can
    /// hide such a parent, so neither carries the proof.
    fn own_attachments(&self, body: &[u8]) -> bool {
        let Some(pass) = read::<RgfxRenderPassDesc>(body) else {
            return false;
        };
        if pass.flags & (RGFX_PASS_FLAG_VISIBILITY_RESULT | RGFX_PASS_FLAG_RATE_MAP) != 0 {
            return false;
        }
        let mut any = false;
        let mut own = |id| {
            if id == 0 {
                return true;
            }
            any = true;
            self.entry_unforced(id).is_some_and(|e| e.own_image)
        };
        if !own(pass.depth.texture_obj_id)
            || !own(pass.depth.resolve_texture_obj_id)
            || !own(pass.stencil.texture_obj_id)
            || !own(pass.stencil.resolve_texture_obj_id)
        {
            return false;
        }
        let stride = size_of::<RgfxRenderPassColorAttachment>();
        let mut at = RGFX_RENDER_PASS_COLOR_OFFSET as usize;
        for _ in 0..pass.color_count {
            let Some(a) = body
                .get(at..at + stride)
                .and_then(|s| RgfxRenderPassColorAttachment::read_from_bytes(s).ok())
            else {
                return false;
            };
            if !own(a.texture_obj_id) || !own(a.resolve_texture_obj_id) {
                return false;
            }
            at += stride;
        }
        any
    }

    /// The walk has finished. Its platform must also rule out memory
    /// reached by a shader without a binding. In particular an indexed
    /// draw names a buffer and a draw using argument tables may reach
    /// one even if it names no buffer here.
    fn only_images(&self, mut ops: &[u8]) -> bool {
        let mut found = |id| {
            self.entry_unforced(id).is_some_and(|e| {
                e.own_image
                    || matches!(
                        e.handle,
                        ObjHandle::Sampler(_)
                            | ObjHandle::DepthStencil(_)
                            | ObjHandle::RenderPipeline(_)
                    )
            })
        };
        let mut in_pass = false;
        let mut rendered = false;
        while !ops.is_empty() {
            let Some((tag, body, len)) = next_op(ops) else {
                return false;
            };
            match tag {
                RGFX_OP_ENCODER_BEGIN_RENDER if !in_pass && self.own_attachments(body) => {
                    in_pass = true;
                    rendered = true;
                }
                RGFX_OP_ENCODER_END if in_pass => in_pass = false,
                RGFX_OP_COMMIT_ORDER
                | RGFX_OP_SUBMITTED
                | RGFX_OP_SCHEDULED_WANTED
                | RGFX_OP_GUEST_TIMES
                    if !in_pass => {}
                RGFX_OP_RENDER_UPDATE_FENCE
                | RGFX_OP_RENDER_WAIT_FOR_FENCE
                | RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER
                | RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT
                | RGFX_OP_RENDER_USE_RESOURCES
                | RGFX_OP_RENDER_USE_RESOURCES_STAGES => return false,
                _ if in_pass
                    && op_group(tag) == RGFX_OP_GROUP_RENDER
                    && render::names(tag, body, &mut found) == Some(true) => {}
                _ => return false,
            }
            ops = &ops[len..];
        }
        rendered && !in_pass
    }

    /// Waits, with no lock held, until the command buffer may be committed: after the buffers of
    /// its queue taken before it ([`super::lane`]), every buffer of its context answered
    /// `CB_SUBMITTED` before its begin, and its context's range messages that came before its begin
    /// ([`super::sequencer`]); then after the buffers of its process's other queues its
    /// `COMMIT_ORDER` names ([`super::commit_order`]); as a wait of its lane's job
    /// ([`Self::waiting`]). A reset of the device ends each wait but the turn's
    /// ([`super::commit_order::Cancel`]): the buffers it waits for may never be begun.
    fn wait_to_commit(&self) {
        self.waiting(|| {
            self.wait_turn();
            let (sequencer, cancel) = (&self.shared.sequencer, &self.shared.commit_cancel);
            if let Some(mark) = self.mark.get() {
                sequencer.wait_for(self.context, mark, cancel);
            }
            if let (Some(context), Some(Some(asked))) = (self.context, self.ranges.get()) {
                sequencer.wait_for_ranges(context, asked, cancel);
            }
            let after = std::mem::take(&mut *self.commit_after.borrow_mut());
            if !after.is_empty() {
                let own = (self.committed.borrow().as_ref()).map(|(marks, _)| Arc::clone(marks));
                super::commit_order::wait(&after, own.as_deref(), cancel, Until::Committed);
            }
        });
    }

    /// The `CB_SCHEDULED` of command buffer `cb_obj_id`, at `seqno`, where there is a sink: posted
    /// already where the answer on a doorbell's thread posted it, else owed by its queue, whose
    /// records `line` keeps, until it is posted ([`Line::owes`]); and whether no buffer begun
    /// before it on that queue owed its own then (true without a `line`).
    fn scheduled(
        &self,
        cb_obj_id: u64,
        seqno: u64,
        line: Option<&Line>,
    ) -> Option<(Arc<Scheduled>, bool)> {
        let sink = self.sinks.scheduled.clone()?;
        let posted = self.scheduled_at_doorbell.get();
        let (owed, first) = match line {
            Some(line) if !posted => {
                let before = line.owed.fetch_add(1, Ordering::AcqRel);
                (Some(Arc::clone(&line.owed)), before == 0)
            }
            _ => (None, true),
        };
        let scheduled = Scheduled {
            sink,
            record: scheduled_record(cb_obj_id, seqno),
            posted: Mutex::new(posted),
            owed,
        };
        Some((Arc::new(scheduled), first))
    }

    /// The completion handler of command buffer `cb_obj_id`, at `seqno`, whose op stream did
    /// `events`, which the platform runs on the thread that saw the buffer complete: where its
    /// submission handler did not, it lets its queue go where it `held` it and posts its
    /// `submitted` and its `scheduled`; then it posts the values the buffer signalled its shared
    /// events to that no notification posted ([`Signals::finish`]), then its completion, which
    /// for a `stand_in` ([`Self::stand_in_for_failed`]) is its failure whatever the stand-in's
    /// outcome ([`cb_out_of_memory`] where `told` is memory's; not counted where its context
    /// closed meanwhile, [`cb_untold`]), and for a buffer one of whose
    /// decodes' pictures did not land is its failure too ([`cb_unlanded`]); for one that `told` it
    /// named an object whose create the host refused, and that the platform completed with no
    /// error, it is the error of the object's cause ([`cb_refused_named`],
    /// [`GraphicsDecoder::told`]); in its turn of its queue's completion posts
    /// ([`super::completions`]), and lets `drain` (its context's) go. Where its post at its decode
    /// took its turn first ([`Self::post_at_decode`]), it posts no record; and its decode leaves
    /// those completed ahead of their ends as it ends (`ending`). Where the buffer's synchronizes
    /// have staged copies to land, or it waited for an event while another's were being landed
    /// ([`super::surface_cache::SyncsLanding`]), the values and the completion are posted once
    /// they are in the surfaces' pages, on the thread that landed them.
    #[allow(clippy::too_many_arguments)]
    fn completed_handler(
        &self,
        cb_obj_id: u64,
        seqno: u64,
        events: EventOps,
        drain: Option<Arc<Drain>>,
        (stand_in, told): (bool, Option<super::refused::Cause>),
        (submitted, held, scheduled): Unposted,
        ending: Ending<P>,
    ) -> CompletedHandler {
        let sink = self.sinks.completion.clone();
        let context = self.context;
        let closed = stand_in.then(|| Arc::clone(&self.shared.closed));
        let signals = events.signals;
        let landings = events.landings;
        let synced = SyncLanding::join(events.synced);
        let waits = events.waits;
        let landing = (!waits.is_empty()).then(|| Arc::clone(self.surface_caches.syncs_landing()));
        let owed = (!waits.is_empty()).then(|| {
            open_wait::owed("event", move || {
                let whose = context.map_or(String::new(), |c| format!("context {c}'s "));
                let waits: Vec<String> = (waits.iter())
                    .map(|(event, value)| format!("event {event:#x} to reach {value}"))
                    .collect();
                format!(
                    "{whose}command buffer {cb_obj_id:#x} (seqno {seqno}) waits for {}",
                    waits.join(", ")
                )
            })
        });
        Box::new(move |info: CompletedInfo| {
            // For the presents' late-show lines, where they are on: rt's host clock as the handler
            // enters, and, where the walk could cut the buffer into parts, its last part's own GPU
            // end, each on the clock the record's GPU times count, which the post carries
            // to the completion's sink (`present::with_handled`).
            let handled = if present::late_lines() {
                let cut = match super::split::last_part_end() {
                    None => present::Cut::Whole,
                    Some(0) => present::Cut::Parts(None),
                    Some(end) => present::Cut::Parts(Some(end)),
                };
                present::Handled {
                    entered: rt_now(),
                    cut,
                }
            } else {
                present::Handled::NONE
            };
            // The trip's stamps (`super::super::trip`): rt's handler's entry, and this one's, and
            // the buffer's GPU end for its queue's next take.
            let entered = trip::stamp();
            let gpu_end = if entered != 0 {
                reims_vgpu_vulkan::core::trip::gpu_end()
            } else {
                0
            };
            let from = if entered != 0 {
                let (at, handed) = reims_vgpu_vulkan::core::trip::handler();
                if handed {
                    trip::count(trip::Count::HandedOn);
                }
                if at != 0 {
                    trip::time(trip::Stage::HandlerHop, entered.saturating_sub(at));
                    at
                } else {
                    entered
                }
            } else {
                0
            };
            // The platform refused the buffer's completion on its own thread (a death in its
            // read, in the scope this decode carried there, which logs the death at WARN):
            // the buffer fails, as one a GPU error strikes on a Mac does, and its context's later
            // work is carried out, as that process's later buffers run (docs/lessons.md).
            if info.is_refused() {
                log::debug!(
                    "command buffer {cb_obj_id:#x} (seqno {seqno}) failed off its op's thread: \
                     it fails, and its context goes on"
                );
            }
            drop(owed);
            if let Some(held) = &held {
                held.release();
            }
            if let Some(submitted) = &submitted {
                submitted.post();
            }
            if let Some(scheduled) = &scheduled {
                scheduled.post();
            }
            // The shared events the buffer signalled that no notification posted, ahead of its
            // completion, so the guest has each value before the buffer's handlers run. A
            // buffer that failed may have signalled them before its fault, and a guest waiting
            // for one would wait for good: each is posted whatever the outcome. A guest thread that
            // sees one may read what the buffer synchronized, or one that it waited for did: where
            // such a copy is still to land, they go behind it.
            let before = landing.map_or_else(SyncsBefore::default, |landing| landing.now());
            let signals = if synced.is_none() && before.is_empty() {
                signals.finish();
                None
            } else {
                Some(signals)
            };
            let Ending { turn, entry, after } = ending;
            // Its synchronizes' staged copies land where it completed with no error.
            let completed = info.error.is_none();
            // Posted at its decode: the record is the guest's, or is on its way there in its turn,
            // and its buffer's work is done now. What waits for its end is told once both are.
            let Some(turn) = turn.take() else {
                // Its synchronizes' staged copies land all the same.
                if let Some(signals) = signals {
                    posted_behind(synced, completed, before, move || signals.finish());
                }
                drop(entry);
                let both = after.as_ref().map(|(both, _)| Arc::clone(both));
                let end: Then = Box::new(move || {
                    if let Some((_, finished)) = &after {
                        finished(seqno);
                    }
                    drop(drain);
                });
                match both {
                    Some(both) => both.came(Some(end)),
                    None => end(),
                }
                return;
            };
            // The GPU times as the platform answers them, none 0 for each, on rt's host clock:
            // `CLOCK_MONOTONIC` on Linux, where the device's (`HOST_TIME`) is
            // `CLOCK_MONOTONIC_RAW`, and the device's elsewhere. The guest takes a run's length
            // alone from them (`rgfxNoteGPUTimes:`), which no offset of the clocks changes.
            let (start, end) = info.gpu_times_ns.unwrap_or((0, 0));
            // Each decode's outcome is fixed as posted here ([`video::Landed::post`]).
            let unlanded = (landings.iter()).fold(false, |any, landed| {
                landed.post().unwrap_or_else(|| landed.failed()) | any
            });
            let untold = (closed.zip(context)).is_some_and(|(closed, c)| closed.closed(c));
            let record = if untold {
                cb_untold(cb_obj_id, seqno)
            } else if stand_in {
                match told {
                    Some(super::refused::Cause::Memory) => cb_out_of_memory(cb_obj_id, seqno),
                    _ => cb_failed(cb_obj_id, seqno),
                }
            } else if info.error.is_none() && unlanded {
                cb_unlanded(cb_obj_id, seqno, start, end)
            } else if let (None, Some(cause)) = (&info.error, told) {
                let memory = cause == super::refused::Cause::Memory;
                cb_refused_named(cb_obj_id, seqno, start, end, memory)
            } else {
                cb_complete(cb_obj_id, seqno, start, end, info.error.as_ref())
            };
            if let Some(error) = &info.error {
                log::debug!(
                    target: "reims_vgpu::graphics::completion",
                    "command buffer {cb_obj_id:#x} (seqno {seqno}) failed: status {}, code {} \
                     ({})",
                    record.status,
                    record.error_code,
                    error.description
                );
            }
            // The buffer's work and its completion are done: a drain of its context may end,
            // once the record is on the guest's ring.
            let finished = if entered != 0 { trip::now_ns() } else { 0 };
            if finished != 0 {
                trip::time(trip::Stage::Ours, finished - entered);
            }
            let post = move || {
                if finished != 0 {
                    trip::since(trip::Stage::Order, finished);
                    trip::set_down(from, gpu_end);
                }
                match &sink {
                    Some(sink) => present::with_handled(handled, || {
                        sink(record, Box::new(move || drop(drain)));
                    }),
                    None => drop(drain),
                }
                if finished != 0 {
                    trip::set_down(0, 0);
                }
            };
            // Posted once its synchronizes' staged copies, and those it completed behind, are in
            // the pages, on the caches' own threads, so a read of the pages after the completion
            // sees them.
            let end = move || {
                if let Some(signals) = signals {
                    signals.finish();
                }
                turn.finish(post);
                drop(entry);
            };
            posted_behind(synced, completed, before, end);
        })
    }

    /// Notes the buffer's signal `op` of the shared event `event` in `events`; where the buffer
    /// runs more work after it (`mid`), the platform posts its value as the event reaches it, on
    /// the device's listener ([`Signals`]).
    fn note_signal(
        &self,
        events: &mut EventOps,
        event: &P::SharedEvent,
        op: RgfxOpEvent,
        mid: bool,
    ) {
        let fan_out: Arc<dyn FanOut> = self.shared.shares.clone();
        let signals = events.signals.signals(self.sinks.signal.as_ref(), &fan_out);
        let at = signals.push(op.event_obj_id, op.value);
        if !mid || !signals.posts() {
            return;
        }
        let signals = Arc::clone(signals);
        let listener = self.shared.listener();
        event.notify_listener(listener, op.value, Box::new(move || signals.reached(at)))
    }

    /// Notes the buffer's signal `op` of a shared event whose create the host refused in
    /// `events`: its value goes to the guest with the buffer's completion, ahead of it
    /// ([`Signals::finish`]), wherever it lies in the stream. The host holds no event a
    /// notification could watch, and the walk runs ahead of the GPU, so a post as the walk reaches
    /// it could come before the buffer's earlier work is done.
    fn note_refused_signal(&self, events: &mut EventOps, op: RgfxOpEvent) {
        let fan_out: Arc<dyn FanOut> = self.shared.shares.clone();
        let signals = events.signals.signals(self.sinks.signal.as_ref(), &fan_out);
        signals.push(op.event_obj_id, op.value);
    }

    /// Notes the first pipeline states the walk set ([`Self::pipeline_set`]) in its command
    /// buffer's names, before a commit of what it walked: a first noted before stays
    /// ([`WorkNames::note_firsts`]). A dealt walk's chunks note theirs in their order instead
    /// ([`Self::commit_dealt`]).
    fn name_firsts(&self) {
        if let Some(names) = self.work_names.borrow().as_ref() {
            let (compute, render) = self.firsts.get();
            names.note_firsts(compute, render);
        }
    }

    /// At an encoder's end, `rest` the ops left after it: where the part of the buffer walked
    /// since the last is long enough to cut ([`Pace::cuts`](super::split::Pace::cuts): [`Self::split_after`] where no
    /// command buffer its queue committed is incomplete, else by its estimated GPU time,
    /// [`Self::behind_work`]), an encoder begins in `rest` ([`encoder_follows`]), its queue holds
    /// room for another command buffer, the buffer could be committed now
    /// ([`Self::may_commit_now`]) and its context's gate is free or its own, hands the platform
    /// that part ([`CommandBuffer::split`]) and goes on in the command buffer it answers, `cb`
    /// from then on ([`super::split`]). It waits for nothing to cut; once it cut, it waits, where
    /// it is paced, while its parts run too far ahead of the GPU ([`Self::pace`]). Where the
    /// platform keeps the buffer whole, it is walked whole from there.
    fn split_here(
        &self,
        cb: &mut P::CommandBuffer,
        split: &mut Option<Splitting>,
        rest: &[u8],
    ) -> RaiseResult<()> {
        let Some(s) = split.as_mut().filter(|s| !s.whole) else {
            return Ok(());
        };
        s.work.encoder_end();
        let clock = self.shared.platform.clock();
        let walk = clock.now_mono().saturating_duration_since(s.since);
        let cuts = if self.behind_work(&s.out) {
            let mut pace = (s.parts.as_ref()).map_or_else(|| s.rate.pace(), |parts| parts.pace());
            // Unpaced, a long buffer's short parts would fill its queue, and the rest go as one.
            pace.long = pace.long.filter(|_| s.paced && self.paces_here());
            pace.cuts(s.work.part(walk))
        } else {
            walk >= self.split_after()
        };
        s.work.slow = s.work.is_slow(&s.rate.drawn);
        let cuts = cuts || s.work.slow;
        let queued = s.queued_threads.zip(s.work.part(walk).threads);
        let early = !cuts
            && (s.paced || queued.is_some())
            && self.paces_here()
            && super::split::early_grid(s.work.part(walk), s.parts.as_deref());
        if !(cuts || early)
            || !encoder_follows(rest)
            || s.in_flight.load(Ordering::Acquire) >= TAKE_IN_FLIGHT_MAX
            || !self.may_commit_now()
        {
            return Ok(());
        }
        if let Some((left, n)) = queued {
            let room = TAKE_IN_FLIGHT_MAX.saturating_sub(s.in_flight.load(Ordering::Acquire));
            if !super::split::fits_share(left, n, room) {
                return Ok(());
            }
        }
        let cut = self.cut_part(cb, s, walk, |cb| {
            if queued.is_some() {
                cb.split_for_peer()
            } else {
                cb.split()
            }
        })?;
        if let Some(parts) = cut {
            if early {
                reims_vgpu_vulkan::answer::count_measure(super::split::DISPATCH_CUTS);
            }
            if s.paced && self.paces_here() {
                let (paced, peer) = self.pace(&parts, s.context, &s.marks);
                s.paced = paced;
                if peer {
                    s.queued_threads = self.buffer_threads(rest);
                }
            } else if let Some((left, n)) = queued {
                s.queued_threads = left.checked_sub(n).filter(|&n| n != 0);
            }
            s.since = clock.now_mono();
        }
        Ok(())
    }

    /// Hands the platform the part of the buffer walked so far, `walk` long, with `cut`
    /// ([`CommandBuffer::split`] or [`CommandBuffer::split_pass`]), and goes on in the command
    /// buffer it answers, `cb` from then on: the buffer's parts so far, or `None` where its
    /// context's gate is another's, or the platform keeps the buffer whole, which it then is from
    /// here.
    fn cut_part(
        &self,
        cb: &mut P::CommandBuffer,
        s: &mut Splitting,
        walk: Duration,
        cut: impl FnOnce(&P::CommandBuffer) -> RaiseResult<Option<P::CommandBuffer>>,
    ) -> RaiseResult<Option<Arc<Parts>>> {
        let clock = self.shared.platform.clock();
        let hold = match s.hold.take() {
            Some(hold) => hold,
            None => match self.shared.split_gate.try_split(s.context) {
                Some(hold) => hold,
                None => return Ok(None),
            },
        };
        let first = s.parts.is_none();
        let parts =
            Arc::clone((s.parts).get_or_insert_with(|| Arc::new(Parts::on(Arc::clone(&s.rate)))));
        // The part's own place among its queue's command buffers, until its completion; the
        // buffer's goes on to its last part.
        let place = InFlight::new(&s.in_flight, &s.out, &s.stands).commits_part(s.context);
        let part = (std::mem::take(&mut s.work).part(walk), clock.now_mono());
        cb.add_completion_seen_handler(parts.part_handler(place, Some(part)));
        self.name_firsts();
        match cut(&*cb)? {
            Some(next) => {
                *cb = next;
                s.hold = Some(hold);
                self.note_part_cut();
                Ok(Some(parts))
            }
            None => {
                // Kept whole: the handler just added sees the buffer's own completion, which
                // its outcome then is ([`Parts::merged`]); the gate stays held only where parts
                // are out.
                s.whole = true;
                if !first {
                    s.hold = Some(hold);
                }
                Ok(None)
            }
        }
    }

    /// Whether work its queue committed and not complete holds the next cut inside a pass of the
    /// buffer split as `s`: any but one part of the buffer's own ([`super::split`], "Inside a
    /// render pass"). A part leaves its parts' count before its queue's, so the queue's, read
    /// first, holds it where the parts' does.
    fn work_holds_pass(&self, s: &Splitting) -> bool {
        if !self.behind_work(&s.out) {
            return false;
        }
        let out = s.out.load(Ordering::Acquire);
        out != 1 || s.parts.as_ref().is_none_or(|parts| parts.out() != 1)
    }

    /// Inside a render pass, `rest` its stream's ops left, at a look of `looks`: cuts the pass of
    /// `enc` where the module docs of [`super::split`], "Inside a render pass", say, as
    /// [`Self::split_here`] cuts between two encoders, the pass going on in the next part
    /// ([`CommandBuffer::split_pass`]).
    #[cold]
    #[inline(never)]
    fn cut_pass_here(
        &self,
        looks: &mut PassLooks,
        rest: &[u8],
        enc: &P::RenderEncoder,
        cb: &mut P::CommandBuffer,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<()> {
        #[cfg(test)]
        if let Some(hook) = self.walk_hook() {
            hook(usize::MAX);
        }
        looks.walked(rest.len(), split);
        let Some(s) = split.as_mut().filter(|s| !s.whole) else {
            looks.end();
            return Ok(());
        };
        // Where the pass has more to do: a part of its end alone would only load and store.
        let more = || next_op(rest).is_some_and(|(tag, ..)| op_group(tag) == RGFX_OP_GROUP_RENDER);
        let slow = s.work.is_slow(&s.rate.drawn) && more();
        s.work.slow = slow;
        let clock = self.shared.platform.clock();
        let now = clock.now_mono();
        let walked = now.saturating_duration_since(s.since);
        let (began, from) = *looks.began.get_or_insert((now, rest.len()));
        let ops = (now.saturating_duration_since(began), from, rest.len());
        let due =
            slow || (!self.work_holds_pass(s) && looks.cut_due(walked, ops, || cb.pass_moved(enc)));
        #[cfg(test)]
        let due = even_cut(from, rest.len(), &mut looks.taken).unwrap_or(due);
        if !due {
            return Ok(());
        }
        if let Some(why) = cb.pass_kept_whole(enc) {
            if looks.tells() {
                pass_kept(why);
            }
        } else if s.in_flight.load(Ordering::Acquire) >= TAKE_IN_FLIGHT_MAX {
            if looks.tells() {
                reims_vgpu_vulkan::answer::count_kind(PASS_KEPT_ROOM);
            }
        } else if !self.may_commit_now() {
            if looks.tells() {
                reims_vgpu_vulkan::answer::count_kind(PASS_KEPT_ORDER);
            }
        } else {
            s.work.other();
            let cut = self.cut_part(cb, s, walked, |cb| cb.split_pass(enc))?;
            if let Some(parts) = cut {
                reims_vgpu_vulkan::answer::count_kind(PASS_CUTS);
                if slow {
                    reims_vgpu_vulkan::answer::count_kind(PASS_SLOW_CUTS);
                    if s.paced && self.paces_here() {
                        s.paced = self.pace(&parts, s.context, &s.marks).0;
                    }
                }
                s.since = clock.now_mono();
            } else if looks.tells() {
                reims_vgpu_vulkan::answer::count_kind(PASS_KEPT_GATE);
            }
        }
        Ok(())
    }

    /// Waits, after a cut, while the buffer's parts `parts` run too far ahead of the GPU
    /// ([`Parts::wait_ahead`]), as a wait of its lane's job ([`Self::waiting`]), so the lane's
    /// next job walks meanwhile ([`super::split`], "How far ahead of the GPU"). The wait ends at
    /// once where a reset of the device begins, the buffer's queue ends (`marks`), a buffer of
    /// its context waits for its last commit ([`Self::held_back`]), or [`PACE_WAIT_MOST`] passes
    /// with none of its parts seen complete.
    ///
    /// Answers whether the walk goes on paced, which it does not where the wait was cut short or a
    /// part failed, and whether a buffer of its context cut it short: the walk then still cuts
    /// direct dispatches by their threads ([`super::split`], "Direct dispatches by their threads").
    fn pace(&self, parts: &Parts, context: u32, marks: &Marks) -> (bool, bool) {
        let clock = self.shared.platform.clock();
        let began = clock.now_mono();
        let cancel = &self.shared.commit_cancel;
        let reset = cancel.now();
        // Why the wait was cut short: 1 a reset, 2 the queue's end, 3 a buffer of the context
        // waiting, 4 the bound.
        let cut = std::cell::Cell::new(0_u64);
        let progress = std::cell::Cell::new(Progress::from(began));
        let paced = self.waiting(|| {
            parts.wait_ahead(
                || clock.now_mono(),
                |completed| {
                    let now = clock.now_mono();
                    let mut stalled = progress.get();
                    let since = stalled.since(completed, now);
                    progress.set(stalled);
                    let why = if cancel.cut_since(reset) {
                        1
                    } else if marks.commit.has_ended() {
                        2
                    } else if self.held_back(context, marks) {
                        3
                    } else if since >= PACE_WAIT_MOST {
                        4
                    } else {
                        0
                    };
                    cut.set(why);
                    #[cfg(test)]
                    if why == 0 {
                        (self.shared.pace_waits).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                    why != 0
                },
            )
        });
        if reims_vgpu_vulkan::core::trace::on() {
            let waited = clock.now_mono().saturating_duration_since(began);
            // cbpace: the walk's wait after a cut, in ns, whether it goes on paced, and why the
            // wait was cut short (0 for not, or for a failed part)
            reims_vgpu_vulkan::core::trace::event(
                "cbpace",
                &[
                    u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX),
                    u64::from(paced),
                    cut.get(),
                ],
            );
        }
        (paced, cut.get() == 3)
    }

    /// Whether a command buffer of `context` waits for the last commit of the buffer of its queue
    /// (`marks`) whose parts are out ([`super::split`], "How far ahead of the GPU"): a commit at
    /// the split's gate or a buffer dealt to two threads to take it
    /// ([`super::split::SplitGate::holds_back`]), a commit of another of the process's queues
    /// that names the queue in the commit order
    /// ([`super::commit_order::CommitMark::has_waiters`]), or one waiting for the context's
    /// tickets or range messages ([`super::sequencer::Sequencer::holds_up`]).
    fn held_back(&self, context: u32, marks: &Marks) -> bool {
        self.shared.split_gate.holds_back(context)
            || marks.commit.has_waiters()
            || self.shared.sequencer.holds_up(context)
    }

    /// Whether the command buffer could be committed now, waiting for nothing: its turn is next,
    /// every ticket before its begin is given back, its context's range messages before it are
    /// carried out, and the buffers its `COMMIT_ORDER` names are committed
    /// ([`Self::wait_to_commit`]). Waits for nothing: a lock found busy answers false.
    pub(crate) fn may_commit_now(&self) -> bool {
        if !self.turn_is_next() {
            return false;
        }
        let sequencer = &self.shared.sequencer;
        // An order that is busy now counts as not reached: the buffer waits for its next
        // encoder's end, or its commit.
        if let Some(mark) = self.mark.get()
            && sequencer.reached(self.context, mark) != Some(true)
        {
            return false;
        }
        if let (Some(context), Some(Some(asked))) = (self.context, self.ranges.get())
            && sequencer.ranges_done(context, asked) != Some(true)
        {
            return false;
        }
        (self.commit_after.borrow().iter())
            .all(|(marks, seqno)| marks.commit.reached(*seqno, Until::Committed))
    }

    /// Walks the op stream `ops` on the command buffer `cb`. `Ok(Err(..))` for a
    /// structural malformation, `Ok(Ok(()))` when the whole stream was carried out;
    /// a fault propagates as `Err`, and so does an op the platform refuses, which
    /// the lane's refusal scope takes ([`refusing`]). A walk that stops with an
    /// encoder open ends it before the command buffer goes, uncommitted, as Metal
    /// asserts on an encoder released without its end.
    fn walk_ops(
        &self,
        ops: &[u8],
        cb: &mut P::CommandBuffer,
        events: &mut EventOps,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        self.walk_begins(ops);
        self.walk_range(ops, None, cb, events, split)
    }

    /// [`Self::walk_ops`] for a command buffer whose first ops `recorded` holds, walked into `cb`
    /// ([`super::early`]): its walk goes on from theirs, in the encoder they left open.
    fn walk_after(
        &self,
        mut recorded: Recording<P>,
        ops: &[u8],
        cb: &mut P::CommandBuffer,
        events: &mut EventOps,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        self.walk_begins(ops);
        self.take_over(&recorded.decoder);
        self.walk_range(ops, recorded.encoder.take(), cb, events, split)
    }

    /// What a command buffer's walk does once, before its first op, whatever ranges it is
    /// walked in: finds the names of its op stream `ops` ([`Self::find_named`]), and forgets
    /// what an earlier walk on the handle noted of device caches.
    fn walk_begins(&self, ops: &[u8]) {
        #[cfg(test)]
        (self.shared.walks_begun).fetch_add(1, Ordering::Relaxed);
        self.find_named(ops);
        self.shapes_written.borrow_mut().clear();
        self.shapes_in_buffer.borrow_mut().clear();
        self.shapes_named.borrow_mut().clear();
        self.over_caches.borrow_mut().clear();
        self.failed.set(Failure::None);
        self.told.set(None);
        self.encoder_shapes.borrow_mut().clear();
        self.encoder_unshaped.borrow_mut().clear();
        self.slot_shapes.borrow_mut().clear();
        self.slot_pipeline.set(0);
        self.slot_addresses.borrow_mut().clear();
        self.firsts.set((0, 0));
        self.events_walked.set(0);
    }

    /// [`Self::walk_ops`]' walk of `ops`, the whole of a command buffer's op stream, a range of it
    /// that starts at an encoder's begin, or its rest, inside `encoder` where what is before it
    /// left one open, after what it does once ([`Self::walk_begins`]).
    fn walk_range(
        &self,
        ops: &[u8],
        mut encoder: Option<OpenEncoder<P>>,
        cb: &mut P::CommandBuffer,
        events: &mut EventOps,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        let walked = refusing(|| self.walk(ops, cb, &mut encoder, events, split));
        if let Some(open) = encoder.take() {
            end_abandoned(open);
        }
        walked
    }

    /// [`Self::walk_ops`] for a command buffer whose op stream `ops` is cut at `cuts` into chunks
    /// dealt to two threads at once ([`super::split`], "Two threads at once"), `queue` and `seqno`
    /// its queue and its message's, for the trace: this thread walks the first chunk and those
    /// [`helper_chunks`] leaves it, and a helper ([`super::helpers`]) the others, each thread its
    /// chunks in their order, handed over at once, on a handle of its own
    /// ([`GraphicsDecoder::twin`]), each chunk into a command buffer of its own that the platform
    /// makes on the buffer's queue before any is walked ([`CommandBuffer::part`]), each while the
    /// queue holds room, the first chunk into `cb`; where the platform makes none, or the queue's
    /// room runs out first, the buffer is walked as a whole is. After each of its own
    /// chunks this thread commits every chunk walked, in their order, as a part
    /// ([`CommandBuffer::commit_part`]), waiting for the helper only for the chunk it is to commit
    /// next ([`Self::commit_dealt`]), so the GPU starts on each part while the rest is walked; the
    /// last chunk's command buffer is `cb` from then on, the last part, which its handlers and
    /// records go on. Chunks no helper started by the end of the first are taken back and walked
    /// here, into `cb`, as a whole walk goes on. A walk that faults or stops in a chunk answers as
    /// the first such chunk in their order does, nothing at or after it committed
    /// ([`Self::first_fault`]). Each op is walked once, on one handle or the other.
    fn walk_dealt(
        &self,
        ops: &[u8],
        cuts: &[usize],
        (queue, seqno): (u64, u64),
        cb: &mut P::CommandBuffer,
        events: &mut EventOps,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        let Some((in_flight, out)) =
            (split.as_ref()).map(|s| (Arc::clone(&s.in_flight), Arc::clone(&s.out)))
        else {
            return self.walk_ops(ops, cb, events, split);
        };
        let stands = &self.shared.stands;
        let ends = cuts.iter().copied().chain(std::iter::once(ops.len()));
        let chunks: Vec<Range<usize>> = (std::iter::once(0).chain(cuts.iter().copied()))
            .zip(ends)
            .map(|(start, end)| start..end)
            .collect();
        let n = chunks.len();
        // Every chunk's command buffer but the first's, made now from `cb`, which holds no op of
        // the walk's, each with its place among its queue's command buffers: so the walk makes
        // none while parts of it wait uncommitted, which the queue's room for command buffers
        // would hold up for good where it is full. Each is made only while the queue holds room,
        // as a cut's is ([`Self::split_here`]): [`deal`] took the room there was as it started,
        // and other walks and begins make command buffers on the queue meanwhile.
        let mut parts = Vec::with_capacity(n - 1);
        for _ in 1..n {
            let room = in_flight.load(Ordering::Acquire) < TAKE_IN_FLIGHT_MAX;
            match if room { cb.part() } else { None } {
                Some(part) => parts.push((part, InFlight::new(&in_flight, &out, stands))),
                None => {
                    drop(parts);
                    return self.walk_ops(ops, cb, events, split);
                }
            }
        }
        let helper = helper_chunks(&chunks);
        let (mut theirs, mut ours) = (Vec::new(), VecDeque::new());
        for (i, part) in (1..n).zip(parts) {
            if helper[i] {
                theirs.push((i, part));
            } else {
                ours.push_back(part);
            }
        }
        self.walk_begins(ops);
        let slots = Slots::new(n);
        let clock = self.shared.platform.clock();
        let handed = clock.now_mono();
        let job = {
            // The helper's chunks, copied: a hand outlives no borrow of the message.
            let mut bytes = Vec::with_capacity(ops.len() / 2 + 1);
            let theirs: Vec<Theirs<P>> = (theirs.into_iter())
                .map(|(i, part)| {
                    let at = bytes.len();
                    bytes.extend_from_slice(&ops[chunks[i].clone()]);
                    (i, at..bytes.len(), part)
                })
                .collect();
            let twin = self.twin();
            let slots = Arc::clone(&slots);
            // Part of this walk's entry, which waits for it ([`crate::entry::run_within`]).
            move || {
                crate::entry::run_within(|| {
                    let ending = slots.ending();
                    twin.walk_chunks(&bytes, theirs, &slots, handed);
                    drop((twin, ending));
                });
            }
        };
        let hand = self.shared.helpers.hand(Box::new(job));
        let walking = WalkGuard(&hand, &slots);
        #[cfg(test)]
        if self.shared.helper_first.load(Ordering::Relaxed) {
            hand.wait_started();
        }
        let mut deal = Deal {
            chunks: &chunks,
            helper: &helper,
            slots: &slots,
            hand: &hand,
            ours,
            in_flight,
            out,
            stands: Arc::clone(stands),
            own: (0..n).map(|_| None).collect(),
            next: 0,
            place: None,
            handed,
            queue,
            seqno,
            stats: DealStats::default(),
        };
        let walked = self.deal_here(ops, &mut deal, cb, events, split);
        // The helper's walk ends before this one's, which it is part of.
        drop(walking);
        let s = &deal.stats;
        // Every chunk walked in its deal: what its queue's next buffer is cut by.
        if let Some(split) = split.as_ref().filter(|_| deal.next == n) {
            split.rate.dealt(ops.len(), s.walk_here + s.walk_helper);
        }
        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        let bytes = |theirs: bool| -> u64 {
            let dealt = chunks.iter().zip(&helper).filter(|(_, h)| **h == theirs);
            dealt.map(|(c, _)| c.len()).sum::<usize>() as u64
        };
        // cbpar: queue, seqno, its chunks, the bytes of this thread's and of the helper's, 1
        // where the helper's were taken back (else 0), this thread's walk of its chunks, the hand
        // to the helper's start, the helper's walk of its chunks, this thread's waits for them and
        // how many it waited for, and the hand to the walk's end, each in ns
        reims_vgpu_vulkan::core::trace::event(
            "cbpar",
            &[
                queue,
                seqno,
                n as u64,
                bytes(false),
                bytes(true),
                u64::from(s.back),
                ns(s.walk_here),
                s.helper_began.map_or(0, ns),
                ns(s.walk_helper),
                ns(s.waited),
                s.waits,
                ns(clock.now_mono().saturating_duration_since(handed)),
            ],
        );
        walked
    }

    /// [`Self::walk_dealt`] on this thread: its chunks walked, and every chunk committed in
    /// their order.
    fn deal_here(
        &self,
        ops: &[u8],
        deal: &mut Deal<'_, P>,
        cb: &mut P::CommandBuffer,
        events: &mut EventOps,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        let n = deal.chunks.len();
        let clock = self.shared.platform.clock();
        for k in (0..n).filter(|&k| !deal.helper[k]) {
            let began = clock.now_mono();
            let chunk = &ops[deal.chunks[k].clone()];
            let outcome = self.walk_range(chunk, None, cb, events, &mut None);
            let walk = clock.now_mono().saturating_duration_since(began);
            deal.stats.walk_here += walk;
            // No helper took its chunks: they are walked here, as a whole walk goes on from the
            // first chunk's last encoder's end, where it may cut a part; the command buffers made
            // for the later chunks are let go of unused.
            if k == 0
                && let Some(job) = deal.hand.take_back()
            {
                drop(job);
                deal.ours.clear();
                deal.stats.back = true;
                if let Err(e) = outcome? {
                    return Ok(Err(e));
                }
                let rest = &ops[deal.chunks[1].start..];
                self.split_here(cb, split, rest)?;
                return self.walk_range(rest, None, cb, events, split);
            }
            let began = began.saturating_duration_since(deal.handed);
            let walked = self.walked(None, outcome, began, walk);
            if !walked.walked() {
                return self.first_fault(k, walked, deal);
            }
            // This thread's next chunk goes into its own command buffer, `cb` from now on.
            deal.own[k] = Some(match deal.ours.pop_front() {
                Some((part, place)) => {
                    let done = std::mem::replace(cb, part);
                    let done_place = deal.place.replace(place);
                    Walked {
                        cb: Some((done, done_place)),
                        ..walked
                    }
                }
                None => walked,
            });
            let committed = self.commit_dealt(k, false, deal, cb, split)?;
            if let Err(e) = committed {
                return Ok(Err(e));
            }
        }
        self.commit_dealt(n - 1, true, deal, cb, split)
    }

    /// A chunk just walked into `cb` ([`Walked`]), with `outcome`, taking what its walk noted: its
    /// walk started `began` after the hand-over and took `walk`.
    fn walked(
        &self,
        cb: Option<(P::CommandBuffer, Option<InFlight>)>,
        outcome: RaiseResult<Result<(), DecodeError>>,
        began: Duration,
        walk: Duration,
    ) -> Walked<P> {
        Walked {
            cb,
            outcome,
            shapes: std::mem::take(&mut *self.shapes_written.borrow_mut()),
            shapes_in_buffer: std::mem::take(&mut *self.shapes_in_buffer.borrow_mut()),
            named: std::mem::take(&mut *self.shapes_named.borrow_mut()),
            over: std::mem::take(&mut *self.over_caches.borrow_mut()),
            failure: self.failed.take(),
            told: self.told.take(),
            firsts: self.firsts.take(),
            began,
            walk,
        }
    }

    /// A helper's walk of its chunks of a buffer dealt to two threads ([`Self::walk_dealt`]), on
    /// the twin of the walk's handle: each of `chunks` (its index among the buffer's, its ops in
    /// `bytes`, and its command buffer) walked, and published to its slot. It stops at a chunk it
    /// may not start ([`Slots::starts`]), and after one whose walk faults or stops.
    fn walk_chunks(
        &self,
        bytes: &[u8],
        chunks: Vec<Theirs<P>>,
        slots: &Slots<Walked<P>>,
        handed: MonoTime,
    ) {
        let clock = self.shared.platform.clock();
        for (at, range, (mut cb, place)) in chunks {
            if !slots.starts(at) {
                return;
            }
            let began = clock.now_mono();
            let mut events = EventOps::default();
            let outcome = self.walk_range(&bytes[range], None, &mut cb, &mut events, &mut None);
            let walk = clock.now_mono().saturating_duration_since(began);
            let began = began.saturating_duration_since(handed);
            let walked = self.walked(Some((cb, Some(place))), outcome, began, walk);
            let went_on = walked.walked();
            slots.fill(at, walked);
            if !went_on {
                return;
            }
        }
    }

    /// Commits, as parts, each chunk of a walk dealt to two threads from its next one through
    /// `through`, in their order ([`Self::walk_dealt`]), waiting for the helper's walk of one
    /// only where it is next: where the gate of the buffer's context is held, or the buffer could
    /// be committed now and its gate is free ([`Self::may_commit_now`], [`SplitGate::try_split`]);
    /// else nothing, and the walk goes on, unless `end`, at the walk's end, where it waits to
    /// commit as its commit would ([`Self::wait_to_commit`], [`SplitGate::split`]). The last chunk
    /// is not committed: its command buffer is `cb` from then on, the buffer's last part. The first
    /// chunk in their order whose walk faulted or stopped answers for the walk, nothing at or after
    /// it committed. What each chunk's walk saw written of device caches goes to the
    /// buffer's in their order.
    ///
    /// [`SplitGate::try_split`]: super::split::SplitGate::try_split
    /// [`SplitGate::split`]: super::split::SplitGate::split
    fn commit_dealt(
        &self,
        through: usize,
        end: bool,
        deal: &mut Deal<'_, P>,
        cb: &mut P::CommandBuffer,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        let Some(s) = split.as_mut() else {
            return Err(op_fault("a dealt command buffer may not be cut"));
        };
        let last = deal.chunks.len() - 1;
        let clock = self.shared.platform.clock();
        while deal.next <= through {
            let j = deal.next;
            // A part goes now where it could be committed now, as a cut does; at the walk's end,
            // once every wait of its commit is met, holding its context's gate then.
            if j < last && s.hold.is_none() {
                let now = (self.may_commit_now())
                    .then(|| self.shared.split_gate.try_split(s.context))
                    .flatten();
                s.hold = match now {
                    Some(hold) => Some(hold),
                    None if end => {
                        self.wait_to_commit();
                        Some(self.waiting(|| self.shared.split_gate.split(s.context)))
                    }
                    None => return Ok(Ok(())),
                };
            }
            let (chunk, waited) = match deal.own[j].take() {
                Some(chunk) => (chunk, Duration::ZERO),
                None => {
                    let waiting = clock.now_mono();
                    let (chunk, did) = deal.slots.wait_for(j, || {
                        #[cfg(test)]
                        (self.shared.deal_waits).fetch_add(1, Ordering::Relaxed);
                    });
                    let waited = clock.now_mono().saturating_duration_since(waiting);
                    reims_vgpu_vulkan::core::long_waits::waited("deal-chunk", waited);
                    deal.stats.waited += waited;
                    deal.stats.waits += u64::from(did);
                    let Some(chunk) = chunk else {
                        return Err(op_fault("a dealt chunk was walked by no helper"));
                    };
                    deal.stats.walk_helper += chunk.walk;
                    deal.stats.helper_began = deal.stats.helper_began.or(Some(chunk.began));
                    (chunk, waited)
                }
            };
            let Walked {
                cb: walked_into,
                outcome,
                shapes,
                shapes_in_buffer,
                named,
                over,
                failure,
                told,
                firsts: (compute, render),
                began,
                walk,
            } = chunk;
            if let Err(e) = outcome? {
                return Ok(Err(e));
            }
            deal.next = j + 1;
            self.fail(failure);
            if let Some(cause) = told {
                self.note_refused_named(cause);
            }
            // Its firsts follow those of the chunks before it, before any of it is committed.
            if let Some(names) = self.work_names.borrow().as_ref() {
                names.note_firsts(compute, render);
            }
            merge_in_buffer(
                &mut self.shapes_in_buffer.borrow_mut(),
                &ids(&self.shapes_written.borrow()),
                &ids(&shapes),
                &shapes_in_buffer,
            );
            self.shapes_written.borrow_mut().extend(shapes);
            let mut seen = self.shapes_named.borrow_mut();
            for shape in named {
                if !seen.contains(&shape) {
                    seen.push(shape);
                }
            }
            drop(seen);
            let mut noted = self.over_caches.borrow_mut();
            for block in over {
                if !noted.contains(&block) {
                    noted.push(block);
                }
            }
            drop(noted);
            // cbdeal: queue, seqno, the chunk, 1 where the helper walked it (else 0), its op
            // bytes, the hand to its walk's start, its walk, this thread's wait for it, and the
            // hand to now, each in ns
            let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
            reims_vgpu_vulkan::core::trace::event(
                "cbdeal",
                &[
                    deal.queue,
                    deal.seqno,
                    j as u64,
                    u64::from(deal.helper[j]),
                    deal.chunks[j].len() as u64,
                    ns(began),
                    ns(walk),
                    ns(waited),
                    ns(clock.now_mono().saturating_duration_since(deal.handed)),
                ],
            );
            if j == last {
                // The last part: its place is the buffer's.
                if let Some((part, _)) = walked_into {
                    *cb = part;
                }
                deal.place = None;
                continue;
            }
            // A part, committed: one walked into `cb` is let go of once the last chunk's command
            // buffer takes its place there. The part's handler holds its place among its queue's
            // command buffers, or one of its own for the buffer's first, whose place goes on to
            // its last part.
            let (part, place) = match walked_into {
                Some((part, place)) => (Some(part), place),
                None => (None, deal.place.take()),
            };
            let place = (place
                .unwrap_or_else(|| InFlight::new(&deal.in_flight, &deal.out, &deal.stands)))
            .commits_part(s.context);
            let parts = Arc::clone(
                (s.parts).get_or_insert_with(|| Arc::new(Parts::on(Arc::clone(&s.rate)))),
            );
            let committing = part.as_ref().unwrap_or(&*cb);
            committing.add_completion_seen_handler(parts.part_handler(place, None));
            committing.commit_part()?;
            self.note_part_cut();
        }
        Ok(Ok(()))
    }

    /// The answer of a walk dealt to two threads ([`Self::walk_dealt`]) whose chunk `at`, `fault`,
    /// faulted or stopped: the first such chunk's in their order.
    /// The helper starts no chunk from `at` on, and this thread waits for its walk of each chunk
    /// before it not yet taken; nothing more is committed.
    fn first_fault(
        &self,
        at: usize,
        fault: Walked<P>,
        deal: &Deal<'_, P>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        deal.slots.stop_at(at);
        let before = deal.own.iter().enumerate().take(at).skip(deal.next);
        for (j, _) in before.filter(|(_, own)| own.is_none()) {
            match deal.slots.wait_for(j, || {}).0 {
                Some(chunk) if !chunk.walked() => return chunk.outcome,
                Some(_) => {}
                None => return Err(op_fault("a dealt chunk was walked by no helper")),
            }
        }
        fault.outcome
    }

    /// Finds the first [`NAMES_AT_ONCE`] objects of the current context that the compute and
    /// render ops of the command buffer's op stream `ops` name ([`each_named`]), of the first
    /// [`NAMES_READ`] names, and that its view of the context's table has not found yet, in that
    /// view, where it has one: [`FOUND_A_HOLD`] under each hold of the table's lock
    /// ([`View::find_all`]). The walk then answers them from the view's names, as it would have
    /// found them as it reached them, and takes no lock of the table's for them between the
    /// commands it encodes. A name the view found already is not looked for again, so a draw's
    /// names, which the draws after it name again, are looked for once; one among the last
    /// [`NAMES_RECENT`] it read is not looked at again.
    ///
    /// [`View::find_all`]: super::tables::View::find_all
    pub(super) fn find_named(&self, ops: &[u8]) {
        let Some(context) = self.context else {
            return;
        };
        let views = self.views.borrow();
        let Some(view) = views.iter().find(|v| v.context().id == context) else {
            return;
        };
        let mut ids = [0u64; FOUND_A_HOLD];
        let (mut n, mut looked, mut read) = (0, 0, 0);
        let (mut recent, mut kept) = ([0u64; NAMES_RECENT], 0);
        each_named(ops, |id| {
            read += 1;
            let again = recent[..kept.min(NAMES_RECENT)].contains(&id);
            if !again {
                recent[kept % NAMES_RECENT] = id;
                kept += 1;
            }
            if !again && self.owned(id) && !view.found(id) {
                ids[n] = id;
                n += 1;
                looked += 1;
                if n == FOUND_A_HOLD {
                    view.find_all(ids);
                    n = 0;
                }
            }
            looked < NAMES_AT_ONCE && read < NAMES_READ
        });
        view.find_all(ids[..n].iter().copied());
    }

    /// The platform's answer to the writers' fence update the walk added at a guest encoder's end
    /// ([`Self::writes_fence`]): refused, the host's copies of the encoder's writes after it
    /// cannot wait for them, so the command buffer fails with the internal error, counted
    /// ([`FENCE_REFUSED`], the process's first logged; `surface_cache`'s module doc, "Refused
    /// copies").
    fn fence_updated(&self, updated: Encoded) {
        if updated.recorded() {
            return;
        }
        self.fail(Failure::Internal);
        reims_vgpu_vulkan::counted_warn!(
            FENCE_REFUSED,
            "the platform refused the writers' fence update at a guest encoder's end, which the \
             host's copies of its writes wait for: the command buffer fails"
        );
    }

    /// The writers' fence ([`super::surface_cache::Caches::writes_fence`]) where the encoder being
    /// walked noted a use that may write a shape whose plane has another or whose cache a texture
    /// over its buffer lies over ([`Self::note_shape`]), or such a texture
    /// ([`Self::note_unshaped`]), for it to update as it ends; `None` where it noted none.
    fn writes_fence(&self, cb: &P::CommandBuffer) -> Option<P::Fence> {
        if !(self.surface_caches).shares_plane(&self.encoder_shapes.borrow())
            && self.encoder_unshaped.borrow().is_empty()
        {
            return None;
        }
        self.surface_caches.writes_fence(&cb.device()?)
    }

    /// The guest's `synchronizeResource:` of a texture or `synchronizeTexture:slice:level:`, op
    /// `tag` of body `body`, in its blit encoder `enc` of `cb`: where the texture lies over an
    /// IOSurface whose block has a device cache, the cache's write goes into the surface's pages
    /// there, after the guest's work before the op, the shapes the walk saw written so far among
    /// it ([`super::surface_cache::Caches::synchronize`]), and `events` keeps what lands a staged
    /// copy's bytes before the buffer's completion is posted. Where the platform refused the copy
    /// the buffer fails (`surface_cache`'s module doc, "Refused copies"). Nothing for any other
    /// op or resource. A body too short is left to the op's own decode, which faults.
    fn synchronize_surface(
        &self,
        tag: u16,
        body: &[u8],
        cb: &P::CommandBuffer,
        enc: &P::BlitEncoder,
        events: &mut EventOps,
    ) -> RaiseResult<()> {
        let id = match tag {
            RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE => {
                match RgfxBlitOpSynchronizeResource::read_from_prefix(body) {
                    Ok((m, _)) if m.resource_kind == RGFX_BLIT_RESOURCE_TEXTURE => {
                        m.resource_obj_id
                    }
                    _ => return Ok(()),
                }
            }
            RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE => {
                match RgfxBlitOpSynchronizeTexture::read_from_prefix(body) {
                    Ok((m, _)) => m.texture_obj_id,
                    Err(_) => return Ok(()),
                }
            }
            _ => return Ok(()),
        };
        let Some(block) = self.surface_block_of(id) else {
            return Ok(());
        };
        let Some(device) = cb.device() else {
            return Ok(());
        };
        let written: Vec<u64> = (self.shapes_written.borrow().iter())
            .filter(|(b, _)| *b == block)
            .map(|(_, shape)| shape.id())
            .collect();
        let (failure, landing) =
            (self.surface_caches).synchronize(&device, enc, block, &written)?;
        self.fail(failure);
        events.synced.extend(landing);
        Ok(())
    }

    /// The block of the IOSurface texture `id` lies over, where it is one or a view of one: a
    /// view of a shape's image, or a texture over the surface's buffer, whose span is the block's
    /// in each.
    fn surface_block_of(&self, id: u64) -> Option<u64> {
        let entry = self.entry(id)?;
        if !entry.texels_in_cache() && entry.place.is_none() {
            return None;
        }
        entry.span.map(|(block, _)| block)
    }

    /// The encoder just ended in `cb` may have written the shapes its uses
    /// noted ([`Self::note_shape`]), and the caches' buffers through the textures over them its
    /// uses noted ([`Self::note_unshaped`]): each other shape of their planes takes the write in
    /// `cb` before the next encoder ([`super::surface_cache::Caches::reconcile_shapes`]), and a
    /// buffer a texture lies over takes the shapes' writes and gives the shapes its own, so it
    /// reads the write through any texture over the plane, as the Macs' next encoders read it
    /// (docs/graphics-kext/dgpu-oracle.md, Q37).
    fn reconcile_shapes(&self, cb: &P::CommandBuffer) {
        self.slots_end();
        let written = std::mem::take(&mut *self.encoder_shapes.borrow_mut());
        let over = std::mem::take(&mut *self.encoder_unshaped.borrow_mut());
        if written.is_empty() && over.is_empty() {
            return;
        }
        let (failure, in_buffer) = self.surface_caches.reconcile_shapes(cb, &written, &over);
        self.fail(failure);
        if !in_buffer.is_empty() {
            let mut noted = self.shapes_in_buffer.borrow_mut();
            for pair in in_buffer {
                if !noted.contains(&pair) {
                    noted.push(pair);
                }
            }
        }
    }

    /// [`Self::walk_ops`]'s walk, `encoder` the one it holds open, `split` where it may commit
    /// the buffer in parts ([`Self::split_here`]), each next part then `cb`.
    fn walk(
        &self,
        ops: &[u8],
        cb: &mut P::CommandBuffer,
        encoder: &mut Option<OpenEncoder<P>>,
        events: &mut EventOps,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        if let Err(e) = self.walk_open(ops, cb, encoder, events, split)? {
            return Ok(Err(e));
        }
        if encoder.is_some() {
            return Err(op_fault("the op stream ended with an encoder still open"));
        }
        Ok(Ok(()))
    }

    /// [`Self::walk`] of ops that may end inside an encoder, which is `encoder` then.
    pub(super) fn walk_open(
        &self,
        mut ops: &[u8],
        cb: &mut P::CommandBuffer,
        encoder: &mut Option<OpenEncoder<P>>,
        events: &mut EventOps,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        #[cfg(test)]
        let (mut index, hook) = (0, self.walk_hook());
        while !ops.is_empty() {
            let Some((tag, body, len)) = next_op(ops) else {
                return Ok(Err(DecodeError::Malformed));
            };
            match op_group(tag) {
                RGFX_OP_GROUP_FRAMING => {
                    let event = matches!(tag, RGFX_OP_SIGNAL_EVENT | RGFX_OP_WAIT_EVENT);
                    if event && let Some(s) = split.as_mut() {
                        s.paced = false;
                        s.queued_threads = None;
                    }
                    // Counted as a stand-in reads the buffer's event ops ([`event_ops`]), for
                    // where a video op's hand-off lies among them ([`video::HandOff`]).
                    if event && RgfxOpEvent::read_from_prefix(body).is_ok() {
                        self.events_walked.set(self.events_walked.get() + 1);
                    }
                    self.framing_op((tag, body, &ops[len..]), cb, encoder, events)?;
                    if tag == RGFX_OP_ENCODER_END {
                        self.reconcile_shapes(cb);
                    }
                    if tag == RGFX_OP_ENCODER_END && len < ops.len() {
                        self.split_here(cb, split, &ops[len..])?;
                    }
                }
                // An op of an encoder skipped whole ([`OpenEncoder::Skipped`]): dropped.
                group if matches!(encoder.as_ref(), Some(OpenEncoder::Skipped(g)) if *g == group) =>
                    {}
                RGFX_OP_GROUP_RENDER => {
                    let Some(OpenEncoder::Render(enc, pass)) = encoder.as_ref() else {
                        return Err(no_encoder(tag, "render"));
                    };
                    // This op and the render ops after it, up to the first of another group,
                    // one run of the encoder's ([`RenderEncoder::encoding`]).
                    match enc.encoding(|| self.render_ops(ops, enc, pass, cb, split))? {
                        Ok(rest) => ops = rest,
                        Err(e) => return Ok(Err(e)),
                    }
                    if let Some(s) = split.as_mut() {
                        s.work.other();
                    }
                    continue;
                }
                RGFX_OP_GROUP_COMPUTE => {
                    let Some(OpenEncoder::Compute(enc, marks)) = encoder.as_ref() else {
                        return Err(no_encoder(tag, "compute"));
                    };
                    // A dispatch while a slot of the encoder's state holds a refused object is
                    // dropped ([`refused`]).
                    if !(marks.drops_draws() && compute::dispatches(tag)) {
                        if compute::dispatches(tag) {
                            self.first_dispatch();
                            if let Some(s) = split.as_mut() {
                                s.work.dispatch(tag, body);
                            }
                        }
                        match compute::decode_op(tag, body, self, enc, marks) {
                            Ok(true) => {}
                            Ok(false) => return Err(unknown_op(tag)),
                            Err(raise) => contain(raise)?,
                        }
                    }
                }
                RGFX_OP_GROUP_BLIT => {
                    let Some(OpenEncoder::Blit(enc)) = encoder.as_ref() else {
                        return Err(no_encoder(tag, "blit"));
                    };
                    if let Some(s) = split.as_mut() {
                        s.work.mix();
                    }
                    // A synchronize of a texture over a surface copies the cache's write into its
                    // pages first, the platform's own synchronize after it.
                    if let Err(raise) = self.synchronize_surface(tag, body, cb, enc, events) {
                        contain(raise)?;
                    }
                    match blit::decode_op(tag, body, self, enc) {
                        Ok(true) => {}
                        Ok(false) => return Err(unknown_op(tag)),
                        Err(raise) => contain(raise)?,
                    }
                }
                RGFX_OP_GROUP_VIDEO => {
                    let Some(OpenEncoder::Video(session)) = encoder.as_ref() else {
                        return Err(no_encoder(tag, "video"));
                    };
                    if let Some(s) = split.as_mut() {
                        s.work.other();
                    }
                    let landings = (&mut events.landings, &mut events.decodes);
                    match video::decode_op(tag, body, self, session, cb, landings) {
                        Ok(true) => {}
                        Ok(false) => return Err(unknown_op(tag)),
                        Err(raise) => contain(raise)?,
                    }
                }
                _ => return Err(unknown_op(tag)),
            }
            ops = &ops[len..];
            #[cfg(test)]
            if let Some(hook) = &hook {
                hook(index);
            }
            #[cfg(test)]
            {
                index += 1;
            }
        }
        Ok(Ok(()))
    }

    /// The render ops at the start of `ops`, on `enc`, whose pass `pass` describes, up to the
    /// first op of another group or the stream's end: what is left of `ops`, or a malformed op's
    /// error, each as [`Self::walk`] answers it at that op.
    ///
    /// Only an op's binding marks a slot that holds a refused object, or ends its mark
    /// ([`refused`]), so whether a slot of the encoder's state holds one, and a draw is dropped, is
    /// read again after each op [`render::decode_op`] carries out alone.
    fn render_ops<'o>(
        &self,
        mut ops: &'o [u8],
        enc: &P::RenderEncoder,
        pass: &render::PassFacts,
        cb: &mut P::CommandBuffer,
        split: &mut Option<Splitting>,
    ) -> RaiseResult<Result<&'o [u8], DecodeError>> {
        let mut refused = pass.refused.drops_draws();
        let mut run = Run::new();
        let mut looks = PassLooks::of(split.as_ref(), ops.len());
        while !ops.is_empty() {
            // The common ops go to the encoder together, in their order; each other op, after
            // them. While a slot holds a refused object, each op goes alone, as a bind ends its
            // slot's mark, and while one of the encoder's state does, a draw is dropped. The ops are
            // counted for a look as they are sent, not one by one, which each draw would pay for.
            // Where the walk looks at each op, each goes alone too.
            if looks.every != 1
                && !refused
                && !pass.refused.any()
                && let Some((entry, len)) = self.gathered(ops)
            {
                if run.is_full() {
                    let sent = run.send(enc);
                    if looks.due_after(sent) {
                        self.cut_pass_here(&mut looks, ops, enc, cb, split)?;
                    }
                }
                run.push(entry);
                ops = &ops[len..];
                continue;
            }
            let sent = run.send(enc);
            if looks.due_after(sent + 1) {
                self.cut_pass_here(&mut looks, ops, enc, cb, split)?;
            }
            let Some((tag, body, len)) = next_op(ops) else {
                return Ok(Err(DecodeError::Malformed));
            };
            if op_group(tag) != RGFX_OP_GROUP_RENDER {
                break;
            }
            if !(refused && render::draws(tag)) {
                match render::decode_op(tag, body, self, enc, pass) {
                    Ok(true) => {}
                    Ok(false) => return Err(unknown_op(tag)),
                    Err(raise) => contain(raise)?,
                }
                refused = pass.refused.drops_draws();
            }
            ops = &ops[len..];
        }
        run.send(enc);
        looks.walked(ops.len(), split);
        Ok(Ok(ops))
    }

    /// The entry of a run at the start of `ops`, and the bytes of its ops: a bind, a state or a
    /// draw a frame is mostly made of ([`RunCmd`]), whose body reads and whose object resolves, as
    /// [`render::decode_op`] reads each; a `SET_VERTEX_BUFFER` and the plain draw after it are one
    /// ([`Self::vertex_draw`]). `None` for anything else, a nil pipeline and a range of samplers
    /// but one of one among them, which the walk then carries out an op at a time, faulting where
    /// each op does. The lookups note what the op's own do, in its order, and a miss is looked up
    /// again by the op. Inlined at the render walk's loops: out of line, each op's look went
    /// through a call, and its answer through memory.
    #[inline(always)]
    fn gathered<'s>(&'s self, ops: &[u8]) -> Option<(RunCmd<'s, P>, usize)> {
        #[cfg(test)]
        if GATHERS.get() != Gathers::All {
            let (draw, len) = self.vertex_draw(ops)?;
            return Some((RunCmd::VertexDraw(draw), len));
        }
        let (tag, body, len) = next_op(ops)?;
        let entry = match tag {
            RGFX_OP_RENDER_SET_VERTEX_BUFFER => {
                if let Some((draw, len)) = self.vertex_draw(ops) {
                    return Some((RunCmd::VertexDraw(draw), len));
                }
                let m = read::<RgfxOpSetBuffer>(body)?;
                RunCmd::VertexBuffer {
                    buffer: (self.slot_buffer((refused::Stage::Vertex, m.index), m.buffer_obj_id))
                        .ok()?,
                    offset: m.offset,
                    index: m.index,
                }
            }
            RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET => {
                let m = read::<RgfxOpSetBufferOffset>(body)?;
                RunCmd::VertexBufferOffset {
                    offset: m.offset,
                    index: m.index,
                }
            }
            RGFX_OP_RENDER_SET_FRAGMENT_BUFFER => {
                let m = read::<RgfxOpSetBuffer>(body)?;
                RunCmd::FragmentBuffer {
                    buffer: (self
                        .slot_buffer((refused::Stage::Fragment, m.index), m.buffer_obj_id))
                    .ok()?,
                    offset: m.offset,
                    index: m.index,
                }
            }
            RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET => {
                let m = read::<RgfxOpSetBufferOffset>(body)?;
                RunCmd::FragmentBufferOffset {
                    offset: m.offset,
                    index: m.index,
                }
            }
            RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE => {
                let m = read::<RgfxOpSetTexture>(body)?;
                let slot = (refused::Stage::Fragment, m.index);
                RunCmd::FragmentTexture {
                    texture: self.slot_texture(slot, m.texture_obj_id).ok()?,
                    index: m.index,
                }
            }
            RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES => {
                let m = read::<RgfxOpBindRange>(body)?;
                if m.length != 1 {
                    return None;
                }
                let bound = body.get(size_of::<RgfxOpBindRange>()..)?;
                let bound = read::<RgfxSamplerBinding>(bound)?;
                RunCmd::FragmentSampler {
                    sampler: self.get_sampler(bound.sampler_obj_id).ok()?,
                    index: m.location,
                }
            }
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE => {
                let m = read::<RgfxOpSetPipelineState>(body)?;
                let state = self.get_render_pipeline(m.pipeline_obj_id).ok()??;
                self.pipeline_bound(m.pipeline_obj_id);
                self.pipeline_set(true, m.pipeline_obj_id);
                RunCmd::Pipeline(state)
            }
            RGFX_OP_RENDER_SET_VIEWPORT => {
                RunCmd::Viewport(render::viewport(&read::<RgfxOpViewport>(body)?))
            }
            RGFX_OP_RENDER_SET_SCISSOR_RECT => {
                let m = read::<RgfxOpScissorRect>(body)?;
                RunCmd::ScissorRect(render::scissor_rect(&m))
            }
            _ => RunCmd::Draw(render::draw(tag, body, self).ok()??),
        };
        Some((entry, len))
    }

    /// The draw at the start of `ops`, and the bytes of its two ops: a `SET_VERTEX_BUFFER` whose
    /// body reads and whose buffer resolves, then a `DRAW_PRIMITIVES` whose body reads, or a
    /// `DRAW_INDEXED_PRIMITIVES` whose body reads and whose index buffer resolves, as
    /// [`render::decode_op`] reads each. `None` for anything else, which the walk then carries out
    /// an op at a time, faulting where each op does. The lookup notes what the op's own notes, the
    /// buffer handed to a draw ([`Self::slot_buffer`]), and a miss is looked up again by the op.
    #[inline(always)]
    pub(super) fn vertex_draw<'s>(&'s self, ops: &[u8]) -> Option<(VertexDraw<'s, P>, usize)> {
        #[cfg(test)]
        if GATHERS.get() == Gathers::None {
            return None;
        }
        let (RGFX_OP_RENDER_SET_VERTEX_BUFFER, body, len) = next_op(ops)? else {
            return None;
        };
        let (bind, _) = RgfxOpSetBuffer::read_from_prefix(body).ok()?;
        let (tag, body, draw_len) = next_op(&ops[len..])?;
        let (buffer, primitive_type, vertices) = match tag {
            RGFX_OP_RENDER_DRAW_PRIMITIVES => {
                let (draw, _) = RgfxOpDrawPrimitives::read_from_prefix(body).ok()?;
                let vertices = Vertices::Run {
                    start: draw.vertex_start,
                    count: draw.vertex_count,
                };
                let buffer = (self
                    .slot_buffer((refused::Stage::Vertex, bind.index), bind.buffer_obj_id))
                .ok()?;
                (buffer, draw.primitive_type, vertices)
            }
            RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES => {
                let (draw, _) = RgfxOpDrawIndexedPrimitives::read_from_prefix(body).ok()?;
                let buffer = (self
                    .slot_buffer((refused::Stage::Vertex, bind.index), bind.buffer_obj_id))
                .ok()?;
                let vertices = Vertices::Indexed {
                    count: draw.index_count,
                    index_type: draw.index_type,
                    buffer: self.require_buffer(draw.index_buffer_obj_id).ok()?,
                    offset: draw.index_buffer_offset,
                };
                (buffer, draw.primitive_type, vertices)
            }
            _ => return None,
        };
        let draw = VertexDraw {
            buffer,
            offset: bind.offset,
            index: bind.index,
            primitive_type,
            vertices,
        };
        Some((draw, len + draw_len))
    }

    /// A framing op, `tag` with `body` and the stream's `rest` after it: open the encoder its
    /// `ENCODER_BEGIN_*` names, end the open one, or signal or wait for an event between
    /// encoders. An already-open encoder at a begin or at an event op, or no open encoder at an
    /// end, faults.
    fn framing_op(
        &self,
        (tag, body, rest): (u16, &[u8], &[u8]),
        cb: &P::CommandBuffer,
        encoder: &mut Option<OpenEncoder<P>>,
        events: &mut EventOps,
    ) -> RaiseResult<()> {
        match tag {
            RGFX_OP_ENCODER_BEGIN_RENDER => {
                already_open(encoder, "ENCODER_BEGIN_RENDER")?;
                self.in_blit.set(false);
                let built = self.build_render_pass(body, |count| {
                    cb.device()
                        .is_some_and(|d| makes_sample_count(&d.caps(), count))
                });
                // A pass that names an object whose create the host refused (an attachment, a
                // resolve texture, its visibility result buffer) is skipped whole ([`refused`]).
                let (pass, facts) = match built {
                    Err(raise) if refused::is_refused(&raise) => {
                        *encoder = Some(OpenEncoder::Skipped(RGFX_OP_GROUP_RENDER));
                        return Ok(());
                    }
                    built => built?,
                };
                // A pass the platform makes no encoder of is skipped whole ([`unmade`]).
                *encoder = Some(match cb.render_encoder(&pass) {
                    Some(enc) => {
                        super::work::render_encoder(self.context);
                        render::begun::<P>(&enc, &facts);
                        OpenEncoder::Render(enc, facts)
                    }
                    None => unmade(RGFX_OP_GROUP_RENDER),
                });
            }
            RGFX_OP_ENCODER_BEGIN_COMPUTE => {
                already_open(encoder, "ENCODER_BEGIN_COMPUTE")?;
                self.in_blit.set(false);
                let desc = compute_pass(body)?;
                *encoder = Some(match cb.compute_encoder_for_pass(&desc) {
                    Some(enc) => OpenEncoder::Compute(enc, refused::Marks::default()),
                    None => unmade(RGFX_OP_GROUP_COMPUTE),
                });
            }
            RGFX_OP_ENCODER_BEGIN_BLIT => {
                already_open(encoder, "ENCODER_BEGIN_BLIT")?;
                self.in_blit.set(true);
                *encoder = Some(match cb.blit_encoder() {
                    Some(enc) => OpenEncoder::Blit(enc),
                    None => unmade(RGFX_OP_GROUP_BLIT),
                });
            }
            RGFX_OP_ENCODER_BEGIN_VIDEO => {
                already_open(encoder, "ENCODER_BEGIN_VIDEO")?;
                self.in_blit.set(false);
                let pass = RgfxOpVideoPass::read_from_prefix(body)
                    .map(|(pass, _)| pass)
                    .map_err(|_| op_fault("ENCODER_BEGIN_VIDEO: body too short"))?;
                // A session whose create the host refused skips the encoder whole ([`refused`]).
                *encoder = Some(match self.require_video_session(pass.session_obj_id) {
                    Ok(session) => OpenEncoder::Video(session),
                    Err(raise) if refused::is_refused(&raise) => {
                        OpenEncoder::Skipped(RGFX_OP_GROUP_VIDEO)
                    }
                    Err(raise) => return Err(raise),
                });
            }
            RGFX_OP_ENCODER_END => {
                // An encoder that may have written a shape whose write another shape of its plane
                // or the cache's buffer takes updates the writers' fence as it ends, which the
                // copies of its writes wait for ([`Self::reconcile_shapes`]).
                let fence = match encoder {
                    Some(OpenEncoder::Video(_) | OpenEncoder::Skipped(_)) | None => None,
                    Some(_) => self.writes_fence(cb),
                };
                let fence = fence.as_ref();
                match encoder.take() {
                    Some(OpenEncoder::Render(enc, _)) => {
                        if let Some(fence) = fence {
                            let stages = RENDER_STAGE_FRAGMENT;
                            let update = RenderCmd::UpdateFence { fence, stages };
                            self.fence_updated(enc.encode(update));
                        }
                        enc.encode(RenderCmd::EndEncoding).go_on();
                    }
                    Some(OpenEncoder::Compute(enc, _)) => {
                        if let Some(fence) = fence {
                            self.fence_updated(enc.update_fence(fence));
                        }
                        enc.encode(ComputeCmd::EndEncoding).go_on();
                    }
                    Some(OpenEncoder::Blit(enc)) => {
                        if let Some(fence) = fence {
                            self.fence_updated(enc.encode(BlitCmd::UpdateFence { fence }));
                        }
                        enc.encode(BlitCmd::EndEncoding).go_on();
                    }
                    Some(OpenEncoder::Video(_) | OpenEncoder::Skipped(_)) => {}
                    None => return Err(op_fault("ENCODER_END with no open encoder")),
                }
            }
            // `barrierAfterQueueStages:beforeStages:` on the open render, compute or blit encoder,
            // at the op's place (`RGFX_FEATURE_QUEUE_BARRIER`): a parallel pass's own and its
            // sub-encoders' stand in its one render encoder. Dropped in an encoder skipped whole
            // ([`refused`], [`unmade`]); with none of the three open, it faults the buffer.
            RGFX_OP_QUEUE_BARRIER => {
                let op = RgfxOpQueueBarrier::read_from_prefix(body)
                    .map(|(op, _)| op)
                    .map_err(|_| op_fault("QUEUE_BARRIER: body too short"))?;
                let (after_queue_stages, before_stages) = (op.after_stages, op.before_stages);
                match encoder.as_ref() {
                    Some(OpenEncoder::Render(enc, _)) => {
                        let cmd = RenderCmd::BarrierAfterQueueStages {
                            after_queue_stages,
                            before_stages,
                        };
                        enc.encode(cmd).go_on();
                    }
                    Some(OpenEncoder::Compute(enc, _)) => {
                        let cmd = ComputeCmd::BarrierAfterQueueStages {
                            after_queue_stages,
                            before_stages,
                        };
                        enc.encode(cmd).go_on();
                    }
                    Some(OpenEncoder::Blit(enc)) => {
                        let cmd = BlitCmd::BarrierAfterQueueStages {
                            after_queue_stages,
                            before_stages,
                        };
                        enc.encode(cmd).go_on();
                    }
                    Some(OpenEncoder::Skipped(_)) => {}
                    Some(OpenEncoder::Video(_)) | None => {
                        return Err(op_fault(
                            "QUEUE_BARRIER with no render, compute or blit encoder open",
                        ));
                    }
                }
            }
            RGFX_OP_SIGNAL_EVENT | RGFX_OP_WAIT_EVENT => {
                let signal = tag == RGFX_OP_SIGNAL_EVENT;
                let name = if signal { "SIGNAL_EVENT" } else { "WAIT_EVENT" };
                // Metal's command buffer takes them between encoders alone.
                already_open(encoder, name)?;
                let op = RgfxOpEvent::read_from_prefix(body)
                    .map(|(op, _)| op)
                    .map_err(|_| op_fault(format!("{name}: body too short")))?;
                let (event, shared) = match self.named(op.event_obj_id) {
                    Some(ObjHandle::Event(e)) => (EventRef::Event(e), None),
                    Some(ObjHandle::SharedEvent(e)) => (EventRef::Shared(e), Some(e)),
                    // An event whose create the host refused ([`refused`]): nothing on the host
                    // signals it, so a wait for it is dropped; a signal of a shared one still
                    // reaches the guest's value as the buffer finishes, where its waiters are,
                    // whatever work follows it: with no host event to watch, a post as the walk
                    // reached it could come before the GPU's work before it is done
                    // ([`Self::note_refused_signal`]).
                    Some(ObjHandle::Refused(r)) => {
                        r.used(op.event_obj_id);
                        self.note_refused_named(r.cause);
                        if signal && r.shared_event() {
                            self.note_refused_signal(events, op);
                        }
                        return Ok(());
                    }
                    _ => return Err(super::bad_reference()),
                };
                if signal {
                    cb.encode_signal(Some(event), op.value);
                    if let Some(shared) = shared {
                        self.note_signal(events, shared, op, work_after(rest));
                    }
                } else {
                    cb.encode_wait(Some(event), op.value)?;
                    events.waits.push((op.event_obj_id, op.value));
                }
            }
            // Carried out before the walk, wherever they lie ([`take`]), the bytes its uploads
            // wrote at its begin; the guest's times are the device's, read as it took the buffer.
            RGFX_OP_SURFACE_USE
            | RGFX_OP_SUBMITTED
            | RGFX_OP_SCHEDULED_WANTED
            | RGFX_OP_SURFACE_ORDER
            | RGFX_OP_COMMIT_ORDER
            | RGFX_OP_GUEST_TIMES
            | RGFX_OP_UPLOADS_WRITTEN => {}
            // The ops before it are walked ahead of it, wherever it lies ([`super::early`]).
            RGFX_OP_PIECES_BEFORE if self.pieces_held.get() => {}
            RGFX_OP_PIECES_BEFORE => {
                return Err(op_fault(
                    "PIECES_BEFORE: the pieces that came are not the buffer's",
                ));
            }
            _ => return Err(unknown_op(tag)),
        }
        Ok(())
    }

    /// The render pass of an `ENCODER_BEGIN_RENDER` op's body
    /// (an [`RgfxRenderPassDesc`] then its `color_count`
    /// [`RgfxRenderPassColorAttachment`] records, then its sample positions, its visibility
    /// result buffer and its rasterization rate map where its flags say so), with what the pass's
    /// render ops' checks read of it. A body too short faults; a reference to a texture or a buffer the host does not
    /// hold faults through the resolution API; and so do sample positions Metal does not take
    /// ([`sample_positions_taken`]), of which `makes` answers whether the device makes textures
    /// of their count, and so does a visibility result type Metal does not define.
    fn build_render_pass(
        &self,
        body: &[u8],
        makes: impl Fn(u32) -> bool,
    ) -> RaiseResult<(RenderPassDesc<'_, P>, render::PassFacts)> {
        let (desc, _) = RgfxRenderPassDesc::read_from_prefix(body).map_err(|_| {
            op_fault("ENCODER_BEGIN_RENDER: body too short for the pass descriptor")
        })?;
        let mut pass = RenderPassDesc::default();
        if desc.flags & RGFX_PASS_FLAG_RT_ARRAY_LENGTH != 0 {
            pass.render_target_array_length = desc.render_target_array_length;
        }
        if desc.flags & RGFX_PASS_FLAG_RT_SIZE != 0 {
            pass.render_target_width = desc.render_target_width;
            pass.render_target_height = desc.render_target_height;
        }
        if desc.flags & RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT != 0 {
            pass.default_raster_sample_count = desc.default_raster_sample_count;
        }

        let stride = size_of::<RgfxRenderPassColorAttachment>();
        let color_start = RGFX_RENDER_PASS_COLOR_OFFSET as usize;
        for i in 0..desc.color_count as usize {
            let off = color_start + i * stride;
            let a = body
                .get(off..off + stride)
                .and_then(|s| RgfxRenderPassColorAttachment::read_from_bytes(s).ok())
                .ok_or_else(|| {
                    op_fault("ENCODER_BEGIN_RENDER: body too short for a colour attachment")
                })?;
            if a.texture_obj_id == 0 {
                continue; // an absent (nil) attachment sets nothing
            }
            let tex = self.require_texture(a.texture_obj_id)?;
            let resolve = self.get_texture(a.resolve_texture_obj_id)?;
            // The pass may write each attachment, and each resolve texture.
            self.texture_written(a.texture_obj_id);
            self.drawn_into(a.texture_obj_id);
            self.texture_written(a.resolve_texture_obj_id);
            self.drawn_into(a.resolve_texture_obj_id);
            let slot = pass.colors.get_mut(i).ok_or_else(|| {
                // Metal's raise at the subscript past the last attachment.
                Raise::platform("objectAtIndexedSubscript:")
                    .with_detail(format!("colour attachment {i} of {COLOR_ATTACHMENTS}"))
            })?;
            *slot = Some(AttachmentDesc {
                texture: tex,
                level: a.level,
                slice: a.slice,
                depth_plane: a.depth_plane,
                load_action: a.load_action,
                store_action: a.store_action,
                store_action_options: a.store_action_options,
                clear: clear_color(a.clear_color_bits),
                resolve: resolve.map(|texture| ResolveDesc {
                    texture,
                    level: a.resolve_level,
                    slice: a.resolve_slice,
                    depth_plane: a.resolve_depth_plane,
                }),
                resolve_filter: 0,
            });
        }

        // The pass's sample positions, after the colour records, then its visibility result
        // buffer.
        let mut off = color_start + desc.color_count as usize * stride;
        if desc.flags & RGFX_PASS_FLAG_SAMPLE_POSITIONS != 0 {
            let p = body
                .get(off..off + size_of::<RgfxRenderPassSamplePositions>())
                .and_then(|s| RgfxRenderPassSamplePositions::read_from_bytes(s).ok())
                .filter(|p| p.count <= RGFX_PASS_MAX_SAMPLE_POSITIONS)
                .ok_or_else(|| {
                    op_fault("ENCODER_BEGIN_RENDER: no whole sample positions after the colours")
                })?;
            pass.sample_positions = p.position_bits[..p.count as usize]
                .iter()
                .map(|&[x, y]| MtlSamplePosition {
                    x: f32::from_bits(x),
                    y: f32::from_bits(y),
                })
                .collect();
            if !sample_positions_taken(&pass.sample_positions, &makes) {
                return Err(op_fault(
                    "ENCODER_BEGIN_RENDER: sample positions Metal does not take",
                ));
            }
            off += size_of::<RgfxRenderPassSamplePositions>();
        }
        let mut facts = render::PassFacts {
            open_gl: desc.flags & RGFX_PASS_FLAG_OPENGL_MODE != 0,
            ..render::PassFacts::default()
        };
        pass.open_gl_mode_enabled = facts.open_gl;
        if desc.flags & RGFX_PASS_FLAG_VISIBILITY_RESULT != 0 {
            let v = body
                .get(off..off + size_of::<RgfxRenderPassVisibility>())
                .and_then(|s| RgfxRenderPassVisibility::read_from_bytes(s).ok())
                .ok_or_else(|| {
                    op_fault("ENCODER_BEGIN_RENDER: no whole visibility result buffer record")
                })?;
            // `MTLVisibilityResultTypeReset` and `Accumulate`.
            if v.result_type > 1 {
                return Err(op_fault(format_args!(
                    "ENCODER_BEGIN_RENDER: visibility result type {}, which Metal does not define",
                    v.result_type
                )));
            }
            let buffer = self.require_buffer(v.buffer_obj_id)?;
            facts.visibility_length = Some(buffer.length());
            pass.visibility_result_buffer = Some(buffer);
            pass.visibility_result_type = v.result_type;
            off += size_of::<RgfxRenderPassVisibility>();
        }
        if desc.flags & RGFX_PASS_FLAG_RATE_MAP != 0 {
            let r = body
                .get(off..off + size_of::<RgfxRenderPassRateMap>())
                .and_then(|s| RgfxRenderPassRateMap::read_from_bytes(s).ok())
                .ok_or_else(|| {
                    op_fault("ENCODER_BEGIN_RENDER: no whole rasterization rate map record")
                })?;
            pass.rasterization_rate_map = Some(self.require_rate_map(r.map_obj_id)?);
        }

        if desc.depth.texture_obj_id != 0 {
            let d = &desc.depth;
            let tex = self.require_texture(d.texture_obj_id)?;
            let resolve = self.get_texture(d.resolve_texture_obj_id)?;
            self.texture_written(d.texture_obj_id);
            self.drawn_into(d.texture_obj_id);
            self.texture_written(d.resolve_texture_obj_id);
            self.drawn_into(d.resolve_texture_obj_id);
            pass.depth = Some(AttachmentDesc {
                texture: tex,
                level: d.level,
                slice: d.slice,
                depth_plane: d.depth_plane,
                load_action: d.load_action,
                store_action: d.store_action,
                store_action_options: d.store_action_options,
                clear: f64::from_bits(d.clear_depth_bits),
                resolve: resolve.map(|texture| ResolveDesc {
                    texture,
                    level: d.resolve_level,
                    slice: d.resolve_slice,
                    depth_plane: d.resolve_depth_plane,
                }),
                resolve_filter: d.depth_resolve_filter,
            });
        }

        if desc.stencil.texture_obj_id != 0 {
            let s = &desc.stencil;
            let tex = self.require_texture(s.texture_obj_id)?;
            let resolve = self.get_texture(s.resolve_texture_obj_id)?;
            self.texture_written(s.texture_obj_id);
            self.drawn_into(s.texture_obj_id);
            self.texture_written(s.resolve_texture_obj_id);
            self.drawn_into(s.resolve_texture_obj_id);
            pass.stencil = Some(AttachmentDesc {
                texture: tex,
                level: s.level,
                slice: s.slice,
                depth_plane: s.depth_plane,
                load_action: s.load_action,
                store_action: s.store_action,
                store_action_options: s.store_action_options,
                clear: s.clear_stencil,
                resolve: resolve.map(|texture| ResolveDesc {
                    texture,
                    level: s.resolve_level,
                    slice: s.resolve_slice,
                    depth_plane: s.resolve_depth_plane,
                }),
                resolve_filter: s.stencil_resolve_filter,
            });
        }

        Ok((pass, facts))
    }
}

/// The `EVENT_SIGNALLED` for the shared event `obj_id`, which a finished command buffer signalled
/// to `value`.
fn event_signalled(obj_id: u64, value: u64) -> RgfxEventSignalled {
    RgfxEventSignalled {
        header: RgfxMsgHeader::of(RGFX_EVT_EVENT_SIGNALLED, size_of::<RgfxEventSignalled>(), 0),
        obj_id,
        value,
    }
}

/// Ends `open`, an encoder a walk left open as it stopped, in a refusal scope of its own: its
/// command buffer is never committed, and what the end answers is not the guest's.
pub(super) fn end_abandoned<P: Platform>(open: OpenEncoder<P>) {
    let _ = refusing(|| {
        match open {
            OpenEncoder::Render(enc, _) => enc.encode(RenderCmd::EndEncoding).go_on(),
            OpenEncoder::Compute(enc, _) => enc.encode(ComputeCmd::EndEncoding).go_on(),
            OpenEncoder::Blit(enc) => enc.encode(BlitCmd::EndEncoding).go_on(),
            OpenEncoder::Video(_) | OpenEncoder::Skipped(_) => {}
        }
        Ok(())
    });
}

/// The raise of an encoder op: one that named an object whose create the host refused drops the
/// op, and the walk goes on ([`refused`]); any other is the op's. Each walk matches an op's answer
/// where the op wrote it, and passes only a raise here, out of line: an answer passed on whole to
/// a function (a [`Raise`]'s size) was copied at every op.
#[cold]
#[inline(never)]
fn contain(raise: Raise) -> RaiseResult<()> {
    if refused::is_refused(&raise) {
        Ok(())
    } else {
        Err(raise)
    }
}

/// A fault: an encoder op whose group has no open encoder.
fn no_encoder(tag: u16, group: &str) -> Raise {
    op_fault(format_args!(
        "a {group} op {tag:#06x} with no open {group} encoder"
    ))
}

/// A fault: an op the host does not decode.
fn unknown_op(tag: u16) -> Raise {
    op_fault(format_args!("unknown op {tag:#06x}"))
}

/// The op at the start of `ops`: its tag, its body and its whole length, or `None` where its
/// header is cut short, or its length is under the body's offset, no multiple of 8, or past the
/// stream's end, a malformed op.
pub(super) fn next_op(ops: &[u8]) -> Option<(u16, &[u8], usize)> {
    let h = read::<RgfxOpHeader>(ops)?;
    let len = h.len as usize;
    if len < RGFX_OP_BODY_OFFSET as usize || !len.is_multiple_of(8) || len > ops.len() {
        return None;
    }
    Some((h.tag, &ops[RGFX_OP_BODY_OFFSET as usize..len], len))
}

/// Whether an encoder begins in `rest`, the ops after an encoder's end, so a part cut there
/// leaves work for the next ([`super::split`], "Where a part is cut"): between encoders a stream
/// holds only framing ops, which put no work on the GPU of their own, an event's signal or wait
/// and what the walk reads at the take, `SUBMITTED` among them, which the bundle puts last.
/// Reads op headers up to the first encoder's begin. An op of another group, and one that does
/// not parse, answer `true`: the walk faults there, after the cut as before.
fn encoder_follows(mut rest: &[u8]) -> bool {
    while !rest.is_empty() {
        let Some((tag, _, len)) = next_op(rest) else {
            return true;
        };
        if op_group(tag) != RGFX_OP_GROUP_FRAMING
            || matches!(
                tag,
                RGFX_OP_ENCODER_BEGIN_RENDER
                    | RGFX_OP_ENCODER_BEGIN_COMPUTE
                    | RGFX_OP_ENCODER_BEGIN_BLIT
                    | RGFX_OP_ENCODER_BEGIN_VIDEO
            )
        {
            return true;
        }
        rest = &rest[len..];
    }
    false
}

/// The least op bytes of a command buffer dealt to two threads at once ([`deal`]): one of fewer
/// walks in a fraction of a millisecond, as long as handing chunks over takes on the walk's
/// thread and the helper's wake.
pub(super) const DEAL_MIN_BYTES: usize = 16 * 1024;

/// The least encoders of a command buffer dealt to two threads at once ([`deal`]): the runtime's
/// costs a buffer is cut for come by the encoder (its pass ends, [`super::split`]).
pub(super) const DEAL_MIN_ENCODERS: usize = 8;

/// The op bytes of the first chunk dealt to a thread, at least ([`deal`]): each chunk is a part,
/// which the GPU runs while the walk goes on, so a short first one starts it soon: 0.08 to 0.23 ms
/// of walk, WindowServer's composites on a Radeon 780M, an Iris Xe and an RTX 5080 Laptop GPU
/// (measured). It is also the least of each later chunk, which is as long as a thread walks in
/// [`SPLIT_AFTER`] ([`GraphicsDecoder::deal_later_bytes`]). On an M3 Max a composite of 60
/// passes in 9 parts, each of 4 KiB, ended 0.5 to 0.6 ms later than in 3 at 3840 x 2400, of about
/// 7.6 ms, and 0.9 to 1.2 ms later at 1920 x 1200, of about 5.3 ms (`composite_cost`, measured).
///
/// [`SPLIT_AFTER`]: super::split::SPLIT_AFTER
pub(super) const DEAL_CHUNK_BYTES: usize = 4 * 1024;

/// The op bytes a chunk after a buffer's first has at least on a Mac, however slowly the queue's
/// last buffer walked, unless a third of what the first leaves is less
/// ([`GraphicsDecoder::deal_later_bytes`]): about what a thread walks of a composite in
/// [`SPLIT_AFTER`] on an M3 Max's performance core, 10 to 11 KiB (`composite_cost`, measured).
///
/// [`SPLIT_AFTER`]: super::split::SPLIT_AFTER
pub(super) const DEAL_LATER_BYTES: usize = 3 * DEAL_CHUNK_BYTES;

/// How many chunks the first of a buffer dealt while nothing its queue committed is incomplete
/// leaves at most, but on a Mac and where [`DEAL_CHUNK_BYTES`] makes fewer or a thread walks less
/// than so long a one in [`SPLIT_AFTER`] ([`GraphicsDecoder::deal_later_bytes`]): with the first,
/// the seven parts the runtime takes from a queue with none of them seen complete, three
/// submissions of one part each and four parts more that join in the next (metal2vulkan's
/// `IN_FLIGHT` and `UNSEEN_JOINS`, `submit.rs`). An eighth waits there until the host has seen the
/// GPU finish one, and each such wait is a time the GPU may have nothing to run. The runtime takes
/// so many only of parts of about 4 ms of GPU time or less, as its bound of 16 ms of work behind
/// the oldest submission, and in a group, is reached sooner by longer ones, which keep the GPU
/// busy meanwhile.
///
/// [`SPLIT_AFTER`]: super::split::SPLIT_AFTER
pub(super) const DEAL_LATER_PARTS: usize = 6;

/// The most chunks a command buffer is dealt in where work its queue committed before is not yet
/// complete as its walk starts: one a thread. Its chunks are cut [`DEAL_CHUNK_BYTES`] apart so the
/// GPU, idle, starts on the first while the rest is walked; behind earlier work the GPU is busy,
/// and each further chunk is one more part, so one more submission to the driver and one more job
/// of its scheduler, which the GPU waits on where it runs out of work ([`super::split`], "How many
/// parts").
const DEALT_BEHIND_WORK: usize = 2;

/// Where a command buffer's op stream `ops` is cut into chunks dealt to two threads at once
/// ([`super::split`], "Two threads at once"): at the end of each encoder that another encoder
/// follows ([`encoder_follows`]), that ends `first` bytes of ops after the stream's start or more,
/// and then `later` bytes after the last cut or more, or half of what the first chunk leaves where
/// that is less, so each thread has a chunk of it (never under `first`, nor under a `most`th of the
/// stream), into `most` chunks at most; where it holds [`DEAL_MIN_ENCODERS`] encoders and
/// `min_bytes` of ops at least, every one of them a render or blit encoder, its `QUEUE_BARRIER`s
/// among its ops, or an op the walk reads before it starts (`SURFACE_USE`, `SUBMITTED`,
/// `SURFACE_ORDER`, `COMMIT_ORDER`, `GUEST_TIMES`), and none of them a pass of a rasterization rate
/// map, an indirect command buffer's execution, reset, copy or optimization, or a residency of
/// resources (`useResource:`, which may name an indirect command buffer), as no frame measured
/// gained by dealing them; and no synchronize of a resource or a texture, which copies what the
/// walk saw written before it, in every chunk before its own
/// ([`GraphicsDecoder::synchronize_surface`]). So no event's signal or wait, compute or video
/// encoder, rate map, indirect command buffer or synchronize lies in any chunk, every chunk holds
/// an encoder, and the platform cuts the buffer at each chunk's end
/// ([`CommandBuffer::commit_part`]). `None` otherwise, and for a stream that does not parse, which
/// the walk then faults at. Reads each op's header, and a render pass's flags; a stream shorter
/// than `min_bytes` is not read.
fn deal(
    ops: &[u8],
    min_bytes: usize,
    [first, later]: [usize; 2],
    most: usize,
) -> Option<Vec<usize>> {
    if ops.len() < min_bytes || most < 2 {
        return None;
    }
    let mut each = first.max(ops.len() / most);
    let (mut at, mut encoders, mut from) = (0, 0, 0);
    // Where the last encoder seen begins: a cut after it has no encoder after it.
    let mut last_begin = 0;
    let mut cuts = Vec::new();
    while at < ops.len() {
        let (tag, body, len) = next_op(&ops[at..])?;
        match tag {
            RGFX_OP_ENCODER_BEGIN_RENDER => {
                let pass = read::<RgfxRenderPassDesc>(body)?;
                if pass.flags & RGFX_PASS_FLAG_RATE_MAP != 0 {
                    return None;
                }
                encoders += 1;
                last_begin = at;
            }
            RGFX_OP_ENCODER_BEGIN_BLIT => {
                encoders += 1;
                last_begin = at;
            }
            RGFX_OP_ENCODER_END => {
                let end = at + len;
                if end < ops.len() && end - from >= each && cuts.len() + 1 < most {
                    if cuts.is_empty() {
                        each = each.max(later.min((ops.len() - end) / 2));
                    }
                    cuts.push(end);
                    from = end;
                }
            }
            RGFX_OP_SURFACE_USE
            | RGFX_OP_SUBMITTED
            | RGFX_OP_SCHEDULED_WANTED
            | RGFX_OP_SURFACE_ORDER
            | RGFX_OP_COMMIT_ORDER
            | RGFX_OP_GUEST_TIMES
            | RGFX_OP_UPLOADS_WRITTEN
            | RGFX_OP_QUEUE_BARRIER => {}
            RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER
            | RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT
            | RGFX_OP_RENDER_USE_RESOURCES
            | RGFX_OP_RENDER_USE_RESOURCES_STAGES
            | RGFX_OP_BLIT_COPY_INDIRECT_COMMAND_BUFFER
            | RGFX_OP_BLIT_OPTIMIZE_INDIRECT_COMMAND_BUFFER
            | RGFX_OP_BLIT_RESET_COMMANDS_IN_BUFFER
            | RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE
            | RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE => return None,
            tag if matches!(op_group(tag), RGFX_OP_GROUP_RENDER | RGFX_OP_GROUP_BLIT) => {}
            _ => return None,
        }
        at += len;
    }
    // The last chunk holds an encoder: a cut after the last one would leave it only the framing
    // ops after it, no work.
    cuts.retain(|&cut| cut <= last_begin);
    (!cuts.is_empty() && encoders >= DEAL_MIN_ENCODERS).then_some(cuts)
}

/// Which of the `chunks` of a command buffer dealt to two threads at once the helper walks
/// ([`super::split`], "Two threads at once"), `true` at each of the helper's. The first chunk is
/// the lane's thread's, walked into the buffer's own command buffer. The others go the longest
/// first (by their op bytes, as far as the stream tells a walk's length), each to the thread
/// dealt fewer bytes so far, the lane's thread on a tie: so the longest chunk starts as the walk
/// starts, on whichever thread is free, and chunks of one length go in turn, the odd ones to the
/// helper. Each thread walks its chunks in their order, and they are committed in their order
/// whichever thread walked them, so only when the walk ends moves.
///
/// Dealt in turn, Unigine Heaven's frame buffer (five chunks of 161, 135, 471, 51 and under 1 KiB)
/// had the lane's thread walk its 471 KiB pass, 12 to 15 ms, only after the 6 ms first chunk,
/// while the helper walked the second and fourth and then waited: the run's 10,022 dealt walks
/// took 15.3 ms from the hand-over to the walk's end at the median and 25.3 ms at the 90th
/// percentile (1920 x 1080, an RX 7900 XTX host, job 32395; measured). From the chunk walks the
/// trace gave, the turns end the walks in 12.6 and 22.7 ms, and this deal in 9.7 and 16.4 ms
/// (modelled). WindowServer's composite of the app's window waits for the app's frame, which its
/// commit order holds until that walk ends.
fn helper_chunks(chunks: &[Range<usize>]) -> Vec<bool> {
    let mut helper = vec![false; chunks.len()];
    let mut longest_first: Vec<usize> = (1..chunks.len()).collect();
    longest_first.sort_by_key(|&i| std::cmp::Reverse(chunks[i].len()));
    let (mut here, mut there) = (chunks.first().map_or(0, |c| c.len()), 0);
    for i in longest_first {
        if there < here {
            helper[i] = true;
            there += chunks[i].len();
        } else {
            here += chunks[i].len();
        }
    }
    helper
}

/// The shapes `shapes`, each by its block and id.
fn ids(shapes: &[(u64, ShapeRef)]) -> Vec<(u64, u64)> {
    (shapes.iter().map(|(block, shape)| (*block, shape.id()))).collect()
}

/// Takes a dealt chunk's shapes into `held`, the shapes, by block and id, whose last write their
/// cache's buffer holds whole: `written` the chunk wrote, `whole` those whose write it copied into
/// the buffer, `before` those the chunks taken before it wrote. A shape is held only where every
/// chunk that wrote it copied it: this thread's chunk also carries what earlier ones of its own
/// noted, so its word is no answer to a helper's chunk between them that copied nothing.
fn merge_in_buffer(
    held: &mut Vec<(u64, u64)>,
    before: &[(u64, u64)],
    written: &[(u64, u64)],
    whole: &[(u64, u64)],
) {
    for shape in written {
        if !whole.contains(shape) {
            held.retain(|h| h != shape);
        } else if !before.contains(shape) && !held.contains(shape) {
            held.push(*shape);
        }
    }
}

/// What the trace's `cenc` counts of a command buffer's op stream `ops`, read only while the
/// trace is on: its ops, its encoders (their ends), its dispatches ([`compute::dispatches`]), and
/// its fence updates and fence waits, of every encoder kind.
fn walk_counts(mut ops: &[u8]) -> [u64; 5] {
    let mut counts = [0u64; 5];
    while let Some((tag, _, len)) = next_op(ops) {
        counts[0] += 1;
        match tag {
            RGFX_OP_ENCODER_END => counts[1] += 1,
            RGFX_OP_COMPUTE_UPDATE_FENCE
            | RGFX_OP_RENDER_UPDATE_FENCE
            | RGFX_OP_BLIT_UPDATE_FENCE => {
                counts[3] += 1;
            }
            RGFX_OP_COMPUTE_WAIT_FOR_FENCE
            | RGFX_OP_RENDER_WAIT_FOR_FENCE
            | RGFX_OP_BLIT_WAIT_FOR_FENCE => counts[4] += 1,
            tag if op_group(tag) == RGFX_OP_GROUP_COMPUTE && compute::dispatches(tag) => {
                counts[2] += 1;
            }
            _ => {}
        }
        ops = &ops[len..];
    }
    counts
}

/// Calls `found` with each object id (not nil) the compute and render ops of the op stream `ops`
/// name, read as the walk reads them ([`next_op`], [`compute::names`], [`render::names`]), in
/// stream order, until it answers false, the stream ends or is malformed, or a compute or render
/// op's body is too short for what it names or its tag is one the walk does not decode: where the
/// walk faults, if it gets there.
fn each_named(mut ops: &[u8], mut found: impl FnMut(u64) -> bool) {
    while let Some((tag, body, len)) = next_op(ops) {
        let more = match op_group(tag) {
            RGFX_OP_GROUP_COMPUTE => compute::names(tag, body, &mut found),
            RGFX_OP_GROUP_RENDER => render::names(tag, body, &mut found),
            _ => Some(true),
        };
        if more != Some(true) {
            return;
        }
        ops = &ops[len..];
    }
}

/// The count of the cuts inside a render pass ([`super::split`], "Inside a render pass").
pub(super) const PASS_CUTS: &str = "pass-cuts";

/// The count of those of them made for the pass's GPU time ("A slow pass").
const PASS_SLOW_CUTS: &str = "pass-cuts-slow";

/// The render passes a cut was due in and not made, counted once each, as their queue held no
/// room for another command buffer.
const PASS_KEPT_ROOM: &str = "pass-cut-kept-room";

/// The render passes a cut was due in and not made, counted once each, as their command buffer
/// was not to be committed yet ([`GraphicsDecoder::may_commit_now`]).
const PASS_KEPT_ORDER: &str = "pass-cut-kept-order";

/// The render passes a cut was due in and not made, counted once each, as their context's gate was
/// another's, or the platform refused the next part.
const PASS_KEPT_GATE: &str = "pass-cut-kept-gate";

/// Counts a render pass a cut was due in and that the platform keeps whole for `why`.
fn pass_kept(why: PassWhole) {
    reims_vgpu_vulkan::answer::count_kind(why.code());
}

/// How many ops of a render pass the walk carries out between two looks at whether to cut it
/// ([`GraphicsDecoder::cut_pass_here`]), and at most those of a [`Run`] more: a look reads the
/// clock, 0.1% of what so many take.
pub(super) const PASS_LOOK_OPS: usize = 256;

/// The looks of a run of render ops at whether to cut its pass.
struct PassLooks {
    /// The ops left until the next look, `None` for no look any more.
    left: Option<usize>,
    /// The ops from one look to the next: [`PASS_LOOK_OPS`], or 1 where its queue's render ops are
    /// slow ([`super::split`], "A slow pass").
    every: usize,
    /// The bytes of the stream left when its ops were last counted ([`Self::walked`]).
    counted: usize,
    /// The time of the first look, and the bytes of the stream left then.
    began: Option<(MonoTime, usize)>,
    /// The least walked before a cut of its pass ([`super::split::pass_cut_least`]), once asked.
    least: Option<Duration>,
    /// Whether its pass was counted as kept whole.
    told: bool,
    /// How many of the cuts a test asked for it took ([`EVEN_CUTS`]).
    #[cfg(test)]
    taken: usize,
}

impl PassLooks {
    /// The looks of a run now to start, `bytes` of the stream left: none where its buffer is not
    /// cut (`split`).
    fn of(split: Option<&Splitting>, bytes: usize) -> PassLooks {
        let split = split.filter(|s| !s.whole);
        let each = split.is_some_and(|s| s.rate.drawn.looks_at_each());
        let every = if each { 1 } else { PASS_LOOK_OPS };
        PassLooks {
            left: split.is_some().then_some(every),
            every,
            counted: bytes,
            began: None,
            least: None,
            told: false,
            #[cfg(test)]
            taken: 0,
        }
    }

    /// Counts the ops walked since the last count, `left` bytes of the stream left, as the part's.
    fn walked(&mut self, left: usize, split: &mut Option<Splitting>) {
        let bytes = std::mem::replace(&mut self.counted, left).saturating_sub(left);
        if let Some(s) = split {
            s.work.drew(bytes);
            if self.every == 1 && !s.rate.drawn.looks_at_each() {
                self.every = PASS_LOOK_OPS;
            }
        }
    }

    /// `ops` more ops carried out: whether to look before the next.
    #[inline]
    fn due_after(&mut self, ops: usize) -> bool {
        let Some(left) = &mut self.left else {
            return false;
        };
        *left = left.saturating_sub(ops);
        let due = *left == 0;
        if due {
            *left = self.every;
        }
        due
    }

    /// Whether a cut of its pass, which has the GPU move `moved`, is due: its part was walked
    /// `walked`, and its pass, since the first look, `spent` for the ops from `from` bytes of the
    /// stream left to `left` ([`super::split`], "Inside a render pass").
    fn cut_due(
        &mut self,
        walked: Duration,
        (spent, from, left): (Duration, usize, usize),
        moved: impl FnOnce() -> PassMoved,
    ) -> bool {
        if walked < super::split::PASS_CUT_LEAST {
            return false;
        }
        let least = *(self.least).get_or_insert_with(|| super::split::pass_cut_least(moved()));
        walked >= least && super::split::walk_left(spent, from.saturating_sub(left), left) >= least
    }

    /// Whether its pass, kept whole now, is to be counted so: once a pass.
    fn tells(&mut self) -> bool {
        !std::mem::replace(&mut self.told, true)
    }

    /// No look any more.
    fn end(&mut self) {
        self.left = None;
    }
}

#[cfg(test)]
thread_local! {
    /// How many times this thread's walks cut each render pass, at even places of its bytes, for a
    /// measurement; `None` for the rule's cuts.
    pub(super) static EVEN_CUTS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Whether a pass of `bytes` of ops, `left` of them left and `taken` of its cuts taken, is cut here
/// where [`EVEN_CUTS`] says how many times.
#[cfg(test)]
fn even_cut(bytes: usize, left: usize, taken: &mut usize) -> Option<bool> {
    let cuts = EVEN_CUTS.get()?;
    let here = *taken < cuts && bytes - left >= bytes * (*taken + 1) / (cuts + 1);
    *taken += usize::from(here);
    Some(here)
}

/// What the walk sends together ([`GraphicsDecoder::gathered`]), which a test of the walk an op at
/// a time and a measurement of what a run saves set.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Gathers {
    /// Every op it takes into a run.
    All,
    /// A vertex buffer and the plain draw after it alone.
    VertexDraws,
    /// Nothing: each op goes alone.
    None,
}

#[cfg(test)]
thread_local! {
    pub(super) static GATHERS: std::cell::Cell<Gathers> =
        const { std::cell::Cell::new(Gathers::All) };
}

/// The most entries [`Run`] holds before it sends them.
pub(super) const RUN_HELD: usize = 32;

/// The entries a render run met one after another, not yet sent
/// ([`GraphicsDecoder::render_ops`]): sent together, as each would be alone
/// ([`RenderEncoder::encode_run`]), before any other op of the render run, before it ends, and
/// whenever [`RUN_HELD`] are held.
struct Run<'a, P: Platform> {
    held: [MaybeUninit<RunCmd<'a, P>>; RUN_HELD],
    /// How many of `held`, from its start, are entries.
    len: usize,
}

impl<'a, P: Platform> Run<'a, P> {
    fn new() -> Self {
        Run {
            held: [const { MaybeUninit::uninit() }; RUN_HELD],
            len: 0,
        }
    }

    /// Whether it holds as many entries as it can: they are sent before another.
    #[inline]
    fn is_full(&self) -> bool {
        self.len == RUN_HELD
    }

    /// Holds `entry`, with room for it ([`Self::is_full`]).
    #[inline]
    fn push(&mut self, entry: RunCmd<'a, P>) {
        self.held[self.len].write(entry);
        self.len += 1;
    }

    /// Sends the entries held, which it then holds no more, and answers how many they were.
    #[inline]
    fn send(&mut self, enc: &P::RenderEncoder) -> usize {
        if self.len == 0 {
            return 0;
        }
        let len = std::mem::take(&mut self.len);
        // SAFETY: the first `len` of `held` were written ([`Self::push`]), and `RunCmd` is
        // `Copy`, so they need no drop.
        let run = unsafe { std::slice::from_raw_parts(self.held.as_ptr().cast(), len) };
        enc.encode_run(run).go_on();
        len
    }
}

/// The encoder of the op group `group` (render, compute or blit) at its `ENCODER_BEGIN_*` where
/// the platform made none: skipped whole, as a pass that names an object whose create the host
/// refused is ([`OpenEncoder::Skipped`]). The Vulkan platform answers none where its runtime
/// refuses the pass (an attachment or a resolve it builds none of, a gap), and counts the
/// refusal (`rt-refused-<kind>`). Its ops up to its end are dropped and the command buffer goes
/// on, completing as it would have: a Metal app's sends to a nil encoder do nothing and fail no
/// command buffer, and Metal fails none for a pass it renders. The process's first of each group
/// is logged at WARN, the rest not, as the platform counts each refusal (docs/conventions.md).
#[cold]
#[inline(never)]
fn unmade<P: Platform>(group: u16) -> OpenEncoder<P> {
    /// Whether the first skip of each group (render, compute, blit) was logged.
    static LOGGED: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];
    let (what, logged) = match group {
        RGFX_OP_GROUP_RENDER => ("render", &LOGGED[0]),
        RGFX_OP_GROUP_COMPUTE => ("compute", &LOGGED[1]),
        _ => ("blit", &LOGGED[2]),
    };
    if !logged.swap(true, Ordering::Relaxed) {
        log::warn!(
            kind:% = what;
            "the platform made no {what} encoder for a command buffer's pass: the pass is skipped \
             whole and the command buffer goes on (the rest are not logged)"
        );
    }
    OpenEncoder::Skipped(group)
}

/// A fault when an encoder is already open at an `ENCODER_BEGIN_*`.
fn already_open<P: Platform>(encoder: &Option<OpenEncoder<P>>, op: &str) -> RaiseResult<()> {
    if encoder.is_some() {
        return Err(op_fault(format_args!("{op} with an encoder already open")));
    }
    Ok(())
}

/// The compute pass descriptor from an `ENCODER_BEGIN_COMPUTE` op's body (an empty
/// body is Metal's default pass).
fn compute_pass(body: &[u8]) -> RaiseResult<ComputePassDesc> {
    if body.is_empty() {
        return Ok(ComputePassDesc::default());
    }
    let (m, _) = RgfxComputePassDesc::read_from_prefix(body)
        .map_err(|_| op_fault("ENCODER_BEGIN_COMPUTE: body too short"))?;
    Ok(ComputePassDesc {
        dispatch_type: (m.flags & RGFX_COMPUTE_PASS_FLAG_DISPATCH_TYPE != 0)
            .then_some(m.dispatch_type as u64),
    })
}

/// An `MTLClearColor` from its four `f64` bits.
fn clear_color(bits: [u64; 4]) -> ClearColor {
    ClearColor {
        red: f64::from_bits(bits[0]),
        green: f64::from_bits(bits[1]),
        blue: f64::from_bits(bits[2]),
        alpha: f64::from_bits(bits[3]),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::Arc;

    use reims_vgpu_graphics::ops::render::{
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE,
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES, RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE,
        RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES, RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED,
        RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE, RgfxOpDrawIndexedPrimitivesBase,
        RgfxOpDrawIndexedPrimitivesInstances, RgfxOpDrawPrimitivesBase,
        RgfxOpDrawPrimitivesInstances, RgfxOpSetPrimitiveRestartEnabled,
        RgfxOpSetVisibilityResultMode,
    };
    use reims_vgpu_graphics::ops::video::{
        RGFX_OP_VIDEO_DECODE_H264, RGFX_OP_VIDEO_DECODE_H265, RgfxVideoOpDecode,
    };
    use reims_vgpu_graphics::wire::{
        RGFX_CB_INTERNAL, RGFX_CB_INVALID_RESOURCE, RGFX_CB_OK, RGFX_CMD_BUFFER_CREATE,
        RGFX_CMD_COMMAND_BUFFER, RGFX_CMD_EVENT_CREATE, RGFX_CMD_QUEUE_CREATE,
        RGFX_CMD_RENDER_PIPELINE_CREATE, RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_SHARED_EVENT_CREATE,
        RGFX_CMD_SHARED_EVENT_SET_VALUE, RGFX_CMD_TEXTURE_CREATE, RGFX_CMD_TEXTURE_FROM_IOSURFACE,
        RGFX_CMD_VIDEO_SESSION_CREATE, RGFX_EVT_CB_COMPLETE, RGFX_SURFACE_NO_WRITERS,
        RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE, RgfxBufferCreate,
        RgfxCbComplete, RgfxObjectCreate, RgfxQueueCreate, RgfxSharedEventCreate,
        RgfxSharedEventSetValue, RgfxTextureCreate, RgfxTextureDescriptor,
        RgfxTextureFromIOSurface, RgfxVideoSessionCreate,
    };
    use reims_vgpu_video::core::device_memory::MemoryIdentity;
    use reims_vgpu_vulkan::core::platform::Handle;
    use reims_vgpu_vulkan::core::platform::ObjId;
    use reims_vgpu_vulkan::core::sync::Mutex;
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::testkit::HeldCall;
    use reims_vgpu_vulkan::core::testkit::Step;
    use reims_vgpu_vulkan::core::testkit::calllog::Arg;
    use reims_vgpu_vulkan::core::testkit::objects::{CompleteOn, event_value};
    use zerocopy::IntoBytes;

    use super::super::split::SPLIT_AFTER;
    use super::super::surface_cache::tests::{assert_lands, complete_staged, copies};
    use super::super::{
        Decoded, GraphicsVideo, GraphicsVideoSession, Landed, VideoDecode, VideoPlane, body_of,
        no_raise,
    };
    use super::*;
    use crate::platform::counted;
    use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;

    /// A dealt command buffer's shapes count as whole in their cache's buffer only where every chunk
    /// that wrote one copied it there: this thread's third chunk, which carries its first one's
    /// word, does not answer for a helper's second that wrote the shape and copied nothing.
    #[test]
    fn a_dealt_shape_is_whole_in_the_buffer_only_where_every_chunk_copied_it() {
        const A: (u64, u64) = (1, 7);
        const B: (u64, u64) = (1, 8);
        type Chunk<'a> = (&'a [(u64, u64)], &'a [(u64, u64)]);
        let merged = |chunks: &[Chunk<'_>]| {
            let (mut held, mut before) = (Vec::new(), Vec::new());
            for (written, whole) in chunks {
                merge_in_buffer(&mut held, &before, written, whole);
                before.extend_from_slice(written);
            }
            held
        };
        assert_eq!(merged(&[(&[A], &[A]), (&[B], &[B])]), [A, B]);
        assert_eq!(merged(&[(&[A], &[A]), (&[A], &[A])]), [A]);
        assert_eq!(merged(&[(&[A], &[A]), (&[A], &[])]), []);
        // The first chunk's shapes were taken into this thread's own third.
        assert_eq!(merged(&[(&[A], &[]), (&[A, B], &[A, B])]), [B]);
    }

    /// One op: its header then its body, `len` the whole op.
    pub(in crate::graphics::decode) fn op(tag: u16, body: &[u8]) -> Vec<u8> {
        let mut v = body_of(&RgfxOpHeader {
            tag,
            flags: 0,
            len: (8 + body.len()) as u32,
        });
        v.extend_from_slice(body);
        v
    }

    /// A fresh decoder with a queue (id 1), two buffers (2 vertex, 3 index) and two
    /// textures (4 colour attachment, 5 fragment) already created.
    pub(in crate::graphics::decode) fn setup() -> (Arc<FakePlatform>, GraphicsDecoder<FakePlatform>)
    {
        setup_over(0x10000)
    }

    /// [`setup`], over a region of `size` bytes.
    fn setup_over(size: usize) -> (Arc<FakePlatform>, GraphicsDecoder<FakePlatform>) {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(size).unwrap()),
        );

        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));

        for id in [2, 3] {
            let b = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id: id,
                length: 65536,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, b.as_bytes()).unwrap(), Ok(()));
        }

        // The textures' resource ids are their object ids, in chunk 0.
        dec.hold_resource_ids(0, 0);
        for id in [4, 5] {
            let t = RgfxTextureCreate {
                header: RgfxMsgHeader::of(
                    RGFX_CMD_TEXTURE_CREATE,
                    size_of::<RgfxTextureCreate>(),
                    0,
                ),
                obj_id: id,
                desc: RgfxTextureDescriptor {
                    pixel_format: 80,
                    texture_type: 2,
                    width: 256,
                    height: 256,
                    depth: 1,
                    mipmap_level_count: 1,
                    array_length: 1,
                    sample_count: 1,
                    usage: 5,
                    ..RgfxTextureDescriptor::default()
                },
                resource_id: id,
                ..RgfxTextureCreate::default()
            };
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }
        (p, dec)
    }

    /// An `ENCODER_BEGIN_RENDER` body: one colour attachment (texture 4, clear then
    /// store) over a 1920×1080 target.
    fn begin_render_body() -> Vec<u8> {
        let pass = RgfxRenderPassDesc {
            color_count: 1,
            flags: RGFX_PASS_FLAG_RT_SIZE,
            render_target_width: 1920,
            render_target_height: 1080,
            ..RgfxRenderPassDesc::default()
        };
        let color = RgfxRenderPassColorAttachment {
            texture_obj_id: 4,
            load_action: 2,  // Clear
            store_action: 1, // Store
            clear_color_bits: [0, 0, 0, 1.0f64.to_bits()],
            ..RgfxRenderPassColorAttachment::default()
        };
        let mut body = pass.as_bytes().to_vec();
        body.extend_from_slice(color.as_bytes());
        body
    }

    #[test]
    fn only_private_images_can_leave_buffer_parts_queued() {
        let (p, mut dec) = setup();
        for id in [6, 7] {
            let t = RgfxTextureCreate {
                header: RgfxMsgHeader::of(
                    RGFX_CMD_TEXTURE_CREATE,
                    size_of::<RgfxTextureCreate>(),
                    0,
                ),
                obj_id: id,
                desc: RgfxTextureDescriptor {
                    pixel_format: 80,
                    texture_type: 2,
                    width: 256,
                    height: 256,
                    depth: 1,
                    mipmap_level_count: 1,
                    array_length: 1,
                    sample_count: 1,
                    usage: 5,
                    options: super::super::surface_cache::STORAGE_PRIVATE as u32,
                    ..RgfxTextureDescriptor::default()
                },
                resource_id: id,
                ..RgfxTextureCreate::default()
            };
            assert_eq!(dec.decode(&p.device(), t.as_bytes()).unwrap(), Ok(()));
        }
        let pass = |texture_obj_id, resolve_texture_obj_id, flags, draws: &[u8]| {
            let mut body = RgfxRenderPassDesc {
                color_count: 1,
                flags,
                ..RgfxRenderPassDesc::default()
            }
            .as_bytes()
            .to_vec();
            body.extend(
                RgfxRenderPassColorAttachment {
                    texture_obj_id,
                    resolve_texture_obj_id,
                    ..RgfxRenderPassColorAttachment::default()
                }
                .as_bytes(),
            );
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &body);
            ops.extend_from_slice(draws);
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops
        };
        let images = pass(6, 7, 0, &[]);
        assert!(dec.only_images(&images));
        assert!(dec.only_images(&pass(
            7,
            0,
            0,
            &op(
                RGFX_OP_RENDER_DRAW_PRIMITIVES,
                RgfxOpDrawPrimitives::default().as_bytes()
            )
        )));
        for other in [0, 1, 2, 4, 99] {
            assert!(!dec.only_images(&pass(other, 0, 0, &[])));
            if other != 0 {
                assert!(!dec.only_images(&pass(6, other, 0, &[])));
            }
        }
        assert!(!dec.only_images(&pass(6, 0, RGFX_PASS_FLAG_VISIBILITY_RESULT, &[])));
        assert!(!dec.only_images(&pass(6, 0, RGFX_PASS_FLAG_RATE_MAP, &[])));
        assert!(!dec.only_images(&images[..images.len() - 1]));
        for tag in [
            RGFX_OP_RENDER_UPDATE_FENCE,
            RGFX_OP_RENDER_WAIT_FOR_FENCE,
            RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER,
            RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
            RGFX_OP_RENDER_USE_RESOURCES,
            RGFX_OP_RENDER_USE_RESOURCES_STAGES,
        ] {
            assert!(!dec.only_images(&pass(6, 0, 0, &op(tag, &[]))));
        }
        for tag in [
            RGFX_OP_WAIT_EVENT,
            RGFX_OP_SIGNAL_EVENT,
            RGFX_OP_ENCODER_BEGIN_BLIT,
            RGFX_OP_QUEUE_BARRIER,
            RGFX_OP_SURFACE_USE,
            RGFX_OP_RENDER_WAIT_FOR_FENCE,
        ] {
            assert!(!dec.only_images(&[images.clone(), op(tag, &[])].concat()));
        }
        assert_eq!(dec.buffer_threads(&images), None);
    }

    /// The reference render ops, as the op stream carries them.
    pub(in crate::graphics::decode) fn render_ops() -> Vec<u8> {
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body());
        ops.extend(op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RgfxOpSetPipelineState { pipeline_obj_id: 0 }.as_bytes(),
        ));
        ops.extend(op(
            RGFX_OP_RENDER_SET_VERTEX_BUFFER,
            RgfxOpSetBuffer {
                buffer_obj_id: 2,
                offset: 0,
                index: 0,
            }
            .as_bytes(),
        ));
        ops.extend(op(
            RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
            RgfxOpSetTexture {
                texture_obj_id: 5,
                index: 0,
            }
            .as_bytes(),
        ));
        ops.extend(op(
            RGFX_OP_RENDER_SET_VIEWPORT,
            RgfxOpViewport {
                origin_x_bits: 0.0f64.to_bits(),
                origin_y_bits: 0.0f64.to_bits(),
                width_bits: 1920.0f64.to_bits(),
                height_bits: 1080.0f64.to_bits(),
                znear_bits: 0.0f64.to_bits(),
                zfar_bits: 1.0f64.to_bits(),
            }
            .as_bytes(),
        ));
        ops.extend(op(
            RGFX_OP_RENDER_SET_SCISSOR_RECT,
            RgfxOpScissorRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }
            .as_bytes(),
        ));
        ops.extend(op(
            RGFX_OP_RENDER_DRAW_PRIMITIVES,
            RgfxOpDrawPrimitives {
                primitive_type: 3,
                vertex_start: 0,
                vertex_count: 3,
            }
            .as_bytes(),
        ));
        ops.extend(op(
            RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES,
            RgfxOpDrawIndexedPrimitives {
                primitive_type: 3,
                index_count: 6,
                index_type: 1,
                index_buffer_obj_id: 3,
                index_buffer_offset: 0,
            }
            .as_bytes(),
        ));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops
    }

    /// A `COMMAND_BUFFER` message for queue 1, command buffer `cb_obj_id`, carrying
    /// `ops`.
    pub(in crate::graphics::decode) fn command_buffer_message(
        cb_obj_id: u64,
        seqno: u64,
        ops: &[u8],
    ) -> Vec<u8> {
        let m = RgfxCommandBuffer {
            header: RgfxMsgHeader::of(
                RGFX_CMD_COMMAND_BUFFER,
                RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len(),
                seqno,
            ),
            queue_obj_id: 1,
            cb_obj_id,
            op_bytes: ops.len() as u64,
        };
        let mut msg = m.as_bytes().to_vec();
        msg.extend_from_slice(ops);
        msg
    }

    /// A draw's two ops: `SET_VERTEX_BUFFER` of `buffer` at `offset`, index 0, then
    /// `DRAW_PRIMITIVES` of `count` triangles' vertices from `start`.
    pub(in crate::graphics::decode) fn draw_ops(buffer: u64, offset: u64, start: u64) -> Vec<u8> {
        let mut ops = op(
            RGFX_OP_RENDER_SET_VERTEX_BUFFER,
            RgfxOpSetBuffer {
                buffer_obj_id: buffer,
                offset,
                index: 0,
            }
            .as_bytes(),
        );
        ops.extend(op(
            RGFX_OP_RENDER_DRAW_PRIMITIVES,
            RgfxOpDrawPrimitives {
                primitive_type: 3,
                vertex_start: start,
                vertex_count: 3,
            }
            .as_bytes(),
        ));
        ops
    }

    /// [`draw_ops`], its draw a `DRAW_INDEXED_PRIMITIVES` of 3 16-bit indices of `indices` at `at`.
    fn indexed_draw_ops(buffer: u64, offset: u64, indices: u64, at: u64) -> Vec<u8> {
        let mut ops = draw_ops(buffer, offset, 0);
        ops.truncate(8 + size_of::<RgfxOpSetBuffer>());
        ops.extend(op(
            RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES,
            RgfxOpDrawIndexedPrimitives {
                primitive_type: 3,
                index_count: 3,
                index_type: 0,
                index_buffer_obj_id: indices,
                index_buffer_offset: at,
            }
            .as_bytes(),
        ));
        ops
    }

    /// A render pass of `draws`, the ops between `ENCODER_BEGIN_RENDER` and `ENCODER_END`.
    pub(in crate::graphics::decode) fn pass_of(draws: &[u8]) -> Vec<u8> {
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body());
        ops.extend(op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RgfxOpSetPipelineState { pipeline_obj_id: 0 }.as_bytes(),
        ));
        ops.extend_from_slice(draws);
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops
    }

    /// What a fresh decoder does with a command buffer of `ops`, sending its draws together
    /// (`gathers`) or an op at a time, with `script` set on its platform first: its answer, and
    /// each call it made of the platform from the message on, with the call's arguments.
    fn walked(
        ops: &[u8],
        gathers: bool,
        script: &dyn Fn(&FakePlatform),
    ) -> (String, Vec<(&'static str, Vec<Arg>)>) {
        GATHERS.set(if gathers { Gathers::All } else { Gathers::None });
        let (p, mut dec) = setup();
        script(&p);
        let device = p.device();
        let mark = p.call_log().mark();
        let answer = dec.decode(&device, &command_buffer_message(100, 1, ops));
        p.world().complete_all(CompleteOn::Caller);
        GATHERS.set(Gathers::All);
        let calls = p.call_log().since(mark).into_iter();
        (
            format!("{answer:?}"),
            calls.map(|c| (c.sel, c.args)).collect(),
        )
    }

    /// Draws sent together reach the platform as they do an op at a time: the same calls, with
    /// the same arguments, in the same order, and the same answer, the walk stopping at the same
    /// op. Five draws whose third names a buffer the context does not hold fault at that op,
    /// after the first two; so do five whose third `setVertexBuffer:offset:atIndex:` the
    /// platform dies at, after its call; and so do a draw whose `DRAW_PRIMITIVES` is too short,
    /// one whose length runs past the stream, a run of draws past what the walk holds, another op
    /// among them, and a vertex buffer set with no draw after it. So do indexed draws among them:
    /// one whose index buffer the context does not hold faults at its draw, after its bind
    #[test]
    fn draws_sent_together_reach_the_platform_as_they_do_an_op_at_a_time() {
        const SET: &str = "setVertexBuffer:offset:atIndex:";
        const DRAW: &str = "drawPrimitives:vertexStart:vertexCount:";
        const INDEXED: &str =
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:";
        let five = |third: Vec<u8>| {
            let mut draws = Vec::new();
            for k in 0..5 {
                match k {
                    2 => draws.extend_from_slice(&third),
                    _ => draws.extend(draw_ops(2, 16 * k, 3 * k)),
                }
            }
            pass_of(&draws)
        };
        let short = {
            let mut ops = draw_ops(2, 32, 6);
            let draw = ops.len() - size_of::<RgfxOpDrawPrimitives>() - 8;
            ops.truncate(draw);
            ops.extend(op(RGFX_OP_RENDER_DRAW_PRIMITIVES, &[0; 8]));
            ops
        };
        let past_the_stream = {
            let mut third = draw_ops(2, 32, 6);
            // The `DRAW_PRIMITIVES` header's length, after the `SET_VERTEX_BUFFER` op.
            let at = 8 + size_of::<RgfxOpSetBuffer>() + 4;
            third[at..at + 4].copy_from_slice(&4096u32.to_ne_bytes());
            five(third)
        };
        let long_run = {
            let mut draws = Vec::new();
            for k in 0..(2 * RUN_HELD as u64 + 7) {
                draws.extend(draw_ops(2 + k % 2, 16 * k, 3 * k));
                if k == 40 {
                    draws.extend(op(
                        RGFX_OP_RENDER_SET_VIEWPORT,
                        RgfxOpViewport {
                            width_bits: 64.0f64.to_bits(),
                            height_bits: 64.0f64.to_bits(),
                            zfar_bits: 1.0f64.to_bits(),
                            ..RgfxOpViewport::default()
                        }
                        .as_bytes(),
                    ));
                }
            }
            pass_of(&draws)
        };
        let indexed_run = {
            let mut draws = Vec::new();
            for k in 0..(RUN_HELD as u64 + 9) {
                draws.extend(match k % 5 {
                    4 => draw_ops(2, 256 * k, 3 * k),
                    _ => indexed_draw_ops(2, 256 * k, 3, 6 * (k / 7)),
                });
            }
            pass_of(&draws)
        };
        /// What a case sets on its platform first.
        type Scripted<'s> = &'s dyn Fn(&FakePlatform);
        let dies_at_third: Scripted<'_> = &|p| p.script().after(SET, 2, Step::crash());
        let none: Scripted<'_> = &|_| {};
        let cases: [(&str, Vec<u8>, Scripted<'_>, usize); 9] = [
            (
                "a bad reference at the third",
                five(draw_ops(99, 32, 6)),
                none,
                2,
            ),
            (
                "a death at the third",
                five(draw_ops(2, 32, 6)),
                dies_at_third,
                2,
            ),
            ("a short third", five(short), none, 2),
            ("a third past the stream", past_the_stream, none, 2),
            ("a long run", long_run, none, 2 * RUN_HELD + 7),
            ("the reference ops", render_ops(), none, 2),
            ("an indexed run", indexed_run, none, RUN_HELD + 9),
            (
                "a bad index buffer at the third",
                five(indexed_draw_ops(2, 32, 99, 0)),
                none,
                2,
            ),
            (
                "a death at an indexed third",
                five(indexed_draw_ops(2, 32, 3, 0)),
                dies_at_third,
                2,
            ),
        ];
        for (case, ops, script, draws) in cases {
            let together = walked(&ops, true, script);
            let alone = walked(&ops, false, script);
            assert_eq!(together, alone, "{case}");
            let drawn = (together.1.iter())
                .filter(|(sel, _)| [DRAW, INDEXED].contains(sel))
                .count();
            assert_eq!(drawn, draws, "{case}: {together:?}");
        }
    }

    /// Every op the walk takes into a run ([`GraphicsDecoder::gathered`]) reaches the platform as
    /// it does alone, with the same arguments and in the same order, and so do those it does not
    /// take: a nil pipeline, a range of two samplers, a texture and a sampler the context does not
    /// hold, at which the walk faults, and a body too short. Where one op among them goes wrong, the
    /// run fails as its ops do alone: an object whose create the host refused, which the buffer's
    /// completion tells of; one the context does not hold; and a death of the platform's at each
    /// call in turn, with a refused object named later. The answer, the calls and the completions
    /// are the same, in the same order.
    #[test]
    fn every_op_of_a_run_reaches_the_platform_as_it_does_alone() {
        use reims_vgpu_vulkan::core::platform::resource::Library as _;
        use reims_vgpu_vulkan::core::platform::values::{RenderPipelineDesc, SamplerDesc};
        const PIPELINE: u64 = 80;
        const SAMPLER: u64 = 81;
        let sampler_ops = |location, ids: &[u64]| {
            let range = RgfxOpBindRange {
                location,
                length: ids.len() as u64,
            };
            let mut body = range.as_bytes().to_vec();
            for &sampler_obj_id in ids {
                body.extend_from_slice(RgfxSamplerBinding { sampler_obj_id }.as_bytes());
            }
            op(RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES, &body)
        };
        let pipeline = |pipeline_obj_id| {
            op(
                RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
                RgfxOpSetPipelineState { pipeline_obj_id }.as_bytes(),
            )
        };
        let texture = |texture_obj_id, index| {
            op(
                RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
                RgfxOpSetTexture {
                    texture_obj_id,
                    index,
                }
                .as_bytes(),
            )
        };
        let bind = RgfxOpSetBuffer {
            buffer_obj_id: 2,
            offset: 48,
            index: 3,
        };
        let fragment = RgfxOpSetBuffer {
            buffer_obj_id: 3,
            offset: 32,
            index: 4,
        };
        let viewport = RgfxOpViewport {
            origin_x_bits: 1.0f64.to_bits(),
            origin_y_bits: 2.0f64.to_bits(),
            width_bits: 64.0f64.to_bits(),
            height_bits: 32.0f64.to_bits(),
            znear_bits: 0.25f64.to_bits(),
            zfar_bits: 0.75f64.to_bits(),
        };
        let rect = RgfxOpScissorRect {
            x: 1,
            y: 2,
            width: 3,
            height: 4,
        };
        let instances = RgfxOpDrawPrimitivesInstances {
            primitive_type: 4,
            vertex_start: 1,
            vertex_count: 4,
            instance_count: 5,
        };
        let base = RgfxOpDrawPrimitivesBase {
            primitive_type: 4,
            vertex_start: 1,
            vertex_count: 4,
            instance_count: 5,
            base_instance: 6,
        };
        let indexed = RgfxOpDrawIndexedPrimitivesInstances {
            primitive_type: 3,
            index_count: 6,
            index_type: 1,
            index_buffer_obj_id: 3,
            index_buffer_offset: 8,
            instance_count: 7,
        };
        let indexed_base = RgfxOpDrawIndexedPrimitivesBase {
            primitive_type: 3,
            index_count: 6,
            index_type: 1,
            index_buffer_obj_id: 3,
            index_buffer_offset: 8,
            instance_count: 7,
            base_vertex: -2,
            base_instance: 9,
        };
        let taken = [
            pipeline(PIPELINE),
            op(RGFX_OP_RENDER_SET_VIEWPORT, viewport.as_bytes()),
            op(RGFX_OP_RENDER_SET_SCISSOR_RECT, rect.as_bytes()),
            texture(5, 1),
            texture(0, 2),
            sampler_ops(3, &[SAMPLER]),
            sampler_ops(0, &[0]),
            op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, bind.as_bytes()),
            op(
                RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET,
                RgfxOpSetBufferOffset {
                    offset: 64,
                    index: 3,
                }
                .as_bytes(),
            ),
            op(RGFX_OP_RENDER_SET_FRAGMENT_BUFFER, fragment.as_bytes()),
            op(
                RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET,
                RgfxOpSetBufferOffset {
                    offset: 80,
                    index: 4,
                }
                .as_bytes(),
            ),
            op(
                RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES,
                instances.as_bytes(),
            ),
            op(RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE, base.as_bytes()),
            op(
                RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES,
                indexed.as_bytes(),
            ),
            op(
                RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE,
                indexed_base.as_bytes(),
            ),
            draw_ops(2, 16, 3),
            indexed_draw_ops(2, 16, 3, 12),
        ];
        // Objects whose creates the host refused: a buffer, a texture, a sampler and a pipeline.
        const REFUSED: [u64; 4] = [90, 91, 92, 93];
        // What a walk of `ops` leaves, whose platform raises at the `raises.1`th call of
        // `raises.0`, counted from 0.
        let walked = |ops: &[u8], gathers, raises: Option<(&str, u64)>| {
            GATHERS.set(gathers);
            let (p, mut dec) = setup();
            let completed = Arc::new(Mutex::new(Vec::<RgfxCbComplete>::new()));
            let sink = Arc::clone(&completed);
            dec.set_completion_sink(Arc::new(move |record| sink.lock().push(record)));
            let device = p.device();
            let library = device.new_library(&[0; 8]).unwrap().unwrap();
            let f = library.new_function("f").unwrap();
            let state = device.new_render_pipeline_state(&RenderPipelineDesc {
                label: None,
                vertex: &f,
                fragment: &f,
                color0_pixel_format: 80,
                resource_index: None,
            });
            let state = ObjHandle::RenderPipeline(state.unwrap().unwrap());
            dec.insert(PIPELINE, state).unwrap();
            let sampler = device.new_sampler_state(&SamplerDesc::default());
            let sampler = ObjHandle::Sampler(sampler.unwrap());
            dec.insert(SAMPLER, sampler).unwrap();
            for (id, kind, cause) in [
                (REFUSED[0], RGFX_CMD_BUFFER_CREATE, refused::Cause::Memory),
                (REFUSED[1], RGFX_CMD_TEXTURE_CREATE, refused::Cause::Other),
                (REFUSED[2], RGFX_CMD_SAMPLER_CREATE, refused::Cause::Other),
                (
                    REFUSED[3],
                    RGFX_CMD_RENDER_PIPELINE_CREATE,
                    refused::Cause::Other,
                ),
            ] {
                dec.refuse(id, kind, cause);
            }
            if let Some((sel, skip)) = raises {
                p.script().after(sel, skip, Step::crash());
            }
            let mark = p.call_log().mark();
            let answer = dec.decode(&device, &command_buffer_message(100, 1, ops));
            p.world().complete_all(CompleteOn::Caller);
            GATHERS.set(Gathers::All);
            let calls = p.call_log().since(mark).into_iter();
            let calls: Vec<_> = calls.map(|c| (c.sel, c.args)).collect();
            let ends: Vec<_> = (completed.lock().iter())
                .map(|r| (r.cb_obj_id, r.status, r.error_code))
                .collect();
            (format!("{answer:?}"), calls, ends)
        };
        let (_, dec) = setup();
        for one in &taken[3..5] {
            assert!(dec.gathered(one).is_some());
        }
        assert!(dec.gathered(&pipeline(0)).is_none());
        assert!(dec.gathered(&sampler_ops(0, &[0, 0])).is_none());
        assert!(dec.gathered(&texture(99, 0)).is_none());
        let all = taken.concat();
        let thrice = [&all[..], &all[..], &all[..]].concat();
        let cut = |by: Vec<u8>| [&all[..], &by[..], &all[..]].concat();
        for (case, ops) in [
            ("every op", all.clone()),
            ("past what a run holds", thrice),
            ("a nil pipeline", cut(pipeline(0))),
            ("two samplers", cut(sampler_ops(1, &[SAMPLER, 0]))),
            ("a texture of no object", cut(texture(99, 0))),
            ("a sampler of no object", cut(sampler_ops(0, &[99]))),
            (
                "a short body",
                cut(op(RGFX_OP_RENDER_SET_FRAGMENT_BUFFER, &[0; 8])),
            ),
            (
                "a sampler past its op",
                cut(op(
                    RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES,
                    RgfxOpBindRange {
                        location: 0,
                        length: 1,
                    }
                    .as_bytes(),
                )),
            ),
        ] {
            let ops = pass_of(&ops);
            let together = walked(&ops, Gathers::All, None);
            assert_eq!(together, walked(&ops, Gathers::None, None), "{case}");
            assert_eq!(together, walked(&ops, Gathers::VertexDraws, None), "{case}");
            assert!(together.1.len() > taken.len(), "{case}: {together:?}");
        }
        // Each op that names an object, naming one refused or, as 99, none the context holds.
        let naming = |[buffer, state, tex, sampler]: [u64; 4]| {
            let vertex = RgfxOpSetBuffer {
                buffer_obj_id: buffer,
                ..bind
            };
            let fragment = RgfxOpSetBuffer {
                buffer_obj_id: buffer,
                ..fragment
            };
            [
                op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, vertex.as_bytes()),
                op(RGFX_OP_RENDER_SET_FRAGMENT_BUFFER, fragment.as_bytes()),
                texture(tex, 1),
                sampler_ops(3, &[sampler]),
                pipeline(state),
                draw_ops(buffer, 16, 3),
                indexed_draw_ops(2, 16, buffer, 12),
            ]
        };
        let refused = naming([REFUSED[0], REFUSED[3], REFUSED[1], REFUSED[2]]);
        let good = walked(&pass_of(&all), Gathers::All, None);
        for (k, bad) in refused.iter().chain(&naming([99; 4])).enumerate() {
            let ops = pass_of(&cut(bad.clone()));
            let together = walked(&ops, Gathers::All, None);
            assert_eq!(together, walked(&ops, Gathers::None, None), "bad op {k}");
            // A refused object fails the buffer at its completion; no object, at the op.
            let ended = match k < refused.len() {
                true => together.2 != good.2,
                false => together.0 != good.0,
            };
            assert!(ended, "bad op {k}: {together:?}");
        }
        // Every refused object named, a good op after each.
        let mixed: Vec<_> = (refused.iter().zip(&taken))
            .flat_map(|(bad, good)| [&bad[..], &good[..]].concat())
            .collect();
        let ops = pass_of(&cut(mixed));
        let together = walked(&ops, Gathers::All, None);
        assert_eq!(together, walked(&ops, Gathers::None, None));
        // A death at each of the encoder's calls, a refused texture named after them all.
        let ops = pass_of(&[&all[..], &refused[2][..], &all[..]].concat());
        let sels: Vec<_> = good.1.iter().map(|(sel, _)| *sel).collect();
        let mut raised = 0;
        for (k, sel) in sels.iter().enumerate() {
            if !(sel.starts_with("setVertex")
                || sel.starts_with("setFragment")
                || sel.starts_with("setRenderPipeline")
                || sel.starts_with("setViewport")
                || sel.starts_with("setScissor")
                || sel.starts_with("draw"))
            {
                continue;
            }
            let before = sels[..k].iter().filter(|s| *s == sel).count() as u64;
            let together = walked(&ops, Gathers::All, Some((*sel, before)));
            let alone = walked(&ops, Gathers::None, Some((*sel, before)));
            assert_eq!(together, alone, "a death at call {k}, {sel}");
            assert_ne!(together.0, good.0, "a death at call {k}, {sel}");
            raised += 1;
        }
        assert!(raised >= taken.len(), "{sels:?}");
    }

    /// A mesh draw is no part of a run ([`GraphicsDecoder::gathered`]): each form of it, in the
    /// middle of one, reaches the platform by itself, after every op before it and before every op
    /// after it. One whose indirect buffer the context does not hold faults there, and one the
    /// platform dies at ends the walk there, each with the ops before it sent and none after, as
    /// an op at a time does.
    #[test]
    fn a_mesh_draw_in_a_run_keeps_its_place() {
        use reims_vgpu_graphics::ops::render::{
            RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS, RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT,
            RGFX_OP_RENDER_DRAW_MESH_THREADS, RgfxOpDrawMeshThreadgroups,
            RgfxOpDrawMeshThreadgroupsIndirect, RgfxOpDrawMeshThreads,
        };
        const GROUPS: &str = "drawMeshThreadgroups:threadsPerObjectThreadgroup:\
                              threadsPerMeshThreadgroup:";
        const THREADS: &str =
            "drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:";
        const INDIRECT: &str = "drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:\
                                threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:";
        const BEFORE: [&str; 4] = [
            "setViewport:",
            "setFragmentTexture:atIndex:",
            "setVertexBuffer:offset:atIndex:",
            "drawPrimitives:vertexStart:vertexCount:",
        ];
        const AFTER: [&str; 3] = [
            "setVertexBufferOffset:atIndex:",
            "setVertexBuffer:offset:atIndex:",
            "drawPrimitives:vertexStart:vertexCount:",
        ];
        let viewport = RgfxOpViewport {
            width_bits: 64.0f64.to_bits(),
            height_bits: 64.0f64.to_bits(),
            zfar_bits: 1.0f64.to_bits(),
            ..RgfxOpViewport::default()
        };
        let texture = RgfxOpSetTexture {
            texture_obj_id: 5,
            index: 1,
        };
        let offset = RgfxOpSetBufferOffset {
            offset: 64,
            index: 0,
        };
        let in_a_run = |mesh: Vec<u8>| {
            let ops = [
                op(RGFX_OP_RENDER_SET_VIEWPORT, viewport.as_bytes()),
                op(RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE, texture.as_bytes()),
                draw_ops(2, 16, 0),
                mesh,
                op(RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET, offset.as_bytes()),
                draw_ops(2, 32, 3),
            ];
            pass_of(&ops.concat())
        };
        let (grid, object, mesh) = ([4, 1, 1], [1, 1, 1], [4, 1, 1]);
        let groups = RgfxOpDrawMeshThreadgroups {
            threadgroups_per_grid: grid,
            threads_per_object_threadgroup: object,
            threads_per_mesh_threadgroup: mesh,
        };
        let groups = op(RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS, groups.as_bytes());
        let threads = RgfxOpDrawMeshThreads {
            threads_per_grid: grid,
            threads_per_object_threadgroup: object,
            threads_per_mesh_threadgroup: mesh,
        };
        let threads = op(RGFX_OP_RENDER_DRAW_MESH_THREADS, threads.as_bytes());
        let indirect = |indirect_buffer_obj_id| {
            let draw = RgfxOpDrawMeshThreadgroupsIndirect {
                indirect_buffer_obj_id,
                indirect_buffer_offset: 16,
                threads_per_object_threadgroup: object,
                threads_per_mesh_threadgroup: mesh,
            };
            op(
                RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT,
                draw.as_bytes(),
            )
        };
        /// What a case sets on its platform first.
        type Scripted<'s> = &'s dyn Fn(&FakePlatform);
        let none: Scripted<'_> = &|_| {};
        let dies: Scripted<'_> = &|p| {
            p.script().after(GROUPS, 0, Step::crash());
        };
        // Each case's mesh draw, the selector it reaches the platform by, where it does, and
        // whether the ops after it do.
        for (case, mesh, script, sent, goes_on) in [
            ("threadgroups", groups.clone(), none, Some(GROUPS), true),
            ("threads", threads, none, Some(THREADS), true),
            ("indirect", indirect(3), none, Some(INDIRECT), true),
            ("indirect of no buffer", indirect(99), none, None, false),
            ("a death", groups, dies, Some(GROUPS), false),
        ] {
            let ops = in_a_run(mesh);
            let together = walked(&ops, true, script);
            assert_eq!(together, walked(&ops, false, script), "{case}");
            let sels = (together.1.iter().map(|(sel, _)| *sel))
                .skip_while(|sel| *sel != BEFORE[0])
                .take_while(|sel| sel.starts_with("set") || sel.starts_with("draw"));
            let after: &[&str] = if goes_on { &AFTER } else { &[] };
            let expected = BEFORE.iter().chain(&sent).chain(after).copied();
            assert_eq!(
                sels.collect::<Vec<_>>(),
                expected.collect::<Vec<_>>(),
                "{case}"
            );
        }
    }

    /// The walk takes a vertex buffer's bind and the draw after it together, of primitives or of
    /// indexed primitives, with the draw's own arguments, over the bytes of both ops; not one
    /// whose index buffer the context does not hold, nor a bind with another op after it.
    #[test]
    fn a_draw_of_either_kind_is_taken_with_its_bind() {
        let (_, dec) = setup();
        let ops = draw_ops(2, 256, 6);
        let (draw, len) = dec.vertex_draw(&ops).expect("a draw of primitives");
        assert_eq!((draw.offset, draw.index, len), (256, 0, ops.len()));
        assert!(matches!(
            draw.vertices,
            Vertices::Run { start: 6, count: 3 }
        ));
        let mut ops = indexed_draw_ops(2, 512, 3, 12);
        let both = ops.len();
        ops.extend(draw_ops(2, 0, 0));
        let (draw, len) = dec.vertex_draw(&ops).expect("an indexed draw");
        assert_eq!((draw.offset, draw.primitive_type, len), (512, 3, both));
        let Vertices::Indexed {
            count: 3,
            index_type: 0,
            buffer,
            offset: 12,
        } = draw.vertices
        else {
            panic!("the draw's own indices: {:?}", draw.vertices);
        };
        assert!(std::ptr::eq(buffer, dec.require_buffer(3).unwrap()));
        assert!(dec.vertex_draw(&indexed_draw_ops(2, 0, 99, 0)).is_none());
        let bind = &draw_ops(2, 0, 0)[..8 + size_of::<RgfxOpSetBuffer>()];
        assert!(dec.vertex_draw(&[bind, bind].concat()).is_none());
    }

    /// A draw sent together with those beside it binds its vertex buffer as its
    /// `SET_VERTEX_BUFFER` alone does: it ends the mark a refused buffer left on the slot, so a
    /// `setVertexBufferOffset:atIndex:` after it reaches the platform.
    #[test]
    fn a_draw_sent_together_ends_its_slots_refused_mark() {
        const OFFSET: &str = "setVertexBufferOffset:atIndex:";
        let mut ops = op(
            RGFX_OP_RENDER_SET_VERTEX_BUFFER,
            RgfxOpSetBuffer {
                buffer_obj_id: 99,
                offset: 0,
                index: 0,
            }
            .as_bytes(),
        );
        ops.extend(draw_ops(2, 16, 0));
        let offset = RgfxOpSetBufferOffset {
            offset: 64,
            index: 0,
        };
        ops.extend(op(
            RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET,
            offset.as_bytes(),
        ));
        for gathers in [true, false] {
            GATHERS.set(if gathers { Gathers::All } else { Gathers::None });
            let (p, mut dec) = setup();
            let device = p.device();
            dec.refuse(99, RGFX_CMD_BUFFER_CREATE, refused::Cause::Memory);
            let message = command_buffer_message(100, 1, &pass_of(&ops));
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            GATHERS.set(Gathers::All);
            assert_eq!(p.call_log().count(OFFSET), 1, "gathers {gathers}");
        }
    }

    /// A video session's create, of H.264 decode, as object `obj_id`.
    fn video_session_create(obj_id: u64) -> RgfxVideoSessionCreate {
        RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id,
            codec: RGFX_VIDEO_CODEC_H264,
            direction: RGFX_VIDEO_DECODE,
        }
    }

    /// A session's create reads the driver's libraries in, so that its first decode finds their
    /// code in memory.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_video_session_reads_the_driver_s_libraries_ahead() {
        use reims_vgpu_video::library_pages::testkit::DriverLibrary;

        assert!(DriverLibrary::is_read_in(|library| {
            let (p, mut dec) = setup();
            let device = p.device();
            dec.set_video(Arc::new(FakeVideo(Arc::default(), p.device())));
            library.take_back();
            let create = video_session_create(40);
            assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        }));
    }

    /// A video session's `OBJECT_DESTROY` lets it go on the video worker: the session ends there,
    /// not on the thread that carries the destroy out.
    #[test]
    fn a_video_sessions_destroy_ends_it_on_the_video_worker() {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        let create = video_session_create(40);
        assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        dec.video_worker().hold();
        assert_eq!(dec.decode(&device, &destroy(40)).unwrap(), Ok(()));
        assert!(seen.ended_on.lock().is_empty());
        dec.video_worker().release();
        dec.video_worker().flush();
        assert_ended_on_the_video_worker(&seen);
    }

    /// An open video encoder's hold of its session, which a walk takes at `ENCODER_BEGIN_VIDEO`,
    /// keeps the session past its `OBJECT_DESTROY`; the hold's drop, the last, then ends it on the
    /// video worker, not on the walk's thread.
    #[test]
    fn a_walks_hold_of_a_destroyed_session_ends_it_on_the_video_worker() {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        let create = video_session_create(40);
        assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        let hold = dec.require_video_session(40).unwrap();
        assert_eq!(dec.decode(&device, &destroy(40)).unwrap(), Ok(()));
        dec.video_worker().flush();
        assert!(seen.ended_on.lock().is_empty(), "the walk's hold keeps it");
        drop(hold);
        dec.video_worker().flush();
        assert_ended_on_the_video_worker(&seen);
    }

    /// One session ended, on a thread of the video worker's (`reims-vgpu.graphics-video-<i>`).
    fn assert_ended_on_the_video_worker(seen: &VideoSeen) {
        let ended = seen.ended_on.lock();
        let on_worker = |thread: &Option<String>| {
            thread
                .as_deref()
                .and_then(|name| name.strip_prefix("reims-vgpu.graphics-video-"))
                .is_some_and(|i| i.parse::<usize>().is_ok())
        };
        assert!(
            ended.len() == 1 && on_worker(&ended[0]),
            "the session ended on {ended:?}"
        );
    }

    /// A decode a fake host's video was handed: its session's codec, its access unit (offset,
    /// size), its parameter sets and its planes (offset, bytes per row, width, height).
    type SeenDecode = (u32, u64, u64, Vec<u8>, [u64; 4], [u64; 4]);
    /// A plane's memory: its identity, where the plane's buffer lies in it, and its bytes.
    type SeenPages = [Option<(MemoryIdentity, u64, usize)>; 2];

    /// What a fake host's video was handed: each decode, whether each of its planes was in a
    /// device cache, and the thread each of its sessions ended on.
    #[derive(Default)]
    struct VideoSeen {
        decodes: Mutex<Vec<SeenDecode>>,
        cached: Mutex<Vec<[bool; 2]>>,
        /// Each plane's memory: its identity, where the plane's buffer lies in it, and its bytes.
        pages: Mutex<Vec<SeenPages>>,
        output_rows: Mutex<Vec<u32>>,
        ended_on: Mutex<Vec<Option<String>>>,
        /// Each decode's picture fails to land, as its session finds once the decode ran.
        unlanded: std::sync::atomic::AtomicBool,
        /// Each decode answers no picture, as for one the stream's random access skips.
        skipped: std::sync::atomic::AtomicBool,
        /// Each decode's [`Landed`], which a test tells of the decode done ([`Landed::decoded`]).
        landings: Mutex<Vec<Arc<Landed>>>,
        /// Each decode tells of itself done before it answers, as a session whose decode ended
        /// before its command buffer's commit does.
        decoded_at_once: std::sync::atomic::AtomicBool,
        /// The sessions have a decode's landing wait for its output's uses
        /// ([`GraphicsVideoSession::lands_after_uses`]), and what each decode was handed of them.
        after_uses: std::sync::atomic::AtomicBool,
        uses: Mutex<Vec<Option<Arc<super::super::output_uses::OutputUses<FakePlatform>>>>>,
        /// Each session's event, in the order the sessions were made: a test sets it to a
        /// decode's value as the host's landing does once the picture's planes are said written
        /// (`super::super::super::video_host`).
        events: Mutex<Vec<<FakePlatform as Platform>::SharedEvent>>,
        /// Each encode's frame index, in the order the sessions were handed them.
        encodes: Mutex<Vec<u64>>,
        /// The predicted pictures' QP of the settings the sessions were handed.
        settings: Mutex<Vec<u32>>,
    }

    /// A fake host's video of H.264 and HEVC decode, and H.264 encode, recording into its
    /// [`VideoSeen`]; each of its sessions' decodes and encodes answers the next value of the
    /// session's event, from 1.
    struct FakeVideo(Arc<VideoSeen>, <FakePlatform as Platform>::Device);

    /// A session of [`FakeVideo`]'s.
    struct FakeSession {
        codec: u32,
        seen: Arc<VideoSeen>,
        event: <FakePlatform as Platform>::SharedEvent,
        decodes: AtomicUsize,
        /// The parameter sets it was handed since its last decode.
        sets: Mutex<Vec<u8>>,
        /// Whether it decodes, which a save can write.
        savable: bool,
        /// What it keeps for a save, once it does: its decodes' sizes.
        kept: Mutex<Option<Vec<u8>>>,
    }

    impl GraphicsVideo<FakePlatform> for FakeVideo {
        fn caps(&self) -> Vec<reims_vgpu_graphics::wire::RgfxVideoCodecCaps> {
            Vec::new()
        }
        fn session(
            &self,
            codec: u32,
            direction: u32,
        ) -> Option<Arc<dyn GraphicsVideoSession<FakePlatform>>> {
            let codecs = [RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC];
            let encodes = direction == reims_vgpu_graphics::wire::RGFX_VIDEO_ENCODE
                && codec == RGFX_VIDEO_CODEC_H264;
            if !codecs.contains(&codec) || (direction != RGFX_VIDEO_DECODE && !encodes) {
                return None;
            }
            let event = self.1.new_shared_event()?;
            self.0.events.lock().push(event.clone_ref());
            Some(Arc::new(FakeSession {
                codec,
                seen: Arc::clone(&self.0),
                event,
                decodes: AtomicUsize::new(0),
                sets: Mutex::default(),
                savable: !encodes,
                kept: Mutex::new(None),
            }))
        }
    }

    impl Drop for FakeSession {
        fn drop(&mut self) {
            let thread = std::thread::current().name().map(str::to_owned);
            self.seen.ended_on.lock().push(thread);
        }
    }

    impl GraphicsVideoSession<FakePlatform> for FakeSession {
        fn event(&self) -> reims_vgpu_vulkan::core::platform::event::EventRef<'_, FakePlatform> {
            reims_vgpu_vulkan::core::platform::event::EventRef::Shared(&self.event)
        }

        fn codec(&self) -> u32 {
            self.codec
        }

        fn parameter_sets(&self, sets: &[u8]) -> RaiseResult<()> {
            self.sets.lock().extend_from_slice(sets);
            Ok(())
        }

        fn lands_after_uses(&self) -> bool {
            self.seen.after_uses.load(Ordering::Relaxed)
        }

        fn decode(&self, d: &VideoDecode<'_, FakePlatform>) -> RaiseResult<Decoded> {
            let plane =
                |p: &VideoPlane<'_, FakePlatform>| [p.offset, p.bytes_per_row, p.width, p.height];
            self.seen.decodes.lock().push((
                self.codec,
                d.offset,
                d.size,
                std::mem::take(&mut *self.sets.lock()),
                plane(&d.luma),
                plane(&d.chroma),
            ));
            self.seen
                .cached
                .lock()
                .push([d.luma.cached, d.chroma.cached]);
            let pages = |p: &VideoPlane<'_, FakePlatform>| {
                (p.pages.as_ref()).map(|pages| {
                    (
                        pages.memory.identity(),
                        pages.buffer_offset,
                        pages.memory.length(),
                    )
                })
            };
            self.seen
                .pages
                .lock()
                .push([pages(&d.luma), pages(&d.chroma)]);
            self.seen.output_rows.lock().push(d.output_rows);
            self.seen.uses.lock().push(d.uses.clone());
            let landed = Arc::new(Landed::default());
            if self.seen.unlanded.load(Ordering::Relaxed) {
                landed.fail();
            }
            if self.seen.decoded_at_once.load(Ordering::Relaxed) {
                landed.decoded();
            }
            self.seen.landings.lock().push(Arc::clone(&landed));
            if let Some(kept) = &mut *self.kept.lock() {
                kept.push(d.size as u8);
            }
            Ok(Decoded {
                value: self.decodes.fetch_add(1, Ordering::Relaxed) as u64 + 1,
                skipped: self.seen.skipped.load(Ordering::Relaxed),
                landed: Some(landed),
            })
        }

        fn encode_settings(
            &self,
            settings: &reims_vgpu_graphics::ops::video::RgfxVideoEncodeSettings,
        ) -> RaiseResult<()> {
            self.seen.settings.lock().push(settings.qp_p);
            Ok(())
        }

        fn encode(
            &self,
            e: &super::super::video::VideoEncode<'_, FakePlatform>,
        ) -> RaiseResult<u64> {
            self.seen.encodes.lock().push(e.frame_index);
            Ok(self.decodes.fetch_add(1, Ordering::Relaxed) as u64 + 1)
        }

        fn keep_for_save(&self) {
            *self.kept.lock() = self.savable.then(Vec::new);
        }

        fn is_savable(&self) -> bool {
            self.kept.lock().is_some()
        }

        fn saved(&self) -> Option<Vec<u8>> {
            self.kept.lock().clone()
        }

        fn restore(&self, saved: &[u8]) -> bool {
            *self.kept.lock() = Some(saved.to_vec());
            true
        }
    }

    /// Of a VM that can be suspended a decode session is saved, with what it keeps, and a load
    /// gives that to the one it makes again; an encode session refuses the save, and so does a
    /// decode session of a VM that cannot be, which keeps nothing.
    #[test]
    fn a_decode_session_is_saved_with_what_it_keeps_and_an_encode_session_is_not() {
        use super::super::imports::Imports;

        let none = || Imports {
            pages: Default::default(),
            surfaces: Default::default(),
            lost_surfaces: Default::default(),
            own: Default::default(),
            ranges: Vec::new(),
        };
        let encode = || RgfxVideoSessionCreate {
            direction: reims_vgpu_graphics::wire::RGFX_VIDEO_ENCODE,
            ..video_session_create(41)
        };
        let made = |keeps: bool| {
            let (p, mut dec) = setup();
            let device = p.device();
            dec.set_video(Arc::new(FakeVideo(Arc::default(), p.device())));
            let before = dec.unmade_again(&none()).objects();
            if keeps {
                dec.keep_records();
            }
            let create = video_session_create(40);
            assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
            let after = dec.unmade_again(&none()).objects();
            assert_eq!(after - before, usize::from(!keeps));
            (device, dec, after)
        };
        let (_, plain, _) = made(false);
        drop(plain);
        let (device, mut dec, before) = made(true);
        let session = dec.require_video_session(40).unwrap();
        assert!(session.session().restore(&[7, 9]));
        let values = dec.export_live_values(&device, &[]).unwrap();
        assert_eq!(values.video_sessions, [(40, vec![7, 9])]);
        assert_eq!(dec.decode(&device, encode().as_bytes()).unwrap(), Ok(()));
        assert_eq!(dec.unmade_again(&none()).objects(), before + 1);
        assert!(dec.export_live_values(&device, &[]).is_err());

        let (device, again, _) = made(true);
        assert_eq!(again.import_live_values(&device, &values), Ok(()));
        let session = again.require_video_session(40).unwrap();
        assert_eq!(session.session().saved(), Some(vec![7, 9]));
    }

    /// A texture over IOSurface 0x99's plane `plane`, in buffer 6, at `offset` with rows of 64
    /// bytes, `width` by `height` pixels of `pixel_format`.
    fn surface_plane_texture(
        obj_id: u64,
        plane: u32,
        pixel_format: u32,
        offset: u64,
        width: u32,
        height: u32,
    ) -> RgfxTextureFromIOSurface {
        RgfxTextureFromIOSurface {
            header: RgfxMsgHeader::of(
                RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                size_of::<RgfxTextureFromIOSurface>(),
                0,
            ),
            obj_id,
            resource_id: obj_id,
            buffer_obj_id: 6,
            offset,
            bytes_per_row: 64,
            iosurface_id: 0x99,
            plane,
            desc: RgfxTextureDescriptor {
                pixel_format,
                texture_type: 2,
                width,
                height,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 3,
                ..RgfxTextureDescriptor::default()
            },
            writers_offset: RGFX_SURFACE_NO_WRITERS,
        }
    }

    /// A video encoder hands its session each decode with the objects it names resolved: the
    /// access unit's place in its buffer, the parameter sets that follow the op's body, where
    /// each plane's texture lies in the surface's buffer, and the rows the surface holds
    /// (`output_rows`); the command buffer then waits for the
    /// session's event to reach the value the decode answers, before its commit. A session the
    /// host has no video for is refused. The window hears of each decode, to keep the host's screen
    /// on (`reims_vgpu_window::awake`).
    #[test]
    fn a_video_encoder_hands_its_session_each_decode() {
        let (p, mut dec) = setup();
        let device = p.device();
        let session = RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id: 40,
            codec: RGFX_VIDEO_CODEC_H264,
            direction: RGFX_VIDEO_DECODE,
        };
        assert_eq!(
            dec.decode(&device, session.as_bytes()).unwrap(),
            Err(DecodeError::Refused)
        );
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        assert_eq!(dec.decode(&device, session.as_bytes()).unwrap(), Ok(()));

        // The surface's buffer, and a texture over each of its two planes.
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 6,
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        for t in [
            surface_plane_texture(7, 0, 10, 32, 64, 16),
            surface_plane_texture(8, 1, 30, 32 + 64 * 16, 32, 8),
        ] {
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }

        let sets = [0u8, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68];
        let mut decode = body_of(&RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 16,
            bitstream_size: 100,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            parameter_sets_size: sets.len() as u32,
            output_rows: 16,
        });
        decode.extend_from_slice(&sets);
        decode.resize(decode.len().next_multiple_of(8), 0);
        let pass = RgfxOpVideoPass { session_obj_id: 40 };
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
        ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, &decode));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        assert!(!reims_vgpu_window::awake::plays());
        assert_eq!(
            dec.decode(&device, &command_buffer_message(100, 1, &ops))
                .unwrap(),
            Ok(())
        );
        assert!(
            reims_vgpu_window::awake::plays(),
            "the window keeps the host's screen on for a video"
        );
        assert_eq!(
            *seen.decodes.lock(),
            [(
                RGFX_VIDEO_CODEC_H264,
                16,
                100,
                sets.to_vec(),
                [32, 64, 64, 16],
                [32 + 64 * 16, 64, 32, 8]
            )]
        );
        assert_eq!(*seen.cached.lock(), [[false, false]], "a buffer of its own");
        assert!(
            seen.pages.lock()[0].iter().all(Option::is_none),
            "a device buffer is no memory the host's video reaches in place"
        );
        assert_eq!(*seen.output_rows.lock(), [16], "the rows the surface holds");
        let calls = p.call_log().calls();
        let sels: Vec<&str> = calls
            .iter()
            .map(|c| c.sel)
            .filter(|&sel| sel == "encodeWaitForEvent:value:" || sel == "commit")
            .collect();
        assert_eq!(sels, ["encodeWaitForEvent:value:", "commit"]);
        let wait = calls
            .iter()
            .find(|c| c.sel == "encodeWaitForEvent:value:")
            .unwrap();
        assert_eq!(wait.args.get(1), Some(&Arg::U64(1)));
    }

    /// The settings an encode op carries reach its session where the encode is refused, here for a
    /// buffer the host does not have, as for one it refused the memory: the guest sends them once.
    #[test]
    fn a_refused_encode_s_settings_reach_its_session() {
        use reims_vgpu_graphics::ops::video::{
            RGFX_OP_VIDEO_ENCODE_H264, RgfxVideoEncodeSettings, RgfxVideoOpEncode,
        };

        let (p, mut dec) = setup();
        let device = p.device();
        let seen = decode_setup(&p, &mut dec);
        let session = RgfxVideoSessionCreate {
            direction: reims_vgpu_graphics::wire::RGFX_VIDEO_ENCODE,
            ..video_session_create(41)
        };
        assert_eq!(dec.decode(&device, session.as_bytes()).unwrap(), Ok(()));
        let settings = RgfxVideoEncodeSettings {
            qp_p: 31,
            ..RgfxVideoEncodeSettings::default()
        };
        // Its bitstream's buffer, its result's, and then neither is one the host does not have.
        for (seqno, (bitstream, result)) in [(1, (99, 2)), (2, (2, 99)), (3, (2, 2))] {
            let encode = RgfxVideoOpEncode {
                source_luma_texture_obj_id: 7,
                source_chroma_texture_obj_id: 8,
                bitstream_buffer_obj_id: bitstream,
                bitstream_capacity: 1024,
                result_buffer_obj_id: result,
                result_offset: 2048,
                frame_index: seqno,
                settings_size: size_of::<RgfxVideoEncodeSettings>() as u32,
                ..RgfxVideoOpEncode::default()
            };
            let mut body = encode.as_bytes().to_vec();
            body.extend(settings.as_bytes());
            let pass = RgfxOpVideoPass { session_obj_id: 41 };
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
            ops.extend(op(RGFX_OP_VIDEO_ENCODE_H264, &body));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            let message = command_buffer_message(100 + seqno, seqno, &ops);
            let taken = refusing(|| dec.decode(&device, &message));
            assert_eq!(taken.is_ok(), seqno == 3, "encode {seqno}: {taken:?}");
            assert_eq!(seen.settings.lock().len() as u64, seqno, "encode {seqno}");
        }
        assert_eq!(*seen.settings.lock(), [31; 3]);
        assert_eq!(*seen.encodes.lock(), [3], "the refused ones were not taken");
    }

    /// A video encoder hands its session each encode, and the command buffer then waits for the
    /// session's event to reach the value the encode answers, before its commit: the session
    /// reads the source in place, which the guest writes again only after the command buffer
    /// completes (`super::super::video`'s `encode_op`).
    #[test]
    fn a_video_encoder_s_buffer_waits_for_its_session_s_encode_before_its_commit() {
        use reims_vgpu_graphics::ops::video::{RGFX_OP_VIDEO_ENCODE_H264, RgfxVideoOpEncode};

        let (p, mut dec) = setup();
        let device = p.device();
        let seen = decode_setup(&p, &mut dec);
        let session = RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id: 41,
            codec: RGFX_VIDEO_CODEC_H264,
            direction: reims_vgpu_graphics::wire::RGFX_VIDEO_ENCODE,
        };
        assert_eq!(dec.decode(&device, session.as_bytes()).unwrap(), Ok(()));
        let encode = RgfxVideoOpEncode {
            source_luma_texture_obj_id: 7,
            source_chroma_texture_obj_id: 8,
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 0,
            bitstream_capacity: 1024,
            result_buffer_obj_id: 2,
            result_offset: 2048,
            frame_index: 0,
            ..RgfxVideoOpEncode::default()
        };
        let pass = RgfxOpVideoPass { session_obj_id: 41 };
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
        ops.extend(op(RGFX_OP_VIDEO_ENCODE_H264, encode.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &command_buffer_message(100, 1, &ops))
                .unwrap(),
            Ok(())
        );
        assert_eq!(*seen.encodes.lock(), [0], "the session took the encode");
        let calls = p.call_log().since(mark);
        let sels: Vec<&str> = calls
            .iter()
            .map(|c| c.sel)
            .filter(|&sel| sel == "encodeWaitForEvent:value:" || sel == "commit")
            .collect();
        assert_eq!(sels, ["encodeWaitForEvent:value:", "commit"]);
        let wait = calls
            .iter()
            .find(|c| c.sel == "encodeWaitForEvent:value:")
            .unwrap();
        let event = seen.events.lock()[1].clone_ref();
        assert_eq!(
            wait.args,
            [
                Arg::Obj(Some(EventRef::<FakePlatform>::Shared(&event).id())),
                Arg::U64(1),
            ],
            "the encode session's event, at the encode's value"
        );
    }

    /// The guest's driver sends a stream's parameter sets with the first picture after they
    /// change, and not again, whatever became of that picture: one the host refuses before its
    /// session takes it (here its chroma plane names no texture) leaves its sets with the
    /// session, so the next picture, which comes without, decodes. H.264 and HEVC alike.
    #[test]
    fn a_refused_picture_leaves_its_parameter_sets_with_the_session() {
        let hevc = RgfxVideoSessionCreate {
            codec: RGFX_VIDEO_CODEC_HEVC,
            ..video_session_create(41)
        };
        for (tag, session_obj_id) in [
            (RGFX_OP_VIDEO_DECODE_H264, 40),
            (RGFX_OP_VIDEO_DECODE_H265, 41),
        ] {
            let (p, mut dec) = setup();
            let device = p.device();
            let seen = decode_setup(&p, &mut dec);
            assert_eq!(dec.decode(&device, hevc.as_bytes()).unwrap(), Ok(()));
            let mut decode = |seqno, sets: &[u8], chroma_texture_obj_id| {
                // An HEVC decode's body is laid out as an H.264 one's.
                let mut body = body_of(&RgfxVideoOpDecode {
                    bitstream_buffer_obj_id: 2,
                    bitstream_offset: 16,
                    bitstream_size: 100,
                    luma_texture_obj_id: 7,
                    chroma_texture_obj_id,
                    parameter_sets_size: sets.len() as u32,
                    output_rows: 16,
                });
                body.extend_from_slice(sets);
                body.resize(body.len().next_multiple_of(8), 0);
                let pass = RgfxOpVideoPass { session_obj_id };
                let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
                ops.extend(op(tag, &body));
                ops.extend(op(RGFX_OP_ENCODER_END, &[]));
                let message = command_buffer_message(100 + seqno, seqno, &ops);
                dec.decode(&device, &message).is_ok()
            };
            let sets = [0u8, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68];
            assert!(!decode(1, &sets, 99), "a chroma plane that names nothing");
            assert!(seen.decodes.lock().is_empty(), "no session was handed it");
            assert!(decode(2, &[], 8));
            let taken: Vec<_> = (seen.decodes.lock().iter()).map(|d| d.3.clone()).collect();
            assert_eq!(taken, [sets.to_vec()], "the next picture decodes with them");
        }
    }

    /// The host's video writes a picture, an access unit and an encode's result by its own hand,
    /// not as the GPU's writes that a buffer over read-only pages drops, so none is taken over
    /// pages the sender's process maps read-only: a decode into such planes and an encode of such
    /// a bitstream or result fail their command buffer, and no session is handed them. A texture
    /// over such pages is still made, and an encode still reads its source there; over the
    /// process's writable pages each op is handed on.
    #[test]
    fn the_host_s_video_writes_no_pages_its_process_maps_read_only() {
        use super::super::surface_pages::READ_ONLY_OPTION;
        use super::super::surface_pages::tests::{BLOCK, rig};
        use reims_vgpu_graphics::ops::video::{RGFX_OP_VIDEO_ENCODE_H264, RgfxVideoOpEncode};
        use reims_vgpu_graphics::wire::{
            RGFX_STATUS_OK, RGFX_SURFACE_PAGES_PRIVATE, RGFX_SURFACE_PAGES_READ_ONLY,
        };

        let mut r = rig(8);
        let page = r.page;
        r.dec.hold_resource_ids(0, 0);
        let seen = Arc::new(VideoSeen::default());
        r.dec
            .set_video(Arc::new(FakeVideo(Arc::clone(&seen), r.p.device())));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        let encoder = RgfxVideoSessionCreate {
            direction: reims_vgpu_graphics::wire::RGFX_VIDEO_ENCODE,
            ..video_session_create(41)
        };
        for m in [
            queue.as_bytes(),
            video_session_create(40).as_bytes(),
            encoder.as_bytes(),
        ] {
            assert_eq!(r.dec.decode(&r.device, m).unwrap(), Ok(()));
        }
        // Buffer 6 over the read-only pages with textures 7 and 8, and buffer 16 over writable
        // ones with textures 17 and 18.
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        for (base, block, at, flags) in [
            (0, BLOCK, 0, read_only),
            (10, BLOCK + 0x8000, 4, RGFX_SURFACE_PAGES_PRIVATE),
        ] {
            assert_eq!(
                r.pages_flagged(block, 0, &[(at, 1)], page, flags),
                RGFX_STATUS_OK
            );
            assert_eq!(
                r.pages_buffer_of(base + 6, 0, block, 0, page, READ_ONLY_OPTION),
                Ok(())
            );
            for mut t in [
                surface_plane_texture(base + 7, 0, 10, 0, 64, 16),
                surface_plane_texture(base + 8, 1, 30, 64 * 16, 32, 8),
            ] {
                t.buffer_obj_id = base + 6;
                assert_eq!(r.dec.decode(&r.device, t.as_bytes()).unwrap(), Ok(()));
            }
        }
        let mut seqno = 0;
        let mut taken = |session_obj_id, tag, body: &[u8]| {
            seqno += 1;
            let pass = RgfxOpVideoPass { session_obj_id };
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
            ops.extend(op(tag, body));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            let message = command_buffer_message(100 + seqno, seqno, &ops);
            r.dec.decode(&r.device, &message).is_ok()
        };
        // The access unit is only read, so it may lie in either.
        let mut decode = |luma, chroma| {
            let decode = RgfxVideoOpDecode {
                bitstream_buffer_obj_id: 6,
                bitstream_offset: 0,
                bitstream_size: 64,
                luma_texture_obj_id: luma,
                chroma_texture_obj_id: chroma,
                ..RgfxVideoOpDecode::default()
            };
            taken(40, RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes())
        };
        assert!(!decode(7, 8), "both planes over read-only pages");
        assert!(!decode(17, 8), "chroma over read-only pages");
        assert!(!decode(7, 18), "luma over read-only pages");
        assert!(seen.decodes.lock().is_empty());
        assert!(decode(17, 18));
        assert_eq!(seen.decodes.lock().len(), 1);
        let mut encode = |bitstream, result, frame_index| {
            let encode = RgfxVideoOpEncode {
                source_luma_texture_obj_id: 7,
                source_chroma_texture_obj_id: 8,
                bitstream_buffer_obj_id: bitstream,
                bitstream_offset: 0,
                bitstream_capacity: 1024,
                result_buffer_obj_id: result,
                result_offset: 2048,
                frame_index,
                ..RgfxVideoOpEncode::default()
            };
            taken(41, RGFX_OP_VIDEO_ENCODE_H264, encode.as_bytes())
        };
        assert!(!encode(6, 16, 1), "its access unit into read-only pages");
        assert!(!encode(16, 6, 2), "its result into read-only pages");
        assert!(encode(16, 16, 3), "a source in read-only pages is read");
        assert_eq!(*seen.encodes.lock(), [3]);
    }

    /// A decode's command buffer completes as its GPU work did where its picture landed, and
    /// failed, Metal's internal error with its code and its GPU times, where it did not (its
    /// planes refused, or a decode the hardware failed once it ran), which the guest's video
    /// driver answers as a decode error; never as a picture decoded.
    #[test]
    fn a_decode_whose_picture_did_not_land_fails_its_command_buffer() {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        let captured = Arc::new(Mutex::new(Vec::<RgfxCbComplete>::new()));
        let sink = Arc::clone(&captured);
        dec.set_completion_sink(Arc::new(move |record| sink.lock().push(record)));
        assert_eq!(
            dec.decode(&device, video_session_create(40).as_bytes())
                .unwrap(),
            Ok(())
        );
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 6,
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        for t in [
            surface_plane_texture(7, 0, 10, 32, 64, 16),
            surface_plane_texture(8, 1, 30, 32 + 64 * 16, 32, 8),
        ] {
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }
        let decode = RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 16,
            bitstream_size: 100,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            parameter_sets_size: 0,
            output_rows: 16,
        };
        let pass = RgfxOpVideoPass { session_obj_id: 40 };
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
        ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        for (cb_obj_id, unlanded) in [(100, false), (101, true)] {
            seen.unlanded.store(unlanded, Ordering::Relaxed);
            let message = command_buffer_message(cb_obj_id, cb_obj_id, &ops);
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            let committed = p.world().committed();
            assert_eq!(committed.len(), 1);
            assert!(p.world().set_gpu_times(committed[0], 7_000, 9_000));
            p.world().complete_all(CompleteOn::Caller);
        }
        let recs: Vec<_> = (captured.lock().iter())
            .map(|r| {
                (
                    r.cb_obj_id,
                    r.status,
                    r.error_code,
                    r.gpu_start_ns,
                    r.gpu_end_ns,
                )
            })
            .collect();
        assert_eq!(
            recs,
            [
                (100, RGFX_CB_OK, 0, 7_000, 9_000),
                (101, RGFX_CB_INTERNAL, 1, 7_000, 9_000)
            ]
        );
    }

    /// Session 40 of H.264 decode on the fake's video, and buffer 6 with a texture over each of
    /// IOSurface 0x99's two planes, 7 and 8, made on `dec`; what the video saw.
    fn decode_setup(p: &FakePlatform, dec: &mut GraphicsDecoder<FakePlatform>) -> Arc<VideoSeen> {
        let device = p.device();
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        let create = video_session_create(40);
        assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 6,
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        for t in [
            surface_plane_texture(7, 0, 10, 32, 64, 16),
            surface_plane_texture(8, 1, 30, 32 + 64 * 16, 32, 8),
        ] {
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }
        seen
    }

    /// A video encoder on session 40 with one decode into textures 7 and 8 ([`decode_setup`]).
    fn decode_ops() -> Vec<u8> {
        let decode = RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 16,
            bitstream_size: 100,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            parameter_sets_size: 0,
            output_rows: 16,
        };
        let pass = RgfxOpVideoPass { session_obj_id: 40 };
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
        ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops
    }

    /// The device's reset releases the waits it would leave hanging
    /// ([`GraphicsDecoder::release_waits_for_reset`]) by setting the events of the guest's
    /// contexts past every value, never a video session's own: a decode's command buffer, which
    /// waits for its session's event to reach the decode's value, waits on for the host's landing
    /// of the picture, so the reset's settle, which waits for the command buffers committed
    /// before it, waits for the landing too, a stalled one's hold among them (`video_host`'s
    /// `hold_stalled_landing`), and no write of the host's lands in the output once the reset
    /// returns. A shared event of the session's context is set past every value beside it.
    #[test]
    fn a_reset_s_release_leaves_a_decode_s_wait_for_its_session_s_event() {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = decode_setup(&p, &mut dec);
        let event = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 70,
            initial_value: 0,
        };
        assert_eq!(dec.decode(&device, event.as_bytes()).unwrap(), Ok(()));
        let message = command_buffer_message(100, 1, &decode_ops());
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let calls = p.call_log().calls();
        let wait = calls
            .iter()
            .find(|c| c.sel == "encodeWaitForEvent:value:")
            .unwrap();
        assert_eq!(wait.args.get(1), Some(&Arg::U64(1)), "the decode's value");
        let session = seen.events.lock()[0].clone_ref();
        let within = || Duration::from_secs(30);
        assert_eq!(dec.release_waits_for_reset(&device, &within), Ok(()));
        let Some(ObjHandle::SharedEvent(guests)) = dec.named(70) else {
            panic!("no shared event 70");
        };
        assert_eq!(guests.signaled_value(), u64::MAX, "the context's, set");
        assert_eq!(
            session.signaled_value(),
            0,
            "the session's, the landing's to set"
        );
    }

    /// A command buffer whose walk faults after its session took a decode is stood in for by a
    /// buffer that waits for the session's value at the decode's place among the buffer's event
    /// ops (`video::HandOff`): after the signal before it, which is reached before the stand-in's
    /// end and so goes to the guest as the event reaches it, and before the signal after it. The
    /// session's work, the output's landing, runs whatever becomes of the buffer, so the buffer's
    /// failure comes once the stand-in completes, behind that wait: here, once the session's event
    /// reached the value and the fake's GPU then completed the stand-in.
    #[test]
    fn a_stand_in_waits_for_the_decode_its_walk_handed_off() {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = decode_setup(&p, &mut dec);
        let event = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 70,
            initial_value: 0,
        };
        assert_eq!(dec.decode(&device, event.as_bytes()).unwrap(), Ok(()));
        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            signals.lock().push((m.header.r#type, m.obj_id, m.value));
        }));
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, u64::from(m.status)));
        }));
        // A signal of 70 to 2, the decode, a signal of 70 to 3, and a wait for event 99, which
        // the process does not hold: the walk faults there, after the session took the decode.
        let mut ops = event_op(RGFX_OP_SIGNAL_EVENT, 70, 2);
        ops.extend(decode_ops());
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 70, 3));
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 99, 1));
        let message = command_buffer_message(150, 70, &ops);
        assert!(dec.decode(&device, &message).is_err());
        assert_eq!(seen.decodes.lock().len(), 1, "the session took the decode");
        let mark = p.call_log().mark();
        assert!(dec.stand_in_for_failed(&device, &message).unwrap());
        let session = seen.events.lock()[0].clone_ref();
        let Some(ObjHandle::SharedEvent(guests)) = dec.object(70) else {
            panic!("no shared event 70");
        };
        let guests = guests.clone_ref();
        let event_calls: Vec<(&str, Vec<Arg>)> = (p.call_log().since(mark).into_iter())
            .filter(|c| {
                matches!(
                    c.sel,
                    "encodeSignalEvent:value:" | "encodeWaitForEvent:value:"
                )
            })
            .map(|c| (c.sel, c.args))
            .collect();
        let at = |event: &<FakePlatform as Platform>::SharedEvent, value: u64| {
            vec![
                Arg::Obj(Some(EventRef::<FakePlatform>::Shared(event).id())),
                Arg::U64(value),
            ]
        };
        assert_eq!(
            event_calls,
            [
                ("encodeSignalEvent:value:", at(&guests, 2)),
                ("encodeWaitForEvent:value:", at(&session, 1)),
                ("encodeSignalEvent:value:", at(&guests, 3)),
            ],
            "the stand-in's waits and signals, in the buffer's order"
        );
        let asked = (p.call_log().sels_since(mark).into_iter())
            .filter(|sel| *sel == "notifyListener:atValue:block:")
            .count();
        assert_eq!(
            asked, 1,
            "the signal to 2, before the decode's wait, as the event reaches it"
        );
        assert!(
            posted.lock().is_empty(),
            "nothing posted while the decode's work runs"
        );
        // The landing done: the session's event reaches the decode's value, and the stand-in
        // completes behind it, with the buffer's failure.
        session.set_signaled_value(1);
        p.world().complete_all(CompleteOn::Caller);
        let posted = posted.lock();
        assert!(
            posted.contains(&(RGFX_EVT_EVENT_SIGNALLED, 70, 3)),
            "{posted:?}"
        );
        assert_eq!(
            posted.last(),
            Some(&(RGFX_EVT_CB_COMPLETE, 150, u64::from(RGFX_CB_INTERNAL))),
            "{posted:?}"
        );
    }

    /// Where no stand-in is made for a command buffer whose walk faulted after its session took
    /// a decode (here its queue makes no command buffer), the failure, posted at once, waits on
    /// the CPU for the session's value first ([`GraphicsDecoder::wait_for_hand_offs`]): it goes
    /// once the landing is done. What was waited for once is not waited for again.
    #[test]
    fn a_failure_with_no_stand_in_waits_for_the_decode_its_walk_handed_off() {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = decode_setup(&p, &mut dec);
        let mut ops = decode_ops();
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 99, 1));
        let message = command_buffer_message(151, 71, &ops);
        assert!(dec.decode(&device, &message).is_err());
        assert_eq!(seen.decodes.lock().len(), 1, "the session took the decode");
        p.script().push("commandBuffer", Step::Nil);
        assert!(!dec.stand_in_for_failed(&device, &message).unwrap());
        let session = seen.events.lock()[0].clone_ref();
        let seen_at_post = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(300));
                session.set_signaled_value(1);
            });
            dec.wait_for_hand_offs();
            session.signaled_value()
        });
        assert_eq!(
            seen_at_post, 1,
            "the session's value, reached before the post"
        );
        assert!(dec.handed_off.borrow().is_empty(), "waited for once");
    }

    /// Both of the host's failure posts go through [`GraphicsDecoder::stand_in_or_wait`]. A
    /// command buffer whose walk faulted after its session took a decode is stood in for where it
    /// may be, with no wait on the CPU: the stand-in waits for the work. Where none is made, it
    /// answers only once the session's event reached the decode's value, so the failure posted
    /// then comes after the landing. A failed message whose walk handed nothing off answers at
    /// once, the session's work still running.
    #[test]
    fn a_failure_s_post_waits_for_handed_off_work_where_no_stand_in_is_made() {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = decode_setup(&p, &mut dec);
        let mut ops = decode_ops();
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 99, 1));
        let session = seen.events.lock()[0].clone_ref();
        // Stood in for: its decode's value 1 left to the stand-in's wait.
        let message = command_buffer_message(152, 72, &ops);
        let outcome = dec.decode(&device, &message);
        assert!(outcome.is_err());
        assert!(dec.stand_in_or_wait(&device, &message, &outcome, true));
        assert_eq!(session.signaled_value(), 0, "no wait on the CPU");
        // Nothing handed off: at once.
        let nothing = command_buffer_message(153, 73, &event_op(RGFX_OP_WAIT_EVENT, 99, 1));
        let outcome = dec.decode(&device, &nothing);
        assert!(outcome.is_err());
        assert!(!dec.stand_in_or_wait(&device, &nothing, &outcome, false));
        assert_eq!(session.signaled_value(), 0, "no wait on the CPU");
        // Not stood in for: its decode's value 2 waited for first.
        let message = command_buffer_message(154, 74, &ops);
        let outcome = dec.decode(&device, &message);
        assert!(outcome.is_err());
        let answered = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(300));
                session.set_signaled_value(2);
            });
            let stood_in = dec.stand_in_or_wait(&device, &message, &outcome, false);
            (stood_in, session.signaled_value())
        });
        assert_eq!(answered, (false, 2), "answered once the session reached 2");
    }

    /// A plane of a buffer over host memory in a block of the region reaches the host's video as
    /// the block's memory: the block's bytes, the buffer's place in them, and an identity that
    /// ends at the block's `BLOCK_RELEASE`, one for the block whichever decode names it.
    #[test]
    fn a_video_decode_s_planes_carry_their_block_s_memory() {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CURSOR_SPAN,
            RgfxBufferOverHostMemory,
        };

        let block = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
        let size = (block + 0x10_0000 + RGFX_CURSOR_SPAN) as usize;
        let (p, mut dec) = setup_over(size);
        let device = p.device();
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        let session = RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id: 40,
            codec: RGFX_VIDEO_CODEC_H264,
            direction: RGFX_VIDEO_DECODE,
        };
        assert_eq!(dec.decode(&device, session.as_bytes()).unwrap(), Ok(()));
        dec.region.grant(0, block, 0x1_0000);
        let buffer = RgfxBufferOverHostMemory {
            header: RgfxMsgHeader::of(
                RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
                size_of::<RgfxBufferOverHostMemory>(),
                0,
            ),
            obj_id: 6,
            gpu_address: 0,
            region_offset: block + 0x1000,
            length: 0x8000,
            options: 0,
            reserved_34: 0,
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        for t in [
            surface_plane_texture(7, 0, 10, 32, 64, 16),
            surface_plane_texture(8, 1, 30, 32 + 64 * 16, 32, 8),
        ] {
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }
        let decode = RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 16,
            bitstream_size: 100,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            parameter_sets_size: 0,
            output_rows: 0,
        };
        let pass = RgfxOpVideoPass { session_obj_id: 40 };
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
        ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        for seq in [1, 2] {
            let message = command_buffer_message(100 + seq, seq, &ops);
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        }
        let pages = seen.pages.lock().clone();
        assert_eq!(pages.len(), 2);
        let mut keys = Vec::new();
        for planes in &pages {
            for plane in planes {
                let (identity, at, bytes) = plane.clone().expect("the block's memory");
                assert_eq!((at, bytes), (0x1000, 0x1_0000));
                assert!(identity.is_live());
                keys.push(identity.key());
            }
        }
        assert!(
            keys.iter().all(|&k| k == keys[0]),
            "one identity for the block"
        );
        dec.block_released(&device, block, 0, || (), Box::new(|| ()), no_raise());
        assert!(
            pages
                .iter()
                .flatten()
                .flatten()
                .all(|(identity, ..)| !identity.is_live()),
            "the block's release ends it"
        );
    }

    /// Whether a thread waits on the CPU for a buffer's shared event since `mark`, as the host's
    /// work started off a command buffer waits for the buffers of other queues
    /// (`GraphicsDecoder::wait_for_order_on_cpu`): polled until it does, [`PATIENCE`] times at
    /// most.
    ///
    /// [`PATIENCE`]: crate::graphics::tests::PATIENCE
    fn waits_on_the_cpu(p: &FakePlatform, mark: u64) -> bool {
        crate::graphics::tests::eventually(|| {
            (p.call_log().sels_since(mark)).contains(&"waitUntilSignaledValue:timeoutMS:")
        })
    }

    /// A video decode of a command buffer that waits for a buffer of another queue starts once
    /// that buffer has finished: the session's work runs on a queue of its own, which the command
    /// buffer's GPU wait does not hold, so the host waits on the CPU first. A decode whose named
    /// buffer has finished starts at once.
    #[test]
    fn a_video_decode_waits_for_the_buffers_its_command_buffer_runs_after() {
        use reims_vgpu_graphics::ops::{RGFX_OP_SURFACE_ORDER, RgfxSurfaceOrderWait};

        let (p, mut dec) = setup();
        let device = p.device();
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        let other = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 9,
            ..RgfxQueueCreate::default()
        };
        let session = RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id: 40,
            codec: RGFX_VIDEO_CODEC_H264,
            direction: RGFX_VIDEO_DECODE,
        };
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 6,
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        for m in [other.as_bytes(), session.as_bytes(), buffer.as_bytes()] {
            assert_eq!(dec.decode(&device, m).unwrap(), Ok(()));
        }
        for t in [
            surface_plane_texture(7, 0, 10, 32, 64, 16),
            surface_plane_texture(8, 1, 30, 32 + 64 * 16, 32, 8),
        ] {
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }
        let order = |waits: &[(u64, u64)]| {
            let mut body = Vec::new();
            for &(queue_obj_id, seqno) in waits {
                let w = RgfxSurfaceOrderWait {
                    queue_obj_id,
                    seqno,
                };
                body.extend_from_slice(w.as_bytes());
            }
            op(RGFX_OP_SURFACE_ORDER, &body)
        };

        // Queue 9's buffer at seqno 5, which reads the surface, committed and not finished.
        let mut read = command_buffer_message(200, 5, &order(&[]));
        let queue = std::mem::offset_of!(RgfxCommandBuffer, queue_obj_id);
        read[queue..queue + 8].copy_from_slice(&9u64.to_le_bytes());
        assert_eq!(dec.decode(&device, &read).unwrap(), Ok(()));

        // Queue 1's decode into the surface names it.
        let decode = RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 16,
            bitstream_size: 100,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            ..RgfxVideoOpDecode::default()
        };
        let pass = RgfxOpVideoPass { session_obj_id: 40 };
        let mut ops = order(&[(9, 5)]);
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes()));
        ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let message = command_buffer_message(100, 1, &ops);
        let mut walker = dec.sender(None, super::super::Sinks::default());
        let mark = p.call_log().mark();
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&p.device(), &message).unwrap());
            assert!(
                waits_on_the_cpu(&p, mark),
                "the decode waits on the CPU for the read"
            );
            assert!(
                seen.decodes.lock().is_empty(),
                "the decode waits for the read"
            );
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(seen.decodes.lock().len(), 1);

        // Named again once finished: no wait.
        let message = command_buffer_message(101, 2, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(seen.decodes.lock().len(), 2);
    }

    /// An HEVC session takes `DECODE_H265` ops as an H.264 one takes `DECODE_H264`, and a decode
    /// of the other codec on a session faults its command buffer, handing the session nothing.
    #[test]
    fn a_decode_goes_to_a_session_of_its_codec() {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        let session = |obj_id, codec| RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id,
            codec,
            direction: RGFX_VIDEO_DECODE,
        };
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 6,
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        for m in [
            session(40, RGFX_VIDEO_CODEC_H264).as_bytes(),
            session(41, RGFX_VIDEO_CODEC_HEVC).as_bytes(),
            buffer.as_bytes(),
        ] {
            assert_eq!(dec.decode(&device, m).unwrap(), Ok(()));
        }
        // P010's planes: rows of 64 pixels of two bytes, then pairs of them.
        for t in [
            surface_plane_texture(7, 0, 20, 0, 32, 16),
            surface_plane_texture(8, 1, 60, 64 * 16, 16, 8),
        ] {
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }
        let sets = [
            0u8, 0, 0, 1, 0x40, 1, 0, 0, 0, 1, 0x42, 1, 0, 0, 0, 1, 0x44, 1,
        ];
        let mut hevc = body_of(&RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 0,
            bitstream_size: 64,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            parameter_sets_size: sets.len() as u32,
            ..RgfxVideoOpDecode::default()
        });
        hevc.extend_from_slice(&sets);
        hevc.resize(hevc.len().next_multiple_of(8), 0);
        let h264 = RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 0,
            bitstream_size: 64,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            ..RgfxVideoOpDecode::default()
        };
        let pass = |session_obj_id, tag, body: &[u8]| {
            let pass = RgfxOpVideoPass { session_obj_id };
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
            ops.extend(op(tag, body));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops
        };
        let ops = pass(41, RGFX_OP_VIDEO_DECODE_H265, &hevc);
        assert_eq!(
            dec.decode(&device, &command_buffer_message(100, 1, &ops))
                .unwrap(),
            Ok(())
        );
        let ops = pass(41, RGFX_OP_VIDEO_DECODE_H264, h264.as_bytes());
        assert!(
            dec.decode(&device, &command_buffer_message(100, 2, &ops))
                .is_err()
        );
        let ops = pass(40, RGFX_OP_VIDEO_DECODE_H265, &hevc);
        assert!(
            dec.decode(&device, &command_buffer_message(100, 3, &ops))
                .is_err()
        );
        assert_eq!(
            *seen.decodes.lock(),
            [(
                RGFX_VIDEO_CODEC_HEVC,
                0,
                64,
                sets.to_vec(),
                [0, 64, 32, 16],
                [64 * 16, 64, 16, 8]
            )]
        );
    }

    /// A rig whose block at `BLOCK` is a cached IOSurface of two pages, with command queue 1, the
    /// bitstream buffer 2, the H.264 session 40 of a fake host's video, buffer 6 over the block
    /// and textures 7 and 8 over its planes; and what the video is handed.
    fn cached_video() -> (super::super::surface_pages::tests::Rig, Arc<VideoSeen>) {
        video_rig(false)
    }

    /// [`cached_video`]'s rig, its block, where `carrying`, deferred carrying its first page, a
    /// page of guest RAM, the other a run of zeros, as a decoder's new output with a page its
    /// process wrote without a lock is (`RGFX_FEATURE_SURFACE_DEFERRED_CARRY`).
    fn video_rig(carrying: bool) -> (super::super::surface_pages::tests::Rig, Arc<VideoSeen>) {
        use super::super::surface_pages::tests::{BLOCK, RAM, rig};
        use reims_vgpu_graphics::wire::{
            RGFX_PAGE_RUN_ZEROS, RGFX_STATUS_OK, RGFX_SURFACE_PAGES_CACHED,
            RGFX_SURFACE_PAGES_DEFERRED, RgfxPageRun,
        };

        let mut r = rig(8);
        let page = r.page;
        if carrying {
            r.dec.set_deferred_budget(8 * page);
            r.dec.set_deferred_carries();
            let runs = [
                RgfxPageRun {
                    address: RAM + page,
                    length: page,
                },
                RgfxPageRun {
                    address: RGFX_PAGE_RUN_ZEROS,
                    length: page,
                },
            ];
            let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
            assert_eq!(
                r.pages_of_runs(BLOCK, 0, &runs, 2 * page, flags, None),
                RGFX_STATUS_OK
            );
        } else {
            assert_eq!(
                r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
                RGFX_STATUS_OK
            );
        }
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        let bitstream = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 2,
            length: 4096,
            ..RgfxBufferCreate::default()
        };
        let session = RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id: 40,
            codec: RGFX_VIDEO_CODEC_H264,
            direction: RGFX_VIDEO_DECODE,
        };
        let seen = Arc::new(VideoSeen::default());
        r.dec
            .set_video(Arc::new(FakeVideo(Arc::clone(&seen), r.p.device())));
        for m in [queue.as_bytes(), bitstream.as_bytes(), session.as_bytes()] {
            assert_eq!(r.dec.decode(&r.device, m).unwrap(), Ok(()));
        }
        assert_eq!(r.buffer(6, BLOCK, 2 * page), Ok(()));
        r.dec.hold_resource_ids(0, 0);
        for t in [
            surface_plane_texture(7, 0, 10, 32, 64, 16),
            surface_plane_texture(8, 1, 30, 32 + 64 * 16, 32, 8),
        ] {
            assert_eq!(r.dec.decode(&r.device, t.as_bytes()).unwrap(), Ok(()));
        }
        (r, seen)
    }

    /// The `COMMAND_BUFFER` `cb_obj_id` at `seqno` on queue 1 of [`cached_video`]'s rig, which
    /// writes its block at generation 0 and, where it `decodes`, decodes into its planes on
    /// session 40.
    fn writes_cached_video(cb_obj_id: u64, seqno: u64, decodes: bool) -> Vec<u8> {
        writes_cached_video_at(cb_obj_id, seqno, decodes, 0)
    }

    /// [`writes_cached_video`] at generation `cpu_gen`.
    fn writes_cached_video_at(cb_obj_id: u64, seqno: u64, decodes: bool, cpu_gen: u64) -> Vec<u8> {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::{
            RGFX_OP_SURFACE_USE, RGFX_SURFACE_USE_WRITES, RgfxOpSurfaceUse,
        };

        let surface_use = RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen,
            flags: RGFX_SURFACE_USE_WRITES,
            reserved_14: 0,
        };
        let mut ops = op(RGFX_OP_SURFACE_USE, surface_use.as_bytes());
        if decodes {
            let decode = RgfxVideoOpDecode {
                bitstream_buffer_obj_id: 2,
                bitstream_offset: 0,
                bitstream_size: 100,
                luma_texture_obj_id: 7,
                chroma_texture_obj_id: 8,
                ..RgfxVideoOpDecode::default()
            };
            let pass = RgfxOpVideoPass { session_obj_id: 40 };
            ops.extend(op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes()));
            ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes()));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        }
        command_buffer_message(cb_obj_id, seqno, &ops)
    }

    /// [`cached_video`]'s rig with its textures 7 and 8 made again, each over the whole of its
    /// plane of a two-plane 4:2:0 surface 64 by 16 pixels (its message's facts): a decoder's
    /// output, whose planes' rows are the surface's bytes 32 to 1568. The block's cache owes its
    /// first fill, its zeros done.
    fn cached_video_whole() -> (super::super::surface_pages::tests::Rig, Arc<VideoSeen>) {
        video_whole(false)
    }

    /// [`cached_video_whole`] of [`video_rig`]'s rig, its block deferred carrying a page where
    /// `carrying`.
    fn video_whole(carrying: bool) -> (super::super::surface_pages::tests::Rig, Arc<VideoSeen>) {
        use reims_vgpu_graphics::wire::{
            RGFX_SURFACE_FACTS_OFFSET, RGFX_YCBCR_MATRIX_ITU_R_709_2, RgfxSurfaceFacts,
        };

        let (mut r, seen) = video_rig(carrying);
        let facts = RgfxSurfaceFacts {
            surface_pixel_format: u32::from_be_bytes(*b"420v"),
            plane_count: 2,
            width: 64,
            height: 16,
            chroma_offset: 32 + 64 * 16,
            chroma_bytes_per_row: 64,
            ycbcr_matrix: RGFX_YCBCR_MATRIX_ITU_R_709_2,
            reserved_24: 0,
        };
        for mut t in [
            surface_plane_texture(7, 0, 10, 32, 64, 16),
            surface_plane_texture(8, 1, 30, 32 + 64 * 16, 32, 8),
        ] {
            let at = RGFX_SURFACE_FACTS_OFFSET as usize;
            t.header.size = (at + size_of::<RgfxSurfaceFacts>()) as u32;
            let mut message = t.as_bytes().to_vec();
            message.resize(at, 0);
            message.extend_from_slice(facts.as_bytes());
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        }
        // The make's zeros done, which a decode waits for on the CPU.
        r.p.world().complete_all(CompleteOn::Caller);
        (r, seen)
    }

    /// A rig whose block at `BLOCK` is a cached 4:2:0 surface of 64 by 12 pixels, coded 64 by 16,
    /// whose `SURFACE_PAGES` carries its layout as CoreVideo lays a decoder's output: luma from
    /// byte 32 in rows of 64 bytes, its 12 rows extended by the coded picture's 4 before chroma's
    /// at byte 1056, chroma's 6 rows extended to the surface's end; the cache in the pages'
    /// layout. With command queue 1,
    /// the bitstream buffer 2, the H.264 session 40 of a fake host's video, buffer 6 over the
    /// block and textures 7 and 8 over the whole of its planes, its zeros done.
    fn coded_video() -> (super::super::surface_pages::tests::Rig, Arc<VideoSeen>) {
        use super::super::surface_pages::tests::{BLOCK, rig};
        use reims_vgpu_graphics::wire::{
            RGFX_STATUS_OK, RGFX_SURFACE_FACTS_OFFSET, RGFX_SURFACE_PAGES_CACHED,
            RGFX_YCBCR_MATRIX_ITU_R_709_2, RgfxSurfaceFacts, RgfxSurfacePagesLayout,
            RgfxSurfacePlaneLayout,
        };

        let mut r = rig(8);
        let page = r.page;
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 2,
            ..Default::default()
        };
        layout.planes[0] = RgfxSurfacePlaneLayout {
            offset: 32,
            bytes_per_row: 64,
            row_bytes: 64,
            rows: 12,
        };
        layout.planes[1] = RgfxSurfacePlaneLayout {
            offset: 1056,
            bytes_per_row: 64,
            row_bytes: 64,
            rows: 6,
        };
        let flags = RGFX_SURFACE_PAGES_CACHED;
        assert_eq!(
            r.pages_laid_out(BLOCK, 0, &[(1, 1)], page, flags, Some(layout)),
            RGFX_STATUS_OK
        );
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        let bitstream = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 2,
            length: 4096,
            ..RgfxBufferCreate::default()
        };
        let session = RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id: 40,
            codec: RGFX_VIDEO_CODEC_H264,
            direction: RGFX_VIDEO_DECODE,
        };
        let seen = Arc::new(VideoSeen::default());
        r.dec
            .set_video(Arc::new(FakeVideo(Arc::clone(&seen), r.p.device())));
        for m in [queue.as_bytes(), bitstream.as_bytes(), session.as_bytes()] {
            assert_eq!(r.dec.decode(&r.device, m).unwrap(), Ok(()));
        }
        assert_eq!(r.buffer(6, BLOCK, page), Ok(()));
        r.dec.hold_resource_ids(0, 0);
        let facts = RgfxSurfaceFacts {
            surface_pixel_format: u32::from_be_bytes(*b"420v"),
            plane_count: 2,
            width: 64,
            height: 12,
            chroma_offset: 1056,
            chroma_bytes_per_row: 64,
            ycbcr_matrix: RGFX_YCBCR_MATRIX_ITU_R_709_2,
            reserved_24: 0,
        };
        for mut t in [
            surface_plane_texture(7, 0, 10, 32, 64, 12),
            surface_plane_texture(8, 1, 30, 1056, 32, 6),
        ] {
            let at = RGFX_SURFACE_FACTS_OFFSET as usize;
            t.header.size = (at + size_of::<RgfxSurfaceFacts>()) as u32;
            let mut message = t.as_bytes().to_vec();
            message.resize(at, 0);
            message.extend_from_slice(facts.as_bytes());
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        }
        r.p.world().complete_all(CompleteOn::Caller);
        (r, seen)
    }

    /// The `COMMAND_BUFFER` `cb_obj_id` at `seqno` on queue 1 of [`coded_video`]'s rig: where
    /// `output_rows` is given, one that writes its block at generation 0 and decodes into its
    /// planes on session 40, its op saying the surface holds that many luma rows from the luma
    /// plane's first and half as many chroma rows; else one that reads it at generation 1.
    fn coded_video_use(cb_obj_id: u64, seqno: u64, output_rows: Option<u32>) -> Vec<u8> {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::{
            RGFX_OP_SURFACE_USE, RGFX_SURFACE_USE_WRITES, RgfxOpSurfaceUse,
        };

        let surface_use = RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen: u64::from(output_rows.is_none()),
            flags: output_rows.map_or(0, |_| RGFX_SURFACE_USE_WRITES),
            reserved_14: 0,
        };
        let mut ops = op(RGFX_OP_SURFACE_USE, surface_use.as_bytes());
        if let Some(output_rows) = output_rows {
            let decode = RgfxVideoOpDecode {
                bitstream_buffer_obj_id: 2,
                bitstream_offset: 0,
                bitstream_size: 100,
                luma_texture_obj_id: 7,
                chroma_texture_obj_id: 8,
                output_rows,
                ..RgfxVideoOpDecode::default()
            };
            let pass = RgfxOpVideoPass { session_obj_id: 40 };
            ops.extend(op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes()));
            ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes()));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        }
        command_buffer_message(cb_obj_id, seqno, &ops)
    }

    /// A decode into a cached surface whose layout is known, whose op says the surface holds the
    /// coded picture's rows past its crop (`output_rows`), has the cache's copies move those rows
    /// from then on, as far as the surface holds rows for each plane: the download after it
    /// copies the coded 16 luma rows and 8 chroma rows of a picture of 64 by 12 into the pages, as
    /// a Mac's decoder writes them into the surface, not the crop's 12 and 6 alone; and a fill at a
    /// newer CPU generation after it moves every byte in, so the next copy out moves no row the
    /// cache took from neither. A decode whose op names no
    /// rows past the crop (`output_rows` 0) leaves the crop's alone
    /// ([`a_decoders_new_output_takes_no_fill_and_copies_out_its_planes_alone`])
    #[test]
    #[allow(clippy::single_range_in_vec_init)] // lists of one range
    fn a_decodes_coded_rows_below_its_crop_reach_the_pages() {
        use super::super::surface_pages::tests::BLOCK;

        let (mut r, seen) = coded_video();
        let cache = video_cache(&r);
        assert_eq!(
            r.dec
                .decode(&r.device, &coded_video_use(100, 1, Some(16)))
                .unwrap(),
            Ok(())
        );
        assert_eq!(*seen.cached.lock(), [[true, true]], "into the cache");
        complete_staged(&r);
        // Each plane's 16 and 8 rows, 64 bytes apart from luma's first, which follow on.
        assert_lands(&r, BLOCK, &[32..32 + (16 + 8) * 64]);

        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &coded_video_use(101, 2, None))
                .unwrap(),
            Ok(())
        );
        let into = copies_into(&r, mark, cache);
        complete_staged(&r);
        assert_eq!(into, 1, "the fill's copy");
    }

    /// The copies into `cache` since `mark`, from the platform's buffer copies.
    fn copies_into(r: &super::super::surface_pages::tests::Rig, mark: u64, cache: u64) -> usize {
        (copies(&r.p.call_log().since(mark)).iter())
            .filter(|&&(_, into)| into == cache)
            .count()
    }

    /// The id of [`cached_video`]'s block's cache.
    fn video_cache(r: &super::super::surface_pages::tests::Rig) -> u64 {
        use super::super::surface_pages::tests::BLOCK;
        Arg::obj(r.dec.caches().buffer(BLOCK).unwrap())
            .as_obj()
            .unwrap()
            .0
    }

    /// The `CB_COMPLETE` records a sink took: each one's buffer, status and GPU times.
    type Records = Arc<Mutex<Vec<RgfxCbComplete>>>;

    /// Each record's buffer, status and GPU times.
    fn posted(records: &Records) -> Vec<(u64, u32, u64, u64)> {
        (records.lock().iter())
            .map(|r| (r.cb_obj_id, r.status, r.gpu_start_ns, r.gpu_end_ns))
            .collect()
    }

    /// [`cached_video_whole`]'s rig with queue 9 too, its `CB_COMPLETE` records taken, and the
    /// seqnos of the ends told of buffers whose completions went at their decodes
    /// ([`super::super::AheadSinks::finished`]).
    fn video_posting() -> (
        super::super::surface_pages::tests::Rig,
        Arc<VideoSeen>,
        Records,
        Arc<Mutex<Vec<u64>>>,
    ) {
        let (mut r, seen) = cached_video_whole();
        let records = Records::default();
        let sink = Arc::clone(&records);
        (r.dec).set_completion_sink(Arc::new(move |record| sink.lock().push(record)));
        let ends = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&ends);
        (r.dec).set_finished_sink(Arc::new(move |seqno| sink.lock().push(seqno)));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 9,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(r.dec.decode(&r.device, queue.as_bytes()).unwrap(), Ok(()));
        (r, seen, records, ends)
    }

    /// `message`, a `COMMAND_BUFFER`, on queue `queue`.
    fn on_queue(mut message: Vec<u8>, queue: u64) -> Vec<u8> {
        let at = std::mem::offset_of!(RgfxCommandBuffer, queue_obj_id);
        message[at..at + 8].copy_from_slice(&queue.to_le_bytes());
        message
    }

    /// The `COMMAND_BUFFER` `cb_obj_id` at `seqno` on queue 9 of [`video_posting`]'s rig that
    /// reads its block and holds nothing else.
    fn reads_cached_video(cb_obj_id: u64, seqno: u64) -> Vec<u8> {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::{RGFX_OP_SURFACE_USE, RgfxOpSurfaceUse};

        let surface_use = RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen: 0,
            flags: 0,
            reserved_14: 0,
        };
        let ops = op(RGFX_OP_SURFACE_USE, surface_use.as_bytes());
        on_queue(command_buffer_message(cb_obj_id, seqno, &ops), 9)
    }

    /// Each `encodeSignalEvent:value:` and `encodeWaitForEvent:value:` since `mark`: whether it
    /// signals, its event's id and its value.
    fn event_calls(
        r: &super::super::surface_pages::tests::Rig,
        mark: u64,
    ) -> Vec<(bool, u64, u64)> {
        (r.p.call_log().since(mark).iter())
            .filter_map(|c| {
                let signals = if c.sel == "encodeSignalEvent:value:" {
                    true
                } else if c.sel == "encodeWaitForEvent:value:" {
                    false
                } else {
                    return None;
                };
                let event = c.args.first().and_then(Arg::as_obj).map_or(0, |o| o.0);
                Some((
                    signals,
                    event,
                    c.args.get(1).and_then(Arg::as_u64).unwrap_or(0),
                ))
            })
            .collect()
    }

    /// A command buffer of a decode alone into device caches posts its `CB_COMPLETE` as its
    /// session tells of the decode done, with no GPU times, ahead of its platform end, and posts
    /// no second record at that end. Everything else moves at the end: its context's drain, its
    /// place among its queue's buffers in flight, its decode's place among those kept by their
    /// blocks, and the notice of its end, which the host's presents waiting for it take
    /// ([`super::super::AheadSinks::finished`]).
    #[test]
    fn a_decode_alone_into_caches_completes_at_its_decode_and_ends_at_its_end() {
        use super::super::surface_pages::tests::BLOCK;

        let (r, seen, records, ends) = video_posting();
        let in_flight = |r: &super::super::surface_pages::tests::Rig| {
            let counts = r.dec.queue_counts(1).unwrap();
            counts.in_flight.load(Ordering::Acquire)
        };
        // Walked for context 0, whose drain then holds it.
        let mut walker = r.dec.sender(Some(0), r.dec.sinks.clone());
        assert_eq!(
            walker
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        walker.end_message();
        let drained = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let set = Arc::clone(&drained);
        drop(r.dec.drain_context(
            0,
            false,
            Box::new(move || set.store(true, Ordering::SeqCst)),
        ));
        assert!(posted(&records).is_empty(), "the decode is not done");
        let landed = Arc::clone(&seen.landings.lock()[0]);
        landed.decoded();
        assert_eq!(posted(&records), [(100, RGFX_CB_OK, 0, 0)]);
        assert!(ends.lock().is_empty());
        assert!(!drained.load(Ordering::SeqCst));
        assert_eq!(in_flight(&r), 1);
        assert!(r.dec.shared.completed_ahead.holds(BLOCK));
        assert_eq!(r.dec.shared.completed_ahead.posts(), 1);

        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(posted(&records).len(), 1, "no second record");
        assert_eq!(*ends.lock(), [1]);
        assert!(drained.load(Ordering::SeqCst));
        assert_eq!(in_flight(&r), 0);
        assert!(!r.dec.shared.completed_ahead.holds(BLOCK));
    }

    /// A decode's buffer says to the presents that the GPU's queue has its work only once it has
    /// finished, its picture being the host's video's; a buffer that reads one is said to be there
    /// as it goes.
    #[test]
    fn a_decode_s_buffer_goes_to_the_gpu_s_queue_for_no_present_before_its_end() {
        use super::super::super::present::QueueTaken;

        for decodes in [false, true] {
            let (mut r, _seen, _records, _ends) = video_posting();
            let marks = Arc::new(QueueTaken::new());
            marks.name();
            r.dec.sinks.taken = Some(Arc::clone(&marks));
            let message = writes_cached_video(100, 1, decodes);
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            assert_eq!(marks.has(1, 0), !decodes, "decodes: {decodes}");
            assert!(marks.has(1, 1));
        }
    }

    /// A decode eligible to post early can still lose its turn to the platform end.
    #[test]
    fn a_late_decode_notice_cannot_post_a_second_completion() {
        let (mut r, seen, records, ends) = video_posting();
        let message = writes_cached_video(100, 1, true);
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        let landed = Arc::clone(&seen.landings.lock()[0]);
        assert!(!landed.posted());
        r.p.world().complete_all(CompleteOn::Caller);
        let at_end = posted(&records);
        assert_eq!(at_end.len(), 1);
        assert_eq!((at_end[0].0, at_end[0].1), (100, RGFX_CB_OK));
        landed.decoded();
        assert_eq!(posted(&records), at_end);
        assert!(
            ends.lock().is_empty(),
            "no completion went ahead of its end"
        );
    }

    /// A decode told of as done once a later buffer of its queue is committed, its own
    /// `CB_SCHEDULED` posted before that, posts its `CB_COMPLETE` alone: the later buffer waits for
    /// an event, and its `CB_SUBMITTED` and `CB_SCHEDULED` go at its scheduling, not at the decode
    #[test]
    fn a_completion_at_a_decode_leaves_a_waiting_buffers_records_to_its_scheduling() {
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        let (mut r, seen, records, _) = video_posting();
        let event = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 50,
            initial_value: 0,
        };
        assert_eq!(r.dec.decode(&r.device, event.as_bytes()).unwrap(), Ok(()));
        let before = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&before);
        (r.dec).set_submitted_sink(Arc::new(move |m| sink.lock().push((SUB, m.cb_obj_id))));
        let sink = Arc::clone(&before);
        (r.dec).set_scheduled_sink(Arc::new(move |m| sink.lock().push((SCHED, m.cb_obj_id))));
        let decode = writes_cached_video(101, 1, true);
        assert_eq!(r.dec.decode(&r.device, &decode).unwrap(), Ok(()));
        assert_eq!(*before.lock(), [(SCHED, 101)], "as it is committed");
        r.p.world().hold_submissions();
        let mut waits = event_op(RGFX_OP_WAIT_EVENT, 50, 1);
        waits.extend(op(RGFX_OP_SUBMITTED, &[]));
        let waits = command_buffer_message(102, 2, &waits);
        assert_eq!(r.dec.decode(&r.device, &waits).unwrap(), Ok(()));

        let landed = Arc::clone(&seen.landings.lock()[0]);
        landed.decoded();
        assert_eq!(posted(&records), [(101, RGFX_CB_OK, 0, 0)]);
        assert_eq!(before.lock().len(), 1, "buffer 102 still waits");
        r.p.world().release_submissions();
        assert_eq!(before.lock()[1..], [(SUB, 102), (SCHED, 102)]);
        r.p.world().complete_all(CompleteOn::Caller);
    }

    /// A command buffer of a decode alone whose fill the platform refused at its begin, the CPU
    /// having written the surface since, fails: its completion waits for its platform end, which
    /// says so, where it was posted as a success at the decode before
    #[test]
    fn a_decode_whose_fill_is_refused_completes_at_its_end() {
        use reims_vgpu_vulkan::core::testkit::Step;

        let (mut r, seen, records, ends) = video_posting();
        let mark = r.p.call_log().mark();
        // The guest's own command buffer, then the fill's.
        r.p.script().after("commandBuffer", 1, Step::Nil);
        let message = writes_cached_video_at(100, 1, true, 1);
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        let failed = super::super::surface_cache::tests::failed(&r.p.call_log().since(mark));
        assert_eq!(failed, (1, 0), "its fill refused");
        let landed = Arc::clone(&seen.landings.lock()[0]);
        landed.decoded();
        assert!(posted(&records).is_empty(), "not at its decode");
        assert_eq!(r.dec.shared.completed_ahead.posts(), 0);
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(posted(&records).len(), 1, "at its end");
        assert!(ends.lock().is_empty(), "no end of one posted ahead");
    }

    /// A completion posted at a decode keeps its queue's order: behind a buffer of the queue
    /// committed before it whose record its platform end posts, and posted at the buffer's commit
    /// where its decode was done before it. (The buffer before it holds no op: one that used the
    /// decode's block would hold the decode's start, on the CPU, until its end.)
    #[test]
    fn a_completion_at_a_decode_goes_in_its_queues_order() {
        let (mut r, seen, records, ends) = video_posting();
        assert_eq!(
            r.dec
                .decode(&r.device, &command_buffer_message(100, 1, &[]))
                .unwrap(),
            Ok(())
        );
        let first = r.p.world().committed();
        seen.decoded_at_once.store(true, Ordering::Relaxed);
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(101, 2, true))
                .unwrap(),
            Ok(())
        );
        assert!(posted(&records).is_empty(), "behind buffer 100");
        assert_eq!(seen.landings.lock().len(), 1);
        for id in first {
            r.p.world()
                .complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller);
        }
        assert_eq!(
            (posted(&records).iter())
                .map(|&(cb, status, ..)| (cb, status))
                .collect::<Vec<_>>(),
            [(100, RGFX_CB_OK), (101, RGFX_CB_OK)]
        );
        assert_eq!(posted(&records)[1], (101, RGFX_CB_OK, 0, 0));
        assert!(ends.lock().is_empty(), "buffer 101's end is to come");
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(posted(&records).len(), 2);
        assert_eq!(*ends.lock(), [2]);
    }

    /// A buffer of another queue that uses a decode's output, begun after the decode's
    /// completion went at its decode, which the guest's slots then name no more, is held at its
    /// begin until the decode's picture's planes are said written, which its session tells by
    /// signalling the decode's value (here the test, as the host's landing does); a hold that
    /// stands is said in the log, with what it waits for, and again as it ends.
    /// It then waits on the GPU for the decode's buffer's end as for a buffer it named: for the
    /// value of the decode's queue's timeline the decode's buffer signals. Counted as a buffer
    /// held and as a begin held for a decode's planes; one begun after that end waits for nothing.
    #[test]
    fn a_reader_of_a_decode_completed_ahead_waits_on_the_gpu_for_its_end() {
        let (mut r, seen, records, _) = video_posting();
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        let signals: Vec<_> = (event_calls(&r, mark).into_iter())
            .filter(|&(signals, ..)| signals)
            .collect();
        Arc::clone(&seen.landings.lock()[0]).decoded();
        assert_eq!(posted(&records).len(), 1);
        let planes = seen.events.lock()[0].clone_ref();
        // Buffer 100's message ends, its commit noted, as its queue's thread notes it.
        r.dec.end_message();
        let message = reads_cached_video(200, 1);
        let mut reader = r.dec.sender(None, super::super::Sinks::default());
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let mut logged = Vec::new();
        let mark = r.p.call_log().mark();
        std::thread::scope(|scope| {
            let read = scope.spawn(|| reader.decode(&r.p.device(), &message).unwrap());
            let holds = || {
                (r.p.call_log().since(mark).iter())
                    .any(|c| c.obj == planes.id() && c.sel == "waitUntilSignaledValue:timeoutMS:")
            };
            let held = crate::graphics::tests::eventually(|| read.is_finished() || holds());
            assert!(
                held && !read.is_finished(),
                "the reader was begun before the decode's planes were said written"
            );
            // The fake's wait for an event ends each slice on the platform's own clock.
            let named = crate::graphics::tests::eventually(|| {
                r.p.virtual_clock()
                    .advance(Duration::from_millis(LANDING_WAIT_SLICE_MS));
                logged.extend(logs.take());
                (logged.iter()).any(|(_, _, line)| line.contains("is held at its begin"))
            });
            let held = !read.is_finished();
            planes.set_signaled_value(1);
            assert_eq!(read.join().unwrap(), Ok(()));
            assert!(named && held, "held past 2 s: {logged:?}");
        });
        let waits = |r: &super::super::surface_pages::tests::Rig, mark| {
            (event_calls(r, mark).into_iter())
                .filter(|&(signals, ..)| !signals)
                .collect::<Vec<_>>()
        };
        let waited = waits(&r, mark);
        assert_eq!(waited.len(), 1, "{waited:?}");
        let (_, event, value) = waited[0];
        assert!(
            signals.contains(&(true, event, value)),
            "the decode's buffer signals {event} to {value} at its end: {signals:?}"
        );
        let order = r.dec.shared.surface_order.lock().counts();
        assert_eq!(
            (
                order.held,
                order.landing_holds,
                order.landing_holds_for_planes
            ),
            (1, 1, 1)
        );
        logged.extend(logs.take());
        let what = "queue 0x9's buffer 1 is held at its begin for queue 0x1's buffer 1's decodes, \
                    whose sessions have not signalled 1";
        let said: Vec<_> = (logged.iter())
            .filter(|(level, _, line)| *level == log::Level::Info && line.contains(what))
            .map(|(_, _, line)| line)
            .collect();
        assert!(
            said.len() == 2
                && said[0].starts_with("a wait is open for ")
                && said[1].starts_with("a wait ended after "),
            "the hold past 2 s and its end are named: {logged:?}"
        );

        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &reads_cached_video(201, 2))
                .unwrap(),
            Ok(())
        );
        assert!(waits(&r, mark).is_empty(), "its end has come");
    }

    /// A video decode of another queue into a decode's output, begun after the decode's
    /// completion went at its decode, waits on the CPU for the decode's buffer's end before its
    /// session's work starts, as it would for a buffer it named.
    #[test]
    fn a_decode_after_a_decode_completed_ahead_waits_on_the_cpu_for_its_end() {
        let (mut r, seen, records, _) = video_posting();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        Arc::clone(&seen.landings.lock()[0]).decoded();
        assert_eq!(posted(&records).len(), 1);
        let message = on_queue(writes_cached_video(200, 1, true), 9);
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        let mark = r.p.call_log().mark();
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &message).unwrap());
            assert!(
                waits_on_the_cpu(&r.p, mark),
                "the decode waits on the CPU for buffer 100's end"
            );
            assert_eq!(
                seen.decodes.lock().len(),
                1,
                "it waits for buffer 100's end"
            );
            r.p.world().complete_all(CompleteOn::Caller);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(seen.decodes.lock().len(), 2);
    }

    /// A video encode whose source is a decode's output, begun after the decode's completion went at
    /// its decode, waits on the CPU for the decode's buffer's end before its session reads the
    /// source. The guest's video driver gives each session a queue of its own.
    #[test]
    fn an_encode_after_a_decode_completed_ahead_waits_on_the_cpu_for_its_end() {
        let (mut r, seen, records, _) = video_posting();
        with_encode_session(&mut r);
        let decode = writes_cached_video(100, 1, true);
        assert_eq!(r.dec.decode(&r.device, &decode).unwrap(), Ok(()));
        Arc::clone(&seen.landings.lock()[0]).decoded();
        assert_eq!(posted(&records).len(), 1);
        let message = on_queue(encodes_cached_video(200, 1, 0), 9);
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &message).unwrap());
            assert!(
                !encoded_within_patience(&seen, 0),
                "the session read the output before the picture landed"
            );
            r.p.world().complete_all(CompleteOn::Caller);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(*seen.encodes.lock(), [0]);
    }

    /// How long a test of a decode that waits for a buffer of its own queue gives its session to
    /// be handed the decode before the buffer has finished, in milliseconds: one handed it within
    /// that wrote the output under the buffer's work.
    const OWN_QUEUE_PATIENCE_MS: u64 = 500;

    /// Whether `seen` was handed more than `handed` decodes within [`OWN_QUEUE_PATIENCE_MS`].
    fn handed_within_patience(seen: &VideoSeen, handed: usize) -> bool {
        (0..OWN_QUEUE_PATIENCE_MS).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(1));
            seen.decodes.lock().len() > handed
        })
    }

    /// The `COMMAND_BUFFER` `cb_obj_id` at `seqno` on queue 1 of [`cached_video_whole`]'s rig
    /// that reads its output's luma plane, texture 7, into buffer 2 by a blit, naming the block
    /// it reads as the guest's driver names every surface a buffer uses.
    fn reads_cached_video_by_blit(cb_obj_id: u64, seqno: u64) -> Vec<u8> {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RgfxBlitOpCopyTextureToBuffer,
        };

        let surface_use = RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen: 0,
            flags: 0,
            reserved_14: 0,
        };
        let texels = RgfxBlitOpCopyTextureToBuffer {
            source_texture_obj_id: 7,
            destination_buffer_obj_id: 2,
            source_size_width: 64,
            source_size_height: 16,
            source_size_depth: 1,
            destination_bytes_per_row: 64,
            destination_bytes_per_image: 64 * 16,
            ..RgfxBlitOpCopyTextureToBuffer::default()
        };
        let mut ops = op(RGFX_OP_SURFACE_USE, surface_use.as_bytes());
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        ops.extend(op(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, texels.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        command_buffer_message(cb_obj_id, seqno, &ops)
    }

    /// A video decode into an output that an earlier buffer of its own queue reads, committed and
    /// not finished, starts once that buffer has finished: the decode's session writes the output
    /// off the queue, as the host walks the decode's buffer, so the queue's order of its buffers'
    /// GPU work does not hold it, and the host waits on the CPU first, as a Mac's queue runs its
    /// buffers' work on a surface in their order. Without the wait the session writes the next
    /// picture under the read, which reads it or a mix of the two (the video lane's hand-over
    /// table, row 15; the first seeded hand-over of its harness).
    #[test]
    fn a_decode_after_a_read_of_its_output_on_its_own_queue_waits_for_the_read() {
        let (mut r, seen) = cached_video_whole();
        // Queue 1's first picture, landed, its buffer finished.
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        seen.events.lock()[0].set_signaled_value(1);
        r.p.world().complete_all(CompleteOn::Caller);
        // Queue 1's buffer at seqno 2 reads it: committed, not finished.
        assert_eq!(
            r.dec
                .decode(&r.device, &reads_cached_video_by_blit(200, 2))
                .unwrap(),
            Ok(())
        );
        // Queue 1's next decode, into the same output.
        let message = writes_cached_video(101, 3, true);
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &message).unwrap());
            assert!(
                !handed_within_patience(&seen, 1),
                "the session was handed the decode while buffer 200 of its own queue still reads \
                 its output"
            );
            r.p.world().complete_all(CompleteOn::Caller);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(seen.decodes.lock().len(), 2);
    }

    /// A video decode into an output whose last picture a lock's download still copies into the
    /// pages starts once that copy has landed: the decode's session writes the cache off the
    /// queues, where the command buffer's wait for the copy on the GPU does not hold it. Without
    /// the wait the process that locked the surface reads the next picture, or a mix of the two.
    #[test]
    fn a_decode_waits_for_the_download_of_its_output_still_in_flight() {
        use super::super::surface_pages::tests::BLOCK;

        let (mut r, seen) = cached_video_whole();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        seen.events.lock()[0].set_signaled_value(1);
        complete_staged(&r);
        // A lock's download of that picture: committed, not finished.
        let landed = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&landed);
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            super::super::no_raise(),
        );
        r.dec.end_message();
        assert!(!landed.load(Ordering::SeqCst), "the copy is in flight");
        let message = writes_cached_video(101, 2, true);
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &message).unwrap());
            assert!(
                !handed_within_patience(&seen, 1),
                "the session was handed the decode while the download still reads its output"
            );
            complete_staged(&r);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert!(landed.load(Ordering::SeqCst), "the lock was answered first");
        assert_eq!(seen.decodes.lock().len(), 2);
    }

    /// The ends a decode waits for on the CPU are kept one a queue a cache, its latest buffer's
    /// ([`super::super::surface_cache::SurfaceCache::ended`]): three reads of a decode's output on
    /// its own queue, committed and not finished, leave one mark, past the one a queue it holds,
    /// and the next decode into the output waits through the first two reads' ends for the
    /// third's, which the queue's end event reaches after theirs. Counted, with no queue but its
    /// own.
    #[test]
    fn a_queue_keeps_one_end_mark_a_cache_and_a_decode_waits_for_its_latest() {
        use super::super::surface_pages::tests::BLOCK;

        let (mut r, seen) = cached_video_whole();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        seen.events.lock()[0].set_signaled_value(1);
        r.p.world().complete_all(CompleteOn::Caller);
        // Three reads on queue 1, each its command buffer, committed and not finished.
        let mut reads = Vec::new();
        for (cb, seqno) in [(200, 2), (201, 3), (202, 4)] {
            let before = r.p.world().committed();
            assert_eq!(
                r.dec
                    .decode(&r.device, &reads_cached_video_by_blit(cb, seqno))
                    .unwrap(),
                Ok(())
            );
            let made: Vec<ObjId> = (r.p.world().committed().into_iter())
                .filter(|id| !before.contains(id))
                .collect();
            assert_eq!(made.len(), 1, "read {cb}'s command buffer alone");
            reads.push(made[0]);
        }
        let marks = r.dec.caches().end_marks(BLOCK);
        assert_eq!(marks.len(), 1, "one mark a queue: {marks:?}");
        assert_eq!(marks[0].1.writes, 0, "no writer among them");
        let message = writes_cached_video(101, 5, true);
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &message).unwrap());
            for &read in &reads[..2] {
                let world = r.p.world();
                assert!(world.complete(
                    read,
                    CommandBufferStatus::COMPLETED,
                    None,
                    CompleteOn::Caller
                ));
            }
            assert!(
                !handed_within_patience(&seen, 1),
                "the session was handed the decode while read 202 still reads its output"
            );
            r.p.world().complete_all(CompleteOn::Caller);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(seen.decodes.lock().len(), 2);
        let counts = r.dec.caches().counts();
        assert_eq!(counts.user_waits, 1);
        assert_eq!(counts.user_waits_other_queues, 0);
        assert!(
            r.dec.caches().end_marks(BLOCK).is_empty(),
            "every mark reached"
        );
    }

    /// A decode waits on the CPU for a read of its output on another queue too, committed and
    /// not finished, which the guest's order did not name to the host: counted as another
    /// queue's use in flight.
    #[test]
    fn a_decode_waits_for_a_read_of_its_output_on_another_queue_it_does_not_name() {
        let (mut r, seen, _, _) = video_posting();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        seen.events.lock()[0].set_signaled_value(1);
        r.p.world().complete_all(CompleteOn::Caller);
        let read = on_queue(reads_cached_video_by_blit(200, 1), 9);
        assert_eq!(r.dec.decode(&r.device, &read).unwrap(), Ok(()));
        let message = writes_cached_video(101, 2, true);
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &message).unwrap());
            assert!(
                !handed_within_patience(&seen, 1),
                "the session was handed the decode while queue 9's buffer 200 still reads its \
                 output"
            );
            r.p.world().complete_all(CompleteOn::Caller);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(seen.decodes.lock().len(), 2);
        let counts = r.dec.caches().counts();
        assert_eq!(counts.user_waits, 1);
        assert_eq!(counts.user_waits_other_queues, 1);
    }

    /// A session that has the landing wait is handed a decode at once while two queues still read
    /// its output, with what they do left to it: over once both reads ended, whatever else runs,
    /// and nothing where the output is free. A reset of the device ends the wait for them.
    #[test]
    fn a_session_whose_landing_waits_is_handed_a_decode_with_its_output_s_uses() {
        let (mut r, seen, _, _) = video_posting();
        seen.after_uses.store(true, Ordering::Relaxed);
        let first = writes_cached_video(100, 1, true);
        assert_eq!(r.dec.decode(&r.device, &first).unwrap(), Ok(()));
        assert!(seen.uses.lock()[0].is_none(), "nothing uses it yet");
        seen.events.lock()[0].set_signaled_value(1);
        r.p.world().complete_all(CompleteOn::Caller);
        let read = |r: &mut super::super::surface_pages::tests::Rig, message: Vec<u8>| {
            let before = r.p.world().committed();
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            let made: Vec<ObjId> = (r.p.world().committed().into_iter())
                .filter(|id| !before.contains(id))
                .collect();
            assert_eq!(made.len(), 1, "the read's command buffer alone");
            made[0]
        };
        let own = read(&mut r, reads_cached_video_by_blit(200, 2));
        let other = read(&mut r, on_queue(reads_cached_video_by_blit(201, 1), 9));
        let next = writes_cached_video(101, 3, true);
        assert_eq!(r.dec.decode(&r.device, &next).unwrap(), Ok(()));
        assert_eq!(seen.decodes.lock().len(), 2, "handed over at once");
        assert_eq!(r.dec.caches().counts().user_waits, 0, "no wait on the CPU");
        let uses = seen.uses.lock()[1].clone().expect("two reads of it");
        // A read asked after the decode is no use the decode comes after. It begins once the
        // picture is said landed, so it is here, before the uses this test holds the wait for.
        seen.events.lock()[0].set_signaled_value(2);
        let _later = read(&mut r, on_queue(reads_cached_video_by_blit(202, 2), 9));
        for done in [own, other] {
            assert!(!uses.ended());
            assert!(r.p.world().complete(
                done,
                CommandBufferStatus::COMPLETED,
                None,
                CompleteOn::Caller
            ));
        }
        assert!(uses.ended() && uses.wait());

        let held = writes_cached_video(102, 4, true);
        assert_eq!(r.dec.decode(&r.device, &held).unwrap(), Ok(()));
        let uses = seen.uses.lock()[2].clone().expect("the later read");
        assert!(!uses.ended());
        r.dec.shared.commit_cancel.begin();
        assert!(!uses.wait(), "a reset ends the wait");
        r.dec.shared.commit_cancel.end();
    }

    /// The `COMMAND_BUFFER` `cb_obj_id` at `seqno` on queue 1 of [`cached_video_whole`]'s rig
    /// that encodes frame `frame` of its output's planes, textures 7 and 8, on session 41, an
    /// H.264 encode session [`with_encode_session`] makes, its access unit and result into
    /// buffer 2.
    fn encodes_cached_video(cb_obj_id: u64, seqno: u64, frame: u64) -> Vec<u8> {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::video::{RGFX_OP_VIDEO_ENCODE_H264, RgfxVideoOpEncode};

        let surface_use = RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen: 0,
            flags: 0,
            reserved_14: 0,
        };
        let encode = RgfxVideoOpEncode {
            source_luma_texture_obj_id: 7,
            source_chroma_texture_obj_id: 8,
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 0,
            bitstream_capacity: 1024,
            result_buffer_obj_id: 2,
            result_offset: 2048,
            frame_index: frame,
            ..RgfxVideoOpEncode::default()
        };
        let pass = RgfxOpVideoPass { session_obj_id: 41 };
        let mut ops = op(RGFX_OP_SURFACE_USE, surface_use.as_bytes());
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes()));
        ops.extend(op(RGFX_OP_VIDEO_ENCODE_H264, encode.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        command_buffer_message(cb_obj_id, seqno, &ops)
    }

    /// Makes session 41, an H.264 encode session, on `r`, [`cached_video_whole`]'s rig.
    fn with_encode_session(r: &mut super::super::surface_pages::tests::Rig) {
        let session = RgfxVideoSessionCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
                0,
            ),
            obj_id: 41,
            codec: RGFX_VIDEO_CODEC_H264,
            direction: reims_vgpu_graphics::wire::RGFX_VIDEO_ENCODE,
        };
        assert_eq!(r.dec.decode(&r.device, session.as_bytes()).unwrap(), Ok(()));
    }

    /// Whether `seen` was handed more than `handed` encodes within [`OWN_QUEUE_PATIENCE_MS`].
    fn encoded_within_patience(seen: &VideoSeen, handed: usize) -> bool {
        (0..OWN_QUEUE_PATIENCE_MS).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(1));
            seen.encodes.lock().len() > handed
        })
    }

    /// An encode only reads its source, so it waits on the CPU for the writers of the source's
    /// cache committed before it on its own queue, and for none of its readers: a read of the
    /// source committed and not finished holds no encode, and a write does until it ends.
    #[test]
    fn an_encode_waits_for_the_writers_of_its_source_and_not_its_readers() {
        let (mut r, seen) = cached_video_whole();
        with_encode_session(&mut r);
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, false))
                .unwrap(),
            Ok(())
        );
        complete_staged(&r);
        // A read of the source, committed and not finished: the encode is handed at once.
        assert_eq!(
            r.dec
                .decode(&r.device, &reads_cached_video_by_blit(200, 2))
                .unwrap(),
            Ok(())
        );
        let first = encodes_cached_video(300, 3, 0);
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &first).unwrap());
            assert!(
                encoded_within_patience(&seen, 0),
                "the encode waited for buffer 200, which only reads its source"
            );
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        // A write of the source, committed and not finished: the next encode waits for it.
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(101, 4, false))
                .unwrap(),
            Ok(())
        );
        let second = encodes_cached_video(301, 5, 1);
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &second).unwrap());
            assert!(
                !encoded_within_patience(&seen, 1),
                "the session was handed the encode while buffer 101 still writes its source"
            );
            complete_staged(&r);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(*seen.encodes.lock(), [0, 1]);
        assert_eq!(r.dec.caches().counts().user_waits, 1);
    }

    /// An encode only reads its source, as a lock's download of it does, so it does not wait for
    /// one still in flight.
    #[test]
    fn an_encode_waits_for_no_download_of_its_source() {
        use super::super::surface_pages::tests::BLOCK;

        let (mut r, seen) = cached_video_whole();
        with_encode_session(&mut r);
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, false))
                .unwrap(),
            Ok(())
        );
        r.p.world().complete_all(CompleteOn::Caller);
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            super::super::no_raise(),
        );
        r.dec.end_message();
        let encode = encodes_cached_video(300, 2, 0);
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&r.p.device(), &encode).unwrap());
            assert!(
                encoded_within_patience(&seen, 0),
                "the encode waited for a copy that only reads its source"
            );
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert!(!done.load(Ordering::SeqCst), "the copy is still in flight");
        r.p.world().complete_all(CompleteOn::Caller);
    }

    /// A copy of a decode's output into its pages, asked after the decode's completion went at its
    /// decode, a lock's download and a release alike, is committed only once the picture's planes
    /// are said written, and copies once the decode's buffer has ended. Committed before, it would
    /// copy the picture the planes held before, where the platform keeps the planes in images of
    /// their own beside the memory the host's video writes, and the guest's CPU would read that
    /// one. A download is not tried meanwhile. Counted.
    #[test]
    fn a_copy_out_after_a_decode_completed_ahead_copies_after_its_end() {
        use super::super::surface_pages::tests::BLOCK;

        type Answered = Arc<std::sync::atomic::AtomicBool>;
        let told = |done: &Answered| -> Box<dyn FnOnce() + Send> {
            let done = Arc::clone(done);
            Box::new(move || done.store(true, Ordering::SeqCst))
        };
        for release in [false, true] {
            let (mut r, seen, records, _) = video_posting();
            let mark = r.p.call_log().mark();
            assert_eq!(
                r.dec
                    .decode(&r.device, &writes_cached_video(100, 1, true))
                    .unwrap(),
                Ok(())
            );
            let signals: Vec<_> = (event_calls(&r, mark).into_iter())
                .filter(|&(signals, ..)| signals)
                .collect();
            Arc::clone(&seen.landings.lock()[0]).decoded();
            assert_eq!(posted(&records).len(), 1);
            let planes = seen.events.lock()[0].clone_ref();
            let mark = r.p.call_log().mark();
            let done = Answered::default();
            let tried = (r.dec).try_surface_download(
                &r.device,
                BLOCK,
                told(&done),
                super::super::no_raise(),
            );
            assert!(!tried, "tried before the planes are said written");
            let called = |sel: &str| {
                (r.p.call_log().since(mark).iter())
                    .position(|c| c.sel == sel && (sel == "commit" || c.obj == planes.id()))
            };
            let asker = r.dec.sender(None, super::super::Sinks::default());
            let device = r.p.device();
            let answer = told(&done);
            std::thread::scope(|scope| {
                let asking = scope.spawn(move || {
                    let raised = super::super::no_raise();
                    if release {
                        asker.block_released(&device, BLOCK, 0, || {}, answer, raised);
                    } else {
                        asker.surface_download(&device, BLOCK, answer, raised);
                    }
                });
                let held = crate::graphics::tests::eventually(|| {
                    asking.is_finished() || called("waitUntilSignaledValue:timeoutMS:").is_some()
                });
                assert!(
                    held && !asking.is_finished() && called("commit").is_none(),
                    "copied before the planes are said written, a release: {release}"
                );
                planes.set_signaled_value(1);
                asking.join().unwrap();
            });
            let copied = crate::graphics::tests::eventually(|| called("commit").is_some());
            assert!(copied && called("commit") > called("setSignaledValue:"));
            let waits = event_calls(&r, mark);
            assert!(
                (waits.iter())
                    .any(|&(s, event, value)| !s && signals.contains(&(true, event, value))),
                "the copy waits for the decode's buffer's end: {waits:?} {signals:?}"
            );
            assert!(!done.load(Ordering::SeqCst));
            complete_staged(&r);
            assert!(done.load(Ordering::SeqCst));
            let order = r.dec.shared.surface_order.lock().counts();
            assert_eq!((order.copy_holds, order.landing_holds), (1, 0));
        }
    }

    /// A present of a decode's output asked after the decode's completion went at its decode,
    /// whose writers the guest's slots no longer name, waits for the decode's buffer as for a
    /// writer named: until its end. Counted. (The rig's guest names no writers at all.)
    #[test]
    fn a_present_after_a_decode_completed_ahead_waits_for_its_end() {
        let (mut r, seen, records, _) = video_posting();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        let writers = |r: &super::super::surface_pages::tests::Rig| {
            (r.dec.surface_present(0x99).unwrap().writers.iter())
                .map(|w| (w.queue_obj_id, w.seqno))
                .collect::<Vec<_>>()
        };
        Arc::clone(&seen.landings.lock()[0]).decoded();
        assert_eq!(posted(&records).len(), 1);
        assert_eq!(writers(&r), [(1, 1)]);
        assert_eq!(r.dec.shared.completed_ahead.presents_held(), 1);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(writers(&r).is_empty());
    }

    /// Two pictures of one output, the second told of at its decode while the first's copy still
    /// waits, as a player hands an output it dropped to its decoder again: a reader committed after
    /// is begun once the second's planes are said written, not the first's, and comes after the end
    /// of the second's buffer on the GPU; a present names that buffer.
    #[test]
    fn a_reader_of_an_output_decoded_into_twice_ahead_waits_for_the_later_picture() {
        let (mut r, seen, records, _) = video_posting();
        seen.after_uses.store(true, Ordering::Relaxed);
        let first = writes_cached_video(100, 1, true);
        assert_eq!(r.dec.decode(&r.device, &first).unwrap(), Ok(()));
        let mark = r.p.call_log().mark();
        let second = writes_cached_video(101, 2, true);
        assert_eq!(r.dec.decode(&r.device, &second).unwrap(), Ok(()));
        assert_eq!(
            seen.decodes.lock().len(),
            2,
            "no decode waits for the other"
        );
        let signals: Vec<_> = (event_calls(&r, mark).into_iter())
            .filter(|&(signals, ..)| signals)
            .collect();
        for landed in seen
            .landings
            .lock()
            .iter()
            .map(Arc::clone)
            .collect::<Vec<_>>()
        {
            landed.decoded();
        }
        assert_eq!(
            posted(&records).len(),
            2,
            "both told of ahead of their ends"
        );
        let writers: Vec<_> = (r.dec.surface_present(0x99).unwrap().writers.iter())
            .map(|w| (w.queue_obj_id, w.seqno))
            .collect();
        assert_eq!(writers, [(1, 2)], "a present waits for the later one");

        let planes = seen.events.lock()[0].clone_ref();
        r.dec.end_message();
        let message = reads_cached_video(200, 1);
        let mut reader = r.dec.sender(None, super::super::Sinks::default());
        let mark = r.p.call_log().mark();
        std::thread::scope(|scope| {
            let read = scope.spawn(|| reader.decode(&r.p.device(), &message).unwrap());
            let holds = || {
                (r.p.call_log().since(mark).iter())
                    .any(|c| c.obj == planes.id() && c.sel == "waitUntilSignaledValue:timeoutMS:")
            };
            let held = crate::graphics::tests::eventually(|| read.is_finished() || holds());
            assert!(held && !read.is_finished());
            planes.set_signaled_value(1);
            std::thread::sleep(Duration::from_millis(50));
            assert!(!read.is_finished(), "begun at the first picture's landing");
            planes.set_signaled_value(2);
            assert_eq!(read.join().unwrap(), Ok(()));
        });
        let waits: Vec<_> = (event_calls(&r, mark).into_iter())
            .filter(|&(signals, ..)| !signals)
            .collect();
        assert!(
            (waits.iter()).any(|&(_, event, value)| signals.contains(&(true, event, value))),
            "the reader waits for the second's end: {waits:?}, its signals {signals:?}"
        );
    }

    /// A blit of another queue that copies from a decode's output, its luma texture's texels and
    /// its buffer's bytes, begun after the decode's completion went at its decode, waits on the
    /// GPU, ahead of its copies, for the value the decode's buffer signals at its end; and the
    /// decode's buffer signals it only behind its wait for its session's event to reach the
    /// decode's value, which the session signals once the picture has landed, its copy or its draw
    /// done (`super::super::super::video_host`'s tests,
    /// `a_picture_landed_behind_its_decode_done_is_posted_then_and_signalled_once_landed`). The
    /// guest names the output's block with the copies, as its driver names every surface a buffer
    /// uses.
    #[test]
    fn a_blit_from_a_decode_completed_ahead_copies_after_its_end() {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER,
            RgfxBlitOpCopyBufferToBuffer, RgfxBlitOpCopyTextureToBuffer,
        };
        use reims_vgpu_graphics::ops::{RGFX_OP_SURFACE_USE, RgfxOpSurfaceUse};

        let (mut r, seen, records, _) = video_posting();
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        let decoding = event_calls(&r, mark);
        let session = (decoding.iter())
            .position(|&(signals, _, value)| !signals && value == 1)
            .expect("the decode's buffer waits for its session's value");
        let signals: Vec<_> = (decoding.iter().enumerate())
            .filter(|&(_, &(signals, ..))| signals)
            .map(|(at, &call)| (at, call))
            .collect();
        assert!(
            !signals.is_empty() && signals.iter().all(|&(at, _)| at > session),
            "its end's signals come behind its session's wait: {decoding:?}"
        );
        Arc::clone(&seen.landings.lock()[0]).decoded();
        assert_eq!(posted(&records).len(), 1);
        // Its picture's planes said written, as the host's landing signals them: the blit's
        // begin, held until then, goes on.
        seen.events.lock()[0].set_signaled_value(1);

        let surface_use = RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen: 0,
            flags: 0,
            reserved_14: 0,
        };
        let texels = RgfxBlitOpCopyTextureToBuffer {
            source_texture_obj_id: 7,
            destination_buffer_obj_id: 2,
            source_size_width: 64,
            source_size_height: 16,
            source_size_depth: 1,
            destination_bytes_per_row: 64,
            destination_bytes_per_image: 64 * 16,
            ..RgfxBlitOpCopyTextureToBuffer::default()
        };
        let bytes = RgfxBlitOpCopyBufferToBuffer {
            source_buffer_obj_id: 6,
            destination_buffer_obj_id: 2,
            source_offset: 32,
            destination_offset: 2048,
            size: 64 * 16,
        };
        let mut ops = op(RGFX_OP_SURFACE_USE, surface_use.as_bytes());
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        ops.extend(op(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, texels.as_bytes()));
        ops.extend(op(RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, bytes.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let blit = on_queue(command_buffer_message(200, 1, &ops), 9);
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &blit).unwrap(), Ok(()));
        let calls = r.p.call_log().since(mark);
        let id = |a: Option<&Arg>| a.and_then(Arg::as_obj).map_or(0, |o| o.0);
        let wait = (calls.iter())
            .position(|c| {
                c.sel == "encodeWaitForEvent:value:"
                    && signals.iter().any(|&(_, (_, event, value))| {
                        id(c.args.first()) == event && c.args.get(1) == Some(&Arg::U64(value))
                    })
            })
            .expect("the blit waits for the decode's buffer's end");
        let Some(ObjHandle::Buffer(into)) = r.dec.object(2) else {
            panic!("no buffer 2");
        };
        let into = Arg::obj(into);
        let copies: Vec<_> = (calls.iter().enumerate())
            .filter(|(_, c)| c.sel.starts_with("copyFrom") && c.args.contains(&into))
            .map(|(at, c)| (at, c.sel.split(':').next().unwrap_or_default()))
            .collect();
        assert!(
            (copies.iter()).any(|&(_, sel)| sel == "copyFromTexture")
                && (copies.iter()).any(|&(_, sel)| sel == "copyFromBuffer"),
            "{copies:?}"
        );
        assert!(
            copies.iter().all(|&(at, _)| at > wait),
            "a copy ahead of its wait: {copies:?}, the wait at {wait}"
        );
        assert_eq!(r.dec.shared.surface_order.lock().counts().held, 1);
    }

    /// A decoder's new output, a command buffer of a decode alone whose textures are the whole of
    /// the surface's two planes, takes no fill of its cache: the cache made as zeros, the decode
    /// waits for those, its picture lands over them, and nothing is copied in from the pages. The
    /// lock's download that follows copies the planes' rows alone into the pages, the bytes 32 to
    /// 1568, so every other byte of the pages, the surface's header among them, stays as the
    /// guest's CPU wrote it
    #[test]
    #[allow(clippy::single_range_in_vec_init)] // lists of one range
    fn a_decoders_new_output_takes_no_fill_and_copies_out_its_planes_alone() {
        use super::super::surface_pages::tests::BLOCK;

        let (mut r, seen) = cached_video_whole();
        let cache = video_cache(&r);
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        assert_eq!(*seen.cached.lock(), [[true, true]], "into the cache");
        let into = copies_into(&r, mark, cache);
        assert_eq!(into, 0, "no fill");
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.made_fills, counts.decode_firsts),
            (0, 0, 1)
        );
        complete_staged(&r);
        assert_lands(&r, BLOCK, &[32..32 + 1536]);
    }

    /// A decoder's new output deferred carrying a page its process wrote without a lock, a
    /// command buffer of a decode alone whose textures are the whole of the surface's two planes,
    /// takes no fill of its cache either: the carried page's first fill is taken as met, as a new
    /// cache's is, nothing copied in, and the cache holds the use's generation, so a later use of
    /// it fills nothing
    #[test]
    fn a_decode_takes_a_carried_fill_as_met() {
        let (mut r, seen) = video_whole(true);
        let cache = video_cache(&r);
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        assert_eq!(*seen.cached.lock(), [[true, true]], "into the cache");
        let into = copies_into(&r, mark, cache);
        assert_eq!(into, 0, "no fill");
        let counts = r.dec.caches().counts();
        assert_eq!(
            (
                counts.carried,
                counts.fills,
                counts.made_fills,
                counts.decode_firsts
            ),
            (1, 0, 0, 1)
        );
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(101, 2, false))
                .unwrap(),
            Ok(())
        );
        let into = copies_into(&r, mark, cache);
        assert_eq!(into, 0, "generation 0 held");
    }

    /// A decoder's new output whose picture fails to land holds the cache's zeros where the
    /// picture did not write, and no byte of the pages or of any other memory: its cache is the
    /// platform's new buffer, zeros as made, which the host fills no further, and nothing was
    /// copied into it. The command buffer completes failed, and the lock's download copies the
    /// planes' rows alone
    #[test]
    #[allow(clippy::single_range_in_vec_init)] // lists of one range
    fn a_failed_landing_into_a_new_output_leaves_zeros_and_no_host_bytes() {
        use super::super::surface_pages::tests::BLOCK;

        let (mut r, seen) = cached_video_whole();
        let cache = video_cache(&r);
        // No fill of the cache from the rig's start: its zeros are the platform's.
        let fills = (r.p.call_log().calls().iter())
            .filter(|c| c.sel == "fillBuffer:range:value:")
            .filter(|c| c.args[0].as_obj().map(|o| o.0) == Some(cache))
            .count();
        assert_eq!(fills, 0, "the platform's zeros alone");
        seen.unlanded.store(true, Ordering::Relaxed);
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        complete_staged(&r);
        assert_lands(&r, BLOCK, &[32..32 + 1536]);
        let into = copies_into(&r, mark, cache);
        assert_eq!(into, 0, "nothing copied into the cache");
    }

    /// A decode into a new output that answers no picture (one the stream's random access skips)
    /// makes the cache's first fill before anything reads it: in the finish of its command
    /// buffer, which still uses the cache, so a use after it waits for the fill
    #[test]
    fn a_skipped_picture_fills_its_new_output() {
        let (mut r, seen) = cached_video_whole();
        let cache = video_cache(&r);
        seen.skipped.store(true, Ordering::Relaxed);
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, true))
                .unwrap(),
            Ok(())
        );
        let into = copies_into(&r, mark, cache);
        assert_eq!(into, 1, "the first fill");
        let counts = r.dec.caches().counts();
        assert_eq!(
            (
                counts.made_fills,
                counts.decode_firsts,
                counts.fills_deferred
            ),
            (1, 1, 1)
        );
        // A later decode's picture lands over the fill: nothing more is copied in.
        seen.skipped.store(false, Ordering::Relaxed);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(101, 2, true))
                .unwrap(),
            Ok(())
        );
        assert_eq!(copies_into(&r, mark, cache), 0);
    }

    /// A video output whose surface's block has a device cache is handed to the session as in
    /// the cache, which each buffer over the block is, once the cache's fill is done.
    #[test]
    fn a_video_output_in_a_cached_block_is_in_its_cache() {
        let (mut r, seen) = cached_video();
        // The first use fills the cache; the decode's buffer, of the same generation, fills
        // nothing, and its decode finds the fill done.
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, false))
                .unwrap(),
            Ok(())
        );
        complete_staged(&r);
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(101, 2, true))
                .unwrap(),
            Ok(())
        );
        assert_eq!(*seen.cached.lock(), [[true, true]]);
        assert_eq!(r.dec.caches().counts().fills, 1);
    }

    /// A decode whose output's device cache is still being filled waits for the fill as long as
    /// it takes, as a Mac's video work waits for its GPU's earlier work on its surface: held past
    /// 2 s, the wait is named in the log and goes on, and once the fill is done the picture lands
    /// in the cache and the command buffer is taken
    #[test]
    fn a_decode_waits_for_its_outputs_fill_however_long_it_takes() {
        let (mut r, seen) = cached_video();
        // The first use fills the cache, and the fill is held.
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, false))
                .unwrap(),
            Ok(())
        );
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let message = writes_cached_video(101, 2, true);
        let p = Arc::clone(&r.p);
        let decoders = r.dec.decoders();
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&p.device(), &message).unwrap());
            // The wait looks, and looks again: so the look after the first one seen began after
            // the platform's clock moved on, and went on.
            let looked_twice = |what: &str| {
                let looks = decoders.cache_wait_looks();
                assert!(
                    crate::graphics::tests::eventually(|| decoders.cache_wait_looks() > looks + 1),
                    "{what}: the wait goes on"
                );
            };
            looked_twice("the decode waits for the fill");
            let named = |lines: &[reims_vgpu_vulkan::core::testkit::logs::Line]| {
                (lines.iter()).any(|(level, _, line)| {
                    *level == log::Level::Info
                        && line.starts_with("a wait is open for ")
                        && line.contains("work on its surface's device cache at")
                })
            };
            let mut lines = Vec::new();
            let said = crate::graphics::tests::eventually(|| {
                lines.extend(logs.take());
                named(&lines)
            });
            assert!(said, "the wait is named: {lines:?}");
            p.virtual_clock()
                .advance(std::time::Duration::from_secs(60));
            looked_twice("a minute on");
            assert!(
                !walk.is_finished() && seen.decodes.lock().is_empty(),
                "the decode waits for the fill"
            );
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(*seen.cached.lock(), [[true, true]], "into the cache");
    }

    /// A reset of the device ends a decode's wait for its output's fill, as it ends every wait
    /// of the decoder's, so none holds the reset up: the op faults its command buffer, and the
    /// session is handed nothing
    #[test]
    fn a_reset_ends_a_decodes_wait_for_its_outputs_fill() {
        let (mut r, seen) = cached_video();
        assert_eq!(
            r.dec
                .decode(&r.device, &writes_cached_video(100, 1, false))
                .unwrap(),
            Ok(())
        );
        let message = writes_cached_video(101, 2, true);
        let p = Arc::clone(&r.p);
        let decoders = r.dec.decoders();
        let mut walker = r.dec.sender(None, super::super::Sinks::default());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&p.device(), &message));
            let looks = decoders.cache_wait_looks();
            assert!(
                crate::graphics::tests::eventually(|| decoders.cache_wait_looks() > looks + 1),
                "the decode waits for the fill"
            );
            assert!(!walk.is_finished(), "the decode waits for the fill");
            decoders.resetting();
            assert!(walk.join().unwrap().is_err(), "the op faults");
        });
        decoders.reset_done();
        assert!(seen.decodes.lock().is_empty());
        p.world().complete_all(CompleteOn::Caller);
    }

    /// [`cached_video`]'s rig with command queue 3 made too, and queue 1's first buffer, which
    /// fills the cache at the CPU's generation 0, committed and done; then queue 1's decode into
    /// the block at that generation, which asks no fill, begun, and queue 3's reader of the block
    /// at the CPU's generation 1 begun after it, whose fill is asked behind the decode, which
    /// uses the cache: the rig, the decoders that began them, their messages and the begun
    /// buffers, the decode's first.
    #[allow(clippy::type_complexity)]
    fn reader_behind_decode() -> (
        super::super::surface_pages::tests::Rig,
        Arc<VideoSeen>,
        [GraphicsDecoder<FakePlatform>; 2],
        [Vec<u8>; 2],
        [Begun<FakePlatform>; 2],
    ) {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::{RGFX_OP_SURFACE_USE, RgfxOpSurfaceUse};

        let (mut r, seen) = cached_video();
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 3,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(r.dec.decode(&r.device, queue.as_bytes()).unwrap(), Ok(()));
        let device = r.p.device();
        let mut first = r.dec.sender(None, super::super::Sinks::default());
        let mut second = r.dec.sender(None, super::super::Sinks::default());
        let message = writes_cached_video(100, 1, false);
        let begun = first
            .begin_taken(&device, &message, Some(1), false)
            .unwrap();
        let done = first.finish_command_buffer(&device, &message, begun.unwrap());
        assert_eq!(done.unwrap(), Ok(()));
        first.end_message();
        r.p.world().complete_all(CompleteOn::Caller);
        let decoding = writes_cached_video(101, 2, true);
        let decode = (first
            .begin_taken(&device, &decoding, Some(1), false)
            .unwrap())
        .expect("the decode is begun");
        let surface_use = RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen: 1,
            flags: 0,
            reserved_14: 0,
        };
        let mut reader =
            command_buffer_message(300, 1, &op(RGFX_OP_SURFACE_USE, surface_use.as_bytes()));
        let (mut m, _) = RgfxCommandBuffer::read_from_prefix(&reader).unwrap();
        m.queue_obj_id = 3;
        reader[..size_of::<RgfxCommandBuffer>()].copy_from_slice(m.as_bytes());
        let read = (second
            .begin_taken(&device, &reader, Some(3), false)
            .unwrap())
        .expect("the reader is begun");
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.fills_deferred),
            (1, 1),
            "the reader's fill is asked behind the decode"
        );
        (r, seen, [first, second], [decoding, reader], [decode, read])
    }

    /// A decode's wait for its output's fill waits for no fill asked after its command buffer's
    /// begin: such a fill follows the buffer, made at its finish, after the walk, so a wait for it
    /// would last until a reset of the device. Here queue 3's reader of the block at a newer
    /// generation is begun between the decode's begin and its walk ([`reader_behind_decode`]):
    /// the decode's walk goes on, its picture is handed over, and the reader's fill is made at
    /// the decode's finish
    #[test]
    fn a_decode_waits_for_no_fill_asked_after_its_begin() {
        let (r, seen, [mut first, mut second], [decoding, reader], [decode, read]) =
            reader_behind_decode();
        let p = Arc::clone(&r.p);
        let device = p.device();
        let decoders = r.dec.decoders();
        std::thread::scope(|scope| {
            let (device, first, decoding) = (&device, &mut first, &decoding);
            let walk = scope.spawn(move || {
                let done = first
                    .finish_command_buffer(device, decoding, decode)
                    .unwrap();
                first.end_message();
                done
            });
            let walked = crate::graphics::tests::eventually(|| walk.is_finished());
            if !walked {
                // A reset ends the wait, so the test ends.
                decoders.resetting();
            }
            let done = walk.join().unwrap();
            assert!(
                walked,
                "the decode's walk waited for the fill its reader asked after its begin: {done:?}"
            );
            assert_eq!(done, Ok(()));
        });
        assert_eq!(seen.decodes.lock().len(), 1, "the decode is handed over");
        assert_eq!(
            r.dec.caches().counts().fills,
            2,
            "the reader's fill, made at its finish"
        );
        p.world().complete_all(CompleteOn::Caller);
        let done = second.finish_command_buffer(&device, &reader, read);
        assert_eq!(done.unwrap(), Ok(()));
        second.end_message();
        p.world().complete_all(CompleteOn::Caller);
    }

    /// A decode's wait for the uses of its output waits for no command buffer begun after its
    /// own: such a buffer may wait on the GPU for a copy that follows the decode's buffer, made at
    /// its finish, after the walk, so a wait for its end would last until a reset of the device.
    /// Here queue 3's reader, begun between the decode's begin and its walk, asks its fill behind
    /// the decode ([`reader_behind_decode`]) and is committed before the walk and not done, as
    /// its end waits on the GPU for that fill: the decode's walk goes on, and the reader's fill is
    /// made at the decode's finish
    #[test]
    fn a_decode_waits_for_no_use_begun_after_its_own_buffer() {
        use super::super::surface_pages::tests::BLOCK;

        let (r, seen, [mut first, mut second], [decoding, reader], [decode, read]) =
            reader_behind_decode();
        let p = Arc::clone(&r.p);
        let device = p.device();
        let done = second.finish_command_buffer(&device, &reader, read);
        assert_eq!(done.unwrap(), Ok(()));
        second.end_message();
        let marks = r.dec.caches().end_marks(BLOCK);
        assert!(
            marks.iter().any(|&(queue, _)| queue == 3),
            "the reader's end is marked: {marks:?}"
        );
        std::thread::scope(|scope| {
            let (device, first, decoding) = (&device, &mut first, &decoding);
            let walk = scope.spawn(move || {
                let done = first
                    .finish_command_buffer(device, decoding, decode)
                    .unwrap();
                first.end_message();
                done
            });
            let walked = crate::graphics::tests::eventually(|| walk.is_finished());
            if !walked {
                // The reader's end, which the GPU reaches only after the fill, ends the wait, so
                // the test ends.
                p.world().complete_all(CompleteOn::Caller);
            }
            let done = walk.join().unwrap();
            assert!(
                walked,
                "the decode's walk waited for the end of the reader begun after its buffer: \
                 {done:?}"
            );
            assert_eq!(done, Ok(()));
        });
        assert_eq!(seen.decodes.lock().len(), 1, "the decode is handed over");
        assert_eq!(
            r.dec.caches().counts().fills,
            2,
            "the reader's fill, made at the decode's finish"
        );
        p.world().complete_all(CompleteOn::Caller);
    }

    /// [`cached_video`]'s rig with command queue 3 made too, and two buffers: queue 3's reader of
    /// the block at seqno 1, which names in its `SURFACE_ORDER` queue 1's buffer at seqno 2; and
    /// that buffer, a decode into the block at the CPU's generation 1, past the generation 0 queue
    /// 1's buffer at seqno 1 fills the cache at ([`writes_cached_video`]). The two queues' rings
    /// have published both buffers, as the host reads its rings.
    fn named_ahead() -> (
        super::super::surface_pages::tests::Rig,
        Arc<VideoSeen>,
        [Vec<u8>; 2],
    ) {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::{
            RGFX_OP_SURFACE_ORDER, RGFX_OP_SURFACE_USE, RGFX_SURFACE_USE_WRITES, RgfxOpSurfaceUse,
            RgfxSurfaceOrderWait,
        };

        let (mut r, seen) = cached_video();
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 3,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(r.dec.decode(&r.device, queue.as_bytes()).unwrap(), Ok(()));
        r.dec.surface_order_queue_made(1, Arc::new(|| Some(2)));
        r.dec.surface_order_queue_made(3, Arc::new(|| Some(1)));
        let on = |queue_obj_id: u64, cb_obj_id: u64, seqno: u64, ops: &[u8]| {
            let mut message = command_buffer_message(cb_obj_id, seqno, ops);
            let (mut m, _) = RgfxCommandBuffer::read_from_prefix(&message).unwrap();
            m.queue_obj_id = queue_obj_id;
            message[..size_of::<RgfxCommandBuffer>()].copy_from_slice(m.as_bytes());
            message
        };
        let surface_use = |cpu_gen: u64, flags: u32| {
            let u = RgfxOpSurfaceUse {
                block_offset: BLOCK,
                cpu_gen,
                flags,
                reserved_14: 0,
            };
            op(RGFX_OP_SURFACE_USE, u.as_bytes())
        };
        // Queue 3's reader of the block, which names queue 1's buffer at seqno 2, the decode.
        let named = RgfxSurfaceOrderWait {
            queue_obj_id: 1,
            seqno: 2,
        };
        let mut ops = op(RGFX_OP_SURFACE_ORDER, named.as_bytes());
        ops.extend(surface_use(0, 0));
        let reader = on(3, 300, 1, &ops);
        // Queue 1's decode into the block at the CPU's generation 1, past the cache's 0.
        let decode = RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 0,
            bitstream_size: 100,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            ..RgfxVideoOpDecode::default()
        };
        let mut ops = surface_use(1, RGFX_SURFACE_USE_WRITES);
        let pass = RgfxOpVideoPass { session_obj_id: 40 };
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes()));
        ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let decoding = on(1, 101, 2, &ops);

        (r, seen, [reader, decoding])
    }

    /// A buffer of another queue that names in its `SURFACE_ORDER` a decode its queue's thread has
    /// not yet walked, and that uses the decode's output, is begun only once the decode is
    /// committed, though its queue's thread took it first: so the decode's begin, which fills the
    /// output's cache for the CPU's newer generation, finds it among no user of the cache, and its
    /// fill waits on the GPU for none of its end. Begun first, the reader's end would be among the
    /// fill's waits while the reader waits on the GPU for the decode's signal, which the decode's
    /// commit carries after its walk, and the walk waits on the CPU for that fill: neither would
    /// ever finish. The begin's wait is counted, and no fill behind a later buffer is. (The
    /// reader is then held for the decode's picture's planes until they are said written,
    /// [`a_reader_named_after_a_decode_is_committed_once_its_planes_are_said_written`].)
    #[test]
    fn a_buffer_naming_a_decode_not_yet_walked_begins_after_its_commit() {
        let (r, seen, [reader, decoding]) = named_ahead();
        let p = Arc::clone(&r.p);
        let device = p.device();
        let marks = Arc::clone(&r.dec.queue_counts(1).expect("queue 1").order);
        let mut first = r.dec.sender(None, super::super::Sinks::default());
        let mut second = r.dec.sender(None, super::super::Sinks::default());
        // Queue 1's first buffer fills the cache at generation 0, and is committed and done.
        let message = writes_cached_video(100, 1, false);
        let begun = first
            .begin_taken(&device, &message, Some(1), false)
            .unwrap();
        let begun = begun.unwrap();
        assert_eq!(
            first
                .finish_command_buffer(&device, &message, begun)
                .unwrap(),
            Ok(())
        );
        first.end_message();
        p.world().complete_all(CompleteOn::Caller);
        std::thread::scope(|scope| {
            let device = &device;
            // Queue 3's thread takes the reader first.
            let taken_first = scope.spawn(|| {
                let begun = (second.begin_taken(device, &reader, Some(3), false).unwrap())
                    .expect("the reader is begun");
                let done = (second.finish_command_buffer(device, &reader, begun)).unwrap();
                second.end_message();
                done
            });
            let waits = crate::graphics::tests::eventually(|| {
                marks.commit.has_waiters() || taken_first.is_finished()
            });
            assert!(
                waits && !taken_first.is_finished(),
                "the reader was begun before the decode it names was committed"
            );
            let begun = (first
                .begin_taken(device, &decoding, Some(1), false)
                .unwrap())
            .expect("the decode is begun");
            // The decode's begin filled the cache; done, its decode lands.
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(
                first
                    .finish_command_buffer(device, &decoding, begun)
                    .unwrap(),
                Ok(())
            );
            first.end_message();
            // Its picture's planes said written, as the host's landing signals them: the reader,
            // held at its begin until then, goes on.
            seen.events.lock()[0].set_signaled_value(1);
            assert_eq!(taken_first.join().unwrap(), Ok(()));
        });
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(seen.decodes.lock().len(), 1, "the decode is handed over");
        let order = r.dec.shared.surface_order.lock().counts();
        assert_eq!((order.begins_waited, order.ahead), (1, 0));
    }

    /// Queue 3's reader of [`named_ahead`]'s block, at seqno 1, which names queue 1's decode at
    /// seqno 2 in its `SURFACE_ORDER` and nothing else orders: it uses the block at the decode's
    /// generation and copies the output's luma plane out through texture 7, a storage texture
    /// over the plane (a plain shape of the cache's, not a plane shape), into buffer 2.
    fn reads_a_plain_shape_after_the_decode() -> Vec<u8> {
        use super::super::surface_pages::tests::BLOCK;
        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RgfxBlitOpCopyTextureToBuffer,
        };
        use reims_vgpu_graphics::ops::{
            RGFX_OP_SURFACE_ORDER, RGFX_OP_SURFACE_USE, RgfxOpSurfaceUse, RgfxSurfaceOrderWait,
        };

        let named = RgfxSurfaceOrderWait {
            queue_obj_id: 1,
            seqno: 2,
        };
        let surface_use = RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen: 1,
            flags: 0,
            reserved_14: 0,
        };
        let texels = RgfxBlitOpCopyTextureToBuffer {
            source_texture_obj_id: 7,
            destination_buffer_obj_id: 2,
            source_size_width: 64,
            source_size_height: 16,
            source_size_depth: 1,
            destination_bytes_per_row: 64,
            destination_bytes_per_image: 64 * 16,
            ..RgfxBlitOpCopyTextureToBuffer::default()
        };
        let mut ops = op(RGFX_OP_SURFACE_ORDER, named.as_bytes());
        ops.extend(op(RGFX_OP_SURFACE_USE, surface_use.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        ops.extend(op(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, texels.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        on_queue(command_buffer_message(300, 1, &ops), 3)
    }

    /// A reader of another queue that names a decode in its `SURFACE_ORDER`, taken after the
    /// decode's buffer was committed and before the decode's picture's planes are said written,
    /// is committed only once they are: the platform's reads see what another API wrote only in
    /// the command buffers committed after the write is said done (`SurfaceMemory`'s
    /// `external_writes_done`, the acquire, rt's precondition), and the host's landing says so
    /// before its session signals the decode's value, which here the test sets as it. Ordered
    /// by its order wait alone, on the GPU, behind the decode's buffer's end, and committed
    /// before the acquire, the reader would read the output's earlier picture through its plain
    /// shape, as picture 423's reader did on the Windows host
    #[test]
    fn a_reader_named_after_a_decode_is_committed_once_its_planes_are_said_written() {
        let (r, seen, [_, decoding]) = named_ahead();
        let reader = reads_a_plain_shape_after_the_decode();
        let p = Arc::clone(&r.p);
        let device = p.device();
        let mut first = r.dec.sender(None, super::super::Sinks::default());
        let mut second = r.dec.sender(None, super::super::Sinks::default());
        // Queue 1's first buffer fills the cache at generation 0, and is committed and done.
        let message = writes_cached_video(100, 1, false);
        let begun = first
            .begin_taken(&device, &message, Some(1), false)
            .unwrap();
        let begun = begun.unwrap();
        assert_eq!(
            first
                .finish_command_buffer(&device, &message, begun)
                .unwrap(),
            Ok(())
        );
        first.end_message();
        p.world().complete_all(CompleteOn::Caller);
        // The decode is begun, its fill done, walked and committed: its session took the picture,
        // whose planes are not yet said written.
        let begun = (first
            .begin_taken(&device, &decoding, Some(1), false)
            .unwrap())
        .expect("the decode is begun");
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            first
                .finish_command_buffer(&device, &decoding, begun)
                .unwrap(),
            Ok(())
        );
        first.end_message();
        assert_eq!(seen.decodes.lock().len(), 1, "the decode is handed over");
        let event = seen.events.lock()[0].clone_ref();
        let mark = p.call_log().mark();
        std::thread::scope(|scope| {
            let device = &device;
            let reading = (std::thread::Builder::new().name("queue-0x3".to_owned()))
                .spawn_scoped(scope, || {
                    let begun = (second.begin_taken(device, &reader, Some(3), false).unwrap())
                        .expect("the reader is begun");
                    let done = (second.finish_command_buffer(device, &reader, begun)).unwrap();
                    second.end_message();
                    done
                })
                .unwrap();
            let waits = || {
                (p.call_log().since(mark).iter())
                    .any(|c| c.obj == event.id() && c.sel == "waitUntilSignaledValue:timeoutMS:")
            };
            let held = crate::graphics::tests::eventually(|| reading.is_finished() || waits());
            assert!(
                held && !reading.is_finished(),
                "the reader was committed before the decode's planes were said written"
            );
            event.set_signaled_value(1);
            assert_eq!(reading.join().unwrap(), Ok(()));
        });
        let order = r.dec.shared.surface_order.lock().counts();
        assert_eq!(
            (
                order.landing_holds,
                order.landing_holds_for_planes,
                order.unpublished
            ),
            (1, 1, 0)
        );
        let calls = p.call_log().since(mark);
        let written = (calls.iter())
            .position(|c| c.obj == event.id() && c.sel == "setSignaledValue:")
            .expect("the planes are said written");
        let committed = (calls.iter())
            .position(|c| c.sel == "commit" && c.thread.as_deref() == Some("queue-0x3"))
            .expect("the reader is committed");
        assert!(
            committed > written,
            "the reader committed at {committed}, the planes said written at {written}"
        );
        p.world().complete_all(CompleteOn::Caller);
    }

    /// A command buffer opens a render encoder for its pass, sends each reference
    /// command in order, ends the encoder, and commits with a completion handler;
    /// completing the buffer produces the completion record.
    #[test]
    fn a_command_buffer_drives_the_encoder() {
        let (p, mut dec) = setup();
        let device = p.device();

        let captured = Arc::new(Mutex::new(Vec::<RgfxCbComplete>::new()));
        let sink = Arc::clone(&captured);
        dec.set_completion_sink(Arc::new(move |record| sink.lock().push(record)));

        let message = command_buffer_message(100, 55, &render_ops());
        let mark = p.call_log().mark();
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));

        // The command-buffer and encoder selectors, in order (retains and the
        // descriptor builder's unordered sets filtered out).
        let want = [
            "commandBuffer",
            "renderCommandEncoderWithDescriptor:",
            "setRenderPipelineState:",
            "setVertexBuffer:offset:atIndex:",
            "setFragmentTexture:atIndex:",
            "setViewport:",
            "setScissorRect:",
            "drawPrimitives:vertexStart:vertexCount:",
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
            "endEncoding",
            "addCompletionSeenHandler",
            "commit",
        ];
        let got: Vec<&str> = p
            .call_log()
            .sels_since(mark)
            .into_iter()
            .filter(|s| want.contains(s))
            .collect();
        assert_eq!(got, want);

        // Completing the committed buffer runs the handler, which produces the
        // completion record for cb_obj_id 100 at the submission seqno.
        p.world().complete_all(CompleteOn::Caller);
        let recs = captured.lock();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].cb_obj_id, 100);
        assert_eq!(recs[0].header.seqno, 55);
        assert_eq!(recs[0].status, RGFX_CB_OK);
        // The fake answers no GPU times unless set: 0 for each.
        assert_eq!((recs[0].gpu_start_ns, recs[0].gpu_end_ns), (0, 0));
    }

    /// A pass the platform makes no encoder of, render, compute or blit (the Vulkan platform
    /// answers none where its runtime refuses the pass, a gap of its own it counts), is skipped
    /// whole, as one naming an object whose create the host refused is: its ops reach no encoder,
    /// the encoders after it run, and the buffer completes as it would have, `RGFX_CB_OK`, as a
    /// Metal app's sends to a nil encoder do nothing and fail no command buffer.
    #[test]
    fn a_pass_the_platform_makes_no_encoder_of_is_skipped_whole() {
        use reims_vgpu_graphics::ops::blit::{RGFX_OP_BLIT_FILL_BUFFER, RgfxBlitOpFillBuffer};
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, RgfxComputeOpDispatchThreadgroups,
        };
        use reims_vgpu_vulkan::core::platform::types::NsErrorText;
        let (p, mut dec) = setup();
        let device = p.device();
        let captured = Arc::new(Mutex::new(Vec::<RgfxCbComplete>::new()));
        let sink = Arc::clone(&captured);
        dec.set_completion_sink(Arc::new(move |record| sink.lock().push(record)));
        let gap = NsErrorText {
            domain: "metal2vulkan-runtime".to_owned(),
            code: 1,
            description: "a pass the runtime renders none of".to_owned(),
        };
        p.script()
            .push("renderCommandEncoderWithDescriptor:", Step::Error(gap));
        p.script()
            .push("computeCommandEncoderWithDescriptor:", Step::Nil);
        p.script().push("blitCommandEncoder", Step::Nil);
        let dispatch = RgfxComputeOpDispatchThreadgroups {
            threadgroups_width: 1,
            threadgroups_height: 1,
            threadgroups_depth: 1,
            threads_width: 1,
            threads_height: 1,
            threads_depth: 1,
        };
        let compute = [
            op(
                RGFX_OP_ENCODER_BEGIN_COMPUTE,
                RgfxComputePassDesc::default().as_bytes(),
            ),
            op(RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, dispatch.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id: 2,
            range_location: 0,
            range_length: 256,
            value: 7,
            ..RgfxBlitOpFillBuffer::default()
        };
        let blit = [
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        let pass = [render_ops(), compute, blit].concat();
        let message = command_buffer_message(160, 75, &[pass.clone(), pass].concat());
        let mark = p.call_log().mark();
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let sels = p.call_log().sels_since(mark);
        let sent = |sel: &str| sels.iter().filter(|s| **s == sel).count();
        let asked = [
            "renderCommandEncoderWithDescriptor:",
            "computeCommandEncoderWithDescriptor:",
            "blitCommandEncoder",
        ]
        .map(sent);
        assert_eq!(asked, [2, 2, 2], "each encoder asked for at each pass");
        let ran = [
            "drawPrimitives:vertexStart:vertexCount:",
            "dispatchThreadgroups:threadsPerThreadgroup:",
            "fillBuffer:range:value:",
            "endEncoding",
        ]
        .map(sent);
        assert_eq!(ran, [1, 1, 1, 3], "only the encoders made run and end");
        assert_eq!(sent("commit"), 1);
        p.world().complete_all(CompleteOn::Caller);
        let recs = captured.lock();
        let answered: Vec<_> = (recs.iter()).map(|r| (r.cb_obj_id, r.status)).collect();
        assert_eq!(answered, [(160, RGFX_CB_OK)], "completed as it would have");
    }

    /// A blit or compute command of the guest's that the platform refuses for a reason of its own,
    /// not Metal's, fails its command buffer with Metal's internal error, once, before its commit,
    /// as the work it was to do is missing: the commands after it run. One refused as Metal
    /// refuses it fails nothing, and neither does the command buffer after.
    #[test]
    fn a_blit_or_compute_command_dropped_fails_its_command_buffer() {
        use reims_vgpu_graphics::ops::blit::{RGFX_OP_BLIT_FILL_BUFFER, RgfxBlitOpFillBuffer};
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_SET_IMAGEBLOCK_WIDTH, RgfxComputeOpSetImageblockWidth,
        };
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        const FILL: &str = "fillBuffer:range:value:";
        const IMAGEBLOCK: &str = "setImageblockWidth:height:";
        let (p, mut dec) = setup();
        let device = p.device();
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id: 2,
            range_location: 0,
            range_length: 256,
            value: 7,
            ..RgfxBlitOpFillBuffer::default()
        };
        let imageblock = RgfxComputeOpSetImageblockWidth {
            width: 16,
            height: 16,
        };
        let pass = RgfxComputePassDesc::default();
        let ops = [
            op(RGFX_OP_ENCODER_BEGIN_COMPUTE, pass.as_bytes()),
            op(RGFX_OP_COMPUTE_SET_IMAGEBLOCK_WIDTH, imageblock.as_bytes()),
            op(RGFX_OP_COMPUTE_SET_IMAGEBLOCK_WIDTH, imageblock.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()),
            op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        let rows: [(&[&str], Encoded, usize); 5] = [
            (&[FILL], Encoded::DROPPED, 1),
            (&[IMAGEBLOCK], Encoded::DROPPED, 1),
            (&[IMAGEBLOCK, FILL], Encoded::DROPPED, 1),
            (&[IMAGEBLOCK, FILL], Encoded::REFUSED, 0),
            (&[], Encoded::RECORDED, 0),
        ];
        for (at, (refused, answer, fails)) in (100u64..).zip(rows) {
            for sel in refused {
                p.script().push(sel, Step::value(answer));
            }
            let mark = p.call_log().mark();
            let message = command_buffer_message(at, at, &ops);
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            let sels = p.call_log().sels_since(mark);
            let sent = |sel: &str| sels.iter().filter(|s| **s == sel).count();
            let what = format!("{refused:?} {answer:?}");
            assert_eq!((sent(IMAGEBLOCK), sent(FILL)), (2, 2), "{what}");
            assert_eq!(sent(FAIL_INTERNAL), fails, "{what}");
            assert_eq!(sent(FAIL_OUT_OF_MEMORY), 0, "{what}");
            let place = |sel: &str| sels.iter().position(|s| *s == sel);
            assert!(place(FAIL_INTERNAL) < place("commit"), "{what}");
            p.world().complete_all(CompleteOn::Caller);
        }
    }

    /// A `QUEUE_BARRIER` op whose stages are `after_stages` and `before_stages`.
    fn queue_barrier_op(after_stages: u64, before_stages: u64) -> Vec<u8> {
        let body = RgfxOpQueueBarrier {
            after_stages,
            before_stages,
        };
        op(RGFX_OP_QUEUE_BARRIER, body.as_bytes())
    }

    /// A `QUEUE_BARRIER` reaches the open encoder as `barrierAfterQueueStages:beforeStages:`, its
    /// stages as the guest wrote them, at its place among the encoder's commands. In a parallel
    /// pass's stream, the pass's own after its begin and a sub-encoder's in its segment, between
    /// draws, both on its one render encoder, its draws sent together or an op at a time; in a
    /// compute encoder before its dispatch, and in a blit encoder before its fill.
    #[test]
    fn a_queue_barrier_reaches_its_encoder_at_its_place() {
        use reims_vgpu_graphics::ops::blit::{RGFX_OP_BLIT_FILL_BUFFER, RgfxBlitOpFillBuffer};
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, RgfxComputeOpDispatchThreadgroups,
        };
        const BARRIER: &str = "barrierAfterQueueStages:beforeStages:";
        const DRAW: &str = "drawPrimitives:vertexStart:vertexCount:";
        const DISPATCH: &str = "dispatchThreadgroups:threadsPerThreadgroup:";
        const FILL: &str = "fillBuffer:range:value:";
        const END: &str = "endEncoding";
        let parallel = pass_of(
            &[
                queue_barrier_op(1, 2),
                draw_ops(2, 0, 0),
                queue_barrier_op(4, 8),
                draw_ops(2, 16, 3),
            ]
            .concat(),
        );
        let dispatch = RgfxComputeOpDispatchThreadgroups {
            threadgroups_width: 1,
            threadgroups_height: 1,
            threadgroups_depth: 1,
            threads_width: 1,
            threads_height: 1,
            threads_depth: 1,
        };
        let compute = [
            op(
                RGFX_OP_ENCODER_BEGIN_COMPUTE,
                RgfxComputePassDesc::default().as_bytes(),
            ),
            queue_barrier_op(2, 1),
            op(RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, dispatch.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id: 2,
            range_location: 0,
            range_length: 256,
            value: 7,
            ..RgfxBlitOpFillBuffer::default()
        };
        let blit = [
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            queue_barrier_op(4, 4),
            op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        let stages = |after: u64, before: u64| (BARRIER, vec![Arg::U64(after), Arg::U64(before)]);
        let cases = [
            (
                "a parallel pass",
                parallel,
                vec![stages(1, 2), (DRAW, vec![]), stages(4, 8), (DRAW, vec![])],
            ),
            (
                "a compute encoder",
                compute,
                vec![stages(2, 1), (DISPATCH, vec![])],
            ),
            ("a blit encoder", blit, vec![stages(4, 4), (FILL, vec![])]),
        ];
        for (case, ops, want) in cases {
            for gathers in [true, false] {
                let (answer, calls) = walked(&ops, gathers, &|_| {});
                assert_eq!(answer, "Ok(Ok(()))", "{case}, gathers {gathers}");
                // The barriers with their stages, and the commands around them by name.
                let seen: Vec<(&str, Vec<Arg>)> = (calls.into_iter())
                    .filter(|(sel, _)| [BARRIER, DRAW, DISPATCH, FILL, END].contains(sel))
                    .map(|(sel, args)| (sel, if sel == BARRIER { args } else { vec![] }))
                    .collect();
                let mut want = want.clone();
                want.push((END, vec![]));
                assert_eq!(seen, want, "{case}, gathers {gathers}");
            }
        }
    }

    /// A `QUEUE_BARRIER` in a pass skipped whole (one the platform makes no encoder of, as one
    /// naming an object whose create the host refused) is dropped with the pass's other ops, and
    /// the buffer completes; one with no render, compute or blit encoder open, between encoders,
    /// and one whose body is short of its two stages, fault the walk.
    #[test]
    fn a_queue_barrier_outside_an_encoder_faults_and_in_a_skipped_one_is_dropped() {
        use reims_vgpu_vulkan::core::platform::types::NsErrorText;
        const BARRIER: &str = "barrierAfterQueueStages:beforeStages:";
        let skipped = pass_of(&[queue_barrier_op(1, 2), draw_ops(2, 0, 0)].concat());
        let gap = NsErrorText {
            domain: "metal2vulkan-runtime".to_owned(),
            code: 1,
            description: "a pass the runtime renders none of".to_owned(),
        };
        let (answer, calls) = walked(&skipped, true, &|p| {
            p.script().push(
                "renderCommandEncoderWithDescriptor:",
                Step::Error(gap.clone()),
            );
        });
        assert_eq!(answer, "Ok(Ok(()))");
        assert!(!calls.iter().any(|(sel, _)| *sel == BARRIER), "{calls:?}");

        let between = [render_ops(), queue_barrier_op(1, 2), render_ops()].concat();
        let mut short = render_ops();
        let end = op(RGFX_OP_ENCODER_END, &[]);
        short.truncate(short.len() - end.len());
        short.extend(op(RGFX_OP_QUEUE_BARRIER, &[0; 8]));
        short.extend(end);
        let cases = [
            (
                between,
                "QUEUE_BARRIER with no render, compute or blit encoder open",
            ),
            (short, "QUEUE_BARRIER: body too short"),
        ];
        for (n, (ops, why)) in cases.into_iter().enumerate() {
            let (p, mut dec) = setup();
            let device = p.device();
            let message = command_buffer_message(170 + n as u64, 80 + n as u64, &ops);
            let fault = refusing(|| dec.decode(&device, &message)).unwrap_err();
            let detail = fault.detail().unwrap_or_default().to_owned();
            assert!(detail.contains(why), "{why}: {detail}");
            p.world().complete_all(CompleteOn::Caller);
        }
    }

    /// A command buffer's completion record carries the GPU times the platform answers as its
    /// completed handler runs, in nanoseconds of the host's clock, which the guest bundle reports
    /// as `GPUStartTime` and `GPUEndTime`; a failed buffer the platform gives none of carries 0.
    /// They are the platform's values bit for bit.
    #[test]
    fn a_completion_record_carries_the_platforms_gpu_times() {
        use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsErrorText};
        let (p, mut dec) = setup();
        let device = p.device();
        let captured = Arc::new(Mutex::new(Vec::<RgfxCbComplete>::new()));
        let sink = Arc::clone(&captured);
        dec.set_completion_sink(Arc::new(move |record| sink.lock().push(record)));
        let message = command_buffer_message(140, 70, &render_ops());
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let committed = p.world().committed();
        assert_eq!(committed.len(), 1);
        assert!(
            p.world()
                .set_gpu_times(committed[0], 5_000_000_000, 5_002_000_000)
        );
        p.world().complete_all(CompleteOn::Caller);
        let message = command_buffer_message(141, 71, &render_ops());
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let failed = p.world().committed();
        assert_eq!(failed.len(), 1);
        let error = NsErrorText {
            domain: "MTLCommandBufferErrorDomain".to_owned(),
            code: 1,
            description: "Internal Error".to_owned(),
        };
        assert!(p.world().complete(
            failed[0],
            CommandBufferStatus::ERROR,
            Some(error),
            CompleteOn::Caller
        ));
        let recs = captured.lock();
        let times: Vec<_> = recs
            .iter()
            .map(|r| (r.cb_obj_id, r.gpu_start_ns, r.gpu_end_ns))
            .collect();
        assert_eq!(times, [(140, 5_000_000_000, 5_002_000_000), (141, 0, 0)]);
    }

    /// Metal's command-buffer error of `code`, as a platform gives a failed buffer.
    fn cb_error_of(code: i64) -> reims_vgpu_vulkan::core::platform::types::NsErrorText {
        reims_vgpu_vulkan::core::platform::types::NsErrorText {
            domain: "MTLCommandBufferErrorDomain".to_owned(),
            code,
            description: String::new(),
        }
    }

    /// The records of whole buffers, each run 2 ms on the platform's clock from 5 s and completed
    /// as it says: 200 with no error; 201, 202 and 203 with the platform's `Internal` (an innocent
    /// victim, or a command the platform refused), `OutOfMemory` (memory refused at a use) and
    /// `InvalidResource` (a texture of `Memoryless` storage used); 204 and 205 with no error of
    /// the platform's, each having named a texture whose create the host refused, for another
    /// cause and for memory.
    fn failing_whole_buffers() -> Vec<RgfxCbComplete> {
        use super::super::refused::Cause;
        let (p, mut dec) = setup();
        let device = p.device();
        let captured = Arc::new(Mutex::new(Vec::<RgfxCbComplete>::new()));
        let sink = Arc::clone(&captured);
        dec.set_completion_sink(Arc::new(move |record| sink.lock().push(record)));
        // The reference render ops, then a pass whose colour attachment is `texture`.
        let attaching = |texture: u64| {
            let mut body = begin_render_body();
            let color = RgfxRenderPassColorAttachment {
                texture_obj_id: texture,
                load_action: 2,
                store_action: 1,
                clear_color_bits: [0, 0, 0, 1.0f64.to_bits()],
                ..RgfxRenderPassColorAttachment::default()
            };
            body[size_of::<RgfxRenderPassDesc>()..].copy_from_slice(color.as_bytes());
            let mut ops = render_ops();
            ops.extend(op(RGFX_OP_ENCODER_BEGIN_RENDER, &body));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops
        };
        // Textures 9 and 10 stand refused, for another cause and for memory.
        dec.refuse(9, RGFX_CMD_TEXTURE_CREATE, Cause::Other);
        dec.refuse(10, RGFX_CMD_TEXTURE_CREATE, Cause::Memory);
        let mut run = |cb_obj_id: u64, ops: &[u8], ends: Option<i64>| {
            let message = command_buffer_message(cb_obj_id, cb_obj_id - 100, ops);
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            let committed = p.world().committed();
            assert_eq!(committed.len(), 1, "{cb_obj_id}");
            assert!(
                p.world()
                    .set_gpu_times(committed[0], 5_000_000_000, 5_002_000_000)
            );
            let (status, failed) = match ends {
                None => (CommandBufferStatus::COMPLETED, None),
                Some(code) => (CommandBufferStatus::ERROR, Some(cb_error_of(code))),
            };
            assert!(
                p.world()
                    .complete(committed[0], status, failed, CompleteOn::Caller)
            );
        };
        run(200, &render_ops(), None);
        // The platform's errors: an innocent victim or a command the platform refused
        // (`Internal`), memory refused at a use (`OutOfMemory`), a texture of `Memoryless`
        // storage used (`InvalidResource`).
        for (cb_obj_id, code) in [(201, 1), (202, 8), (203, 9)] {
            run(cb_obj_id, &render_ops(), Some(code));
        }
        // A buffer that named a texture whose create the host refused, which the platform
        // completed with no error of its own.
        run(204, &attaching(9), None);
        run(205, &attaching(10), None);
        captured.lock().clone()
    }

    /// The record of buffer 206, run from 7 to 9 µs on the platform's clock, whose video
    /// decode's picture did not land.
    fn failing_unlanded_decode() -> RgfxCbComplete {
        let (p, mut dec) = setup();
        let device = p.device();
        let seen = Arc::new(VideoSeen::default());
        dec.set_video(Arc::new(FakeVideo(Arc::clone(&seen), p.device())));
        let captured = Arc::new(Mutex::new(Vec::<RgfxCbComplete>::new()));
        let sink = Arc::clone(&captured);
        dec.set_completion_sink(Arc::new(move |record| sink.lock().push(record)));
        assert_eq!(
            dec.decode(&device, video_session_create(40).as_bytes())
                .unwrap(),
            Ok(())
        );
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 6,
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        for t in [
            surface_plane_texture(7, 0, 10, 32, 64, 16),
            surface_plane_texture(8, 1, 30, 32 + 64 * 16, 32, 8),
        ] {
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }
        let decode = RgfxVideoOpDecode {
            bitstream_buffer_obj_id: 2,
            bitstream_offset: 16,
            bitstream_size: 100,
            luma_texture_obj_id: 7,
            chroma_texture_obj_id: 8,
            parameter_sets_size: 0,
            output_rows: 16,
        };
        let pass = RgfxOpVideoPass { session_obj_id: 40 };
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes());
        ops.extend(op(RGFX_OP_VIDEO_DECODE_H264, decode.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        seen.unlanded.store(true, Ordering::Relaxed);
        let message = command_buffer_message(206, 106, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let committed = p.world().committed();
        assert_eq!(committed.len(), 1);
        assert!(p.world().set_gpu_times(committed[0], 7_000, 9_000));
        p.world().complete_all(CompleteOn::Caller);
        captured.lock()[0]
    }

    /// The record of buffer 207, committed in three parts run from 110 to 120, 125 to 140 and 145
    /// to 160 on the platform's clock, its second failed with a page fault.
    fn failing_split_part() -> RgfxCbComplete {
        let Split {
            p,
            mut dec,
            records,
            ..
        } = splitting();
        let device = p.device();
        let ops = [render_ops(), render_ops(), render_ops()].concat();
        let message = command_buffer_message(207, 107, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let parts = p.world().committed();
        assert_eq!(parts.len(), 3, "committed in its parts");
        for (part, (start, end)) in parts.iter().zip([(110, 120), (125, 140), (145, 160)]) {
            assert!(p.world().set_gpu_times(*part, start, end));
        }
        let ok = CommandBufferStatus::COMPLETED;
        assert!(p.world().complete(parts[0], ok, None, CompleteOn::Caller));
        let failed = CommandBufferStatus::ERROR;
        assert!(
            p.world()
                .complete(parts[1], failed, Some(cb_error_of(3)), CompleteOn::Caller)
        );
        p.world().complete_all(CompleteOn::Caller);
        records.lock()[0]
    }

    /// A command buffer that ends with an error keeps in its record the GPU times its platform
    /// gave it, unchanged, whichever layer failed it: an error the platform gives (its runtime's,
    /// or the platform's own for a buffer its runtime completed), a buffer that named an object
    /// whose create the host refused, a video decode whose picture did not land, and a buffer
    /// committed in parts one of whose parts failed (its parts' GPU time summed from its first
    /// part's start, as a completed one's). This is what Metal answers, measured: a buffer its GPU
    /// ran and then failed spans the run (an M3 Max under macOS 27.0.1, potluck job 97117;
    /// an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 under macOS 26.7.1, job 97118:
    /// `oracle_failways`, docs/graphics-kext/dgpu-oracle.md, Q54); only a buffer the watchdog
    /// ended spans 0 (Q8), and the platform gives such a one none. Metal's header names no GPU
    /// times for an `Error` buffer, so its words decide nothing here: the measurement does.
    #[test]
    fn a_failed_buffer_s_record_keeps_the_gpu_times_its_platform_gave() {
        use reims_vgpu_graphics::wire::RGFX_CB_PAGE_FAULT;
        let whole: Vec<_> = (failing_whole_buffers().iter())
            .map(|r| {
                (
                    r.cb_obj_id,
                    r.status,
                    r.error_code,
                    r.gpu_start_ns,
                    r.gpu_end_ns,
                )
            })
            .collect();
        let ran = (5_000_000_000, 5_002_000_000);
        assert_eq!(
            whole,
            [
                (200, RGFX_CB_OK, 0, ran.0, ran.1),
                (201, RGFX_CB_INTERNAL, 1, ran.0, ran.1),
                (202, RGFX_CB_INTERNAL, 8, ran.0, ran.1),
                (203, RGFX_CB_INVALID_RESOURCE, 9, ran.0, ran.1),
                (204, RGFX_CB_INVALID_RESOURCE, 9, ran.0, ran.1),
                (205, RGFX_CB_INTERNAL, 8, ran.0, ran.1),
            ],
            "a failed buffer keeps its GPU run"
        );
        let r = failing_unlanded_decode();
        assert_eq!(
            (r.cb_obj_id, r.status, r.error_code),
            (206, RGFX_CB_INTERNAL, 1)
        );
        assert_eq!(
            (r.gpu_start_ns, r.gpu_end_ns),
            (7_000, 9_000),
            "an unlanded decode's buffer keeps its GPU run"
        );
        // Its parts' GPU time summed from its first part's start, 10 + 15 + 15.
        let r = failing_split_part();
        assert_eq!(
            (r.cb_obj_id, r.status, r.gpu_start_ns, r.gpu_end_ns),
            (207, RGFX_CB_PAGE_FAULT, 110, 150),
            "a buffer whose part failed keeps its parts' GPU run"
        );
    }

    /// A command buffer whose record tells the guest it failed is counted once, under the code of
    /// the record's status and code, on each path that fails one: the platform's error, an object
    /// named whose create the host refused, a video decode whose picture did not land, and a part
    /// of a buffer committed in parts; one that completed is counted under none
    /// (`completion::FAILED_CODES`, docs/conventions.md).
    #[test]
    fn a_failed_buffer_s_record_is_counted_once_by_its_status_and_code() {
        use super::super::super::completion::{FAILED_CODES, FAILED_OTHER};
        let names: Vec<&str> = FAILED_CODES
            .iter()
            .map(|&(_, _, name)| name)
            .chain([FAILED_OTHER])
            .collect();
        let counts = || {
            names
                .iter()
                .map(|name| crate::platform::counted(name))
                .collect::<Vec<_>>()
        };
        // What `made` counted under each name.
        let counted = |made: &dyn Fn() -> Vec<RgfxCbComplete>| {
            let before = counts();
            made();
            let after = counts();
            after
                .iter()
                .zip(&before)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>()
        };
        // `told`'s counts under their names, none under the rest.
        let only = |told: &[(&str, u64)]| {
            let mut wanted = vec![0; names.len()];
            for &(name, k) in told {
                let at = names.iter().position(|n| *n == name);
                wanted[at.expect(name)] = k;
            }
            wanted
        };
        assert_eq!(
            counted(&failing_whole_buffers),
            only(&[
                ("command-buffers-failed-internal", 1),
                ("command-buffers-failed-out-of-memory", 2),
                ("command-buffers-failed-invalid-resource", 2),
            ]),
            "the platform's errors and the refused objects named, one buffer completed"
        );
        assert_eq!(
            counted(&|| vec![failing_unlanded_decode()]),
            only(&[("command-buffers-failed-internal", 1)]),
            "a decode whose picture did not land"
        );
        assert_eq!(
            counted(&|| vec![failing_split_part()]),
            only(&[("command-buffers-failed-page-fault", 1)]),
            "a buffer one of whose parts failed, counted once"
        );
    }

    /// With a scheduled sink, a command buffer gets a submission handler before its completion
    /// handler and its commit, and no scheduled or completed handler; once the platform takes its
    /// work, its `CB_SCHEDULED` goes to the guest at its seqno, ahead of its completion record.
    /// With none, it gets no submission handler.
    #[test]
    fn a_command_buffer_posts_its_scheduled_record_ahead_of_its_completion() {
        let (p, mut dec) = setup();
        let device = p.device();
        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let scheduled = Arc::clone(&posted);
        dec.set_scheduled_sink(Arc::new(move |m| {
            assert_eq!(m.header.size as usize, size_of::<RgfxCbScheduled>());
            scheduled
                .lock()
                .push((m.header.r#type, m.cb_obj_id, m.header.seqno));
        }));
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, m.header.seqno));
        }));
        let mark = p.call_log().mark();
        let message = command_buffer_message(130, 61, &render_ops());
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let handlers = [
            "addScheduledHandler:",
            "addCompletedHandler:",
            "addSubmissionHandler",
            "addCompletionSeenHandler",
            "commit",
        ];
        let got: Vec<&str> = p
            .call_log()
            .sels_since(mark)
            .into_iter()
            .filter(|s| handlers.contains(s))
            .collect();
        assert_eq!(
            got,
            ["addSubmissionHandler", "addCompletionSeenHandler", "commit"]
        );
        // The fake schedules a buffer as it is committed.
        assert_eq!(*posted.lock(), [(RGFX_EVT_CB_SCHEDULED, 130, 61)]);
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SCHEDULED, 130, 61),
                (RGFX_EVT_CB_COMPLETE, 130, 61)
            ]
        );

        // No sink: no submission handler.
        let (p, mut dec) = setup();
        let device = p.device();
        let mark = p.call_log().mark();
        let message = command_buffer_message(131, 62, &render_ops());
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let sels = p.call_log().sels_since(mark);
        assert!(!sels.contains(&"addSubmissionHandler") && !sels.contains(&"addScheduledHandler:"));
    }

    /// A buffer the platform fails before it takes its work runs no submission handler: its
    /// completion handler posts its `CB_SUBMITTED` and `CB_SCHEDULED` ahead of its `CB_COMPLETE`.
    /// One whose submission handler ran has them posted there, once.
    #[test]
    fn a_buffer_never_submitted_is_scheduled_ahead_of_its_completion() {
        use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
        let (_p, dec, posted) = posting(true);
        for ran in [false, true] {
            posted.lock().clear();
            let submitted = dec.submitted(150, 80, true);
            let scheduled = dec.scheduled(150, 80, None).map(|(s, _)| s);
            let submission = submission_handler(submitted.clone(), None, scheduled.clone());
            let handler = dec.completed_handler(
                150,
                80,
                EventOps::default(),
                None,
                (false, None),
                (submitted, None, scheduled),
                Ending::of(Arc::new(Completions::default()).turn()),
            );
            let submission = submission.unwrap();
            if ran {
                submission();
                assert_eq!(posted.lock().len(), 2, "posted at the submission");
            } else {
                drop(submission);
            }
            handler(CompletedInfo {
                status: CommandBufferStatus::ERROR,
                error: None,
                gpu_times_ns: None,
                submitted_ns: None,
            });
            assert_eq!(
                *posted.lock(),
                [
                    (RGFX_EVT_CB_SUBMITTED, 150, 80),
                    (RGFX_EVT_CB_SCHEDULED, 150, 80),
                    (RGFX_EVT_CB_COMPLETE, 150, 80)
                ],
                "submission handler ran: {ran}"
            );
        }
    }

    /// A decoder whose submitted, scheduled (where `scheduled`) and completion records go, in the
    /// order posted, to the list it gives: each record's type, buffer and seqno.
    fn posting(scheduled: bool) -> (Arc<FakePlatform>, GraphicsDecoder<FakePlatform>, Posted) {
        let (p, mut dec) = setup();
        let posted: Posted = Arc::new(Mutex::new(Vec::new()));
        let submitted = Arc::clone(&posted);
        dec.set_submitted_sink(Arc::new(move |m| {
            assert_eq!(m.header.size as usize, size_of::<RgfxCbSubmitted>());
            submitted
                .lock()
                .push((m.header.r#type, m.cb_obj_id, m.header.seqno));
        }));
        if scheduled {
            let scheduled = Arc::clone(&posted);
            dec.set_scheduled_sink(Arc::new(move |m| {
                scheduled
                    .lock()
                    .push((m.header.r#type, m.cb_obj_id, m.header.seqno));
            }));
        }
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, m.header.seqno));
        }));
        (p, dec, posted)
    }

    /// The records a decoder of [`posting`] posted: each one's type, buffer and seqno.
    type Posted = Arc<Mutex<Vec<(u32, u64, u64)>>>;

    /// A queue's asks leave from the front, once closed, at a begin: one that closes behind an
    /// open one (a buffer that ended uncommitted) waits there, and an ask of it posts nothing, as
    /// an ask of one gone does; once those before it close, the next begin lets them all go. An
    /// ask of a buffer committed and posted posts nothing again.
    #[test]
    fn closed_asks_leave_from_the_front() {
        let line = Line::default();
        let sequencer = Arc::new(super::super::sequencer::Sequencer::default());
        let posted = Arc::new(Mutex::new(Vec::new()));
        let sink: ScheduledSink = {
            let posted = Arc::clone(&posted);
            Arc::new(move |r: RgfxCbScheduled| posted.lock().push(r.cb_obj_id))
        };
        // A buffer at `seqno` begun on the queue, its `CB_SCHEDULED` an ask may post.
        let begin = |seqno: u64| {
            let scheduled = Arc::new(Scheduled {
                sink: Arc::clone(&sink),
                record: scheduled_record(100 + seqno, seqno),
                posted: Mutex::new(false),
                owed: None,
            });
            let askable = Arc::new(Askable {
                seqno,
                cb_obj_id: 100 + seqno,
                context: None,
                state: Mutex::new(Asking::Begun(Arc::clone(&scheduled))),
            });
            line.askable(Arc::clone(&askable));
            (askable, scheduled)
        };
        let (first, first_scheduled) = begin(1);
        let (second, _) = begin(2);
        second.end(false);
        let _third = begin(3);
        assert_eq!(line.asks_kept(), 3, "the second waits behind the first");
        second.ask(&sequencer);
        assert!(
            posted.lock().is_empty(),
            "an ask of the ended buffer posts nothing"
        );
        first.end(true);
        first_scheduled.post();
        assert_eq!(*posted.lock(), [101]);
        let _fourth = begin(4);
        assert_eq!(
            line.asks_kept(),
            2,
            "the first two left: the third and the fourth"
        );
        first.ask(&sequencer);
        line.ask(1, 101, &sequencer);
        line.ask(2, 102, &sequencer);
        assert_eq!(*posted.lock(), [101], "posted once");
        line.ask(4, 104, &sequencer);
        assert_eq!(
            *posted.lock(),
            [101, 103, 104],
            "the third's goes with the fourth's, ahead of it"
        );
    }

    /// A command buffer that asks for its `CB_SUBMITTED` gets it once, ahead of its
    /// `CB_SCHEDULED` and `CB_COMPLETE`, at its seqno; one that does not ask gets none.
    #[test]
    fn a_buffer_that_asks_is_submitted_ahead_of_its_other_records() {
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        let mut ops = op(RGFX_OP_SUBMITTED, &[]);
        ops.extend(render_ops());
        assert_eq!(
            dec.decode(&device, &command_buffer_message(140, 70, &ops))
                .unwrap(),
            Ok(())
        );
        // The fake schedules a buffer as it is committed.
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SUBMITTED, 140, 70),
                (RGFX_EVT_CB_SCHEDULED, 140, 70)
            ]
        );
        let message = command_buffer_message(141, 71, &render_ops());
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SUBMITTED, 140, 70),
                (RGFX_EVT_CB_SCHEDULED, 140, 70),
                (RGFX_EVT_CB_SCHEDULED, 141, 71),
                (RGFX_EVT_CB_COMPLETE, 140, 70),
                (RGFX_EVT_CB_COMPLETE, 141, 71)
            ]
        );
    }

    /// Over a decoder of [`posting`], whose records it keeps posting there: the call-log mark at
    /// which each buffer's `CB_SUBMITTED` was posted, by buffer. Every call logged before the
    /// mark was made before the post.
    fn submitted_at(
        p: &Arc<FakePlatform>,
        dec: &mut GraphicsDecoder<FakePlatform>,
        posted: &Posted,
    ) -> Arc<Mutex<Vec<(u64, u64)>>> {
        let at = Arc::new(Mutex::new(Vec::new()));
        let (log, marks, posted) = (Arc::clone(p), Arc::clone(&at), Arc::clone(posted));
        dec.set_submitted_sink(Arc::new(move |m| {
            marks.lock().push((m.cb_obj_id, log.call_log().mark()));
            posted
                .lock()
                .push((m.header.r#type, m.cb_obj_id, m.header.seqno));
        }));
        at
    }

    /// The selectors called from `from` up to the post of buffer `cb_obj_id`'s `CB_SUBMITTED`,
    /// which `at` ([`submitted_at`]) holds.
    fn called_before_submitted(
        p: &FakePlatform,
        at: &Mutex<Vec<(u64, u64)>>,
        from: u64,
        cb_obj_id: u64,
    ) -> Vec<&'static str> {
        let (_, posted) = *at.lock().iter().find(|(cb, _)| *cb == cb_obj_id).unwrap();
        (p.call_log().since(from).into_iter())
            .filter(|c| c.seq < posted)
            .map(|c| c.sel)
            .collect()
    }

    /// With no scheduled sink, a buffer that asks and waits for no event gets no scheduled
    /// handler and is submitted as the host takes it, before it walks any op: its `SUBMITTED`
    /// ends the stream, as the bundle appends it at the commit, and the post comes ahead of the
    /// buffer's first encoder and its commit. One that waits for an event gets a scheduled
    /// handler, which holds its queue until it runs and posts the buffer's `CB_SUBMITTED` there,
    /// at its scheduling, after its commit (the fake schedules a buffer as it is committed).
    #[test]
    fn a_buffer_is_submitted_as_it_is_taken_unless_it_waits() {
        const ENCODER: &str = "renderCommandEncoderWithDescriptor:";
        let (p, mut dec, posted) = posting(false);
        let at = submitted_at(&p, &mut dec, &posted);
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let scheduled = |p: &FakePlatform, mark| {
            p.call_log()
                .sels_since(mark)
                .contains(&"addSubmissionHandler")
        };
        let mut ops = render_ops();
        ops.extend(op(RGFX_OP_SUBMITTED, &[]));
        let mark = p.call_log().mark();
        let message = command_buffer_message(150, 80, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert!(!scheduled(&p, mark));
        assert_eq!(*posted.lock(), [(RGFX_EVT_CB_SUBMITTED, 150, 80)]);
        let before = called_before_submitted(&p, &at, mark, 150);
        assert!(!before.contains(&ENCODER) && !before.contains(&"commit"));
        let all = p.call_log().sels_since(mark);
        assert!(all.contains(&ENCODER) && all.contains(&"commit"));
        let mut ops = event_op(RGFX_OP_WAIT_EVENT, 7, 1);
        ops.extend(render_ops());
        ops.extend(op(RGFX_OP_SUBMITTED, &[]));
        let mark = p.call_log().mark();
        let message = command_buffer_message(151, 81, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert!(scheduled(&p, mark));
        let before = called_before_submitted(&p, &at, mark, 151);
        assert!(before.contains(&ENCODER) && before.contains(&"commit"));
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SUBMITTED, 150, 80),
                (RGFX_EVT_CB_SUBMITTED, 151, 81),
                (RGFX_EVT_CB_COMPLETE, 150, 80),
                (RGFX_EVT_CB_COMPLETE, 151, 81)
            ]
        );
        // Its scheduling let the queue go: a later buffer is submitted as it is taken.
        let mut ops = render_ops();
        ops.extend(op(RGFX_OP_SUBMITTED, &[]));
        let mark = p.call_log().mark();
        let message = command_buffer_message(152, 82, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(
            posted.lock().last(),
            Some(&(RGFX_EVT_CB_SUBMITTED, 152, 82))
        );
        assert!(!called_before_submitted(&p, &at, mark, 152).contains(&ENCODER));
    }

    /// Even a wait the host saw reached counts as an event op for `ahead_at_decode`.
    /// A short wait keeps the queue held until the walk reports the malformed op.
    #[test]
    fn the_take_keeps_reached_and_unreadable_waits_distinct() {
        let reached = take(&event_op(RGFX_OP_WAIT_EVENT, 7, 3), |_| true, |_| true);
        assert!(reached.waits && !reached.pending_wait);
        let short = take(&op(RGFX_OP_WAIT_EVENT, &[]), |_| true, |_| true);
        assert!(short.waits && short.pending_wait);
    }

    /// The take asks of the compute states a stream sets, whether it uses an IOSurface or not,
    /// until the first that never ran: a stream that renders asks of none
    #[test]
    fn the_take_asks_of_a_stream_s_compute_states_until_one_never_ran() {
        use reims_vgpu_graphics::ops::render::RgfxOpSetPipelineState;

        let set = |state: u64| {
            let of = RgfxOpSetPipelineState {
                pipeline_obj_id: state,
            };
            op(RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, of.as_bytes())
        };
        let begin = || op(RGFX_OP_ENCODER_BEGIN_COMPUTE, &[]);
        let order = || op(RGFX_OP_SURFACE_ORDER, &[]);
        let look = |ops: &[Vec<u8>]| {
            let asked = std::cell::RefCell::new(Vec::new());
            let found = take(
                &ops.concat(),
                |_| true,
                |state| {
                    asked.borrow_mut().push(state);
                    state != 9
                },
            );
            assert!(found.work);
            (found.unrun, asked.into_inner())
        };
        assert_eq!(look(&[begin(), set(9)]), (true, vec![9]));
        assert_eq!(
            look(&[order(), op(RGFX_OP_ENCODER_BEGIN_RENDER, &[])]),
            (false, vec![])
        );
        let ran = [order(), begin(), set(7), set(8), set(0)];
        assert_eq!(look(&ran), (false, vec![7, 8]));
        let first = [order(), begin(), set(7), set(9), set(8)];
        assert_eq!(look(&first), (true, vec![7, 9]));
    }

    /// A compositor waits for the surface to leave the display. Where its shared event already
    /// reached the value, both the buffer and the next on its queue get their records at their
    /// takes. Both waits still reach the platform. One outstanding or private wait holds both.
    #[test]
    fn a_reached_shared_event_wait_leaves_the_queue_free() {
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        for (event, value, reached) in [(7, 4, true), (7, 5, false), (6, 0, false)] {
            let (p, mut dec, posted) = posting(true);
            create_events(&p, &mut dec, 4);
            let device = p.device();
            p.world().hold_submissions();
            let mark = p.call_log().mark();
            let mut waits = event_op(RGFX_OP_WAIT_EVENT, 7, 3);
            waits.extend(event_op(RGFX_OP_WAIT_EVENT, event, value));
            let asks = op(RGFX_OP_SUBMITTED, &[]);
            waits.extend(&asks);
            for (cb, seqno, ops) in [(150, 80, &waits), (151, 81, &asks)] {
                let message = command_buffer_message(cb, seqno, ops);
                assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            }
            let at_take = posted.lock().clone();
            p.world().release_submissions();
            let both = [
                (SUB, 150, 80),
                (SCHED, 150, 80),
                (SUB, 151, 81),
                (SCHED, 151, 81),
            ];
            assert_eq!(
                at_take,
                if reached { &both[..] } else { &[] },
                "{event} at {value}"
            );
            assert_eq!(*posted.lock(), both);
            let calls = p.call_log().sels_since(mark);
            assert_eq!(
                calls
                    .iter()
                    .filter(|&&s| s == "encodeWaitForEvent:value:")
                    .count(),
                2
            );
            p.world().complete_all(CompleteOn::Caller);
        }
    }

    /// A buffer that asks and waits for nothing but whose walk then faults is submitted and
    /// scheduled as it was taken, and fails at its completion, as Metal reports a command
    /// buffer's errors: the stand-in's `CB_COMPLETE`, its failure, follows. One the host cannot take, of a queue it
    /// does not hold, gets no `CB_SUBMITTED`.
    #[test]
    fn a_buffer_whose_walk_faults_is_submitted_then_fails() {
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        let mut ops = op(RGFX_OP_SUBMITTED, &[]);
        // A draw with no open encoder faults the walk.
        ops.extend(op(
            RGFX_OP_RENDER_DRAW_PRIMITIVES,
            RgfxOpDrawPrimitives {
                primitive_type: 3,
                vertex_start: 0,
                vertex_count: 3,
            }
            .as_bytes(),
        ));
        let message = command_buffer_message(160, 90, &ops);
        assert!(refusing(|| dec.decode(&device, &message)).is_err());
        assert!(dec.stand_in_for_failed(&device, &message).unwrap());
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SUBMITTED, 160, 90),
                (RGFX_EVT_CB_SCHEDULED, 160, 90),
                (RGFX_EVT_CB_COMPLETE, 160, 90)
            ]
        );
        let mut message = command_buffer_message(161, 91, &op(RGFX_OP_SUBMITTED, &[]));
        let (mut m, _) = RgfxCommandBuffer::read_from_prefix(&message).unwrap();
        m.queue_obj_id = 0x77;
        message[..size_of::<RgfxCommandBuffer>()].copy_from_slice(m.as_bytes());
        assert_eq!(
            dec.decode(&device, &message).unwrap(),
            Err(DecodeError::BadReference)
        );
        assert_eq!(posted.lock().len(), 3);
    }

    /// A `COMMAND_BUFFER` of queue 1 that draws and asks for its `CB_SUBMITTED`.
    fn asking(cb_obj_id: u64, seqno: u64) -> Vec<u8> {
        let mut ops = render_ops();
        ops.extend(op(RGFX_OP_SUBMITTED, &[]));
        command_buffer_message(cb_obj_id, seqno, &ops)
    }

    /// Answers `message`, of context 0's, on a doorbell's thread through `dec`'s decoders, each
    /// record it posts pushed onto `posted`, where `posts`, as the queue's ring takes it; whether
    /// it was answered.
    fn answer(
        dec: &GraphicsDecoder<FakePlatform>,
        message: &[u8],
        posted: &Posted,
        posts: bool,
    ) -> bool {
        let posted = Arc::clone(posted);
        dec.decoders()
            .answer_at_doorbell_unwanted(0, message, move |bytes| {
                if posts {
                    (posted.lock()).push(record_of(bytes));
                }
                posts
            })
    }

    /// The type, buffer and seqno of the `CB_SUBMITTED` or `CB_SCHEDULED` record `bytes`, as an
    /// answer on a doorbell's thread posts it: the two share a layout.
    fn record_of(bytes: &[u8]) -> (u32, u64, u64) {
        let m = RgfxCbScheduled::read_from_bytes(bytes).unwrap();
        (m.header.r#type, m.cb_obj_id, m.header.seqno)
    }

    #[test]
    fn a_glance_scans_only_the_surface_span_under_the_shared_locks() {
        let used = |block_offset| {
            let u = RgfxOpSurfaceUse {
                block_offset,
                cpu_gen: 7,
                flags: 1,
                reserved_14: 0,
            };
            op(RGFX_OP_SURFACE_USE, u.as_bytes())
        };
        let group = [used(32), used(64), used(32)].concat();
        let before = render_ops().repeat(32);
        let after = [render_ops(), op(RGFX_OP_SUBMITTED, &[])].concat();
        let ops = [before.as_slice(), &group, &after].concat();
        let glance = Glance::of(&ops);
        assert_eq!(glance.surface_ops, group.as_slice());
        assert_eq!(glance.used_blocks().collect::<Vec<_>>(), [32, 64, 32]);
        assert!(glance.asks);
        assert!(Glance::of(&before).surface_ops.is_empty());
        assert!(Glance::of(&[]).surface_ops.is_empty());
    }

    #[test]
    fn a_glance_observes_every_reachable_surface_even_in_a_split_or_short_stream() {
        let used = |block_offset| {
            let u = RgfxOpSurfaceUse {
                block_offset,
                ..RgfxOpSurfaceUse::default()
            };
            op(RGFX_OP_SURFACE_USE, u.as_bytes())
        };
        let ops = [
            op(RGFX_OP_ENCODER_END, &[]),
            used(5),
            op(RGFX_OP_SCHEDULED_WANTED, &[]),
            op(RGFX_OP_SURFACE_USE, &[]),
            op(RGFX_OP_WAIT_EVENT, &[]),
            used(7),
            op(RGFX_OP_SUBMITTED, &[]),
            vec![0; 8],
            used(9),
        ]
        .concat();
        // The zero-length header stops both scans. An in-range header
        // with a short body drops that body alone, as at the take.
        for end in 0..=ops.len() {
            let prefix = &ops[..end];
            let taken = take(prefix, |_| false, |_| true);
            let glance = Glance::of(prefix);
            assert_eq!(glance.asks, taken.asks);
            assert_eq!(glance.wanted, taken.wanted);
            assert_eq!(glance.waits, taken.waits);
            assert_eq!(glance.uses().collect::<Vec<_>>(), taken.uses);
        }
        assert_eq!(Glance::of(&ops).used_blocks().collect::<Vec<_>>(), [5, 7]);
    }

    /// The surfaces' checks are asked about every use a scan of the whole stream finds, and in its
    /// order, so that they refuse what they would refuse there: in each stream of up to five ops
    /// drawn from uses, one cut short, other ops, and headers that end the walk.
    #[test]
    fn a_glance_finds_the_uses_a_scan_of_the_whole_stream_does() {
        let used = |block_offset| RgfxOpSurfaceUse {
            block_offset,
            ..RgfxOpSurfaceUse::default()
        };
        let header = |len| {
            let tag = RGFX_OP_SURFACE_USE;
            (RgfxOpHeader { tag, flags: 0, len }).as_bytes().to_vec()
        };
        let pieces = [
            op(RGFX_OP_SURFACE_USE, used(5).as_bytes()),
            op(RGFX_OP_SURFACE_USE, used(7).as_bytes()),
            op(RGFX_OP_SURFACE_USE, &[]),
            op(RGFX_OP_ENCODER_END, &[]),
            op(0x0fff, &op(RGFX_OP_SURFACE_USE, used(9).as_bytes())),
            header(0),
            header(RGFX_OP_BODY_OFFSET + 4),
            header(1 << 20),
        ];
        let (mut streams, mut found) = (vec![Vec::new()], 0);
        for _ in 0..5 {
            let longer = |s: &Vec<u8>| pieces.each_ref().map(|piece| [&s[..], piece].concat());
            streams = streams.iter().flat_map(longer).collect();
            for ops in &streams {
                let whole: Vec<_> = op_bodies(ops)
                    .filter(|&(tag, _)| tag == RGFX_OP_SURFACE_USE)
                    .filter_map(|(_, body)| read::<RgfxOpSurfaceUse>(body))
                    .collect();
                assert_eq!(Glance::of(ops).uses().collect::<Vec<_>>(), whole, "{ops:?}");
                found += whole.len();
            }
        }
        assert!(found > 0);
    }

    /// What the answer on a doorbell's thread kept on queue 1, let go of; whether there was any.
    fn let_go_of_answer(dec: &GraphicsDecoder<FakePlatform>) -> bool {
        let counts = dec.queue_counts(1).unwrap();
        counts.answered.lock().drain(..).count() > 0
    }

    /// A buffer is answered on a doorbell's thread only where it gets its `CB_SUBMITTED` at its
    /// take and need wait for nothing: not without the ask, not where the ask is not its last op,
    /// not where it waits for an event or a
    /// buffer before it holds its queue, not on a queue its context does not hold, not while its
    /// queue holds [`TAKE_IN_FLIGHT_MAX`] command buffers made and not completed or an answered
    /// buffer not yet begun. Where it is, its `CB_SUBMITTED` and then its `CB_SCHEDULED` are posted
    /// there, no buffer before it owing its own, and what the answer took is kept on its queue;
    /// where it is not, nothing is.
    #[test]
    fn a_buffer_is_answered_at_the_doorbell_only_where_it_need_wait_for_nothing() {
        let (p, mut dec, posted) = posting(false);
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let answered = |dec: &GraphicsDecoder<FakePlatform>, message: &[u8]| {
            let before = posted.lock().len();
            let yes = answer(dec, message, &posted, true);
            assert_eq!(posted.lock().len(), before + 2 * usize::from(yes));
            assert_eq!(
                let_go_of_answer(dec),
                yes,
                "kept on its queue where answered"
            );
            yes
        };
        assert!(answered(&dec, &asking(170, 100)));
        assert!(posted.lock().ends_with(&[
            (RGFX_EVT_CB_SUBMITTED, 170, 100),
            (RGFX_EVT_CB_SCHEDULED, 170, 100)
        ]));
        let plain = command_buffer_message(171, 101, &render_ops());
        assert!(!answered(&dec, &plain), "no ask");
        // An ask that is not the stream's last op is left to the take, unread; a last op whose
        // body ends in an ask's bytes is read, and tells it apart.
        let mut first = op(RGFX_OP_SUBMITTED, &[]);
        first.extend(render_ops());
        let first = command_buffer_message(178, 108, &first);
        assert!(!answered(&dec, &first), "its ask is not its last op");
        let lookalike = RgfxOpHeader {
            tag: RGFX_OP_SUBMITTED,
            flags: 0,
            len: RGFX_OP_BODY_OFFSET,
        };
        let mut lookalike_ops = render_ops();
        lookalike_ops.extend(op(0x0fff, lookalike.as_bytes()));
        let lookalike = command_buffer_message(179, 109, &lookalike_ops);
        assert!(ends_in_ask(&lookalike_ops), "the bytes read as an ask");
        assert!(
            !answered(&dec, &lookalike),
            "an op's body that ends in an ask's bytes"
        );
        let mut waits = event_op(RGFX_OP_WAIT_EVENT, 7, 1);
        waits.extend(op(RGFX_OP_SUBMITTED, &[]));
        let waits = command_buffer_message(172, 102, &waits);
        assert!(!answered(&dec, &waits), "waits for an event");
        // A buffer of queue 1 that waits, not yet scheduled, holds the queue.
        let held = Arc::clone(&dec.queue_counts(1).unwrap().held);
        held.fetch_add(1, Ordering::AcqRel);
        assert!(!answered(&dec, &asking(173, 103)), "behind a held buffer");
        held.fetch_sub(1, Ordering::AcqRel);
        assert!(answered(&dec, &asking(173, 103)));
        let other = dec
            .decoders()
            .answer_at_doorbell_unwanted(9, &asking(174, 104), |_| true);
        assert!(!other, "another context's queue");
        for cb in 0..TAKE_IN_FLIGHT_MAX as u64 {
            let message = command_buffer_message(200 + cb, 200 + cb, &render_ops());
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        }
        assert!(!answered(&dec, &asking(175, 105)), "its queue is full");
        p.world().complete_all(CompleteOn::Caller);
        posted.lock().clear();
        assert!(answer(&dec, &asking(175, 105), &posted, true));
        assert!(
            !answer(&dec, &asking(176, 106), &posted, true),
            "an answered buffer not yet begun"
        );
        assert!(let_go_of_answer(&dec));
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SUBMITTED, 175, 105),
                (RGFX_EVT_CB_SCHEDULED, 175, 105)
            ]
        );
    }

    /// A buffer that uses a block whose `SURFACE_PAGES` the surface worker is still carrying out
    /// is not answered on a doorbell's thread, with nothing taken, wherever in its stream it uses
    /// it, while another block's does not hold it; once its block is settled it is.
    #[test]
    fn a_buffer_using_a_block_still_being_made_is_not_answered_at_the_doorbell() {
        let (p, mut dec, posted) = posting(false);
        create_events(&p, &mut dec, 0);
        const BLOCK: u64 = 0x5_0000;
        let used = |block_offset| {
            let used = RgfxOpSurfaceUse {
                block_offset,
                ..RgfxOpSurfaceUse::default()
            };
            op(RGFX_OP_SURFACE_USE, used.as_bytes())
        };
        let (block, settled) = (used(BLOCK), used(BLOCK + 0x2_0000));
        let (draw, ask) = (render_ops(), op(RGFX_OP_SUBMITTED, &[]));
        let message = command_buffer_message(180, 110, &[&block[..], &draw, &ask].concat());
        let settle = dec.begin_surface_pages(BLOCK);
        for ops in [
            [&block[..], &draw, &draw],
            [&draw, &block, &draw],
            [&draw, &draw, &block],
            [&settled, &block, &settled],
            [&settled, &draw, &block],
            [&block, &draw, &settled],
        ] {
            let message = command_buffer_message(180, 110, &[&ops.concat()[..], &ask].concat());
            assert!(
                !answer(&dec, &message, &posted, true),
                "its block is unsettled"
            );
            assert!(!let_go_of_answer(&dec), "nothing taken");
        }
        drop(settle);
        let other = dec.begin_surface_pages(BLOCK + 0x1_0000);
        assert!(answer(&dec, &message, &posted, true), "another block's");
        assert!(let_go_of_answer(&dec));
        drop(other);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SUBMITTED, 180, 110),
                (RGFX_EVT_CB_SCHEDULED, 180, 110)
            ]
        );
    }

    /// A buffer answered on a doorbell's thread calls nothing of the platform's there, and its
    /// begin takes what the answer took: it makes the calls a decode makes, and gets its
    /// `CB_SUBMITTED` and `CB_SCHEDULED` once each, the answer's, or its begin's where the answer
    /// found the ring busy.
    #[test]
    fn a_buffer_answered_at_the_doorbell_is_carried_out_as_one_decoded() {
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        let mark = p.call_log().mark();
        assert_eq!(dec.decode(&device, &asking(180, 110)).unwrap(), Ok(()));
        let decoded = p.call_log().sels_since(mark);
        p.world().complete_all(CompleteOn::Caller);
        posted.lock().clear();

        for (cb, seqno, posts) in [(181, 111, true), (182, 112, false)] {
            let message = asking(cb, seqno);
            let mark = p.call_log().mark();
            assert!(answer(&dec, &message, &posted, posts));
            assert!(p.call_log().sels_since(mark).is_empty(), "a platform call");
            let begun = dec
                .begin_taken(&device, &message, Some(1), false)
                .unwrap()
                .unwrap();
            assert!(!let_go_of_answer(&dec), "the begin took the answer");
            assert_eq!(
                dec.finish_command_buffer(&device, &message, begun).unwrap(),
                Ok(())
            );
            assert_eq!(p.call_log().sels_since(mark), decoded);
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(
                *posted.lock(),
                [
                    (RGFX_EVT_CB_SUBMITTED, cb, seqno),
                    (RGFX_EVT_CB_SCHEDULED, cb, seqno),
                    (RGFX_EVT_CB_COMPLETE, cb, seqno)
                ],
                "the answer posted it: {posts}"
            );
            posted.lock().clear();
        }
    }

    /// A buffer that asks, behind one of its queue that does not and that no thread has taken, is
    /// answered on a doorbell's thread with it, calling nothing of the platform's: its
    /// `CB_SUBMITTED` alone, as the one ahead owes its `CB_SCHEDULED`. Each begin takes its own
    /// place, so the platform sees the calls it makes for two taken as any, in ring order, and each
    /// gets its other records after as those do, where the one ahead faults too. Where the one
    /// ahead would wait at its take, for an event, or the queue has room for one buffer alone,
    /// neither is answered, with nothing taken; and one let go of takes the one behind it along.
    #[test]
    fn a_buffer_is_answered_at_the_doorbell_behind_one_that_does_not_ask() {
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let plain = |cb: u64| command_buffer_message(cb, cb, &render_ops());
        let answer = |dec: &GraphicsDecoder<FakePlatform>, messages: &[&[u8]]| {
            let posted = Arc::clone(&posted);
            dec.decoders().answer_at_doorbell(
                0,
                messages,
                move |bytes| {
                    posted.lock().push(record_of(bytes));
                    true
                },
                |_| {},
            )
        };
        // Carries `message` out as its queue's thread does, a stand-in for it where its walk
        // faults; whether it did.
        let carry_out = |dec: &mut GraphicsDecoder<FakePlatform>, message: &[u8]| {
            let begun = dec
                .begin_taken(&device, message, Some(1), false)
                .unwrap()
                .unwrap();
            let faulted = refusing(|| dec.finish_command_buffer(&device, message, begun)).is_err();
            if faulted {
                assert!(dec.stand_in_for_failed(&device, message).unwrap());
            }
            dec.end_message();
            faulted
        };
        // The one ahead a draw in a pass, then a draw with no encoder open, whose walk faults.
        let faulty = op(
            RGFX_OP_RENDER_DRAW_PRIMITIVES,
            RgfxOpDrawPrimitives {
                primitive_type: 3,
                vertex_start: 0,
                vertex_count: 3,
            }
            .as_bytes(),
        );
        for (at, ahead, faults) in [(100, render_ops(), false), (110, faulty, true)] {
            let messages = |cb: u64| {
                [
                    command_buffer_message(cb, cb, &ahead),
                    asking(cb + 1, cb + 1),
                ]
            };
            let mark = p.call_log().mark();
            for (n, message) in messages(at).iter().enumerate() {
                assert_eq!(carry_out(&mut dec, message), faults && n == 0);
            }
            let taken = p.call_log().sels_since(mark);
            p.world().complete_all(CompleteOn::Caller);
            let mut records = std::mem::take(&mut *posted.lock());
            records.retain(|r| r.0 != SUB);
            records
                .iter_mut()
                .for_each(|r| (r.1, r.2) = (r.1 + 2, r.2 + 2));

            let messages = messages(at + 2);
            let mark = p.call_log().mark();
            assert_eq!(answer(&dec, &[&messages[0], &messages[1]]), Ok(2));
            assert!(p.call_log().sels_since(mark).is_empty(), "a platform call");
            assert_eq!(*posted.lock(), [(SUB, at + 3, at + 3)]);
            for (n, message) in messages.iter().enumerate() {
                assert_eq!(carry_out(&mut dec, message), faults && n == 0);
            }
            assert!(!let_go_of_answer(&dec), "the begins took the places");
            assert_eq!(p.call_log().sels_since(mark), taken);
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(posted.lock()[0], (SUB, at + 3, at + 3));
            assert_eq!(
                posted.lock()[1..],
                records,
                "the one ahead faults: {faults}"
            );
            posted.lock().clear();
        }

        let mut waits = event_op(RGFX_OP_WAIT_EVENT, 7, 1);
        waits.extend(render_ops());
        let waits = command_buffer_message(124, 124, &waits);
        let refused = answer(&dec, &[&waits, &asking(125, 125)]);
        assert_eq!(refused, Err(trip::Count::AskEvent));
        assert!(!let_go_of_answer(&dec), "nothing taken");
        let in_flight = Arc::clone(&dec.queue_counts(1).unwrap().in_flight);
        in_flight.fetch_add(TAKE_IN_FLIGHT_MAX - 1, Ordering::AcqRel);
        let refused = answer(&dec, &[&plain(124), &asking(125, 125)]);
        assert_eq!(refused, Err(trip::Count::AskQueue));
        in_flight.fetch_sub(TAKE_IN_FLIGHT_MAX - 1, Ordering::AcqRel);
        assert!(posted.lock().is_empty() && !let_go_of_answer(&dec));

        // The guest rewrote the one ahead: neither place is kept for another buffer.
        assert_eq!(answer(&dec, &[&plain(124), &asking(125, 125)]), Ok(2));
        assert!(!carry_out(&mut dec, &plain(126)));
        assert!(!let_go_of_answer(&dec), "let go of together");
    }

    /// A buffer its queue's thread takes gets its place among the queue's before the rest of its
    /// begin, calling nothing of the platform's, and its `CB_SUBMITTED` and `CB_SCHEDULED` where it
    /// asks, posted once. While it is begun the one behind it is answered on a doorbell's thread,
    /// with its `CB_SUBMITTED` alone, as the first may owe its `CB_SCHEDULED`, and no other behind
    /// that. Each begin takes its own place, so the platform sees the calls it makes for two begun
    /// as any, in ring order. One answered before its take keeps that answer; one that would wait
    /// at its begin is left to it, with nothing taken.
    #[test]
    fn a_buffer_gets_its_place_as_its_queues_thread_takes_it() {
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let plain = |cb: u64| command_buffer_message(cb, cb, &render_ops());
        let place = |dec: &GraphicsDecoder<FakePlatform>, message: &[u8]| {
            let posted = Arc::clone(&posted);
            let post = move |bytes: &[u8]| {
                posted.lock().push(record_of(bytes));
                true
            };
            dec.decoders().place_at_take(0, message, post, |_| {})
        };
        let carry_out = |dec: &mut GraphicsDecoder<FakePlatform>, message: &[u8]| {
            let begun = (dec.begin_taken(&device, message, Some(1), false))
                .unwrap()
                .unwrap();
            let done = dec.finish_command_buffer(&device, message, begun);
            assert_eq!(done.unwrap(), Ok(()));
            dec.end_message();
        };

        let mark = p.call_log().mark();
        for message in [plain(100), asking(101, 101)] {
            carry_out(&mut dec, &message);
        }
        let taken = p.call_log().sels_since(mark);
        p.world().complete_all(CompleteOn::Caller);
        posted.lock().clear();

        let messages = [plain(102), asking(103, 103)];
        let mark = p.call_log().mark();
        assert!(place(&dec, &messages[0]));
        assert!(posted.lock().is_empty(), "it asks for nothing");
        assert!(answer(&dec, &messages[1], &posted, true));
        assert_eq!(*posted.lock(), [(SUB, 103, 103)]);
        assert!(!answer(&dec, &asking(104, 104), &posted, true));
        assert!(p.call_log().sels_since(mark).is_empty(), "a platform call");
        for message in &messages {
            assert!(place(&dec, message), "it has its place");
            carry_out(&mut dec, message);
        }
        assert!(!let_go_of_answer(&dec), "the begins took the places");
        assert_eq!(p.call_log().sels_since(mark), taken);
        p.world().complete_all(CompleteOn::Caller);
        let of = |cb: u64| -> Vec<u32> {
            (posted.lock().iter())
                .filter_map(|r| (r.1 == cb).then_some(r.0))
                .collect()
        };
        assert_eq!(
            of(102),
            [SCHED, RGFX_EVT_CB_COMPLETE],
            "it asks for nothing"
        );
        assert_eq!(of(103), [SUB, SCHED, RGFX_EVT_CB_COMPLETE]);
        let at = |cb: u64| (posted.lock().iter()).position(|r| (r.0, r.1) == (SCHED, cb));
        assert!(at(102) < at(103), "scheduled in the queue's order");
        posted.lock().clear();

        // One that asks: answered here, before its begin, and once.
        assert!(place(&dec, &asking(105, 105)));
        assert_eq!(*posted.lock(), [(SUB, 105, 105), (SCHED, 105, 105)]);
        carry_out(&mut dec, &asking(105, 105));
        assert_eq!(posted.lock().len(), 2);
        p.world().complete_all(CompleteOn::Caller);

        // Behind one whose begin stands in the platform's `commandBuffer`, which counts nothing
        // of it yet: the same.
        posted.lock().clear();
        let held = HeldCall::new();
        p.script().push("commandBuffer", Step::Hold(held.clone()));
        assert!(place(&dec, &plain(106)));
        let mut sender = dec.decoders().sender(Some(0), dec.sinks.clone());
        let message = plain(106);
        std::thread::scope(|s| {
            s.spawn(|| {
                let begun = (sender.begin_taken(&device, &message, Some(1), false))
                    .unwrap()
                    .unwrap();
                let done = sender.finish_command_buffer(&device, &message, begun);
                assert_eq!(done.unwrap(), Ok(()));
                // Its turn passes, which the buffer behind it waits for.
                sender.end_message();
            });
            assert!(held.reached(std::time::Duration::from_secs(60)));
            // The call is let go before anything fails, as the scope waits for its thread.
            let next = answer(&dec, &asking(107, 107), &posted, true);
            let behind = answer(&dec, &asking(108, 108), &posted, true);
            let records = posted.lock().clone();
            held.open();
            assert!(next && !behind);
            assert_eq!(records, [(SUB, 107, 107)], "its CB_SCHEDULED alone waits");
        });
        carry_out(&mut dec, &asking(107, 107));
        p.world().complete_all(CompleteOn::Caller);
        assert!(at(106) < at(107), "scheduled in the queue's order");

        // Left to the begin: a wait for an event, a held queue.
        let mut waits = event_op(RGFX_OP_WAIT_EVENT, 7, 1);
        waits.extend(render_ops());
        assert!(!place(&dec, &command_buffer_message(109, 109, &waits)));
        let held = Arc::clone(&dec.queue_counts(1).unwrap().held);
        held.fetch_add(1, Ordering::AcqRel);
        assert!(!place(&dec, &plain(110)), "behind a held buffer");
        held.fetch_sub(1, Ordering::AcqRel);
        assert!(!let_go_of_answer(&dec), "nothing taken");
    }

    /// Every order of a queue's takes, places, begins and answers on a doorbell's thread keeps the
    /// queue's records right, for three buffers that each ask for their `CB_SUBMITTED` or do not:
    /// one that asks gets one `CB_SUBMITTED` and one that does not gets none, each gets its
    /// `CB_SCHEDULED` after that and then its `CB_COMPLETE`, each once, each kind's records come in
    /// the buffers' order, and nothing taken for one is left. Each doorbell comes, or finds the
    /// queue's completion ring full, or does not come (or finds a lock held, which is the same):
    /// before a take, as the claim is let go, while the begin stands in the platform's
    /// `commandBuffer`, once it is begun, and once it is committed. The claim is let go as the
    /// device lets it go (`reims_vgpu_graphics::QueueClaim`).
    #[test]
    fn every_order_of_places_begins_and_answers_keeps_a_queues_records() {
        const BUFFERS: usize = 3;
        /// The choices of one run, and how many each step had: the next run is the next of them.
        #[derive(Default)]
        struct Choices(Vec<(usize, usize)>, usize);
        impl Choices {
            fn of(&mut self, n: usize) -> usize {
                if self.1 == self.0.len() {
                    self.0.push((0, n));
                }
                self.1 += 1;
                self.0[self.1 - 1].0
            }
            fn next(&mut self) -> bool {
                self.1 = 0;
                while let Some((at, n)) = self.0.pop() {
                    if at + 1 < n {
                        self.0.push((at + 1, n));
                        return true;
                    }
                }
                false
            }
        }
        /// The queue's ring as the device keeps it: how many of its buffers were taken, and how
        /// many have a place given at a doorbell.
        struct Ring {
            buffers: [(Vec<u8>, bool); BUFFERS],
            taken: usize,
            placed: usize,
        }
        /// A doorbell's thread with the claim free, or this thread as it lets it go.
        fn doorbell(
            c: &mut Choices,
            ring: &mut Ring,
            dec: &GraphicsDecoder<FakePlatform>,
            posted: &Posted,
        ) {
            let i = ring.taken;
            if ring.placed > i {
                return;
            }
            // The device offers the next one that asks, with those ahead of it.
            let ahead = ring.buffers[i..].iter().position(|b| b.1);
            let Some(ahead) = ahead.filter(|&n| n < DOORBELL_BUFFERS) else {
                return;
            };
            let room = match c.of(3) {
                0 => return,
                way => way == 1,
            };
            let offered: Vec<&[u8]> = (ring.buffers[i..=i + ahead].iter())
                .map(|b| b.0.as_slice())
                .collect();
            let post = push(posted, room);
            let yes = (dec.decoders()).answer_at_doorbell(0, &offered, post, |_| {});
            ring.placed = i + yes.unwrap_or(0);
        }
        fn push(posted: &Posted, room: bool) -> impl FnMut(&[u8]) -> bool {
            let posted = Arc::clone(posted);
            move |bytes| {
                if room {
                    posted.lock().push(record_of(bytes));
                }
                room
            }
        }

        let (p, dec, posted) = posting(true);
        let (mut runs, mut answered, mut seqno) = (0, 0, 1000);
        for kinds in 0..1 << BUFFERS {
            let mut choices = Choices::default();
            loop {
                let c = &mut choices;
                let first = seqno;
                seqno += BUFFERS as u64;
                let mut ring = Ring {
                    buffers: std::array::from_fn(|i| {
                        let (at, asks) = (first + i as u64, kinds >> i & 1 == 1);
                        let message = match asks {
                            true => asking(at, at),
                            false => command_buffer_message(at, at, &render_ops()),
                        };
                        (message, asks)
                    }),
                    taken: 0,
                    placed: 0,
                };
                for i in 0..BUFFERS {
                    doorbell(c, &mut ring, &dec, &posted);
                    let (message, asks) = ring.buffers[i].clone();
                    ring.taken = i + 1;
                    let room = ring.placed > i || !asks || c.of(2) == 0;
                    let post = push(&posted, room);
                    let free = (dec.decoders()).place_at_take(0, &message, post, |_| {});
                    if free {
                        doorbell(c, &mut ring, &dec, &posted);
                    }
                    let mut service = dec.decoders().sender(Some(0), dec.sinks.clone());
                    let begin = |service: &mut GraphicsDecoder<FakePlatform>| {
                        let begun = service.begin_taken(&p.device(), &message, Some(1), false);
                        begun.unwrap().unwrap()
                    };
                    let begun = if free && ring.placed <= i + 1 && c.of(2) == 1 {
                        let held = HeldCall::new();
                        p.script().push("commandBuffer", Step::Hold(held.clone()));
                        std::thread::scope(|s| {
                            let begins = s.spawn(|| begin(&mut service));
                            assert!(held.reached(std::time::Duration::from_secs(60)));
                            doorbell(c, &mut ring, &dec, &posted);
                            held.open();
                            begins.join().unwrap()
                        })
                    } else {
                        begin(&mut service)
                    };
                    doorbell(c, &mut ring, &dec, &posted);
                    let done = service.finish_command_buffer(&p.device(), &message, begun);
                    assert_eq!(done.unwrap(), Ok(()));
                    service.end_message();
                    doorbell(c, &mut ring, &dec, &posted);
                }
                p.world().complete_all(CompleteOn::Caller);

                let records = std::mem::take(&mut *posted.lock());
                let of = |kind: u32| -> Vec<u64> {
                    let all = records.iter().filter(|r| r.0 == kind);
                    all.map(|r| r.1 - first).collect()
                };
                let all: Vec<u64> = (0..BUFFERS as u64).collect();
                let ask: Vec<u64> = all
                    .iter()
                    .copied()
                    .filter(|i| kinds >> i & 1 == 1)
                    .collect();
                let why = || format!("kinds {kinds:03b}, choices {:?}: {records:?}", choices.0);
                assert_eq!(of(RGFX_EVT_CB_SUBMITTED), ask, "{}", why());
                assert_eq!(of(RGFX_EVT_CB_SCHEDULED), all, "{}", why());
                assert_eq!(of(RGFX_EVT_CB_COMPLETE), all, "{}", why());
                for i in all {
                    let mine = records.iter().filter(|r| r.1 == first + i);
                    let mine: Vec<u32> = mine.map(|r| r.0).collect();
                    let order = [
                        RGFX_EVT_CB_SUBMITTED,
                        RGFX_EVT_CB_SCHEDULED,
                        RGFX_EVT_CB_COMPLETE,
                    ];
                    let skip = usize::from(kinds >> i & 1 == 0);
                    assert_eq!(mine, order[skip..], "{}", why());
                }
                assert!(!let_go_of_answer(&dec), "left on the queue: {}", why());
                assert_eq!(dec.shared.sequencer.out(), 0, "a ticket left: {}", why());
                runs += 1;
                answered += usize::from(ring.placed > 0);
                if !choices.next() {
                    break;
                }
            }
        }
        assert!(
            runs > 1000 && answered > runs / 4,
            "{runs} runs, {answered} answered"
        );
    }

    /// A buffer whose begin fails gets no answer ahead of that failure: one that names no queue of
    /// its context's, or an object that is none, one whose stream is cut short, and one of a
    /// context closed have no place at their take, with nothing posted, and the begin then fails as
    /// it does with no place asked for.
    #[test]
    fn a_buffer_whose_begin_fails_is_not_answered_before_it() {
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let on = |queue: u64| {
            let mut message = asking(120, 120);
            let (mut m, _) = RgfxCommandBuffer::read_from_prefix(&message).unwrap();
            m.queue_obj_id = queue;
            message[..size_of::<RgfxCommandBuffer>()].copy_from_slice(m.as_bytes());
            message
        };
        // Its op bytes say more than came.
        let mut cut = asking(120, 120);
        let (mut m, _) = RgfxCommandBuffer::read_from_prefix(&cut).unwrap();
        m.op_bytes += 64;
        cut[..size_of::<RgfxCommandBuffer>()].copy_from_slice(m.as_bytes());
        for (message, fails) in [
            (on(0x77), DecodeError::BadReference),
            (on(7), DecodeError::BadReference),
            (cut, DecodeError::Malformed),
        ] {
            let sink = Arc::clone(&posted);
            let post = move |bytes: &[u8]| {
                sink.lock().push(record_of(bytes));
                true
            };
            let placed = (dec.decoders()).place_at_take(0, &message, post, |_| {});
            assert!(!placed, "{fails:?}");
            assert!(posted.lock().is_empty() && !let_go_of_answer(&dec));
            let queue = read::<RgfxCommandBuffer>(&message).map(|m| m.queue_obj_id);
            let begun = dec.begin_taken(&device, &message, queue, false).unwrap();
            assert_eq!(begun.err(), Some(fails));
            dec.end_message();
            assert!(posted.lock().is_empty(), "no answer with the failure");
        }
        let closed = (dec.decoders()).place_at_take(9, &asking(121, 121), |_| true, |_| {});
        assert!(!closed, "a context the host holds nothing of");
    }

    /// A buffer that asks for its `CB_SUBMITTED` and waits for nothing gets its `CB_SCHEDULED`
    /// right after it as the host takes it, before its walk and its commit, with no submission
    /// handler, though the platform holds its submission. One that does not ask gets its record
    /// at its scheduling, from its submission handler, and an asking buffer behind it then gets
    /// its `CB_SUBMITTED` at its take and its `CB_SCHEDULED` at its scheduling, after the one
    /// before it. So does one behind a buffer that waits for an event; once nothing before it owes
    /// its record, an asking buffer's goes at its take again.
    #[test]
    fn a_buffer_answered_at_its_take_is_scheduled_there() {
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        const ENCODER: &str = "renderCommandEncoderWithDescriptor:";
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        create_events(&p, &mut dec, 0);
        // The call-log mark at each `CB_SCHEDULED`'s post: every call logged before it was made
        // before the post.
        let at = Arc::new(Mutex::new(Vec::new()));
        let (log, marks, sink) = (Arc::clone(&p), Arc::clone(&at), Arc::clone(&posted));
        dec.set_scheduled_sink(Arc::new(move |m| {
            marks.lock().push((m.cb_obj_id, log.call_log().mark()));
            (sink.lock()).push((m.header.r#type, m.cb_obj_id, m.header.seqno));
        }));
        let before_scheduled = |from: u64, cb_obj_id: u64| -> Vec<&'static str> {
            let (_, posted) = *at.lock().iter().find(|(cb, _)| *cb == cb_obj_id).unwrap();
            (p.call_log().since(from).into_iter())
                .filter(|c| c.seq < posted)
                .map(|c| c.sel)
                .collect()
        };
        let mut asks = render_ops();
        asks.extend(op(RGFX_OP_SUBMITTED, &[]));
        p.world().hold_submissions();
        let mark = p.call_log().mark();
        let message = command_buffer_message(161, 91, &asks);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let before = before_scheduled(mark, 161);
        assert!(!before.contains(&ENCODER) && !before.contains(&"commit"));
        let sels = p.call_log().sels_since(mark);
        assert!(sels.contains(&"commit") && !sels.contains(&"addSubmissionHandler"));
        assert_eq!(
            *posted.lock(),
            [(SUB, 161, 91), (SCHED, 161, 91)],
            "at its take, the platform holding it"
        );
        posted.lock().clear();
        for (cb, seqno, ops) in [(160, 90, render_ops()), (165, 95, asks.clone())] {
            let mark = p.call_log().mark();
            let message = command_buffer_message(cb, seqno, &ops);
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            let sels = p.call_log().sels_since(mark);
            assert!(
                sels.contains(&"addSubmissionHandler"),
                "{cb} has no submission handler"
            );
        }
        assert_eq!(
            *posted.lock(),
            [(SUB, 165, 95)],
            "the plain buffer's record waits for its scheduling, and so the next one's"
        );
        p.world().release_submissions();
        assert_eq!(
            posted.lock()[1..],
            [(SCHED, 160, 90), (SCHED, 165, 95)],
            "each at its scheduling, in their order"
        );
        posted.lock().clear();

        p.world().hold_submissions();
        let mut waits = event_op(RGFX_OP_WAIT_EVENT, 7, 1);
        waits.extend(render_ops());
        let mark = p.call_log().mark();
        let message = command_buffer_message(162, 92, &waits);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert!(
            p.call_log()
                .sels_since(mark)
                .contains(&"addSubmissionHandler")
        );
        let message = command_buffer_message(163, 93, &asks);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert!(posted.lock().is_empty(), "the wait holds both");
        p.world().release_submissions();
        assert_eq!(
            *posted.lock(),
            [(SCHED, 162, 92), (SUB, 163, 93), (SCHED, 163, 93)],
            "each at its scheduling, in their order"
        );
        let line = Arc::clone(&dec.queue_counts(1).unwrap().line);
        assert!(!line.owes());
        let message = command_buffer_message(164, 94, &asks);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(
            posted.lock()[3..],
            [(SUB, 164, 94), (SCHED, 164, 94)],
            "at its take"
        );
        p.world().complete_all(CompleteOn::Caller);
        assert!(!line.owes());
    }

    /// An ask of a buffer behind others that owe their `CB_SCHEDULED`, the platform holding every
    /// submission, posts theirs in the queue's order, then its own. The one among them that asked
    /// for its `CB_SUBMITTED` got that at its take, so it comes ahead of its `CB_SCHEDULED`, on
    /// the ring as at the guest; and no ticket stays out, each buffer's place being taken by its
    /// commit. The submissions then post nothing again.
    #[test]
    fn an_ask_keeps_a_submitted_record_ahead_of_its_scheduled() {
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        p.world().hold_submissions();
        let plain = |cb, seqno| command_buffer_message(cb, seqno, &render_ops());
        for message in [plain(200, 130), asking(201, 131), plain(202, 132)] {
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        }
        assert_eq!(*posted.lock(), [(SUB, 201, 131)], "at its take");
        dec.ask_scheduled(1, 132, 202);
        let records = [
            (SUB, 201, 131),
            (SCHED, 200, 130),
            (SCHED, 201, 131),
            (SCHED, 202, 132),
        ];
        assert_eq!(*posted.lock(), records);
        dec.end_message();
        assert_eq!(dec.shared.sequencer.out(), 0, "no ticket stays out");
        p.world().release_submissions();
        assert_eq!(*posted.lock(), records, "posted once");
        p.world().complete_all(CompleteOn::Caller);
        assert!(!dec.queue_counts(1).unwrap().line.owes());
    }

    /// An answer on a doorbell's thread posts the buffer's `CB_SCHEDULED` after its
    /// `CB_SUBMITTED` where no buffer begun before it on its queue owes its own, and the buffer's
    /// take posts neither again and adds no submission handler. Where one is owed, the answer
    /// posts the `CB_SUBMITTED` alone, and so does the take while it is still owed; the
    /// buffer's `CB_SCHEDULED` then goes at its scheduling.
    #[test]
    fn an_answer_at_the_doorbell_schedules_where_nothing_before_is_owed() {
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        let (p, mut dec, posted) = posting(true);
        let device = p.device();
        let message = asking(185, 115);
        assert!(answer(&dec, &message, &posted, true));
        assert_eq!(*posted.lock(), [(SUB, 185, 115), (SCHED, 185, 115)]);
        let mark = p.call_log().mark();
        let begun = dec
            .begin_taken(&device, &message, Some(1), false)
            .unwrap()
            .unwrap();
        assert_eq!(
            dec.finish_command_buffer(&device, &message, begun).unwrap(),
            Ok(())
        );
        dec.end_message();
        assert_eq!(posted.lock().len(), 2, "each posted once");
        assert!(
            !p.call_log()
                .sels_since(mark)
                .contains(&"addSubmissionHandler")
        );

        // A record owed by a buffer before it.
        let line = Arc::clone(&dec.queue_counts(1).unwrap().line);
        line.owed.fetch_add(1, Ordering::AcqRel);
        let message = asking(186, 116);
        assert!(answer(&dec, &message, &posted, true));
        assert_eq!(posted.lock()[2..], [(SUB, 186, 116)]);
        let begun = dec
            .begin_taken(&device, &message, Some(1), false)
            .unwrap()
            .unwrap();
        assert_eq!(posted.lock().len(), 3, "still owed at its take");
        line.owed.fetch_sub(1, Ordering::AcqRel);
        assert_eq!(
            dec.finish_command_buffer(&device, &message, begun).unwrap(),
            Ok(())
        );
        dec.end_message();
        // The fake schedules a buffer as it is committed.
        assert_eq!(posted.lock()[2..], [(SUB, 186, 116), (SCHED, 186, 116)]);
        assert!(!line.owes());
        p.world().complete_all(CompleteOn::Caller);
    }

    /// What an answer on a doorbell's thread took is let go of where the buffer is never begun
    /// after it: at the decoder's reset, which closes its context, its ticket given back, so a
    /// buffer begun after the reset is not held up by it; and, where the answer outlived a reset
    /// of the device, at the buffer's begin, which takes it not.
    #[test]
    fn a_reset_between_an_answer_and_its_begin_lets_the_answer_go() {
        let (p, mut dec, posted) = posting(false);
        let sequencer = Arc::clone(&dec.shared.sequencer);
        assert!(answer(&dec, &asking(190, 120), &posted, true));
        assert_eq!(sequencer.out(), 1, "the answer's ticket");
        dec.end_message();
        dec.reset(&p.device());
        assert_eq!(sequencer.out(), 0, "given back at the reset");

        let (p, mut dec, posted) = posting(false);
        let device = p.device();
        let sequencer = Arc::clone(&dec.shared.sequencer);
        assert!(answer(&dec, &asking(191, 121), &posted, true));
        dec.shared.closed.forget_all();
        let begun = dec
            .begin_taken(&device, &asking(191, 121), Some(1), false)
            .unwrap()
            .unwrap();
        assert!(!let_go_of_answer(&dec), "taken off its queue");
        assert_eq!(
            sequencer.out(),
            1,
            "the begin's own ticket, not the answer's"
        );
        assert_eq!(
            dec.finish_command_buffer(&device, &asking(191, 121), begun)
                .unwrap(),
            Ok(())
        );
        assert_eq!(sequencer.out(), 0);
    }

    /// A buffer answered on a doorbell's thread whose context closes before its begin gives its
    /// ticket in the commit order back as the close takes the context's tables out
    /// ([`GraphicsDecoder::close_tables`]), before the close worker lets go of its objects
    /// (`Closed::let_go`): a commit marked after the ticket that is ordered after every
    /// context's, one of no context, waits for nothing of the closed context's.
    #[test]
    fn a_close_gives_an_unbegun_answer_s_ticket_back_as_it_takes_the_tables() {
        let (p, mut dec, posted) = posting(false);
        let sequencer = Arc::clone(&dec.shared.sequencer);
        assert!(answer(&dec, &asking(192, 122), &posted, true));
        assert_eq!(sequencer.out(), 1, "the answer's ticket");
        let after = sequencer.mark();
        dec.end_message();
        let (dropped, closed) = dec.close_tables(&p.device(), 0);
        assert!(dropped > 0, "the context's objects, its queue among them");
        assert_eq!(
            sequencer.out(),
            0,
            "given back before its objects are let go of"
        );
        sequencer.wait_for(None, after, &dec.shared.commit_cancel);
        closed.let_go();
        assert_eq!(sequencer.out(), 0);
    }

    /// A command buffer begun after another's answer on a doorbell's thread, on another queue, is
    /// committed after the answered buffer, which is begun only after it: the answer's ticket in
    /// the commit order holds it, as the ticket of one answered at its begin would.
    #[test]
    fn a_buffer_begun_after_an_answer_is_committed_after_the_answered_buffer() {
        let (p, mut dec, posted) = posting(false);
        let device = p.device();
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 6,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let sinks = dec.sinks.clone();
        let sequencer = Arc::clone(&dec.shared.sequencer);
        let mut first = dec.sender(Some(0), sinks.clone());
        let mut second = dec.sender(Some(0), sinks);
        let asked = asking(100, 1);
        assert!(answer(&first, &asked, &posted, true));
        let later = command_buffer_on(6, 200, &render_ops());
        let commits = || {
            p.call_log()
                .calls_to("commit")
                .into_iter()
                .filter_map(|c| c.thread)
                .filter(|t| t == "first" || t == "second")
                .collect::<Vec<_>>()
        };
        std::thread::scope(|scope| {
            let b = std::thread::Builder::new()
                .name("second".into())
                .spawn_scoped(scope, || second.decode(&p.device(), &later).unwrap())
                .unwrap();
            let held = crate::graphics::tests::eventually(|| sequencer.holds_up(0));
            assert!(held, "never waited for the answer's ticket");
            assert!(commits().is_empty(), "committed before the answered buffer");
            let a = std::thread::Builder::new()
                .name("first".into())
                .spawn_scoped(scope, || {
                    let device = p.device();
                    let begun = first.begin_taken(&device, &asked, Some(1), false).unwrap();
                    first.finish_command_buffer(&device, &asked, begun.unwrap())
                })
                .unwrap();
            assert_eq!(a.join().unwrap().unwrap(), Ok(()));
            assert_eq!(b.join().unwrap(), Ok(()));
        });
        assert_eq!(commits(), ["first", "second"]);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SUBMITTED, 100, 1),
                (RGFX_EVT_CB_SCHEDULED, 100, 1)
            ]
        );
        drop(dec);
    }

    /// A buffer answered on a doorbell's thread whose command buffer the platform then refuses at
    /// its begin fails in its turn: its stand-in commits after the buffer begun before it on its
    /// queue, and its failure comes after that buffer's completion.
    #[test]
    fn a_refused_make_after_an_answer_fails_in_turn() {
        use reims_vgpu_vulkan::core::testkit::script::Step;

        let (p, mut dec, posted) = posting(false);
        let device = p.device();
        let failed = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&failed);
        dec.set_completion_sink(Arc::new(move |m| {
            seen.lock().push((m.cb_obj_id, m.status));
        }));
        let first = command_buffer_message(193, 123, &render_ops());
        let begun = dec
            .begin_taken(&device, &first, Some(1), false)
            .unwrap()
            .unwrap();
        let mut later = dec.decoders().sender(None, dec.sinks.clone());
        assert!(answer(&later, &asking(194, 124), &posted, true));
        p.script().push("commandBuffer", Step::Nil);
        let refused = later
            .begin_taken(&device, &asking(194, 124), Some(1), false)
            .unwrap();
        assert!(matches!(refused, Err(DecodeError::Refused)));
        let stand_in = {
            let p = Arc::clone(&p);
            move || {
                let stood_in = later.stand_in_for_failed(&p.device(), &asking(194, 124));
                // Its ticket given back after its stand-in's commit, as the lane's job lets go
                // of its decoder.
                drop(later);
                stood_in.map_err(|_| ())
            }
        };
        std::thread::scope(|scope| {
            let stand_in = scope.spawn(stand_in);
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(!stand_in.is_finished(), "stood in before its turn");
            assert_eq!(
                dec.finish_command_buffer(&device, &first, begun).unwrap(),
                Ok(())
            );
            dec.end_message();
            assert_eq!(stand_in.join().unwrap(), Ok(true));
        });
        p.world().complete_all(CompleteOn::Caller);
        let failed = failed.lock();
        assert_eq!(failed.iter().map(|f| f.0).collect::<Vec<_>>(), [193, 194]);
        assert_ne!(failed[1].1, RGFX_CB_OK, "the answered buffer failed");
        // The decoder holds no scheduled sink, so the buffer before it owes no record.
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SUBMITTED, 194, 124),
                (RGFX_EVT_CB_SCHEDULED, 194, 124)
            ]
        );
    }

    /// A `COMMAND_BUFFER` message for queue `queue_obj_id`, command buffer `cb_obj_id`, carrying
    /// `ops`.
    fn command_buffer_on(queue_obj_id: u64, cb_obj_id: u64, ops: &[u8]) -> Vec<u8> {
        let mut msg = command_buffer_message(cb_obj_id, cb_obj_id, ops);
        let (mut m, _) = RgfxCommandBuffer::read_from_prefix(&msg).unwrap();
        m.queue_obj_id = queue_obj_id;
        msg[..size_of::<RgfxCommandBuffer>()].copy_from_slice(m.as_bytes());
        msg
    }

    /// Through the decoder on `P`: buffer A of queue 1 fills a tracked buffer and asks for its
    /// submission, behind a buffer H of its queue that waits for a shared event the CPU sets
    /// later; as soon as A's `CB_SUBMITTED` comes, buffer B of queue 2 copies the filled buffer
    /// out. Whether A was answered before the CPU let H go, 100 ms on, and the bytes B copied.
    /// Two processes' queues are two queues of the platform's device to the decoder, and an
    /// IOSurface's device cache one tracked buffer to every process that uses it.
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn a_later_commit_on_another_queue<P: crate::platform::ApiPlatform>() -> (bool, Vec<u8>) {
        use std::time::{Duration, Instant};

        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, RGFX_OP_BLIT_FILL_BUFFER,
            RgfxBlitOpCopyBufferToBuffer, RgfxBlitOpFillBuffer,
        };
        use reims_vgpu_graphics::wire::RgfxSharedEventSetValue;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        const LEN: u64 = 1 << 20;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let submitted = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&submitted);
        dec.set_submitted_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completed);
        dec.set_completion_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
        for obj_id in [1, 2] {
            let queue = RgfxQueueCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
                obj_id,
                ..RgfxQueueCreate::default()
            };
            assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        }
        for obj_id in [10, 11] {
            let buffer = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id,
                length: LEN,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        }
        let event = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 7,
            initial_value: 0,
        };
        assert_eq!(dec.decode(&device, event.as_bytes()).unwrap(), Ok(()));
        let hold = command_buffer_on(1, 19, &event_op(RGFX_OP_WAIT_EVENT, 7, 1));
        assert_eq!(dec.decode(&device, &hold).unwrap(), Ok(()));

        let mut ops = op(RGFX_OP_SUBMITTED, &[]);
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id: 10,
            range_location: 0,
            range_length: LEN,
            value: 0x5a,
            ..RgfxBlitOpFillBuffer::default()
        };
        ops.extend(op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let a = command_buffer_on(1, 20, &ops);
        assert_eq!(dec.decode(&device, &a).unwrap(), Ok(()));
        std::thread::sleep(Duration::from_millis(100));
        let early = submitted.lock().contains(&20);
        let set = RgfxSharedEventSetValue {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_SET_VALUE,
                size_of::<RgfxSharedEventSetValue>(),
                0,
            ),
            obj_id: 7,
            value: 1,
        };
        assert_eq!(dec.decode(&device, set.as_bytes()).unwrap(), Ok(()));
        let start = Instant::now();
        while !submitted.lock().contains(&20) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "A was never submitted"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        let mut ops = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        let copy = RgfxBlitOpCopyBufferToBuffer {
            source_buffer_obj_id: 10,
            destination_buffer_obj_id: 11,
            source_offset: 0,
            destination_offset: 0,
            size: LEN,
        };
        ops.extend(op(RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, copy.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let b = command_buffer_on(2, 21, &ops);
        assert_eq!(dec.decode(&device, &b).unwrap(), Ok(()));
        while !completed.lock().contains(&21) || !completed.lock().contains(&20) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "B never finished"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let Some(ObjHandle::Buffer(out)) = dec.object(11) else {
            panic!("no buffer 11");
        };
        // SAFETY: a Shared buffer of `LEN` bytes, read after the command buffer that wrote it
        // finished.
        let bytes =
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), LEN as usize) };
        (early, bytes.to_vec())
    }

    /// A command buffer behind one of its queue that waits for an event is not answered as
    /// submitted until that one is scheduled, as Metal's `commitAndWaitUntilSubmitted` returns
    /// only then (the M3, the 5300M and the 630, docs/graphics-kext/dgpu-oracle.md, Q7): Metal
    /// orders a tracked resource across queues behind work it has submitted, not behind work a
    /// queue holds. A buffer committed on another queue once the answer comes, which reads a
    /// tracked buffer the first one writes, sees its writes (Q6).
    #[test]
    fn on_vulkan_a_later_commit_on_another_queue_sees_a_submitted_buffer_s_writes() {
        let (early, bytes) = a_later_commit_on_another_queue::<reims_vgpu_vulkan::RtPlatform>();
        assert!(!early, "answered as submitted while its queue was held");
        assert!(bytes.iter().all(|&b| b == 0x5a));
    }

    /// On rt, through the decoder: a command buffer fills a buffer in one blit encoder and, in the
    /// next, after a `QUEUE_BARRIER` of the blit stage (`MTLStageBlit`, 1 << 28) on both sides,
    /// copies it into another, which then holds the fill's bytes. rt orders every encoder anyway,
    /// so on rt this test holds that the op decodes in place and the read sees the write, not
    /// that the op is what ordered it.
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn on_vulkan_a_queue_barrier_orders_a_read_after_an_earlier_encoder_s_write() {
        use std::time::{Duration, Instant};

        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, RGFX_OP_BLIT_FILL_BUFFER,
            RgfxBlitOpCopyBufferToBuffer, RgfxBlitOpFillBuffer,
        };
        use reims_vgpu_vulkan::RtPlatform;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

        use crate::platform::ApiPlatform as _;

        const LEN: u64 = 1 << 20;
        const BLIT: u64 = 1 << 28;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = RtPlatform::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<RtPlatform>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completed);
        dec.set_completion_sink(Arc::new(move |m| sink.lock().push((m.cb_obj_id, m.status))));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        for obj_id in [10, 11] {
            let buffer = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id,
                length: LEN,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        }
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id: 10,
            range_location: 0,
            range_length: LEN,
            value: 0x5a,
            ..RgfxBlitOpFillBuffer::default()
        };
        let copy = RgfxBlitOpCopyBufferToBuffer {
            source_buffer_obj_id: 10,
            destination_buffer_obj_id: 11,
            source_offset: 0,
            destination_offset: 0,
            size: LEN,
        };
        let ops = [
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            queue_barrier_op(BLIT, BLIT),
            op(RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, copy.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        let message = command_buffer_on(1, 20, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let start = Instant::now();
        while completed.lock().is_empty() {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "the buffer never completed"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(*completed.lock(), [(20, RGFX_CB_OK)]);
        let Some(ObjHandle::Buffer(out)) = dec.object(11) else {
            panic!("no buffer 11");
        };
        // SAFETY: a Shared buffer of `LEN` bytes, read after the command buffer that wrote it
        // completed.
        let bytes =
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), LEN as usize) };
        assert!(bytes.iter().all(|&b| b == 0x5a), "the copy read the fill");
    }

    /// On rt, through the decoder: a draw whose vertex function writes a buffer that the draw
    /// before it in the same render encoder reads, behind a `memoryBarrierWithScope:` of buffers
    /// from vertex to vertex. The earlier draw reads each word late, after a loop, and still reads
    /// it as it was before the later one wrote it: each pixel of its picture is its word's number,
    /// in each of eight passes. The buffer then holds what the later draw wrote.
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn on_vulkan_a_memory_barrier_holds_a_draw_s_writes_behind_the_reads_of_the_draw_before_it() {
        use std::time::{Duration, Instant};

        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RgfxBlitOpCopyTextureToBuffer,
        };
        use reims_vgpu_graphics::ops::render::{
            RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE, RgfxOpMemoryBarrierWithScope,
        };
        use reims_vgpu_vulkan::RtPlatform;
        use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Library as _};
        use reims_vgpu_vulkan::core::platform::values::{
            ColorAttachmentDesc, FullRenderPipelineDesc, RenderFields, TextureDesc,
        };

        use crate::platform::ApiPlatform as _;

        const LATE: &[u8] =
            include_bytes!("../../../../../tests/shaders/render_late_read.metallib");
        const SIDE: u64 = 8;
        /// A pass's words and its picture: one of 4 bytes for each pixel.
        const WORDS: u64 = SIDE * SIDE;
        const PASS: u64 = WORDS * 4;
        const PASSES: u64 = 8;
        /// The reads' loop, and what the later draw's words count from.
        const ROUNDS: u32 = 1 << 17;
        const WRITTEN: u32 = 1 << 20;
        const R32_UINT: u64 = 53;
        const SCOPE_BUFFERS: u64 = 1;
        const STAGE_VERTEX: u64 = 1;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = RtPlatform::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<RtPlatform>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completed);
        dec.set_completion_sink(Arc::new(move |m| sink.lock().push((m.cb_obj_id, m.status))));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        // The words of every pass, the two draws' constants, 256 bytes apart, and the pictures.
        for (obj_id, length) in [(10, PASSES * PASS), (11, 512), (12, PASSES * PASS)] {
            let buffer = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id,
                length,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        }
        let address = |dec: &GraphicsDecoder<RtPlatform>, obj_id: u64| {
            let Some(ObjHandle::Buffer(b)) = dec.object(obj_id) else {
                panic!("no buffer {obj_id}");
            };
            b.contents().as_ptr::<u32>()
        };
        let numbers: Vec<u32> = (0u32..).take((PASSES * WORDS) as usize).collect();
        // SAFETY: Shared buffers as long as what is written, which no command uses yet.
        unsafe {
            std::ptr::copy_nonoverlapping(numbers.as_ptr(), address(&dec, 10), numbers.len());
            address(&dec, 11).write(ROUNDS);
            address(&dec, 11).add(64).write(WRITTEN);
        }
        let target = platform.texture_descriptor(&TextureDesc {
            pixel_format: R32_UINT,
            width: SIDE,
            height: SIDE,
            usage: 4, // RenderTarget
            ..TextureDesc::default()
        });
        let target = device.new_texture(&target).unwrap();
        dec.insert(4, ObjHandle::Texture(target)).unwrap();
        let library = device.new_library(LATE).unwrap().unwrap();
        let function = |name: &str| library.new_function(name).unwrap();
        let seen = function("seen_word");
        for (obj_id, vertex, fragment) in [(5, "late_read", Some(&seen)), (6, "write_words", None)]
        {
            let vertex = function(vertex);
            let color = ColorAttachmentDesc {
                pixel_format: R32_UINT,
                ..ColorAttachmentDesc::default()
            };
            let state = device.new_render_pipeline_state_full(&FullRenderPipelineDesc {
                fields: RenderFields {
                    colors: vec![(0, color)],
                    rasterization_enabled: fragment.is_some(),
                    ..RenderFields::default()
                },
                ..FullRenderPipelineDesc::new(&vertex, fragment)
            });
            let state = ObjHandle::RenderPipeline(state.unwrap().unwrap());
            dec.insert(obj_id, state).unwrap();
        }

        let mut begin = RgfxRenderPassDesc {
            color_count: 1,
            ..RgfxRenderPassDesc::default()
        }
        .as_bytes()
        .to_vec();
        begin.extend_from_slice(
            RgfxRenderPassColorAttachment {
                texture_obj_id: 4,
                load_action: 2,  // Clear
                store_action: 1, // Store
                ..RgfxRenderPassColorAttachment::default()
            }
            .as_bytes(),
        );
        let barrier = RgfxOpMemoryBarrierWithScope {
            scope: SCOPE_BUFFERS,
            after: STAGE_VERTEX,
            before: STAGE_VERTEX,
        };
        let mut ops = Vec::new();
        for pass in 0..PASSES {
            // A draw of pipeline `pipeline_obj_id` with the constant at `constant`: one point for
            // each word.
            let draw = |pipeline_obj_id: u64, constant: u64| {
                let state = RgfxOpSetPipelineState { pipeline_obj_id };
                let mut ops = op(RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, state.as_bytes());
                for (buffer_obj_id, offset, index) in [(11, constant, 0), (10, pass * PASS, 1)] {
                    let bind = RgfxOpSetBuffer {
                        buffer_obj_id,
                        offset,
                        index,
                    };
                    ops.extend(op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, bind.as_bytes()));
                }
                let points = RgfxOpDrawPrimitives {
                    primitive_type: 0, // Point
                    vertex_start: 0,
                    vertex_count: WORDS,
                };
                ops.extend(op(RGFX_OP_RENDER_DRAW_PRIMITIVES, points.as_bytes()));
                ops
            };
            let read = RgfxBlitOpCopyTextureToBuffer {
                source_texture_obj_id: 4,
                destination_buffer_obj_id: 12,
                destination_offset: pass * PASS,
                source_size_width: SIDE,
                source_size_height: SIDE,
                source_size_depth: 1,
                destination_bytes_per_row: SIDE * 4,
                destination_bytes_per_image: PASS,
                ..RgfxBlitOpCopyTextureToBuffer::default()
            };
            ops.extend(op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin));
            ops.extend(draw(5, 0));
            ops.extend(op(
                RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE,
                barrier.as_bytes(),
            ));
            ops.extend(draw(6, 256));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
            ops.extend(op(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, read.as_bytes()));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        }
        let message = command_buffer_on(1, 20, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let start = Instant::now();
        while completed.lock().is_empty() {
            assert!(
                start.elapsed() < Duration::from_secs(60),
                "the buffer never completed"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(*completed.lock(), [(20, RGFX_CB_OK)]);
        // SAFETY: Shared buffers of as many words, read after the command buffer that wrote them
        // completed.
        let read = |obj_id| unsafe {
            std::slice::from_raw_parts(address(&dec, obj_id), numbers.len()).to_vec()
        };
        let seen = read(12);
        let late = (seen.iter().zip(&numbers)).filter(|(saw, number)| saw != number);
        assert_eq!(late.count(), 0, "pixels that saw the later draw: {seen:?}");
        let written: Vec<u32> = (numbers.iter())
            .map(|number| WRITTEN + number % WORDS as u32)
            .collect();
        assert_eq!(read(10), written);
    }

    /// A guest's queue whose create carries a count of 100 holds 100 command buffers begun and
    /// not completed, and none of their begins waits, as Metal's queue holds its
    /// `maxCommandBufferCount` and waits in `commandBuffer` alone, never in `commit`
    /// (docs/graphics-kext/dgpu-oracle.md, Q49): on rt, through the decoder, 100 buffers of the
    /// queue are begun as its service thread begins them, none committed, so none completes, and
    /// each begin returns, the host's queue holding the 100 and room for the parts the host cuts
    /// buffers into besides (`super::host_queue_count`).
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: a thread, and waits for its begins
    fn on_rt_a_queue_of_a_count_of_100_begins_100_buffers_with_none_completed() {
        use std::sync::mpsc;
        use std::time::Duration;

        use reims_vgpu_graphics::wire::{RGFX_QUEUE_COUNT, RgfxQueueCreateFlags};

        use crate::platform::ApiPlatform as _;

        const COUNT: u32 = 100;
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completed);
        let (began, begins) = mpsc::channel();
        let (end, ended) = mpsc::channel::<()>();
        // Taken here, on the test's thread, so that the test's end lets go of its device before
        // the process exits (`crate::rt_test_end`); the begins' thread uses it.
        let platform = reims_vgpu_vulkan::RtPlatform::process();
        let begins_thread = std::thread::spawn(move || {
            let _pool = reims_vgpu_vulkan::core::work::Pool::here();
            let device = platform.metal_device(None).unwrap();
            let mut dec = GraphicsDecoder::<reims_vgpu_vulkan::RtPlatform>::new(
                Arc::clone(&platform),
                Arc::new(crate::platform::test_region(&*platform, 0x10000)),
            );
            dec.set_completion_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
            let tail = RgfxQueueCreateFlags {
                flags: RGFX_QUEUE_COUNT,
                max_command_buffer_count: COUNT,
            };
            let size = size_of::<RgfxQueueCreate>() + size_of::<RgfxQueueCreateFlags>();
            let queue = RgfxQueueCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size, 0),
                obj_id: 1,
                ..RgfxQueueCreate::default()
            };
            let mut create = queue.as_bytes().to_vec();
            create.extend_from_slice(tail.as_bytes());
            assert_eq!(dec.decode(&device, &create).unwrap(), Ok(()));
            let mut held = Vec::new();
            for cb in 0..u64::from(COUNT) {
                let message = command_buffer_on(1, 100 + cb, &[]);
                let Ok(Ok(begun)) = dec.begin_command_buffer(&device, &message, None) else {
                    panic!("buffer {cb} was not begun");
                };
                held.push(begun);
                began.send(cb).unwrap();
            }
            // Held, none committed, until the test has looked.
            ended.recv().unwrap();
            drop(held);
        });
        for cb in 0..u64::from(COUNT) {
            assert_eq!(
                begins.recv_timeout(Duration::from_secs(30)),
                Ok(cb),
                "begin {cb} of the queue's {COUNT} waited"
            );
        }
        assert!(completed.lock().is_empty(), "a buffer completed");
        end.send(()).unwrap();
        begins_thread.join().unwrap();
    }

    /// Runs `carry` on a thread of its own while the GPU of `p` completes nothing and its clock
    /// stands still: whether it ended so. Where it did not, the GPU completes what is committed
    /// and the clock goes on until it ends, so the test can say which wait it was.
    fn ends_with_nothing_completed(p: &FakePlatform, carry: impl FnOnce() + Send) -> bool {
        std::thread::scope(|scope| {
            let carried = scope.spawn(carry);
            let ended = crate::graphics::tests::eventually(|| carried.is_finished());
            while !carried.is_finished() {
                p.world().complete_all(CompleteOn::Caller);
                p.virtual_clock().advance(Duration::from_millis(100));
                std::thread::sleep(Duration::from_millis(1));
            }
            carried.join().unwrap();
            ended
        })
    }

    /// A queue whose buffers the GPU completes none of holds the 64 of Metal's queue, and each is
    /// begun and committed at once, the oldest committed a refresh before each next; one that asks
    /// is answered on a doorbell's thread while the queue has room for it
    /// ([`TAKE_IN_FLIGHT_MAX`]). So an app that keeps the GPU busy has its next frames walked while
    /// the GPU works (the module doc, "A queue ahead of the GPU").
    #[test]
    fn a_queue_ahead_of_the_gpu_begins_all_of_metal_s_64_buffers_at_once() {
        use reims_vgpu_vulkan::core::platform::device::METAL_MAX_COMMAND_BUFFER_COUNT;

        let (p, mut dec, posted) = posting(false);
        let device = p.device();
        let most = METAL_MAX_COMMAND_BUFFER_COUNT as usize;
        for open in 0..most {
            let cb = 700 + open as u64;
            if open < TAKE_IN_FLIGHT_MAX {
                let answered = answer(&dec, &asking(cb, cb), &posted, true);
                assert!(answered, "not answered at the doorbell with {open} open");
                assert!(let_go_of_answer(&dec));
            }
            let message = command_buffer_message(cb, cb, &render_ops());
            let at_once = ends_with_nothing_completed(&p, || {
                assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            });
            assert!(at_once, "its begin waited with {open} open");
            p.virtual_clock().advance(super::super::split::PACE_AHEAD);
        }
        assert_eq!(p.world().committed().len(), most);
        p.world().complete_all(CompleteOn::Caller);
    }

    /// Eight buffers of a queue wait for an event, and one behind them for nothing. The buffer that
    /// signals the event is committed after them on another queue of the process, which names the
    /// last in its `COMMIT_ORDER` and so begins after it. All are begun and committed with nothing
    /// completed, as Metal's are: a begin that waited for the eight would wait for the signal
    /// that waits for it (the module doc, "A queue ahead of the GPU").
    #[test]
    fn a_begin_holds_up_no_signal_that_its_queue_waits_for() {
        const WAITS: u64 = 8;
        const LAST: u64 = 800 + WAITS;
        let (p, mut dec, _posted) = posting(false);
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 8,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let named = RgfxSurfaceOrderWait {
            queue_obj_id: 1,
            seqno: LAST,
        };
        let mut signals = op(RGFX_OP_COMMIT_ORDER, named.as_bytes());
        signals.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 1));
        let signals = command_buffer_on(8, 900, &signals);
        let marks = Arc::clone(&dec.queue_counts(1).expect("queue 1").order);
        let mut other = dec.sender(None, super::super::Sinks::default());
        let at_once = ends_with_nothing_completed(&p, || {
            std::thread::scope(|scope| {
                let device = &device;
                // Taken first on its own queue's thread, it waits for the last one's begin.
                let signal = scope.spawn(move || other.decode(device, &signals).unwrap());
                let waits = crate::graphics::tests::eventually(|| {
                    marks.commit.has_waiters() || signal.is_finished()
                });
                assert!(
                    waits && !signal.is_finished(),
                    "begun before the one it names"
                );
                for cb in 800..=LAST {
                    let ops = match cb {
                        LAST => render_ops(),
                        _ => event_op(RGFX_OP_WAIT_EVENT, 7, 1),
                    };
                    let message = command_buffer_message(cb, cb, &ops);
                    assert_eq!(dec.decode(device, &message).unwrap(), Ok(()));
                    // Committed as its message ends, as on its queue's lane.
                    dec.end_message();
                    p.virtual_clock().advance(super::super::split::PACE_AHEAD);
                }
                assert_eq!(signal.join().unwrap(), Ok(()));
            });
        });
        assert!(at_once, "a begin waited for the signal that waits for it");
        assert_eq!(p.world().committed().len() as u64, WAITS + 2);
        p.world().complete_all(CompleteOn::Caller);
    }

    /// One long buffer committed in eight parts is one buffer of the app's: the next on its queue is
    /// begun and committed at once, with none of the parts complete and the first of them a refresh
    /// old (the module doc, "A queue ahead of the GPU").
    #[test]
    fn a_buffer_behind_one_in_many_parts_is_begun_at_once() {
        const PARTS: usize = 8;
        let Split { p, mut dec, .. } = splitting();
        let device = p.device();
        let long = command_buffer_message(300, 30, &render_ops().repeat(PARTS));
        assert_eq!(dec.decode(&device, &long).unwrap(), Ok(()));
        assert_eq!(p.world().committed().len(), PARTS, "committed in its parts");
        p.virtual_clock().advance(super::super::split::PACE_AHEAD);
        let next = command_buffer_message(301, 31, &render_ops());
        let at_once = ends_with_nothing_completed(&p, || {
            assert_eq!(dec.decode(&device, &next).unwrap(), Ok(()));
        });
        assert!(at_once, "its begin waited for the parts of the one before");
        assert_eq!(p.world().committed().len(), PARTS + 1);
        p.world().complete_all(CompleteOn::Caller);
    }

    /// On the rt platform, through the decoder: process 1 makes a shared texture, names it, and
    /// clears it in a render pass; process 2 opens it from the name and copies it into a buffer of
    /// its own, which then holds process 1's colour in every texel, with no copy of the texture:
    /// both textures are views over one storage. Process 1 then closes, and process 2's copy
    /// after it reads the colour still.
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn on_vulkan_a_shared_texture_drawn_in_one_process_reads_in_another() {
        use std::time::{Duration, Instant};

        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RgfxBlitOpCopyTextureToBuffer,
        };
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_SHARED_TEXTURE_CREATE, RGFX_CMD_SHARED_TEXTURE_IMPORT,
            RGFX_CMD_SHARED_TEXTURE_NAME, RGFX_CONTEXT_OBJ_ID_SHIFT, RGFX_STATUS_OK,
            RgfxSharedTextureCreate, RgfxSharedTextureImport, RgfxSharedTextureName,
        };
        use reims_vgpu_vulkan::RtPlatform;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

        use crate::platform::ApiPlatform as _;

        const W: u64 = 64;
        const H: u64 = 32;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        // A platform of the test's own, whose device goes before the process exits.
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).unwrap();
        // The two processes' resource ids, kept from the platform's own textures as the device's
        // first call, as the host keeps the guest's.
        device.reserve_resource_indices(0, &[3, 65]);
        let mut dec = GraphicsDecoder::<RtPlatform>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completed);
        dec.set_completion_sink(Arc::new(move |m| sink.lock().push((m.cb_obj_id, m.status))));
        let obj = |context: u64, n: u64| (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        dec.hold_resource_ids(1, 0);
        dec.hold_resource_ids(2, 1);
        let queue = |dec: &mut GraphicsDecoder<RtPlatform>, obj_id| {
            let queue = RgfxQueueCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
                obj_id,
                ..RgfxQueueCreate::default()
            };
            assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        };
        let wait = |cb: u64| {
            let start = Instant::now();
            loop {
                if let Some(&(_, status)) = completed.lock().iter().find(|(id, _)| *id == cb) {
                    return status;
                }
                assert!(
                    start.elapsed() < Duration::from_secs(10),
                    "{cb:#x} never finished"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        };

        // Process 1: its queue, the shared texture (BGRA8, ShaderRead | RenderTarget, Private),
        // its name, and a render pass that clears it.
        dec.set_context(Some(1));
        queue(&mut dec, obj(1, 1));
        let create = RgfxSharedTextureCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_TEXTURE_CREATE,
                size_of::<RgfxSharedTextureCreate>(),
                0,
            ),
            obj_id: obj(1, 10),
            resource_id: 3,
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: W as u32,
                height: H as u32,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 5,
                options: 0x20,
                ..RgfxTextureDescriptor::default()
            },
        };
        assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        let named = RgfxSharedTextureName {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_TEXTURE_NAME,
                size_of::<RgfxSharedTextureName>(),
                0,
            ),
            obj_id: obj(1, 10),
            name: 7,
        };
        assert_eq!(dec.name_shared_texture(named.as_bytes()).1, RGFX_STATUS_OK);
        let mut pass = body_of(&RgfxRenderPassDesc {
            color_count: 1,
            flags: RGFX_PASS_FLAG_RT_SIZE,
            render_target_width: W as u32,
            render_target_height: H as u32,
            ..RgfxRenderPassDesc::default()
        });
        // BGRA8 bytes 11 22 33 ff: red 0x33, green 0x22, blue 0x11, alpha 1.
        let color = [0x33, 0x22, 0x11, 0xff].map(|c: u32| (f64::from(c) / 255.0).to_bits());
        pass.extend_from_slice(
            RgfxRenderPassColorAttachment {
                texture_obj_id: obj(1, 10),
                clear_color_bits: color,
                load_action: 2,
                store_action: 1,
                ..RgfxRenderPassColorAttachment::default()
            }
            .as_bytes(),
        );
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &pass);
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let clear = command_buffer_on(obj(1, 1), obj(1, 20), &ops);
        assert_eq!(dec.decode(&device, &clear).unwrap(), Ok(()));
        assert_eq!(wait(obj(1, 20)), RGFX_CB_OK);

        // Process 2: its queue, a Shared buffer, and the texture opened from the name.
        dec.set_context(Some(2));
        queue(&mut dec, obj(2, 1));
        let length = W * H * 4;
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: obj(2, 11),
            length,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        let import = RgfxSharedTextureImport {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_TEXTURE_IMPORT,
                size_of::<RgfxSharedTextureImport>(),
                0,
            ),
            obj_id: obj(2, 10),
            name: 7,
            resource_id: 65,
        };
        let answer = dec
            .import_shared_texture(import.as_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(answer.status, RGFX_STATUS_OK);
        assert_eq!(answer.desc, create.desc);
        let read = |dec: &mut GraphicsDecoder<RtPlatform>, cb: u64| -> Vec<u8> {
            let copy = RgfxBlitOpCopyTextureToBuffer {
                source_texture_obj_id: obj(2, 10),
                destination_buffer_obj_id: obj(2, 11),
                source_size_width: W,
                source_size_height: H,
                source_size_depth: 1,
                destination_bytes_per_row: W * 4,
                destination_bytes_per_image: length,
                ..RgfxBlitOpCopyTextureToBuffer::default()
            };
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
            ops.extend(op(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, copy.as_bytes()));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            let read = command_buffer_on(obj(2, 1), cb, &ops);
            assert_eq!(dec.decode(&device, &read).unwrap(), Ok(()));
            assert_eq!(wait(cb), RGFX_CB_OK);
            let Some(ObjHandle::Buffer(out)) = dec.object(obj(2, 11)) else {
                panic!("no buffer");
            };
            // SAFETY: a Shared buffer of `length` bytes, read after the copy into it finished.
            unsafe {
                std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), length as usize).to_vec()
            }
        };
        let texels = |bytes: &[u8]| {
            let (texels, _) = bytes.as_chunks::<4>();
            texels
                .iter()
                .filter(|t| **t == [0x11, 0x22, 0x33, 0xff])
                .count() as u64
        };
        let bytes = read(&mut dec, obj(2, 20));
        assert_eq!(texels(&bytes), W * H, "first texels {:02x?}", &bytes[..16]);

        // Process 1 closes: process 2's texture reads its colour still.
        dec.set_context(None);
        dec.drop_context(&device, 1);
        dec.set_context(Some(2));
        let bytes = read(&mut dec, obj(2, 21));
        assert_eq!(
            texels(&bytes),
            W * H,
            "after the close {:02x?}",
            &bytes[..16]
        );
        dec.set_context(None);
        dec.drop_context(&device, 2);
    }

    /// On the rt platform, through the decoder: process 1's command buffer binds a texture and a
    /// sampler state at the platform's own indices to a compute encoder, behind a wait for a
    /// shared event its name keeps past the process's close. The close's worker lets go of the
    /// two while the buffer waits, giving their indices back. With each class's range three
    /// indices from there, and a spare of each given back after the close, its last owner read by
    /// no buffer, the takes get the last fresh index, then none: the closed process's and the
    /// spare's wait, each given back after the buffer was committed. Once the unname sets the event
    /// past every value and the close's drain is answered, the buffer done, a take gets each of
    /// them, in the order they were given back.
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn on_vulkan_rt_s_own_indices_wait_for_a_closed_process_s_running_buffer() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_SET_SAMPLER_STATES, RGFX_OP_COMPUTE_SET_TEXTURES, RgfxOpBindRange,
            RgfxSamplerBinding, RgfxTextureBinding,
        };
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_SHARED_EVENT_NAME, RGFX_CMD_SHARED_EVENT_UNNAME, RGFX_CONTEXT_OBJ_ID_SHIFT,
            RGFX_STATUS_OK, RgfxSharedEventName, RgfxSharedEventUnname,
        };
        use reims_vgpu_vulkan::RtPlatform;
        use reims_vgpu_vulkan::core::platform::resource::{SamplerState as _, Texture as _};
        use reims_vgpu_vulkan::core::platform::values::{SamplerDesc, TextureDesc};
        use reims_vgpu_vulkan::rt_platform::texture::OwnIndices;

        use crate::platform::ApiPlatform as _;

        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        // A platform of the test's own, whose device goes before the process exits.
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<RtPlatform>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let obj = |n: u64| (1 << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        let small = TextureDesc {
            width: 4,
            height: 4,
            ..TextureDesc::default()
        };
        let desc = platform.texture_descriptor(&small);
        // A texture and a sampler state of the platform's own indices, made on the device, each
        // `None` where no index is left for it.
        let texture = || device.new_texture(&desc);
        let sampler = || device.new_sampler_state(&SamplerDesc::default());
        let made = || {
            let made = (texture(), sampler());
            (made.0.expect("a texture"), made.1.expect("a sampler state"))
        };
        // Each class's takes of indices given back and give-backs, since the test's start.
        let counts = |own: &OwnIndices| [own.taken_again(), own.given_back()];
        let classes = || [counts(device.indices()), counts(device.sampler_indices())];
        let base = classes();
        let since = || {
            let now = classes();
            [0usize, 1].map(|c| [0usize, 1].map(|k| now[c][k] - base[c][k]))
        };

        // Process 1: its queue, its shared event, named, and the two the buffer binds.
        dec.set_context(Some(1));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: obj(1),
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let event = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: obj(3),
            initial_value: 0,
        };
        assert_eq!(dec.decode(&device, event.as_bytes()).unwrap(), Ok(()));
        let named = RgfxSharedEventName {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_NAME,
                size_of::<RgfxSharedEventName>(),
                0,
            ),
            obj_id: obj(3),
            name: 5,
            listen_queue_obj_id: obj(1),
        };
        let listen: super::super::shares::ListenSink = Arc::new(|_: &RgfxEventSignalled| true);
        assert_eq!(
            dec.name_shared_event(named.as_bytes(), Some(listen)),
            (Some(0), RGFX_STATUS_OK)
        );
        device.indices().leave_fresh(3);
        device.sampler_indices().leave_fresh(3);
        let (spare, read) = (made(), made());
        let spare_at = (spare.0.resource_index(), spare.1.resource_index());
        let read_at = (read.0.resource_index(), read.1.resource_index());
        let (read_texture, read_sampler) = read;
        let texture_in = dec.insert(obj(10), ObjHandle::Texture(read_texture));
        texture_in.unwrap();
        let sampler_in = dec.insert(obj(11), ObjHandle::Sampler(read_sampler));
        sampler_in.unwrap();
        let mut ops = event_op(RGFX_OP_WAIT_EVENT, obj(3), 1);
        ops.extend(op(
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            RgfxComputePassDesc::default().as_bytes(),
        ));
        let mut textures = body_of(&RgfxOpBindRange {
            location: 0,
            length: 1,
        });
        let binding = RgfxTextureBinding {
            texture_obj_id: obj(10),
        };
        textures.extend_from_slice(binding.as_bytes());
        ops.extend(op(RGFX_OP_COMPUTE_SET_TEXTURES, &textures));
        let mut samplers = body_of(&RgfxOpBindRange {
            location: 0,
            length: 1,
        });
        let binding = RgfxSamplerBinding {
            sampler_obj_id: obj(11),
        };
        samplers.extend_from_slice(binding.as_bytes());
        ops.extend(op(RGFX_OP_COMPUTE_SET_SAMPLER_STATES, &samplers));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let buffer = command_buffer_on(obj(1), obj(20), &ops);
        assert_eq!(dec.decode(&device, &buffer).unwrap(), Ok(()));
        dec.set_context(None);
        assert_eq!(since(), [[0, 0]; 2]);

        // Its close, as a `CONTEXT_CLOSE` makes it, the buffer waiting: the close worker lets go
        // of the two, giving their indices back, and the drain answers once the buffer is done.
        let (_, closed) = dec.close_tables(&device, 1);
        let drained = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&drained);
        let answer = Box::new(move || flag.store(true, Ordering::Release));
        let drain = dec.drain_context(1, true, answer);
        dec.let_go_later(closed, drain, |closed| closed.let_go());
        dec.closes_let_go();
        assert_eq!(since(), [[0, 1]; 2]);
        // The spare of each is given back after them, the buffer committed before it too: the
        // takes get the last fresh index, then none.
        drop(spare);
        let fresh = made();
        let (t, s) = (texture(), sampler());
        assert!(
            t.is_none() && s.is_none(),
            "an index taken while a buffer committed before its give-back runs"
        );
        assert!(
            !drained.load(Ordering::Acquire),
            "drained before the buffer ran"
        );
        assert_eq!(since(), [[0, 2]; 2]);

        // The unname sets the event past every value: the buffer runs and completes, and its
        // indices are taken again.
        let unname = RgfxSharedEventUnname {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_UNNAME,
                size_of::<RgfxSharedEventUnname>(),
                0,
            ),
            reserved_10: 0,
            name: 5,
        };
        dec.unname_shared_event(unname.as_bytes());
        let start = Instant::now();
        while !drained.load(Ordering::Acquire) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "the closed process's buffer never finished"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let last = made();
        assert_eq!((last.0.resource_index(), last.1.resource_index()), read_at);
        let again = made();
        assert_eq!(
            (again.0.resource_index(), again.1.resource_index()),
            spare_at
        );
        assert_eq!(since(), [[2, 2]; 2]);
        drop((fresh, again, last));
    }

    /// Through the decoder on `P`: a buffer fills a buffer, signals shared event 7 to 1, waits
    /// for 7 to reach 2, and fills it again, as a guest whose CPU waits for the signal before it
    /// sets 2 encodes it. Whether the value 1 reached the guest before the buffer completed,
    /// which it cannot before 2 is set; then the CPU sets 2, whatever came: whether the buffer
    /// completed within 10 s of that, and whether the value went ahead of its completion, once.
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn a_cpu_wait_for_a_mid_buffer_signal<P: crate::platform::ApiPlatform>() -> (bool, bool, bool) {
        use std::time::{Duration, Instant};

        use reims_vgpu_graphics::ops::blit::{RGFX_OP_BLIT_FILL_BUFFER, RgfxBlitOpFillBuffer};
        const LEN: u64 = 1 << 20;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let sink = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            sink.lock().push((m.header.r#type, m.obj_id, m.value));
        }));
        let sink = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            sink.lock().push((m.header.r#type, m.cb_obj_id, 0));
        }));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: 10,
            length: LEN,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        let event = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 7,
            initial_value: 0,
        };
        assert_eq!(dec.decode(&device, event.as_bytes()).unwrap(), Ok(()));

        let fill = |value: u8| {
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
            let fill = RgfxBlitOpFillBuffer {
                buffer_obj_id: 10,
                range_location: 0,
                range_length: LEN,
                value,
                ..RgfxBlitOpFillBuffer::default()
            };
            ops.extend(op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops
        };
        let mut ops = fill(0x11);
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 1));
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 7, 2));
        ops.extend(fill(0x22));
        let cb = command_buffer_on(1, 20, &ops);
        assert_eq!(dec.decode(&device, &cb).unwrap(), Ok(()));
        let signalled = (RGFX_EVT_EVENT_SIGNALLED, 7, 1);
        let completed = (RGFX_EVT_CB_COMPLETE, 20, 0);
        // The buffer completes only once the CPU sets 2 below, so the signal is waited for
        // however long the host takes: one that comes only at the buffer's end never comes here.
        crate::graphics::tests::eventually(|| posted.lock().contains(&signalled));
        let early = {
            let posted = posted.lock();
            posted.contains(&signalled) && !posted.contains(&completed)
        };

        let set = RgfxSharedEventSetValue {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_SET_VALUE,
                size_of::<RgfxSharedEventSetValue>(),
                0,
            ),
            obj_id: 7,
            value: 2,
        };
        assert_eq!(dec.decode(&device, set.as_bytes()).unwrap(), Ok(()));
        let start = Instant::now();
        while !posted.lock().contains(&completed) && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let posted = posted.lock().clone();
        let finished = posted.contains(&completed);
        (early, finished, posted == [signalled, completed])
    }

    /// A guest thread that waits on the CPU for a signal from the middle of a command buffer,
    /// before it sets the value the buffer waits for next, gets the signal while the buffer runs,
    /// as Metal's CPU does (docs/graphics-kext/dgpu-oracle.md, Q18), and the buffer then
    /// completes: the value goes as the host's event reaches it, once, ahead of the buffer's
    /// completion.
    #[test]
    fn on_vulkan_a_cpu_wait_for_a_mid_buffer_signal_is_released_before_the_buffer_ends() {
        let (early, finished, once) =
            a_cpu_wait_for_a_mid_buffer_signal::<reims_vgpu_vulkan::RtPlatform>();
        assert!(early, "the signal came only at the buffer's end, or never");
        assert!(finished && once);
    }

    /// Through the decoder on `P`, as the host takes two queues' rings on threads of their own:
    /// buffer A of queue 1 fills a tracked buffer, and buffer B of queue 2, committed plainly
    /// after A by the guest, names A in its `COMMIT_ORDER` and copies the buffer out. B is taken
    /// first, on a thread of its own; A is begun and committed once B waits for A's commit, and
    /// its message ends, raising its queue's commit mark, once the platform has scheduled it. The
    /// bytes B copied.
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn a_plain_commit_after_a_named_buffer_of_another_queue<P: crate::platform::ApiPlatform>()
    -> Vec<u8> {
        use std::time::{Duration, Instant};

        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, RGFX_OP_BLIT_FILL_BUFFER,
            RgfxBlitOpCopyBufferToBuffer, RgfxBlitOpFillBuffer,
        };
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        const LEN: u64 = 1 << 20;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completed);
        dec.set_completion_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
        let scheduled = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&scheduled);
        dec.set_scheduled_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
        for obj_id in [1, 2] {
            let queue = RgfxQueueCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
                obj_id,
                ..RgfxQueueCreate::default()
            };
            assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        }
        for obj_id in [10, 11] {
            let buffer = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id,
                length: LEN,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        }

        let mut ops = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id: 10,
            range_location: 0,
            range_length: LEN,
            value: 0x5a,
            ..RgfxBlitOpFillBuffer::default()
        };
        ops.extend(op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let a = command_buffer_on(1, 20, &ops);
        let named = RgfxSurfaceOrderWait {
            queue_obj_id: 1,
            seqno: 20,
        };
        let mut ops = op(RGFX_OP_COMMIT_ORDER, named.as_bytes());
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        let copy = RgfxBlitOpCopyBufferToBuffer {
            source_buffer_obj_id: 10,
            destination_buffer_obj_id: 11,
            source_offset: 0,
            destination_offset: 0,
            size: LEN,
        };
        ops.extend(op(RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, copy.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let b = command_buffer_on(2, 21, &ops);

        let mut first = dec.decoders().sender(None, dec.sinks.clone());
        let mut second = dec.decoders().sender(None, dec.sinks.clone());
        let marks = Arc::clone(&dec.queue_counts(1).expect("queue 1").order);
        std::thread::scope(|scope| {
            let device = &device;
            let taken_first = scope.spawn(|| {
                let _pool = reims_vgpu_vulkan::core::work::Pool::here();
                let begun = second
                    .begin_taken(device, &b, Some(2), false)
                    .unwrap()
                    .unwrap();
                let done = second.finish_command_buffer(device, &b, begun).unwrap();
                second.end_message();
                done
            });
            let waits = crate::graphics::tests::eventually(|| marks.commit.has_waiters());
            assert!(waits, "B never waited for A's commit");
            let begun = first
                .begin_taken(device, &a, Some(1), false)
                .unwrap()
                .unwrap();
            assert_eq!(
                first.finish_command_buffer(device, &a, begun).unwrap(),
                Ok(())
            );
            let start = Instant::now();
            while !scheduled.lock().contains(&20) {
                assert!(
                    start.elapsed() < Duration::from_secs(10),
                    "A was never scheduled"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            first.end_message();
            assert_eq!(taken_first.join().unwrap(), Ok(()));
        });
        let start = Instant::now();
        while !completed.lock().contains(&21) || !completed.lock().contains(&20) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "A or B never finished"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let Some(ObjHandle::Buffer(out)) = dec.object(11) else {
            panic!("no buffer 11");
        };
        // SAFETY: a Shared buffer of `LEN` bytes, read after the command buffer that wrote it
        // finished.
        let bytes =
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), LEN as usize) };
        bytes.to_vec()
    }

    /// A plain commit on another queue that the guest made after a buffer's, and that names it in
    /// its `COMMIT_ORDER`, reads the tracked buffer it writes, though the host took it first: the
    /// host commits it only once the buffer it names is committed, here once the platform has
    /// scheduled that one, as Metal orders a tracked resource across queues behind work it has
    /// submitted (docs/graphics-kext/dgpu-oracle.md, Q6 and Q7).
    #[test]
    fn on_vulkan_a_plain_commit_on_another_queue_sees_the_writes_of_the_buffer_it_names() {
        let bytes =
            a_plain_commit_after_a_named_buffer_of_another_queue::<reims_vgpu_vulkan::RtPlatform>();
        assert!(
            bytes.iter().all(|&b| b == 0x5a),
            "committed before the buffer it names"
        );
    }

    /// Through the decoder on `P`: buffer A of queue 1, which holds the surface order, waits for
    /// a shared event the CPU sets 100 ms on, then fills a tracked buffer; buffer B of queue 2
    /// names A in its surface order, asks for its submission and copies the buffer out. The
    /// records of B posted by the time its decode returned, whether B was still unfinished 100 ms
    /// on, the order of the completions, and the bytes B copied.
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn an_order_behind_a_held_buffer<P: crate::platform::ApiPlatform>()
    -> (Vec<u32>, bool, Vec<u64>, Vec<u8>) {
        use std::time::{Duration, Instant};

        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, RGFX_OP_BLIT_FILL_BUFFER,
            RgfxBlitOpCopyBufferToBuffer, RgfxBlitOpFillBuffer,
        };
        use reims_vgpu_graphics::wire::RgfxSharedEventSetValue;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        const LEN: u64 = 1 << 20;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        // B's records, and every completion.
        let records = Arc::new(Mutex::new(Vec::new()));
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&records);
        dec.set_submitted_sink(Arc::new(move |m| {
            if m.cb_obj_id == 21 {
                sink.lock().push(m.header.r#type);
            }
        }));
        let sink = Arc::clone(&records);
        dec.set_scheduled_sink(Arc::new(move |m| {
            if m.cb_obj_id == 21 {
                sink.lock().push(m.header.r#type);
            }
        }));
        let sink = Arc::clone(&completed);
        dec.set_completion_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
        for obj_id in [1, 2] {
            let queue = RgfxQueueCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
                obj_id,
                ..RgfxQueueCreate::default()
            };
            assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        }
        for obj_id in [10, 11] {
            let buffer = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id,
                length: LEN,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        }
        let event = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 7,
            initial_value: 0,
        };
        assert_eq!(dec.decode(&device, event.as_bytes()).unwrap(), Ok(()));
        let order = |waits: &[RgfxSurfaceOrderWait]| op(RGFX_OP_SURFACE_ORDER, waits.as_bytes());

        let mut ops = order(&[]);
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 7, 1));
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id: 10,
            range_location: 0,
            range_length: LEN,
            value: 0x5a,
            ..RgfxBlitOpFillBuffer::default()
        };
        ops.extend(op(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let a = command_buffer_on(1, 20, &ops);
        assert_eq!(dec.decode(&device, &a).unwrap(), Ok(()));

        let mut ops = order(&[RgfxSurfaceOrderWait {
            queue_obj_id: 1,
            seqno: 20,
        }]);
        ops.extend(op(RGFX_OP_SUBMITTED, &[]));
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        let copy = RgfxBlitOpCopyBufferToBuffer {
            source_buffer_obj_id: 10,
            destination_buffer_obj_id: 11,
            source_offset: 0,
            destination_offset: 0,
            size: LEN,
        };
        ops.extend(op(RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, copy.as_bytes()));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let b = command_buffer_on(2, 21, &ops);
        assert_eq!(dec.decode(&device, &b).unwrap(), Ok(()));
        let posted = records.lock().clone();
        std::thread::sleep(Duration::from_millis(100));
        let waited = !completed.lock().contains(&21);
        let set = RgfxSharedEventSetValue {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_SET_VALUE,
                size_of::<RgfxSharedEventSetValue>(),
                0,
            ),
            obj_id: 7,
            value: 1,
        };
        assert_eq!(dec.decode(&device, set.as_bytes()).unwrap(), Ok(()));
        let start = Instant::now();
        while !completed.lock().contains(&21) || !completed.lock().contains(&20) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "A or B never finished"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let Some(ObjHandle::Buffer(out)) = dec.object(11) else {
            panic!("no buffer 11");
        };
        // SAFETY: a Shared buffer of `LEN` bytes, read after the command buffer that wrote it
        // finished.
        let bytes =
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), LEN as usize) };
        let completed = completed.lock().clone();
        (posted, waited, completed, bytes.to_vec())
    }

    /// A command buffer that waits on the GPU for a buffer of another queue the platform holds is
    /// answered as submitted and scheduled as its commit returns, as a Mac answers a buffer it
    /// orders after another queue's access to an IOSurface (docs/graphics-kext/dgpu-oracle.md,
    /// Q16), though the Vulkan platform holds a wait for a shared event's value on the host until
    /// it is reached. B still runs after A, copying what A wrote; the order in which the runtime
    /// reports the two queues' completions is its own: on MoltenVK on the M3 Max it reported B's
    /// before A's in 20 runs of 20, with B's records held back to its scheduling as with them
    /// posted at its commit.
    #[test]
    fn on_vulkan_an_order_behind_a_held_buffer_holds_back_no_record() {
        let (posted, waited, mut completed, bytes) =
            an_order_behind_a_held_buffer::<reims_vgpu_vulkan::RtPlatform>();
        assert_eq!(posted, [RGFX_EVT_CB_SUBMITTED, RGFX_EVT_CB_SCHEDULED]);
        assert!(waited, "B ran before the buffer it names");
        completed.sort_unstable();
        assert_eq!(completed, [20, 21]);
        assert!(bytes.iter().all(|&b| b == 0x5a));
    }

    /// Through the decoder on `P`: a pass over a 64-pixel square target with a visibility result
    /// buffer of four words, each of 0xee bytes, whose ops are those of a parallel pass of two
    /// sub-encoders as the bundle joins them, each drawing a square over the target: the first
    /// counts its draw at 16, the second starts at `Disabled` at 0, as the bundle starts a
    /// sub-encoder after one that set a mode, and draws; then `Disabled` at 24 and a draw. The
    /// buffer's words once the command buffer finished.
    #[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the GPU's work
    fn sub_encoders_after_a_count<P: crate::platform::ApiPlatform>() -> [u64; 4] {
        use std::time::{Duration, Instant};

        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::values::{RenderPipelineDesc, TextureDesc};

        use super::super::draw_cost::fixture;
        const SIDE: u64 = 64;
        const BGRA8: u64 = 80;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completed);
        dec.set_completion_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        // The results, the square's corners and its colour.
        for (obj_id, length) in [(10, 32), (11, 64), (12, 16)] {
            let buffer = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id,
                length,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        }
        let fill = |obj_id: u64, bytes: &[u8]| {
            let Some(ObjHandle::Buffer(b)) = dec.object(obj_id) else {
                panic!("no buffer {obj_id}");
            };
            // SAFETY: a Shared buffer at least `bytes.len()` long, which no command uses yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    b.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
            }
        };
        fill(10, &[0xee; 32]);
        let corners: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.5, 1.0],
            [1.0, -1.0, 0.5, 1.0],
            [-1.0, 1.0, 0.5, 1.0],
            [1.0, 1.0, 0.5, 1.0],
        ];
        fill(11, corners.as_bytes());
        fill(12, [1.0f32, 0.0, 0.0, 1.0].as_bytes());
        let target = platform.texture_descriptor(&TextureDesc {
            pixel_format: BGRA8,
            width: SIDE,
            height: SIDE,
            usage: 1 | 4, // ShaderRead | RenderTarget
            ..TextureDesc::default()
        });
        let target = device.new_texture(&target).unwrap();
        dec.insert(4, ObjHandle::Texture(target)).unwrap();
        let pipeline = device
            .new_render_pipeline_state(&RenderPipelineDesc {
                label: None,
                vertex: &fixture::<P>(&device, "render_vbuf"),
                fragment: &fixture::<P>(&device, "render_color"),
                color0_pixel_format: BGRA8,
                resource_index: None,
            })
            .unwrap()
            .unwrap();
        dec.insert(5, ObjHandle::RenderPipeline(pipeline)).unwrap();

        let pass = RgfxRenderPassDesc {
            color_count: 1,
            flags: RGFX_PASS_FLAG_VISIBILITY_RESULT,
            ..RgfxRenderPassDesc::default()
        };
        let color = RgfxRenderPassColorAttachment {
            texture_obj_id: 4,
            load_action: 2,  // Clear
            store_action: 1, // Store
            ..RgfxRenderPassColorAttachment::default()
        };
        let visibility = RgfxRenderPassVisibility {
            buffer_obj_id: 10,
            result_type: 0,
            reserved_0c: 0,
        };
        let mut begin = pass.as_bytes().to_vec();
        begin.extend_from_slice(color.as_bytes());
        begin.extend_from_slice(visibility.as_bytes());
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin);
        ops.extend(op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RgfxOpSetPipelineState { pipeline_obj_id: 5 }.as_bytes(),
        ));
        for (buffer_obj_id, index) in [(11, 0), (12, 1)] {
            let bind = RgfxOpSetBuffer {
                buffer_obj_id,
                offset: 0,
                index,
            };
            ops.extend(op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, bind.as_bytes()));
        }
        let draw = RgfxOpDrawPrimitives {
            primitive_type: 4, // TriangleStrip
            vertex_start: 0,
            vertex_count: 4,
        };
        for (mode, offset) in [(2, 16), (0, 0), (0, 24)] {
            let set = RgfxOpSetVisibilityResultMode { mode, offset };
            ops.extend(op(
                RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE,
                set.as_bytes(),
            ));
            ops.extend(op(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes()));
        }
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        assert_eq!(
            dec.decode(&device, &command_buffer_on(1, 20, &ops))
                .unwrap(),
            Ok(())
        );
        let start = Instant::now();
        while !completed.lock().contains(&20) {
            assert!(start.elapsed() < Duration::from_secs(10), "never finished");
            std::thread::sleep(Duration::from_millis(1));
        }
        let Some(ObjHandle::Buffer(results)) = dec.object(10) else {
            panic!("no buffer 10");
        };
        // SAFETY: a Shared buffer of 4 words, read after the command buffer that wrote it finished.
        let words = unsafe { std::slice::from_raw_parts(results.contents().as_ptr::<u64>(), 4) };
        [words[0], words[1], words[2], words[3]]
    }

    /// rt builds the sub-encoders' three `setVisibilityResultMode:offset:`: the counting mode at
    /// 16 writes the square's 4096 samples there, as every Mac does, and the two `Disabled` modes
    /// write nothing at 0 and 24, those words keeping their bytes ([`render::visibility_offset`]
    /// keeps the M3 Max from writing 0 at either). Nothing is refused or left unbuilt.
    #[test]
    fn on_vulkan_rt_s_sub_encoders_write_the_count_every_mac_writes() {
        let fill = u64::from_ne_bytes([0xee; 8]);
        let codes = ["rt-refused-gap", "rt-unbuilt-render-command"];
        let before = codes.map(crate::platform::counted);
        assert_eq!(
            sub_encoders_after_a_count::<reims_vgpu_vulkan::RtPlatform>(),
            [fill, fill, 4096, fill]
        );
        let after = codes.map(crate::platform::counted);
        assert_eq!([after[0] - before[0], after[1] - before[1]], [0, 0]);
    }

    /// A `BUFFER_CREATE` of `length` bytes, id `obj_id`, at `gpu_address` (0: where the host
    /// places it).
    fn buffer_at(obj_id: u64, gpu_address: u64, length: u64) -> RgfxBufferCreate {
        RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id,
            gpu_address,
            length,
            ..RgfxBufferCreate::default()
        }
    }

    /// Held by the tests that pin buffers in the contexts' range of GPU addresses on the Vulkan
    /// platform. Its device is the process's, and so are its addresses: under `cargo test`, whose
    /// tests share one process, `on_vulkan_a_pin_meets_no_range_of_a_texture_buffer`'s pin was
    /// refused in 4 of 20 one-process runs of `graphics::decode` (measured on the M3 Max), where
    /// `on_vulkan_the_host_s_own_ranges_lie_outside_every_unit`'s pin at the range's base, 96 KiB,
    /// covers its address.
    static CONTEXT_RANGE_PINS: Mutex<()> = Mutex::new(());

    /// A decoder on the Vulkan platform, the guest's texture ids kept on its device as a graphics
    /// device keeps them, with a queue (1), and, as a process in slot 0 picks (`RgfxIdSpace`, next
    /// fit from the slot's base, a pick of Metal's span of a pin), a device-placed 1 MiB texture
    /// buffer (10) at the slot's first pick, which the host takes no pin of. rt makes a texture
    /// buffer only over a buffer its consumer places, so the host makes it over a 1 MiB buffer of
    /// its own (`reims_vgpu_vulkan::rt_platform::texture`'s `make_texture_buffer`), at rt's
    /// address for it: made, the guest's index its own, and not rt's own refusal
    /// (`rt-refused-ours`). What the tests that start from it pin about the ranges the host
    /// placed covers that buffer's.
    fn decoder_with_a_texture_buffer() -> (
        GraphicsDecoder<reims_vgpu_vulkan::RtPlatform>,
        <reims_vgpu_vulkan::RtPlatform as Platform>::Device,
    ) {
        use crate::platform::ApiPlatform as _;
        use reims_vgpu_graphics::wire::RGFX_CONTEXT_VA_BASE;
        use reims_vgpu_vulkan::core::platform::resource::{GpuResource as _, Texture as _};
        let platform = reims_vgpu_vulkan::RtPlatform::process();
        let device = platform.metal_device(None).unwrap();
        crate::graphics::reserve_guest_texture_ids(platform.as_ref(), &device, true);
        let mut dec = GraphicsDecoder::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        dec.hold_resource_ids(0, 0);
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let texture = RgfxTextureCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_CREATE, size_of::<RgfxTextureCreate>(), 0),
            obj_id: 10,
            gpu_address: RGFX_CONTEXT_VA_BASE,
            resource_id: 1,
            desc: RgfxTextureDescriptor {
                // RGBA8Unorm, MTLTextureTypeTextureBuffer, ShaderRead, Shared.
                pixel_format: 70,
                texture_type: 9,
                width: 1 << 18,
                height: 1,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1,
                ..RgfxTextureDescriptor::default()
            },
            ..RgfxTextureCreate::default()
        };
        let refused = crate::platform::counted("rt-refused-ours");
        assert_eq!(
            dec.decode(&device, texture.as_bytes()).unwrap(),
            Ok(()),
            "the device's texture buffer, over a buffer of the host's own"
        );
        assert_eq!(crate::platform::counted("rt-refused-ours"), refused);
        let Some(ObjHandle::Texture(made)) = dec.object(10) else {
            panic!("no texture buffer 10");
        };
        let answers = (made.texture_type(), made.width(), made.resource_index());
        assert_eq!(answers, (9, 1 << 18, 1));
        assert_eq!(made.storage_mode(), 0, "Shared, the descriptor's");
        (dec, device)
    }

    /// A guest's pin meets no range the Vulkan platform's runtime placed for itself: a buffer
    /// pinned at the pick after a texture buffer's is made, the texture buffer made over a buffer
    /// of the host's own, whose range is among those the pin must miss.
    #[test]
    fn on_vulkan_a_pin_meets_no_range_of_a_texture_buffer() {
        use reims_vgpu_graphics::wire::RGFX_CONTEXT_VA_BASE;
        let _pins = CONTEXT_RANGE_PINS.lock();
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let (mut dec, device) = decoder_with_a_texture_buffer();
        let buffer = buffer_at(11, RGFX_CONTEXT_VA_BASE + 0x8000, 0x1_0000);
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
    }

    /// The pins of `picks` (address, length), each after a pin at the guest's first pick and a
    /// queue's range made and a texture buffer made over a buffer of the host's own
    /// (`decoder_with_a_texture_buffer`), whose range the pins meet as any of the host's: each made,
    /// in no block the rt platform's device knows, at rt's address, counted under rt's code
    /// (`rt-gpu-address-unpinned`), the guest's among them.
    fn pins_in_no_known_block_lie_at_rt_s_own(picks: &[(u64, u64)]) {
        use reims_vgpu_graphics::wire::RGFX_CONTEXT_VA_BASE;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        let _pins = CONTEXT_RANGE_PINS.lock();
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let (mut dec, device) = decoder_with_a_texture_buffer();
        let unpinned = crate::platform::counted("rt-gpu-address-unpinned");
        let guest = buffer_at(11, RGFX_CONTEXT_VA_BASE + 0x8000, 0x1_0000);
        assert_eq!(dec.decode(&device, guest.as_bytes()).unwrap(), Ok(()));
        for (obj_id, &(at, length)) in (20..).zip(picks) {
            let pinned = buffer_at(obj_id, at, length);
            assert_eq!(
                dec.decode(&device, pinned.as_bytes()).unwrap(),
                Ok(()),
                "the pin at {at:#x}"
            );
            let Some(ObjHandle::Buffer(buffer)) = dec.object(obj_id) else {
                panic!("no buffer {obj_id}");
            };
            assert_ne!(
                buffer.gpu_address(),
                at,
                "rt's address for the pin at {at:#x}"
            );
        }
        assert_eq!(
            crate::platform::counted("rt-gpu-address-unpinned") - unpinned,
            1 + picks.len() as u64
        );
    }

    /// The GPU addresses the host gives the contexts' Private blocks where their source has none
    /// (`pool::addresses`, `[2^44, 2^45)`) lie in no block the rt platform's device knows: pins of
    /// a block's span there, at the first picks and at the last, are made at rt's address, counted
    /// ([`pins_in_no_known_block_lie_at_rt_s_own`]).
    #[test]
    fn on_vulkan_pins_at_the_host_s_private_addresses_lie_at_rt_s_own() {
        use crate::pool::{PRIVATE_BASE, PRIVATE_END};
        // Blocks of 64 KiB and 16 MiB, each a span of its pages and a guard page.
        pins_in_no_known_block_lie_at_rt_s_own(&[
            (PRIVATE_BASE, 0x1_0000),
            (PRIVATE_BASE + 0x1_8000, 16 << 20),
            (PRIVATE_END - 0x1_8000, 0x1_0000),
        ]);
    }

    /// The GPU addresses the host gives the pages blocks' views where the guest took
    /// `IMPORT_ADDRESSES` (`pool::addresses`, `[2^43, 2^44)`) lie in no block the rt platform's
    /// device knows, as the Private blocks' do: pins of a view's span there, at the first picks
    /// and at the last, and one at the Private blocks' first pick, are made at rt's address,
    /// counted ([`pins_in_no_known_block_lie_at_rt_s_own`]).
    #[test]
    fn on_vulkan_pins_at_the_host_s_import_addresses_lie_at_rt_s_own() {
        use crate::pool::{IMPORT_BASE, IMPORT_END, PRIVATE_BASE};
        // Views of 64 KiB and 16 MiB, each a span of its pages and a guard page; the last view's
        // span ends where the Private blocks' first starts.
        pins_in_no_known_block_lie_at_rt_s_own(&[
            (IMPORT_BASE, 0x1_0000),
            (IMPORT_BASE + 0x1_8000, 16 << 20),
            (IMPORT_END - 0x1_8000, 0x1_0000),
            (PRIVATE_BASE, 0x1_0000),
        ]);
    }

    /// A pin is a range of a Private block only where its sender holds the block, whatever
    /// address the guest picked: on the Vulkan platform a context's Private buffer and heap pinned
    /// in a block it took (`PRIVATE_TAKE`) lie at their pins there, and another context's pinned
    /// in that block are its own picks, made at rt's own addresses outside the block and counted
    /// as pins not kept (`rt-gpu-address-unpinned`), so no object of one context is a range of
    /// another's memory. The block lies at the driver's device address, wherever that is.
    #[test]
    fn on_vulkan_a_pin_in_another_context_s_private_block_lies_at_rt_s_own() {
        use crate::platform::ApiPlatform as _;
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_HEAP_CREATE, RGFX_CONTEXT_OBJ_ID_SHIFT, RgfxHeapCreate,
        };
        use reims_vgpu_vulkan::core::platform::Platform as _;
        use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;
        let _pins = CONTEXT_RANGE_PINS.lock();
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = reims_vgpu_vulkan::RtPlatform::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let source = platform.block_source(&device).expect("rt's blocks");
        let clock = Arc::clone(&platform);
        let now = Box::new(move || clock.clock().now_mono());
        let ledger = crate::pool::PrivateBlocks::new(Some(source), now);
        dec.set_private_blocks(ledger.clone());
        // Context 1's block of 128 KiB, one of rt's Private blocks.
        let (tx, rx) = std::sync::mpsc::channel();
        ledger.take(
            1,
            0x2_0000,
            crate::pool::BlockHolds::Anything,
            Box::new(move |taken| {
                let _ = tx.send(taken);
            }),
        );
        let taken = rx.recv_timeout(std::time::Duration::from_secs(10));
        let (block, len) = taken.expect("answered").expect("a Private block");
        assert!(len >= 0x2_0000, "{len:#x}");
        let obj = |context: u64, n: u64| (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        let private_buffer = |obj_id, at| RgfxBufferCreate {
            options: 0x20,
            ..buffer_at(obj_id, at, 0x1000)
        };
        let private_heap = |obj_id, at| RgfxHeapCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_HEAP_CREATE, size_of::<RgfxHeapCreate>(), 0),
            obj_id,
            gpu_address: at,
            size_bytes: 0x4000,
            options: 0x20,
            heap_type: 0,
        };
        let unpinned = crate::platform::counted("rt-gpu-address-unpinned");
        dec.set_context(Some(1));
        let own = private_buffer(obj(1, 1), block + 0x8000);
        assert_eq!(dec.decode(&device, own.as_bytes()).unwrap(), Ok(()));
        let own = private_heap(obj(1, 2), block + 0x1_0000);
        assert_eq!(dec.decode(&device, own.as_bytes()).unwrap(), Ok(()));
        dec.set_context(Some(2));
        let other = private_buffer(obj(2, 1), block + 0x1_8000);
        assert_eq!(dec.decode(&device, other.as_bytes()).unwrap(), Ok(()));
        let other = private_heap(obj(2, 2), block + 0x1_c000);
        assert_eq!(dec.decode(&device, other.as_bytes()).unwrap(), Ok(()));
        dec.set_context(None);
        assert_eq!(dec.gpu_address_of(obj(1, 1)), Some(block + 0x8000));
        assert_eq!(dec.gpu_address_of(obj(1, 2)), Some(block + 0x1_0000));
        let others = [
            (obj(2, 1), block + 0x1_8000, 0x1000),
            (obj(2, 2), block + 0x1_c000, 0x4000),
        ];
        for (obj_id, pin, length) in others {
            let at = dec.gpu_address_of(obj_id).expect("made");
            assert!(
                at.checked_add(length).is_some_and(|end| end <= block) || at >= block + len,
                "context 2's {obj_id:#x} pinned at {pin:#x} lies at {at:#x}, in context 1's \
                 block {block:#x}+{len:#x}"
            );
        }
        assert_eq!(
            crate::platform::counted("rt-gpu-address-unpinned") - unpinned,
            2,
            "context 2's two pins"
        );
        drop(dec);
        ledger.close();
    }

    /// The host's own ranges lie outside the guest's GPU addresses: a buffer the host places
    /// itself, a no-copy buffer over the region's memory that no known block maps (rt's import
    /// of its pages, as a `BUFFER_OVER_HOST_MEMORY` with no pin makes it) and a Private block of
    /// the device's source (a context's `PRIVATE_TAKE`'s) each meet none of
    /// `[RGFX_CONTEXT_VA_BASE, RGFX_CONTEXT_VA_END)`, and, with them, a queue's range made and a
    /// texture buffer made over a buffer of the host's own, the first pick of every unit the kext
    /// hands the contexts out in and the last unit's last pick are made. On rt each lies at the
    /// driver's device address, below the range on some drivers and above its end on others
    /// (`reims_vgpu_vulkan::rt_platform::buffer`, "A pinned address").
    #[test]
    fn on_vulkan_the_host_s_own_ranges_lie_outside_every_unit() {
        use crate::platform::ApiPlatform as _;
        use reims_vgpu_graphics::wire::{
            RGFX_CONTEXT_VA_BASE, RGFX_CONTEXT_VA_END, RGFX_CONTEXT_VA_UNIT, RGFX_CONTEXT_VA_UNITS,
        };
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        let _pins = CONTEXT_RANGE_PINS.lock();
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let (mut dec, device) = decoder_with_a_texture_buffer();
        let outside = |what: &str, at: u64, length: u64| {
            let end = at.saturating_add(length);
            assert!(
                end <= RGFX_CONTEXT_VA_BASE || at >= RGFX_CONTEXT_VA_END,
                "{what} at {at:#x}..{end:#x} meets the contexts' range \
                 {RGFX_CONTEXT_VA_BASE:#x}..{RGFX_CONTEXT_VA_END:#x}"
            );
        };
        let placed = buffer_at(11, 0, 64 << 20);
        assert_eq!(dec.decode(&device, placed.as_bytes()).unwrap(), Ok(()));
        let Some(ObjHandle::Buffer(buffer)) = dec.object(11) else {
            panic!("no buffer 11");
        };
        outside("the host's buffer", buffer.gpu_address(), buffer.length());
        // The region's first 64 KiB, Shared, no pin: no known block maps them, so rt imports
        // their pages.
        let import = dec.buffer_over_block(&device, (0, 0x1_0000), 0, None, None);
        let import = import.expect("a no-copy buffer over the region's memory");
        outside("the host's import", import.gpu_address(), import.length());
        drop(import);
        let source = reims_vgpu_vulkan::RtPlatform::process().block_source(&device);
        let source = source.expect("rt's blocks");
        let block = source.take_block(crate::pool::MemoryClass::Private, 64 << 10);
        let block = block.expect("a Private block of 64 KiB");
        outside("the host's Private block", block.gpu_address, block.len);
        source.release_block(block.id).unwrap();
        drop(source);
        // A pick of 64 KiB holds 96 KiB: its four pages, the guard page, rounded up to 32 KiB.
        let units = u64::from(RGFX_CONTEXT_VA_UNITS);
        let last = RGFX_CONTEXT_VA_END - 0x1_8000;
        let picks = (0..units).map(|u| RGFX_CONTEXT_VA_BASE + u * RGFX_CONTEXT_VA_UNIT);
        for (obj_id, at) in (20..).zip(picks.chain([last])) {
            let pinned = buffer_at(obj_id, at, 0x1_0000);
            assert_eq!(
                dec.decode(&device, pinned.as_bytes()).unwrap(),
                Ok(()),
                "the pin at {at:#x}"
            );
        }
    }

    /// The render-pass descriptor is built from the wire schema: its colour
    /// attachment carries the wire load and store actions.
    #[test]
    fn a_render_pass_is_built_from_the_wire_schema() {
        let (_p, dec) = setup();
        let (pass, facts) = dec
            .build_render_pass(&begin_render_body(), |_| true)
            .unwrap();
        assert_eq!(facts.visibility_length, None);
        let color = pass.colors[0].as_ref().expect("colour attachment 0");
        assert_eq!((color.load_action, color.store_action), (2, 1));
        assert!(pass.colors[1..].iter().all(Option::is_none));
    }

    /// A pass's sample positions, after its colour records, are set on the platform's pass as
    /// the guest's descriptor holds them; a pass whose flag says so but carries none whole, or
    /// more than Metal's sixteen, faults, and so does one Metal does not take: a count other than
    /// 2, 4 or 8, one the device makes no texture of, or a coordinate outside [0, 1). One without
    /// the flag sets none.
    #[test]
    fn a_render_pass_takes_its_sample_positions() {
        let (p, dec) = setup();
        let mut caps = (*p.device().caps()).clone();
        caps.sample_counts = [Ok(true), Ok(true), Ok(true), Ok(false)];
        assert!(makes_sample_count(&caps, 4));
        assert!(!makes_sample_count(&caps, 8));
        assert!(!makes_sample_count(&caps, 3));
        let mut head = RgfxRenderPassDesc::read_from_prefix(&begin_render_body())
            .unwrap()
            .0;
        head.flags |= RGFX_PASS_FLAG_SAMPLE_POSITIONS;
        let mut positions = RgfxRenderPassSamplePositions {
            count: 2,
            ..RgfxRenderPassSamplePositions::default()
        };
        positions.position_bits[0] = [0.25f32.to_bits(), 0.75f32.to_bits()];
        positions.position_bits[1] = [0.5625f32.to_bits(), 0.125f32.to_bits()];
        let with = |p: &RgfxRenderPassSamplePositions| {
            let mut body = head.as_bytes().to_vec();
            body.extend_from_slice(&begin_render_body()[RGFX_RENDER_PASS_COLOR_OFFSET as usize..]);
            body.extend_from_slice(p.as_bytes());
            body
        };
        let (pass, _) = dec.build_render_pass(&with(&positions), |_| true).unwrap();
        assert_eq!(
            pass.sample_positions,
            [
                MtlSamplePosition { x: 0.25, y: 0.75 },
                MtlSamplePosition {
                    x: 0.5625,
                    y: 0.125
                },
            ]
        );
        let (plain, _) = dec
            .build_render_pass(&begin_render_body(), |_| true)
            .unwrap();
        assert!(plain.sample_positions.is_empty());
        let short = with(&positions);
        assert!(
            dec.build_render_pass(&short[..short.len() - 8], |_| true)
                .is_err()
        );
        assert!(
            dec.build_render_pass(&with(&positions), |n| n != 2)
                .is_err()
        );
        for bad in [1.0f32, -0.25, f32::NAN] {
            let mut p = positions;
            p.position_bits[1][0] = bad.to_bits();
            assert!(dec.build_render_pass(&with(&p), |_| true).is_err(), "{bad}");
        }
        for count in [1, 3, 16] {
            positions.count = count;
            assert!(
                dec.build_render_pass(&with(&positions), |_| true).is_err(),
                "{count}"
            );
        }
        positions.count = RGFX_PASS_MAX_SAMPLE_POSITIONS + 1;
        assert!(dec.build_render_pass(&with(&positions), |_| true).is_err());
    }

    /// [`begin_render_body`] with a visibility result record of buffer `buffer_obj_id` and
    /// `result_type` after its colour record, and its sample positions before it where
    /// `positions` is given.
    fn begin_render_with_visibility(
        buffer_obj_id: u64,
        result_type: u32,
        positions: Option<&RgfxRenderPassSamplePositions>,
    ) -> Vec<u8> {
        let plain = begin_render_body();
        let mut head = RgfxRenderPassDesc::read_from_prefix(&plain).unwrap().0;
        head.flags |= RGFX_PASS_FLAG_VISIBILITY_RESULT;
        let mut body = Vec::new();
        if let Some(p) = positions {
            head.flags |= RGFX_PASS_FLAG_SAMPLE_POSITIONS;
            body.extend_from_slice(p.as_bytes());
        }
        let visibility = RgfxRenderPassVisibility {
            buffer_obj_id,
            result_type,
            reserved_0c: 0,
        };
        body.extend_from_slice(visibility.as_bytes());
        let mut out = head.as_bytes().to_vec();
        out.extend_from_slice(&plain[RGFX_RENDER_PASS_COLOR_OFFSET as usize..]);
        out.extend_from_slice(&body);
        out
    }

    /// A pass's visibility result buffer and its type, after its colour records and its sample
    /// positions, are set on the platform's pass, and the pass's ops learn the buffer's length;
    /// a pass whose flag says so but carries no whole record faults, and so does one naming a
    /// buffer the host does not hold, or a type Metal does not define. One without the flag sets
    /// neither.
    #[test]
    fn a_render_pass_takes_its_visibility_result_buffer() {
        let (_p, dec) = setup();
        let Some(ObjHandle::Buffer(buffer)) = dec.object(2) else {
            panic!("no buffer 2");
        };
        let id = buffer.id();
        let mut positions = RgfxRenderPassSamplePositions {
            count: 2,
            ..RgfxRenderPassSamplePositions::default()
        };
        positions.position_bits[0] = [0.25f32.to_bits(), 0.25f32.to_bits()];
        positions.position_bits[1] = [0.75f32.to_bits(), 0.75f32.to_bits()];
        for (result_type, positions) in [(0, None), (1, Some(&positions))] {
            let body = begin_render_with_visibility(2, result_type, positions);
            let (pass, facts) = dec.build_render_pass(&body, |_| true).unwrap();
            assert_eq!(facts.visibility_length, Some(65536));
            assert_eq!(pass.visibility_result_buffer.map(|b| b.id()), Some(id));
            assert_eq!(pass.visibility_result_type, result_type);
            assert_eq!(pass.sample_positions.len(), positions.map_or(0, |_| 2));
        }
        let (plain, facts) = dec
            .build_render_pass(&begin_render_body(), |_| true)
            .unwrap();
        assert_eq!(facts.visibility_length, None);
        assert!(plain.visibility_result_buffer.is_none());
        assert_eq!(plain.visibility_result_type, 0);
        let whole = begin_render_with_visibility(2, 0, None);
        assert!(
            dec.build_render_pass(&whole[..whole.len() - 4], |_| true)
                .is_err()
        );
        let unheld = begin_render_with_visibility(0x99, 0, None);
        assert!(dec.build_render_pass(&unheld, |_| true).is_err());
        let texture = begin_render_with_visibility(4, 0, None);
        assert!(dec.build_render_pass(&texture, |_| true).is_err());
        let undefined = begin_render_with_visibility(2, 2, None);
        assert!(dec.build_render_pass(&undefined, |_| true).is_err());
    }

    /// A pass's rasterization rate map, after its colour records, its sample positions and its
    /// visibility result buffer, is set on the platform's pass; a pass whose flag says so but
    /// carries no whole record faults, and so does one naming no map the host holds.
    #[test]
    fn a_render_pass_takes_its_rasterization_rate_map() {
        use reims_vgpu_vulkan::core::platform::values::RateMapDesc;
        let (p, dec) = setup();
        let map = p
            .device()
            .new_rate_map(&p.rate_map_descriptor(&RateMapDesc::default()))
            .unwrap();
        let id = map.id();
        dec.insert(0x40, ObjHandle::RateMap(map)).unwrap();
        let with = |map_obj_id, visibility: bool| {
            let mut body = if visibility {
                begin_render_with_visibility(2, 0, None)
            } else {
                begin_render_body()
            };
            let mut head = RgfxRenderPassDesc::read_from_prefix(&body).unwrap().0;
            head.flags |= RGFX_PASS_FLAG_RATE_MAP;
            body[..size_of::<RgfxRenderPassDesc>()].copy_from_slice(head.as_bytes());
            body.extend_from_slice(RgfxRenderPassRateMap { map_obj_id }.as_bytes());
            body
        };
        for visibility in [false, true] {
            let (pass, _) = dec
                .build_render_pass(&with(0x40, visibility), |_| true)
                .unwrap();
            assert_eq!(pass.rasterization_rate_map.map(|m| m.id()), Some(id));
        }
        let (plain, _) = dec
            .build_render_pass(&begin_render_body(), |_| true)
            .unwrap();
        assert!(plain.rasterization_rate_map.is_none());
        let whole = with(0x40, false);
        assert!(
            dec.build_render_pass(&whole[..whole.len() - 4], |_| true)
                .is_err()
        );
        assert!(dec.build_render_pass(&with(0x41, false), |_| true).is_err());
        assert!(dec.build_render_pass(&with(2, false), |_| true).is_err());
    }

    /// A `BUFFER_CREATE` of buffer `obj_id`, `length` bytes.
    fn buffer_of_length(obj_id: u64, length: u64) -> RgfxBufferCreate {
        RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id,
            length,
            ..RgfxBufferCreate::default()
        }
    }

    /// A `SET_VISIBILITY_RESULT_MODE` op of `mode` at `offset`.
    fn visibility_mode(mode: u64, offset: u64) -> Vec<u8> {
        op(
            RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE,
            RgfxOpSetVisibilityResultMode { mode, offset }.as_bytes(),
        )
    }

    /// A pass in OpenGL's mode is one to the platform, whose draws then keep OpenGL's clip space,
    /// and any other pass is not.
    #[test]
    fn a_pass_in_opengl_s_mode_is_one_to_the_platform() {
        let (_p, dec) = setup();
        for (flags, want) in [(0, false), (RGFX_PASS_FLAG_OPENGL_MODE, true)] {
            let body = begin_render_body();
            let (mut head, rest) = RgfxRenderPassDesc::read_from_prefix(&body).unwrap();
            head.flags |= flags;
            let body = [head.as_bytes(), rest].concat();
            let (pass, facts) = dec.build_render_pass(&body, |_| true).unwrap();
            assert_eq!((pass.open_gl_mode_enabled, facts.open_gl), (want, want));
        }
    }

    /// A pass in OpenGL's mode starts with lists that restart at the all-ones index as strips do;
    /// an enabled restart there is of lists too, one not enabled of index 0 is off, and one of
    /// another index the start again. In any other pass an op is sent as it came, for strips
    /// alone, and none before it.
    #[test]
    fn a_pass_in_opengl_s_mode_restarts_its_lists() {
        let (p, mut dec) = setup();
        let device = p.device();
        let restarts = [(1, 3), (0, 0xffff_ffff), (0, 0)];
        let pass = |flags| {
            let body = begin_render_body();
            let (mut head, rest) = RgfxRenderPassDesc::read_from_prefix(&body).unwrap();
            head.flags |= flags;
            let begin = [head.as_bytes(), rest].concat();
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin);
            for (enabled, index) in restarts {
                let body = RgfxOpSetPrimitiveRestartEnabled {
                    index,
                    enabled,
                    reserved_0c: 0,
                };
                let tag = RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED;
                ops.extend(op(tag, body.as_bytes()));
            }
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops
        };
        let strips = |on, at| vec![Arg::Bool(on), Arg::U64(at)];
        let lists = |at| vec![Arg::Bool(true), Arg::U64(at), Arg::Bool(true)];
        let plain = vec![
            strips(true, 3),
            strips(false, 0xffff_ffff),
            strips(false, 0),
        ];
        let gl = vec![
            lists(0xffff_ffff),
            lists(3),
            lists(0xffff_ffff),
            strips(false, 0),
        ];
        for (n, flags, want) in [(0, 0, plain), (1, RGFX_PASS_FLAG_OPENGL_MODE, gl)] {
            let mark = p.call_log().mark();
            let message = command_buffer_message(110 + n, 1, &pass(flags));
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            let sent: Vec<Vec<Arg>> = (p.call_log().since(mark).into_iter())
                .filter(|c| c.sel == "setPrimitiveRestartEnabled:index:")
                .map(|c| c.args)
                .collect();
            assert_eq!(sent, want, "flags {flags:#x}");
        }
    }

    /// A pass over a visibility result buffer sends each mode and offset the guest sets, in both
    /// modes, with each draw between them, the last 8 bytes of the buffer among them, through to
    /// `Disabled`, sent at the last of their offsets ([`render::visibility_offset`]); a mode at an
    /// offset whose 8 bytes run past the buffer's end is refused at
    /// its op and fails the command buffer, and so is a mode in a pass with no buffer, where
    /// plain Metal's process ends. `Disabled` is taken at any offset, with a buffer or none.
    #[test]
    fn a_pass_s_visibility_modes_reach_the_platform_within_its_buffer() {
        let (p, mut dec) = setup();
        let device = p.device();
        assert_eq!(
            dec.decode(&device, buffer_of_length(6, 16).as_bytes())
                .unwrap(),
            Ok(())
        );
        let draw = || {
            op(
                RGFX_OP_RENDER_DRAW_PRIMITIVES,
                RgfxOpDrawPrimitives {
                    primitive_type: 3,
                    vertex_start: 0,
                    vertex_count: 3,
                }
                .as_bytes(),
            )
        };
        let pass = |modes: &[(u64, u64)], buffer: Option<u64>| {
            let begin = match buffer {
                Some(id) => begin_render_with_visibility(id, 0, None),
                None => begin_render_body(),
            };
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin);
            for &(mode, offset) in modes {
                ops.extend(visibility_mode(mode, offset));
                ops.extend(draw());
            }
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops
        };
        let sent = |mark| -> Vec<Vec<Arg>> {
            p.call_log()
                .since(mark)
                .into_iter()
                .filter(|c| c.sel == "setVisibilityResultMode:offset:")
                .map(|c| c.args)
                .collect()
        };

        let modes = [(2, 0), (1, 8), (0, 0)];
        let mark = p.call_log().mark();
        let message = command_buffer_message(110, 1, &pass(&modes, Some(6)));
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let want: Vec<Vec<Arg>> = [(2, 0), (1, 8), (0, 8)]
            .iter()
            .map(|&(m, o)| vec![Arg::U64(m), Arg::U64(o)])
            .collect();
        assert_eq!(sent(mark), want);
        let sels = p.call_log().sels_since(mark);
        let draws = sels
            .iter()
            .filter(|s| **s == "drawPrimitives:vertexStart:vertexCount:")
            .count();
        assert_eq!(draws, 3);

        for (n, (modes, buffer)) in [
            (&[(2, 8), (1, 16)][..], Some(6)),
            (&[(1, 9)][..], Some(6)),
            (&[(2, u64::MAX - 3)][..], Some(6)),
            (&[(1, 0)][..], None),
            (&[(2, 0)][..], None),
        ]
        .into_iter()
        .enumerate()
        {
            let mark = p.call_log().mark();
            let message =
                command_buffer_message(120 + n as u64, 2 + n as u64, &pass(modes, buffer));
            assert!(
                refusing(|| dec.decode(&device, &message)).is_err(),
                "{modes:?} over {buffer:?}"
            );
            // Every mode before the refused one was sent; the refused one never was.
            assert_eq!(
                sent(mark).len(),
                modes.len() - 1,
                "{modes:?} over {buffer:?}"
            );
            assert!(
                !p.call_log().sels_since(mark).contains(&"commit"),
                "{modes:?} over {buffer:?}"
            );
        }

        let mark = p.call_log().mark();
        let message = command_buffer_message(130, 9, &pass(&[(0, 1000), (0, 3)], None));
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(sent(mark).len(), 2);
    }

    /// An unknown op in the stream faults the exec (a raise), after the encoder has opened: a
    /// number never given, and one of an op that is gone (`setPointSize:`, 0x102d).
    #[test]
    fn an_unknown_op_faults() {
        for tag in [0x1fff, 0x102d] {
            let (p, mut dec) = setup();
            let device = p.device();
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body());
            ops.extend(op(tag, &[0u8; 8]));
            let message = command_buffer_message(101, 1, &ops);
            assert!(dec.decode(&device, &message).is_err(), "{tag:#x}");
        }
    }

    /// A buffer whose stream starts with the guest's times (`GUEST_TIMES`) is carried out as the
    /// same buffer without them: the walk steps past the op, which is the device's diagnostic,
    /// whatever its stamps hold, and a stream of the times alone is an empty buffer.
    #[test]
    fn a_buffer_s_guest_times_change_nothing_it_does() {
        use reims_vgpu_graphics::ops::RgfxOpGuestTimes;
        let times = RgfxOpGuestTimes {
            began_ns: u64::MAX,
            committed_ns: 3,
            posted_ns: 0,
        };
        let stamped = |ops: &[u8]| {
            let mut v = op(RGFX_OP_GUEST_TIMES, times.as_bytes());
            v.extend_from_slice(ops);
            v
        };
        let mut blit = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        blit.extend(op(RGFX_OP_ENCODER_END, &[]));
        let mut render = pass_of(&draw_ops(2, 0, 0));
        render.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        render.extend(op(RGFX_OP_ENCODER_END, &[]));
        for (i, ops) in [Vec::new(), blit, render].into_iter().enumerate() {
            let i = i as u64;
            let (p, mut dec) = setup();
            let device = p.device();
            let mark = p.call_log().mark();
            let plain = command_buffer_message(300 + i, 1, &ops);
            assert_eq!(dec.decode(&device, &plain).unwrap(), Ok(()), "case {i}");
            p.world().complete_all(CompleteOn::Caller);
            let without = p.call_log().sels_since(mark);

            let (p, mut dec) = setup();
            let device = p.device();
            let mark = p.call_log().mark();
            let message = command_buffer_message(300 + i, 1, &stamped(&ops));
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()), "case {i}");
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(p.call_log().sels_since(mark), without, "case {i}");
        }
    }

    /// With the trace on, a command buffer's begin's end, its walk's start (with its op bytes and
    /// the counts of its ops, encoders, dispatches and fence updates and waits) and its end after
    /// its commit are each an event of its queue and seqno, in that order, on the thread that
    /// carries it out; a buffer whose walk faults has no end.
    #[test]
    fn a_traced_buffer_marks_its_begin_walk_and_end() {
        use reims_vgpu_graphics::ops::compute::RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS;
        use reims_vgpu_vulkan::core::trace;
        // nextest runs each test in a process of its own, whose trace file is this one
        let path = std::env::temp_dir().join(format!("rvg-cbtrace-{}.txt", std::process::id()));
        assert!(trace::to_file(&path));
        trace::set_clock(|| 5);
        let (p, mut dec) = setup();
        let device = p.device();
        let mut blit = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        blit.extend(op(RGFX_OP_ENCODER_END, &[]));
        let message = command_buffer_message(310, 7, &blit);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        // The walk faults at the unknown op: the ops after it are counted, never walked.
        let mut faults = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body());
        faults.extend(op(0x1fff, &[0u8; 8]));
        for tag in [
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS,
            RGFX_OP_COMPUTE_UPDATE_FENCE,
            RGFX_OP_BLIT_WAIT_FOR_FENCE,
            RGFX_OP_RENDER_WAIT_FOR_FENCE,
            RGFX_OP_ENCODER_END,
        ] {
            faults.extend(op(tag, &[0u8; 8]));
        }
        let message = command_buffer_message(311, 8, &faults);
        assert!(dec.decode(&device, &message).is_err());
        trace::flush_before_death();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let events: Vec<(&str, &str)> = text
            .lines()
            .filter_map(|l| {
                let mut fields = l.splitn(3, ' ');
                let (_, thread, rest) = (fields.next()?, fields.next()?, fields.next()?);
                let kind = rest.split(' ').next()?;
                ["cbbegun", "cenc", "cbwalked"]
                    .contains(&kind)
                    .then_some((thread, rest))
            })
            .collect();
        let thread = events[0].0;
        assert!(events.iter().all(|(t, _)| *t == thread), "{events:?}");
        let rests: Vec<&str> = events.iter().map(|(_, rest)| *rest).collect();
        let faulted = format!("cenc 1 8 {} 7 1 1 1 2", faults.len());
        assert_eq!(
            rests,
            [
                "cbbegun 1 7",
                "cenc 1 7 16 2 1 0 0 0",
                "cbwalked 1 7",
                "cbbegun 1 8",
                faulted.as_str()
            ]
        );
    }

    /// A render op with no open encoder faults the exec.
    #[test]
    fn a_render_op_without_an_encoder_faults() {
        let (p, mut dec) = setup();
        let device = p.device();
        let ops = op(
            RGFX_OP_RENDER_DRAW_PRIMITIVES,
            RgfxOpDrawPrimitives {
                primitive_type: 3,
                vertex_start: 0,
                vertex_count: 3,
            }
            .as_bytes(),
        );
        let message = command_buffer_message(102, 1, &ops);
        assert!(dec.decode(&device, &message).is_err());
    }

    /// A command buffer naming a queue the host does not hold is a bad reference,
    /// not a fault; a short message is malformed.
    #[test]
    fn a_missing_queue_and_a_short_message_are_reported() {
        let (p, mut dec) = setup();
        let device = p.device();
        let mut m = body_of(&RgfxCommandBuffer {
            header: RgfxMsgHeader::of(
                RGFX_CMD_COMMAND_BUFFER,
                RGFX_COMMAND_BUFFER_OPS_OFFSET as usize,
                1,
            ),
            queue_obj_id: 999,
            cb_obj_id: 1,
            op_bytes: 0,
        });
        assert_eq!(
            dec.decode(&device, &m).unwrap(),
            Err(DecodeError::BadReference)
        );
        m.truncate(8);
        assert_eq!(
            dec.decode(&device, &m).unwrap(),
            Err(DecodeError::Malformed)
        );
    }

    /// Creates the event 6 and the shared event 7, which starts at `initial`.
    pub(in crate::graphics::decode) fn create_events(
        p: &FakePlatform,
        dec: &mut GraphicsDecoder<FakePlatform>,
        initial: u64,
    ) {
        let device = p.device();
        let event = RgfxObjectCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_EVENT_CREATE, size_of::<RgfxObjectCreate>(), 0),
            obj_id: 6,
        };
        assert_eq!(dec.decode(&device, event.as_bytes()).unwrap(), Ok(()));
        let shared = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 7,
            initial_value: initial,
        };
        assert_eq!(dec.decode(&device, shared.as_bytes()).unwrap(), Ok(()));
    }

    /// An event op's body: the event and the value.
    fn event_op(tag: u16, event_obj_id: u64, value: u64) -> Vec<u8> {
        op(
            tag,
            RgfxOpEvent {
                event_obj_id,
                value,
            }
            .as_bytes(),
        )
    }

    /// A buffer that waits for events is named in the log while it stands, with each event and value
    /// it waits for, and again as it completes; one that completed before is not.
    #[test]
    fn a_buffer_that_waits_for_an_event_is_said_in_the_log() {
        let (p, mut dec, _) = posting(false);
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let mut commit = |cb: u64, seqno: u64, values: &[u64]| {
            let ops: Vec<u8> = (values.iter())
                .flat_map(|&value| event_op(RGFX_OP_WAIT_EVENT, 7, value))
                .collect();
            let message = command_buffer_message(cb, seqno, &ops);
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        };
        commit(150, 80, &[1]);
        p.world().complete_all(CompleteOn::Caller);
        commit(151, 81, &[3, 4]);
        // As the counts' thread does: the first look can come just before the wait is due.
        let mut said: Vec<String> = Vec::new();
        let mut take = || {
            let lines = logs.take().into_iter().map(|(_, _, line)| line);
            said.extend(lines.filter(|line| line.contains("waits for event")));
            !said.is_empty()
        };
        let open = crate::graphics::tests::eventually(|| {
            if open_wait::sleep_owed(open_wait::after(Duration::ZERO)) {
                open_wait::say_owed();
            }
            take()
        });
        assert!(open, "the wait is named");
        p.world().complete_all(CompleteOn::Caller);
        take();
        let what = "command buffer 0x97 (seqno 81) waits for event 0x7 to reach 3, event 0x7 to \
                    reach 4";
        assert!(
            said.len() == 2 && said.iter().all(|line| line.ends_with(what)),
            "{said:?}"
        );
        assert!(said[0].starts_with("a wait is open for ") && said[1].starts_with("a wait ended"));
    }

    /// A shared event made at a value other than 0 is set to it, after its create.
    #[test]
    fn a_shared_event_starts_at_its_initial_value() {
        let (p, mut dec) = setup();
        let mark = p.call_log().mark();
        create_events(&p, &mut dec, 3);
        let sels = p.call_log().sels_since(mark);
        let made = sels.iter().position(|s| *s == "newSharedEvent").unwrap();
        let set = sels.iter().position(|s| *s == "setSignaledValue:").unwrap();
        assert!(made < set);

        // At 0 nothing is set.
        let (p, mut dec) = setup();
        let mark = p.call_log().mark();
        create_events(&p, &mut dec, 0);
        assert!(!p.call_log().sels_since(mark).contains(&"setSignaledValue:"));
    }

    /// The buffer's event ops are carried between its encoders, in stream order. Once it
    /// finishes, the value it signalled the shared event to goes to the guest ahead of its
    /// completion record; the plain event's signal has no value the guest reads, and is not
    /// posted.
    #[test]
    fn a_command_buffer_signals_and_waits_between_encoders() {
        let (p, mut dec) = setup();
        let device = p.device();
        create_events(&p, &mut dec, 0);

        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            signals.lock().push((m.header.r#type, m.obj_id, m.value));
        }));
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions.lock().push((m.header.r#type, m.cb_obj_id, 0));
        }));

        let mut ops = event_op(RGFX_OP_WAIT_EVENT, 6, 1);
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 9));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 6, 2));
        let mark = p.call_log().mark();
        let message = command_buffer_message(110, 56, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let want = [
            "commandBuffer",
            "encodeWaitForEvent:value:",
            "blitCommandEncoder",
            "endEncoding",
            "encodeSignalEvent:value:",
            "encodeSignalEvent:value:",
            "addCompletionSeenHandler",
            "commit",
        ];
        let got: Vec<&str> = p
            .call_log()
            .sels_since(mark)
            .into_iter()
            .filter(|s| want.contains(s))
            .collect();
        assert_eq!(got, want);
        assert!(posted.lock().is_empty());

        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 7, 9),
                (RGFX_EVT_CB_COMPLETE, 110, 0)
            ]
        );
    }

    /// A shared event's signal the buffer runs more work after (an encoder, or a wait) goes to the
    /// guest as the host's event reaches its value, before the buffer completes, and not again at
    /// its completion; one at the buffer's end goes at its completion, ahead of it. The CPU's set
    /// stands in for the GPU reaching the signal. So does a stand-in's signal before its wait.
    #[test]
    fn a_signal_before_more_of_its_buffer_goes_as_the_event_reaches_it() {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RgfxOpSetPipelineState,
        };
        use reims_vgpu_graphics::wire::RGFX_CB_INTERNAL;
        use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;
        let (p, mut dec) = setup();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            signals.lock().push((m.header.r#type, m.obj_id, m.value));
        }));
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, u64::from(m.status)));
        }));
        let reach = |dec: &GraphicsDecoder<FakePlatform>, value: u64| {
            let Some(ObjHandle::SharedEvent(event)) = dec.object(7) else {
                panic!("no shared event 7");
            };
            event.set_signaled_value(value);
        };

        // A blit, signal 3, a blit, signal 4, and a wait for 5 after a signal of 5's event to 1
        // (the plain event's signal, posted never).
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 3));
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 4));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 6, 1));
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 6, 1));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 9));
        let mark = p.call_log().mark();
        let message = command_buffer_message(140, 64, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let asked = p.call_log().sels_since(mark);
        let asked = asked
            .iter()
            .filter(|s| **s == "notifyListener:atValue:block:")
            .count();
        assert_eq!(asked, 2, "the signals to 3 and 4, not the one at the end");
        assert!(posted.lock().is_empty());
        reach(&dec, 3);
        assert_eq!(*posted.lock(), [(RGFX_EVT_EVENT_SIGNALLED, 7, 3)]);
        reach(&dec, 4);
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 7, 3),
                (RGFX_EVT_EVENT_SIGNALLED, 7, 4),
                (RGFX_EVT_EVENT_SIGNALLED, 7, 9),
                (RGFX_EVT_CB_COMPLETE, 140, 0),
            ]
        );

        // A value the event is at already goes as the buffer is walked.
        posted.lock().clear();
        let mut ops = event_op(RGFX_OP_SIGNAL_EVENT, 7, 2);
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let message = command_buffer_message(141, 65, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(*posted.lock(), [(RGFX_EVT_EVENT_SIGNALLED, 7, 2)]);
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 7, 2),
                (RGFX_EVT_CB_COMPLETE, 141, 0)
            ]
        );

        // A stand-in for a buffer that faults: its signal to 10 before its wait for 11 goes as the
        // event reaches 10, its signal to 12 at its completion.
        posted.lock().clear();
        let mut ops = op(
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            RgfxComputePassDesc::default().as_bytes(),
        );
        // Pipeline 99 is nothing the decoder holds: the walk faults here.
        ops.extend(op(
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
            RgfxOpSetPipelineState {
                pipeline_obj_id: 99,
            }
            .as_bytes(),
        ));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 10));
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 7, 11));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 12));
        let message = command_buffer_message(142, 66, &ops);
        assert!(dec.decode(&device, &message).is_err());
        assert!(dec.stand_in_for_failed(&device, &message).unwrap());
        assert!(posted.lock().is_empty());
        reach(&dec, 10);
        assert_eq!(*posted.lock(), [(RGFX_EVT_EVENT_SIGNALLED, 7, 10)]);
        reach(&dec, 11);
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 7, 10),
                (RGFX_EVT_EVENT_SIGNALLED, 7, 12),
                (RGFX_EVT_CB_COMPLETE, 142, u64::from(RGFX_CB_INTERNAL)),
            ]
        );
    }

    /// A walk that passes a shared event's signal it runs more work after, and then faults, asked
    /// for a notification as the event reaches the value ([`Signals`]); its stand-in carries the
    /// signal too. The guest is told of the value once: the faulted walk's notification posts
    /// nothing once its signals are dropped ([`Finisher`]), and the stand-in's completion posts it,
    /// ahead of the buffer's failure, however the event reached it before.
    #[test]
    fn a_faulted_walk_s_signal_is_posted_once() {
        use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;
        let (p, mut dec) = setup();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            signals.lock().push((m.header.r#type, m.obj_id, m.value));
        }));
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, u64::from(m.status)));
        }));
        // A signal of 7 to 2 with a blit after it, then a wait for event 99, which the process
        // does not hold: the walk faults there, past the signal.
        let mut ops = event_op(RGFX_OP_SIGNAL_EVENT, 7, 2);
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 99, 1));
        let mark = p.call_log().mark();
        let message = command_buffer_message(160, 80, &ops);
        assert!(dec.decode(&device, &message).is_err());
        let asked = (p.call_log().sels_since(mark).into_iter())
            .filter(|sel| *sel == "notifyListener:atValue:block:")
            .count();
        assert_eq!(asked, 1, "the walk asked as it passed the signal");
        assert!(dec.stand_in_for_failed(&device, &message).unwrap());
        // The GPU reaches the signal (the CPU's set stands in for it), then the stand-in ends.
        let Some(ObjHandle::SharedEvent(event)) = dec.object(7) else {
            panic!("no shared event 7");
        };
        event.set_signaled_value(2);
        p.world().complete_all(CompleteOn::Caller);
        let posted = posted.lock();
        let told = (posted.iter())
            .filter(|&&post| post == (RGFX_EVT_EVENT_SIGNALLED, 7, 2))
            .count();
        assert_eq!(told, 1, "{posted:?}");
        assert_eq!(
            posted.last().map(|&(kind, cb, _)| (kind, cb)),
            Some((RGFX_EVT_CB_COMPLETE, 160)),
            "{posted:?}"
        );
    }

    /// A signal of a shared event whose create the host refused goes to the guest with its buffer's
    /// completion, ahead of it, though the buffer runs more work after it: the host holds no event
    /// a notification could watch, and a post as the walk reaches it could come before the GPU's
    /// work before it is done. Its wait is dropped, and so is everything the platform would carry.
    /// The completion fails with Metal's invalid-resource error, telling the guest of the event.
    #[test]
    fn a_refused_shared_event_s_signal_goes_with_its_buffer_s_completion() {
        let (p, mut dec) = setup();
        let device = p.device();
        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            signals.lock().push((m.header.r#type, m.obj_id, m.value));
        }));
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, u64::from(m.status)));
        }));
        p.script().push("newSharedEvent", Step::Nil);
        let create = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 8,
            initial_value: 0,
        };
        assert!(
            dec.decode_refusing(&device, create.as_bytes())
                .unwrap()
                .is_err()
        );

        let mut ops = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 8, 1));
        ops.extend(event_op(RGFX_OP_WAIT_EVENT, 8, 2));
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let mark = p.call_log().mark();
        let message = command_buffer_message(143, 67, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let sels = p.call_log().sels_since(mark);
        for dropped in [
            "notifyListener:atValue:block:",
            "encodeSignalEvent:value:",
            "encodeWaitForEvent:value:",
        ] {
            assert!(!sels.contains(&dropped), "{dropped}");
        }
        assert!(posted.lock().is_empty(), "posted as the walk reached it");
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 8, 1),
                (
                    RGFX_EVT_CB_COMPLETE,
                    143,
                    u64::from(RGFX_CB_INVALID_RESOURCE)
                )
            ]
        );
    }

    /// A buffer that faults at an op is stood in for on its queue by one of its event ops alone,
    /// the waits and signals of the events the decoder holds, in stream order: its completion
    /// posts the shared event's value, then the buffer's failure. A buffer naming no queue the
    /// decoder holds has no stand-in.
    #[test]
    fn a_faulted_command_buffer_is_stood_in_for_by_its_event_ops() {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RgfxOpSetPipelineState,
        };
        use reims_vgpu_graphics::wire::RGFX_CB_INTERNAL;
        let (p, mut dec) = setup();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            signals.lock().push((m.header.r#type, m.obj_id, m.value));
        }));
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, u64::from(m.status)));
        }));

        let mut ops = event_op(RGFX_OP_WAIT_EVENT, 6, 1);
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 9));
        ops.extend(op(
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            RgfxComputePassDesc::default().as_bytes(),
        ));
        // Pipeline 99 is nothing the decoder holds: the walk faults here.
        ops.extend(op(
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
            RgfxOpSetPipelineState {
                pipeline_obj_id: 99,
            }
            .as_bytes(),
        ));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 99, 3));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 10));
        let message = command_buffer_message(120, 60, &ops);
        assert!(dec.decode(&device, &message).is_err());
        assert!(posted.lock().is_empty());

        let mark = p.call_log().mark();
        assert!(dec.stand_in_for_failed(&device, &message).unwrap());
        let want = [
            "commandBuffer",
            "encodeWaitForEvent:value:",
            "encodeSignalEvent:value:",
            "encodeSignalEvent:value:",
            "addCompletionSeenHandler",
            "commit",
        ];
        let got: Vec<&str> = p
            .call_log()
            .sels_since(mark)
            .into_iter()
            .filter(|s| want.contains(s) || s.contains("Encoder"))
            .collect();
        assert_eq!(got, want);
        assert!(posted.lock().is_empty());
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 7, 9),
                (RGFX_EVT_EVENT_SIGNALLED, 7, 10),
                (RGFX_EVT_CB_COMPLETE, 120, u64::from(RGFX_CB_INTERNAL)),
            ]
        );

        let mut elsewhere = command_buffer_message(121, 61, &ops);
        let queue = std::mem::offset_of!(RgfxCommandBuffer, queue_obj_id);
        elsewhere[queue..queue + 8].copy_from_slice(&99u64.to_le_bytes());
        assert!(!dec.stand_in_for_failed(&device, &elsewhere).unwrap());
    }

    /// A buffer whose `op_bytes` count fewer than its message's ops is refused as malformed, none
    /// of its ops carried out, and is stood in for by all of its event ops, those past the count
    /// among them, so none is dropped with the ops the count leaves out.
    #[test]
    fn a_buffer_whose_op_bytes_are_short_is_refused_and_stood_in_for_by_all_its_events() {
        use reims_vgpu_graphics::wire::RGFX_CB_INTERNAL;
        let (p, mut dec) = setup();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            signals.lock().push((m.header.r#type, m.obj_id, m.value));
        }));
        let completions = Arc::clone(&posted);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, u64::from(m.status)));
        }));

        let mut ops = event_op(RGFX_OP_SIGNAL_EVENT, 7, 4);
        let first = ops.len() as u64;
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 5));
        let mut message = command_buffer_message(130, 70, &ops);
        let op_bytes = std::mem::offset_of!(RgfxCommandBuffer, op_bytes);
        message[op_bytes..op_bytes + 8].copy_from_slice(&first.to_le_bytes());
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &message).unwrap(),
            Err(DecodeError::Malformed)
        );
        assert!(!p.call_log().sels_since(mark).contains(&"commit"));
        assert!(posted.lock().is_empty());

        assert!(dec.stand_in_for_failed(&device, &message).unwrap());
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 7, 4),
                (RGFX_EVT_EVENT_SIGNALLED, 7, 5),
                (RGFX_EVT_CB_COMPLETE, 130, u64::from(RGFX_CB_INTERNAL)),
            ]
        );
    }

    /// A buffer whose commit the platform refuses after its handlers were added (a death at the
    /// commit, which the lane's scope takes, or a raise there) is not carried out, and the process
    /// goes on: its handlers never run, its stand-in posts its signal and its failure once, Metal's
    /// out-of-memory error where the commit was refused for want of memory and its internal error
    /// otherwise, and the queue's next buffer is committed and completes.
    #[test]
    fn a_commit_refused_after_its_handlers_were_added_fails_that_buffer_alone() {
        use reims_vgpu_graphics::wire::{RGFX_CB_INTERNAL, RGFX_CB_OK};
        for (step, death, code) in [
            (Step::crash(), true, 1_u32),
            (
                Step::raise("NSInternalInconsistencyException", "refused"),
                false,
                1,
            ),
            (Step::RaiseMemory, false, 8),
        ] {
            let (p, mut dec) = setup();
            let device = p.device();
            create_events(&p, &mut dec, 0);
            let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
            let signals = Arc::clone(&posted);
            dec.set_signal_sink(Arc::new(move |m| {
                signals.lock().push((m.header.r#type, m.obj_id, m.value));
            }));
            let completions = Arc::clone(&posted);
            let codes = Arc::new(Mutex::new(Vec::new()));
            let failed = Arc::clone(&codes);
            dec.set_completion_sink(Arc::new(move |m| {
                failed.lock().push(m.error_code);
                completions
                    .lock()
                    .push((m.header.r#type, m.cb_obj_id, u64::from(m.status)));
            }));

            let mut ops = render_ops();
            ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 4));
            let message = command_buffer_message(160, 90, &ops);
            p.script().push("commit", step);
            let mark = p.call_log().mark();
            let outcome = refusing(|| dec.decode(&device, &message));
            let raise = outcome.as_ref().expect_err("the commit was refused");
            assert_eq!(
                raise.to_string().contains("refused: platform call commit"),
                death,
                "{raise}"
            );
            let sels = p.call_log().sels_since(mark);
            let seen = sels.iter().position(|&s| s == "addCompletionSeenHandler");
            let commit = sels.iter().position(|&s| s == "commit");
            assert!(seen.is_some() && seen < commit, "{sels:?}");
            dec.end_message();
            assert!(posted.lock().is_empty());

            assert!(dec.stand_in_or_wait(&device, &message, &outcome, true));
            dec.end_message();
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(
                *posted.lock(),
                [
                    (RGFX_EVT_EVENT_SIGNALLED, 7, 4),
                    (RGFX_EVT_CB_COMPLETE, 160, u64::from(RGFX_CB_INTERNAL)),
                ]
            );

            assert_eq!(*codes.lock(), [code], "{raise}");

            posted.lock().clear();
            let next = command_buffer_message(161, 91, &render_ops());
            assert_eq!(dec.decode(&device, &next).unwrap(), Ok(()));
            dec.end_message();
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(
                *posted.lock(),
                [(RGFX_EVT_CB_COMPLETE, 161, u64::from(RGFX_CB_OK))]
            );
        }
    }

    /// A stand-in whose own commit the platform refuses, as where memory runs out for the buffer
    /// and for its stand-in, ends in error in its place: its signals are made and go to the guest
    /// ahead of the buffer's failure, so nothing waits for one for good. One that waits for a
    /// decode its walk handed off is made again once the decode is done.
    #[test]
    fn a_stand_in_whose_commit_is_refused_makes_its_signals() {
        for handed_off in [false, true] {
            let (p, mut dec) = setup();
            let device = p.device();
            let decodes = handed_off.then(|| decode_setup(&p, &mut dec));
            let event = RgfxObjectCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_EVENT_CREATE, size_of::<RgfxObjectCreate>(), 0),
                obj_id: 70,
            };
            assert_eq!(dec.decode(&device, event.as_bytes()).unwrap(), Ok(()));
            let shared = RgfxSharedEventCreate {
                header: RgfxMsgHeader::of(
                    RGFX_CMD_SHARED_EVENT_CREATE,
                    size_of::<RgfxSharedEventCreate>(),
                    0,
                ),
                obj_id: 71,
                initial_value: 0,
            };
            assert_eq!(dec.decode(&device, shared.as_bytes()).unwrap(), Ok(()));
            let posted = Arc::new(Mutex::new(Vec::<(u32, u64, u64)>::new()));
            let signals = Arc::clone(&posted);
            dec.set_signal_sink(Arc::new(move |m| {
                signals.lock().push((m.header.r#type, m.obj_id, m.value));
            }));
            let completions = Arc::clone(&posted);
            dec.set_completion_sink(Arc::new(move |m| {
                completions
                    .lock()
                    .push((m.header.r#type, m.cb_obj_id, u64::from(m.status)));
            }));
            // Signals of the plain event 70 and of the shared event 71, around the decode, and a
            // wait for event 99, which the process does not hold: the walk faults there.
            let mut ops = event_op(RGFX_OP_SIGNAL_EVENT, 70, 3);
            if handed_off {
                ops.extend(decode_ops());
            }
            ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 71, 4));
            ops.extend(event_op(RGFX_OP_WAIT_EVENT, 99, 1));
            let message = command_buffer_message(170, 95, &ops);
            let outcome = dec.decode(&device, &message);
            assert!(outcome.is_err());
            if let Some(decodes) = &decodes {
                // The decode done, so the wait for it on the CPU ends at once.
                decodes.events.lock()[0].set_signaled_value(1);
            }
            p.script().push("commit", Step::RaiseMemory);
            assert!(dec.stand_in_or_wait(&device, &message, &outcome, true));
            dec.end_message();
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(
                *posted.lock(),
                [
                    (RGFX_EVT_EVENT_SIGNALLED, 71, 4),
                    (RGFX_EVT_CB_COMPLETE, 170, u64::from(RGFX_CB_INTERNAL)),
                ],
                "handed off: {handed_off}"
            );
            let Some(ObjHandle::Event(plain)) = dec.object(70) else {
                panic!("no event 70");
            };
            assert_eq!(event_value(plain.obj()), 3, "handed off: {handed_off}");
        }
    }

    /// An event op with an encoder open faults the exec, as does one naming no event.
    #[test]
    fn an_event_op_inside_an_encoder_or_naming_no_event_faults() {
        let (p, mut dec) = setup();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 1));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        assert!(
            dec.decode(&device, &command_buffer_message(111, 1, &ops))
                .is_err()
        );

        // The buffer 2 is no event; 99 is nothing.
        for named in [2, 99] {
            let ops = event_op(RGFX_OP_WAIT_EVENT, named, 1);
            assert!(
                dec.decode(&device, &command_buffer_message(112, 1, &ops))
                    .is_err()
            );
        }
    }

    /// `SHARED_EVENT_SET_VALUE` sets the shared event it names; naming anything else is a bad
    /// reference.
    #[test]
    fn a_cpu_set_reaches_the_shared_event() {
        let (p, mut dec) = setup();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let set = |obj_id| RgfxSharedEventSetValue {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_SET_VALUE,
                size_of::<RgfxSharedEventSetValue>(),
                0,
            ),
            obj_id,
            value: 12,
        };
        let mark = p.call_log().mark();
        assert_eq!(dec.decode(&device, set(7).as_bytes()).unwrap(), Ok(()));
        assert!(p.call_log().sels_since(mark).contains(&"setSignaledValue:"));
        for named in [6, 2, 99] {
            assert_eq!(
                dec.decode(&device, set(named).as_bytes()).unwrap(),
                Err(DecodeError::BadReference)
            );
        }
    }

    /// A gate the first walk to reach it stops at, after its op `at`, until the test opens it.
    /// Whether a walk took the gate, stopped at it, and whether it is open; and their moves.
    type GateState = Arc<(
        Mutex<(bool, bool, bool)>,
        reims_vgpu_vulkan::core::sync::Condvar,
    )>;

    struct Gate(GateState);

    impl Gate {
        /// The gate, set on the walks of `dec`'s state.
        fn on(dec: &GraphicsDecoder<FakePlatform>, at: usize) -> Gate {
            let state = Arc::new((
                Mutex::new((false, false, false)),
                reims_vgpu_vulkan::core::sync::Condvar::new(),
            ));
            let hook = Arc::clone(&state);
            dec.set_walk_hook(Some(Arc::new(move |index: usize| {
                let (lock, moved) = &*hook;
                let mut s = lock.lock();
                // (taken by a walk, the walk stopped at it, open)
                if index != at || s.0 {
                    return;
                }
                s.0 = true;
                s.1 = true;
                moved.notify_all();
                while !s.2 {
                    moved.wait(&mut s);
                }
            })));
            Gate(state)
        }

        /// Waits for a walk to stop at the gate.
        fn reached(&self) {
            let (lock, moved) = &*self.0;
            let mut s = lock.lock();
            for _ in 0..crate::graphics::tests::PATIENCE {
                if s.1 {
                    return;
                }
                moved.wait_for(&mut s, std::time::Duration::from_millis(1));
            }
            panic!("no walk reached the gate");
        }

        /// Lets the walk stopped at the gate go on.
        fn open(&self) {
            let (lock, moved) = &*self.0;
            lock.lock().2 = true;
            moved.notify_all();
        }
    }

    /// On the Vulkan platform, a buffer a decoder's table stores is told the guest's id for it
    /// (`super::tables`'s `name_for_loss`): as the guest's destroy lets go of it, its device's
    /// history of released ranges records it by that id, whose bits from 40 are its context, with
    /// the range it had.
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: a real-time wait for the release
    fn on_vulkan_a_destroyed_buffer_s_release_names_its_guest_id_and_context() {
        use reims_vgpu_graphics::wire::RGFX_CONTEXT_OBJ_ID_SHIFT;
        use reims_vgpu_vulkan::RtPlatform;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::rt_platform::fault::ObjectKind;

        use crate::platform::ApiPlatform as _;

        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        // A platform of the test's own, whose device goes before the process exits.
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<RtPlatform>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let id = (3 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 0x21;
        assert_eq!(dec.decode(&device, &buffer_create(id)).unwrap(), Ok(()));
        let Some(ObjHandle::Buffer(buffer)) = dec.object(id) else {
            panic!("no buffer {id:#x}");
        };
        let range = (buffer.gpu_address(), buffer.length());
        assert_eq!(dec.decode(&device, &destroy(id)).unwrap(), Ok(()));
        let released = || {
            let (kept, _) = device.releases().kept();
            kept.into_iter().find(|release| release.id == id)
        };
        let mut waited = 0;
        while released().is_none() && waited < 1000 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited += 1;
        }
        let entry = released().expect("the buffer's release in its device's history");
        assert_eq!(
            (entry.kind, entry.context(), entry.storage),
            (ObjectKind::Buffer, 3, 0)
        );
        assert_eq!((entry.gpu_address, entry.len), range);
    }

    fn destroy(obj_id: u64) -> Vec<u8> {
        body_of(&reims_vgpu_graphics::wire::RgfxObjectDestroy {
            header: RgfxMsgHeader::of(
                reims_vgpu_graphics::wire::RGFX_CMD_OBJECT_DESTROY,
                size_of::<reims_vgpu_graphics::wire::RgfxObjectDestroy>(),
                0,
            ),
            obj_id,
        })
    }

    fn buffer_create(obj_id: u64) -> Vec<u8> {
        body_of(&RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id,
            length: 64,
            ..RgfxBufferCreate::default()
        })
    }

    /// The gone entries context 0's table keeps for open views.
    fn kept(dec: &GraphicsDecoder<FakePlatform>) -> usize {
        dec.context_state(0).map_or(0, |c| c.gone_len())
    }

    /// A command buffer's walk names objects as its context's table was at its begin, the
    /// changes ring 0 carries out meanwhile unseen: each outcome is the one the buffer had,
    /// carried out whole before them, as under one lock (docs/graphics-kext/design.md, "What a
    /// walk sees"). Destroys mid-walk, of the buffer and textures it names, and an id destroyed,
    /// made again and destroyed again, leave the walk naming the objects it began with, which are
    /// let go of once it ends; the object made after its begin, which it cannot name, is let go of
    /// at its destroy; ring 0 is not held up meanwhile.
    #[test]
    fn a_walk_names_what_its_table_held_at_its_begin() {
        let (p, dec) = setup();
        let device = p.device();
        let original = Arg::obj(match dec.object(2) {
            Some(ObjHandle::Buffer(b)) => b,
            _ => panic!("no buffer 2"),
        });
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        let mut walker = dec.sender(None, super::super::Sinks::default());
        drop(dec);
        let gate = Gate::on(&ring0, 0);
        let message = command_buffer_message(100, 1, &render_ops());
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| {
                let outcome = walker.decode(&p.device(), &message).unwrap();
                walker.end_message();
                outcome
            });
            gate.reached();
            for m in [
                destroy(5),
                destroy(2),
                buffer_create(2),
                destroy(2),
                destroy(3),
            ] {
                assert_eq!(ring0.decode(&device, &m).unwrap(), Ok(()));
            }
            assert_eq!(ring0.object_count(), 2, "the queue and texture 4");
            assert_eq!(
                kept(&ring0),
                3,
                "kept for the walk: 5, 2 and 3, not the 2 made after its begin"
            );
            gate.open();
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(kept(&ring0), 0, "let go of with the walk");
        let bound = p.call_log().calls_to("setVertexBuffer:offset:atIndex:");
        assert_eq!(
            bound.last().unwrap().args[0],
            original,
            "the buffer it began with"
        );
    }

    /// A walk does not name an object made after its begin, as one carried out whole before the
    /// create would not: it fails at the op, as one naming an object destroyed before its begin.
    #[test]
    fn a_walk_names_nothing_made_after_its_begin() {
        let (p, dec) = setup();
        let device = p.device();
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        let mut walker = dec.sender(None, super::super::Sinks::default());
        drop(dec);
        // Destroyed before the begin: the op naming it faults.
        assert_eq!(ring0.decode(&device, &destroy(3)).unwrap(), Ok(()));
        let message = command_buffer_message(100, 1, &render_ops());
        assert!(walker.decode(&device, &message).is_err());
        // Made after the begin: not named.
        let gate = Gate::on(&ring0, 0);
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&p.device(), &message).map_err(|_| ()));
            gate.reached();
            let index = RgfxBufferCreate {
                length: 65536,
                ..RgfxBufferCreate::read_from_bytes(&buffer_create(3)).unwrap()
            };
            assert_eq!(ring0.decode(&device, index.as_bytes()).unwrap(), Ok(()));
            gate.open();
            assert!(
                walk.join().unwrap().is_err(),
                "named the buffer made after its begin"
            );
        });
        // A walk begun after the create names it.
        ring0.set_walk_hook(None);
        assert_eq!(walker.decode(&device, &message).unwrap(), Ok(()));
    }

    /// Queue 1's ring as a removal from its context's table reads it: the highest seqno of a
    /// command buffer published on it, taken or not, which the test sets.
    fn buffers_published(dec: &GraphicsDecoder<FakePlatform>) -> Arc<std::sync::atomic::AtomicU64> {
        let published = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let read = Arc::clone(&published);
        dec.queue_buffers_made(1, Arc::new(move || Some(read.load(Ordering::SeqCst))));
        published
    }

    /// The platform's buffer `obj_id` names in `dec`'s tables, its view of them let go of.
    fn platform_buffer(dec: &mut GraphicsDecoder<FakePlatform>, obj_id: u64) -> ObjId {
        let id = match dec.object(obj_id) {
            Some(ObjHandle::Buffer(b)) => b.id(),
            _ => panic!("no buffer {obj_id}"),
        };
        dec.end_message();
        id
    }

    /// Whether the platform still holds buffer `id`.
    fn holds(p: &FakePlatform, id: ObjId) -> bool {
        p.world().live("MTLBuffer").contains(&id)
    }

    /// A destroy ring 0 carries out while a command buffer its process posted before it on a
    /// queue's ring is not yet committed (here, not yet taken) keeps the object for it, though the
    /// buffer's view, taken after the destroy, does not name it (its work reaches objects through
    /// argument buffers and heaps it names no entry of): the platform lets go of the object once
    /// that buffer is committed, before the buffer completes. The destroy holds up nothing.
    #[test]
    fn a_destroy_waits_for_the_commit_of_a_buffer_posted_before_it() {
        let (p, mut dec) = setup();
        let device = p.device();
        let published = buffers_published(&dec);
        let buffer = platform_buffer(&mut dec, 3);
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        let mut queue = dec.sender(Some(0), super::super::Sinks::default());
        drop(dec);
        // Buffer 7 is on queue 1's ring as ring 0 takes the destroy.
        published.store(7, Ordering::SeqCst);
        assert_eq!(ring0.decode(&device, &destroy(3)).unwrap(), Ok(()));
        ring0.end_message();
        assert_eq!(kept(&ring0), 1, "kept for the buffer posted before it");
        assert!(
            holds(&p, buffer),
            "let go of before the buffer posted first"
        );
        // Its view, taken now, does not name it; its commit lets it go.
        let message = command_buffer_message(100, 7, &[]);
        assert_eq!(queue.decode(&device, &message).unwrap(), Ok(()));
        queue.end_message();
        assert_eq!(kept(&ring0), 0);
        assert!(!holds(&p, buffer), "kept past the buffer's commit");
        p.world().complete_all(CompleteOn::Caller);
        // A destroy with every buffer published committed waits for nothing.
        let other = platform_buffer(&mut ring0, 2);
        assert_eq!(ring0.decode(&device, &destroy(2)).unwrap(), Ok(()));
        assert_eq!(kept(&ring0), 0);
        assert!(!holds(&p, other));
    }

    /// A make behind a destroy that waits for a buffer's commit is carried out at once, as is one
    /// over a live id, whose old object then waits for the same buffer: neither is held, and both
    /// old objects go at the buffer's commit.
    #[test]
    fn a_make_behind_a_waiting_destroy_is_not_held() {
        let (p, mut dec) = setup();
        let device = p.device();
        let published = buffers_published(&dec);
        let destroyed = platform_buffer(&mut dec, 3);
        let replaced = platform_buffer(&mut dec, 2);
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        let mut queue = dec.sender(Some(0), super::super::Sinks::default());
        drop(dec);
        published.store(7, Ordering::SeqCst);
        assert_eq!(ring0.decode(&device, &destroy(3)).unwrap(), Ok(()));
        let objects = ring0.object_count();
        assert_eq!(ring0.decode(&device, &buffer_create(6)).unwrap(), Ok(()));
        assert_eq!(ring0.object_count(), objects + 1, "made at once");
        assert!(ring0.object(6).is_some());
        ring0.end_message();
        // Made again over a live id: the new one at once, the old one kept for the buffer.
        assert_eq!(ring0.decode(&device, &buffer_create(2)).unwrap(), Ok(()));
        ring0.end_message();
        assert_ne!(platform_buffer(&mut ring0, 2), replaced, "the new one");
        assert_eq!(kept(&ring0), 2);
        assert!(holds(&p, destroyed) && holds(&p, replaced));
        let message = command_buffer_message(100, 7, &[]);
        assert_eq!(queue.decode(&device, &message).unwrap(), Ok(()));
        queue.end_message();
        assert_eq!(kept(&ring0), 0);
        assert!(!holds(&p, destroyed) && !holds(&p, replaced));
    }

    /// A command buffer that fails, as one refused at its decode does, still raises its queue's
    /// commit mark as its message ends: a destroy that waits for it waits no more, rather than until
    /// its queue ends.
    #[test]
    fn a_destroy_waits_no_more_for_a_buffer_that_failed() {
        let (p, mut dec) = setup();
        let device = p.device();
        let published = buffers_published(&dec);
        let buffer = platform_buffer(&mut dec, 3);
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        let mut queue = dec.sender(Some(0), super::super::Sinks::default());
        drop(dec);
        published.store(7, Ordering::SeqCst);
        assert_eq!(ring0.decode(&device, &destroy(3)).unwrap(), Ok(()));
        assert!(holds(&p, buffer));
        // It names buffer 9, which its process never made.
        let message = command_buffer_message(100, 7, &draw_ops(9, 0, 0));
        assert!(!matches!(queue.decode(&device, &message), Ok(Ok(()))));
        queue.end_message();
        assert_eq!(kept(&ring0), 0);
        assert!(!holds(&p, buffer), "kept past the failed buffer's end");
    }

    /// A destroy that waits for a buffer of a queue that then ends (its destroy) waits no more:
    /// the queue commits nothing more, and no view is open.
    #[test]
    fn a_destroy_waits_no_more_for_the_buffers_of_a_queue_that_ended() {
        let (p, mut dec) = setup();
        let device = p.device();
        let published = buffers_published(&dec);
        let buffer = platform_buffer(&mut dec, 3);
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        drop(dec);
        published.store(7, Ordering::SeqCst);
        assert_eq!(ring0.decode(&device, &destroy(3)).unwrap(), Ok(()));
        assert!(holds(&p, buffer));
        assert_eq!(ring0.decode(&device, &destroy(1)).unwrap(), Ok(()));
        assert_eq!(kept(&ring0), 0);
        assert!(!holds(&p, buffer), "kept past its queue's end");
    }

    /// A flag a block's release's answer sets, and the answer.
    fn answer_flag() -> (Arc<AtomicBool>, super::super::DrainAnswer) {
        let answered = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&answered);
        (
            answered,
            Box::new(move || set.store(true, Ordering::SeqCst)),
        )
    }

    /// A block's release while a command buffer its context's queue published before it is
    /// not yet begun waits for that buffer: not answered at the release, nor at the buffer's
    /// commit, but once the buffer has completed, as a release waits for a buffer begun before it.
    /// A release with every buffer published committed waits only for the buffers in flight.
    #[test]
    fn a_block_s_release_waits_for_a_buffer_published_before_it() {
        let (p, dec) = setup();
        let device = p.device();
        let published = buffers_published(&dec);
        let mut queue = dec.sender(Some(0), super::super::Sinks::default());
        published.store(7, Ordering::SeqCst);
        let (answered, answer) = answer_flag();
        drop(dec.drain_context_after_published(0, answer));
        assert!(
            !answered.load(Ordering::SeqCst),
            "answered before the buffer posted first was begun"
        );
        let message = command_buffer_message(100, 7, &[]);
        assert_eq!(queue.decode(&device, &message).unwrap(), Ok(()));
        queue.end_message();
        assert!(
            !answered.load(Ordering::SeqCst),
            "answered before the buffer posted first completed"
        );
        p.world().complete_all(CompleteOn::Caller);
        assert!(answered.load(Ordering::SeqCst), "never answered");
        // Every buffer published committed and finished: answered at once.
        let (answered, answer) = answer_flag();
        drop(dec.drain_context_after_published(0, answer));
        assert!(answered.load(Ordering::SeqCst));
    }

    /// A block's release that waits for a buffer published before it waits no more where
    /// the buffer's queue ends (its destroy, or its context's close) or the device is reset, as
    /// none of the buffer runs after that: answered with the buffer never begun.
    #[test]
    fn a_block_s_release_waits_no_more_for_a_queue_that_ended_or_a_reset() {
        for reset in [false, true] {
            let (p, dec) = setup();
            let device = p.device();
            let published = buffers_published(&dec);
            let mut ring0 = dec.sender(None, super::super::Sinks::default());
            published.store(7, Ordering::SeqCst);
            let (answered, answer) = answer_flag();
            drop(dec.drain_context_after_published(0, answer));
            assert!(!answered.load(Ordering::SeqCst));
            if reset {
                dec.reset(&device);
            } else {
                assert_eq!(ring0.decode(&device, &destroy(1)).unwrap(), Ok(()));
                ring0.end_message();
            }
            assert!(
                answered.load(Ordering::SeqCst),
                "the wait outlived {}",
                if reset { "the reset" } else { "its queue" }
            );
        }
    }

    /// A context's close with a command buffer begun and one published behind it, never begun:
    /// the objects go once the begun buffer is done with them (its view closes after its commit),
    /// one its process destroyed before the close among them, which waited for the buffer behind;
    /// none is kept for the buffer that never comes.
    #[test]
    fn a_close_keeps_the_objects_for_the_buffers_in_flight() {
        let (p, mut dec) = setup();
        let device = p.device();
        let published = buffers_published(&dec);
        let destroyed = platform_buffer(&mut dec, 2);
        let named = platform_buffer(&mut dec, 3);
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        let mut queue = dec.sender(Some(0), super::super::Sinks::default());
        drop(dec);
        let message = command_buffer_message(100, 8, &[]);
        let begun = queue
            .begin_taken(&device, &message, Some(1), false)
            .unwrap()
            .unwrap();
        published.store(9, Ordering::SeqCst);
        assert_eq!(ring0.decode(&device, &destroy(2)).unwrap(), Ok(()));
        ring0.end_message();
        let (_, closed) = ring0.close_tables(&device, 0);
        closed.let_go();
        assert!(
            holds(&p, destroyed) && holds(&p, named),
            "let go of under the begun buffer"
        );
        assert_eq!(
            queue
                .finish_command_buffer(&device, &message, begun)
                .unwrap(),
            Ok(())
        );
        queue.end_message();
        assert!(
            !holds(&p, destroyed) && !holds(&p, named),
            "kept past the begun buffer"
        );
    }

    /// The ids [`each_named`] reads off an op stream: its compute ops' in stream order, each run's
    /// records each, nil ids, ops that name nothing and ops of other groups left out.
    #[test]
    fn a_stream_s_compute_names_come_in_order() {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, RGFX_OP_COMPUTE_SET_BUFFERS,
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RGFX_OP_COMPUTE_USE_HEAPS,
            RgfxComputeOpDispatchThreadgroups, RgfxHeapBinding, RgfxOpSetPipelineState,
            RgfxOpUseHeaps,
        };
        let mut ops = op(
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            RgfxComputePassDesc::default().as_bytes(),
        );
        ops.extend(op(
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
            RgfxOpSetPipelineState { pipeline_obj_id: 7 }.as_bytes(),
        ));
        ops.extend(op(RGFX_OP_COMPUTE_SET_BUFFERS, &set_buffers(&[11, 0, 12])));
        let mut heaps = RgfxOpUseHeaps { count: 1 }.as_bytes().to_vec();
        heaps.extend_from_slice(RgfxHeapBinding { heap_obj_id: 31 }.as_bytes());
        ops.extend(op(RGFX_OP_COMPUTE_USE_HEAPS, &heaps));
        ops.extend(op(
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS,
            RgfxComputeOpDispatchThreadgroups::default().as_bytes(),
        ));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        assert_eq!(named(&ops), [7, 11, 12, 31]);
    }

    /// The ids [`each_named`] reads off a render pass: its render ops' in stream order, each time
    /// an op names one, nil ids, ops that name nothing and the begin's attachments left out.
    #[test]
    fn a_stream_s_render_names_come_in_order() {
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body());
        ops.extend(op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RgfxOpSetPipelineState { pipeline_obj_id: 7 }.as_bytes(),
        ));
        for buffer_obj_id in [11, 0, 11] {
            ops.extend(op(
                RGFX_OP_RENDER_SET_VERTEX_BUFFER,
                RgfxOpSetBuffer {
                    buffer_obj_id,
                    offset: 0,
                    index: 0,
                }
                .as_bytes(),
            ));
            ops.extend(op(
                RGFX_OP_RENDER_DRAW_PRIMITIVES,
                RgfxOpDrawPrimitives {
                    primitive_type: 3,
                    vertex_start: 0,
                    vertex_count: 3,
                }
                .as_bytes(),
            ));
        }
        ops.extend(op(
            RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
            RgfxOpSetTexture {
                texture_obj_id: 21,
                index: 0,
            }
            .as_bytes(),
        ));
        ops.extend(op(
            RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES,
            RgfxOpDrawIndexedPrimitives {
                primitive_type: 3,
                index_count: 3,
                index_type: 0,
                index_buffer_obj_id: 12,
                index_buffer_offset: 0,
            }
            .as_bytes(),
        ));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        assert_eq!(named(&ops), [7, 11, 11, 21, 12]);
        let mut unknown = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body());
        unknown.extend(op(0x1fff, &[0; 8]));
        unknown.extend(op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RgfxOpSetPipelineState { pipeline_obj_id: 7 }.as_bytes(),
        ));
        assert_eq!(
            named(&unknown),
            Vec::<u64>::new(),
            "a render op the walk does not decode"
        );
    }

    /// [`each_named`] reads no further than the walk decodes: an op whose head counts more records
    /// than its body holds, whose length overruns the stream or is no multiple of 8, or a compute
    /// tag the walk does not decode ends the reading there; and an answer of false ends it at once.
    #[test]
    fn a_short_or_malformed_stream_ends_the_reading() {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_SET_BUFFERS, RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
            RgfxOpSetPipelineState,
        };
        let mut counted = op(RGFX_OP_COMPUTE_SET_BUFFERS, &set_buffers(&[11]));
        let mut short = set_buffers(&[12, 13]);
        // The head counts 3 records; the op holds 2.
        short[8..16].copy_from_slice(&3u64.to_le_bytes());
        counted.extend(op(RGFX_OP_COMPUTE_SET_BUFFERS, &short));
        counted.extend(op(RGFX_OP_COMPUTE_SET_BUFFERS, &set_buffers(&[14])));
        assert_eq!(
            named(&counted),
            [11],
            "the second op's records run past its body"
        );
        let mut cut = op(RGFX_OP_COMPUTE_SET_BUFFERS, &set_buffers(&[11]));
        cut.extend(op(RGFX_OP_COMPUTE_SET_BUFFERS, &set_buffers(&[12])));
        cut.truncate(cut.len() - 8);
        assert_eq!(named(&cut), [11], "the second op runs past the stream");
        let mut odd = op(
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
            RgfxOpSetPipelineState { pipeline_obj_id: 7 }.as_bytes(),
        );
        odd[4..8].copy_from_slice(&12u32.to_le_bytes());
        assert_eq!(named(&odd), Vec::<u64>::new());
        let mut unknown = op(0x2fff, &[0; 8]);
        unknown.extend(op(RGFX_OP_COMPUTE_SET_BUFFERS, &set_buffers(&[11])));
        assert_eq!(
            named(&unknown),
            Vec::<u64>::new(),
            "an op the walk does not decode"
        );
        let mut first = Vec::new();
        each_named(
            &op(RGFX_OP_COMPUTE_SET_BUFFERS, &set_buffers(&[11, 12, 13])),
            |id| {
                first.push(id);
                false
            },
        );
        assert_eq!(first, [11]);
    }

    /// The ids [`each_named`] reads off `ops`, in order.
    fn named(ops: &[u8]) -> Vec<u64> {
        let mut out = Vec::new();
        each_named(ops, |id| {
            out.push(id);
            true
        });
        out
    }

    /// A `SET_BUFFERS` body binding `ids` from slot 0, each at offset 256.
    fn set_buffers(ids: &[u64]) -> Vec<u8> {
        use reims_vgpu_graphics::ops::compute::{RgfxBufferBinding, RgfxOpBindRange};
        let mut body = body_of(&RgfxOpBindRange {
            location: 0,
            length: ids.len() as u64,
        });
        for &buffer_obj_id in ids {
            let binding = RgfxBufferBinding {
                buffer_obj_id,
                offset: 256,
            };
            body.extend_from_slice(binding.as_bytes());
        }
        body
    }

    /// The names a walk's compute ops give, found as it starts ([`each_named`]), are what its
    /// table held at its begin, as each op would have found them alone: destroys after the walk
    /// found them, of the buffers and the texture it binds, and an id destroyed, made again and
    /// destroyed again, leave it binding the objects it began with, let go of once it ends. One
    /// destroyed before its begin is found by neither, and stays unfound though made again
    /// mid-walk: the op naming it faults.
    #[test]
    fn a_walk_s_compute_names_found_at_its_start_are_its_begin_s() {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_SET_BUFFERS, RGFX_OP_COMPUTE_SET_TEXTURE, RgfxBufferBinding,
            RgfxOpBindRange, RgfxOpSetTexture,
        };
        let (p, dec) = setup();
        let device = p.device();
        let buffer = |id| match dec.object(id) {
            Some(ObjHandle::Buffer(b)) => b,
            _ => panic!("no buffer {id}"),
        };
        let bound = Arg::objs(&[Some(buffer(2)), Some(buffer(3))]);
        let textured = Arg::opt(match dec.object(5) {
            Some(ObjHandle::Texture(t)) => Some(t),
            _ => panic!("no texture 5"),
        });
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        let mut walker = dec.sender(None, super::super::Sinks::default());
        drop(dec);
        let mut ops = op(
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            RgfxComputePassDesc::default().as_bytes(),
        );
        let mut binds = body_of(&RgfxOpBindRange {
            location: 0,
            length: 2,
        });
        for buffer_obj_id in [2, 3] {
            let b = RgfxBufferBinding {
                buffer_obj_id,
                offset: 0,
            };
            binds.extend_from_slice(b.as_bytes());
        }
        ops.extend(op(RGFX_OP_COMPUTE_SET_BUFFERS, &binds));
        ops.extend(op(
            RGFX_OP_COMPUTE_SET_TEXTURE,
            RgfxOpSetTexture {
                texture_obj_id: 5,
                index: 0,
            }
            .as_bytes(),
        ));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let message = command_buffer_message(100, 1, &ops);
        // The gate stops the walk after its encoder's begin: past its start, before its binds.
        let gate = Gate::on(&ring0, 0);
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| {
                let outcome = walker.decode(&p.device(), &message).unwrap();
                walker.end_message();
                outcome
            });
            gate.reached();
            for m in [
                destroy(5),
                destroy(2),
                buffer_create(2),
                destroy(2),
                destroy(3),
            ] {
                assert_eq!(ring0.decode(&device, &m).unwrap(), Ok(()));
            }
            assert_eq!(kept(&ring0), 3, "kept for the walk: 5, 2 and 3");
            gate.open();
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(kept(&ring0), 0, "let go of with the walk");
        let log = p.call_log();
        assert_eq!(
            log.calls_to("setBuffers:offsets:withRange:")
                .last()
                .unwrap()
                .args[0],
            bound,
            "the buffers it began with"
        );
        assert_eq!(
            log.calls_to("setTexture:atIndex:").last().unwrap().args[0],
            textured,
            "the texture it began with"
        );
        // Buffer 2 is gone before this walk's begin, and made again while it walks: the walk
        // names neither, and faults at its bind; one begun after the make names it.
        let mut ops = op(
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            RgfxComputePassDesc::default().as_bytes(),
        );
        let mut bind = body_of(&RgfxOpBindRange {
            location: 0,
            length: 1,
        });
        let b = RgfxBufferBinding {
            buffer_obj_id: 2,
            offset: 0,
        };
        bind.extend_from_slice(b.as_bytes());
        ops.extend(op(RGFX_OP_COMPUTE_SET_BUFFERS, &bind));
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
        let message = command_buffer_message(101, 2, &ops);
        ring0.set_walk_hook(None);
        let gate = Gate::on(&ring0, 0);
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| walker.decode(&p.device(), &message).map_err(|_| ()));
            gate.reached();
            assert_eq!(ring0.decode(&device, &buffer_create(2)).unwrap(), Ok(()));
            gate.open();
            assert!(
                walk.join().unwrap().is_err(),
                "named the buffer made after its begin"
            );
        });
        ring0.set_walk_hook(None);
        assert_eq!(walker.decode(&device, &message).unwrap(), Ok(()));
    }

    /// A context's close leaves the decoder no state of it, whatever comes after: a command buffer
    /// handed over after the close (taken off its ring before it) is refused unrun, as a closed
    /// context's, and makes it none; a drain begun after the close (a release the kext posted
    /// behind it) makes none, and ends after the close's own.
    #[test]
    fn a_closed_context_s_late_arrivals_make_no_state() {
        let (p, dec) = setup();
        let device = p.device();
        let ring0 = dec.sender(None, super::super::Sinks::default());
        let mut walker = dec.sender(Some(0), super::super::Sinks::default());
        let message = command_buffer_message(100, 1, &render_ops());
        assert_eq!(walker.decode(&device, &message).unwrap(), Ok(()));
        walker.end_message();
        assert_eq!(p.world().committed().len(), 1);

        let flag = |f: &Arc<AtomicBool>| -> super::super::DrainAnswer {
            let f = Arc::clone(f);
            Box::new(move || f.store(true, Ordering::Release))
        };
        let closed = Arc::new(AtomicBool::new(false));
        let released = Arc::new(AtomicBool::new(false));
        assert_eq!(ring0.drop_context(&device, 0), 5);
        drop(ring0.drain_context(0, true, flag(&closed)));
        assert_eq!(ring0.context_states(), 0);

        drop(ring0.drain_context(0, false, flag(&released)));
        let late = command_buffer_message(101, 2, &render_ops());
        let mut taken = dec.sender(Some(0), super::super::Sinks::default());
        assert!(matches!(
            taken.begin_taken(&device, &late, Some(1), false).unwrap(),
            Err(DecodeError::ContextClosed)
        ));
        taken.end_message();
        assert!(matches!(
            taken.decode(&device, &late).unwrap(),
            Err(DecodeError::ContextClosed)
        ));
        taken.end_message();
        assert_eq!(
            ring0.context_states(),
            0,
            "a late arrival made the closed context a state"
        );
        assert_eq!(p.world().committed().len(), 1, "a late buffer ran");

        assert!(!closed.load(Ordering::Acquire) && !released.load(Ordering::Acquire));
        p.world().complete_all(CompleteOn::Caller);
        assert!(closed.load(Ordering::Acquire), "the close was not answered");
        assert!(
            released.load(Ordering::Acquire),
            "the release was not answered"
        );
        assert_eq!(ring0.context_states(), 0);
        drop(device);
    }

    /// A release's read of what was in flight (`decode::InFlightRead`) counts the holds on the
    /// other contexts' drains, an open context's and a closed one's alike, and none on the
    /// releasing context's own: one for a command buffer committed and not complete, through the
    /// drain it holds and the later ones that drain holds, and none once it completed; and the
    /// releasing context's queues with a buffer posted on their rings and not yet committed
    #[test]
    fn a_release_s_read_counts_other_contexts_holds_and_its_own_uncommitted_queues() {
        use crate::trail::InFlight;

        let (p, dec) = setup();
        let device = p.device();
        let published = buffers_published(&dec);
        let ring0 = dec.sender(None, super::super::Sinks::default());
        let mut walker = dec.sender(Some(0), super::super::Sinks::default());
        let read = |context| ring0.in_flight_read(context).read();
        let counts = |others, uncommitted| {
            Some(InFlight {
                others,
                uncommitted,
            })
        };
        assert_eq!(read(0), counts(0, 0));
        assert_eq!(read(1), counts(0, 0));

        // Buffer 1 is on queue 1's ring, not yet taken: context 0's own queue is uncommitted.
        published.store(1, Ordering::SeqCst);
        assert_eq!(read(0), counts(0, 1));
        assert_eq!(read(1), counts(0, 0), "another context's queue");
        let message = command_buffer_message(100, 1, &render_ops());
        assert_eq!(walker.decode(&device, &message).unwrap(), Ok(()));
        walker.end_message();
        assert_eq!(p.world().committed().len(), 1);
        // Committed and in flight: a hold for context 1's release, none for context 0's own.
        assert_eq!(read(1), counts(1, 0));
        assert_eq!(read(0), counts(0, 0));

        // Drained: the buffer holds the earlier drain, which holds the context's new one.
        drop(ring0.drain_context(0, false, Box::new(|| ())));
        assert_eq!(read(1), counts(1, 0), "after a drain");
        // Closed: its last drain, which the closed contexts keep weakly, is held so still.
        assert!(ring0.drop_context(&device, 0) > 0);
        drop(ring0.drain_context(0, true, Box::new(|| ())));
        assert_eq!(ring0.context_states(), 0);
        assert_eq!(read(1), counts(1, 0), "after the close");

        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(read(1), counts(0, 0), "held past the buffer's completion");
        drop(device);
    }

    /// An `OBJECT_DESTROY` of an object at the platform's own address (no pin, where the platform
    /// places pins only in its blocks) is counted under its kind's code while a command buffer of
    /// its context is posted on a ring and not yet committed, or committed and not yet complete,
    /// and not with none in flight (`unkept`, "Destroys in flight").
    #[test]
    fn a_destroy_at_the_platform_s_address_counts_only_while_a_buffer_runs() {
        use super::super::unkept;

        let (p, dec) = setup();
        dec.set_pins_in_blocks();
        let device = p.device();
        let published = buffers_published(&dec);
        let mut ring0 = dec.sender(None, super::super::Sinks::default());
        let mut walker = dec.sender(Some(0), super::super::Sinks::default());
        let code = unkept::Kind::Buffer.codes().destroyed_in_flight;
        let before = crate::platform::counted(code);
        let counted = || crate::platform::counted(code) - before;
        for obj_id in 20..24 {
            assert_eq!(
                ring0.decode(&device, &buffer_create(obj_id)).unwrap(),
                Ok(())
            );
        }
        assert_eq!(ring0.decode(&device, &destroy(20)).unwrap(), Ok(()));
        assert_eq!(counted(), 0, "none in flight");

        // Buffer 1 is on queue 1's ring, not yet taken.
        published.store(1, Ordering::SeqCst);
        assert_eq!(ring0.decode(&device, &destroy(21)).unwrap(), Ok(()));
        assert_eq!(counted(), 1, "a buffer posted");
        let message = command_buffer_message(100, 1, &render_ops());
        assert_eq!(walker.decode(&device, &message).unwrap(), Ok(()));
        walker.end_message();
        assert_eq!(p.world().committed().len(), 1);
        assert_eq!(ring0.decode(&device, &destroy(22)).unwrap(), Ok(()));
        assert_eq!(counted(), 2, "a buffer committed and not complete");

        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(ring0.decode(&device, &destroy(23)).unwrap(), Ok(()));
        assert_eq!(counted(), 2, "none in flight once it completed");
        drop(device);
    }

    /// A context's close during a walk of its command buffer drops its objects at once, the walk
    /// naming them as at its begin; they are let go of once it ends, and a drain the close begins
    /// is answered once the buffer's completion handler has run.
    #[test]
    fn a_close_during_a_walk_leaves_it_its_objects() {
        let (p, dec) = setup();
        let device = p.device();
        let ring0 = dec.sender(None, super::super::Sinks::default());
        let mut walker = dec.sender(Some(0), super::super::Sinks::default());
        drop(dec);
        let gate = Gate::on(&ring0, 0);
        let message = command_buffer_message(100, 1, &render_ops());
        let answered = Arc::new(AtomicBool::new(false));
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| {
                let outcome = walker.decode(&p.device(), &message).unwrap();
                walker.end_message();
                outcome
            });
            gate.reached();
            assert_eq!(ring0.drop_context(&device, 0), 5);
            assert_eq!(ring0.object_count(), 0);
            let flag = Arc::clone(&answered);
            drop(ring0.drain_context(
                0,
                true,
                Box::new(move || flag.store(true, Ordering::Release)),
            ));
            assert_eq!(
                kept(&ring0),
                0,
                "the closed context's state is the walk's alone"
            );
            gate.open();
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert!(
            !answered.load(Ordering::Acquire),
            "answered before the buffer finished"
        );
        p.world().complete_all(CompleteOn::Caller);
        assert!(answered.load(Ordering::Acquire));
        drop(device);
    }

    /// A command buffer the guest sends after another's `CB_SUBMITTED` is committed after it, on
    /// another queue: its walk goes on, and its commit waits for the first's. A range message is
    /// checked where it comes, waiting for neither (one naming no `Managed` buffer is refused
    /// there, of either context).
    #[test]
    fn a_buffer_sent_after_an_answer_is_committed_after_it() {
        let (p, mut dec, posted) = posting(false);
        let device = p.device();
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 6,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let sinks = dec.sinks.clone();
        let mut first = dec.sender(Some(0), sinks.clone());
        let mut second = dec.sender(Some(0), sinks);
        let mut ring0 = dec.sender(Some(0), super::super::Sinks::default());
        let mut other = dec.sender(Some(2), super::super::Sinks::default());
        let gate = Gate::on(&dec, 0);
        let sequencer = Arc::clone(&dec.shared.sequencer);
        drop(dec);
        let range = |obj_id| {
            body_of(&reims_vgpu_graphics::wire::RgfxBufferDidModifyRange {
                header: RgfxMsgHeader::of(
                    reims_vgpu_graphics::wire::RGFX_CMD_BUFFER_DID_MODIFY_RANGE,
                    size_of::<reims_vgpu_graphics::wire::RgfxBufferDidModifyRange>(),
                    0,
                ),
                obj_id,
                location: 0,
                length: 8,
            })
        };
        let asked = asking(100, 1);
        let later = command_buffer_on(6, 200, &render_ops());
        let commits = || {
            p.call_log()
                .calls_to("commit")
                .into_iter()
                .filter_map(|c| c.thread)
                .filter(|t| t == "first" || t == "second")
                .collect::<Vec<_>>()
        };
        std::thread::scope(|scope| {
            let a = std::thread::Builder::new()
                .name("first".into())
                .spawn_scoped(scope, || first.decode(&p.device(), &asked).unwrap())
                .unwrap();
            gate.reached();
            assert_eq!(posted.lock().len(), 1, "answered before its walk");
            let b = std::thread::Builder::new()
                .name("second".into())
                .spawn_scoped(scope, || second.decode(&p.device(), &later).unwrap())
                .unwrap();
            assert_eq!(
                ring0.decode(&p.device(), &range(2)).unwrap(),
                Err(DecodeError::BadReference),
                "checked where it came"
            );
            assert_eq!(
                other
                    .decode(
                        &device,
                        &range((2 << reims_vgpu_graphics::wire::RGFX_CONTEXT_OBJ_ID_SHIFT) | 2)
                    )
                    .unwrap(),
                Err(DecodeError::BadReference)
            );
            let held = crate::graphics::tests::eventually(|| sequencer.holds_up(0));
            assert!(held, "never waited for the answer's ticket");
            assert!(commits().is_empty(), "committed before the answered buffer");
            assert!(!b.is_finished());
            gate.open();
            assert_eq!(a.join().unwrap(), Ok(()));
            assert_eq!(b.join().unwrap(), Ok(()));
        });
        assert_eq!(commits(), ["first", "second"]);
    }

    /// How many times a walk of `ops` calls its hook: once an op but the render ops, whose runs
    /// the walk hands its encoder whole.
    fn hooked(ops: &[u8]) -> usize {
        (op_bodies(ops))
            .filter(|&(tag, _)| op_group(tag) != RGFX_OP_GROUP_RENDER)
            .count()
    }

    /// What a sink of [`splitting`]'s was handed, in order.
    type Sunk<T> = Arc<Mutex<Vec<T>>>;

    /// A decoder that splits command buffers, and what its sinks were handed ([`splitting`]).
    struct Split {
        p: Arc<FakePlatform>,
        dec: GraphicsDecoder<FakePlatform>,
        /// Each `CB_SCHEDULED` and `CB_COMPLETE`: its type, its command buffer and its status.
        posted: Sunk<(u32, u64, u32)>,
        /// Each `CB_COMPLETE` whole.
        records: Sunk<RgfxCbComplete>,
    }

    /// A decoder of [`setup`]'s, its messages of context 0, on a platform that splits command
    /// buffers, whose clock moves on [`SPLIT_AFTER`] after each op a walk carries out, so every
    /// encoder's end may end a part; and the records it posts.
    fn splitting() -> Split {
        let (p, mut dec) = setup();
        dec.set_context(Some(0));
        // The cuts themselves: no part completes as these tests walk.
        dec.set_cut_behind_work(true);
        p.world().split_command_buffers();
        let clock = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |_| {
            clock.virtual_clock().advance(SPLIT_AFTER);
        })));
        let posted = Arc::new(Mutex::new(Vec::new()));
        let scheduled = Arc::clone(&posted);
        dec.set_scheduled_sink(Arc::new(move |m| {
            scheduled
                .lock()
                .push((m.header.r#type, m.cb_obj_id, RGFX_CB_OK));
        }));
        let completions = Arc::clone(&posted);
        let records = Arc::new(Mutex::new(Vec::new()));
        let complete = Arc::clone(&records);
        dec.set_completion_sink(Arc::new(move |m| {
            completions
                .lock()
                .push((m.header.r#type, m.cb_obj_id, m.status));
            complete.lock().push(m);
        }));
        Split {
            p,
            dec,
            posted,
            records,
        }
    }

    /// A command buffer of three render passes walked long is committed in three parts as it is
    /// walked, and is one command buffer to the guest: one `CB_SCHEDULED` and one `CB_COMPLETE`,
    /// after its last part's completion, with GPU times from its first part's start that span its
    /// parts' GPU time summed ([`super::super::split`], "Its GPU times"), and the error of a part
    /// that failed.
    #[test]
    fn a_buffer_walked_long_is_committed_in_parts_with_one_outcome() {
        use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsErrorText};
        let Split {
            p,
            mut dec,
            posted,
            records,
        } = splitting();
        let device = p.device();
        let ops = [render_ops(), render_ops(), render_ops()].concat();
        let message = command_buffer_message(300, 30, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(p.call_log().calls_to("split").len(), 2);
        let parts = p.world().committed();
        assert_eq!(parts.len(), 3, "committed in its parts");
        assert_eq!(
            *posted.lock(),
            [(RGFX_EVT_CB_SCHEDULED, 300, RGFX_CB_OK)],
            "scheduled once, at its take"
        );
        for (part, (start, end)) in parts.iter().zip([(10, 20), (25, 40), (45, 60)]) {
            assert!(p.world().set_gpu_times(*part, start, end));
        }
        for part in &parts[..2] {
            assert!(p.world().complete(
                *part,
                CommandBufferStatus::COMPLETED,
                None,
                CompleteOn::Caller
            ));
            assert_eq!(posted.lock().len(), 1, "completed before its last part");
        }
        p.world().complete_all(CompleteOn::Caller);
        let r = records.lock()[0];
        assert_eq!(
            (r.cb_obj_id, r.gpu_start_ns, r.gpu_end_ns, r.status),
            (300, 10, 50, RGFX_CB_OK),
            "10 + 15 + 15 of GPU time, from the first part's start"
        );
        // A part that fails fails the command buffer, whose later parts complete as they do.
        let message = command_buffer_message(301, 31, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let parts = p.world().committed();
        assert_eq!(parts.len(), 3);
        let error = NsErrorText {
            domain: "MTLCommandBufferErrorDomain".to_owned(),
            code: 3,
            description: "Page Fault".to_owned(),
        };
        p.world().complete(
            parts[0],
            CommandBufferStatus::COMPLETED,
            None,
            CompleteOn::Caller,
        );
        p.world().complete(
            parts[1],
            CommandBufferStatus::ERROR,
            Some(error),
            CompleteOn::Caller,
        );
        p.world().complete_all(CompleteOn::Caller);
        let completions: Vec<_> = (posted.lock().iter())
            .filter(|(kind, _, _)| *kind == RGFX_EVT_CB_COMPLETE)
            .copied()
            .collect();
        assert_eq!(
            completions,
            [
                (RGFX_EVT_CB_COMPLETE, 300, RGFX_CB_OK),
                (
                    RGFX_EVT_CB_COMPLETE,
                    301,
                    reims_vgpu_graphics::wire::RGFX_CB_PAGE_FAULT
                )
            ]
        );
    }

    /// A command buffer is committed whole where the platform keeps it whole, and where it could
    /// not be committed when its encoders end: a ticket issued before its begin is out until its
    /// last op.
    #[test]
    fn a_buffer_is_committed_whole_where_its_parts_would_wait() {
        let ops = [render_ops(), render_ops(), render_ops()].concat();
        let (p, mut dec) = setup();
        dec.set_context(Some(0));
        let clock = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |_| {
            clock.virtual_clock().advance(SPLIT_AFTER);
        })));
        let device = p.device();
        let message = command_buffer_message(310, 40, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert!(p.call_log().calls_to("split").is_empty());
        let committed = p.world().committed();
        assert_eq!(committed.len(), 1, "a platform that keeps it whole");

        let Split { p, mut dec, .. } = splitting();
        let device = p.device();
        let ticket = Arc::new(Mutex::new(dec.shared.sequencer.issue(Some(0), false)));
        let last = hooked(&ops) - 1;
        let clock = Arc::clone(&p);
        let held = Arc::clone(&ticket);
        dec.set_walk_hook(Some(Arc::new(move |index| {
            clock.virtual_clock().advance(SPLIT_AFTER);
            if index == last {
                held.lock().take();
            }
        })));
        let message = command_buffer_message(311, 41, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert!(ticket.lock().is_none());
        assert!(p.call_log().calls_to("split").is_empty());
        assert_eq!(p.world().committed().len(), 1, "its order not yet reached");
    }

    /// A command buffer that uses an IOSurface while a pipeline of its queue still compiles is
    /// committed in parts as any other, with one `CB_SCHEDULED` and one `CB_COMPLETE`; one that
    /// waits for an event is committed whole, and so is one behind it on its queue.
    #[test]
    fn a_surface_s_buffer_that_waits_for_a_compile_alone_is_committed_in_parts() {
        let passes = [render_ops(), render_ops(), render_ops()].concat();
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        let compile = dec.compiling(1).expect("the queue is held");
        let ops = [op(RGFX_OP_SURFACE_ORDER, &[]), passes.clone()].concat();
        let message = command_buffer_message(312, 42, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(p.call_log().calls_to("split").len(), 2);
        assert_eq!(p.world().committed().len(), 3, "committed in its parts");
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_CB_SCHEDULED, 312, RGFX_CB_OK),
                (RGFX_EVT_CB_COMPLETE, 312, RGFX_CB_OK)
            ]
        );
        drop(compile);
        let counts = dec.queue_counts(1).expect("the queue is held");
        let counts = [Arc::clone(&counts.held), Arc::clone(&counts.held_whole)];
        let held = counts.each_ref().map(|c| c.load(Ordering::Acquire));
        assert_eq!(held, [0, 0], "scheduled, it holds its queue no more");

        // A buffer of its queue that waits for an event, not yet scheduled.
        for count in &counts {
            count.fetch_add(1, Ordering::AcqRel);
        }
        let message = command_buffer_message(313, 43, &passes);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(p.call_log().calls_to("split").len(), 2, "behind it, whole");

        let Split { p, mut dec, .. } = splitting();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let ops = [event_op(RGFX_OP_WAIT_EVENT, 7, 1), passes].concat();
        let message = command_buffer_message(314, 44, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert!(p.call_log().calls_to("split").is_empty(), "it waits, whole");
    }

    /// While a command buffer's parts are out, a command buffer of another queue of its context,
    /// begun before it, is walked but committed only after its last part, waiting at its commit;
    /// one begun after its take waits for its ticket there anyway, as it was scheduled at its take
    /// ([`Begun::post_at_take`]).
    #[test]
    fn another_queue_s_commit_waits_for_a_buffer_s_last_part() {
        let Split { p, mut dec, .. } = splitting();
        let device = p.device();
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 6,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let ops = [render_ops(), render_ops(), render_ops()].concat();
        let last = hooked(&ops) - 1;
        let gate = Arc::clone(&dec.shared.split_gate);
        let (begun_tx, begun_rx) = std::sync::mpsc::channel::<()>();
        let (out_tx, out_rx) = std::sync::mpsc::channel::<()>();
        let (begun_tx, out_tx, out_rx) = (
            Mutex::new(Some(begun_tx)),
            Mutex::new(Some(out_tx)),
            Mutex::new(out_rx),
        );
        let clock = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |index| {
            clock.virtual_clock().advance(SPLIT_AFTER);
            // The other queue's buffer, begun first, walks on once the first part is out.
            if std::thread::current().name() == Some("other") {
                if index == 0 {
                    begun_tx.lock().take();
                    let _ = out_rx.lock().recv();
                }
                return;
            }
            // Its first part is out, at its first encoder's end: the other queue's buffer goes;
            // at its last op, that buffer waits at its commit.
            if index == 1 {
                out_tx.lock().take();
            }
            if index == last {
                assert!(
                    crate::graphics::tests::eventually(|| gate.waiting(0) == 1),
                    "the other queue's buffer never waited at its commit"
                );
            }
        })));
        let mut other = dec.sender(Some(0), super::super::Sinks::default());
        let later = command_buffer_on(6, 320, &render_ops());
        let commits = || {
            (p.call_log().calls().into_iter())
                .filter(|c| c.sel == "commit" || c.sel == "split")
                .filter_map(|c| c.thread)
                .collect::<Vec<_>>()
        };
        std::thread::scope(|scope| {
            let b = std::thread::Builder::new()
                .name("other".into())
                .spawn_scoped(scope, || other.decode(&p.device(), &later).unwrap())
                .unwrap();
            let _ = begun_rx.recv();
            let a = std::thread::Builder::new()
                .name("parts".into())
                .spawn_scoped(scope, || {
                    dec.decode(&p.device(), &command_buffer_message(321, 50, &ops))
                        .unwrap()
                })
                .unwrap();
            assert_eq!(a.join().unwrap(), Ok(()));
            assert_eq!(b.join().unwrap(), Ok(()));
        });
        assert_eq!(commits(), ["parts", "parts", "parts", "other"]);
    }

    /// [`splitting`], its clock moved on the least walked before a cut at each look of a render
    /// pass at whether to cut it ([`PASS_LOOK_OPS`]) and by nothing else.
    fn cutting() -> Split {
        let split = splitting();
        let clock = Arc::clone(&split.p);
        (split.dec).set_walk_hook(Some(Arc::new(move |index| {
            if index == usize::MAX {
                (clock.virtual_clock()).advance(super::super::split::PASS_CUT_LEAST);
            }
        })));
        split
    }

    /// `n` draws, each of its own place in the stream.
    fn many_draws(n: u64) -> Vec<u8> {
        (0..n).flat_map(|i| draw_ops(2, 16 * i, i)).collect()
    }

    /// A render pass of many draws is cut in parts as it is walked, each after the least walked
    /// before a cut, but not where less than that is left, each cut counted
    /// ([`super::super::split`], "Inside a render pass"). One encoder is made for it, sent the same commands in the same order as the
    /// pass whole, and the buffer completes once, after its last part, with a failed part's error.
    #[test]
    fn a_long_pass_is_cut_in_parts_with_one_outcome() {
        use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsErrorText};
        let each = PASS_LOOK_OPS.to_u64();
        // A look comes after each `each` draws: the first tells no rate yet, and at the eighth no
        // draw is left.
        let ops = pass_of(&many_draws(8 * each));
        let commands = |p: &Arc<FakePlatform>, mark| {
            (p.call_log().since(mark).into_iter())
                .filter(|c| c.class == "MTLRenderCommandEncoder")
                .map(|c| (c.obj, c.sel))
                .collect::<Vec<_>>()
        };
        let Split {
            p, mut dec, posted, ..
        } = cutting();
        let cuts = counted(PASS_CUTS);
        let mark = p.call_log().mark();
        let message = command_buffer_message(360, 90, &ops);
        assert_eq!(dec.decode(&p.device(), &message).unwrap(), Ok(()));
        assert_eq!(p.call_log().calls_to("splitPass").len(), 6);
        assert_eq!(counted(PASS_CUTS) - cuts, 6);
        let sels = p.call_log().sels_since(mark);
        let made = "renderCommandEncoderWithDescriptor:";
        assert_eq!(sels.iter().filter(|s| **s == made).count(), 1);
        let cut = commands(&p, mark);
        assert!(cut.iter().all(|(obj, _)| *obj == cut[0].0), "one encoder");
        let parts = p.world().committed();
        assert_eq!(parts.len(), 7);
        posted.lock().clear();
        let failed = NsErrorText {
            domain: "MTLCommandBufferErrorDomain".to_owned(),
            code: 3,
            description: "Page Fault".to_owned(),
        };
        for (n, part) in parts[..6].iter().enumerate() {
            let (status, error) = match n {
                2 => (CommandBufferStatus::ERROR, Some(failed.clone())),
                _ => (CommandBufferStatus::COMPLETED, None),
            };
            assert!((p.world()).complete(*part, status, error, CompleteOn::Caller));
        }
        assert!(posted.lock().is_empty(), "posted before its last part");
        p.world().complete_all(CompleteOn::Caller);
        let posted = posted.lock();
        assert_eq!(posted.len(), 1);
        assert_eq!((posted[0].0, posted[0].1), (RGFX_EVT_CB_COMPLETE, 360));
        assert_ne!(posted[0].2, RGFX_CB_OK, "the failed part's error");

        // The same pass whole: on a platform that cuts none, the first cut due counted alone.
        let (p, mut dec) = setup();
        dec.set_context(Some(0));
        let clock = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |_| {
            (clock.virtual_clock()).advance(super::super::split::PASS_CUT_LEAST);
        })));
        let unbuilt = PassWhole::Unbuilt.code();
        let before = counted(unbuilt);
        let mark = p.call_log().mark();
        let message = command_buffer_message(361, 91, &ops);
        assert_eq!(dec.decode(&p.device(), &message).unwrap(), Ok(()));
        assert_eq!(counted(unbuilt) - before, 1);
        assert_eq!(p.world().committed().len(), 1);
        let sent = |calls: Vec<(ObjId, &'static str)>| -> Vec<_> {
            calls.into_iter().map(|(_, sel)| sel).collect()
        };
        assert_eq!(sent(cut), sent(commands(&p, mark)));
    }

    /// A pass is cut behind one part of its buffer's own at the most, and not behind another
    /// buffer of its queue, nor before its attachments' store and load are a small part of what
    /// was walked and what is left.
    #[test]
    fn a_pass_is_cut_only_where_the_gpu_would_wait_for_long() {
        use super::super::split::{PASS_CUT_LEAST, pass_cut_least, walk_left};
        let Split { p, mut dec, .. } = cutting();
        dec.set_cut_behind_work(false);
        let ops = pass_of(&many_draws(8 * PASS_LOOK_OPS.to_u64()));
        let cuts = || p.call_log().calls_to("splitPass").len();
        let mut walk = |stamp, ops: &[u8]| {
            let message = command_buffer_message(stamp, stamp - 275, ops);
            assert_eq!(dec.decode(&p.device(), &message).unwrap(), Ok(()));
        };
        walk(370, &ops);
        assert_eq!(cuts(), 2, "two parts out hold the next cut");
        assert_eq!(p.world().committed().len(), 3);
        p.world().complete_all(CompleteOn::Caller);
        walk(371, &pass_of(&many_draws(1)));
        walk(372, &ops);
        assert_eq!(cuts(), 2, "another buffer's work holds every cut");

        let ms = Duration::from_millis;
        let moved = |attachments, resolves| PassMoved {
            attachments,
            resolves,
        };
        assert_eq!(pass_cut_least(moved(0, 0)), PASS_CUT_LEAST);
        assert_eq!(pass_cut_least(moved(50 << 20, 0)), PASS_CUT_LEAST);
        assert_eq!(pass_cut_least(moved(2_000 << 20, 0)), ms(4));
        assert_eq!(pass_cut_least(moved(2_000 << 20, 250 << 20)), ms(15));
        assert_eq!(walk_left(ms(3), 100, 150), Duration::from_micros(4_500));
        assert_eq!(walk_left(ms(3), 0, 150), Duration::ZERO);
        // 2,000 MiB of attachments, at 1 ms for each 100 bytes of ops.
        let due = |walked, left| {
            let mut looks = PassLooks::of(None, 0);
            looks.cut_due(
                ms(walked),
                (ms(walked), 100 * walked as usize + left, left),
                || moved(2_000 << 20, 0),
            )
        };
        assert!(due(4, 400));
        assert!(!due(3, 400), "too little walked");
        assert!(!due(4, 300), "too little left");
    }

    /// A pass of few draws that took the GPU long is cut by its GPU time the next time, however
    /// short its walk and behind another buffer's work, and so is a buffer at an encoder's end; a
    /// GPU that ends the same pass soon sees no cut ([`super::super::split`], "A slow pass").
    #[test]
    fn a_slow_pass_is_cut_by_its_gpu_time() {
        use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
        let Split { p, mut dec, .. } = splitting();
        dec.set_cut_behind_work(false);
        dec.set_walk_hook(None);
        let rate = Arc::clone(&dec.queue_counts(1).expect("queue 1").rate);
        rate.drawn.most.store(4_000_000, Ordering::Relaxed);
        let cuts = || ["splitPass", "split"].map(|sel| p.call_log().calls_to(sel).len());
        let mut walk = |stamp, ops: &[u8]| {
            let message = command_buffer_message(stamp, stamp - 275, ops);
            assert_eq!(dec.decode(&p.device(), &message).unwrap(), Ok(()));
        };
        let ran = |us: u64| {
            let part = *p.world().committed().last().expect("a part");
            assert!(p.world().set_gpu_times(part, 1, 1 + us * 1_000));
            let status = CommandBufferStatus::COMPLETED;
            assert!((p.world()).complete(part, status, None, CompleteOn::Caller));
        };
        let pass = pass_of(&many_draws(8));
        walk(380, &pass);
        ran(900);
        walk(381, &pass);
        assert_eq!(cuts(), [0, 0], "under a quarter of the most");
        ran(8_000);
        // Another buffer's work, which holds every other cut.
        walk(382, &pass_of(&many_draws(1)));
        walk(383, &pass);
        assert_eq!(cuts(), [1, 0], "in two halves");
        let half = pass_of(&many_draws(4));
        walk(384, &[half.clone(), half].concat());
        assert_eq!(cuts(), [1, 1], "between its two passes");
        p.world().complete_all(CompleteOn::Caller);

        // The same pass, quick from now on: the estimate is wrong for a few buffers alone.
        let mut quick = |stamp| {
            let before = p.world().committed().len();
            walk(stamp, &pass);
            for part in &p.world().committed()[before..] {
                assert!(p.world().set_gpu_times(*part, 1, 1_000));
            }
            p.world().complete_all(CompleteOn::Caller);
        };
        (385..388).for_each(&mut quick);
        let needless = cuts();
        assert!(needless[0] <= 4, "{needless:?}");
        (388..400).for_each(&mut quick);
        assert_eq!(cuts(), needless, "a needless cut goes on");
    }

    /// The pixels of a target that blended draws fill one over another in one pass, drawn whole,
    /// and then with the pass cut at a quarter of the GPU time that took; and how many cuts. Those
    /// for the time of its walk count too: a busy machine's walk is long, and each cut for that
    /// begins the estimate of the GPU's time again.
    #[allow(clippy::disallowed_methods)] // test scaffolding: a bound on the GPU's real work
    fn a_slow_pass_whole_and_cut<P: crate::platform::ApiPlatform>() -> ([Vec<u8>; 2], u64) {
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::values::{
            FullRenderPipelineDesc, RenderFields, TextureDesc,
        };

        use super::super::draw_cost::{fixture, over};
        const SIDE: usize = 1024;
        const DRAWS: u64 = 128;
        const BGRA8: u64 = 80;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        dec.set_context(Some(0));
        dec.set_pace_anywhere(true);
        let (done, completed) = std::sync::mpsc::channel();
        dec.set_completion_sink(Arc::new(move |m| done.send(m).unwrap()));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let corners = [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]];
        let corners = corners.map(|[x, y]| [x, y, 0.5, 1.0]);
        // Premultiplied, so each draw's place among the others shows.
        let colours = [
            [0.5f32, 0.0, 0.1, 0.5],
            [0.0, 0.3, 0.0, 0.3],
            [0.1, 0.0, 0.4, 0.4],
        ];
        for (obj_id, bytes) in [(11, corners.as_bytes()), (12, colours.as_bytes())] {
            let buffer = device.new_buffer_of_length(bytes.len() as u64, 0).unwrap();
            // SAFETY: a new Shared buffer of as many bytes, which no command uses yet.
            unsafe {
                let to = buffer.contents().as_ptr::<u8>();
                to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            dec.insert(obj_id, ObjHandle::Buffer(buffer)).unwrap();
        }
        let target = platform.texture_descriptor(&TextureDesc {
            pixel_format: BGRA8,
            width: SIDE as u64,
            height: SIDE as u64,
            usage: 1 | 4, // ShaderRead | RenderTarget
            ..TextureDesc::default()
        });
        let target = device.new_texture(&target).unwrap();
        dec.insert(4, ObjHandle::Texture(target)).unwrap();
        let vertex = fixture::<P>(&device, "render_vbuf");
        let fragment = fixture::<P>(&device, "render_color");
        let pipeline = device.new_render_pipeline_state_full(&FullRenderPipelineDesc {
            fields: RenderFields {
                colors: vec![(0, over(BGRA8))],
                ..RenderFields::default()
            },
            ..FullRenderPipelineDesc::new(&vertex, Some(&fragment))
        });
        let pipeline = ObjHandle::RenderPipeline(pipeline.unwrap().unwrap());
        dec.insert(5, pipeline).unwrap();

        let pass = RgfxRenderPassDesc {
            color_count: 1,
            ..RgfxRenderPassDesc::default()
        };
        let color = RgfxRenderPassColorAttachment {
            texture_obj_id: 4,
            load_action: 2,  // Clear
            store_action: 1, // Store
            ..RgfxRenderPassColorAttachment::default()
        };
        let begin = [pass.as_bytes(), color.as_bytes()].concat();
        let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin);
        let set = RgfxOpSetPipelineState { pipeline_obj_id: 5 };
        ops.extend(op(RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, set.as_bytes()));
        let bind = |buffer_obj_id, offset, index| {
            let bind = RgfxOpSetBuffer {
                buffer_obj_id,
                offset,
                index,
            };
            op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, bind.as_bytes())
        };
        ops.extend(bind(11, 0, 0));
        let draw = RgfxOpDrawPrimitives {
            primitive_type: 4, // TriangleStrip
            vertex_start: 0,
            vertex_count: 4,
        };
        for n in 0..DRAWS {
            ops.extend(bind(12, n % 3 * 16, 1));
            ops.extend(op(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes()));
        }
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));

        let rate = Arc::clone(&dec.queue_counts(1).expect("queue 1").rate);
        rate.drawn.most.store(1, Ordering::Relaxed);
        let cuts = counted(PASS_CUTS);
        let mut run = |id, even| {
            EVEN_CUTS.set(even);
            let message = command_buffer_on(1, id, &ops);
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
            EVEN_CUTS.set(None);
            let record: RgfxCbComplete = completed.recv_timeout(Duration::from_secs(20)).unwrap();
            assert_eq!((record.cb_obj_id, record.status), (id, RGFX_CB_OK));
            let took = record.gpu_end_ns - record.gpu_start_ns;
            rate.drawn.most.store((took / 4).max(1), Ordering::Relaxed);
            let Some(ObjHandle::Texture(target)) = dec.object(4) else {
                panic!("no target");
            };
            let mut pixels = vec![0; 4 * SIDE * SIDE];
            platform.read_pixels(target, &mut pixels, 4 * SIDE);
            println!("{id}: {took} ns on the GPU");
            pixels
        };
        let pixels = [run(20, Some(0)), run(21, None)];
        (pixels, counted(PASS_CUTS) - cuts)
    }

    /// A pass cut by its GPU time leaves the pixels it leaves whole.
    #[test]
    fn on_vulkan_a_slow_pass_draws_the_same_cut_as_whole() {
        let ([whole, cut], cuts) = a_slow_pass_whole_and_cut::<reims_vgpu_vulkan::RtPlatform>();
        println!("{cuts} cuts");
        assert!(cuts >= 2, "{cuts} cuts at a quarter of its time or sooner");
        assert!(whole.iter().any(|&byte| byte != whole[0]), "nothing drawn");
        assert!(whole == cut, "other pixels");
    }

    /// A command buffer whose walk faults after a part has its failure at its stand-in's
    /// completion alone, as one whose walk faults whole; its context's gate is let go.
    #[test]
    fn a_walk_that_faults_after_a_part_fails_at_its_stand_in() {
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        let mut ops = [render_ops(), render_ops()].concat();
        // A draw with no open encoder faults the walk.
        ops.extend(op(
            RGFX_OP_RENDER_DRAW_PRIMITIVES,
            RgfxOpDrawPrimitives {
                primitive_type: 3,
                vertex_start: 0,
                vertex_count: 3,
            }
            .as_bytes(),
        ));
        let message = command_buffer_message(330, 60, &ops);
        assert!(refusing(|| dec.decode(&device, &message)).is_err());
        assert_eq!(
            p.call_log().calls_to("split").len(),
            2,
            "its parts committed"
        );
        assert!(dec.stand_in_for_failed(&device, &message).unwrap());
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [(
                RGFX_EVT_CB_COMPLETE,
                330,
                reims_vgpu_graphics::wire::RGFX_CB_INTERNAL
            )]
        );
        assert!(
            dec.shared.split_gate.try_split(0).is_some(),
            "the gate held after the walk"
        );
    }

    /// A blit encoder's ops, which end a part where the walk may split.
    fn blit_ops() -> Vec<u8> {
        [
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat()
    }

    /// A split after a mid-buffer signal of a shared event leaves the signal in the part before
    /// the cut: the event reaches its value as that part completes, and its value goes to the
    /// guest then, before the buffer's completion, as a whole buffer's goes as the GPU reaches
    /// it. A signal of a shared event whose create the host refused goes with the buffer's
    /// completion, after its last part, never at a part's; the completion, the whole buffer's,
    /// fails with Metal's invalid-resource error, which tells the guest of the event.
    #[test]
    fn a_split_after_a_mid_buffer_signal_keeps_the_signal_before_the_cut() {
        use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            let value = u32::try_from(m.value).unwrap();
            signals.lock().push((m.header.r#type, m.obj_id, value));
        }));
        p.script().push("newSharedEvent", Step::Nil);
        let create = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: 8,
            initial_value: 0,
        };
        assert!(
            dec.decode_refusing(&device, create.as_bytes())
                .unwrap()
                .is_err()
        );
        let mut ops = blit_ops();
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 7, 3));
        ops.extend(event_op(RGFX_OP_SIGNAL_EVENT, 8, 1));
        ops.extend([blit_ops(), blit_ops()].concat());
        let mark = p.call_log().mark();
        let message = command_buffer_message(340, 70, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let parts = p.world().committed();
        assert_eq!(parts.len(), 3, "committed in its parts");
        let signalled: Vec<_> = (p.call_log().since(mark).into_iter())
            .filter(|c| c.sel == "encodeSignalEvent:value:")
            .map(|c| c.obj)
            .collect();
        assert_eq!(
            signalled,
            [parts[1]],
            "the signal in the part before the cut"
        );
        posted.lock().clear();
        let complete = |part| {
            let ok = CommandBufferStatus::COMPLETED;
            assert!(p.world().complete(part, ok, None, CompleteOn::Caller));
        };
        complete(parts[0]);
        assert!(
            posted.lock().is_empty(),
            "posted before the event reached 3"
        );
        complete(parts[1]);
        assert_eq!(*posted.lock(), [(RGFX_EVT_EVENT_SIGNALLED, 7, 3)]);
        complete(parts[2]);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 7, 3),
                (RGFX_EVT_EVENT_SIGNALLED, 8, 1),
                (RGFX_EVT_CB_COMPLETE, 340, RGFX_CB_INVALID_RESOURCE),
            ]
        );
    }

    /// A split after an encoder skipped whole, its pass naming a texture whose create the host
    /// refused: the skipped encoder made nothing, and the buffer's parts complete as one buffer,
    /// which fails with Metal's invalid-resource error, telling the guest of the texture.
    #[test]
    fn a_split_after_a_skipped_encoder_answers_as_the_whole() {
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        dec.refuse(
            9,
            RGFX_CMD_TEXTURE_CREATE,
            super::super::refused::Cause::Other,
        );
        // The reference render ops, their pass's colour attachment texture 9.
        let refused = {
            let begin = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body());
            let mut body = begin_render_body();
            let color = RgfxRenderPassColorAttachment {
                texture_obj_id: 9,
                load_action: 2,
                store_action: 1,
                clear_color_bits: [0, 0, 0, 1.0f64.to_bits()],
                ..RgfxRenderPassColorAttachment::default()
            };
            body[size_of::<RgfxRenderPassDesc>()..].copy_from_slice(color.as_bytes());
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &body);
            ops.extend_from_slice(&render_ops()[begin.len()..]);
            ops
        };
        let ops = [render_ops(), refused, render_ops()].concat();
        let mark = p.call_log().mark();
        let message = command_buffer_message(350, 80, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let sels = p.call_log().sels_since(mark);
        let made = (sels.iter())
            .filter(|s| **s == "renderCommandEncoderWithDescriptor:")
            .count();
        assert_eq!(made, 2, "the skipped pass made no encoder");
        assert_eq!(p.call_log().calls_to("split").len(), 2);
        assert_eq!(p.world().committed().len(), 3, "committed in its parts");
        posted.lock().clear();
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [(RGFX_EVT_CB_COMPLETE, 350, RGFX_CB_INVALID_RESOURCE)]
        );
    }

    /// No part is cut at an encoder's end that only framing ops follow ([`super::super::split`],
    /// "Where a part is cut"): a buffer whose last encoder is followed by a signal of a shared
    /// event and its ask for its submission (`SUBMITTED`, which the bundle puts last on every
    /// buffer of a queue that presents) is committed in a part for each encoder, its last part
    /// holding its last encoder and the signal, rather than in one more part with no work. The
    /// signal still follows the last encoder's work, and goes to the guest ahead of the buffer's
    /// completion; a cut or a deal whose last encoder is followed by an encoder still cuts there.
    #[test]
    fn no_part_is_cut_where_no_encoder_follows() {
        use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        let signals = Arc::clone(&posted);
        dec.set_signal_sink(Arc::new(move |m| {
            let value = u32::try_from(m.value).unwrap();
            signals.lock().push((m.header.r#type, m.obj_id, value));
        }));
        let tail = [
            event_op(RGFX_OP_SIGNAL_EVENT, 7, 2),
            op(RGFX_OP_SUBMITTED, &[]),
        ]
        .concat();
        let ops = [passes(3), tail.clone()].concat();
        let mark = p.call_log().mark();
        let message = command_buffer_message(355, 85, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(p.call_log().calls_to("split").len(), 2, "a cut a pass");
        let parts = p.world().committed();
        assert_eq!(parts.len(), 3, "a part a pass, none of the tail alone");
        let signalled: Vec<_> = (p.call_log().since(mark).into_iter())
            .filter(|c| c.sel == "encodeSignalEvent:value:")
            .map(|c| c.obj)
            .collect();
        assert_eq!(signalled, [parts[2]], "the signal in the last pass's part");
        posted.lock().clear();
        for part in &parts[..2] {
            let ok = CommandBufferStatus::COMPLETED;
            assert!(p.world().complete(*part, ok, None, CompleteOn::Caller));
        }
        assert!(posted.lock().is_empty(), "posted before its last part");
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            *posted.lock(),
            [
                (RGFX_EVT_EVENT_SIGNALLED, 7, 2),
                (RGFX_EVT_CB_COMPLETE, 355, RGFX_CB_OK),
            ]
        );

        // Dealt to two threads, a chunk an encoder: the last chunk holds the last pass and the
        // ask, so 8 parts, as without the ask.
        dec.set_deal_min_bytes(Some(0));
        dec.set_deal_chunk_bytes(Some(0));
        dec.set_helper_first(true);
        let ops = [passes(8), op(RGFX_OP_SUBMITTED, &[])].concat();
        let mark = p.call_log().mark();
        let message = command_buffer_message(356, 86, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let sels = p.call_log().sels_since(mark);
        assert_eq!(sels.iter().filter(|s| **s == "part").count(), 7);
        assert_eq!(sels.iter().filter(|s| **s == "commitPart").count(), 7);
        assert!(!sels.contains(&"split"), "no cut inside a chunk");
        assert_eq!(p.world().committed().len(), 8, "a part a pass");
        posted.lock().clear();
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(*posted.lock(), [(RGFX_EVT_CB_COMPLETE, 356, RGFX_CB_OK)]);

        // Where a deal is cut.
        let pass = render_ops().len();
        let at = |passes: &[usize]| Some(passes.iter().map(|n| n * pass).collect::<Vec<_>>());
        let asked = [passes(8), op(RGFX_OP_SUBMITTED, &[])].concat();
        assert_eq!(
            deal(&asked, 0, [0; 2], 64),
            at(&[1, 2, 3, 4, 5, 6, 7]),
            "no cut after the last encoder"
        );
        assert_eq!(
            deal(&asked, 0, [0; 2], 2),
            at(&[5]),
            "2 chunks, cut at the first encoder's end past half the stream"
        );
        let long = pass_of(
            &(0..64)
                .map(|i| draw_ops(2, 16 * i, i))
                .collect::<Vec<_>>()
                .concat(),
        );
        let last_long = [passes(7), long, op(RGFX_OP_SUBMITTED, &[])].concat();
        assert_eq!(
            deal(&last_long, 0, [0; 2], 2),
            None,
            "2 chunks at most, the first encoder's end past half the stream the last's"
        );

        // What follows an encoder's end.
        assert!(!encoder_follows(&[]));
        assert!(!encoder_follows(&tail));
        assert!(!encoder_follows(&event_op(RGFX_OP_WAIT_EVENT, 7, 2)));
        assert!(encoder_follows(&[tail.clone(), blit_ops()].concat()));
        assert!(encoder_follows(&[tail.clone(), render_ops()].concat()));
        let compute = op(RGFX_OP_ENCODER_BEGIN_COMPUTE, &[]);
        assert!(encoder_follows(&[tail.clone(), compute].concat()));
        let mut short = tail.clone();
        short.truncate(tail.len() - 4);
        assert!(encoder_follows(&short), "a stream that does not parse");
        assert!(
            encoder_follows(
                &render_ops()[op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body()).len()..]
            ),
            "an encoder's op, which the walk faults at"
        );
    }

    /// A command buffer that waits on the GPU from its begin, for a buffer of another queue it
    /// runs after (its `SURFACE_ORDER`), waits in the first of its parts.
    #[test]
    fn a_wait_from_a_buffer_s_begin_is_in_its_first_part() {
        use reims_vgpu_graphics::ops::{RGFX_OP_SURFACE_ORDER, RgfxSurfaceOrderWait};
        let Split { p, mut dec, .. } = splitting();
        let device = p.device();
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: 6,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let order = |waits: &[RgfxSurfaceOrderWait]| op(RGFX_OP_SURFACE_ORDER, waits.as_bytes());
        // Queue 6's buffer, committed and not finished.
        let read = command_buffer_on(6, 200, &order(&[]));
        assert_eq!(dec.decode(&device, &read).unwrap(), Ok(()));
        let mut ops = order(&[RgfxSurfaceOrderWait {
            queue_obj_id: 6,
            seqno: 200,
        }]);
        ops.extend(passes(3));
        let mark = p.call_log().mark();
        let message = command_buffer_message(393, 123, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let committed = p.world().committed();
        let parts = &committed[1..];
        let waited: Vec<_> = (p.call_log().since(mark).into_iter())
            .filter(|c| c.sel == "encodeWaitForEvent:value:")
            .map(|c| c.obj)
            .collect();
        assert_eq!(waited, parts[..1], "the wait in its first part");
    }

    /// A walk behind a command buffer its queue committed and has not yet seen complete cuts its
    /// parts by their estimated GPU time, and deals a buffer behind one in two chunks, one a
    /// thread ([`super::super::split`], "How many parts"): behind its own first part, with nothing
    /// to estimate its GPU time from, it cuts each [`SPLIT_AFTER`] as with nothing out; with each
    /// part seen complete as the walk goes, it cuts at each encoder's end as before; behind an
    /// earlier buffer of its queue whose walks measured a low rate of GPU time to walk time it
    /// cuts none, and behind one whose walks measured a high one it cuts at each encoder's end;
    /// dealt behind one, it is two parts, and dealt with nothing out, a part each chunk. The
    /// guest has each buffer's `CB_COMPLETE` once, after its last part, as before.
    #[test]
    fn a_walk_behind_incomplete_work_cuts_its_parts_by_their_estimated_gpu_time() {
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        dec.set_cut_behind_work(false);
        let device = p.device();
        let ok = (RGFX_EVT_CB_COMPLETE, RGFX_CB_OK);
        let rate = Arc::clone(&dec.queue_counts(1).expect("queue 1").rate);

        // Behind its own first part, nothing estimated: a part each encoder.
        let cut = dec.parts_cut();
        let message = command_buffer_message(400, 130, &passes(4));
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(dec.parts_cut() - cut, 3, "a part each encoder but the last");
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(answered(&posted).last(), Some(&ok));

        // Each part seen complete as the walk goes: a part each encoder, as before.
        let world = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |_| {
            world.virtual_clock().advance(SPLIT_AFTER);
            world.world().complete_all(CompleteOn::Caller);
        })));
        let cut = dec.parts_cut();
        let message = command_buffer_message(401, 131, &passes(4));
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(dec.parts_cut() - cut, 3, "a part each encoder but the last");
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(answered(&posted).last(), Some(&ok));
        let clock = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |_| {
            clock.virtual_clock().advance(SPLIT_AFTER);
        })));

        // Behind an earlier buffer of its queue, not yet complete: whole where its queue's walks
        // measured a GPU time a tenth of their walk's, which a part reaches only at 160 ms of walk.
        rate.set(0.1);
        let earlier = command_buffer_message(402, 132, &blit_ops());
        assert_eq!(dec.decode(&device, &earlier).unwrap(), Ok(()));
        let cut = dec.parts_cut();
        let message = command_buffer_message(403, 133, &passes(4));
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(dec.parts_cut() - cut, 0, "no part");
        assert_eq!(
            p.world().committed().len(),
            2,
            "the earlier buffer and this one"
        );
        p.world().complete_all(CompleteOn::Caller);
        let completes: Vec<_> = (answered(&posted).into_iter())
            .filter(|(kind, _)| *kind == RGFX_EVT_CB_COMPLETE)
            .collect();
        assert_eq!(completes, [ok, ok]);

        // Where they measured a GPU time 100 times their walk's, a part reaches 16 ms at 160 µs of
        // walk: a part each encoder.
        rate.set(100.0);
        let earlier = command_buffer_message(404, 134, &blit_ops());
        assert_eq!(dec.decode(&device, &earlier).unwrap(), Ok(()));
        let cut = dec.parts_cut();
        let message = command_buffer_message(405, 135, &passes(4));
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(dec.parts_cut() - cut, 3, "a part each encoder but the last");
        p.world().complete_all(CompleteOn::Caller);
        let completes: Vec<_> = (answered(&posted).into_iter())
            .filter(|(kind, _)| *kind == RGFX_EVT_CB_COMPLETE)
            .collect();
        assert_eq!(completes, [ok, ok]);

        // Dealt, a chunk each encoder: behind an earlier buffer, two parts, one a thread; with
        // nothing out, a part each chunk.
        dec.set_deal_min_bytes(Some(0));
        dec.set_deal_chunk_bytes(Some(0));
        dec.set_helper_first(true);
        let earlier = command_buffer_message(406, 136, &blit_ops());
        assert_eq!(dec.decode(&device, &earlier).unwrap(), Ok(()));
        let message = command_buffer_message(407, 137, &passes(8));
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(
            p.world().committed().len(),
            3,
            "the earlier buffer and two parts"
        );
        p.world().complete_all(CompleteOn::Caller);
        let message = command_buffer_message(408, 138, &passes(8));
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(p.world().committed().len(), 8, "a part each chunk");
        p.world().complete_all(CompleteOn::Caller);
        let completes: Vec<_> = (answered(&posted).into_iter())
            .filter(|(kind, _)| *kind == RGFX_EVT_CB_COMPLETE)
            .collect();
        assert_eq!(completes, [ok, ok, ok]);
    }

    /// [`splitting`], its walks paced on the thread that decodes them, as a lane's are.
    fn pacing() -> Split {
        let split = splitting();
        split.dec.set_pace_anywhere(true);
        split
    }

    /// Waits, in real time, until `p` has `n` command buffers or more committed and not
    /// complete, and answers them.
    fn committed_at_least(p: &FakePlatform, n: usize) -> Vec<ObjId> {
        let mut waited = std::time::Duration::ZERO;
        loop {
            let committed = p.world().committed();
            if committed.len() >= n {
                return committed;
            }
            assert!(
                waited < std::time::Duration::from_secs(10),
                "{} committed",
                committed.len()
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
            waited += std::time::Duration::from_millis(1);
        }
    }

    /// Whether a walk of `decoders` waits after a cut for its parts to be seen complete
    /// ([`Decoders::pace_waits`](super::super::Decoders::pace_waits)), polled until one does.
    fn pace_waiting(decoders: &super::super::Decoders<FakePlatform>) -> bool {
        crate::graphics::tests::eventually(|| decoders.pace_waits() > 0)
    }

    /// A paced walk waits after a cut while its parts out run far ahead of the GPU
    /// ([`super::super::split`], "How far ahead of the GPU"): with nothing to estimate their GPU
    /// time from, once two parts or more are out and walked over [`PACE_UNKNOWN_WALK`]; it goes
    /// on as a part is seen complete, and, its parts' GPU time a small share of their walk's, cuts
    /// and commits the rest without waiting again. Its queue keeps the rate measured. The guest
    /// has one `CB_COMPLETE`, after its last part.
    #[test]
    fn a_paced_walk_waits_while_its_parts_run_far_ahead_of_the_gpu() {
        let Split {
            p, mut dec, posted, ..
        } = pacing();
        let device = p.device();
        let rate = Arc::clone(&dec.queue_counts(1).expect("queue 1").rate);
        let decoders = dec.decoders();
        let message = command_buffer_message(410, 140, &passes(8));
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| dec.decode(&device, &message).unwrap());
            let out = committed_at_least(&p, 2);
            assert!(pace_waiting(&decoders), "never waited for its parts");
            let held = p.world().committed();
            assert!(!walk.is_finished(), "waits with {} parts out", held.len());
            assert!(held.len() < 8, "{} parts out", held.len());
            // A tenth of a millisecond of GPU time against at least 250 µs of walk.
            assert!(p.world().set_gpu_times(out[0], 1_000, 101_000));
            assert!(p.world().complete(
                out[0],
                CommandBufferStatus::COMPLETED,
                None,
                CompleteOn::Caller
            ));
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        assert_eq!(p.world().committed().len(), 7, "the rest committed");
        assert!(
            rate.get().is_some_and(|r| r > 0.0 && r < 1.0),
            "{:?}",
            rate.get()
        );
        p.world().complete_all(CompleteOn::Caller);
        let completes: Vec<_> = (answered(&posted).into_iter())
            .filter(|(kind, _)| *kind == RGFX_EVT_CB_COMPLETE)
            .collect();
        assert_eq!(completes, [(RGFX_EVT_CB_COMPLETE, RGFX_CB_OK)]);
    }

    /// A complete burst can be encoded before the first walk-time cut.
    /// No earlier command or queue provides an estimate. The first two
    /// outstanding parts bound the walk, and a fast completion widens the
    /// budget without introducing a second guest completion.
    #[test]
    fn an_early_grid_cut_paces_a_burst_on_an_idle_device() {
        let Split {
            p, mut dec, posted, ..
        } = pacing();
        dec.set_cut_behind_work(false);
        let device = p.device();
        let clock = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |_| {
            clock.virtual_clock().advance(Duration::from_micros(1));
        })));
        let small = command_buffer_message(420, 150, &dispatches(8, 256));
        assert_eq!(dec.decode(&device, &small).unwrap(), Ok(()));
        assert_eq!(dec.parts_cut(), 0);
        p.world().complete_all(CompleteOn::Caller);
        posted.lock().clear();

        let decoders = dec.decoders();
        let message = command_buffer_message(421, 151, &dispatches(48, 32_768));
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| dec.decode(&device, &message).unwrap());
            let held = crate::graphics::tests::eventually(|| {
                walk.is_finished() || decoders.pace_waits() > 0
            });
            let out = p.world().committed();
            // A fast first sample may only double the next part. Drive
            // every subsequent wait too, leaving the final submissions
            // outstanding to check the single guest completion below.
            let mut finished = 0;
            let drained = crate::graphics::tests::eventually(|| {
                if walk.is_finished() {
                    return true;
                }
                let pending = p.world().committed();
                if pending.len() >= 2 {
                    assert!(p.world().set_gpu_times(pending[0], 1_000, 126_000));
                    assert!(p.world().complete(
                        pending[0],
                        CommandBufferStatus::COMPLETED,
                        None,
                        CompleteOn::Caller
                    ));
                    finished += 1;
                }
                false
            });
            assert_eq!(walk.join().unwrap(), Ok(()));
            assert!(drained && held && decoders.pace_waits() > 0);
            assert!((2..6).contains(&finished), "{finished} parts drained");
            assert_eq!(out.len(), 2);
        });
        p.world().complete_all(CompleteOn::Caller);
        let completes: Vec<_> = answered(&posted)
            .into_iter()
            .filter(|(kind, _)| *kind == RGFX_EVT_CB_COMPLETE)
            .collect();
        assert_eq!(completes, [(RGFX_EVT_CB_COMPLETE, RGFX_CB_OK)]);
    }

    /// `n` compute encoders, each of one dispatch of `groups` threadgroups of 8 by 8 by 1.
    fn dispatches(n: usize, groups: u64) -> Vec<u8> {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, RgfxComputeOpDispatchThreadgroups,
        };
        let dispatch = RgfxComputeOpDispatchThreadgroups {
            threadgroups_width: groups,
            threadgroups_height: 1,
            threadgroups_depth: 1,
            threads_width: 8,
            threads_height: 8,
            threads_depth: 1,
        };
        let one = [
            op(
                RGFX_OP_ENCODER_BEGIN_COMPUTE,
                RgfxComputePassDesc::default().as_bytes(),
            ),
            op(RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, dispatch.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        one.repeat(n)
    }

    /// A paced walk of dispatches behind its own first part cuts and waits by their threads
    /// ([`super::super::split`], "What a part's GPU time is estimated from"), on a queue that
    /// measured none, at the GPU time a thread that the device's other queues measured: here 50 ns,
    /// so an encoder of 320,000 threads is 16 ms, a part of its own, while its walk, of 30 us and
    /// at a rate its queue measured of a tenth of the walk, says 3 us. Two of them out hold it, and
    /// it goes on as one is seen complete, so another queue's buffer waits for two at the most.
    #[test]
    fn a_paced_walk_of_dispatches_waits_by_their_threads() {
        let Split { p, mut dec, .. } = pacing();
        dec.set_cut_behind_work(false);
        let device = p.device();
        let rate = Arc::clone(&dec.queue_counts(1).expect("queue 1").rate);
        rate.set(0.1);
        // Another queue's work: 1 ms for 20,000 threads.
        dec.shared
            .thread_rate
            .note(20_000, Duration::from_millis(1));
        let clock = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |index| {
            let us = if index < 3 { 250 } else { 10 };
            clock.virtual_clock().advance(Duration::from_micros(us));
        })));
        let decoders = dec.decoders();
        let message = command_buffer_message(416, 146, &dispatches(6, 5_000));
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| dec.decode(&device, &message).unwrap());
            let mut seen = Vec::new();
            for n in 1..5 {
                let out = committed_at_least(&p, 2);
                let looks = decoders.pace_waits();
                assert!(
                    crate::graphics::tests::eventually(|| decoders.pace_waits() > looks + 1),
                    "part {n}: never waited"
                );
                assert_eq!(p.world().committed().len(), 2, "part {n}");
                assert!(!walk.is_finished());
                assert!(!seen.contains(&out[0]));
                seen.push(out[0]);
                assert!(p.world().set_gpu_times(out[0], 1_000, 16_001_000));
                assert!((p.world()).complete(
                    out[0],
                    CommandBufferStatus::COMPLETED,
                    None,
                    CompleteOn::Caller
                ));
            }
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        p.world().complete_all(CompleteOn::Caller);
    }

    /// The parts a buffer of two encoders of many threads and 40 of few is cut into behind an earlier
    /// buffer of its queue, its first two parts, those two encoders, having run for `first` and
    /// `second` on the GPU before the encoder after each is walked. Where the walk is `paced`, each
    /// later part is seen complete once the walk waits, with two of them out at the most, 12 ms its
    /// GPU time.
    fn parts_behind(paced: bool, first: Duration, second: Duration) -> u64 {
        use super::super::split::PART_WALK_MOST;
        let Split { p, mut dec, .. } = if paced { pacing() } else { splitting() };
        dec.set_cut_behind_work(false);
        let device = p.device();
        let earlier = command_buffer_message(417, 147, &blit_ops());
        assert_eq!(dec.decode(&device, &earlier).unwrap(), Ok(()));
        let earlier = p.world().committed()[0];
        let done = |p: &FakePlatform, part, ran: Duration| {
            let end = 1_000 + u64::try_from(ran.as_nanos()).unwrap();
            assert!(p.world().set_gpu_times(part, 1_000, end));
            let status = CommandBufferStatus::COMPLETED;
            assert!((p.world()).complete(part, status, None, CompleteOn::Caller));
        };
        let world = Arc::clone(&p);
        dec.set_walk_hook(Some(Arc::new(move |index| {
            match index {
                3 => done(&world, world.world().committed()[1], first),
                6 => done(&world, world.world().committed()[1], second),
                _ => {}
            }
            let walk = if index < 5 {
                PART_WALK_MOST
            } else {
                Duration::from_micros(10)
            };
            world.virtual_clock().advance(walk);
        })));
        let decoders = dec.decoders();
        let cut = dec.parts_cut();
        let ops = [dispatches(2, 100_000), dispatches(40, 1)].concat();
        let message = command_buffer_message(418, 148, &ops);
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| dec.decode(&device, &message).unwrap());
            while !walk.is_finished() {
                let looks = decoders.pace_waits();
                let waits = || walk.is_finished() || decoders.pace_waits() > looks + 1;
                assert!(crate::graphics::tests::eventually(waits), "stands");
                if !walk.is_finished() {
                    let out = p.world().committed();
                    assert_eq!(out.len(), 3, "the earlier buffer and two parts");
                    assert_eq!(out[0], earlier);
                    done(&p, out[1], Duration::from_millis(12));
                }
            }
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        p.world().complete_all(CompleteOn::Caller);
        dec.parts_cut() - cut + 1
    }

    /// Once a part of dispatches ran for [`PART_LONG`], a paced walk cuts the rest of its buffer
    /// after [`LONG_ENCODERS`](super::super::split::LONG_ENCODERS) encoders and waits with two
    /// parts out, though its threads and its walk say that nothing of it is long
    /// ([`super::super::split`], "Long buffers"): 1, 1, 12, 12, 12 and 4 encoders. The rest is one
    /// part where the first ran a nanosecond less, where the second, which is all that says what an
    /// encoder of the rest takes, ran for 10 us, and where the walk isn't paced, whose short parts
    /// nothing would hold back from filling its queue.
    #[test]
    fn a_paced_walk_cuts_the_rest_of_a_long_buffer_short() {
        use super::super::split::PART_LONG;
        let (ms, short) = (Duration::from_millis(1), Duration::from_micros(10));
        assert_eq!(parts_behind(true, PART_LONG, ms), 6);
        assert_eq!(
            parts_behind(true, PART_LONG - Duration::from_nanos(1), ms),
            3
        );
        assert_eq!(parts_behind(true, PART_LONG, short), 3);
        assert_eq!(parts_behind(false, PART_LONG, ms), 3);
    }

    /// A paced walk whose parts' estimated GPU time stays low waits after a cut while the oldest
    /// of its parts out was committed [`PACE_AHEAD`] ago or more ([`super::super::split`], "How
    /// far ahead of the GPU"): its queue's walks measured a GPU time a hundredth of their walk's,
    /// and its ops walk 4 ms each, so its parts reach that age with a fraction of a millisecond
    /// estimated. It goes on once they are seen complete. The guest has one `CB_COMPLETE`, after
    /// its last part.
    #[test]
    fn a_paced_walk_waits_while_its_oldest_part_out_is_a_refresh_old() {
        use std::sync::atomic::AtomicU64;
        let Split {
            p, mut dec, posted, ..
        } = pacing();
        let device = p.device();
        let step = Arc::new(AtomicU64::new(4_000_000));
        let clock = Arc::clone(&p);
        let steps = Arc::clone(&step);
        dec.set_walk_hook(Some(Arc::new(move |_| {
            let ns = steps.load(std::sync::atomic::Ordering::Relaxed);
            clock.virtual_clock().advance(Duration::from_nanos(ns));
        })));
        dec.queue_counts(1).expect("queue 1").rate.set(0.01);
        let decoders = dec.decoders();
        let message = command_buffer_message(415, 145, &passes(8));
        std::thread::scope(|scope| {
            let walk = scope.spawn(|| dec.decode(&device, &message).unwrap());
            committed_at_least(&p, 2);
            assert!(pace_waiting(&decoders), "never waited for its parts");
            let held = p.world().committed();
            assert!(!walk.is_finished(), "waits with {} parts out", held.len());
            assert!(held.len() < 8, "{} parts out", held.len());
            // The rest walks in no time, so it is one part.
            step.store(0, std::sync::atomic::Ordering::Relaxed);
            for part in held {
                assert!(p.world().set_gpu_times(part, 1_000, 2_000));
                assert!(p.world().complete(
                    part,
                    CommandBufferStatus::COMPLETED,
                    None,
                    CompleteOn::Caller
                ));
            }
            assert_eq!(walk.join().unwrap(), Ok(()));
        });
        p.world().complete_all(CompleteOn::Caller);
        let completes: Vec<_> = (answered(&posted).into_iter())
            .filter(|(kind, _)| *kind == RGFX_EVT_CB_COMPLETE)
            .collect();
        assert_eq!(completes, [(RGFX_EVT_CB_COMPLETE, RGFX_CB_OK)]);
    }

    /// What ends a paced walk's wait at once ([`super::super::split`], "How far ahead of the
    /// GPU").
    #[derive(Clone, Copy, Debug)]
    enum PaceEnd {
        /// A reset of the device begins.
        Reset,
        /// The buffer's queue ends.
        QueueEnd,
        /// A part out fails.
        Fault,
        /// [`PACE_WAIT_MOST`] passes.
        Bound,
    }

    /// A paced walk's wait ends at once where a reset of the device begins, its queue ends, a part
    /// out fails or [`PACE_WAIT_MOST`] passes, none of its parts seen complete; it then walks on
    /// unpaced to its end, cutting and committing the rest as a walk did before it was paced, so
    /// nothing is left half-committed. A part of a second does not end it. The guest has one
    /// `CB_COMPLETE`, after its last part, with the failed part's error.
    #[test]
    fn a_paced_walk_s_wait_ends_at_a_reset_its_queue_s_end_a_fault_or_its_bound() {
        use reims_vgpu_vulkan::core::platform::types::NsErrorText;
        for end in [
            PaceEnd::Reset,
            PaceEnd::QueueEnd,
            PaceEnd::Fault,
            PaceEnd::Bound,
        ] {
            let Split {
                p, mut dec, posted, ..
            } = pacing();
            let device = p.device();
            let shared = Arc::clone(&dec.shared);
            let marks = Arc::clone(&dec.queue_counts(1).expect("queue 1").order);
            let decoders = dec.decoders();
            let message = command_buffer_message(420, 150, &passes(8));
            std::thread::scope(|scope| {
                let walk = scope.spawn(|| dec.decode(&device, &message).unwrap());
                let out = committed_at_least(&p, 2);
                assert!(
                    pace_waiting(&decoders),
                    "{end:?}: never waited for its parts"
                );
                assert!(!walk.is_finished(), "{end:?}: waits");
                match end {
                    PaceEnd::Reset => shared.commit_cancel.begin(),
                    PaceEnd::QueueEnd => marks.commit.end(),
                    PaceEnd::Fault => assert!(p.world().complete(
                        out[0],
                        CommandBufferStatus::ERROR,
                        Some(NsErrorText {
                            domain: "MTLCommandBufferErrorDomain".to_owned(),
                            code: 3,
                            description: "Page Fault".to_owned(),
                        }),
                        CompleteOn::Caller
                    )),
                    PaceEnd::Bound => {
                        // A part may run for a second on a slow GPU: the walk still waits for it.
                        let second = Duration::from_secs(1);
                        p.virtual_clock().advance(second);
                        let looks = decoders.pace_waits();
                        let looked = || decoders.pace_waits() > looks + 1;
                        assert!(
                            crate::graphics::tests::eventually(looked),
                            "a part of a second ended the wait"
                        );
                        p.virtual_clock().advance(PACE_WAIT_MOST - second);
                    }
                }
                assert_eq!(walk.join().unwrap(), Ok(()), "{end:?}");
            });
            let left = p.world().committed().len();
            let expected = if matches!(end, PaceEnd::Fault) { 7 } else { 8 };
            assert_eq!(left, expected, "{end:?}: every part committed");
            p.world().complete_all(CompleteOn::Caller);
            let status = if matches!(end, PaceEnd::Fault) {
                reims_vgpu_graphics::wire::RGFX_CB_PAGE_FAULT
            } else {
                RGFX_CB_OK
            };
            let completes: Vec<_> = (answered(&posted).into_iter())
                .filter(|(kind, _)| *kind == RGFX_EVT_CB_COMPLETE)
                .collect();
            assert_eq!(completes, [(RGFX_EVT_CB_COMPLETE, status)], "{end:?}");
        }
    }

    /// A walk that waits for an event by an op, or signals one, is never paced
    /// ([`super::super::split`], "How far ahead of the GPU"): a part's completion may wait for a
    /// buffer committed only after the walk's last part (one of its context's, which waits at the
    /// split's gate). One that signals in its first part cuts and commits every part with none
    /// seen complete; a buffer that waits for an event its context's other queue signals is
    /// committed whole, walked with nothing seen complete, and the signalling buffer is committed
    /// after it.
    #[test]
    fn a_walk_that_waits_for_or_signals_an_event_by_an_op_is_not_paced() {
        let Split { p, mut dec, .. } = pacing();
        let device = p.device();
        create_events(&p, &mut dec, 0);
        create_queue(&p, &mut dec, 9);

        // Signals plain event 6 in its first part.
        let mut ops = event_op(RGFX_OP_SIGNAL_EVENT, 6, 1);
        ops.extend(passes(8));
        let message = command_buffer_message(434, 162, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(p.world().committed().len(), 8, "8 parts");
        p.world().complete_all(CompleteOn::Caller);

        // Waits for shared event 7, which queue 9 of its context signals after it.
        let mut ops = event_op(RGFX_OP_WAIT_EVENT, 7, 1);
        ops.extend(passes(8));
        let message = command_buffer_message(436, 163, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(p.world().committed().len(), 1, "whole");
        let mut ops = event_op(RGFX_OP_SIGNAL_EVENT, 7, 1);
        ops.extend(render_ops());
        let signal = command_buffer_on(9, 437, &ops);
        assert_eq!(dec.decode(&device, &signal).unwrap(), Ok(()));
        assert_eq!(
            p.world().committed().len(),
            2,
            "the signal committed after it"
        );
        p.world().complete_all(CompleteOn::Caller);
    }

    /// A walk that waits from its begin for another queue's buffer is paced, and goes on unpaced
    /// once a buffer of its context waits for its last commit ([`super::super::split`], "How far
    /// ahead of the GPU"): the next buffer of that queue, of the same context, waits at the
    /// split's gate, which ends the walk's wait within a slice with none of its parts seen
    /// complete. The walk cuts and commits the rest, and the other queue's buffer is committed
    /// after its last part.
    #[test]
    fn a_paced_walk_goes_on_unpaced_once_a_buffer_of_its_context_waits_for_it() {
        use reims_vgpu_graphics::ops::{RGFX_OP_SURFACE_ORDER, RgfxSurfaceOrderWait};
        let Split { p, mut dec, .. } = pacing();
        let device = p.device();
        create_queue(&p, &mut dec, 9);
        // Queue 9's buffer, committed and not complete, which the walk waits for from its begin.
        let order = |waits: &[RgfxSurfaceOrderWait]| op(RGFX_OP_SURFACE_ORDER, waits.as_bytes());
        let read = command_buffer_on(9, 440, &order(&[]));
        assert_eq!(dec.decode(&device, &read).unwrap(), Ok(()));
        let mut ops = order(&[RgfxSurfaceOrderWait {
            queue_obj_id: 9,
            seqno: 440,
        }]);
        ops.extend(passes(8));
        let message = command_buffer_message(441, 170, &ops);
        let later = command_buffer_on(9, 442, &render_ops());
        let mut other = dec.sender(Some(0), super::super::Sinks::default());
        let commits = || {
            (p.call_log().calls().into_iter())
                .filter(|c| c.sel == "commit" || c.sel == "split")
                .filter_map(|c| c.thread)
                .filter(|t| t == "parts" || t == "other")
                .collect::<Vec<_>>()
        };
        let decoders = dec.decoders();
        std::thread::scope(|scope| {
            let walk = std::thread::Builder::new()
                .name("parts".into())
                .spawn_scoped(scope, || dec.decode(&p.device(), &message).unwrap())
                .unwrap();
            committed_at_least(&p, 3);
            assert!(
                pace_waiting(&decoders),
                "paced from its begin's wait: never waited"
            );
            assert!(!walk.is_finished(), "paced from its begin's wait");
            let out = commits().len();
            assert!(out < 8, "{out} parts out");
            let b = std::thread::Builder::new()
                .name("other".into())
                .spawn_scoped(scope, || other.decode(&p.device(), &later).unwrap())
                .unwrap();
            assert_eq!(walk.join().unwrap(), Ok(()));
            assert_eq!(b.join().unwrap(), Ok(()));
        });
        assert_eq!(
            commits(),
            [vec!["parts".to_owned(); 8], vec!["other".to_owned()]].concat(),
            "every part, none seen complete, then the other queue's buffer"
        );
        p.world().complete_all(CompleteOn::Caller);
    }

    /// Makes queue `obj_id` of `dec`'s context.
    fn create_queue(p: &FakePlatform, dec: &mut GraphicsDecoder<FakePlatform>, obj_id: u64) {
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&p.device(), queue.as_bytes()).unwrap(), Ok(()));
    }

    /// `n` passes of [`render_ops`].
    fn passes(n: usize) -> Vec<u8> {
        (0..n).map(|_| render_ops()).collect::<Vec<_>>().concat()
    }

    /// `n` passes each of one draw that names its pass's index: each pass's calls tell it from
    /// the others'.
    fn numbered(n: u64) -> Vec<u8> {
        (0..n)
            .map(|i| pass_of(&draw_ops(2, 16 * i, i)))
            .collect::<Vec<_>>()
            .concat()
    }

    /// A walk's call: its selector, and its arguments but the objects, which a walk makes anew.
    type Shape = (&'static str, Vec<String>);

    /// The calls a walk made since `mark`, each with whether a helper made it
    /// ([`super::super::helpers`]), and the object its command buffer makes an encoder on: every
    /// call of the platform's but the command buffers' makes, commits, parts and handlers, which a
    /// dealt walk makes otherwise than a whole one.
    fn walk_calls(p: &FakePlatform, mark: u64) -> Vec<(bool, Shape, Option<ObjId>)> {
        const NOT_THE_WALK: [&str; 6] = [
            "commandBuffer",
            "commit",
            "split",
            "part",
            "commitPart",
            "fold",
        ];
        (p.call_log().since(mark).into_iter())
            .filter(|c| !NOT_THE_WALK.contains(&c.sel) && !c.sel.contains("Handler"))
            .map(|c| {
                let args = (c.args.iter())
                    .filter(|a| !matches!(a, Arg::Obj(_)))
                    .map(|a| format!("{a:?}"))
                    .collect();
                let made = c.sel.starts_with("renderCommandEncoder").then_some(c.obj);
                (
                    c.thread.as_deref() == Some("reims-vgpu.graphics-helper"),
                    (c.sel, args),
                    made,
                )
            })
            .collect()
    }

    /// `calls`' chunks, each with the command buffer it was encoded into, in their order: each
    /// thread's calls cut where an encoder is made on another command buffer than the last, and
    /// the chunks of both threads ordered by their command buffers, which the walk makes in the
    /// chunks' order before it walks any, the first chunk's the buffer's own, made before them
    /// ([`GraphicsDecoder::walk_dealt`]). A whole walk's, in its order, where each op of a dealt
    /// buffer was walked once, its chunks in their order ([`shapes`]).
    fn dealt_chunks(calls: &[(bool, Shape, Option<ObjId>)]) -> Vec<(Vec<Shape>, ObjId)> {
        let of = |helper: bool| {
            let mut chunks: Vec<(Vec<Shape>, ObjId)> = Vec::new();
            for (_, shape, made) in calls.iter().filter(|c| c.0 == helper) {
                match made {
                    Some(cb) if chunks.last().is_none_or(|(_, last)| last != cb) => {
                        chunks.push((vec![shape.clone()], *cb));
                    }
                    _ => chunks.last_mut().unwrap().0.push(shape.clone()),
                }
            }
            chunks
        };
        let mut dealt = [of(false), of(true)].concat();
        dealt.sort_by_key(|(_, cb)| *cb);
        dealt
    }

    /// The calls of `chunks`, in their order.
    fn shapes(chunks: &[(Vec<Shape>, ObjId)]) -> Vec<Shape> {
        chunks.iter().flat_map(|(c, _)| c.iter().cloned()).collect()
    }

    /// The calls of a whole walk, `calls`, all made here, in their order.
    fn whole_shapes(calls: &[(bool, Shape, Option<ObjId>)]) -> Vec<Shape> {
        assert!(calls.iter().all(|(helper, ..)| !helper), "walked here");
        calls.iter().map(|(_, shape, _)| shape.clone()).collect()
    }

    /// The command buffers of `chunks`, in their order.
    fn cbs_of(chunks: &[(Vec<Shape>, ObjId)]) -> Vec<ObjId> {
        chunks.iter().map(|(_, cb)| *cb).collect()
    }

    /// Each record [`splitting`]'s sinks were handed since they were last emptied, by its type and
    /// status, emptied.
    fn answered(posted: &Sunk<(u32, u64, u32)>) -> Vec<(u32, u32)> {
        let taken = std::mem::take(&mut *posted.lock());
        taken
            .into_iter()
            .map(|(kind, _, status)| (kind, status))
            .collect()
    }

    /// Longer chunks after the first leave the first cut where it was, are of the length asked or
    /// half of what the first leaves, and change nothing where the queue holds room for two.
    #[test]
    fn longer_later_chunks_keep_the_first_cut_and_the_queue_room_bound() {
        const LONGER: usize = 24 * 1024;
        for kib in [40usize, 56, 60, 181] {
            let ops = passes((kib * 1024).div_ceil(render_ops().len()));
            let cuts =
                |step, most| deal(&ops, DEAL_MIN_BYTES, [DEAL_CHUNK_BYTES, step], most).unwrap();
            let short = cuts(DEAL_CHUNK_BYTES, TAKE_IN_FLIGHT_MAX);
            let longer = cuts(LONGER, TAKE_IN_FLIGHT_MAX);
            assert_eq!(longer[0], short[0]);
            assert!(longer.len() < short.len());
            assert!(longer.len() < if kib == 181 { 9 } else { 5 });
            let least = LONGER.min((ops.len() - longer[0]) / 2);
            assert!(longer.windows(2).all(|pair| pair[1] - pair[0] >= least));
            assert_eq!(cuts(LONGER, 2), cuts(DEAL_CHUNK_BYTES, 2));
        }
    }

    /// [`splitting`], its buffers of any length dealt to two threads, a chunk each encoder, the
    /// helper's started before this thread walks its own.
    fn dealing() -> Split {
        let split = splitting();
        split.dec.set_deal_min_bytes(Some(0));
        split.dec.set_deal_chunk_bytes(Some(0));
        split.dec.set_helper_first(true);
        split
    }

    /// Where an op stream is cut into chunks dealt to two threads: at the end of each encoder that
    /// ends the least bytes of a chunk after the last cut, into the most chunks at most, where it
    /// holds 8 render or blit encoders and the least bytes at least, a queue barrier in them or
    /// not; never where it holds an event's signal or wait, a compute or video encoder, a
    /// rasterization rate map's pass, an indirect command buffer's command, a residency of
    /// resources or a synchronize.
    ///
    /// A stream whose take says it may not be dealt ([`Take::may_deal`]), which the finish then
    /// does not read for a cut, is none a deal would cut; one a deal cuts may be.
    #[test]
    fn deal_cuts_only_streams_of_render_and_blit_encoders() {
        let deal = |ops: &[u8], min_bytes, chunk_bytes, most| {
            let cuts = deal(ops, min_bytes, [chunk_bytes; 2], most);
            assert!(cuts.is_none() || take(ops, |_| true, |_| true).may_deal());
            cuts
        };
        let may_deal = |ops: &[u8]| take(ops, |_| true, |_| true).may_deal();
        let pass = render_ops().len();
        let eight = passes(8);
        let at = |passes: &[usize]| Some(passes.iter().map(|n| n * pass).collect::<Vec<_>>());
        assert_eq!(
            deal(&eight, 0, 0, 64),
            at(&[1, 2, 3, 4, 5, 6, 7]),
            "each encoder"
        );
        assert_eq!(
            deal(&eight, eight.len(), 2 * pass, 64),
            at(&[2, 4, 6]),
            "chunks of two passes"
        );
        assert_eq!(
            deal(&eight, 0, 3 * pass, 64),
            at(&[3, 6]),
            "the last chunk shorter"
        );
        assert_eq!(deal(&eight, 0, 0, 3), at(&[3, 6]), "3 chunks at most");
        assert_eq!(deal(&eight, 0, 0, 2), at(&[4]), "2 chunks at most");
        assert_eq!(deal(&eight, 0, 0, 1), None, "no room for a second chunk");
        assert_eq!(deal(&eight, 0, 8 * pass, 64), None, "one chunk");
        let later = |n: usize, passes_each: usize, most| {
            super::deal(&passes(n), 0, [pass, passes_each * pass], most)
        };
        assert_eq!(
            later(13, 4, 64),
            at(&[1, 5, 9]),
            "each chunk after the first longer"
        );
        assert_eq!(later(9, 100, 64), at(&[1, 5]), "a chunk of it a thread");
        assert_eq!(later(9, 0, 64), at(&[1, 2, 3, 4, 5, 6, 7, 8]), "no shorter");
        assert_eq!(later(9, 100, 2), at(&[5]), "2 chunks at most");
        assert_eq!(
            deal(&eight, eight.len() + 1, 0, 64),
            None,
            "under the least bytes"
        );
        assert_eq!(deal(&passes(7), 0, 0, 64), None, "7 encoders");
        assert!(
            may_deal(&eight) && !may_deal(&passes(7)),
            "8 encoders, or 7"
        );
        // Each pass with a `QUEUE_BARRIER` after its begin, as the guest writes one at its call.
        let begin = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body()).len();
        let barriered = [
            &render_ops()[..begin],
            &queue_barrier_op(1, 2)[..],
            &render_ops()[begin..],
        ]
        .concat();
        let eight_barriered = (0..8).map(|_| barriered.clone()).collect::<Vec<_>>();
        assert_eq!(
            deal(&eight_barriered.concat(), 0, 0, 64),
            Some((1..8).map(|n| n * barriered.len()).collect()),
            "passes with a queue barrier"
        );
        let blits = (0..8).map(|_| blit_ops()).collect::<Vec<_>>().concat();
        assert_eq!(
            deal(&blits, 0, 4 * blit_ops().len(), 64),
            Some(vec![4 * blit_ops().len()]),
            "blit encoders"
        );
        let with = |extra: Vec<u8>| [passes(4), extra, passes(4)].concat();
        let compute = [
            op(RGFX_OP_ENCODER_BEGIN_COMPUTE, &[]),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        assert_eq!(deal(&with(compute), 0, 0, 64), None, "a compute encoder");
        assert_eq!(
            deal(&with(event_op(RGFX_OP_SIGNAL_EVENT, 7, 3)), 0, 0, 64),
            None,
            "a signal"
        );
        assert_eq!(
            deal(&with(event_op(RGFX_OP_WAIT_EVENT, 7, 3)), 0, 0, 64),
            None,
            "a wait"
        );
        for tag in [
            RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE,
            RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE,
        ] {
            let synchronize = [
                op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
                op(tag, &[0; 16]),
                op(RGFX_OP_ENCODER_END, &[]),
            ]
            .concat();
            assert_eq!(deal(&with(synchronize), 0, 0, 64), None, "{tag:#x}");
        }
        let mut short = eight.clone();
        short.truncate(eight.len() - 4);
        assert_eq!(deal(&short, 0, 0, 64), None, "a stream that does not parse");
    }

    /// [`deal`] takes no buffer with a compute encoder, a pass of a rasterization rate map, an
    /// indirect command buffer's execution, reset, copy or optimization, or a residency: each
    /// makes a stream it would cut one it does not, wherever it lies.
    #[test]
    fn deal_takes_no_compute_rate_map_indirect_command_or_residency() {
        use reims_vgpu_graphics::ops::render::{
            RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER, RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
            RGFX_OP_RENDER_USE_RESOURCES, RGFX_OP_RENDER_USE_RESOURCES_STAGES,
        };
        let compute = [
            op(RGFX_OP_ENCODER_BEGIN_COMPUTE, &[]),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        let render_with = |tag: u16| {
            [
                op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body()),
                op(tag, &[0; 32]),
                op(RGFX_OP_ENCODER_END, &[]),
            ]
            .concat()
        };
        let blit_with = |tag: u16| {
            [
                op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
                op(tag, &[0; 32]),
                op(RGFX_OP_ENCODER_END, &[]),
            ]
            .concat()
        };
        let rate_map = {
            let mut body = begin_render_body();
            let flags = RGFX_PASS_FLAG_RT_SIZE | RGFX_PASS_FLAG_RATE_MAP;
            body[4..8].copy_from_slice(&flags.to_le_bytes());
            [
                op(RGFX_OP_ENCODER_BEGIN_RENDER, &body),
                op(RGFX_OP_ENCODER_END, &[]),
            ]
            .concat()
        };
        assert!(deal(&passes(8), 0, [0; 2], 64).is_some());
        for (at, ops) in [
            compute,
            rate_map,
            render_with(RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER),
            render_with(RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT),
            render_with(RGFX_OP_RENDER_USE_RESOURCES),
            render_with(RGFX_OP_RENDER_USE_RESOURCES_STAGES),
            blit_with(RGFX_OP_BLIT_RESET_COMMANDS_IN_BUFFER),
            blit_with(RGFX_OP_BLIT_COPY_INDIRECT_COMMAND_BUFFER),
            blit_with(RGFX_OP_BLIT_OPTIMIZE_INDIRECT_COMMAND_BUFFER),
        ]
        .into_iter()
        .enumerate()
        {
            for before in [0, 1, 4, 8] {
                let stream = [passes(before), ops.clone(), passes(8 - before)].concat();
                assert_eq!(
                    deal(&stream, 0, [0; 2], 64),
                    None,
                    "stream {at} after {before}"
                );
            }
        }
    }

    /// A dealt command buffer whose commit of a part the platform raises at fails at its stand-in,
    /// no chunk walked again, the chunks before it committed and nothing at or after it, and its
    /// context's gate let go.
    #[test]
    fn a_dealt_buffer_whose_part_s_commit_raises_fails_at_its_stand_in() {
        let Split {
            p, mut dec, posted, ..
        } = dealing();
        let device = p.device();
        // At chunk 0's commit, then at chunk 3's.
        for (seqno, skip) in [(395, 0), (396, 3)] {
            let raise = Step::raise("NSInternalInconsistencyException", "refused");
            p.script().after("commitPart", skip, raise);
            let begun = dec.walks_begun();
            let mark = p.call_log().mark();
            let message = command_buffer_message(seqno, 120, &numbered(8));
            assert!(refusing(|| dec.decode(&device, &message)).is_err());
            assert_eq!(p.script().pending(), 0, "{seqno}: its script ran");
            assert_eq!(dec.walks_begun(), begun + 1, "its walk begun once");
            let dealt = dealt_chunks(&walk_calls(&p, mark));
            assert_eq!(
                p.world().committed(),
                cbs_of(&dealt)[..skip as usize],
                "{seqno}: the chunks before committed"
            );
            assert!(dec.stand_in_for_failed(&device, &message).unwrap());
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(
                posted.lock().split_off(0),
                [(RGFX_EVT_CB_COMPLETE, seqno, RGFX_CB_INTERNAL)]
            );
            assert!(dec.shared.split_gate.try_split(0).is_some());
        }
    }

    /// A dealt command buffer that the platform makes no command buffer for one of its chunks of
    /// ([`CommandBuffer::part`]), each made before any chunk is walked, is walked whole, as one
    /// not dealt: each op once, here, the command buffers made let go of unused, and its parts and
    /// records as a whole walk's. So is one whose queue's room runs out while its chunks' are
    /// made, as other walks and begins make command buffers on it: no make past the room, and no
    /// cut either, its queue full.
    #[test]
    fn a_dealt_buffer_whose_chunk_gets_no_command_buffer_or_room_is_walked_whole() {
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        let ops = numbered(8);
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &command_buffer_message(375, 105, &ops))
                .unwrap(),
            Ok(())
        );
        let whole = whole_shapes(&walk_calls(&p, mark));
        let parts_whole = p.world().complete_all(CompleteOn::Caller);
        let answered_whole = answered(&posted);

        dec.set_deal_min_bytes(Some(0));
        dec.set_deal_chunk_bytes(Some(0));
        p.script().after("part", 3, Step::Nil);
        let (begun, mark) = (dec.walks_begun(), p.call_log().mark());
        assert_eq!(
            dec.decode(&device, &command_buffer_message(376, 106, &ops))
                .unwrap(),
            Ok(())
        );
        assert_eq!(dec.walks_begun(), begun + 1, "its walk begun once");
        assert_eq!(
            whole_shapes(&walk_calls(&p, mark)),
            whole,
            "walked whole, here"
        );
        let sels = p.call_log().sels_since(mark);
        assert_eq!(sels.iter().filter(|s| **s == "part").count(), 4);
        assert!(!sels.contains(&"commitPart"), "cut as a whole walk is");
        assert_eq!(
            p.world().complete_all(CompleteOn::Caller),
            parts_whole,
            "its parts"
        );
        assert_eq!(answered(&posted), answered_whole);

        // Its third chunk's make held while other command buffers take the queue's room.
        let in_flight = Arc::clone(&dec.queue_counts(1).unwrap().in_flight);
        let held = HeldCall::new();
        p.script().after("part", 2, Step::Hold(held.clone()));
        let (begun, mark) = (dec.walks_begun(), p.call_log().mark());
        let walked = std::thread::scope(|s| {
            let filler = s.spawn(|| {
                assert!(held.reached(Duration::from_secs(10)), "a make held");
                in_flight.fetch_add(TAKE_IN_FLIGHT_MAX, Ordering::AcqRel);
                held.open();
            });
            let walked = dec.decode(&device, &command_buffer_message(377, 107, &ops));
            filler.join().unwrap();
            walked.unwrap()
        });
        in_flight.fetch_sub(TAKE_IN_FLIGHT_MAX, Ordering::AcqRel);
        assert_eq!(walked, Ok(()));
        assert_eq!(dec.walks_begun(), begun + 1, "its walk begun once");
        assert_eq!(
            whole_shapes(&walk_calls(&p, mark)),
            whole,
            "walked whole, here"
        );
        let sels = p.call_log().sels_since(mark);
        assert_eq!(sels.iter().filter(|s| **s == "part").count(), 3);
        assert!(
            !sels.contains(&"commitPart") && !sels.contains(&"split"),
            "not cut, its queue full"
        );
        assert_eq!(p.world().complete_all(CompleteOn::Caller), 1, "one commit");
        assert_eq!(answered(&posted), answered_whole);
    }

    /// A buffer dealt to two threads notes how long its ops took to walk, on its queue, and the
    /// queue's next one is cut by it: after its first chunk, into chunks a thread walks in
    /// [`SPLIT_AFTER`], no longer than what cuts the rest into [`DEAL_LATER_PARTS`], and as short
    /// as the first after a slow walk or none. On a Mac no longer than half of what is left, and,
    /// however slowly it walked, no shorter than a third of it or [`DEAL_LATER_BYTES`]. One walked
    /// on one thread notes nothing.
    ///
    /// [`SPLIT_AFTER`]: crate::graphics::decode::split::SPLIT_AFTER
    #[test]
    fn a_dealt_buffer_is_cut_by_the_last_ones_walk() {
        use crate::graphics::decode::split::SPLIT_AFTER;
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        let ops = passes(9 * DEAL_CHUNK_BYTES.div_ceil(render_ops().len()));
        let short = numbered(8);
        dec.set_helper_first(true);
        let rate = Arc::clone(&dec.queue_counts(1).unwrap().rate);
        let mut dealt = |object: u64, ops: &[u8]| {
            let mark = p.call_log().mark();
            assert_eq!(
                dec.decode(&device, &command_buffer_message(object, object, ops))
                    .unwrap(),
                Ok(())
            );
            let sels = p.call_log().sels_since(mark);
            p.world().complete_all(CompleteOn::Caller);
            answered(&posted);
            sels.iter().filter(|s| **s == "part").count() + 1
        };
        dealt(375, &short);
        assert_eq!(rate.dealt_in(SPLIT_AFTER), None, "walked on one thread");

        let on_mac = |a, b| if cfg!(target_os = "macos") { a } else { b };
        assert_eq!(dealt(376, &ops), on_mac(4, 9), "none dealt before it");
        assert!(rate.dealt_in(SPLIT_AFTER).is_some(), "its walk noted");

        rate.dealt(3 * DEAL_CHUNK_BYTES, SPLIT_AFTER);
        assert_eq!(
            dealt(377, &ops),
            on_mac(4, 7),
            "chunks of 1, 3, 3 and 2 on a Mac, else six after the first"
        );
        rate.dealt(100 * DEAL_CHUNK_BYTES, SPLIT_AFTER);
        assert_eq!(
            dealt(378, &ops),
            on_mac(3, 7),
            "a longer chunk for each thread on a Mac, else six still"
        );
        rate.dealt(1, SPLIT_AFTER);
        assert_eq!(
            dealt(379, &ops),
            on_mac(4, 9),
            "no more parts for a slower walk on a Mac, else as short as the first"
        );
        let chunk = |bytes: usize| bytes.div_ceil(render_ops().len());
        let long = passes(33 * chunk(DEAL_CHUNK_BYTES));
        let later = if cfg!(target_os = "macos") {
            (32 * chunk(DEAL_CHUNK_BYTES)).div_ceil(chunk(DEAL_LATER_BYTES))
        } else {
            32
        };
        assert_eq!(dealt(380, &long), 1 + later, "no third of a long buffer");
        rate.dealt(4 * DEAL_CHUNK_BYTES, SPLIT_AFTER);
        let walked = (32 * chunk(DEAL_CHUNK_BYTES)).div_ceil(chunk(4 * DEAL_CHUNK_BYTES));
        assert_eq!(dealt(381, &long), 1 + walked, "as long as a thread walks");
        rate.dealt(100 * DEAL_CHUNK_BYTES, SPLIT_AFTER);
        assert_eq!(
            dealt(382, &long),
            on_mac(3, 1 + DEAL_LATER_PARTS),
            "a faster walk's"
        );
    }

    /// [`deal`] answers a stream under the least bytes from its length alone, so it reads none of
    /// it: `None` whatever it holds, the ops of a stream it deals at its own length as much as
    /// bytes no walk parses. At the least bytes it reads the stream, and its answer follows what
    /// the stream holds.
    #[test]
    fn deal_reads_nothing_of_a_short_stream() {
        let dealt = passes(107);
        let least = dealt.len();
        let unparsed = vec![0xff; least];
        let deal_at =
            |ops: &[u8], min_bytes| deal(ops, min_bytes, [DEAL_CHUNK_BYTES; 2], TAKE_IN_FLIGHT_MAX);
        assert!(deal_at(&dealt, least).is_some(), "read: it deals");
        assert_eq!(deal_at(&unparsed, least), None, "read: it does not parse");
        for (ops, what) in [
            (&dealt[..], "it deals"),
            (&unparsed[..], "it does not parse"),
        ] {
            assert_eq!(deal_at(ops, least + 1), None, "a byte short, where {what}");
        }
        assert_eq!(deal_at(&[], least), None, "no ops");
    }

    /// A command buffer dealt to two threads answers as one walked whole, whichever thread is
    /// ahead: each op walked once, its even chunks here and its odd ones on a helper; each chunk's
    /// command buffer committed as a part in their order, the last chunk's the last; its walk
    /// begun once; one `CB_SCHEDULED` and one `CB_COMPLETE`, after its last part; and the error
    /// of a part that failed.
    #[test]
    fn a_dealt_buffer_answers_as_walked_whole() {
        use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsErrorText};
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        let ops = numbered(8);
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &command_buffer_message(360, 90, &ops))
                .unwrap(),
            Ok(())
        );
        let whole = whole_shapes(&walk_calls(&p, mark));
        p.world().complete_all(CompleteOn::Caller);
        let answered_whole = answered(&posted);
        assert_eq!(
            answered_whole,
            [
                (RGFX_EVT_CB_SCHEDULED, RGFX_CB_OK),
                (RGFX_EVT_CB_COMPLETE, RGFX_CB_OK)
            ]
        );

        dec.set_deal_min_bytes(Some(0));
        dec.set_deal_chunk_bytes(Some(0));
        dec.set_helper_first(true);
        // The helper started first, the two walks then in whatever order they run; then the
        // helper's walk held at its first op until this thread waits for one of its chunks.
        for (seqno, held) in [(361, false), (362, true)] {
            let (clock, decoders) = (Arc::clone(&p), dec.decoders());
            let waits = dec.deal_waits();
            dec.set_walk_hook(Some(Arc::new(move |_| {
                let helper = std::thread::current().name() == Some("reims-vgpu.graphics-helper");
                if helper && held {
                    // Bounded: a walk that never waits ends the hold, and the check below fails.
                    crate::graphics::tests::eventually(|| decoders.deal_waits() > waits);
                }
                clock.virtual_clock().advance(SPLIT_AFTER);
            })));
            let (begun, mark) = (dec.walks_begun(), p.call_log().mark());
            assert_eq!(
                dec.decode(&device, &command_buffer_message(seqno, 91, &ops))
                    .unwrap(),
                Ok(())
            );
            assert_eq!(dec.walks_begun(), begun + 1, "its walk begun once");
            let calls = walk_calls(&p, mark);
            let dealt = dealt_chunks(&calls);
            assert_eq!(dealt.len(), 8, "a chunk a pass");
            assert_eq!(
                shapes(&dealt),
                whole,
                "each op walked once, its chunks in their order"
            );
            assert_eq!(
                calls.iter().filter(|(helper, ..)| *helper).count(),
                calls.len() / 2,
                "the odd chunks on a helper"
            );
            if held {
                assert!(
                    dec.deal_waits() > waits,
                    "this thread waited for the helper"
                );
            }
            let sels = p.call_log().sels_since(mark);
            assert_eq!(sels.iter().filter(|s| **s == "part").count(), 7);
            assert_eq!(sels.iter().filter(|s| **s == "commitPart").count(), 7);
            assert!(!sels.contains(&"split"), "no cut inside a chunk");
            let parts = p.world().committed();
            assert_eq!(parts, cbs_of(&dealt), "each chunk a part, in their order");
            assert_eq!(
                answered(&posted),
                [(RGFX_EVT_CB_SCHEDULED, RGFX_CB_OK)],
                "at its take"
            );
            for part in &parts[..7] {
                let ok = CommandBufferStatus::COMPLETED;
                assert!(p.world().complete(*part, ok, None, CompleteOn::Caller));
            }
            assert!(posted.lock().is_empty(), "completed before its last part");
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(answered(&posted), [(RGFX_EVT_CB_COMPLETE, RGFX_CB_OK)]);
        }

        // A part between the first and the last fails: the buffer's error, as a part's of a
        // whole walk.
        assert_eq!(
            dec.decode(&device, &command_buffer_message(363, 92, &ops))
                .unwrap(),
            Ok(())
        );
        let parts = p.world().committed();
        assert_eq!(parts.len(), 8);
        let error = NsErrorText {
            domain: "MTLCommandBufferErrorDomain".to_owned(),
            code: 3,
            description: "Page Fault".to_owned(),
        };
        let failed = CommandBufferStatus::ERROR;
        assert!(
            p.world()
                .complete(parts[3], failed, Some(error), CompleteOn::Caller)
        );
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            answered(&posted),
            [
                (RGFX_EVT_CB_SCHEDULED, RGFX_CB_OK),
                (
                    RGFX_EVT_CB_COMPLETE,
                    reims_vgpu_graphics::wire::RGFX_CB_PAGE_FAULT
                )
            ]
        );
    }

    /// A command buffer's names for its work, which the platform keeps for the line of a lost
    /// device that loses it in flight ([`WorkNames`]): its object id, and the first compute and
    /// the first render pipeline state its encoders set, in their order, whether it is walked
    /// whole, cut in parts or dealt to two threads, a helper walking its chunks first; each of its
    /// parts holds the same names. A pipeline state set to nil is none, and a buffer that sets
    /// none names none.
    #[test]
    fn a_command_buffer_names_its_first_pipeline_states_in_its_encoders_order() {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RgfxOpSetPipelineState,
        };
        use reims_vgpu_vulkan::core::platform::resource::Library as _;
        use reims_vgpu_vulkan::core::platform::values::RenderPipelineDesc;
        // Compute pipeline states 70 and 71, and render ones 80 and 81.
        let pipelines = |p: &FakePlatform, dec: &mut GraphicsDecoder<FakePlatform>| {
            let device = p.device();
            let library = device.new_library(&[0; 8]).unwrap().unwrap();
            let f = library.new_function("f").unwrap();
            for id in [70, 71] {
                let state = device.new_compute_pipeline_state_for_function(Some(&f));
                let state = ObjHandle::ComputePipeline(state.unwrap().unwrap());
                dec.insert(id, state).unwrap();
            }
            for id in [80, 81] {
                let state = device.new_render_pipeline_state(&RenderPipelineDesc {
                    label: None,
                    vertex: &f,
                    fragment: &f,
                    color0_pixel_format: 80,
                    resource_index: None,
                });
                let state = ObjHandle::RenderPipeline(state.unwrap().unwrap());
                dec.insert(id, state).unwrap();
            }
        };
        let compute = |pipeline_obj_id: u64| {
            let pass = RgfxComputePassDesc::default();
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_COMPUTE, pass.as_bytes());
            let set = RgfxOpSetPipelineState { pipeline_obj_id };
            ops.extend(op(
                RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
                set.as_bytes(),
            ));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops
        };
        let render = |pipeline_obj_id: u64| {
            let mut ops = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin_render_body());
            let set = RgfxOpSetPipelineState { pipeline_obj_id };
            ops.extend(op(RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, set.as_bytes()));
            ops.extend(draw_ops(2, 0, 0));
            ops.extend(op(RGFX_OP_ENCODER_END, &[]));
            ops
        };
        // The parts committed, the names they share, then completed.
        let named = |p: &FakePlatform| {
            let parts = p.world().committed();
            let names: Vec<Arc<WorkNames>> = (parts.iter())
                .map(|part| p.world().work_names(*part).expect("named"))
                .collect();
            assert!(
                names.iter().all(|n| Arc::ptr_eq(n, &names[0])),
                "its parts share its names"
            );
            p.world().complete_all(CompleteOn::Caller);
            (parts.len(), names[0].cb(), names[0].firsts())
        };
        let ops = [render(0), compute(71), compute(70), render(81), render(80)].concat();

        let (p, mut dec) = setup();
        pipelines(&p, &mut dec);
        let device = p.device();
        let message = command_buffer_message(400, 40, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(named(&p), (1, 400, (71, 81)), "walked whole");
        let message = command_buffer_message(401, 41, &[render(0), render(0)].concat());
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(named(&p), (1, 401, (0, 0)), "none set");

        let Split { p, mut dec, .. } = splitting();
        pipelines(&p, &mut dec);
        let device = p.device();
        let message = command_buffer_message(402, 42, &ops);
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(named(&p), (5, 402, (71, 81)), "a part an encoder");

        // A chunk a pass, the helper's, the odd ones, walked first: the first render pipeline
        // state set is the second chunk's, though this thread may set the third's first.
        let Split { p, mut dec, .. } = dealing();
        pipelines(&p, &mut dec);
        let device = p.device();
        let mut passes = vec![render(0), render(81), render(80)];
        passes.resize(8, render(0));
        let message = command_buffer_message(403, 43, &passes.concat());
        let mark = p.call_log().mark();
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let helped = walk_calls(&p, mark)
            .iter()
            .filter(|(helper, ..)| *helper)
            .count();
        assert!(helped > 0, "the helper walked chunks of it");
        assert_eq!(named(&p), (8, 403, (0, 81)), "dealt");
    }

    /// A dealt buffer's chunks go to the two threads the longest first, each to the thread dealt
    /// fewer bytes so far, this thread on a tie, the first chunk always this thread's: chunks of
    /// one length in turn, the odd ones to the helper; a longest chunk anywhere after the first
    /// to the helper, which takes the others only while it holds fewer bytes.
    #[test]
    fn helper_chunks_deals_the_longest_first_to_the_thread_dealt_fewer_bytes() {
        let chunks_of = |lens: &[usize]| -> Vec<Range<usize>> {
            let mut at = 0;
            (lens.iter())
                .map(|len| {
                    at += len;
                    at - len..at
                })
                .collect()
        };
        let (f, t) = (false, true);
        for (lens, helper) in [
            (&[4, 4, 4, 4, 4, 4][..], &[f, t, f, t, f, t][..]),
            (&[4, 4, 4, 4, 4], &[f, t, f, t, f]),
            (&[5, 7], &[f, t]),
            // Heaven's frame buffer's chunks, in KiB (job 32395).
            (&[161, 135, 471, 51, 1], &[f, f, t, f, f]),
            (&[10, 10, 10, 100], &[f, f, f, t]),
            (&[100, 10, 10, 10], &[f, t, t, t]),
            (&[30, 10, 50, 40, 20], &[f, f, t, f, t]),
        ] {
            assert_eq!(helper_chunks(&chunks_of(lens)), helper, "{lens:?}");
        }
    }

    /// A dealt buffer whose third pass is far the longest has the helper walk that pass alone,
    /// from the walk's start, and this thread every other chunk: each op walked once, each
    /// chunk a part committed in their order, and the buffer's records as a whole walk's.
    #[test]
    fn a_dealt_buffer_s_longest_chunk_goes_to_the_helper_and_the_order_stays() {
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        let draws = |pass: u64, n: u64| -> Vec<u8> {
            (0..n).flat_map(|d| draw_ops(2, 16 * pass, d)).collect()
        };
        let long = 2;
        let ops: Vec<u8> = (0..8)
            .map(|i| pass_of(&draws(i, if i == long { 40 } else { 2 })))
            .collect::<Vec<_>>()
            .concat();
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &command_buffer_message(365, 95, &ops))
                .unwrap(),
            Ok(())
        );
        let whole = whole_shapes(&walk_calls(&p, mark));
        p.world().complete_all(CompleteOn::Caller);
        let answered_whole = answered(&posted);

        dec.set_deal_min_bytes(Some(0));
        dec.set_deal_chunk_bytes(Some(0));
        dec.set_helper_first(true);
        let (begun, mark) = (dec.walks_begun(), p.call_log().mark());
        assert_eq!(
            dec.decode(&device, &command_buffer_message(366, 96, &ops))
                .unwrap(),
            Ok(())
        );
        assert_eq!(dec.walks_begun(), begun + 1, "its walk begun once");
        // Each call to the chunk whose command buffer its thread's last encoder was made on.
        let calls = walk_calls(&p, mark);
        let mut chunk_of: Vec<(ObjId, bool, Vec<Shape>)> = Vec::new();
        let mut last = [None::<usize>, None];
        for (helper, shape, made) in calls {
            let at = match made {
                Some(cb) => {
                    chunk_of.push((cb, helper, Vec::new()));
                    chunk_of.len() - 1
                }
                None => last[usize::from(helper)].expect("a call in an encoder"),
            };
            last[usize::from(helper)] = Some(at);
            chunk_of[at].2.push(shape);
        }
        let parts = p.world().committed();
        assert_eq!(parts.len(), 8, "a chunk a pass, each a part");
        let in_order: Vec<&(ObjId, bool, Vec<Shape>)> = (parts.iter())
            .map(|cb| {
                chunk_of
                    .iter()
                    .find(|c| c.0 == *cb)
                    .expect("a chunk walked")
            })
            .collect();
        assert_eq!(
            in_order.iter().map(|c| c.1).collect::<Vec<_>>(),
            [false, false, true, false, false, false, false, false],
            "the longest chunk the helper's alone"
        );
        assert_eq!(
            in_order
                .iter()
                .flat_map(|c| c.2.iter().cloned())
                .collect::<Vec<_>>(),
            whole,
            "each op walked once, its chunks committed in their order"
        );
        let sels = p.call_log().sels_since(mark);
        assert_eq!(sels.iter().filter(|s| **s == "commitPart").count(), 7);
        assert_eq!(
            answered(&posted),
            [(RGFX_EVT_CB_SCHEDULED, RGFX_CB_OK)],
            "at its take"
        );
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            answered(&posted),
            answered_whole[1..],
            "completed as a whole walk"
        );
    }

    /// The chunks of a dealt buffer no helper has taken by the end of this thread's first are
    /// taken back and walked here, as a whole walk goes on: each op once, the walk begun once,
    /// the command buffers made for the chunks let go of unused, and the buffer's parts and
    /// records as a whole walk's.
    #[test]
    fn a_dealt_buffer_no_helper_takes_is_walked_here() {
        let Split {
            p, mut dec, posted, ..
        } = splitting();
        let device = p.device();
        let ops = numbered(8);
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &command_buffer_message(370, 100, &ops))
                .unwrap(),
            Ok(())
        );
        let whole = whole_shapes(&walk_calls(&p, mark));
        let parts_whole = p.world().complete_all(CompleteOn::Caller);
        let answered_whole = answered(&posted);

        dec.set_deal_min_bytes(Some(0));
        dec.set_deal_chunk_bytes(Some(0));
        let held = dec.shared.helpers.hold_all();
        let (begun, mark) = (dec.walks_begun(), p.call_log().mark());
        assert_eq!(
            dec.decode(&device, &command_buffer_message(371, 101, &ops))
                .unwrap(),
            Ok(())
        );
        drop(held);
        assert_eq!(dec.walks_begun(), begun + 1, "its walk begun once");
        assert_eq!(
            whole_shapes(&walk_calls(&p, mark)),
            whole,
            "each op walked once, in its order"
        );
        let sels = p.call_log().sels_since(mark);
        assert_eq!(
            sels.iter().filter(|s| **s == "part").count(),
            7,
            "every chunk's but the first's"
        );
        assert!(!sels.contains(&"commitPart"), "cut as a whole walk is");
        assert_eq!(
            p.world().complete_all(CompleteOn::Caller),
            parts_whole,
            "its parts"
        );
        assert_eq!(answered(&posted), answered_whole);
    }

    /// A dealt walk that faults in a chunk has its failure at its stand-in's completion alone, as
    /// one whose walk faults whole: the fault of the first chunk in their order that faults,
    /// whichever thread found its own first, the parts before it committed, nothing at or after
    /// it committed, and its context's gate let go.
    #[test]
    fn a_dealt_walk_that_faults_answers_its_first_faulting_chunk() {
        use reims_vgpu_graphics::ops::blit::RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER;
        let Split {
            p, mut dec, posted, ..
        } = dealing();
        let device = p.device();
        // A render op and a blit op with no encoder open fault the walk, each its own way.
        let render = op(
            RGFX_OP_RENDER_DRAW_PRIMITIVES,
            RgfxOpDrawPrimitives {
                primitive_type: 3,
                vertex_start: 0,
                vertex_count: 3,
            }
            .as_bytes(),
        );
        let blit = op(RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, &[0; 40]);
        // Chunk `i` is what follows pass `i - 1`'s end, and pass `i`: the stream with `bad` at
        // the start of each of `chunks`.
        let with = |faults: &[(u64, &[u8])]| {
            (0..8u64)
                .map(|i| {
                    let bad: Vec<u8> = (faults.iter())
                        .filter(|(at, _)| *at == i)
                        .flat_map(|(_, b)| b.iter().copied())
                        .collect();
                    [bad, pass_of(&draw_ops(2, 16 * i, i))].concat()
                })
                .collect::<Vec<_>>()
                .concat()
        };
        // The stream; the chunk that faults first, and its group: the helper's, this thread's
        // later chunk walked; the helper's, found as this thread found its own later one; this
        // thread's, the helper's later; and this thread's first chunk. A chunk with a fault op is
        // longer than the others, so it is dealt first ([`helper_chunks`]): the longest to the
        // helper, the next to this thread.
        let cases: [(u64, Vec<u8>, usize, &str); 4] = [
            (390, with(&[(3, &render[..])]), 3, "render"),
            (391, with(&[(2, &blit[..]), (5, &render[..])]), 2, "blit"),
            (392, with(&[(3, &render[..]), (4, &blit[..])]), 3, "render"),
            (393, with(&[(0, &blit[..])]), 0, "blit"),
        ];
        for (cb, ops, first, group) in cases {
            assert!(deal(&ops, 0, [0; 2], 64).is_some());
            let mark = p.call_log().mark();
            let message = command_buffer_message(cb, cb - 300, &ops);
            let fault = refusing(|| dec.decode(&device, &message)).unwrap_err();
            let detail = fault.detail().unwrap_or_default().to_owned();
            assert!(
                detail.contains(&format!("a {group} op")),
                "{cb}: the first chunk's fault ({detail})"
            );
            let cbs = cbs_of(&dealt_chunks(&walk_calls(&p, mark)));
            let parts = p.world().committed();
            assert!(
                parts.len() <= first,
                "{cb}: nothing at or after it committed"
            );
            assert_eq!(parts, cbs[..parts.len()], "{cb}: the parts before it");
            assert!(dec.stand_in_for_failed(&device, &message).unwrap());
            p.world().complete_all(CompleteOn::Caller);
            assert_eq!(
                *posted.lock(),
                [(RGFX_EVT_CB_COMPLETE, cb, RGFX_CB_INTERNAL)]
            );
            posted.lock().clear();
            assert!(
                dec.shared.split_gate.try_split(0).is_some(),
                "{cb}: the gate held after the walk"
            );
        }
    }

    /// A dealt walk begun in an entry before the process's exit began ends after it, its helper
    /// starting its chunks once the exit closed the gate and walking all of them, so the entry,
    /// and the exit waiting for it, end: the helper's walk is part of the entry's, with no step of
    /// the exit gate of its own ([`crate::entry::run_within`]). In a child, which exits.
    #[test]
    fn a_dealt_walk_ends_once_the_process_s_exit_began() {
        const TEST: &str =
            "graphics::decode::cmdbuf::tests::a_dealt_walk_ends_once_the_process_s_exit_began";
        const CHILD: &str = "RVG_DEAL_EXIT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{err}");
            assert!(
                err.contains("dealt walk ended: Ok(Ok(())), 4 of 8 chunks on the helper"),
                "{err}"
            );
            return;
        }
        let Split { p, dec, .. } = dealing();
        let in_step = Arc::new(AtomicBool::new(false));
        let walker = {
            let in_step = Arc::clone(&in_step);
            std::thread::Builder::new()
                .name("walker".to_owned())
                .spawn(move || {
                    crate::entry::run(|| {
                        in_step.store(true, Ordering::SeqCst);
                        while !reims_vgpu_vulkan::exit_gate::closed() {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        let mark = p.call_log().mark();
                        let device = p.device();
                        let mut dec = dec;
                        let message = command_buffer_message(400, 130, &numbered(8));
                        let walked = refusing(|| dec.decode(&device, &message));
                        let calls = walk_calls(&p, mark);
                        let theirs: Vec<_> = calls.iter().filter(|c| c.0).cloned().collect();
                        let theirs = dealt_chunks(&theirs);
                        let _ = std::io::Write::write_fmt(
                            &mut std::io::stderr(),
                            format_args!(
                                "dealt walk ended: {walked:?}, {} of 8 chunks on the helper\n",
                                theirs.len()
                            ),
                        );
                    });
                })
                .unwrap()
        };
        while !in_step.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        reims_vgpu_vulkan::exit_gate::arm();
        drop(walker);
        crate::graphics::tests::host_exit(0);
    }
}
