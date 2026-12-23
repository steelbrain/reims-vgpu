//! CPU stand-ins for named kernels, so that a fake dispatch writes what the GPU's would.
//!
//! The fake platform runs no shader, so a dispatch writes nothing unless a test registers a stand-in.
//! A test registers one for a function's name ([`World::stand_in`]). A fake compute encoder then
//! takes each dispatch it records of a pipeline made from that function
//! (`newComputePipelineStateWithFunction:error:`, the pipeline's [`PipelineModel::function`]),
//! with the buffers bound then ([`Dispatch`]). The stand-in runs on the CPU when the dispatch's
//! command buffer completes, in the order the dispatches were recorded. This is before the
//! command buffer's completed handlers and the events it signals, as the GPU's writes land before
//! a wait on its completion returns. A command buffer that ends in an error, whether it failed or
//! a command of it did, runs none of its stand-ins, as a GPU that faulted is not trusted to have
//! written anything. A dispatch of a function no stand-in names writes nothing, as before.
//!
//! The whole module, like the testkit, is built only for tests and under the `testkit` feature
//! (`core`'s `#[cfg(any(test, feature = "testkit"))] pub mod testkit`), so the rt platform's
//! builds hold none of it.
//!
//! [`World::stand_in`]: super::objects::World::stand_in
//! [`PipelineModel::function`]: super::impls::resource::PipelineModel::function

#![allow(clippy::panic)] // a test harness reports failure by panicking (17.4: test-only code)

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use super::guest_ram::RawRegion;
use super::objects::{AnyHandle, BufferModel, Model, World};
use super::platform::FakePlatform;
use crate::core::host::HostPtr;
use crate::core::num;
use crate::core::platform::compute::ComputeCmd;
use crate::core::platform::types::MtlSize;
use crate::core::sync::Mutex;

/// A stand-in for a kernel: what one dispatch of it writes, from the buffers bound to it.
pub type StandIn = Arc<dyn Fn(&Dispatch) + Send + Sync>;

/// A buffer bound to a dispatch: the buffer, kept alive until the dispatch runs, and the offset
/// it is bound at.
pub(crate) struct Bound {
    pub(crate) buffer: AnyHandle,
    pub(crate) offset: u64,
}

/// One recorded dispatch of a kernel a stand-in names, as its stand-in sees it when its command
/// buffer completes: the threads of its grid and the buffers of the buffer table, by index.
pub struct Dispatch {
    threads: [u64; 3],
    bound: Vec<Option<Bound>>,
    /// Each bound buffer's bytes from its offset as the dispatch runs ([`Dispatch::resolve`]);
    /// `None` where none is bound or it has no host bytes.
    spans: Vec<Option<Span>>,
}

/// A bound buffer's bytes from its bound offset: in memory the fake made for it, or, for a
/// buffer over memory of the caller's (the guest's RAM, a no-copy buffer), through the fake
/// address space, which keeps each alias of a page up to date. Those are read once, at the
/// dispatch's first use of them, and what the stand-in wrote of them is written back once it
/// returns ([`Dispatch::write_back`]): each call of the fake address space brings every alias up
/// to date byte by byte, so that a call a word would hold a dispatch of a picture for seconds.
/// Nothing else writes a buffer while a dispatch of its command buffer writes it.
enum Span {
    Region {
        region: Arc<RawRegion>,
        at: u64,
        len: u64,
    },
    Vm {
        world: Arc<World>,
        at: HostPtr,
        len: u64,
        staged: Mutex<Staged>,
    },
}

/// A [`Span::Vm`]'s bytes as the stand-in sees them: read at its first use, and the range of
/// them it wrote, from its first byte written to past its last.
#[derive(Default)]
struct Staged {
    bytes: Option<Vec<u8>>,
    written: Option<(usize, usize)>,
}

impl Span {
    fn len(&self) -> u64 {
        match self {
            Span::Region { len, .. } | Span::Vm { len, .. } => *len,
        }
    }
}

impl fmt::Debug for Dispatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let offsets: Vec<Option<u64>> = (self.bound.iter())
            .map(|b| b.as_ref().map(|b| b.offset))
            .collect();
        f.debug_struct("Dispatch")
            .field("threads", &self.threads)
            .field("offsets", &offsets)
            .finish()
    }
}

impl Dispatch {
    /// A dispatch of `threads` threads in each dimension, with `bound` at the buffer table's
    /// indices from 0.
    pub(crate) fn new(threads: [u64; 3], bound: Vec<Option<Bound>>) -> Dispatch {
        Dispatch {
            threads,
            bound,
            spans: Vec::new(),
        }
    }

    /// Finds each bound buffer's bytes as it runs: the memory the fake made for it, whatever its
    /// storage (a private dma-buf buffer's among them), else its contents through the fake
    /// address space; a buffer bound past its length, or with neither, has none.
    fn resolve(&mut self) {
        self.spans = (self.bound.iter())
            .map(|bound| {
                let bound = bound.as_ref()?;
                let obj = bound.buffer.obj();
                let (mem, contents, length) = match &obj.state().model {
                    Model::Buffer(BufferModel {
                        mem,
                        contents,
                        length,
                        ..
                    }) => (mem.clone(), *contents, *length),
                    _ => return None,
                };
                let len = length.checked_sub(bound.offset)?;
                match mem {
                    Some(region) => Some(Span::Region {
                        region,
                        at: bound.offset,
                        len,
                    }),
                    None if contents.is_null() => None,
                    None => Some(Span::Vm {
                        world: Arc::clone(obj.world()),
                        at: contents.wrapping_add(bound.offset),
                        len,
                        staged: Mutex::new(Staged::default()),
                    }),
                }
            })
            .collect();
    }

    /// The threads of its grid in each dimension: a `dispatchThreads`' grid, or a
    /// `dispatchThreadgroups`' threadgroups times the threads of each.
    pub fn threads(&self) -> [u64; 3] {
        self.threads
    }

    /// The bytes of the buffer bound at `index` from its bound offset, where 4 at `at` lie
    /// within them. Panics otherwise: a stand-in that reads or writes past them is a test's
    /// mistake.
    fn word(&self, index: usize, at: u64) -> &Span {
        let span = (self.spans.get(index))
            .and_then(Option::as_ref)
            .unwrap_or_else(|| {
                panic!("a stand-in used buffer {index}, which has no host bytes bound")
            });
        let len = span.len();
        assert!(
            at.checked_add(4).is_some_and(|end| end <= len),
            "a stand-in used buffer {index} at {at}, past its {len} bytes"
        );
        span
    }

    /// The bytes of the buffer bound at `index` from its bound offset.
    pub fn len(&self, index: usize) -> u64 {
        (self.spans.get(index))
            .and_then(Option::as_ref)
            .map_or(0, Span::len)
    }

    /// The little-endian 32-bit word at byte `at` of the buffer bound at `index`, from its bound
    /// offset. Panics past the buffer's bytes.
    pub fn load_u32(&self, index: usize, at: u64) -> u32 {
        let mut bytes = [0; 4];
        let read = match self.word(index, at) {
            Span::Region {
                region, at: from, ..
            } => region.read(from + at, &mut bytes),
            Span::Vm {
                world,
                at: from,
                len,
                staged,
            } => {
                let mut staged = staged.lock();
                let at = num::ToUsize::to_usize(at);
                let word = (staged_bytes(&mut staged, world, *from, *len))
                    .and_then(|staged| staged.get(at..at + 4));
                match word {
                    Some(word) => {
                        bytes.copy_from_slice(word);
                        true
                    }
                    None => false,
                }
            }
        };
        assert!(read, "buffer {index}'s bytes at {at} do not read");
        u32::from_le_bytes(bytes)
    }

    /// Stores `value`, little-endian, at byte `at` of the buffer bound at `index`, from its bound
    /// offset. Panics past the buffer's bytes.
    pub fn store_u32(&self, index: usize, at: u64, value: u32) {
        let bytes = value.to_le_bytes();
        let written = match self.word(index, at) {
            Span::Region { region, at: to, .. } => region.write(to + at, &bytes),
            Span::Vm {
                world,
                at: to,
                len,
                staged,
            } => {
                let mut staged = staged.lock();
                let at = num::ToUsize::to_usize(at);
                let word = (staged_bytes(&mut staged, world, *to, *len))
                    .and_then(|staged| staged.get_mut(at..at + 4));
                let stored = match word {
                    Some(word) => {
                        word.copy_from_slice(&bytes);
                        true
                    }
                    None => false,
                };
                if stored {
                    staged.written = Some(match staged.written {
                        Some((first, end)) => (first.min(at), end.max(at + 4)),
                        None => (at, at + 4),
                    });
                }
                stored
            }
        };
        assert!(
            written,
            "buffer {index}'s bytes at {at} do not take a write"
        );
    }

    /// Writes back what the stand-in wrote of each buffer it reached through the fake address
    /// space ([`Span`]), at once, reaching every alias.
    fn write_back(&self) {
        for (index, span) in self.spans.iter().enumerate() {
            let Some(Span::Vm {
                world, at, staged, ..
            }) = span
            else {
                continue;
            };
            let staged = staged.lock();
            let (Some(bytes), Some((first, end))) = (&staged.bytes, staged.written) else {
                continue;
            };
            let to = at.wrapping_add(num::ToU64::to_u64(first));
            let written = (bytes.get(first..end)).is_some_and(|bytes| world.vm.write(to, bytes));
            assert!(
                written,
                "buffer {index}'s bytes from {first} do not take a write"
            );
        }
    }
}

/// The bytes of a [`Span::Vm`] at `at`, `len` of them, read through `world`'s address space at
/// their first use; `None` where they do not read.
fn staged_bytes<'a>(
    staged: &'a mut Staged,
    world: &World,
    at: HostPtr,
    len: u64,
) -> Option<&'a mut Vec<u8>> {
    if staged.bytes.is_none() {
        staged.bytes = world.vm.read(at, len);
    }
    staged.bytes.as_mut()
}

/// A dispatch waiting for its command buffer's completion, with the stand-in that runs it.
pub(crate) struct Pending {
    pub(crate) run: StandIn,
    pub(crate) dispatch: Dispatch,
}

impl Pending {
    /// Runs the stand-in over the dispatch's buffers as they are now.
    pub(crate) fn run(mut self) {
        self.dispatch.resolve();
        (self.run)(&self.dispatch);
        self.dispatch.write_back();
    }
}

impl fmt::Debug for Pending {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pending")
            .field("dispatch", &self.dispatch)
            .finish()
    }
}

/// What a fake compute encoder keeps for its dispatches' stand-ins: the function of the pipeline
/// set, and the buffers bound at the buffer table's indices with their offsets.
#[derive(Default)]
pub(crate) struct Bindings {
    function: Option<String>,
    buffers: BTreeMap<u64, Bound>,
}

impl fmt::Debug for Bindings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let offsets: BTreeMap<u64, u64> =
            self.buffers.iter().map(|(i, b)| (*i, b.offset)).collect();
        f.debug_struct("Bindings")
            .field("function", &self.function)
            .field("offsets", &offsets)
            .finish()
    }
}

/// What a compute command changes of [`Bindings`], or the dispatch it records.
pub(crate) enum Change {
    /// A pipeline set, and the function it was made from; or nil.
    Pipeline(Option<String>),
    /// Buffers bound, or unbound, at indices, with their offsets.
    Buffers(Vec<(u64, Option<Bound>)>),
    /// A bound buffer's offset changed.
    Offset { index: u64, offset: u64 },
    /// A dispatch of that many threads in each dimension.
    Dispatch([u64; 3]),
}

impl Change {
    /// What `cmd` changes, where it changes anything a stand-in reads.
    pub(crate) fn of(cmd: &ComputeCmd<'_, FakePlatform>) -> Option<Change> {
        let size = |s: &MtlSize| [s.width, s.height, s.depth];
        Some(match cmd {
            ComputeCmd::SetComputePipelineState { state } => {
                Change::Pipeline(state.and_then(|p| match &p.state().model {
                    Model::Pipeline(m) => m.function.clone(),
                    _ => None,
                }))
            }
            ComputeCmd::SetBuffers {
                buffers,
                offsets,
                range,
            } => Change::Buffers(
                buffers
                    .iter()
                    .zip(offsets.iter())
                    .zip(range.location..)
                    .map(|((buffer, &offset), index)| {
                        (
                            index,
                            buffer.map(|b| Bound {
                                buffer: b.erase(),
                                offset,
                            }),
                        )
                    })
                    .collect(),
            ),
            ComputeCmd::SetBufferOffset { offset, index } => Change::Offset {
                index: *index,
                offset: *offset,
            },
            ComputeCmd::DispatchThreads {
                threads_per_grid, ..
            } => Change::Dispatch(size(threads_per_grid)),
            ComputeCmd::DispatchThreadgroups {
                threadgroups_per_grid,
                threads_per_threadgroup,
            } => {
                let [gx, gy, gz] = size(threadgroups_per_grid);
                let [tx, ty, tz] = size(threads_per_threadgroup);
                Change::Dispatch([
                    gx.saturating_mul(tx),
                    gy.saturating_mul(ty),
                    gz.saturating_mul(tz),
                ])
            }
            _ => return None,
        })
    }

    /// Applies the change of a command its encoder recorded to `bindings`: a dispatch of a
    /// function `world` has a stand-in for is answered with the dispatch to run at its command
    /// buffer's completion.
    pub(crate) fn apply(self, bindings: &mut Bindings, world: &World) -> Option<Pending> {
        match self {
            Change::Pipeline(function) => bindings.function = function,
            Change::Buffers(bound) => {
                for (index, buffer) in bound {
                    match buffer {
                        Some(buffer) => bindings.buffers.insert(index, buffer),
                        None => bindings.buffers.remove(&index),
                    };
                }
            }
            Change::Offset { index, offset } => {
                if let Some(bound) = bindings.buffers.get_mut(&index) {
                    bound.offset = offset;
                }
            }
            Change::Dispatch(threads) => {
                let run = world.stand_in_of(bindings.function.as_deref()?)?;
                let last = bindings.buffers.keys().next_back().copied();
                let bound = last.map_or(Vec::new(), |last| {
                    (0..=last)
                        .map(|index| {
                            bindings.buffers.get(&index).map(|b| Bound {
                                buffer: b.buffer.clone_ref(),
                                offset: b.offset,
                            })
                        })
                        .collect()
                });
                return Some(Pending {
                    run,
                    dispatch: Dispatch::new(threads, bound),
                });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::core::platform::command::{CommandBuffer, CommandQueue};
    use crate::core::platform::compute::{ComputeCmd, ComputeEncoder};
    use crate::core::platform::device::GpuDevice;
    use crate::core::platform::resource::Library;
    use crate::core::platform::types::{CommandBufferStatus, MtlSize, NsRange};
    use crate::core::platform::{Handle, ObjId, Platform};
    use crate::core::raise::OnFault;
    use crate::core::testkit::guest_ram::RawRegion;
    use crate::core::testkit::objects::{BufferModel, Model};
    use crate::core::testkit::{CompleteOn, FakePlatform};

    use super::Dispatch;

    type FakeBuffer = <FakePlatform as Platform>::Buffer;

    /// The memory the fake made for `buffer`.
    fn region(buffer: &FakeBuffer) -> Arc<RawRegion> {
        match &buffer.obj().state().model {
            Model::Buffer(BufferModel { mem: Some(mem), .. }) => Arc::clone(mem),
            _ => panic!("a buffer the fake made memory for"),
        }
    }

    /// The 16 words of `buffer`.
    fn words(buffer: &FakeBuffer) -> Vec<u32> {
        let region = region(buffer);
        (0..16)
            .map(|i| {
                let mut word = [0; 4];
                assert!(region.read(4 * i, &mut word));
                u32::from_le_bytes(word)
            })
            .collect()
    }

    /// Sets the 16 words of `buffer` to `value(i)`.
    fn fill(buffer: &FakeBuffer, value: impl Fn(u32) -> u32) {
        let region = region(buffer);
        for i in 0..16u32 {
            assert!(region.write(4 * u64::from(i), &value(i).to_le_bytes()));
        }
    }

    /// A compute pipeline of `name`, a function of a new library of `d`'s.
    fn pipeline_of(
        d: &<FakePlatform as Platform>::Device,
        name: &str,
    ) -> <FakePlatform as Platform>::ComputePipeline {
        let library = d
            .new_shader_library()
            .expect("no error")
            .expect("a library");
        let function = (library.new_function(OnFault::Return, name))
            .expect("no raise")
            .expect("a function");
        (d.new_compute_pipeline_state_for_function(Some(&function)))
            .expect("no error")
            .expect("a pipeline")
    }

    /// Commits on `q` a dispatch of `pipeline` over `source` from its byte `from`, and `out`:
    /// two threadgroups of three threads. Answers the command buffer's ID.
    fn commit(
        q: &<FakePlatform as Platform>::CommandQueue,
        pipeline: &<FakePlatform as Platform>::ComputePipeline,
        source: &FakeBuffer,
        from: u64,
        out: &FakeBuffer,
    ) -> ObjId {
        let cb = q
            .command_buffer(OnFault::Return)
            .expect("no raise")
            .expect("a buffer");
        let compute = cb
            .compute_encoder(OnFault::Return)
            .expect("no raise")
            .expect("an encoder");
        let commands = [
            ComputeCmd::SetComputePipelineState {
                state: Some(pipeline),
            },
            ComputeCmd::SetBuffers {
                buffers: &[Some(source), Some(out)],
                offsets: &[from, 0],
                range: NsRange {
                    location: 0,
                    length: 2,
                },
            },
            ComputeCmd::DispatchThreadgroups {
                threadgroups_per_grid: MtlSize::new(2, 1, 1),
                threads_per_threadgroup: MtlSize::new(3, 1, 1),
            },
            ComputeCmd::EndEncoding,
        ];
        for command in commands {
            let encoded = compute.encode(OnFault::Return, command).expect("no raise");
            assert!(encoded.recorded());
        }
        cb.commit(OnFault::Return).expect("no raise");
        cb.id()
    }

    /// The stand-in for "double": each thread doubles the source's word into the output's.
    fn double(d: &Dispatch) {
        let [threads, rows, _] = d.threads();
        assert_eq!(rows, 1);
        for i in 0..threads {
            d.store_u32(1, 4 * i, 2 * d.load_u32(0, 4 * i));
        }
    }

    /// A dispatch of a pipeline whose function a stand-in names runs the stand-in at its command
    /// buffer's completion and not before, over the buffers bound then at their offsets, a grid
    /// of threadgroups counted as their threads. A dispatch of another function writes nothing,
    /// and a command buffer that ends in an error runs none of its stand-ins.
    #[test]
    fn a_stand_in_writes_what_its_dispatch_would_at_its_command_buffers_completion() {
        let p = FakePlatform::new();
        p.world().stand_in("double", double);
        let d = p.device();
        let (doubles, other) = (pipeline_of(&d, "double"), pipeline_of(&d, "other"));
        let buffer = || {
            (d.new_buffer_of_length(OnFault::Return, 64, 0))
                .expect("no raise")
                .expect("a buffer")
        };
        let (source, out) = (buffer(), buffer());
        fill(&source, |i| i + 1);
        let q = d.new_command_queue().expect("a queue");
        let complete = |id, status| {
            assert!(p.world().complete(id, status, None, CompleteOn::Caller));
        };
        let id = commit(&q, &doubles, &source, 8, &out);
        assert_eq!(
            words(&out),
            [0; 16],
            "nothing written before the completion"
        );
        complete(id, CommandBufferStatus::COMPLETED);
        let mut doubled = vec![6, 8, 10, 12, 14, 16];
        doubled.resize(16, 0);
        assert_eq!(
            words(&out),
            doubled,
            "six threads, from the source's third word"
        );
        let id = commit(&q, &other, &source, 8, &out);
        complete(id, CommandBufferStatus::COMPLETED);
        assert_eq!(
            words(&out),
            doubled,
            "another function's dispatch writes nothing"
        );
        fill(&source, |_| 100);
        let id = commit(&q, &doubles, &source, 8, &out);
        complete(id, CommandBufferStatus::ERROR);
        assert_eq!(
            words(&out),
            doubled,
            "none run where the command buffer ends in an error"
        );
    }

    /// A command buffer reads completed only once its stand-ins have written: as one runs, the
    /// buffer is still among the world's committed ones, not yet completed.
    #[test]
    fn a_command_buffer_reads_completed_only_once_its_stand_ins_have_written() {
        let p = FakePlatform::new();
        let seen = Arc::new(crate::core::sync::Mutex::new(Vec::new()));
        let (world, saw) = (Arc::downgrade(p.world()), Arc::clone(&seen));
        p.world().stand_in("watch", move |_| {
            let world = world.upgrade().expect("the world");
            saw.lock().push(world.committed());
        });
        let d = p.device();
        let buffer = || {
            (d.new_buffer_of_length(OnFault::Return, 64, 0))
                .expect("no raise")
                .expect("a buffer")
        };
        let (source, out) = (buffer(), buffer());
        let q = d.new_command_queue().expect("a queue");
        let id = commit(&q, &pipeline_of(&d, "watch"), &source, 0, &out);
        assert!(
            p.world()
                .complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller)
        );
        assert_eq!(*seen.lock(), [vec![id]], "the buffer, not yet completed");
        assert!(p.world().committed().is_empty(), "completed once it ran");
    }

    /// Where the world gives dma-buf buffers memory, a dma-buf buffer's export maps the bytes the
    /// device's work reads, whatever the buffer's storage: words written through the exported
    /// descriptor, of a private buffer with no host contents, are what a stand-in's dispatch reads
    /// from it. The export names the whole of the buffer's memfd as its dedicated allocation.
    /// Where the world does not, as at first, a dma-buf buffer exports none.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_dma_buf_buffers_export_writes_the_bytes_its_dispatch_reads() {
        use std::os::unix::fs::FileExt as _;

        use crate::core::platform::resource::{Buffer as _, SurfaceHandle};

        const PRIVATE: u64 = 2 << 4;
        let p = FakePlatform::new();
        p.world().stand_in("double", double);
        p.world().give_dma_buf_memory(true);
        let d = p.device();
        let source = (d.new_exportable_buffer_of_length(
            OnFault::Return,
            64,
            PRIVATE,
            Some(0),
            SurfaceHandle::DmaBuf,
            false,
        ))
        .expect("no raise")
        .expect("a buffer");
        assert!(source.contents().is_null(), "a private buffer's contents");
        let exported = source.export_dma_buf().expect("an export");
        assert_eq!(
            (exported.offset, exported.length, exported.dedicated),
            (0, 64, true)
        );
        assert!(exported.allocation_size >= 64);
        let file = std::fs::File::from(exported.fd);
        let bytes: Vec<u8> = (1..=16u32).flat_map(u32::to_le_bytes).collect();
        file.write_all_at(&bytes, 0)
            .expect("a write through the export");
        source.external_write_done().expect("no acquire refused");
        let out = (d.new_buffer_of_length(OnFault::Return, 64, 0))
            .expect("no raise")
            .expect("a buffer");
        let q = d.new_command_queue().expect("a queue");
        let id = commit(&q, &pipeline_of(&d, "double"), &source, 0, &out);
        assert!(
            p.world()
                .complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller)
        );
        let mut doubled = vec![2, 4, 6, 8, 10, 12];
        doubled.resize(16, 0);
        assert_eq!(words(&out), doubled, "the words the export wrote, doubled");
        let made = (d.new_buffer_of_length(OnFault::Return, 64, PRIVATE))
            .expect("no raise")
            .expect("a buffer");
        assert!(
            made.export_dma_buf().is_err(),
            "another buffer exports none"
        );
        p.world().give_dma_buf_memory(false);
        let made = (d.new_exportable_buffer_of_length(
            OnFault::Return,
            64,
            PRIVATE,
            Some(0),
            SurfaceHandle::DmaBuf,
            false,
        ))
        .expect("no raise")
        .expect("a buffer");
        assert!(
            made.export_dma_buf().is_err(),
            "a dma-buf buffer exports none where the world gives them no memory"
        );
    }
}
