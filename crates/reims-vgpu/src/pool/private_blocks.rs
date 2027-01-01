//! The guest's contexts' Private blocks: each context (a process of the guest's) takes blocks of
//! GPU addresses for its Private objects and gives each back once it is done with it
//! (`PRIVATE_TAKE`, `PRIVATE_GIVE`, docs/graphics-kext/design.md, "Private blocks"). This is
//! their ledger: who holds which block, by its address.
//!
//! # A block
//!
//! On a source that gives Private blocks (metal2vulkan-runtime's device), a take is one block of
//! the source's ([`BlockSource::take_private_block`]): device memory no one maps, at the block's
//! own GPU address, the whole of it the context's (the take's length rounded up to rt's 64 KiB,
//! carved from one of its 16 MiB allocations where it fits, else the start of an allocation of its
//! own: [`super::BLOCK_LEN`]). The guest asks for blocks of [`UNIT_LEN`], rt's allocation unit,
//! each a range of an allocation rt's block maker may have made ahead of need; an object whose span
//! is longer takes a block of its own length, which rt allocates in the take ([`SPAN_CODE`]). On a
//! platform with no source (the testkit's), a block is a range of addresses the host picks
//! ([`HostAddresses::private`], `[2^44, 2^45)`) with no memory of its own, the take's length
//! rounded up to [`TAKE_ALIGN`]: the platform makes each object the guest places there as it makes
//! one at the guest's own picks, and pins it at its address. Nothing here zeroes anything: the
//! platform zeroes the range of each Private buffer and each heap as it makes it there.
//!
//! # What a block holds
//!
//! A take says what the guest will place in its block ([`BlockHolds`]): anything, or buffers alone,
//! whose block the source may give of memory no heap's texture can lie in
//! ([`BlockSource::take_private_block`]). The ledger keeps the word with the block, and a heap is
//! refused in a block of buffers ([`PrivateBlocks::buffers_alone`]).
//!
//! Few GPUs need the two kinds apart, and apart they cost memory: what a heap leaves free in its
//! block takes no buffer. So a source whose memory is the same for both says that it mixes
//! ([`BlockSource::mixes`]), the ledger then takes and keeps every block as one for anything,
//! whatever the take said, and the answer tells the guest ([`PrivateBlocks::mixes`],
//! `RGFX_PRIVATE_MIXES`), which lays both kinds in the same blocks from then on. A snapshot's
//! blocks keep the words they were saved with, on a source that says otherwise too: a block that
//! holds both goes on holding both, and one taken for buffers alone refuses heaps still. The host's
//! own picks, where there is no source, are kept apart.
//!
//! # A take
//!
//! A take is carried out where it waits for nothing ([`PrivateBlocks::take`]): a pick, where the
//! source gives no Private blocks, is answered at once on the thread that carries the take out,
//! the context's lane. A source's block may be an allocation of the driver's, which waits for the
//! memory and, on NVIDIA's driver, holds the device's other calls while it allocates (about
//! 0.08 ms a MiB of Private memory, metal2vulkan-runtime's `memory.rs`, `ALLOCATION_LEN`): on an
//! RTX 3090 a boot whose guest asked for blocks of 256 MiB took 7, 52.7 ms in all and 11.5 ms at
//! most, each on the control ring's lane, which held every context's next messages behind it
//! (**measured**). So a take of
//! the source's goes to its context's worker (`reims-vgpu.graphics-private-take`), which takes
//! the block and answers: only the guest thread whose create asked for the block waits for it, as
//! Metal's create of that length allocates in its call. A context's takes are answered in its own
//! order, one worker a context with a take in flight, so a take waits only behind its own
//! context's earlier ones, never behind another's. A worker goes after [`WORKER_IDLE`] with no
//! take. Its thread was born before the take, as a birth can wait for the disk
//! (`reims_vgpu_vulkan::core::work::standby`).
//!
//! A take ends only at its answer, its context's close, the device's reset or its release: there
//! is no timeout. A take whose context closed, or that the reset or the release ended, before its
//! answer is never answered, and the block its worker took goes back to the source.
//!
//! The counts line (docs/conventions.md) carries the takes by cause: those that
//! waited behind their context's earlier take ([`QUEUED_CODE`]), those taken from the source on
//! their worker ([`SOURCED_CODE`], and [`SOURCED_US_CODE`], the source's time for them, summed),
//! those of them longer than [`UNIT_LEN`] ([`SPAN_CODE`], and [`SPAN_US_CODE`], the source's
//! time for them, summed), those of them for buffers alone ([`BUFFERS_CODE`]), and the longest a
//! take held the thread that carried it out ([`LANE_US_MOST_CODE`]).
//!
//! # A give, a close and a reset
//!
//! A give ([`PrivateBlocks::give`]) marks the block going, where no object of the host's lies in
//! it: the device answers it once the context's committed command buffers have finished, and
//! frees it then ([`PrivateBlocks::free`]). A context's close hands back every block it holds the
//! same way ([`PrivateBlocks::context_closed`]), freed once its objects are let go of and its
//! command buffers have finished. The device's reset frees every block at once
//! ([`PrivateBlocks::reset`]), its objects already dropped. A block is freed only by the number it
//! was taken under, so a free that comes after a reset freed it frees nothing taken since.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::{Condvar, Mutex, MutexGuard};
use reims_vgpu_vulkan::answer::{Most, count_measure, count_measure_by};
use reims_vgpu_vulkan::exit_gate;

use super::addresses::HostAddresses;
use super::{BlockHolds, BlockId, BlockSource, Live, PoolNow, Threads};
use crate::refused::Refused;
use crate::snapshot_bytes::{Reader, Writer};

/// A block's length is a multiple of this: 64 KiB, the wire's `RGFX_PRIVATE_BLOCK_ALIGN`.
pub const TAKE_ALIGN: u64 = 64 << 10;

/// The longest take: 1 TiB, the wire's `RGFX_PRIVATE_TAKE_MAX`.
pub const TAKE_MAX: u64 = 1 << 40;

/// How long a context's take worker waits for its next take before it goes.
const WORKER_IDLE: Duration = Duration::from_secs(2);

/// The code of a take that waited behind its context's earlier take, counted once each.
pub const QUEUED_CODE: &str = "private-take-queued";

/// The code of a take its worker took from the source, counted once each.
pub const SOURCED_CODE: &str = "private-take-sourced";

/// The code whose count is the source's time for the takes of [`SOURCED_CODE`], in
/// microseconds, summed.
pub const SOURCED_US_CODE: &str = "private-take-sourced-us";

/// The length of the guest's Private blocks, `kPrivateBlockBytes` in its Metal bundle: 16 MiB,
/// metal2vulkan-runtime's allocation unit ([`metal2vulkan_runtime::MemoryClass::block_len`]), which
/// rt's block maker makes ahead of need while the class's free bytes are fewer than half of one. A
/// longer take is an object's own span, which rt makes an allocation for in the take.
pub const UNIT_LEN: u64 = metal2vulkan_runtime::MemoryClass::Private.block_len();

/// The code of a take longer than [`UNIT_LEN`] its worker took from the source, counted once
/// each, among [`SOURCED_CODE`]'s.
pub const SPAN_CODE: &str = "private-take-span";

/// The code whose count is the source's time for the takes of [`SPAN_CODE`], in microseconds,
/// summed.
pub const SPAN_US_CODE: &str = "private-take-span-us";

/// The code of a take for buffers alone ([`BlockHolds::Buffers`]) its worker took from the source,
/// counted once each, among [`SOURCED_CODE`]'s; none where the source mixes
/// ([`BlockSource::mixes`]).
pub const BUFFERS_CODE: &str = "private-take-buffers";

/// The code whose count is the longest a take held the thread that carried it out, in
/// microseconds ([`PrivateBlocks::take`]'s own time, its answer's post among it where it answers
/// at once).
pub const LANE_US_MOST_CODE: &str = "private-take-lane-us-most";

/// Why a take got no block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TakeError {
    /// A length of 0 or past [`TAKE_MAX`].
    Invalid,
    /// No block or address left for it.
    Refused,
}

/// A take's answer: the block's GPU address and length, or why it got none. Called once, with no
/// lock of the ledger's held: at once on the thread that carried the take out, or from its
/// context's worker; never for a take that ended unanswered (the module doc's "A take").
pub(crate) type TakeAnswer = Box<dyn FnOnce(Result<(u64, u64), TakeError>) + Send>;

/// What came of a give ([`PrivateBlocks::give`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrivateGive {
    /// The block is going, to be freed under this name.
    Given(HeldRef),
    /// The context holds no such block.
    NotFound,
    /// An object of the host's lies in it: it stays the context's.
    InUse,
}

/// A block as a give or a close names it until it is freed ([`PrivateBlocks::free`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeldRef {
    at: u64,
    serial: u64,
}

/// A Private block as a snapshot's header carries it. The bytes of one a source gave follow the
/// header ([`PrivateBlocks::write_bytes`]).
#[derive(Clone, Debug)]
pub(crate) struct PrivateBlockSnapshot {
    pub(crate) gpu_address: u64,
    pub(crate) context: u32,
    pub(crate) len: u64,
    pub(crate) serial: u64,
    pub(crate) holds: BlockHolds,
    pub(crate) capture: Option<super::BlockCapture>,
}

/// Complete snapshot of all contexts' Private blocks.
#[derive(Clone, Debug, Default)]
pub(crate) struct PrivateBlocksSnapshot {
    pub(crate) serial: u64,
    pub(crate) blocks: Vec<PrivateBlockSnapshot>,
}

/// A context's block.
#[derive(Debug)]
struct Held {
    context: u32,
    len: u64,
    serial: u64,
    /// What its take said the guest places in it.
    holds: BlockHolds,
    /// Given back or let go of at its context's close, freed once the device's answer is due.
    going: bool,
    /// The source's block it is, where the source gave one; `None` for the host's pick.
    block: Option<BlockId>,
}

/// A take waiting for its context's worker.
struct Job {
    /// Its context's takes' number when it was taken: the take is stale once they took another.
    life: u64,
    /// Its length, a multiple of [`TAKE_ALIGN`].
    len: u64,
    holds: BlockHolds,
    answer: TakeAnswer,
}

/// A context's takes.
struct Taker {
    /// Their number, which the context's close, the device's reset and its release change.
    life: u64,
    /// Its takes not yet taken up by its worker, in order.
    jobs: VecDeque<Job>,
    /// Whether its worker runs.
    working: bool,
    /// Whether its worker is carrying a take out.
    busy: bool,
}

/// What the ledger's lock holds.
struct State {
    /// The addresses picked for blocks where the source gives none.
    addresses: HostAddresses,
    /// The blocks held, by address.
    held: BTreeMap<u64, Held>,
    /// The number the next block, or the next life of a context's takes, is taken under.
    serial: u64,
    /// The contexts with a take in flight, by context.
    takers: HashMap<u32, Taker>,
    /// The device's release came ([`PrivateBlocks::close`]): no take is carried out from now on.
    closed: bool,
}

/// What the ledger's handles share.
struct Inner {
    /// The source of Private blocks, where it gives them.
    source: Option<Arc<dyn BlockSource>>,
    /// The platform's monotonic clock, which times the takes.
    now: PoolNow,
    state: Mutex<State>,
    /// Told when a take is handed to a worker, and when the takes end.
    changed: Condvar,
    /// The take workers' threads.
    threads: Arc<Threads>,
}

/// What a take worker's thread holds: the ledger, then its count, which a struct's fields' order
/// drops in that order, at the worker's return or unwind.
struct WorkerHold {
    inner: Arc<Inner>,
    _live: Live,
}

impl WorkerHold {
    /// Runs context `context`'s worker ([`Inner::work`]), then lets go of the ledger, then of
    /// the worker's count.
    fn run(self, context: u32) {
        self.inner.work(context);
    }
}

/// The blocks a free took out of the ledger for the source ([`PrivateBlocks::free`]), which go
/// back to it as this drops, in the order the free named them: a caller times the source's
/// releases apart from the ledger's free by where it drops this.
pub(crate) struct Releasing {
    inner: Arc<Inner>,
    blocks: Vec<BlockId>,
    /// Their lengths' sum, as their contexts held them.
    bytes: u64,
}

impl Releasing {
    /// How many blocks go back to the source.
    pub(crate) fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Their bytes, as their contexts held them.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Releasing {
    /// Gives the blocks back to the source, with no lock of the ledger's held.
    fn drop(&mut self) {
        self.inner.release(std::mem::take(&mut self.blocks));
    }
}

/// The contexts' Private blocks ([module doc](self)): a handle, which clones share.
#[derive(Clone)]
pub(crate) struct PrivateBlocks {
    inner: Arc<Inner>,
}

impl PrivateBlocks {
    /// A ledger with no block held, whose blocks are `source`'s, or the host's picks where it
    /// has none, its takes timed on `now`.
    pub(crate) fn new(source: Option<Arc<dyn BlockSource>>, now: PoolNow) -> PrivateBlocks {
        PrivateBlocks {
            inner: Arc::new(Inner {
                source,
                now,
                state: Mutex::new(State {
                    addresses: HostAddresses::private(),
                    held: BTreeMap::new(),
                    serial: 0,
                    takers: HashMap::new(),
                    closed: false,
                }),
                changed: Condvar::new(),
                threads: Arc::default(),
            }),
        }
    }

    /// Context `context`'s new block of at least `length` bytes (the module doc's "A take"), for
    /// what it `holds`, given to `answer`: its GPU address and its length, a multiple of
    /// [`TAKE_ALIGN`]: `length` rounded up to it, or the source's block's whole length rounded down
    /// to it. Answered at once for a length of 0 or past [`TAKE_MAX`] ([`TakeError::Invalid`]) and
    /// for the host's pick; else on the context's worker, after its earlier takes. A take of a
    /// valid length after the device's release is never answered.
    pub(crate) fn take(&self, context: u32, length: u64, holds: BlockHolds, answer: TakeAnswer) {
        let started = (self.inner.now)();
        self.carry_out(context, length, holds, answer);
        let took = (self.inner.now)().saturating_duration_since(started);
        lane_time(took);
    }

    /// [`Self::take`]'s work, untimed.
    fn carry_out(&self, context: u32, length: u64, holds: BlockHolds, answer: TakeAnswer) {
        let Some(len) = length
            .checked_next_multiple_of(TAKE_ALIGN)
            .filter(|_| length != 0 && length <= TAKE_MAX)
        else {
            answer(Err(TakeError::Invalid));
            return;
        };
        let holds = match self.mixes() {
            true => BlockHolds::Anything,
            false => holds,
        };
        let mut st = self.inner.state.lock();
        if st.closed {
            return;
        }
        if self.inner.source.is_none() {
            let picked = (st.addresses.pick(len))
                .map(|at| {
                    st.hold(at, context, len, holds, None);
                    (at, len)
                })
                .ok_or(TakeError::Refused);
            drop(st);
            answer(picked);
            return;
        }
        let life = st.next_serial();
        let taker = st.takers.entry(context).or_insert(Taker {
            life,
            jobs: VecDeque::new(),
            working: false,
            busy: false,
        });
        if taker.busy || !taker.jobs.is_empty() {
            count_measure(QUEUED_CODE);
        }
        taker.jobs.push_back(Job {
            life: taker.life,
            len,
            holds,
            answer,
        });
        if taker.working {
            drop(st);
            self.inner.changed.notify_all();
            return;
        }
        taker.working = true;
        // Counted under the lock, so that a release after the unlock waits for the thread.
        let hold = WorkerHold {
            inner: Arc::clone(&self.inner),
            _live: Live::new(&self.inner.threads),
        };
        drop(st);
        let spawned =
            crate::singleton::start_waited("reims-vgpu.graphics-private-take", move || {
                hold.run(context);
            });
        if spawned.is_err() {
            // The hold went with the thread's closure.
            log::warn!("private blocks: no thread for context {context}'s takes: they are refused");
            let mut st = self.inner.state.lock();
            let jobs = match st.takers.remove(&context) {
                Some(taker) => taker.jobs,
                None => VecDeque::new(),
            };
            drop(st);
            self.inner.changed.notify_all();
            for job in jobs {
                (job.answer)(Err(TakeError::Refused));
            }
        }
    }

    /// Context `context` gives back its block of `length` bytes at `gpu_address`: not found
    /// where it holds none there of that length, or holds it going already; in use where
    /// `in_use(gpu_address, length)` finds an object of the host's in it, and the block stays the
    /// context's; else going, to be freed under the name returned.
    pub(crate) fn give(
        &self,
        context: u32,
        gpu_address: u64,
        length: u64,
        in_use: impl FnOnce(u64, u64) -> bool,
    ) -> PrivateGive {
        let mut state = self.inner.state.lock();
        let Some(held) = state.held.get_mut(&gpu_address) else {
            return PrivateGive::NotFound;
        };
        if held.context != context || held.len != length || held.going {
            return PrivateGive::NotFound;
        }
        if in_use(gpu_address, length) {
            return PrivateGive::InUse;
        }
        held.going = true;
        PrivateGive::Given(HeldRef {
            at: gpu_address,
            serial: held.serial,
        })
    }

    /// The number of the source's block that context `context` holds, going or not, and that the
    /// `length` bytes at GPU address `at` lie in (a pin of the context's there is a range of it);
    /// `None` where it holds none that does (another context's, or a range of no block), or where
    /// the block is the host's pick, which has no number (a ledger with no source). With `None`
    /// for the context, a block any context holds.
    pub(crate) fn block_of(&self, context: Option<u32>, at: u64, length: u64) -> Option<BlockId> {
        let state = self.inner.state.lock();
        let (&start, held) = state.held.range(..=at).next_back()?;
        let inside = at
            .checked_sub(start)
            .and_then(|offset| offset.checked_add(length))
            .is_some_and(|end| end <= held.len);
        let holder = context.is_none_or(|context| held.context == context);
        held.block.filter(|_| inside && holder)
    }

    /// Whether every block this ledger takes holds anything, whatever its take said (the module
    /// doc's "What a block holds"): what each take's answer tells the guest.
    pub(crate) fn mixes(&self) -> bool {
        self.inner
            .source
            .as_ref()
            .is_some_and(|source| source.mixes())
    }

    /// Whether any of the `length` bytes at GPU address `at` lie in a block for buffers alone that
    /// context `context` holds, going or not, or that any context does where it is `None`.
    pub(crate) fn buffers_alone(&self, context: Option<u32>, at: u64, length: u64) -> bool {
        let end = at.saturating_add(length);
        let state = self.inner.state.lock();
        // The blocks share no byte, so in address order their ends rise too.
        (state.held.range(..end).rev())
            .take_while(|&(&start, held)| start.saturating_add(held.len) > at)
            .any(|(_, held)| {
                held.holds == BlockHolds::Buffers
                    && context.is_none_or(|context| held.context == context)
            })
    }

    /// Context `context` closed: its takes not yet answered end unanswered, and every block it
    /// holds is going from now on, to be freed once its objects are let go of and its command
    /// buffers have finished ([`Self::free`]).
    pub(crate) fn context_closed(&self, context: u32) -> Vec<HeldRef> {
        let mut state = self.inner.state.lock();
        let ended = state.end_takes(Some(context));
        let gone = (state.held.iter_mut())
            .filter(|(_, held)| held.context == context && !held.going)
            .map(|(&at, held)| {
                held.going = true;
                HeldRef {
                    at,
                    serial: held.serial,
                }
            })
            .collect();
        drop(state);
        self.inner.changed.notify_all();
        drop(ended);
        gone
    }

    /// Frees `blocks`: each that is still held under its name goes back to the source as the
    /// [`Releasing`] returned drops, at the end of the caller's statement where it keeps none, or
    /// its address to the picks now.
    pub(crate) fn free(&self, blocks: &[HeldRef]) -> Releasing {
        let mut released = Vec::new();
        let mut bytes = 0u64;
        {
            let mut state = self.inner.state.lock();
            for name in blocks {
                if state
                    .held
                    .get(&name.at)
                    .is_none_or(|held| held.serial != name.serial)
                {
                    continue;
                }
                let held = state.held.remove(&name.at);
                match held.and_then(|held| held.block.map(|block| (block, held.len))) {
                    Some((block, len)) => {
                        released.push(block);
                        bytes = bytes.saturating_add(len);
                    }
                    None => state.addresses.free(name.at),
                }
            }
        }
        Releasing {
            inner: Arc::clone(&self.inner),
            blocks: released,
            bytes,
        }
    }

    /// The capture of the held block at `gpu_address`, `block` the source's block it is, which a
    /// load takes it again at that address by; `None` on a ledger with no source, whose block is
    /// addresses alone, which a load keeps. A source's block is device memory at its own GPU
    /// address, which the guest's objects in it hold, and a load that took another block would
    /// hand them different addresses: refused, with an error line, where the source gives no
    /// capture, or the block is none of the source's.
    fn block_capture(
        &self,
        gpu_address: u64,
        block: Option<BlockId>,
    ) -> Result<Option<super::BlockCapture>, Refused> {
        let Some(source) = &self.inner.source else {
            return Ok(None);
        };
        match block.and_then(|block| source.capture_block(block)) {
            Some(capture) => Ok(Some(capture)),
            None => {
                let why = format!(
                    "the Private block at GPU address {gpu_address:#x} has no capture, so no load \
                     could take it again at that address"
                );
                Err(Refused::save(super::Error::HostResources, why))
            }
        }
    }

    /// Whether the held blocks as they are now pass a snapshot's refusal of a block with no
    /// capture ([`Self::export_snapshot`]): refused, with its error line, at the first. Waits for
    /// the ledger's state lock alone.
    pub(crate) fn snapshot_check(&self) -> Result<(), Refused> {
        let st = self.inner.state.lock();
        for (&gpu_address, held) in &st.held {
            if !held.going {
                self.block_capture(gpu_address, held.block)?;
            }
        }
        Ok(())
    }

    /// Waits until in-flight private take workers are idle, then
    /// exports all held Private blocks; [`Self::write_bytes`] writes their bytes.
    pub(crate) fn export_snapshot(&self) -> Result<PrivateBlocksSnapshot, Refused> {
        let deadline = (self.inner.now)().saturating_add(Duration::from_secs(5));
        loop {
            let busy = {
                let st = self.inner.state.lock();
                st.takers.values().any(|t| t.busy || !t.jobs.is_empty())
            };
            if !busy {
                break;
            }
            if (self.inner.now)() >= deadline {
                return Err(Refused::save(
                    super::Error::HostResources,
                    "the contexts' takes of Private blocks were still busy after 5 s".to_owned(),
                ));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let (entries, serial) = {
            let st = self.inner.state.lock();
            let entries: Vec<(PrivateBlockSnapshot, Option<BlockId>)> = (st.held.iter())
                .filter(|(_, held)| !held.going)
                .map(|(&gpu_address, held)| {
                    let block = PrivateBlockSnapshot {
                        gpu_address,
                        context: held.context,
                        len: held.len,
                        serial: held.serial,
                        holds: held.holds,
                        capture: None,
                    };
                    (block, held.block)
                })
                .collect();
            (entries, st.serial)
        };
        // Every block's capture is read first, and where one has none the save is refused
        // before any block is read back.
        let mut blocks = Vec::with_capacity(entries.len());
        for (mut block, id) in entries {
            block.capture = self.block_capture(block.gpu_address, id)?;
            blocks.push(block);
        }
        Ok(PrivateBlocksSnapshot { serial, blocks })
    }

    /// The source's identity ([`BlockSource::replay_identity`]) for a snapshot of its blocks and of
    /// the pool's: empty on a ledger with no source, whose blocks are addresses alone. Refused as
    /// `refuse` says, a save's or a load's, where the source takes no block again: a load could
    /// not give the guest its GPU memory at the addresses it holds.
    pub(crate) fn replay_identity(
        &self,
        refuse: fn(super::Error, String) -> Refused,
    ) -> Result<super::ReplayIdentity, Refused> {
        match &self.inner.source {
            None => Ok(super::ReplayIdentity::default()),
            Some(source) => {
                (source.replay_identity()).map_err(|why| refuse(super::Error::HostResources, why))
            }
        }
    }

    /// The GPU range of each block a context holds: its first address and its length.
    pub(crate) fn gpu_ranges(&self) -> Vec<(u64, u64)> {
        let st = self.inner.state.lock();
        (st.held.iter())
            .filter(|(_, held)| !held.going)
            .map(|(&at, held)| (at, held.len))
            .collect()
    }

    /// Whether its source takes a block again at its address in another process
    /// ([`BlockSource::replay_identity`]); not where it has none.
    ///
    /// [`BlockSource::replay_identity`]: super::BlockSource::replay_identity
    pub(crate) fn replays(&self) -> bool {
        (self.inner.source.as_ref()).is_some_and(|source| source.replay_identity().is_ok())
    }

    /// The blocks of its source's for the objects the guest picks no place for
    /// ([`super::object_blocks`]); `None` where it has no source.
    pub(crate) fn object_blocks(&self) -> Option<super::object_blocks::ObjectBlocks> {
        let source = self.inner.source.clone()?;
        Some(super::object_blocks::ObjectBlocks::new(source))
    }

    /// Whether a context holds a block.
    pub(crate) fn holds_blocks(&self) -> bool {
        !self.inner.state.lock().held.is_empty()
    }

    /// Restores Private blocks at their exact Vulkan BDAs; [`Self::read_bytes`] gives them their
    /// bytes. `identity` is the saving source's ([`super::ReplayIdentity::bytes`]).
    pub(crate) fn import_snapshot(
        &self,
        snap: &PrivateBlocksSnapshot,
        identity: &[u8],
    ) -> Result<(), Refused> {
        // On a source that gives blocks, a block with no capture would come back at another GPU
        // address than the one the guest's objects hold: refused before any block is taken.
        if self.inner.source.is_some()
            && let Some(b) = snap.blocks.iter().find(|b| b.capture.is_none())
        {
            return Err(Refused::load(
                super::Error::InvalidArgument,
                format!(
                    "the Private block at GPU address {:#x} has no capture, so it cannot be \
                     taken again at that address",
                    b.gpu_address
                ),
            ));
        }
        let mut taken =
            (self.inner.source.clone()).map(|source| super::Replayed::new(source, identity));
        let mut restored = Vec::with_capacity(snap.blocks.len());
        for b in &snap.blocks {
            let block_id = match &mut taken {
                Some(taken) => {
                    let cap = b.capture.ok_or(super::Error::InvalidArgument)?;
                    Some(taken.take(cap)?.id)
                }
                None => None,
            };
            restored.push((b, block_id));
        }
        if let Some(taken) = taken {
            taken.keep();
        }
        let mut st = self.inner.state.lock();
        st.serial = st.serial.max(snap.serial);
        st.held.clear();
        for (b, block_id) in restored {
            st.held.insert(
                b.gpu_address,
                Held {
                    context: b.context,
                    len: b.len,
                    serial: b.serial,
                    holds: b.holds,
                    going: false,
                    block: block_id,
                },
            );
        }
        Ok(())
    }

    /// The source's blocks of `snap`, in its order: none on a ledger with no source, whose blocks
    /// have no bytes. Refused where one is not held.
    fn blocks_of(&self, snap: &PrivateBlocksSnapshot) -> Result<Vec<BlockId>, Refused> {
        if self.inner.source.is_none() {
            return Ok(Vec::new());
        }
        let st = self.inner.state.lock();
        (snap.blocks.iter())
            .map(|b| {
                let held = st.held.get(&b.gpu_address).filter(|held| held.len == b.len);
                let block = held.and_then(|held| held.block);
                block.ok_or_else(|| Refused::from(super::Error::HostResources))
            })
            .collect()
    }

    /// Writes the bytes of `snap`'s blocks ([`Self::export_snapshot`]), in its order, holding no
    /// lock of the ledger's over a write. The guest and the GPU write none of them meanwhile.
    pub(crate) fn write_bytes(
        &self,
        snap: &PrivateBlocksSnapshot,
        to: &mut Writer<'_>,
    ) -> Result<(), Refused> {
        for block in self.blocks_of(snap)? {
            if let Some(source) = &self.inner.source {
                source.read_private_block(block, &mut |bytes| to.memory(bytes))?;
            }
        }
        Ok(())
    }

    /// Reads the bytes [`Self::write_bytes`] wrote into `snap`'s blocks
    /// ([`Self::import_snapshot`]): after the load's object replay, whose new buffers may zero
    /// theirs.
    pub(crate) fn read_bytes(
        &self,
        snap: &PrivateBlocksSnapshot,
        from: &mut Reader<'_>,
    ) -> Result<(), Refused> {
        for block in self.blocks_of(snap)? {
            if let Some(source) = &self.inner.source {
                source.write_private_block(block, &mut |bytes| from.memory(bytes))?;
            }
        }
        Ok(())
    }

    /// The device's reset: every take not yet answered ends unanswered, and every block is freed
    /// at once, its objects already dropped.
    pub(crate) fn reset(&self) {
        let (released, ended) = {
            let mut state = self.inner.state.lock();
            let ended = state.end_takes(None);
            let held = std::mem::take(&mut state.held);
            let mut released = Vec::new();
            for (at, held) in held {
                match held.block {
                    Some(block) => released.push(block),
                    None => state.addresses.free(at),
                }
            }
            (released, ended)
        };
        self.inner.changed.notify_all();
        drop(ended);
        self.inner.release(released);
    }

    /// The device's release: every take not yet answered ends unanswered, and none is carried
    /// out from now on. Waits for the take workers to go, each giving back the block it was
    /// taking, so that none calls the source past the release: at most one source's take each.
    /// Each worker's thread has let go of the ledger once this returns, so the source is
    /// dropped where the ledger's last handle goes, never on a worker's thread ([`Threads`]).
    /// The blocks the contexts hold stay held, and go back with the source.
    pub(crate) fn close(&self) {
        let ended = {
            let mut state = self.inner.state.lock();
            state.closed = true;
            state.end_takes(None)
        };
        self.inner.changed.notify_all();
        drop(ended);
        let threads = &self.inner.threads;
        let mut live = threads.live.lock();
        while *live > 0 {
            threads.gone.wait(&mut live);
        }
    }

    /// The blocks held, by address: their contexts, lengths and whether each is going (for the
    /// tests).
    #[cfg(test)]
    pub(crate) fn held(&self) -> Vec<(u64, u32, u64, bool)> {
        let state = self.inner.state.lock();
        (state.held.iter())
            .map(|(&at, held)| (at, held.context, held.len, held.going))
            .collect()
    }

    /// The take workers' threads that hold the ledger (for the tests).
    #[cfg(test)]
    pub(crate) fn workers(&self) -> usize {
        *self.inner.threads.live.lock()
    }
}

impl State {
    /// A new number, for a block or a life of a context's takes.
    fn next_serial(&mut self) -> u64 {
        self.serial = self.serial.wrapping_add(1);
        self.serial
    }

    /// Context `context` holds the block of `len` bytes at `at`, taken for what it `holds`, the
    /// source's `block` or the host's pick.
    fn hold(&mut self, at: u64, context: u32, len: u64, holds: BlockHolds, block: Option<BlockId>) {
        let serial = self.next_serial();
        self.held.insert(
            at,
            Held {
                context,
                len,
                serial,
                holds,
                going: false,
                block,
            },
        );
    }

    /// Whether the takes of `context` numbered `life` still stand: neither its close nor the
    /// device's reset or release came since.
    fn stands(&self, context: u32, life: u64) -> bool {
        !self.closed && self.takers.get(&context).is_some_and(|t| t.life == life)
    }

    /// Ends the takes of `context`, or of every context, not yet answered: their contexts' takes
    /// take a new number, so the take a worker carries out is stale, and those waiting for the
    /// worker are dropped here. Their answers are returned, to drop with no lock held.
    fn end_takes(&mut self, context: Option<u32>) -> Vec<TakeAnswer> {
        let contexts: Vec<u32> = match context {
            Some(context) => vec![context],
            None => self.takers.keys().copied().collect(),
        };
        let mut ended = Vec::new();
        for context in contexts {
            let life = self.next_serial();
            let Some(taker) = self.takers.get_mut(&context) else {
                continue;
            };
            taker.life = life;
            let jobs = std::mem::take(&mut taker.jobs);
            if !taker.working {
                self.takers.remove(&context);
            }
            ended.extend(jobs.into_iter().map(|job| job.answer));
        }
        ended
    }
}

impl Inner {
    /// Gives `blocks` back to the source, with no lock of the ledger's held.
    fn release(&self, blocks: Vec<BlockId>) {
        if let Some(source) = &self.source {
            for block in blocks {
                // The ledger gives each block back once, as it took it.
                let _ = source.release_block(block);
            }
        }
    }

    /// Context `context`'s take worker: takes up its takes in order, takes each one's block from
    /// the source and answers, until its takes stay none for [`WORKER_IDLE`] or the device's
    /// release comes.
    fn work(&self, context: u32) {
        let mut st = self.state.lock();
        let mut idle_since = (self.now)();
        loop {
            if st.closed {
                break;
            }
            let job = st.takers.get_mut(&context).and_then(|t| t.jobs.pop_front());
            let Some(job) = job else {
                let idle = (self.now)().saturating_duration_since(idle_since);
                match WORKER_IDLE.checked_sub(idle).filter(|left| !left.is_zero()) {
                    Some(left) => {
                        let _ = self.changed.wait_for(&mut st, left);
                        continue;
                    }
                    None => break,
                }
            };
            if let Some(taker) = st.takers.get_mut(&context) {
                taker.busy = true;
            }
            let (taken, took) =
                MutexGuard::unlocked(&mut st, || self.take_block(job.len, job.holds));
            if let Some(taker) = st.takers.get_mut(&context) {
                taker.busy = false;
            }
            let stands = st.stands(context, job.life);
            let answer = match taken {
                Ok((block, at, whole)) if stands => {
                    st.hold(at, context, whole, job.holds, Some(block));
                    Some(Ok((at, whole)))
                }
                Ok((block, ..)) => {
                    MutexGuard::unlocked(&mut st, || self.release(vec![block]));
                    None
                }
                Err(error) => stands.then_some(Err(error)),
            };
            match answer {
                Some(answer) => MutexGuard::unlocked(&mut st, || {
                    // Counted before the answer, so whoever has the answer reads the count.
                    if answer.is_ok() {
                        sourced(context, job.len, job.holds, took);
                    }
                    (job.answer)(answer);
                }),
                None => MutexGuard::unlocked(&mut st, || drop(job.answer)),
            }
            idle_since = (self.now)();
        }
        // Gone: a take handed to it after this starts another.
        let closed = st.closed;
        if let Some(taker) = st.takers.get_mut(&context) {
            taker.working = false;
            if closed {
                taker.jobs.clear();
            }
            if taker.jobs.is_empty() {
                st.takers.remove(&context);
            }
        }
    }

    /// The source's block of at least `len` bytes, for what it `holds`, as a step of the library's
    /// (it may call the driver), and how long the source took: its number, GPU address and whole
    /// length rounded down to [`TAKE_ALIGN`]. Refused where the source refuses, or gives a block no
    /// take could hold, which goes back.
    fn take_block(
        &self,
        len: u64,
        holds: BlockHolds,
    ) -> (Result<(BlockId, u64, u64), TakeError>, Duration) {
        let Some(_step) = exit_gate::step() else {
            // The process is exiting: the worker parks for good, its hold kept, gone for the
            // release's wait.
            self.threads.go();
            exit_gate::stay()
        };
        let Some(source) = &self.source else {
            return (Err(TakeError::Refused), Duration::ZERO);
        };
        let started = (self.now)();
        let taken = source.take_private_block(len, holds);
        let took = (self.now)().saturating_duration_since(started);
        let block = match taken {
            Ok(info) if info.gpu_address == 0 || info.len < len => {
                let _ = source.release_block(info.id);
                Err(TakeError::Refused)
            }
            Ok(info) => {
                // `len` is a multiple of TAKE_ALIGN no longer than the block's length.
                let whole = (info.len.checked_rem(TAKE_ALIGN))
                    .and_then(|rest| info.len.checked_sub(rest))
                    .unwrap_or(len);
                Ok((info.id, info.gpu_address, whole))
            }
            Err(_) => Err(TakeError::Refused),
        };
        (block, took)
    }
}

/// Counts a take of `len` bytes for `context` its worker took from the source in `took`, as one
/// for buffers alone where that is what it `holds`, and as a span where it is longer than
/// [`UNIT_LEN`], with the first such take's line of each kind in
/// every boot's log.
fn sourced(context: u32, len: u64, holds: BlockHolds, took: Duration) {
    if holds == BlockHolds::Buffers {
        count_measure(BUFFERS_CODE);
    }
    count_measure(SOURCED_CODE);
    count_measure_by(SOURCED_US_CODE, micros(took));
    log::info!(
        kind:% = SOURCED_CODE;
        "private blocks: context {context}'s take of {} MiB took {:.1} ms from the source, on \
         its worker",
        len >> 20,
        took.as_secs_f64() * 1000.0
    );
    if len > UNIT_LEN {
        count_measure(SPAN_CODE);
        count_measure_by(SPAN_US_CODE, micros(took));
        log::info!(
            kind:% = SPAN_CODE;
            "private blocks: context {context}'s span take of {} KiB, longer than the {} MiB \
             unit, took {:.1} ms from the source, on its worker",
            len >> 10,
            UNIT_LEN >> 20,
            took.as_secs_f64() * 1000.0
        );
    }
}

/// The longest a take held the thread that carried it out, in microseconds.
static LANE_US_MOST: Most = Most::new(LANE_US_MOST_CODE);

/// Counts a take that held the thread that carried it out for `took`, where it is the longest
/// yet.
fn lane_time(took: Duration) {
    LANE_US_MOST.told(micros(took).max(1));
}

/// `d` in whole microseconds, saturated.
fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

#[cfg(test)]
// Test scaffolding: real time bounds the waits and runs the workers' idle time, but for the tests
// that count the workers within it or the takes' times, which run on a clock that stands
// (the pool tests' `Hand`); helper threads stand in for the device's.
#[allow(clippy::disallowed_methods)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{Receiver, RecvTimeoutError};
    use std::time::Instant;

    use super::super::addresses::{PRIVATE_BASE, PRIVATE_END};
    use super::super::tests::Hand;
    use super::super::{BlockError, BlockInfo, MemoryClass, MonoTime};
    use super::*;
    use crate::platform::counted;
    use crate::refused::kind;

    /// The length of the takes a [`Source`] holds while its gate is shut: 16 MiB.
    const GATED: u64 = 16 << 20;

    /// The identity the tests' loads give, which a [`Source`] expects.
    const IDENTITY: &[u8] = b"the test source";

    /// The worker's thread's name.
    const WORKER: &str = "reims-vgpu.graphics-private-take";

    /// A source of Private blocks at addresses from 2^40, a block of `len` bytes rounded up to
    /// 1 MiB, plus 1 KiB, at the next multiple of 1 GiB, which records what it hands out and is
    /// given back; a take of [`GATED`] bytes waits while its gate is shut.
    #[derive(Default)]
    struct Source {
        next: std::sync::atomic::AtomicU64,
        out: Mutex<Vec<BlockId>>,
        back: Mutex<Vec<BlockId>>,
        /// What each block handed out was taken for.
        holds: Mutex<Vec<BlockHolds>>,
        refuse: std::sync::atomic::AtomicBool,
        gate: Mutex<Gate>,
        changed: Condvar,
        /// How many more blocks it takes again at their addresses before it refuses.
        replays: Mutex<usize>,
        /// What [`BlockSource::mixes`] answers.
        mixes: std::sync::atomic::AtomicBool,
    }

    /// A [`Source`]'s gate: whether it is shut, and how many takes wait at it.
    #[derive(Default)]
    struct Gate {
        shut: bool,
        waiting: usize,
    }

    impl Source {
        fn shut() -> Arc<Source> {
            let source = Arc::new(Source::default());
            source.gate.lock().shut = true;
            source
        }

        fn open(&self) {
            self.gate.lock().shut = false;
            self.changed.notify_all();
        }

        /// Once `n` takes wait at the gate, or the test fails after 10 s.
        fn wait_waiting(&self, n: usize) {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut gate = self.gate.lock();
            while gate.waiting < n {
                assert!(!self.changed.wait_until(&mut gate, deadline).timed_out());
            }
        }

        /// Once `n` blocks are back, or the test fails after 10 s.
        fn wait_back(&self, n: usize) -> Vec<BlockId> {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                let back = self.back.lock().clone();
                if back.len() >= n {
                    return back;
                }
                assert!(Instant::now() < deadline, "{back:?} back, not {n}");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    impl BlockSource for Source {
        fn mixes(&self) -> bool {
            self.mixes.load(std::sync::atomic::Ordering::Relaxed)
        }

        fn take_block(&self, class: MemoryClass, len: u64) -> Result<BlockInfo, BlockError> {
            assert_eq!(class, MemoryClass::Private);
            if len == GATED {
                let mut gate = self.gate.lock();
                gate.waiting += 1;
                self.changed.notify_all();
                while gate.shut {
                    self.changed.wait(&mut gate);
                }
                gate.waiting -= 1;
            }
            if self.refuse.load(Ordering::Relaxed) {
                return Err(BlockError::OutOfMemory);
            }
            let n = self.next.fetch_add(1, Ordering::Relaxed) + 1;
            let id = BlockId(n);
            self.out.lock().push(id);
            Ok(BlockInfo {
                id,
                class,
                len: len.next_multiple_of(1 << 20) + 0x400,
                gpu_address: (1 << 40) + n * (1 << 30),
                contents: None,
            })
        }
        fn take_private_block(&self, len: u64, holds: BlockHolds) -> Result<BlockInfo, BlockError> {
            let block = self.take_block(MemoryClass::Private, len)?;
            self.holds.lock().push(holds);
            Ok(block)
        }
        fn release_block(&self, block: BlockId) -> Result<(), BlockError> {
            self.back.lock().push(block);
            Ok(())
        }
        fn take_block_replayed(
            &self,
            cap: super::super::BlockCapture,
            identity: &[u8],
        ) -> Result<BlockInfo, BlockError> {
            assert_eq!(identity, IDENTITY);
            let mut left = self.replays.lock();
            *left = left.checked_sub(1).ok_or(BlockError::OutOfMemory)?;
            let mut block = self.take_block(cap.class, cap.len)?;
            block.gpu_address = cap.gpu_address;
            Ok(block)
        }
    }

    /// A load whose second block is not taken again gives the first one back and holds none; with
    /// both taken, it holds both.
    #[test]
    fn a_snapshot_load_that_fails_part_way_gives_its_blocks_back() {
        let block = |n: u64| PrivateBlockSnapshot {
            gpu_address: (1 << 40) + (n << 30),
            context: 3,
            len: 0x10_0000,
            serial: n,
            holds: BlockHolds::Anything,
            capture: Some(super::super::BlockCapture {
                class: MemoryClass::Private,
                alloc_len: 0x10_0000,
                offset: 0,
                len: 0x10_0000,
                gpu_address: (1 << 40) + (n << 30),
                opaque_buffer_address: 0,
                opaque_memory_address: 0,
                imported: false,
                buffers_only: false,
                host_mapped: false,
            }),
        };
        let snap = PrivateBlocksSnapshot {
            serial: 2,
            blocks: vec![block(1), block(2)],
        };
        let source = Arc::new(Source::default());
        *source.replays.lock() = 1;
        let blocks = ledger(Some(Arc::clone(&source)));
        assert_eq!(
            kind(blocks.import_snapshot(&snap, IDENTITY)),
            Err(super::super::Error::HostResources)
        );
        assert_eq!(source.out.lock().len(), 1);
        assert_eq!(*source.back.lock(), *source.out.lock());
        assert!(!blocks.holds_blocks());

        *source.replays.lock() = 2;
        assert_eq!(blocks.import_snapshot(&snap, IDENTITY), Ok(()));
        assert_eq!(source.back.lock().len(), 1);
        assert_eq!(blocks.held().len(), 2);
        assert!(blocks.holds_blocks());
    }

    /// The tests' monotonic clock: nanoseconds since its first reading.
    fn now() -> PoolNow {
        static START: LazyLock<Instant> = LazyLock::new(Instant::now);
        Box::new(|| MonoTime::from_nanos(u64::try_from(START.elapsed().as_nanos()).unwrap()))
    }

    fn ledger(source: Option<Arc<Source>>) -> PrivateBlocks {
        ledger_at(source, now())
    }

    /// [`ledger`], on `clock`.
    fn ledger_at(source: Option<Arc<Source>>, clock: PoolNow) -> PrivateBlocks {
        PrivateBlocks::new(source.map(|s| s as Arc<dyn BlockSource>), clock)
    }

    /// A take's answer and the name of the thread that gave it.
    type Got = Receiver<(Result<(u64, u64), TakeError>, Option<String>)>;

    /// Context `context`'s take of `length` bytes, its answer to come on the receiver, which
    /// disconnects where the take ends unanswered.
    fn take(blocks: &PrivateBlocks, context: u32, length: u64) -> Got {
        take_for(blocks, context, length, BlockHolds::Anything)
    }

    /// [`take`], of a block for what it `holds`.
    fn take_for(blocks: &PrivateBlocks, context: u32, length: u64, holds: BlockHolds) -> Got {
        let (tx, rx) = std::sync::mpsc::channel();
        blocks.take(
            context,
            length,
            holds,
            Box::new(move |taken| {
                let _ = tx.send((taken, reims_vgpu_vulkan::core::work::thread_name()));
            }),
        );
        rx
    }

    /// The take's answer, given before the take returned.
    fn at_once(blocks: &PrivateBlocks, context: u32, length: u64) -> Result<(u64, u64), TakeError> {
        let (taken, name) = (take(blocks, context, length).try_recv()).expect("answered at once");
        assert_ne!(name.as_deref(), Some(WORKER));
        taken
    }

    /// The take's answer, from its context's worker, within 10 s.
    fn answered(got: &Got) -> Result<(u64, u64), TakeError> {
        let (taken, name) = got.recv_timeout(Duration::from_secs(10)).expect("answered");
        assert_eq!(name.as_deref(), Some(WORKER));
        taken
    }

    /// The take ended unanswered: its answer was dropped, never called, within 10 s.
    fn unanswered(got: &Got) {
        match got.recv_timeout(Duration::from_secs(10)) {
            Err(RecvTimeoutError::Disconnected) => {}
            other => panic!("answered or not ended: {other:?}"),
        }
    }

    /// A take is answered while another thread's `dlopen` reads the disk with the loader's lock
    /// held, as NVIDIA's driver loads its compiler beside a boot's first take: the worker was born
    /// before, and another stands ready for the next context's.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_take_does_not_wait_for_the_loader() {
        use reims_vgpu_vulkan::core::testkit::loader;
        use reims_vgpu_vulkan::core::work::standby;

        let _ready = standby::keep_ready();
        standby::all_ready();
        let blocks = ledger(Some(Arc::new(Source::default())));
        let loader = loader::hold();
        let takes = [take(&blocks, 3, 0x1000), take(&blocks, 4, 0x1000)];
        let got = takes.map(|got| got.recv_timeout(Duration::from_secs(10)));
        drop(loader);
        for got in got {
            let (taken, name) = got.expect("the take waits for the loader");
            assert!(taken.is_ok());
            assert_eq!(name.as_deref(), Some(WORKER));
        }
    }

    /// The test source's blocks have no capture, as an imported one has none: a snapshot of the
    /// ledger, and its check, while one is held is refused, and with none held is not.
    #[test]
    fn a_snapshot_of_a_source_block_with_no_capture_is_refused() {
        let source = Arc::new(Source::default());
        let blocks = ledger(Some(Arc::clone(&source)));
        assert_eq!(blocks.snapshot_check(), Ok(()));
        assert!(blocks.export_snapshot().unwrap().blocks.is_empty());
        answered(&take(&blocks, 3, 0x1000)).unwrap();
        assert_eq!(
            kind(blocks.snapshot_check()),
            Err(super::super::Error::HostResources)
        );
        assert_eq!(
            kind(blocks.export_snapshot()).err(),
            Some(super::super::Error::HostResources)
        );
    }

    /// A source that takes no block again refuses a snapshot, holding a block or none, with the
    /// reason in an error line; with no source, the identity is empty.
    #[test]
    fn a_snapshot_on_a_source_that_takes_no_block_again_is_refused() {
        let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Error);
        let blocks = ledger(Some(Arc::new(Source::default())));
        let refused = kind(blocks.replay_identity(Refused::save));
        let lines = lines.end();
        assert_eq!(refused, Err(super::super::Error::HostResources));
        assert!(
            (lines.iter())
                .any(|line| line.starts_with("snapshot refused: the VM can't be suspended")),
            "{lines:?}"
        );
        assert_eq!(
            ledger(None).replay_identity(Refused::save),
            Ok(super::super::ReplayIdentity::default())
        );
    }

    /// A load of a block with no capture is refused before any block is taken from the source;
    /// with no source, a block is addresses alone, which the load keeps.
    #[test]
    fn a_snapshot_load_of_a_block_with_no_capture_is_refused_before_any_block_is_taken() {
        let source = Arc::new(Source::default());
        let blocks = ledger(Some(Arc::clone(&source)));
        let snap = PrivateBlocksSnapshot {
            serial: 1,
            blocks: vec![PrivateBlockSnapshot {
                gpu_address: 1 << 40,
                context: 3,
                len: 0x10_0000,
                serial: 1,
                holds: BlockHolds::Anything,
                capture: None,
            }],
        };
        assert_eq!(
            kind(blocks.import_snapshot(&snap, IDENTITY)),
            Err(super::super::Error::InvalidArgument)
        );
        assert!(source.out.lock().is_empty());
        assert_eq!(ledger(None).import_snapshot(&snap, IDENTITY), Ok(()));
    }

    /// With no source, a take is the host's pick in the Private range, its length rounded up to
    /// 64 KiB, answered at once on the thread that carried it out; a length of 0 or past 1 TiB
    /// is invalid, at once; and each block is the taker's alone. No worker runs.
    #[test]
    fn a_take_with_no_source_is_a_pick_in_the_private_range() {
        let blocks = ledger(None);
        assert_eq!(at_once(&blocks, 3, 0x1000), Ok((PRIVATE_BASE, 0x1_0000)));
        assert_eq!(
            at_once(&blocks, 4, 0x10_0000),
            Ok((PRIVATE_BASE + 0x1_8000, 0x10_0000))
        );
        assert_eq!(at_once(&blocks, 3, 0), Err(TakeError::Invalid));
        assert_eq!(at_once(&blocks, 3, TAKE_MAX + 1), Err(TakeError::Invalid));
        assert_eq!(
            blocks.held(),
            [
                (PRIVATE_BASE, 3, 0x1_0000, false),
                (PRIVATE_BASE + 0x1_8000, 4, 0x10_0000, false)
            ]
        );
        assert!(blocks.held().iter().all(|&(at, ..)| at < PRIVATE_END));
        assert_eq!(blocks.workers(), 0);
        assert_eq!(counted(SOURCED_CODE), 0);
        assert!(counted(LANE_US_MOST_CODE) > 0);
    }

    /// A give names the block by its address and length, and only its context's: another's, an
    /// unknown address or a wrong length is not found, and so is one going already. A block an
    /// object lies in stays held. A given block is freed only at its free, and its address is
    /// picked again only once the picks wrap.
    #[test]
    fn a_give_frees_the_block_only_at_its_free_and_only_where_no_object_lies_in_it() {
        let blocks = ledger(None);
        let (at, len) = at_once(&blocks, 3, 0x1_0000).unwrap();
        assert_eq!(blocks.give(4, at, len, |_, _| false), PrivateGive::NotFound);
        assert_eq!(
            blocks.give(3, at + 0x8000, len, |_, _| false),
            PrivateGive::NotFound
        );
        assert_eq!(
            blocks.give(3, at, 0x2_0000, |_, _| false),
            PrivateGive::NotFound
        );
        let mut asked = None;
        assert_eq!(
            blocks.give(3, at, len, |a, l| {
                asked = Some((a, l));
                true
            }),
            PrivateGive::InUse
        );
        assert_eq!(asked, Some((at, len)));
        assert_eq!(blocks.held(), [(at, 3, len, false)]);
        let PrivateGive::Given(name) = blocks.give(3, at, len, |_, _| false) else {
            panic!("given");
        };
        assert_eq!(blocks.held(), [(at, 3, len, true)]);
        assert_eq!(blocks.give(3, at, len, |_, _| false), PrivateGive::NotFound);
        blocks.free(&[name]);
        assert!(blocks.held().is_empty());
        // Freed twice frees nothing.
        blocks.free(&[name]);
        assert_ne!(at_once(&blocks, 3, 0x1_0000).unwrap().0, at);
    }

    /// A close hands back every block of the context not going already, and frees them at its
    /// free; the device's reset frees every block at once, and a free of a block the reset freed
    /// frees nothing taken since.
    #[test]
    fn a_close_hands_back_the_context_s_blocks_and_a_reset_frees_every_block() {
        let blocks = ledger(None);
        let (a, _) = at_once(&blocks, 3, 0x1_0000).unwrap();
        let (b, _) = at_once(&blocks, 3, 0x2_0000).unwrap();
        let (c, _) = at_once(&blocks, 4, 0x1_0000).unwrap();
        let PrivateGive::Given(given) = blocks.give(3, a, 0x1_0000, |_, _| false) else {
            panic!("given");
        };
        let closed = blocks.context_closed(3);
        assert_eq!(closed.len(), 1, "only the block not going already");
        assert_eq!(
            blocks.held(),
            [
                (a, 3, 0x1_0000, true),
                (b, 3, 0x2_0000, true),
                (c, 4, 0x1_0000, false)
            ]
        );
        blocks.free(&closed);
        blocks.free(&[given]);
        assert_eq!(blocks.held(), [(c, 4, 0x1_0000, false)]);
        let gone = blocks.context_closed(4);
        blocks.reset();
        assert!(blocks.held().is_empty());
        let (d, _) = at_once(&blocks, 5, 0x1_0000).unwrap();
        blocks.free(&gone);
        assert_eq!(blocks.held(), [(d, 5, 0x1_0000, false)]);
    }

    /// With a source, a take is one of the source's Private blocks, at its address, as long as
    /// the block rounded down to 64 KiB, answered on its context's worker; a refusal of the
    /// source's is the take's; an invalid length is answered at once; a block is given back to
    /// the source at its free and at a reset, and never twice.
    #[test]
    fn a_take_with_a_source_is_its_whole_block_at_its_address() {
        let source = Arc::new(Source::default());
        let blocks = ledger(Some(source.clone()));
        let (a, len) = answered(&take(&blocks, 3, 0x2_1000)).unwrap();
        assert_eq!((a, len), ((1 << 40) + (1 << 30), 0x10_0000));
        let (b, _) = answered(&take(&blocks, 3, 0x1_0000)).unwrap();
        assert_eq!(b, (1 << 40) + (2 << 30));
        assert_eq!(at_once(&blocks, 3, 0), Err(TakeError::Invalid));
        source.refuse.store(true, Ordering::Relaxed);
        assert_eq!(
            answered(&take(&blocks, 3, 0x1_0000)),
            Err(TakeError::Refused)
        );
        let PrivateGive::Given(name) = blocks.give(3, a, len, |_, _| false) else {
            panic!("given");
        };
        assert!(source.back.lock().is_empty(), "not before its free");
        blocks.free(&[name]);
        assert_eq!(*source.back.lock(), [BlockId(1)]);
        blocks.free(&[name]);
        blocks.reset();
        assert_eq!(*source.back.lock(), [BlockId(1), BlockId(2)]);
        assert!(blocks.held().is_empty());
        assert_eq!(
            counted(SOURCED_CODE),
            2,
            "the takes the source gave a block"
        );
        assert_eq!(counted(SPAN_CODE), 0, "none longer than the unit");
    }

    /// A take longer than the unit, an object's own span, is counted apart, among the sourced
    /// takes; a take of the unit is not.
    #[test]
    fn a_take_longer_than_the_unit_is_counted_as_a_span() {
        assert_eq!(UNIT_LEN, 16 << 20, "the guest's kPrivateBlockBytes");
        let blocks = ledger(Some(Arc::new(Source::default())));
        answered(&take(&blocks, 3, UNIT_LEN)).unwrap();
        assert_eq!(counted(SPAN_CODE), 0);
        answered(&take(&blocks, 3, UNIT_LEN + TAKE_ALIGN)).unwrap();
        assert_eq!(counted(SPAN_CODE), 1);
        assert_eq!(counted(SOURCED_CODE), 2);
    }

    /// A take of the source's holds the thread that carried it out for none of the source's
    /// time: it returns while the source waits at its gate, which only the test opens, and the
    /// worker answers once the source gives the block; counted, with the source's time, and the
    /// lane's longest holds none of it. The clock stands but for the 50 ms the test moves it
    /// while the source waits, so both times are exact however slowly a loaded host runs this
    /// test.
    #[test]
    fn a_take_from_the_source_waits_on_its_worker_never_on_the_lane() {
        let (source, hand) = (Source::shut(), Hand::default());
        let blocks = ledger_at(Some(source.clone()), hand.clock());
        let got = take(&blocks, 3, GATED);
        source.wait_waiting(1);
        assert_eq!(got.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty));
        let waited = Duration::from_millis(50);
        hand.on(waited);
        source.open();
        let (at, len) = answered(&got).unwrap();
        assert_eq!((at, len), ((1 << 40) + (1 << 30), GATED));
        assert_eq!(blocks.held(), [(at, 3, len, false)]);
        assert_eq!(counted(SOURCED_CODE), 1);
        assert_eq!(
            counted(SOURCED_US_CODE),
            micros(waited),
            "the source's time, summed"
        );
        // The take returned before the clock moved: none of the source's time, counted as the
        // lane's floor of 1 us.
        assert_eq!(counted(LANE_US_MOST_CODE), 1, "the lane's longest");
        // Idle on a clock that stands, the worker goes only at the release.
        blocks.close();
    }

    /// A context's takes are answered in its order: a take behind its context's earlier one
    /// waits for it, counted, while another context's take waits for neither. The clock stands,
    /// so the other context's worker, idle from its answer, is still there at the count of the
    /// workers however slowly a loaded host runs this test.
    #[test]
    fn a_context_s_takes_are_answered_in_its_order_and_another_s_wait_for_none_of_them() {
        let source = Source::shut();
        let blocks = ledger_at(Some(source.clone()), Hand::default().clock());
        let first = take(&blocks, 3, GATED);
        source.wait_waiting(1);
        let second = take(&blocks, 3, 0x1_0000);
        let other = take(&blocks, 4, 0x1_0000);
        assert_eq!(answered(&other).unwrap().0, (1 << 40) + (1 << 30));
        assert_eq!(second.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty));
        assert_eq!(
            counted(QUEUED_CODE),
            1,
            "only the take behind its context's"
        );
        source.open();
        assert_eq!(answered(&first).unwrap().0, (1 << 40) + (2 << 30));
        assert_eq!(answered(&second).unwrap().0, (1 << 40) + (3 << 30));
        assert_eq!(blocks.workers(), 2);
        // Idle on a clock that stands, the workers go only at the release.
        blocks.close();
    }

    /// A take its context's close or the device's reset ended is never answered: the block its
    /// worker was taking goes back to the source, and the takes queued behind it are dropped.
    /// A take of the context's after the close is answered as any.
    #[test]
    fn a_take_its_context_closed_or_the_reset_ended_is_never_answered_and_its_block_goes_back() {
        let source = Source::shut();
        let blocks = ledger(Some(source.clone()));
        let taking = take(&blocks, 3, GATED);
        source.wait_waiting(1);
        let queued = take(&blocks, 3, 0x1_0000);
        assert!(blocks.context_closed(3).is_empty());
        unanswered(&queued);
        source.open();
        unanswered(&taking);
        assert_eq!(source.wait_back(1), [BlockId(1)]);
        assert!(blocks.held().is_empty());
        let (after, _) = answered(&take(&blocks, 3, 0x1_0000)).unwrap();
        assert_eq!(blocks.held().len(), 1);

        source.gate.lock().shut = true;
        let taking = take(&blocks, 5, GATED);
        source.wait_waiting(1);
        blocks.reset();
        source.open();
        unanswered(&taking);
        let back = source.wait_back(3);
        assert_eq!(back.len(), 3, "the reset's and the stale take's: {back:?}");
        assert!(blocks.held().is_empty(), "{after:#x} freed at the reset");
        assert_eq!(counted(SOURCED_CODE), 1);
    }

    /// The device's release waits for the workers to go: the take a worker was carrying out
    /// ends unanswered and its block goes back before the release returns; a take after it is
    /// never answered and starts no worker. The blocks the contexts hold stay held.
    #[test]
    fn the_release_waits_for_the_workers_and_gives_back_the_block_in_flight() {
        let source = Source::shut();
        let blocks = ledger(Some(source.clone()));
        let (held, len) = answered(&take(&blocks, 4, 0x1_0000)).unwrap();
        let taking = take(&blocks, 3, GATED);
        source.wait_waiting(1);
        // The source gives the block in flight only once the release has begun, however slowly
        // the host runs this thread to it: the worker then finds the takes ended.
        let opener = {
            let (source, blocks) = (Arc::clone(&source), blocks.clone());
            std::thread::spawn(move || {
                let mut state = blocks.inner.state.lock();
                while !state.closed {
                    blocks.inner.changed.wait(&mut state);
                }
                drop(state);
                source.open();
            })
        };
        blocks.close();
        assert_eq!(
            *source.back.lock(),
            [BlockId(2)],
            "back before the release returned"
        );
        assert_eq!(blocks.workers(), 0);
        unanswered(&taking);
        unanswered(&take(&blocks, 3, 0x1_0000));
        assert_eq!(blocks.workers(), 0);
        assert_eq!(blocks.held(), [(held, 4, len, false)]);
        opener.join().unwrap();
    }

    /// The device's release returns only once every worker's thread has let go of the ledger:
    /// the ledger's last handle is then the caller's, and the source drops with it on the
    /// caller's thread, never on a worker's past the release.
    #[test]
    fn the_release_returns_once_no_worker_holds_the_ledger() {
        for _ in 0..50 {
            let source = Arc::new(Source::default());
            let weak = Arc::downgrade(&source);
            let blocks = ledger(Some(source));
            let takes: Vec<Got> = (1..=4)
                .map(|context| take(&blocks, context, 0x1_0000))
                .collect();
            for got in &takes {
                answered(got).unwrap();
            }
            blocks.close();
            assert_eq!(
                Arc::strong_count(&blocks.inner),
                1,
                "a worker's thread still holds the ledger"
            );
            drop(blocks);
            assert!(weak.upgrade().is_none(), "the source outlived the ledger");
        }
    }

    /// A range names the source's block a context holds that it lies in ([`PrivateBlocks::block_of`]),
    /// for that context alone: not for another, not past the block's end or before its start, for
    /// any context where none is asked; and a block of the host's pick has no number to name.
    #[test]
    fn a_range_names_its_holder_s_block_alone() {
        let blocks = ledger(Some(Arc::new(Source::default())));
        let (a, len) = answered(&take(&blocks, 3, 0x1_0000)).unwrap();
        let id = blocks
            .block_of(Some(3), a, 0x100)
            .expect("context 3's block");
        assert_eq!(blocks.block_of(Some(3), a + len - 0x100, 0x100), Some(id));
        assert_eq!(blocks.block_of(None, a, 0x100), Some(id), "any context's");
        assert_eq!(
            blocks.block_of(Some(4), a, 0x100),
            None,
            "another context's"
        );
        let past = blocks.block_of(Some(3), a + len - 0x100, 0x200);
        assert_eq!(past, None, "past its end");
        assert_eq!(
            blocks.block_of(Some(3), a - 0x100, 0x100),
            None,
            "before it"
        );
        blocks.close();
        let picks = ledger(None);
        let (taken, _) = (take(&picks, 3, 0x1_0000).recv_timeout(Duration::from_secs(10)))
            .expect("answered at once");
        let (b, _) = taken.expect("the host's pick");
        assert_eq!(
            picks.block_of(Some(3), b, 0x100),
            None,
            "a pick has no number"
        );
        picks.close();
    }

    /// What a take says its block holds goes to the source with it, and the ledger answers it for
    /// any range that touches the block, of its context alone, on a source and on the host's picks
    /// alike, until the block is freed.
    #[test]
    fn a_take_s_word_reaches_the_source_and_stays_with_its_block() {
        let source = Arc::new(Source::default());
        for blocks in [ledger(Some(Arc::clone(&source))), ledger(None)] {
            let got = |holds| {
                let got = take_for(&blocks, 3, 0x1_0000, holds);
                let (taken, _) = got.recv_timeout(Duration::from_secs(10)).expect("answered");
                taken.expect("a block")
            };
            let (any, any_len) = got(BlockHolds::Anything);
            let (at, len) = got(BlockHolds::Buffers);
            let alone = |context, at, length| blocks.buffers_alone(context, at, length);
            assert!(!alone(Some(3), any, any_len) && !alone(None, any, any_len));
            assert!(alone(Some(3), at, len) && alone(None, at, len));
            assert!(!alone(Some(4), at, len), "another context's");
            assert!(alone(Some(3), at - 0x100, 0x200), "over its start");
            assert!(alone(Some(3), at + len - 0x100, 0x200), "over its end");
            assert!(!alone(Some(3), at - 0x100, 0x100), "before it");
            assert!(!alone(Some(3), at + len, 0x100), "past it");
            let PrivateGive::Given(given) = blocks.give(3, at, len, |_, _| false) else {
                panic!("given");
            };
            blocks.free(&[given]);
            assert!(!alone(Some(3), at, len), "freed");
            blocks.close();
        }
        assert_eq!(
            *source.holds.lock(),
            [BlockHolds::Anything, BlockHolds::Buffers]
        );
        assert_eq!(counted(SOURCED_CODE), 2);
        assert_eq!(counted(BUFFERS_CODE), 1);
    }

    /// On a source that mixes, a take for buffers alone is one for anything, to the source, to the
    /// ledger and in the counts. A VM goes on where the source says otherwise than the one it was
    /// saved on: its next take for buffers is for buffers alone there, whatever the blocks it holds
    /// were given as, which stay so; and the other way round the blocks for buffers alone stay
    /// theirs while the next is for anything.
    #[test]
    fn a_source_that_mixes_takes_every_block_for_anything_and_a_load_keeps_the_saved_words() {
        let of = |mixes| {
            let source = Source {
                replays: Mutex::new(2),
                ..Source::default()
            };
            (source.mixes).store(mixes, std::sync::atomic::Ordering::Relaxed);
            Arc::new(source)
        };
        let buffers = |blocks: &PrivateBlocks| {
            let got = take_for(blocks, 3, 0x1_0000, BlockHolds::Buffers);
            let (taken, _) = got.recv_timeout(Duration::from_secs(10)).expect("answered");
            taken.expect("a block")
        };
        for mixes in [true, false] {
            let saved = of(mixes);
            let saver = ledger(Some(Arc::clone(&saved)));
            assert_eq!(saver.mixes(), mixes);
            let (at, len) = buffers(&saver);
            assert_eq!(saver.buffers_alone(Some(3), at, len), !mixes);
            let word = |mixes| match mixes {
                true => BlockHolds::Anything,
                false => BlockHolds::Buffers,
            };
            assert_eq!(*saved.holds.lock(), [word(mixes)]);
            // As the saver's export has it, whose source gives no capture.
            let snap = PrivateBlocksSnapshot {
                serial: 1,
                blocks: vec![PrivateBlockSnapshot {
                    gpu_address: at,
                    context: 3,
                    len,
                    serial: 1,
                    holds: word(mixes),
                    capture: Some(super::super::BlockCapture {
                        class: MemoryClass::Private,
                        alloc_len: len,
                        offset: 0,
                        len,
                        gpu_address: at,
                        opaque_buffer_address: 0,
                        opaque_memory_address: 0,
                        imported: false,
                        buffers_only: !mixes,
                        host_mapped: false,
                    }),
                }],
            };
            saver.close();

            let other = of(!mixes);
            // Its blocks lie past the saved one's.
            (other.next).store(16, std::sync::atomic::Ordering::Relaxed);
            let loader = ledger(Some(Arc::clone(&other)));
            assert_eq!(loader.import_snapshot(&snap, IDENTITY), Ok(()));
            assert_eq!(loader.buffers_alone(Some(3), at, len), !mixes, "as saved");
            let (next, next_len) = buffers(&loader);
            assert_eq!(loader.buffers_alone(Some(3), next, next_len), mixes);
            assert_eq!(*other.holds.lock(), [word(!mixes)]);
            loader.close();
        }
        assert_eq!(counted(SOURCED_CODE), 4);
        assert_eq!(counted(BUFFERS_CODE), 2);
    }

    /// A block taken for buffers alone is so in the snapshot, and in the ledger that loads it.
    #[test]
    fn a_snapshot_carries_what_a_block_holds() {
        let saver = ledger(None);
        for holds in [BlockHolds::Buffers, BlockHolds::Anything] {
            let taken = take_for(&saver, 3, 0x1_0000, holds).try_recv();
            taken.expect("answered at once").0.expect("a block");
        }
        let snap = saver.export_snapshot().unwrap();
        let loader = ledger(None);
        assert_eq!(loader.import_snapshot(&snap, IDENTITY), Ok(()));
        let alone: Vec<bool> = (loader.gpu_ranges().into_iter())
            .map(|(at, len)| loader.buffers_alone(Some(3), at, len))
            .collect();
        assert_eq!(alone, [true, false]);
    }

    /// A set of known blocks that keeps none.
    struct Unknown;

    impl super::super::rt_blocks::Knowing for Unknown {
        fn know(&self, _: metal2vulkan_runtime::Block) {}
        fn forget(&self, _: metal2vulkan_runtime::BlockId) {}
    }

    /// On rt's device, a take is one of rt's Private blocks at its own address, answered on its
    /// context's worker, a take longer than rt's unit among them; a block goes back to rt at its
    /// free, and the device's release lets every worker go.
    #[test]
    fn on_vulkan_rt_a_private_take_is_an_rt_block_answered_on_its_worker() {
        use crate::platform::ApiPlatform as _;
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        println!("rt's device: {}", device.facts().name);
        let source = super::super::rt_blocks::RtBlocks::new(device, Box::new(Unknown));
        let blocks = PrivateBlocks::new(Some(Arc::new(source)), now());
        let (a, a_len) = answered(&take(&blocks, 3, 0x1_8000)).unwrap();
        assert_ne!(a, 0);
        assert!(
            a_len >= 0x2_0000 && a_len.is_multiple_of(TAKE_ALIGN),
            "{a_len:#x}"
        );
        let (b, b_len) = answered(&take(&blocks, 3, 64 << 20)).unwrap();
        assert!(b_len >= 64 << 20, "{b_len:#x}");
        assert!(
            a + a_len <= b || b + b_len <= a,
            "{a:#x}+{a_len:#x} and {b:#x}+{b_len:#x}"
        );
        let (c, _) = answered(&take(&blocks, 4, 0x1_0000)).unwrap();
        assert_eq!(blocks.held().len(), 3);
        let PrivateGive::Given(given) = blocks.give(3, a, a_len, |_, _| false) else {
            panic!("given");
        };
        blocks.free(&[given]);
        assert_eq!(blocks.held().len(), 2);
        assert!(blocks.held().iter().any(|&(at, ..)| at == c));
        blocks.close();
        assert_eq!(blocks.workers(), 0);
        assert_eq!(counted(SOURCED_CODE), 3);
        assert_eq!(counted(SPAN_CODE), 1, "the 64 MiB take");
        println!(
            "the source's time for the takes: {} us, {} us of it the span's",
            counted(SOURCED_US_CODE),
            counted(SPAN_US_CODE)
        );
    }

    /// A worker goes once its context has had no take for its idle time, and a later take
    /// starts another.
    #[test]
    fn an_idle_worker_goes_and_a_later_take_starts_another() {
        let blocks = ledger(Some(Arc::new(Source::default())));
        answered(&take(&blocks, 3, 0x1_0000)).unwrap();
        let deadline = Instant::now() + WORKER_IDLE + Duration::from_secs(10);
        while blocks.workers() > 0 {
            assert!(Instant::now() < deadline, "the worker stayed");
            std::thread::sleep(Duration::from_millis(20));
        }
        answered(&take(&blocks, 3, 0x1_0000)).unwrap();
        assert_eq!(blocks.held().len(), 2);
    }
}
