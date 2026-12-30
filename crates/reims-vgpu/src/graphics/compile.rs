//! Pipeline compiles off ring 0's threads: the [`CompilePool`] that runs them and the
//! [`Pending`] pipelines a command buffer waits for.
//!
//! A pipeline create on ring 0 is prepared on its context's lane (`reims-vgpu-graphics`' device, on one
//! of ring 0's threads, `reims-vgpu.graphics-ring0-*`), which then goes on with the context's later
//! messages, and is compiled on one of the pool's threads, `reims-vgpu.graphics-compile-*`; its
//! reply goes on ring 0's completion ring once the compile made its answers, keyed to the create
//! by its seqno, and the pipeline is stored after it ("Order"). Its process waits for that reply,
//! as Metal's synchronous creators wait for their compile; nothing else does. A library create is
//! made there too.
//!
//! **Turns.** Metal compiles each process's pipelines in that process, so one process's burst of
//! creates delays no other's. The pool's threads serve the processes (contexts) in turns: the next
//! eligible compile is of the context that owns the scanout where it has one (the context of the
//! surface the display last presented, WindowServer's), else of the context with the fewest
//! compiles running, the one longest without a turn among equals: a context goes to the back of the
//! turns as a compile of it is taken and again as one ends, so a context whose compiles all ended
//! before a thread took the next goes behind one that waited through them. Each context's compiles
//! of a kind go in the order it handed them over, apart from the ones asked for ("Order"). Library
//! makes go before every pipeline compile: a pipeline that names a library another context is still
//! making waits for it on its thread, and that library has then always been taken by a thread
//! already. A command buffer's dispatches made ahead of its walk ([`super::decode::prepass`]) go
//! after both, one make a compile, on every driver thread ("Threads left for other work") but one
//! at once where there are 4 or fewer and but two where there are more (one at the least,
//! [`prepass_limit`]); they do not count among a context's compiles running, and those no thread
//! took by the walk's first dispatch are made on the walk's thread (`decode::prepass`, "The walk
//! makes the rest"). The guesses at the creates that may follow one held for its stage's fill go
//! with them, behind those handed over before. Each compile's wait and run time is logged at debug
//! (`reims_vgpu::graphics::compile`), and, in the profiling trace
//! ([`reims_vgpu_vulkan::core::trace`]), its hand-over, start and end as `cmphand`, `cmpstart` and
//! `cmpend` events, each with the object's id.
//!
//! **Threads left for other work.** The finishes and pre-passes spend their time in the driver's
//! compiler, seconds or minutes of it, and nothing takes a thread back from it. Two limits keep
//! them off a thread. All contexts' together run on at most all of the pool's threads but one, its
//! driver threads ([`driver_threads`]): the pool has one thread more than its driver compiles, and
//! it sleeps while no library make or pipeline reply waits. So a create, whose process waits for
//! its reply, waits for no finish, whichever contexts' finishes run. And any one context's run on
//! at most all of the driver threads but one, so another context's finish gets a thread too. The
//! contexts other than the scanout owner's leave that one between them, however many compile, so a
//! pipeline the display's next frame needs waits for none of theirs. All apply even to a finish a
//! command buffer asked for, and the first two to the scanout owner itself. Libraries and pipeline
//! replies can use every thread. On a pool of one thread no limit leaves any.
//!
//! The lone context pays for the driver thread it leaves even while no other context waits. In a
//! simulation of the scheduler, 56 equal finishes of one context took 28 rounds on two driver
//! threads without that limit and 56 with it, 14 and 19 on four, and 7 and 8 on eight. With the
//! finishes split evenly between two contexts, or with 56 pipeline replies of one context, the
//! rounds were the same with and without it. These are scheduling rounds, not times measured in
//! a guest.
//!
//! With the limit on each context alone, two contexts' finishes took every thread: on a macOS
//! guest's first boot on a Mac host they held all 8 for 21.5 s, and its processes waited 23.2 s in
//! all for the replies of creates whose own makes took 2.5 s (measured). What a create does before
//! its reply, its calls into the driver included, is outside both limits, and nothing here
//! interrupts a compile that is stuck.
//!
//! **Compute creates held to the host's free memory.** The driver's create of a compute pipeline
//! can take hundreds of MiB while it runs: three at once of one framework's kernels, as a guest
//! opened a picture, took QEMU's private memory from 508 to 2,597 MiB within 4 s (**measured** on a
//! Radeon 780M, RADV), and what one will take is not known before it runs. On a host short of
//! memory its OOM killer would take the largest process, the VM. So a thread takes a compute
//! pipeline's finish or a pre-pass beside another running only where the host's free memory holds
//! [`COMPUTE_MOST`] for each of them and for it, and [`RENDER_MOST`] for each render finish running
//! ([`PoolState::crowd`]); else it stays queued, with no thread and no lock held for it, until one
//! of them ends. With no other compute create running one is always taken, so the pool never
//! stops, and where there is room, or the OS says none, nothing changes. The room is the one the
//! compile helper's processes are admitted by
//! ([`reims_vgpu_vulkan::os::free_memory_beside_guest`]), read by the thread that needs it, outside
//! the pool's lock, at most once every [`ROOM_FOR`].
//!
//! A render pipeline's finish is never held, and passes the compute ones that are: a guest's first
//! boot queues hundreds, which one at a time would hold up its first windows. Nearly all are light:
//! of 589 in a first boot, 47 took over 0.5 s and all of them 87 s in sum (**measured** on an M3
//! Max, KosmicKrisp). A few are not. The heaviest render stage of a real program that
//! metal2vulkan's runtime was measured with grew the process by 316 MiB (its `RENDER_STAGE_WEIGHT`,
//! on an Iris Xe, ANV); several of those at once are not bounded here.
//!
//! What the guest waits for is never held: a finish a command buffer asked for
//! ([`CompilePool::prioritize`]) is taken as before, and a walk makes the pre-pass's shapes no
//! thread took itself, at its first dispatch. So a compute create the driver's cache answers at
//! once waits behind a slow one only while nothing needs its pipeline, and on a short host a slow
//! create can run beside a walk's own and beside those asked for: fewer at once, not one alone.
//!
//! **The compile in flight.** As a thread starts a compile it logs a begin line at debug: the
//! context, the kind and the object id its end line names, and the description it was handed with
//! ([`CompilePool::submit_described`]): a pipeline's pixel formats, vertex layout and functions,
//! each function by a key, never by its name (`decode::PipelineJob::what`). A begin with no end
//! on a thread that died names the compile it died in. The thread also keeps the same text in a
//! record of its own while the compile runs ([`InFlight`]), which the Windows fault lines read
//! (`crate::faults`), so a crash's report names the compile at the warn level users run at. A
//! compile handed over with a note ([`CompilePool::submit_noted`]) ends its end line with what
//! it made, where the line is on ([`made_line_on`]): a command buffer's dispatch made ahead, the
//! platform's key of the pipeline it made and the dispatch's shape (`decode::prepass`), so a
//! reader can make the same pipeline again apart from the guest. Its time is the make's whole:
//! the rt platform's make ahead answers nothing of how much of it was the runtime's translation
//! and how much the driver's pipeline create (`ComputePipeline::prepare_dispatch`).
//!
//! What a make held of the guest's work is a line of its own: each command buffer that waited on
//! its lane for pipelines still pending as it was begun ([`Pending::wait_on_lane`]) logs how long it
//! waited and for which ([`lane_waited`]), so a reader puts a make's line beside the waits it
//! caused.
//!
//! **Order.** A compile settles in two steps (`GraphicsControl::settle`). The reply, on the
//! compile's thread: the platform's make of the state (the device's pipeline creator) made every
//! answer the reply carries, and the reply is posted. The store, after it: the make's second step,
//! the state's finish (`ComputePipeline::finish`, `RenderPipeline::finish`), is handed back to the
//! pool as a compile of its own (`CompileKind::Finish`) and runs on whichever of its threads takes
//! it, or where it is handed over where the pool has none; there the platform makes what it left of
//! the state (the driver's pipeline, where it defers that create), so no draw or dispatch of the
//! guest's makes it on its lane; then a keyed create's answer is kept where the make finished, and
//! the pipeline is stored. A refused create, and one cancelled by the time its reply is posted, is
//! stored, or let go of, on the compile's thread at once, with no finish handed over. A finish
//! waits behind every library make and pipeline compile waiting, so a create's compile waits for no
//! finish queued, only for the compiles the threads already run, and goes before the dispatches
//! made ahead; but a finish that a command buffer, an indirect command buffer's write or a function
//! pointer state waits for ([`CompilePool::prioritize`], asked for its pipeline while the compile
//! is queued or running, while its create is held for its stage's fill, or for the finish once it
//! is queued) goes before the pipeline compiles waiting, behind the library makes alone, and so
//! does the make again of a held create asked for. On the rt platform the finish is the driver's
//! create of the state's main pipelines (rt's `finish_pipeline`), so the reply waits for none; the
//! store, and the command buffers that name the pipeline, still do. A finish that fails is the
//! create's late failure (`decode::FINISH_FAILED`): counted, the first of the process logged at
//! warn, and the pipeline stored as made, its draws and dispatches making what the finish left
//! again at their encode and, where that make fails too, failing as an encode the platform refuses;
//! the VM goes on. So the guest meets that failure, if at all, in its command buffers, not as its
//! create's error, where a Mac's synchronous creator answers it.
//!
//! From its dispatch until it is stored, the pipeline is pending, the window between its reply
//! and its store included. A command buffer that names a pending pipeline
//! (`SET_RENDER_PIPELINE_STATE`, `SET_COMPUTE_PIPELINE_STATE`: the only ops that name one) is
//! begun on its queue's service thread, which goes on to the queue's next buffers, and waits for
//! it on its queue's lane before its walk ([`Pending::wait_on_lane`]), the lane walking its next
//! buffers meanwhile; its view of the table then names the pipeline stored since, as one taken
//! after the store would. One that names none is not held. An `ICB_WRITE`, `ICB_SLOTS` or
//! `ICB_SLOTS_IN_PAGES` that sets a pending pipeline in an indirect command buffer, and a
//! function handle or table create naming a pending compute state, wait on ring 0's thread for
//! its store, a cancelled one's too, or the device's reset ([`Pending::wait_for_icb_write`],
//! [`Pending::wait_for_named`], [`Pending::wait_for_ids`]). An `OBJECT_DESTROY` of a pending
//! pipeline, or its context's close, cancels it, between its reply and its store as before its
//! reply: its finish runs only where it began before the cancel, and its pipeline is then not
//! stored, so the destroy keeps its place in ring order: the compile's store asks the pending set
//! under the lock of the table the pipeline goes in, and the destroy cancels it before it removes
//! from that table; a buffer waits for no cancelled pipeline. A table's lock is taken before the
//! pending set's wherever both are held, and a waiter holds only the pending set's. The device's
//! reset ends every buffer's wait as it begins ([`Pending::resetting`]), and no compile begun
//! before it is stored, nor finished where its finish had not begun.
//!
//! **An equal create.** An app may create a render state again for each use of it, as Apple's
//! OpenGL renderer does for each copy between textures. Where a pipeline of the same content
//! lives, made whole ([`MadeKeys`]), the platform compiles nothing for the create. A command
//! buffer that names its pipeline still waits on its lane for the store, but counts as one that
//! waits for no compile ([`Pending::compiles`], [`Pending::no_compile_named_by`]): it is answered
//! as it is taken, whether or not it uses an IOSurface (`decode::cmdbuf`, "Submission").
//!
//! It rests on metal2vulkan-runtime's one table of a device's compiled contents (its
//! `kernel_map`, "The device's compiled pipelines by their content"): a render state takes the
//! content the table holds under its descriptor's key (`render::render_pipeline_state`), with its
//! translation, its shader modules and its `VkPipeline`s, the main ones the equal's finish made
//! among them, so its own make and finish find everything made. A pipeline a draw alone needs
//! (another primitive class, a pass or a texture binding the content was not made for) is made at
//! that draw for a first state too, and no buffer was ever held for one (`decode::cmdbuf`,
//! "Submission"). The create does compile, behind such a buffer's answer:
//! - for the first equal state made after an extended-range texture came alive where none lived as
//!   the living ones were made: the table keeps a content with the map of such a texture's codes
//!   beside the one without. A draw of a living state would make the same one as unheld. It costs
//!   one hand-over of a surface ahead of a compile, once for each content: the state made then
//!   holds the content with the map, and its equals after it take that;
//! - where the table, of 2,048 contents, has let go of the content since, or the last equal goes
//!   between the create's begin and its make: from what the runtime's and the driver's caches
//!   keep of it, with no function lowered again.
//!
//! **An await.** Metal calls an asynchronous create's handler once the driver has compiled the
//! pipeline, and the create's reply comes before that. So the guest's bundle asks, once it has the
//! reply, to be told when the pipeline is no longer pending (`PIPELINE_AWAIT`,
//! `GraphicsControl::pipeline_await`), and calls the handler at that answer. The ask leaves its
//! answer with the pending pipeline ([`Pending::on_end`]), and no thread waits: the thread that
//! stores the pipeline, or cancels it, gives the answer. It asks for the pipeline no sooner, so the
//! compiles run in the order they would without it.
//!
//! Each create's begin takes a ticket ([`Ticket`]), a number no other create of the device's life
//! takes, and its store asks for that ticket: an id's pending entry is its newest create's. So a
//! compile whose pipeline was destroyed or whose context closed, and whose id a later create
//! took meanwhile (a process given the closed context's number again makes the same ids), stores
//! nothing under the id and ends no wait for the later create, however long its finish takes:
//! what names the id waits for the later create's store, and then runs with its pipeline. A
//! compile begun before the device's reset finds its ticket gone too. Neither a close nor a reset
//! waits for a compile's make or finish.

//! **A make held for its stage.** A compute pipeline whose make the platform refused for a stage
//! whose compile runs outside the process
//! ([`reims_vgpu_vulkan::core::platform::stage::making`]) stays pending, its compile's thread
//! let go, until the stage's fill ends: where the fill filled the store, the make is made again
//! on the pool, once, and its answer stands; after a breach or a failed fill, or the pipeline's
//! destroy or its context's close meanwhile, the first refusal stands, made no more; and after a
//! cancelled fill (the device's reset, the process's exit) the pipeline is let go of unstored, on
//! the thread that cancelled it, and its reply posted where the ring has room, waiting for
//! nothing. A command buffer that names it waits for it on its lane meanwhile, minutes where its
//! stage's compile takes them. Each such create answered refused after its fill breached or
//! failed, or whose make again refused after a fill that filled the store, is counted
//! ([`HELD_CREATE_REFUSED`]): the creates its stages' fills left refused for good. One let go of
//! at a cancelled fill, or answered its first refusal after its destroy or its context's close
//! at a fill that filled the store, is not.
//!
//! **At the exit.** Each compile a thread runs is a making of the exit gate's
//! ([`reims_vgpu_vulkan::exit_gate`]): the process's exit waits for those in progress, and a
//! thread that takes its next compile once the exit began parks for good without running it, so
//! no compile of the pool's is inside the driver's compiler as the driver's destructors run.
//!
//! **After a make.** Each compile's wall time goes to the platform's OS layer as the compile ends
//! ([`reims_vgpu_vulkan::os::make_ended`]). On Linux a thread of the layer's own then keeps the
//! code the compile ran in memory, so that the next one waits for no disk; and with glibc, a make
//! of 250 ms or more asks another to hand back to Linux the heap the make's translation left free.
//! The compile's thread only asks, and nothing the guest sees changes.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use reims_vgpu_graphics::icb::{
    RGFX_ICB_OP_COMPUTE_PIPELINE, RGFX_ICB_OP_RENDER_PIPELINE, RgfxIcbObject, RgfxIcbRecord,
};
use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_graphics::ops::compute::RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE;
use reims_vgpu_graphics::ops::render::{
    RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, RgfxOpSetPipelineState,
};
use reims_vgpu_graphics::ops::{
    RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_BODY_OFFSET, RgfxCommandBuffer, RgfxOpHeader,
};
use reims_vgpu_graphics::wire::{RGFX_CONTEXT_OBJ_ID_SHIFT, RgfxIcbWrite, RgfxPipelineAwait};
use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};
use reims_vgpu_vulkan::core::trace;
use reims_vgpu_vulkan::exit_gate;
use zerocopy::FromBytes;

use crate::graphics::decode::PipelineKey;

/// The fewest and most driver threads of a device's pool, which has one thread more
/// ([`driver_threads`]).
const MIN_THREADS: usize = 2;
const MAX_THREADS: usize = 8;

/// Picks the pool's driver threads from host core count while keeping cores free for render,
/// display, audio, and guest threads: unchanged on 1-4 cores, reserves at least 3 cores above 4,
/// capped at [`MAX_THREADS`].
fn compile_pool_threads(cores: usize) -> usize {
    if cores <= 4 {
        cores.clamp(MIN_THREADS, 4)
    } else {
        cores.saturating_sub(3).clamp(4, MAX_THREADS)
    }
}

/// The most finishes and pre-passes a pool of `started` threads runs at once, whichever contexts'
/// they are: all its threads but one, which is left for the makes a process waits for (the module
/// docs, "Threads left for other work"); one at the least.
fn driver_threads(started: usize) -> usize {
    started.saturating_sub(1).max(1)
}

/// Bounds concurrent speculative pre-pass compiles so finishes always keep dedicated threads of
/// the `drivers` driver threads (1 reserved up to 4, 2 reserved at 5 and more).
fn prepass_limit(drivers: usize) -> usize {
    let reserved = if drivers >= 5 { 2 } else { 1 };
    drivers.saturating_sub(reserved).max(1)
}

/// What the pool counts on the driver's create of one compute pipeline to take of the host's
/// memory while it runs: a little over what each of three ML kernels took on RADV (about 700 MiB,
/// the module docs).
const COMPUTE_MOST: u64 = 768 << 20;

/// What it counts on a render pipeline's finish running to take, as a compute create asks to run
/// beside it: a little over the most measured, 316 MiB (the module docs).
const RENDER_MOST: u64 = 320 << 20;

/// How long a read of the host's free memory answers for: a read walks the guest's RAM's pages.
const ROOM_FOR: Duration = Duration::from_secs(1);

/// How often a bounded wait for the pool to empty ([`CompilePool::wait_idle_within`]) reads the
/// clock, which is the platform's and not the one its condition waits on.
const IDLE_LOOK: Duration = Duration::from_millis(10);

/// The counts line's code for the times the compute creates waiting were held back for the host's
/// free memory. No degradation.
const HELD_FOR_ROOM: &str = "compute-creates-held-for-memory";

/// The target of each compile's line.
const LOG_TARGET: &str = "reims_vgpu::graphics::compile";

/// The degradation code of a compute pipeline create held for its stage's fill that is answered
/// refused: after the fill breached or failed, its make's first refusal, or after a fill that
/// filled the store, its make's refusal again. Counted once a create, so a run's count is how
/// many creates its stages' fills left refused for good: the make's own codes count each create
/// refused for its stage at its first make (`stage-unfilled-make`, and rt's refusal's kind),
/// whatever its fill's end.
pub(crate) const HELD_CREATE_REFUSED: &str = "stage-create-refused";

/// A compile, run on one of the pool's threads.
pub(crate) type CompileJob = Box<dyn FnOnce() + Send>;

/// A compile that notes what it made, for its end line, where the line is on ([`made_line_on`]):
/// `None` where it notes nothing (the module docs, "The compile in flight").
pub(crate) type NotedJob = Box<dyn FnOnce() -> Option<String> + Send>;

/// Whether the compiles' end lines are on, so a [`NotedJob`] notes what it made: what the note
/// needs is read and formatted only then.
pub(crate) fn made_line_on() -> bool {
    log::log_enabled!(target: LOG_TARGET, log::Level::Debug)
}

/// The platform's monotonic clock, which times each compile's wait and run.
pub(crate) type Now = Box<dyn Fn() -> MonoTime + Send + Sync>;

/// The host's free memory beside the guest's RAM, in bytes; `None` where the OS does not say.
type Room = fn() -> Option<u64>;

/// What a compile makes: a library, a pipeline create's reply, a deferred pipeline driver finish,
/// or what a command buffer's dispatch makes at its first use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompileKind {
    /// A `LIBRARY_CREATE` or a library's last `LIBRARY_FROM_REGION` chunk.
    Library,
    /// A `RENDER_PIPELINE_CREATE` or a `COMPUTE_PIPELINE_CREATE`'s translation and reply.
    Pipeline,
    /// The driver finish (`vkCreate*Pipelines`) and table store after a create's reply.
    Finish,
    /// One dispatch of a `COMMAND_BUFFER`'s pre-pass, made ahead of its walk
    /// ([`super::decode::prepass`]): its object is the command buffer.
    Prepass,
    /// A guess at a create that may follow one held for its stage's fill
    /// (`core::platform::stage`, "A guess's fill"): its object is the held pipeline.
    Guess,
}

impl CompileKind {
    /// The jobs the driver threads' limits hold ("Threads left for other work").
    fn limited(self) -> bool {
        self == Self::Finish || self.ahead()
    }

    /// The jobs nothing waits for, which go last, few at once ("Turns").
    fn ahead(self) -> bool {
        matches!(self, Self::Prepass | Self::Guess)
    }
}

/// A compile's object: its kind, its id, and the context that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompileOf {
    /// A library or a pipeline.
    pub(crate) kind: CompileKind,
    /// The object's guest-picked id, its context in its top bits.
    pub(crate) obj_id: u64,
    /// The pipeline is a compute one ([`Self::of_compute`]).
    compute: bool,
}

impl CompileOf {
    /// A compile of `kind` for object `obj_id`.
    pub(crate) fn new(kind: CompileKind, obj_id: u64) -> CompileOf {
        CompileOf {
            kind,
            obj_id,
            compute: false,
        }
    }

    /// It, its pipeline a compute one where `compute` says so, else a render one: which finishes
    /// the host's free memory holds back.
    pub(crate) fn of_compute(self, compute: bool) -> CompileOf {
        CompileOf { compute, ..self }
    }

    /// Whether the driver creates a compute pipeline in it: a compute pipeline's finish, or a
    /// dispatch made ahead.
    fn creates_compute(self) -> bool {
        match self.kind {
            CompileKind::Finish => self.compute,
            CompileKind::Prepass | CompileKind::Guess => true,
            CompileKind::Library | CompileKind::Pipeline => false,
        }
    }

    /// The context that created the object.
    fn context(self) -> u32 {
        (self.obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32
    }
}

/// The prefix of the pool's threads' names, each `reims-vgpu.graphics-compile-<n>`.
pub(crate) const THREAD_PREFIX: &str = "reims-vgpu.graphics-compile-";

/// The bytes of a compile's description the thread's record of it keeps ([`InFlight`]): a
/// longer one is cut at a character's boundary.
pub(crate) const IN_FLIGHT_BYTES: usize = 1024;

thread_local! {
    /// The compile in flight on this thread ([`InFlight`]): its text's length, 0 where none runs,
    /// and its bytes. Initialised by a constant and with no destructor, so once a thread has set
    /// it, its read takes no lock and allocates nothing, as a fault handler's read must.
    static IN_FLIGHT: (Cell<usize>, Cell<[u8; IN_FLIGHT_BYTES]>) =
        const { (Cell::new(0), Cell::new([0; IN_FLIGHT_BYTES])) };
}

/// The calling thread's record of the compile it runs (the module docs, "The compile in
/// flight"): set from the compile's text while held, cleared as it drops, a panic's unwind
/// included.
pub(crate) struct InFlight(());

impl InFlight {
    /// Records `text` as the compile in flight on the calling thread, cut to
    /// [`IN_FLIGHT_BYTES`] at a character's boundary.
    pub(crate) fn set(text: &str) -> InFlight {
        let mut take = text.len().min(IN_FLIGHT_BYTES);
        while !text.is_char_boundary(take) {
            take = take.saturating_sub(1);
        }
        let mut bytes = [0u8; IN_FLIGHT_BYTES];
        if let (Some(dst), Some(src)) = (bytes.get_mut(..take), text.as_bytes().get(..take)) {
            dst.copy_from_slice(src);
        }
        let _ = IN_FLIGHT.try_with(|(len, buf)| {
            len.set(0);
            buf.set(bytes);
            len.set(take);
        });
        InFlight(())
    }

    /// Copies the calling thread's compile in flight into `out`, cut to its length; how many
    /// bytes it copied, 0 where none runs. It takes no lock and allocates nothing where the thread
    /// has run a compile before, so a fault handler may call it on a compile thread
    /// (`crate::faults`); on another thread it may allocate the record.
    #[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn read(out: &mut [u8]) -> usize {
        IN_FLIGHT
            .try_with(|(len, buf)| {
                let bytes = buf.get();
                let n = len.get().min(out.len()).min(IN_FLIGHT_BYTES);
                if let (Some(dst), Some(src)) = (out.get_mut(..n), bytes.get(..n)) {
                    dst.copy_from_slice(src);
                    n
                } else {
                    0
                }
            })
            .unwrap_or(0)
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let _ = IN_FLIGHT.try_with(|(len, _)| len.set(0));
    }
}

/// A compile waiting for a thread.
struct Queued {
    of: CompileOf,
    /// What it compiles, as its begin line and its thread's record name it, past its object
    /// ([`CompilePool::submit_described`]); empty where it was handed over with none.
    what: String,
    job: NotedJob,
    /// When it was handed over, and how many compiles were waiting then.
    handed: MonoTime,
    ahead: usize,
    /// True once a waiting command buffer called `prioritize` for this object's ID.
    promoted: bool,
}

/// A context's waiting compiles, each kind in the order handed over.
#[derive(Default)]
struct ContextQueue {
    libraries: VecDeque<Queued>,
    pipelines: VecDeque<Queued>,
    finishes: VecDeque<Queued>,
    /// The pre-passes' makes and the held creates' guesses.
    prepasses: VecDeque<Queued>,
}

impl ContextQueue {
    fn of(&mut self, kind: CompileKind) -> &mut VecDeque<Queued> {
        match kind {
            CompileKind::Library => &mut self.libraries,
            CompileKind::Pipeline => &mut self.pipelines,
            CompileKind::Finish => &mut self.finishes,
            CompileKind::Prepass | CompileKind::Guess => &mut self.prepasses,
        }
    }

    /// The place of the first compile of `kind` a thread may take: the first of them, or, where
    /// compute creates are `held` back, the first that is none or was asked for.
    fn first(&self, kind: CompileKind, held: bool) -> Option<usize> {
        let waiting = match kind {
            CompileKind::Library => &self.libraries,
            CompileKind::Pipeline => &self.pipelines,
            CompileKind::Finish => &self.finishes,
            CompileKind::Prepass | CompileKind::Guess => &self.prepasses,
        };
        (waiting.iter()).position(|item| !held || item.promoted || !item.of.creates_compute())
    }

    fn has_promoted_finish(&self) -> bool {
        self.finishes.iter().any(|item| item.promoted)
    }

    fn len(&self) -> usize {
        self.libraries.len() + self.pipelines.len() + self.finishes.len() + self.prepasses.len()
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Moves any queued compiles whose object ID is in `ids` to the front of their kind's queue
    /// while preserving relative order within the promoted and remaining sets, and marks promoted
    /// finishes so they preempt unpromoted pipeline replies.
    fn promote(&mut self, ids: &[u64]) {
        for queue in [&mut self.pipelines, &mut self.finishes] {
            if queue.is_empty() {
                continue;
            }
            if queue.len() == 1 {
                if let Some(item) = queue.front_mut()
                    && ids.contains(&item.of.obj_id)
                {
                    item.promoted = true;
                }
                continue;
            }
            let mut promoted = VecDeque::with_capacity(queue.len());
            let mut rest = VecDeque::with_capacity(queue.len());
            while let Some(mut item) = queue.pop_front() {
                if ids.contains(&item.of.obj_id) {
                    item.promoted = true;
                    promoted.push_back(item);
                } else {
                    rest.push_back(item);
                }
            }
            promoted.append(&mut rest);
            *queue = promoted;
        }
    }
}

/// A context's running jobs, counted two ways.
#[derive(Default)]
struct Running {
    /// All but pre-passes, for taking turns.
    compiles: usize,
    /// Finishes and pre-passes, for the per-context limit.
    limited: usize,
}

/// What the pool's threads share.
#[derive(Default)]
struct PoolState {
    /// Each context's waiting compiles.
    queues: HashMap<u32, ContextQueue>,
    /// The contexts with compiles waiting, in the order they take turns: a context goes to the
    /// back as a compile of it is taken and as one ends.
    turns: VecDeque<u32>,
    /// Each context with work running, and how many finishes and pre-passes it may run together.
    running: HashMap<u32, Running>,
    per_context: usize,
    /// The pre-passes' makes running, and the most that run at once ([`prepass_limit`]).
    prepasses_running: usize,
    prepasses_most: usize,
    /// The compute creates and the render finishes running, every finish and pre-pass one of the
    /// two, and the most of both that run at once, whichever contexts' they are
    /// ([`driver_threads`]).
    computes: usize,
    renders: usize,
    drivers_most: usize,
    /// The last read of the host's free memory with its time ("Compute creates held to the host's
    /// free memory").
    room: Option<(MonoTime, Option<u64>)>,
    /// A thread reads the host's free memory now.
    reading: bool,
    /// Compute creates are being held back, counted once until one is taken.
    held: bool,
    /// The context that owns the scanout, whose compiles go first.
    favoured: Option<u32>,
    /// The pipeline compiles running, by object id, each with whether a waiting command buffer
    /// or create asked for it ([`CompilePool::prioritize`]): the finish one of them queues for an
    /// asked id is asked for too.
    compiling: Vec<(u64, bool)>,
    /// The pipeline creates held for their stage's fill, by object id, each with whether it was
    /// asked for as its compile ran or since ([`CompilePool::hold_create`]).
    held_creates: Vec<(u64, bool)>,
    /// The finishes running, for the log ([`CompilePool::place`]).
    finishing: Vec<CompileOf>,
    /// The pool is gone (or stopped): the threads end once nothing waits.
    closed: bool,
    /// Each compile taken, in the order taken (tests only): a thread runs a compile only after it
    /// has taken it, and one put off between the two runs its compile after a later take's.
    #[cfg(test)]
    taken: Vec<CompileOf>,
}

/// What a thread that asks for a compile does next ([`PoolState::turn`]).
enum Turn {
    /// It runs this one.
    Run(Queued),
    /// It reads the host's free memory, which the next compile's turn waits for, and asks again.
    Read,
    /// It waits: none can be taken.
    Wait,
}

/// Whether a compute create may begin beside those running ("Compute creates held to the host's
/// free memory").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Crowd {
    /// It may.
    Free,
    /// The host's free memory does not hold it.
    Held,
    /// The host's free memory is to be read first.
    Unread,
}

impl PoolState {
    /// Whether one more compute create may begin at `now`: beside no other, once the pool closed,
    /// or where the room last read, [`ROOM_FOR`] old at most, holds [`COMPUTE_MOST`] for each and
    /// [`RENDER_MOST`] for each render finish running. What the running ones took already is out of
    /// the room and counted again, as it is not known.
    fn crowd(&self, now: MonoTime) -> Crowd {
        if self.computes == 0 || self.closed {
            return Crowd::Free;
        }
        match self.room {
            Some((at, room)) if now.saturating_duration_since(at) < ROOM_FOR => {
                let need = (COMPUTE_MOST.saturating_mul(self.computes as u64 + 1))
                    .saturating_add(RENDER_MOST.saturating_mul(self.renders as u64));
                match room.is_none_or(|room| room >= need) {
                    true => Crowd::Free,
                    false => Crowd::Held,
                }
            }
            _ => Crowd::Unread,
        }
    }

    /// The compiles waiting.
    fn waiting(&self) -> usize {
        self.queues.values().map(ContextQueue::len).sum()
    }

    /// The compiles the threads run.
    fn jobs_running(&self) -> usize {
        self.running.values().map(|of| of.compiles).sum::<usize>() + self.prepasses_running
    }

    /// No queue has a job left and the last job taken has ended.
    fn idle(&self) -> bool {
        self.queues.is_empty() && self.running.is_empty()
    }

    /// The next context that can run a compile of this kind, one a thread may take where compute
    /// creates are `held` back. A finish over its context's limit must not keep an eligible job of
    /// a lower priority waiting.
    fn next_of(&self, kind: CompileKind, promoted: bool, held: bool) -> Option<u32> {
        if kind.ahead() && self.prepasses_running >= self.prepasses_most {
            return None;
        }
        let driving = self.computes + self.renders;
        if kind.limited() && driving >= self.drivers_most {
            return None;
        }
        // The scanout owner's own finishes and pre-passes do not count against the thread the
        // other contexts leave it.
        let its_own = |owner| self.running.get(&owner).map_or(0, |n| n.limited);
        let left = self.drivers_most.saturating_sub(1).max(1);
        let others_full = (self.favoured).is_some_and(|owner| driving - its_own(owner) >= left);
        let eligible = |c: &u32| {
            self.queues.get(c).is_some_and(|q| {
                if promoted {
                    q.has_promoted_finish()
                } else {
                    q.first(kind, held).is_some()
                }
            }) && (!kind.limited()
                || (!others_full || self.favoured == Some(*c))
                    && (self.running.get(c)).is_none_or(|n| n.limited < self.per_context))
        };
        self.favoured.filter(eligible).or_else(|| {
            self.turns
                .iter()
                .copied()
                .filter(eligible)
                .min_by_key(|c| self.running.get(c).map_or(0, |n| n.compiles))
        })
    }

    /// The next compile (the module doc, "Turns"): its kind, its context and its place in that
    /// context's queue. Where compute creates are `held` back, none of them but one asked for.
    fn next(&self, held: bool) -> Option<(CompileKind, u32, usize)> {
        [
            (CompileKind::Library, false),
            (CompileKind::Finish, true),
            (CompileKind::Pipeline, false),
            (CompileKind::Finish, false),
            (CompileKind::Prepass, false),
        ]
        .into_iter()
        .find_map(|(kind, promoted)| {
            let context = self.next_of(kind, promoted, held)?;
            let at = self.queues.get(&context)?.first(kind, held)?;
            Some((kind, context, at))
        })
    }

    /// What a thread that asks for a compile at `now` does: it runs the next one, or, where that
    /// is a compute create nothing asked for and the host's free memory is short, or being read,
    /// the next that is not. Where that memory is not read yet, this thread is to read it, and the
    /// state notes that it does.
    fn turn(&mut self, now: MonoTime) -> Turn {
        let mut next = self.next(false);
        let crowd = self.crowd(now);
        if crowd != Crowd::Free {
            let unheld = self.next(true);
            if next != unheld {
                if crowd == Crowd::Unread && !self.reading {
                    self.reading = true;
                    return Turn::Read;
                }
                if crowd == Crowd::Held && !self.held {
                    self.held = true;
                    held_line(self.computes, self.room);
                }
                next = unheld;
            }
        }
        (next.and_then(|next| self.take(next))).map_or(Turn::Wait, Turn::Run)
    }

    /// Takes the compile [`Self::next`] answered, and counts it running.
    fn take(&mut self, (kind, context, at): (CompileKind, u32, usize)) -> Option<Queued> {
        let queue = self.queues.get_mut(&context)?;
        let queued = queue.of(kind).remove(at)?;
        if kind == CompileKind::Pipeline {
            self.compiling.push((queued.of.obj_id, queued.promoted));
        }
        if kind == CompileKind::Finish {
            self.finishing.push(queued.of);
        }
        let emptied = queue.is_empty();
        self.turns.retain(|&c| c != context);
        if emptied {
            self.queues.remove(&context);
        } else {
            self.turns.push_back(context);
        }
        let n = self.running.entry(context).or_default();
        if kind.ahead() {
            self.prepasses_running += 1;
        } else {
            n.compiles += 1;
        }
        if kind.limited() {
            n.limited += 1;
            if queued.of.creates_compute() {
                self.computes += 1;
                self.held = false;
            } else {
                self.renders += 1;
            }
        }
        #[cfg(test)]
        self.taken.push(queued.of);
        Some(queued)
    }

    /// The compile `of` ended: its context goes to the back of the turns, behind those that
    /// waited while it ran.
    fn ended(&mut self, of: CompileOf) {
        let (context, kind) = (of.context(), of.kind);
        if kind == CompileKind::Pipeline
            && let Some(at) = self.compiling.iter().position(|&(id, _)| id == of.obj_id)
        {
            self.compiling.swap_remove(at);
        }
        if let Some(at) = self.finishing.iter().position(|&f| f == of) {
            self.finishing.swap_remove(at);
        }
        if let Some(n) = self.running.get_mut(&context) {
            if kind.ahead() {
                self.prepasses_running -= 1;
            } else {
                n.compiles -= 1;
            }
            if kind.limited() {
                n.limited -= 1;
                if of.creates_compute() {
                    self.computes -= 1;
                } else {
                    self.renders -= 1;
                }
            }
            if n.compiles == 0 && n.limited == 0 {
                self.running.remove(&context);
            }
        }
        if let Some(at) = self.turns.iter().position(|&c| c == context)
            && let Some(c) = self.turns.remove(at)
        {
            self.turns.push_back(c);
        }
    }
}

/// The pool's state, the condition its threads wait on for a compile, and its clock.
struct Shared {
    state: Mutex<PoolState>,
    waiting: Condvar,
    /// A thread waiting for the pool to empty must not take the wake of the one worker
    /// left for another context's compile.
    idle: Condvar,
    now: Now,
    room: Room,
}

/// The device's compile threads, which serve the contexts in turns (the module doc, "Turns").
pub(crate) struct CompilePool {
    shared: Arc<Shared>,
    /// Holds the threads before each compile while shut (tests only).
    #[cfg(test)]
    gate: Arc<Gate>,
}

impl CompilePool {
    /// A pool sized by the cores the host offers ([`compile_pool_threads`]): one driver thread per
    /// core on 4 cores or fewer, two at the least; 4 on 5 to 7 cores; and 3 fewer than the cores
    /// on 8 or more, [`MAX_THREADS`] at the most, so 5 to 8; and one thread more, which no driver
    /// compile takes ([`driver_threads`]). A thread the host refuses is not started; with none,
    /// compiles run where they are handed over. `now` reads the platform's monotonic clock.
    pub(crate) fn new(now: Now) -> CompilePool {
        let cores = std::thread::available_parallelism().map_or(MIN_THREADS, |n| n.get());
        let room = reims_vgpu_vulkan::os::free_memory_beside_guest;
        CompilePool::with_threads(compile_pool_threads(cores).saturating_add(1), now, room)
    }

    /// The platform's monotonic clock, as the pool reads it.
    pub(crate) fn now(&self) -> MonoTime {
        (self.shared.now)()
    }

    /// A pool of `threads` threads, those the host starts, with the exit gate's hook registered
    /// first, the device's driver loaded: the process's exit waits for a compile in progress,
    /// and no thread starts one once it began (the module doc, "At the exit").
    fn with_threads(threads: usize, now: Now, room: Room) -> CompilePool {
        exit_gate::arm();
        let shared = Arc::new(Shared {
            state: Mutex::new(PoolState::default()),
            waiting: Condvar::new(),
            idle: Condvar::new(),
            now,
            room,
        });
        #[cfg(test)]
        let gate = Arc::new(Gate::default());
        let mut started: usize = 0;
        for i in 0..threads {
            let shared = Arc::clone(&shared);
            #[cfg(test)]
            let gate = Arc::clone(&gate);
            let spawned = crate::singleton::spawn_unwaited(
                format!("{THREAD_PREFIX}{i}"),
                "the device is being made",
                move || {
                    while let Some(queued) = next_compile(&shared) {
                        #[cfg(test)]
                        gate.pass();
                        // A making of the exit gate's: the exit waits for it, and one taken
                        // after the exit began parks the thread, its compile not run.
                        let Some(_making) = exit_gate::making() else {
                            exit_gate::stay()
                        };
                        run(&shared, queued);
                    }
                },
            );
            if spawned.is_ok() {
                started += 1;
            }
        }
        let mut state = shared.state.lock();
        let drivers = driver_threads(started);
        state.drivers_most = drivers;
        state.prepasses_most = prepass_limit(drivers);
        state.per_context = drivers.saturating_sub(1).max(1);
        if started == 0 {
            log::warn!(
                "no compile thread could be started: pipelines compile where they are prepared"
            );
            state.closed = true;
        }
        drop(state);
        CompilePool {
            shared,
            #[cfg(test)]
            gate,
        }
    }

    /// Hands `job`, the compile of `of`, to the threads, or gives it back where the pool has
    /// none.
    pub(crate) fn submit(&self, of: CompileOf, job: CompileJob) -> Result<(), CompileJob> {
        self.submit_described(of, String::new(), job)
    }

    /// [`Self::submit`], with `what`, the compile's description, which its begin line and its
    /// thread's record of it name past its object (the module docs, "The compile in flight").
    pub(crate) fn submit_described(
        &self,
        of: CompileOf,
        what: String,
        job: CompileJob,
    ) -> Result<(), CompileJob> {
        let state = self.shared.state.lock();
        if state.closed {
            return Err(job);
        }
        let job: NotedJob = Box::new(move || {
            job();
            None
        });
        self.queue(state, of, what, job);
        Ok(())
    }

    /// [`Self::submit`] of `job`, which notes what it made for its end line (the module docs,
    /// "The compile in flight"), or gives it back where the pool has none.
    pub(crate) fn submit_noted(&self, of: CompileOf, job: NotedJob) -> Result<(), NotedJob> {
        let state = self.shared.state.lock();
        if state.closed {
            return Err(job);
        }
        self.queue(state, of, String::new(), job);
        Ok(())
    }

    /// `job`, the compile of `of` described as `what`, queued for the threads under `state`.
    fn queue(
        &self,
        mut state: MutexGuard<'_, PoolState>,
        of: CompileOf,
        what: String,
        job: NotedJob,
    ) {
        let context = of.context();
        let ahead = state.waiting();
        let handed = (self.shared.now)();
        // The finish of a pipeline compile running that was asked for goes with the finishes
        // asked for, behind those queued before it, and so does the make again of a held create
        // with the pipeline compiles asked for.
        let promoted = match of.kind {
            CompileKind::Finish => {
                (state.compiling.iter()).any(|&(id, asked)| asked && id == of.obj_id)
            }
            CompileKind::Pipeline => {
                let held = state
                    .held_creates
                    .iter()
                    .position(|&(id, _)| id == of.obj_id);
                held.is_some_and(|at| state.held_creates.swap_remove(at).1)
            }
            CompileKind::Library | CompileKind::Prepass | CompileKind::Guess => false,
        };
        let queue = state.queues.entry(context).or_default();
        let joins = queue.is_empty();
        let waiting = queue.of(of.kind);
        let at = match promoted {
            true => waiting.iter().take_while(|queued| queued.promoted).count(),
            false => waiting.len(),
        };
        waiting.insert(
            at,
            Queued {
                of,
                what,
                job,
                handed,
                ahead,
                promoted,
            },
        );
        if joins {
            state.turns.push_back(context);
        }
        drop(state);
        trace::event("cmphand", &[of.obj_id]);
        self.shared.waiting.notify_one();
    }

    /// Context `context` owns the scanout: its compiles go first. A change is logged.
    pub(crate) fn favour(&self, context: u32) {
        let mut state = self.shared.state.lock();
        if state.favoured != Some(context) {
            state.favoured = Some(context);
            log::debug!(
                target: LOG_TARGET,
                "context {context} owns the scanout: its compiles go first"
            );
        }
    }

    /// Context `context` closed: it owns the scanout no longer.
    pub(crate) fn context_closed(&self, context: u32) {
        let mut state = self.shared.state.lock();
        if state.favoured == Some(context) {
            state.favoured = None;
        }
    }

    /// Moves any queued pipeline compiles or finishes for `ids` ahead of speculative ones in their
    /// context's queue when a command buffer or pointer state waits on them. An id whose pipeline
    /// compile is still queued or running is remembered until that compile ends, so the finish it
    /// queues goes ahead too. One whose create is held for its stage's fill
    /// ([`Self::hold_create`]) is remembered until its make again is queued, which then goes ahead,
    /// and its finish after it.
    pub(crate) fn prioritize(&self, ids: &[u64]) {
        if ids.is_empty() {
            return;
        }
        let mut state = self.shared.state.lock();
        for queue in state.queues.values_mut() {
            queue.promote(ids);
        }
        let PoolState {
            compiling,
            held_creates,
            ..
        } = &mut *state;
        for (id, asked) in compiling.iter_mut().chain(held_creates) {
            *asked |= ids.contains(id);
        }
        // One held back for the host's memory may go now.
        let beside = state.computes > 0;
        drop(state);
        if beside {
            self.shared.waiting.notify_all();
        }
    }

    /// The create of pipeline `id`, whose compile runs on the calling thread, is held for its
    /// stage's fill: whether it was asked for ([`Self::prioritize`]) is remembered past that
    /// compile, until its make again is handed over or it is let go of
    /// ([`Self::let_go_of_create`]). Before the fill's end is asked for, which may come at once.
    pub(crate) fn hold_create(&self, id: u64) {
        let mut state = self.shared.state.lock();
        // None runs on a thread of the pool's where the pool has none, and nothing is queued then.
        if let Some(&held) = state.compiling.iter().find(|&&(of, _)| of == id) {
            state.held_creates.push(held);
        }
    }

    /// The held create of pipeline `id` is let go of, its make not made again.
    pub(crate) fn let_go_of_create(&self, id: u64) {
        let mut state = self.shared.state.lock();
        if let Some(at) = state.held_creates.iter().position(|&(of, _)| of == id) {
            state.held_creates.swap_remove(at);
        }
    }

    /// Where the compile of pipeline `id` stands now, for the log of a wait for it ([`OpenWait`]).
    pub(crate) fn place(&self, id: u64) -> String {
        let state = self.shared.state.lock();
        if let Some(of) = state.finishing.iter().find(|of| of.obj_id == id) {
            let kind = if of.compute { "compute" } else { "render" };
            return format!("the driver makes its {kind} pipeline");
        }
        if state.compiling.iter().any(|&(of, _)| of == id) {
            return "its functions are translated".to_owned();
        }
        let its = |queue: &VecDeque<Queued>| queue.iter().any(|q| q.of.obj_id == id);
        let running = state.computes + state.renders;
        let held = if state.held {
            ", compute ones held for the host's memory"
        } else {
            ""
        };
        if state.queues.values().any(|q| its(&q.finishes)) {
            return format!("its turn at the driver, which makes {running} others{held}");
        }
        if state.queues.values().any(|q| its(&q.pipelines)) {
            return format!("its translation's turn, {} running", state.compiling.len());
        }
        "a compile outside the process, or its store".to_owned()
    }

    /// The context that owns the scanout, whose compiles go first ([`Self::favour`]); `None`
    /// before its first present.
    pub(crate) fn favoured(&self) -> Option<u32> {
        self.shared.state.lock().favoured
    }

    /// The context of each compile the threads took, in the order taken (tests only).
    #[cfg(test)]
    fn taken(&self) -> Vec<u32> {
        (self.shared.state.lock().taken.iter())
            .map(|of| of.context())
            .collect()
    }

    /// The pipeline of each finish the threads took, in the order taken, and whether the host's
    /// free memory holds it back as a compute one (tests only).
    #[cfg(test)]
    pub(crate) fn finishes_taken(&self) -> Vec<(u64, bool)> {
        (self.shared.state.lock().taken.iter())
            .filter(|of| of.kind == CompileKind::Finish)
            .map(|of| (of.obj_id, of.creates_compute()))
            .collect()
    }

    /// The pipeline of each pipeline compile the threads took, in the order taken (tests only).
    #[cfg(test)]
    pub(crate) fn pipelines_taken(&self) -> Vec<u64> {
        (self.shared.state.lock().taken.iter())
            .filter(|of| of.kind == CompileKind::Pipeline)
            .map(|of| of.obj_id)
            .collect()
    }

    /// The creates held for their stage's fill, each with whether it was asked for (tests only).
    #[cfg(test)]
    pub(crate) fn held_creates(&self) -> Vec<(u64, bool)> {
        self.shared.state.lock().held_creates.clone()
    }

    /// The driver compiles the pool runs at once ([`driver_threads`]; tests only).
    #[cfg(test)]
    pub(crate) fn driver_threads(&self) -> usize {
        self.shared.state.lock().drivers_most
    }

    /// Shuts the gate: the threads hold before their next compile (tests only).
    #[cfg(test)]
    pub(crate) fn hold(&self) {
        self.gate.set(false);
    }

    /// Opens the gate (tests only).
    #[cfg(test)]
    pub(crate) fn release(&self) {
        self.gate.set(true);
    }

    /// What opens the gate as [`Self::release`] does, once the pool is gone too (tests only).
    #[cfg(test)]
    pub(crate) fn opener(&self) -> impl Fn() + Send + Sync + 'static {
        let gate = Arc::clone(&self.gate);
        move || gate.set(true)
    }

    /// Lets the threads go: every compile from then on runs where it is handed over, as with a
    /// pool no thread started for (tests only).
    #[cfg(test)]
    pub(crate) fn stop(&self) {
        self.close();
    }

    /// Waits until all queued and running compile jobs have finished (tests only).
    #[cfg(test)]
    pub(crate) fn wait_idle(&self) {
        let mut state = self.shared.state.lock();
        while !state.idle() {
            self.shared.idle.wait(&mut state);
        }
    }

    /// Waits until every compile queued or running has ended, `within` at most on the platform's
    /// clock. Err: how many had not.
    pub(crate) fn wait_idle_within(&self, within: Duration) -> Result<(), usize> {
        let from = self.now();
        let mut state = self.shared.state.lock();
        while !state.idle() {
            if self.now().saturating_duration_since(from) >= within {
                return Err(state.waiting() + state.jobs_running());
            }
            self.shared.idle.wait_for(&mut state, IDLE_LOOK);
        }
        Ok(())
    }

    /// Ends the threads once nothing waits; later compiles run where they are handed over.
    fn close(&self) {
        self.shared.state.lock().closed = true;
        self.shared.waiting.notify_all();
    }
}

impl Drop for CompilePool {
    fn drop(&mut self) {
        self.close();
    }
}

/// The next compile for a thread, waiting for one; `None` once the pool is closed and nothing
/// waits. Where the next is a compute create that waits for the host's free memory to be read,
/// this thread reads it, the pool's lock let go of meanwhile; where the memory is short, the end
/// of a create running wakes the threads.
fn next_compile(shared: &Shared) -> Option<Queued> {
    let mut state = shared.state.lock();
    loop {
        match state.turn((shared.now)()) {
            Turn::Run(queued) => return Some(queued),
            Turn::Read => {
                drop(state);
                let room = (shared.room)();
                state = shared.state.lock();
                state.reading = false;
                state.room = Some(((shared.now)(), room));
                // Those that found it being read ask again.
                shared.waiting.notify_all();
            }
            Turn::Wait if state.closed => return None,
            Turn::Wait => shared.waiting.wait(&mut state),
        }
    }
}

/// Counts a time compute creates were held back beside `running` others for the host's free
/// memory, as last read, and logs it, the first of the process at info.
fn held_line(running: usize, room: Option<(MonoTime, Option<u64>)>) {
    reims_vgpu_vulkan::answer::count_kind(HELD_FOR_ROOM);
    let free = room.and_then(|(_, room)| room).unwrap_or(0) >> 20;
    log::info!(
        target: LOG_TARGET, kind:% = HELD_FOR_ROOM;
        "the host has {free} MiB free: compute pipelines nothing waits for yet are made after the \
         {running} the driver compiles now"
    );
}

/// What a compile of `kind` is called in its lines.
fn kind_name(kind: CompileKind) -> &'static str {
    match kind {
        CompileKind::Library => "library",
        CompileKind::Pipeline => "pipeline",
        CompileKind::Finish => "pipeline finish",
        CompileKind::Prepass => "command buffer's dispatch made ahead",
        CompileKind::Guess => "pipeline's guess at a later create",
    }
}

/// A compile's text: its context, kind and object, then `what` where it has one.
fn in_flight_text(of: CompileOf, what: &str) -> String {
    let mut text = format!(
        "context {}'s {} {:#x}",
        of.context(),
        kind_name(of.kind),
        of.obj_id
    );
    if !what.is_empty() {
        text.push_str(": ");
        text.push_str(what);
    }
    text
}

/// A compile a thread took ([`run`]), running until this drops, its job returned or unwound: it
/// counts as ended then, so the threads take what either limit held back, and a wait for the
/// pool's idle ([`CompilePool::wait_idle_within`]) ends.
struct Taken<'a> {
    shared: &'a Shared,
    of: CompileOf,
}

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        let idle = {
            let mut state = self.shared.state.lock();
            state.ended(self.of);
            state.idle()
        };
        // Other workers can take a job held back by either limit.
        self.shared.waiting.notify_all();
        if idle {
            self.shared.idle.notify_all();
        }
    }
}

/// Runs a compile the pool took: logs its begin and keeps its record while it runs (the module
/// docs, "The compile in flight"), logs its wait and its run time, and hands its run time to the OS
/// layer (the module docs, "After a make").
fn run(shared: &Shared, queued: Queued) {
    let Queued {
        of,
        what,
        job,
        handed,
        ahead,
        promoted: _,
    } = queued;
    let taken = Taken { shared, of };
    let started = (shared.now)();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    log::debug!(
        target: LOG_TARGET,
        "{}: begins after waiting {:.1} ms{}{what}",
        in_flight_text(of, ""),
        ms(started.saturating_duration_since(handed)),
        if what.is_empty() { "" } else { ": " },
    );
    let text = in_flight_text(of, &what);
    trace::event("cmpstart", &[of.obj_id]);
    let in_flight = InFlight::set(&text);
    let made = job();
    drop(in_flight);
    trace::event("cmpend", &[of.obj_id]);
    let ended = (shared.now)();
    log::debug!(
        target: LOG_TARGET,
        "context {}'s {} {:#x}: waited {:.1} ms, {ahead} compiles waiting when handed over; \
         compiled in {:.1} ms{}",
        of.context(),
        kind_name(of.kind),
        of.obj_id,
        ms(started.saturating_duration_since(handed)),
        ms(ended.saturating_duration_since(started)),
        made.map_or_else(String::new, |made| format!("; {made}")),
    );
    drop(taken);
    reims_vgpu_vulkan::os::make_ended(ended.saturating_duration_since(started));
}

/// Logs, where the compile lines are on ([`made_line_on`]), a command buffer's wait on its lane
/// for the pipelines `named` that were pending as it was begun ([`Pending::wait_on_lane`]): how
/// long it waited, `waited`, and for which (the module docs, "The compile in flight").
pub(crate) fn lane_waited(named: &[u64], waited: Duration) {
    log::debug!(target: LOG_TARGET, "{}", lane_wait_line(named, waited));
}

/// The line of a command buffer's wait on its lane ([`lane_waited`]): its milliseconds to a
/// tenth, then the pipelines it waited for by their ids.
fn lane_wait_line(named: &[u64], waited: Duration) -> String {
    let ids: Vec<String> = named.iter().map(|id| format!("{id:#x}")).collect();
    format!(
        "a command buffer waited {:.1} ms on its lane for pipelines {}",
        waited.as_secs_f64() * 1e3,
        ids.join(", ")
    )
}

/// A gate the tests shut to hold every compile.
#[cfg(test)]
#[derive(Default)]
struct Gate {
    shut: Mutex<bool>,
    opened: Condvar,
}

#[cfg(test)]
impl Gate {
    fn set(&self, open: bool) {
        *self.shut.lock() = !open;
        self.opened.notify_all();
    }

    fn pass(&self) {
        let mut shut = self.shut.lock();
        while *shut {
            self.opened.wait(&mut shut);
        }
    }
}

/// A pipeline create's ticket ([`Pending::begin`]): its pipeline's id, and a number no other
/// create of the device's life takes, across destroys, closes, contexts given their number again
/// and resets. Its compile's [`Pending::live`] and [`Pending::finish`] name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ticket {
    /// The pipeline's id.
    obj_id: u64,
    /// The create's number, from 0 in the order the device's creates began.
    n: u64,
}

/// A pending pipeline's newest create, as [`Pending`] keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Create {
    /// Whether a destroy or a close cancelled it.
    cancelled: bool,
    /// Its ticket's number.
    n: u64,
    /// Whether a pipeline of its content lived as it began ([`MadeKeys`]).
    made_before: bool,
}

/// The contents of the render pipelines that were made whole and still live, by their creates'
/// keys (`decode::pipeline_key`), which name every byte of a create's descriptor, its functions
/// and their constants among them, and its libraries by their content.
///
/// An app may create a state again for each use of it, as Apple's OpenGL renderer does for each
/// copy between textures; the platform makes nothing for one whose equal lives. So a buffer that
/// names such a state is not held as one that waits for a compile is ([`Pending::compiles`]).
///
/// Every live pipeline of a content holds the content's one token
/// ([`RenderPipeline::hold`](reims_vgpu_vulkan::core::platform::resource::RenderPipeline::hold)),
/// a command buffer that set the pipeline lengthening its life to its completion; the set holds
/// none, so a content whose last pipeline went is no longer in it. A create that was refused,
/// whose finish failed or has not ended, whose create carries no key, or of a compute pipeline,
/// whose dispatches make pipelines of their own, is never in it.
#[derive(Default)]
struct MadeKeys {
    /// Each content's token.
    tokens: HashMap<PipelineKey, Weak<()>>,
    /// The size at which an insert next drops the entries whose pipelines all went.
    sweep_at: usize,
}

impl MadeKeys {
    /// The least [`Self::sweep_at`].
    const SWEEP: usize = 256;

    /// The token of the content `key`, made where none of its pipelines lives.
    fn token(&mut self, key: PipelineKey) -> Arc<()> {
        if let Some(token) = self.tokens.get(&key).and_then(Weak::upgrade) {
            return token;
        }
        if self.tokens.len() >= self.sweep_at.max(Self::SWEEP) {
            self.tokens.retain(|_, token| token.strong_count() > 0);
            self.sweep_at = 2 * self.tokens.len();
        }
        let token = Arc::new(());
        self.tokens.insert(key, Arc::downgrade(&token));
        token
    }

    /// Whether a pipeline of the content `key` lives.
    fn lives(&self, key: &PipelineKey) -> bool {
        (self.tokens.get(key)).is_some_and(|token| token.strong_count() > 0)
    }
}

/// The pipelines being compiled, by id: each id's newest create, by its ticket ([`Ticket`]), and
/// whether a destroy or a close cancelled it; the device's reset forgets them all.
///
/// A create begun under an id whose older create is still compiling takes the id's entry: a
/// context given its number again after its close, whose process makes the same ids, or a
/// destroy and a create again. The older compile's ticket is then gone: its store stores
/// nothing ([`Self::live`]) and removes nothing ([`Self::finish`]), and what names the id waits
/// for the newest create's store, as the guest's order of the creates has it.
#[derive(Default)]
pub(crate) struct Pending {
    /// Each pending id's newest create.
    ids: Mutex<HashMap<u64, Create>>,
    /// The contents of the pipelines made and living.
    made: Mutex<MadeKeys>,
    /// Set under the lock before the first insert, cleared there after the last removal.
    /// A create and a later destroy of its id run in order on the context's lane, even
    /// when a queue's thread helps it. So the destroy cannot read an empty table from
    /// before the create. A destroy racing the first insert can go before the set or
    /// take the lock and see what the create left.
    nonempty: AtomicBool,
    /// The creates begun so far: the next create's ticket's number.
    tickets: AtomicU64,
    /// The resets begun ([`Self::resetting`]) and not yet carried out ([`Self::reset`]) or ended
    /// ([`Self::resetting_ends`]): the control thread's and the host's settle's, which nest.
    resetting: AtomicU32,
    /// Notified as each pending pipeline is done or cancelled, and at a reset.
    done: Condvar,
    /// What waits for each pending pipeline with no thread of its own, by the pipeline's id
    /// ([`Self::on_end`]): put in and taken out under `ids`, and called outside it.
    awaits: Mutex<HashMap<u64, Vec<OnEnd>>>,
    /// The awaits not yet called through ([`Self::awaited`]).
    awaited: AtomicU32,
}

/// What an await runs once its pipeline is no longer pending ([`Pending::on_end`]): on the thread
/// that ended the wait, and waiting for nothing.
pub(crate) type OnEnd = Box<dyn FnOnce() + Send>;

impl Pending {
    /// `obj_id` is being compiled, its create of key `key`, where it has one: its create's
    /// ticket, which its [`Self::live`] and [`Self::finish`] name. The create takes the id's entry
    /// from any older one still compiling.
    pub(crate) fn begin(&self, obj_id: u64, key: Option<&PipelineKey>) -> Ticket {
        let made_before = key.is_some_and(|key| self.made.lock().lives(key));
        let mut ids = self.ids.lock();
        let n = self.tickets.fetch_add(1, Ordering::Relaxed);
        if ids.is_empty() {
            self.nonempty.store(true, Ordering::Release);
        }
        let create = Create {
            cancelled: false,
            n,
            made_before,
        };
        ids.insert(obj_id, create);
        Ticket { obj_id, n }
    }

    /// What a render pipeline whose make has ended, its create of key `key`, is to hold as long as
    /// it lives, so an equal create begun meanwhile is known for one ([`MadeKeys`]).
    pub(crate) fn made(&self, key: PipelineKey) -> Arc<()> {
        self.made.lock().token(key)
    }

    /// Whether a pipeline made of a create of key `key` lives ([`MadeKeys`]).
    pub(crate) fn made_lives(&self, key: &PipelineKey) -> bool {
        self.made.lock().lives(key)
    }

    /// An `OBJECT_DESTROY` of `obj_id`: the id's newest create's pipeline is not stored when its
    /// compile ends, and no command buffer waits for it. Whether one was pending.
    pub(crate) fn cancel(&self, obj_id: u64) -> bool {
        if !self.nonempty.load(Ordering::Acquire) {
            return false;
        }
        let mut ids = self.ids.lock();
        if let Some(create) = ids.get_mut(&obj_id)
            && !create.cancelled
        {
            create.cancelled = true;
            let ended = self.awaits.lock().remove(&obj_id);
            drop(ids);
            self.done.notify_all();
            self.end(ended);
            return true;
        }
        false
    }

    /// Calls `then` once pipeline `obj_id` is not pending or is cancelled: here where it is so
    /// now, else at its newest create's store or refusal ([`Self::finish`]), at its destroy
    /// ([`Self::cancel`]) or at its context's close ([`Self::cancel_context`]), on that thread,
    /// which holds the reset's gate at a store and at a destroy. The device's reset drops it
    /// uncalled, what it would answer being dropped too. An older create of the id still
    /// compiling ends no await: its ticket is gone. No thread waits meanwhile, however many
    /// awaits there are.
    pub(crate) fn on_end(&self, obj_id: u64, then: OnEnd) {
        let ids = self.ids.lock();
        if !uncancelled(&ids, obj_id) {
            drop(ids);
            then();
            return;
        }
        self.awaited.fetch_add(1, Ordering::AcqRel);
        self.awaits.lock().entry(obj_id).or_default().push(then);
    }

    /// How many awaits ([`Self::on_end`]) are still to be called, or are being called.
    pub(crate) fn awaited(&self) -> u32 {
        self.awaited.load(Ordering::Acquire)
    }

    /// Calls the awaits `ended`, those of pipelines no longer pending, with no lock of the
    /// table's held.
    fn end(&self, ended: impl IntoIterator<Item = Vec<OnEnd>>) {
        for then in ended.into_iter().flatten() {
            then();
            self.awaited.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Context `context`'s close: none of its pending pipelines is stored, and no command buffer
    /// waits for one.
    pub(crate) fn cancel_context(&self, context: u32) {
        let of_context = |id: u64| id >> RGFX_CONTEXT_OBJ_ID_SHIFT == u64::from(context);
        let mut ids = self.ids.lock();
        for (&id, create) in ids.iter_mut() {
            if of_context(id) {
                create.cancelled = true;
            }
        }
        let ended: Vec<Vec<OnEnd>> = (self.awaits.lock())
            .extract_if(|&id, _| of_context(id))
            .map(|(_, ended)| ended)
            .collect();
        drop(ids);
        self.done.notify_all();
        self.end(ended);
    }

    /// The device's reset begins: every command buffer's wait on its lane ([`Self::wait_on_lane`])
    /// ends, and one that begins before the reset is carried out ([`Self::reset`]) ends at once,
    /// so the lanes' jobs let go of the reset's gate with no compile waited for. The host's settle
    /// begins one too, which it ends itself ([`Self::resetting_ends`]): waits wait again once
    /// each begun has been carried out or ended.
    pub(crate) fn resetting(&self) {
        let ids = self.ids.lock();
        self.resetting.fetch_add(1, Ordering::AcqRel);
        drop(ids);
        self.done.notify_all();
    }

    /// The device's reset: no pipeline pending is stored, a command buffer waiting on one goes on,
    /// and a compile begun before it, its ticket gone, neither stores its pipeline nor ends the
    /// wait of one begun after it under the same id. It carries out the reset its
    /// [`Self::resetting`] began.
    pub(crate) fn reset(&self) {
        let mut ids = self.ids.lock();
        ids.clear();
        self.nonempty.store(false, Ordering::Release);
        self.ends_one();
        let dropped = std::mem::take(&mut *self.awaits.lock());
        drop(ids);
        self.done.notify_all();
        for ended in dropped.into_values() {
            let count = u32::try_from(ended.len()).unwrap_or(u32::MAX);
            drop(ended);
            self.awaited.fetch_sub(count, Ordering::AcqRel);
        }
    }

    /// The host's settle that began a reset ([`Self::resetting`]) has ended it with nothing
    /// forgotten: the pipelines pending stay so, for the control thread's reset to forget.
    pub(crate) fn resetting_ends(&self) {
        let ids = self.ids.lock();
        self.ends_one();
        drop(ids);
        self.done.notify_all();
    }

    /// One reset begun ([`Self::resetting`]) has been carried out or ended, under the table's lock.
    fn ends_one(&self) {
        let ended =
            (self.resetting).try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
        debug_assert!(ended.is_ok(), "a reset's end with none begun");
    }

    /// Whether `obj_id` is pending, cancelled or not: its newest create's compile, begun since the
    /// device's last reset, has not been stored or let go of.
    #[cfg(test)]
    pub(crate) fn is_pending(&self, obj_id: u64) -> bool {
        self.ids.lock().contains_key(&obj_id)
    }

    /// How many pipelines are pending and not cancelled. Each is to be stored, and the guest may
    /// wait for its create's reply: also where its compile is out of the pool, held until its
    /// stage's fill ends (`GraphicsControl::compile`).
    pub(crate) fn to_store(&self) -> usize {
        let ids = self.ids.lock();
        ids.values().filter(|create| !create.cancelled).count()
    }

    /// Whether the compiled pipeline of the create `ticket` is to be stored: the create is its
    /// id's newest, pending, and not cancelled.
    pub(crate) fn live(&self, ticket: Ticket) -> bool {
        (self.ids.lock().get(&ticket.obj_id))
            .is_some_and(|create| !create.cancelled && create.n == ticket.n)
    }

    /// The compile of the create `ticket` is done (and its pipeline stored, where it is live):
    /// its id's entry goes where the create is still its id's newest, and its waiters go on.
    pub(crate) fn finish(&self, ticket: Ticket) {
        let mut ids = self.ids.lock();
        let mut ended = None;
        if (ids.get(&ticket.obj_id)).is_some_and(|create| create.n == ticket.n) {
            ids.remove(&ticket.obj_id);
            if ids.is_empty() {
                self.nonempty.store(false, Ordering::Release);
            }
            ended = self.awaits.lock().remove(&ticket.obj_id);
        }
        drop(ids);
        self.done.notify_all();
        self.end(ended);
    }

    /// Whether the command buffer `message` names no pending pipeline but ones whose equal lived
    /// as their creates began, which nothing is compiled for ([`MadeKeys`]), answered waiting for
    /// nothing and allocating nothing: false where another thread holds the table.
    pub(crate) fn no_compile_named_by(&self, message: &[u8]) -> bool {
        let Some(ids) = self.ids.try_lock() else {
            return false;
        };
        let known = |id: u64| ids.get(&id).is_none_or(|create| create.made_before);
        ids.is_empty() || pipelines_named(message).all(known)
    }

    /// Whether any of the pipelines `named`, those a command buffer named that were pending
    /// ([`Self::named_by`]), is still to be compiled: pending, not cancelled, and none of its
    /// content lived as its create began ([`MadeKeys`]).
    pub(crate) fn compiles(&self, named: &[u64]) -> bool {
        if named.is_empty() {
            return false;
        }
        let ids = self.ids.lock();
        let compiles = |create: &Create| !create.cancelled && !create.made_before;
        named.iter().any(|id| ids.get(id).is_some_and(compiles))
    }

    /// Whether the ops `ops` of a command buffer's piece name a pipeline that is pending, one whose
    /// equal lived as its create began among them.
    pub(crate) fn named_in(&self, ops: &[u8]) -> bool {
        let ids = self.ids.lock();
        !ids.is_empty() && pipelines_in(ops).any(|id| ids.contains_key(&id))
    }

    /// The pipelines the command buffer `message` names that are pending and not cancelled, each
    /// once: those its walk waits for ([`Self::wait_on_lane`]). Empty, allocating nothing, where
    /// none is pending.
    pub(crate) fn named_by(&self, message: &[u8]) -> Vec<u64> {
        let ids = self.ids.lock();
        if ids.is_empty() {
            return Vec::new();
        }
        let mut named: Vec<u64> = pipelines_named(message)
            .filter(|&id| uncancelled(&ids, id))
            .collect();
        named.sort_unstable();
        named.dedup();
        named
    }

    /// Waits, on a command buffer's lane, until none of the pipelines `named` is pending and not
    /// cancelled, or the device's reset begins ([`Self::resetting`]).
    /// A wait that stands is said in the log, with where that compile stands in `pool`.
    pub(crate) fn wait_on_lane(&self, named: &[u64], pool: &CompilePool) {
        let mut open = OpenWait::new("compile");
        let mut ids = self.ids.lock();
        while self.resetting.load(Ordering::Acquire) == 0
            && let Some(&id) = named.iter().find(|&&id| uncancelled(&ids, id))
        {
            if open.sleep(&self.done, &mut ids) {
                MutexGuard::unlocked(&mut ids, || {
                    let place = pool.place(id);
                    open.say(format!(
                        "a command buffer waits for pipeline {id:#x}: {place}"
                    ));
                });
            }
        }
    }
}

/// Whether `id` is pending in `ids`, a [`Pending`]'s, and not cancelled.
fn uncancelled(ids: &HashMap<u64, Create>, id: u64) -> bool {
    ids.get(&id).is_some_and(|create| !create.cancelled)
}

impl Pending {
    /// Waits until none of the pipelines `named` is pending.
    pub(crate) fn wait_for_ids(&self, named: &[u64]) {
        let mut open = OpenWait::new("compile-ring-0");
        let mut ids = self.ids.lock();
        while let Some(id) = named.iter().find(|id| ids.contains_key(id)) {
            open.wait(&self.done, &mut ids, |_| {
                format!("a command on ring 0 waits for pipeline {id:#x} to be compiled")
            });
        }
    }

    /// Waits until no pipeline of those `named` answers of the ids pending now is pending,
    /// promoting any queued finishes for them first, where any is pending: `named` is asked only
    /// then, with no lock held, as it reads the guest's slots (an `ICB_SLOTS`'s or an
    /// `ICB_SLOTS_IN_PAGES`'s, up to 2.4 MiB for a buffer of 16384 commands).
    pub(crate) fn wait_for_named(
        &self,
        pool: &CompilePool,
        named: impl FnOnce(HashSet<u64>) -> Vec<u64>,
    ) {
        let pending: HashSet<u64> = self.ids.lock().keys().copied().collect();
        if pending.is_empty() {
            return;
        }
        let ids = named(pending);
        pool.prioritize(&ids);
        self.wait_for_ids(&ids);
    }

    /// Waits until no pipeline the `ICB_WRITE` `message`'s records set is pending, promoting any
    /// queued finishes for them first.
    pub(crate) fn wait_for_icb_write(&self, pool: &CompilePool, message: &[u8]) {
        if self.ids.lock().is_empty() {
            return;
        }
        let named = icb_write_pipelines(message);
        pool.prioritize(&named);
        self.wait_for_ids(&named);
    }
}

/// The pipeline a `PIPELINE_AWAIT` message asks after; `None` for one too short.
pub(crate) fn awaited_pipeline(message: &[u8]) -> Option<u64> {
    let (ask, _) = RgfxPipelineAwait::read_from_prefix(message).ok()?;
    Some(ask.obj_id)
}

/// The pipelines an `ICB_WRITE` message's records set, nil left out. The walk stops at a record
/// it cannot step past, as the decoder does.
pub(crate) fn icb_write_pipelines(message: &[u8]) -> Vec<u64> {
    let mut named = Vec::new();
    let Ok((write, _)) = RgfxIcbWrite::read_from_prefix(message) else {
        return named;
    };
    let end = (write.header.size as usize).min(message.len());
    let mut at = size_of::<RgfxIcbWrite>();
    while let Some(rest) = message.get(at..end) {
        let Ok((rec, body)) = RgfxIcbRecord::read_from_prefix(rest) else {
            break;
        };
        let len = usize::from(rec.size);
        if len < size_of::<RgfxIcbRecord>() || len % 8 != 0 || len > rest.len() {
            break;
        }
        if (rec.op == RGFX_ICB_OP_RENDER_PIPELINE || rec.op == RGFX_ICB_OP_COMPUTE_PIPELINE)
            && let Ok((pipeline, _)) = RgfxIcbObject::read_from_prefix(body)
            && pipeline.obj_id != 0
        {
            named.push(pipeline.obj_id);
        }
        at += len;
    }
    named
}

/// The pipelines a `COMMAND_BUFFER` message's ops name, read in place, allocating nothing: each
/// `SET_RENDER_PIPELINE_STATE` and `SET_COMPUTE_PIPELINE_STATE`'s, nil left out. The walk stops at
/// an op it cannot step past; the decoder refuses such a stream itself.
fn pipelines_named(message: &[u8]) -> impl Iterator<Item = u64> + '_ {
    let ops = RgfxCommandBuffer::read_from_prefix(message)
        .ok()
        .and_then(|(cb, _)| {
            let start = RGFX_COMMAND_BUFFER_OPS_OFFSET as usize;
            let end = usize::try_from(cb.op_bytes)
                .ok()
                .and_then(|n| start.checked_add(n))
                .map_or(message.len(), |end| end.min(message.len()));
            message.get(start..end)
        });
    pipelines_in(ops.unwrap_or_default())
}

/// [`pipelines_named`]'s, of an op stream.
fn pipelines_in(ops: &[u8]) -> impl Iterator<Item = u64> + '_ {
    let mut at = 0;
    std::iter::from_fn(move || {
        loop {
            let op = ops.get(at..)?;
            let (header, _) = RgfxOpHeader::read_from_prefix(op).ok()?;
            let len = header.len as usize;
            if len < RGFX_OP_BODY_OFFSET as usize || !len.is_multiple_of(8) || len > op.len() {
                return None;
            }
            let body = &op[RGFX_OP_BODY_OFFSET as usize..len];
            at += len;
            let pipeline = match header.tag {
                RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE => {
                    RgfxOpSetPipelineState::read_from_prefix(body)
                        .ok()
                        .map(|(m, _)| m.pipeline_obj_id)
                }
                RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE => {
                    RgfxOpSetPipelineState::read_from_prefix(body)
                        .ok()
                        .map(|(m, _)| m.pipeline_obj_id)
                }
                _ => None,
            };
            if let Some(id) = pipeline.filter(|&id| id != 0) {
                return Some(id);
            }
        }
    })
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)] // test scaffolding: real-time waits for the pool's threads
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::time::Instant;

    use super::*;

    /// A pool of `threads` threads on the host's monotonic time, on a host with ample memory.
    fn pool(threads: usize) -> CompilePool {
        pool_in(threads, || Some(u64::MAX))
    }

    /// A pool of `threads` threads on a host whose free memory `room` answers.
    fn pool_in(threads: usize, room: Room) -> CompilePool {
        let now: Now = Box::new(|| MonoTime::from_nanos(since_start()));
        CompilePool::with_threads(threads, now, room)
    }

    /// Six of each driver create: a compute pipeline's finish, a dispatch made ahead, and a render
    /// pipeline's finish.
    fn six_creates() -> [[CompileOf; 6]; 3] {
        let of = |kind| CompileOf::new(kind, 0);
        [
            [of(CompileKind::Finish).of_compute(true); 6],
            [of(CompileKind::Prepass); 6],
            [of(CompileKind::Finish).of_compute(false); 6],
        ]
    }

    /// That `want` of `compiles`, each for a context of its own, ran at once on eight driver
    /// threads of a host whose free memory `room` answers, and never more. Each ran. Each waits
    /// until `want` run beside each other, however late a loaded host starts the last thread, and
    /// 40 ms from then, in which one too many would show.
    #[track_caller]
    fn assert_most_at_once(compiles: &[CompileOf], room: Room, want: usize) {
        let pool = pool_in(9, room);
        let counts = Arc::new((
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ));
        // None runs before all are queued.
        pool.hold();
        for (n, &of) in compiles.iter().enumerate() {
            let counts = Arc::clone(&counts);
            let job: CompileJob = Box::new(move || {
                let (running, most, ran) = &*counts;
                most.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                let late = Instant::now() + Duration::from_secs(10);
                while most.load(Ordering::SeqCst) < want && Instant::now() < late {
                    std::thread::sleep(Duration::from_millis(1));
                }
                std::thread::sleep(Duration::from_millis(40));
                running.fetch_sub(1, Ordering::SeqCst);
                ran.fetch_add(1, Ordering::SeqCst);
            });
            let obj_id = obj(u32::try_from(n + 1).unwrap(), 1);
            assert!(pool.submit(CompileOf { obj_id, ..of }, job).is_ok());
        }
        pool.release();
        pool.wait_idle();
        assert_eq!(counts.2.load(Ordering::SeqCst), compiles.len(), "each ran");
        assert_eq!(counts.1.load(Ordering::SeqCst), want, "at once");
    }

    /// Compute creates run side by side only as the host's free memory holds them: one at a time
    /// with room for one, two with room for two, and all of them, as the pool's own limits let
    /// them, with ample room and where the OS answers none, as a pool that never looked (the
    /// module doc, "Compute creates held to the host's free memory")
    #[test]
    fn compute_creates_run_side_by_side_as_the_host_s_memory_holds_them() {
        let [finishes, ahead, _] = six_creates();
        for six in [finishes, ahead] {
            assert_most_at_once(&six, || Some(2 * COMPUTE_MOST - 1), 1);
            assert_most_at_once(&six, || Some(2 * COMPUTE_MOST), 2);
            assert_most_at_once(&six, || Some(u64::MAX), 6);
            assert_most_at_once(&six, || None, 6);
        }
    }

    /// With no memory free, six render finishes run together and six compute creates one at a time:
    /// a guest's first boot queues hundreds of render pipelines
    #[test]
    fn with_no_memory_free_render_finishes_run_together_and_compute_ones_do_not() {
        let [finishes, ahead, renders] = six_creates();
        assert_most_at_once(&renders, || Some(0), 6);
        assert_most_at_once(&finishes, || Some(0), 1);
        assert_most_at_once(&ahead, || Some(0), 1);
    }

    /// Library makes, pipeline replies and render finishes run side by side however short the
    /// host's memory is, and their room is not read
    #[test]
    fn replies_libraries_and_render_finishes_are_held_for_no_memory() {
        let unread: Room = || panic!("the room was read");
        for kind in [
            CompileKind::Pipeline,
            CompileKind::Library,
            CompileKind::Finish,
        ] {
            let six = [CompileOf::new(kind, 0); 6];
            assert_most_at_once(&six, unread, 6);
        }
    }

    /// A render finish running counts [`RENDER_MOST`] as a compute create asks to run beside
    /// another, and nothing where none other runs
    #[test]
    fn a_render_finish_running_counts_in_a_compute_create_s_room() {
        let now = MonoTime::from_nanos(0);
        let crowd = |computes, renders, room| {
            let state = PoolState {
                computes,
                renders,
                room: Some((now, Some(room))),
                ..PoolState::default()
            };
            state.crowd(now)
        };
        assert_eq!(crowd(0, 6, 0), Crowd::Free);
        assert_eq!(crowd(1, 0, 2 * COMPUTE_MOST), Crowd::Free);
        assert_eq!(crowd(1, 2, 2 * COMPUTE_MOST), Crowd::Held);
        let room = 2 * COMPUTE_MOST + 2 * RENDER_MOST;
        assert_eq!(crowd(1, 2, room - 1), Crowd::Held);
        assert_eq!(crowd(1, 2, room), Crowd::Free);
    }

    /// With no memory free, a compute finish waits behind a slow one, and goes at once where a
    /// command buffer asks for it; its process's render finish, handed over after it, passes it,
    /// and so does a pipeline's reply
    #[test]
    fn a_compute_finish_held_for_memory_lets_the_others_pass_and_goes_once_asked_for() {
        let (pool, starts) = (pool_in(5, || Some(0)), Starts::default());
        let finish = |context, id, compute| {
            CompileOf::new(CompileKind::Finish, obj(context, id)).of_compute(compute)
        };
        let slow = hold_compile(&pool, &starts, finish(1, 7, true));
        let hand = |of, name: &str, before: &[&str]| {
            let (noted, name) = (Arc::clone(&starts), name.to_owned());
            let job: CompileJob = Box::new(move || noted.lock().push(name));
            assert!(pool.submit(of, job).is_ok());
            assert_eq!(started(&starts, before.len()), before);
        };
        hand(finish(2, 1, true), "compute", &["held"]);
        hand(finish(2, 2, false), "render", &["held", "render"]);
        let reply = CompileOf::new(CompileKind::Pipeline, obj(3, 1));
        hand(reply, "reply", &["held", "render", "reply"]);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(started(&starts, 3).len(), 3, "the finish was not held");
        pool.prioritize(&[obj(2, 1)]);
        assert_eq!(started(&starts, 4), ["held", "render", "reply", "compute"]);
        drop(slow);
    }

    /// The host's memory is read by no compute create that runs alone, and once for a burst of them
    #[test]
    fn a_burst_reads_the_host_s_memory_once() {
        static READS: AtomicUsize = AtomicUsize::new(0);
        let room: Room = || {
            READS.fetch_add(1, Ordering::SeqCst);
            Some(u64::MAX)
        };
        let [finishes, ..] = six_creates();
        assert_most_at_once(&finishes[..1], room, 1);
        assert_eq!(READS.load(Ordering::SeqCst), 0);
        assert_most_at_once(&finishes, room, 6);
        assert_eq!(READS.load(Ordering::SeqCst), 1);
    }

    /// Nanoseconds since the tests' first reading.
    fn since_start() -> u64 {
        static START: LazyLock<Instant> = LazyLock::new(Instant::now);
        u64::try_from(START.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// The object `n` of context `context`.
    fn obj(context: u32, n: u64) -> u64 {
        (u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n
    }

    /// A compile whose job unwinds ends as one that returns does: a wait for the pool's idle ends,
    /// and the pool's other thread runs the next compile
    #[test]
    fn a_compile_that_unwinds_ends() {
        let pool = Arc::new(pool(2));
        let of = |n| CompileOf::new(CompileKind::Library, obj(1, n));
        let unwinds: CompileJob = Box::new(|| {
            std::panic::resume_unwind(Box::new("a job's unwind"));
        });
        assert!(pool.submit(of(1), unwinds).is_ok());
        let (idle, ended) = mpsc::channel();
        let waiting = Arc::clone(&pool);
        std::thread::spawn(move || {
            waiting.wait_idle();
            let _ = idle.send(());
        });
        assert!(
            ended.recv_timeout(Duration::from_secs(10)).is_ok(),
            "the pool never idles"
        );
        let (ran, runs) = mpsc::channel();
        let next: CompileJob = Box::new(move || {
            let _ = ran.send(());
        });
        assert!(pool.submit(of(2), next).is_ok());
        assert!(
            runs.recv_timeout(Duration::from_secs(10)).is_ok(),
            "the next compile never ran"
        );
    }

    #[test]
    fn cancel_skips_the_empty_table() {
        let pending = Pending::default();
        let check = || {
            let (tx, rx) = mpsc::channel();
            std::thread::scope(|scope| {
                let ids = pending.ids.lock();
                scope.spawn(|| {
                    pending.cancel(1);
                    tx.send(()).unwrap();
                });
                let result = rx.recv_timeout(Duration::from_secs(5));
                drop(ids);
                result.unwrap();
            });
        };
        check();
        pending.finish(pending.begin(1, None));
        check();
        pending.begin(1, None);
        pending.resetting();
        pending.reset();
        check();
    }

    #[test]
    fn cancel_wakes_waiters_only_on_the_first_cancel_of_a_pending_id() {
        let pending = Pending::default();
        let ticket = pending.begin(1, None);
        for (id, wakes) in [(2, false), (1, true), (1, false)] {
            let (tx, rx) = mpsc::channel();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let mut ids = pending.ids.lock();
                    tx.send(()).unwrap();
                    pending.done.wait(&mut ids);
                });
                rx.recv().unwrap();
                // Taking the lock puts us after the wait began. A single wait, with no
                // loop to park again, lets notify_one tell us whether cancel woke it.
                drop(pending.ids.lock());
                pending.cancel(id);
                assert_eq!(pending.done.notify_one(), !wakes);
            });
        }
        assert!(!pending.live(ticket));
        assert!(pending.is_pending(1));
        pending.finish(ticket);
    }

    #[test]
    fn cancel_after_a_create_on_another_thread_survives_an_older_finish() {
        let pending = Pending::default();
        let old = pending.begin(1, None);
        let (tx, rx) = mpsc::channel();
        let other = std::thread::scope(|scope| {
            // The old finish can empty the table before the create or find its
            // replacement. Hand the destroy to another thread after the new begin,
            // racing an insert for another context.
            scope.spawn(|| pending.finish(old));
            let create = scope.spawn(|| {
                tx.send(pending.begin(1, None)).unwrap();
                pending.begin(obj(2, 1), None)
            });
            let new = rx.recv().unwrap();
            pending.cancel(1);
            assert!(!pending.live(new));
            assert!(pending.is_pending(1));
            create.join().unwrap()
        });
        assert!(pending.live(other));
        pending.cancel(other.obj_id);
        assert!(!pending.live(other));
    }

    #[test]
    fn a_create_is_known_by_its_content_while_a_pipeline_of_it_lives() {
        let pending = Pending::default();
        let (key, mut other) = ([7; 32], [7; 32]);
        other[31] = 8;
        let compiles = |key: Option<&PipelineKey>| {
            let ticket = pending.begin(1, key);
            let compiles = pending.compiles(&[1]);
            pending.finish(ticket);
            assert!(!pending.compiles(&[1]), "one no longer pending");
            compiles
        };
        assert!(compiles(Some(&key)), "the first create");
        let held = pending.made(key);
        assert!(!compiles(Some(&key)));
        assert!(compiles(Some(&other)), "another content");
        assert!(compiles(None), "a create with no key");
        // Two pipelines of the content live: it goes with the last.
        let second = pending.made(key);
        drop(held);
        assert!(!compiles(Some(&key)));
        drop(second);
        assert!(compiles(Some(&key)), "no pipeline of it lives");
    }

    #[test]
    fn the_known_contents_are_bounded_by_those_that_live() {
        let mut made = MadeKeys::default();
        let key = |n: u64| {
            let mut key = [0; 32];
            key[..8].copy_from_slice(&n.to_le_bytes());
            key
        };
        let lasting: Vec<_> = (0..10).map(|n| made.token(key(n))).collect();
        for n in 10..10_000 {
            drop(made.token(key(n)));
            assert!(made.tokens.len() <= MadeKeys::SWEEP);
        }
        assert!((0..10).all(|n| made.lives(&key(n))));
        drop(lasting);
        assert!(!made.lives(&key(0)));
    }

    /// The order compiles start in, by name.
    type Starts = Arc<Mutex<Vec<String>>>;

    /// A compile of `kind` for context `context` that notes its start under `name`, then runs
    /// for `takes`.
    fn compile(
        pool: &CompilePool,
        starts: &Starts,
        kind: CompileKind,
        context: u32,
        name: &str,
        takes: Duration,
    ) {
        let (starts, name) = (Arc::clone(starts), name.to_owned());
        let of = CompileOf::new(kind, obj(context, 1));
        let job: CompileJob = Box::new(move || {
            starts.lock().push(name);
            std::thread::sleep(takes);
        });
        assert!(pool.submit(of, job).is_ok());
    }

    /// Holds `pool`'s one thread in a library make of context 9's, which notes its start as
    /// `held` and runs until the sender answered sends or goes: the compiles handed over
    /// meanwhile all wait as the thread takes its next, which a shut gate cannot make sure of,
    /// as a thread takes its compile before it passes the gate.
    fn occupy(pool: &CompilePool, starts: &Starts) -> mpsc::Sender<()> {
        hold_compile(
            pool,
            starts,
            CompileOf::new(CompileKind::Library, obj(9, 0)),
        )
    }

    /// Hold a thread in a compile of our choosing until the sender goes, even on a failed check.
    fn hold_compile(pool: &CompilePool, starts: &Starts, of: CompileOf) -> mpsc::Sender<()> {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let starts = Arc::clone(starts);
        let job: CompileJob = Box::new(move || {
            starts.lock().push("held".to_owned());
            let _ = entered_tx.send(());
            let _ = go_rx.recv();
        });
        assert!(pool.submit(of, job).is_ok());
        let entered = entered_rx.recv_timeout(Duration::from_secs(10));
        assert!(entered.is_ok(), "the held compile did not start");
        go_tx
    }

    /// Waits until `n` compiles have started.
    fn started(starts: &Starts, n: usize) -> Vec<String> {
        let mut now = Vec::new();
        let came = crate::graphics::tests::eventually(|| {
            now = starts.lock().clone();
            now.len() >= n
        });
        assert!(came, "{n} compiles did not start");
        now
    }

    /// Waits until `pool`'s threads have taken `n` compiles; the contexts of those taken, in
    /// order.
    fn took(pool: &CompilePool, n: usize) -> Vec<u32> {
        let mut now = Vec::new();
        let came = crate::graphics::tests::eventually(|| {
            now = pool.taken();
            now.len() >= n
        });
        assert!(came, "the threads did not take {n} compiles");
        now
    }

    /// The process's exit waits for a compile in progress, and the pool starts no compile once
    /// it began: a child exits 300 ms before its one thread's first compile ends, with a second
    /// queued behind it, which never runs (the module doc, "At the exit"). The second's thread
    /// parks, so the exit's status is the child's own
    #[test]
    fn an_exit_mid_compile_waits_for_it_and_starts_no_other() {
        const TEST: &str =
            "graphics::compile::tests::an_exit_mid_compile_waits_for_it_and_starts_no_other";
        let say = |line: &str| {
            use std::io::Write as _;
            let _ = writeln!(std::io::stderr(), "{line}");
        };
        if std::env::var("RVG_EXIT_CHILD").as_deref() == Ok(TEST) {
            let pool = pool(1);
            let (began, at_begin) = mpsc::channel();
            let first: CompileJob = Box::new(move || {
                began.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(300));
                say("the first compile ended");
            });
            let second: CompileJob = Box::new(move || say("the second compile ran"));
            let of = |n| CompileOf::new(CompileKind::Pipeline, obj(1, n));
            assert!(pool.submit(of(1), first).is_ok());
            assert!(pool.submit(of(2), second).is_ok());
            at_begin.recv().unwrap();
            crate::graphics::tests::host_exit(7);
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env("RVG_EXIT_CHILD", TEST)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(7), "{out:?}");
        assert!(stderr.contains("the first compile ended"), "{stderr}");
        assert!(!stderr.contains("the second compile ran"), "{stderr}");
    }

    /// One context's backlog holds no other context's create: with four threads busy on context
    /// 1's twenty compiles, context 2's single create is the fifth compile taken, as the first of
    /// the four ends, though all four end before a thread takes the next, where in the order
    /// compiles were handed over it would be taken after the twenty. The order is read as the
    /// pool took the compiles: a thread put off between its take and its compile's start lets a
    /// compile taken after its own start first. The order alone is checked, not when the create
    /// finished: one compile time after the release on an idle host, it took more than three
    /// under a loaded host's test run (0.46 s, with four sleeping threads)
    #[test]
    fn a_context_s_create_waits_behind_no_other_context_s_backlog() {
        const TAKES: Duration = Duration::from_millis(100);
        let pool = pool(4);
        let starts = Starts::default();
        pool.hold();
        for i in 0..20 {
            compile(
                &pool,
                &starts,
                CompileKind::Pipeline,
                1,
                &format!("1.{i}"),
                TAKES,
            );
        }
        let (finished, finish) = mpsc::channel::<()>();
        let create: CompileJob = {
            let starts = Arc::clone(&starts);
            Box::new(move || {
                starts.lock().push("2".to_owned());
                std::thread::sleep(TAKES);
                let _ = finished.send(());
            })
        };
        assert!(
            pool.submit(CompileOf::new(CompileKind::Pipeline, obj(2, 1)), create)
                .is_ok()
        );
        pool.release();
        finish
            .recv_timeout(Duration::from_secs(10))
            .expect("context 2's create never ran");
        let taken = pool.taken();
        let at = taken.iter().position(|&context| context == 2);
        assert!(
            at.is_some_and(|at| at <= 4),
            "context 2's create was taken late: {taken:?}, started in {:?}",
            starts.lock().clone()
        );
    }

    /// A context's compile ending puts the context behind one that waited through it: with one
    /// thread, context 2's create handed over while context 1's compile runs is taken as that
    /// compile ends, before context 1's next, though neither then has a compile running and
    /// context 1 joined the turns first
    #[test]
    fn a_context_that_waited_through_another_s_compile_goes_next() {
        let pool = pool(1);
        let starts = Starts::default();
        pool.hold();
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            1,
            "1.0",
            Duration::ZERO,
        );
        // The thread takes 1.0 and holds at the gate; then 1 hands over two more, 2 its create.
        assert_eq!(took(&pool, 1), [1], "the thread took no compile");
        for name in ["1.1", "1.2"] {
            compile(
                &pool,
                &starts,
                CompileKind::Pipeline,
                1,
                name,
                Duration::ZERO,
            );
        }
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            2,
            "2",
            Duration::ZERO,
        );
        pool.release();
        let order = started(&starts, 4);
        assert_eq!(pool.taken(), [1, 2, 1, 1], "started in {order:?}");
        assert_eq!(order, ["1.0", "2", "1.1", "1.2"]);
    }

    /// The scanout owner's compile goes before every other context's waiting, and so before one
    /// handed over earlier by a context with as few running
    #[test]
    fn the_scanout_owner_s_compile_goes_first() {
        let pool = pool(1);
        let starts = Starts::default();
        pool.favour(3);
        assert_eq!(pool.favoured(), Some(3));
        let (unblock, blocked) = mpsc::channel::<()>();
        let blocker: CompileJob = Box::new(move || {
            let _ = blocked.recv();
        });
        assert!(
            pool.submit(CompileOf::new(CompileKind::Pipeline, obj(9, 1)), blocker)
                .is_ok()
        );
        // The one thread holds the blocker; then three contexts' compiles wait.
        assert_eq!(took(&pool, 1), [9], "the thread took no blocker");
        for i in 0..3 {
            compile(
                &pool,
                &starts,
                CompileKind::Pipeline,
                1,
                &format!("1.{i}"),
                Duration::ZERO,
            );
        }
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            2,
            "2",
            Duration::ZERO,
        );
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            3,
            "3",
            Duration::ZERO,
        );
        unblock.send(()).unwrap();
        let order = started(&starts, 5);
        assert_eq!(order[0], "3", "{order:?}");
        // Then the contexts in turns: 1 and 2 had none running, 1 handed over first.
        assert_eq!(order[1..], ["1.0", "2", "1.1", "1.2"], "{order:?}");
        pool.context_closed(3);
        assert_eq!(pool.favoured(), None);
    }

    /// A library make goes before every pipeline compile, whatever its context, so a pipeline
    /// that waits on its thread for another context's library never waits for one no thread has
    /// taken
    #[test]
    fn a_library_make_goes_before_pipeline_compiles() {
        let pool = pool(1);
        let starts = Starts::default();
        pool.favour(1);
        let (unblock, blocked) = mpsc::channel::<()>();
        let blocker: CompileJob = Box::new(move || {
            let _ = blocked.recv();
        });
        assert!(
            pool.submit(CompileOf::new(CompileKind::Pipeline, obj(9, 1)), blocker)
                .is_ok()
        );
        assert_eq!(took(&pool, 1), [9], "the thread took no blocker");
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            1,
            "pipeline 1",
            Duration::ZERO,
        );
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            2,
            "pipeline 2",
            Duration::ZERO,
        );
        compile(
            &pool,
            &starts,
            CompileKind::Library,
            2,
            "library 2",
            Duration::ZERO,
        );
        unblock.send(()).unwrap();
        assert_eq!(
            started(&starts, 3),
            ["library 2", "pipeline 1", "pipeline 2"]
        );
    }

    /// A thread's record of its compile holds the text it was set from, cut at a character's
    /// boundary past [`IN_FLIGHT_BYTES`], and is empty once its holder drops
    #[test]
    fn the_compile_in_flight_is_held_while_its_record_lives() {
        let mut out = [0u8; IN_FLIGHT_BYTES];
        assert_eq!(InFlight::read(&mut out), 0, "nothing runs yet");
        let held = InFlight::set("context 1's pipeline 0x10000000004: render colors [0:65]");
        let n = InFlight::read(&mut out);
        assert_eq!(
            &out[..n],
            b"context 1's pipeline 0x10000000004: render colors [0:65]"
        );
        let mut short = [0u8; 7];
        assert_eq!(InFlight::read(&mut short), 7);
        assert_eq!(&short, b"context");
        drop(held);
        assert_eq!(InFlight::read(&mut out), 0, "cleared as its holder drops");
        // 'a' then two-byte characters: byte 1024 falls inside one, so the record keeps 1023.
        let long = format!("a{}", "é".repeat(IN_FLIGHT_BYTES));
        let held = InFlight::set(&long);
        let n = InFlight::read(&mut out);
        assert_eq!(n, IN_FLIGHT_BYTES - 1);
        assert_eq!(std::str::from_utf8(&out[..n]).unwrap(), &long[..n]);
        drop(held);
    }

    /// A command buffer's wait on its lane names its milliseconds and the pipelines it waited
    /// for ([`lane_wait_line`]).
    #[test]
    fn a_lane_wait_s_line_names_its_time_and_pipelines() {
        let waited = Duration::from_micros(362_140);
        assert_eq!(
            lane_wait_line(&[0x1_0000_0326, 0x1_0000_0327], waited),
            "a command buffer waited 362.1 ms on its lane for pipelines 0x100000326, 0x100000327"
        );
    }

    /// A compile reads, on its thread, its context, kind and object, and the description it was
    /// handed over with, after a colon, or none where it was handed over without one
    #[test]
    fn a_compile_s_thread_names_the_compile_it_runs() {
        let pool = pool(1);
        let (tx, seen) = mpsc::channel::<String>();
        let read = |tx: &mpsc::Sender<String>| {
            let tx = tx.clone();
            let job: CompileJob = Box::new(move || {
                let mut out = [0u8; IN_FLIGHT_BYTES];
                let n = InFlight::read(&mut out);
                let name = std::thread::current().name().unwrap_or("").to_owned();
                tx.send(format!("{name}|{}", String::from_utf8_lossy(&out[..n])))
                    .unwrap();
            });
            job
        };
        let described = CompileOf::new(CompileKind::Pipeline, obj(1, 4));
        assert!(
            pool.submit_described(
                described,
                "render colors [0:65] depth 0 stencil 0 samples 1".to_owned(),
                read(&tx)
            )
            .is_ok()
        );
        let wait = Duration::from_secs(10);
        assert_eq!(
            seen.recv_timeout(wait).unwrap(),
            format!(
                "{THREAD_PREFIX}0|context 1's pipeline {:#x}: render colors [0:65] depth 0 \
                 stencil 0 samples 1",
                obj(1, 4)
            )
        );
        // Handed over once the first has run: a library make queued beside a pipeline's goes
        // first.
        assert!(
            pool.submit(CompileOf::new(CompileKind::Library, obj(3, 0xf)), read(&tx))
                .is_ok()
        );
        assert_eq!(
            seen.recv_timeout(wait).unwrap(),
            format!("{THREAD_PREFIX}0|context 3's library {:#x}", obj(3, 0xf))
        );
    }

    /// A stopped pool hands each compile back, to run where it was handed over
    #[test]
    fn a_stopped_pool_hands_compiles_back() {
        let pool = pool(2);
        pool.stop();
        let job: CompileJob = Box::new(|| {});
        assert!(
            pool.submit(CompileOf::new(CompileKind::Library, obj(1, 1)), job)
                .is_err()
        );
    }

    /// Synchronous pipeline reply compiles preempt queued post-reply driver finishes so guest
    /// pipeline creations are never blocked behind unreferenced `vkCreate*Pipelines` work.
    #[test]
    fn pipeline_replies_preempt_queued_finishes() {
        let pool = pool(1);
        let starts = Starts::default();
        let go = occupy(&pool, &starts);
        compile(
            &pool,
            &starts,
            CompileKind::Finish,
            1,
            "finish.1",
            Duration::ZERO,
        );
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            1,
            "reply.2",
            Duration::ZERO,
        );
        drop(go);
        assert_eq!(started(&starts, 3), ["held", "reply.2", "finish.1"]);
        pool.wait_idle();
    }

    /// A command buffer's wait for a pipeline that stands is said in the log, with what the pool
    /// does with it: here the driver makes it.
    #[test]
    fn a_standing_wait_for_a_pipeline_names_its_compile() {
        use reims_vgpu_vulkan::core::logging;
        let lines = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&lines);
        assert!(logging::set_hook(
            log::LevelFilter::Info,
            Box::new(move |_, _, message| {
                if message.contains("waits for pipeline") {
                    seen.lock().push(message.to_owned());
                }
            }),
        ));
        let pool = pool(1);
        let (id, queued) = (obj(1, 1), obj(1, 2));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel::<()>();
        let made = Box::new(move || {
            let _ = entered_tx.send(());
            let _ = unblock_rx.recv();
        });
        let of = CompileOf::new(CompileKind::Finish, id).of_compute(true);
        assert!(pool.submit(of, made).is_ok());
        entered_rx.recv().expect("it runs");
        let behind = CompileOf::new(CompileKind::Finish, queued);
        assert!(pool.submit(behind, Box::new(|| {})).is_ok());
        assert_eq!(
            pool.place(queued),
            "its turn at the driver, which makes 1 others"
        );
        let pending = Pending::default();
        let ticket = pending.begin(id, None);
        std::thread::scope(|scope| {
            scope.spawn(|| pending.wait_on_lane(&[id], &pool));
            // However long the host lets the waiter stand, it ends only once its line is there.
            let said = crate::graphics::tests::eventually(|| !lines.lock().is_empty());
            pending.finish(ticket);
            assert!(said, "the wait is said while it stands");
        });
        unblock_tx.send(()).expect("it still runs");
        pool.wait_idle();
        logging::clear_hook();
        let what = format!(
            "a command buffer waits for pipeline {id:#x}: the driver makes its compute pipeline"
        );
        let lines = lines.lock().clone();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines.iter().all(|line| line.ends_with(&what)), "{lines:?}");
    }

    /// Waiting command buffers promote their awaited pipeline IDs ahead of speculative queued
    /// finishes.
    #[test]
    fn prioritize_moves_demanded_finishes_ahead_of_speculative_ones() {
        let pool = pool(1);
        let starts = Starts::default();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel();
        let blocker_starts = Arc::clone(&starts);
        assert!(
            pool.submit(
                CompileOf::new(CompileKind::Finish, obj(1, 0)),
                Box::new(move || {
                    blocker_starts.lock().push("held".to_owned());
                    let _ = entered_tx.send(());
                    let _ = unblock_rx.recv();
                }),
            )
            .is_ok()
        );
        entered_rx.recv().expect("blocker started on worker");
        for (id, name) in [(1, "finish.1"), (2, "finish.2"), (3, "finish.3")] {
            let starts = Arc::clone(&starts);
            let name = name.to_owned();
            assert!(
                pool.submit(
                    CompileOf::new(CompileKind::Finish, obj(1, id)),
                    Box::new(move || starts.lock().push(name)),
                )
                .is_ok()
            );
        }
        pool.prioritize(&[obj(1, 3)]);
        let _ = unblock_tx.send(());
        assert_eq!(
            started(&starts, 4),
            ["held", "finish.3", "finish.1", "finish.2"]
        );
        pool.wait_idle();
    }

    /// A promoted finish that a waiting command buffer demanded preempts unpromoted pipeline
    /// replies so speculative creates cannot starve an in-flight frame.
    #[test]
    fn promoted_finish_preempts_queued_pipeline_creates() {
        let pool = pool(1);
        let starts = Starts::default();
        let go = occupy(&pool, &starts);
        compile(
            &pool,
            &starts,
            CompileKind::Finish,
            1,
            "finish.1",
            Duration::ZERO,
        );
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            2,
            "reply.2",
            Duration::ZERO,
        );
        pool.prioritize(&[obj(1, 1)]);
        drop(go);
        assert_eq!(started(&starts, 3), ["held", "finish.1", "reply.2"]);
        pool.wait_idle();
    }

    /// A pipeline compile a waiting command buffer asks for as it runs queues its finish with the
    /// finishes asked for: ahead of another context's pipeline compile and of a finish queued
    /// before it, which a finish not asked for goes behind.
    #[test]
    fn a_finish_queued_by_a_compile_asked_for_as_it_ran_goes_first() {
        let pool = Arc::new(pool(1));
        let starts = Starts::default();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let (by, noted) = (Arc::clone(&pool), Arc::clone(&starts));
        let reply: CompileJob = Box::new(move || {
            noted.lock().push("reply.1".to_owned());
            let _ = entered_tx.send(());
            let _ = go_rx.recv();
            let finish: CompileJob = Box::new(move || noted.lock().push("finish.1".to_owned()));
            assert!(
                by.submit(CompileOf::new(CompileKind::Finish, obj(1, 1)), finish)
                    .is_ok()
            );
        });
        assert!(
            pool.submit(CompileOf::new(CompileKind::Pipeline, obj(1, 1)), reply)
                .is_ok()
        );
        let entered = entered_rx.recv_timeout(Duration::from_secs(10));
        assert!(entered.is_ok(), "the compile did not start");
        let noted = Arc::clone(&starts);
        let other: CompileJob = Box::new(move || noted.lock().push("finish.2".to_owned()));
        assert!(
            pool.submit(CompileOf::new(CompileKind::Finish, obj(1, 2)), other)
                .is_ok()
        );
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            2,
            "reply.3",
            Duration::ZERO,
        );
        pool.prioritize(&[obj(1, 1)]);
        drop(go_tx);
        assert_eq!(
            started(&starts, 4),
            ["reply.1", "finish.1", "reply.3", "finish.2"]
        );
        pool.wait_idle();
    }

    /// A create held for its stage's fill that is asked for, as its first compile runs or while it
    /// is held, goes ahead once it is made again: its make before the pipeline compiles waiting,
    /// and its finish before them too. One nothing asked for goes in turn, and so does a create of
    /// the id of one asked for and let go of.
    #[test]
    fn a_held_create_asked_for_goes_ahead_once_made_again() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Asked {
            AsItRan,
            WhileHeld,
            Never,
            ThenLetGo,
        }
        for asked in [
            Asked::AsItRan,
            Asked::WhileHeld,
            Asked::Never,
            Asked::ThenLetGo,
        ] {
            let pool = Arc::new(pool(1));
            let starts = Starts::default();
            let id = obj(1, 1);
            let of = |kind| CompileOf::new(kind, id);
            let by = Arc::clone(&pool);
            let first: CompileJob = Box::new(move || {
                if asked == Asked::AsItRan {
                    by.prioritize(&[id]);
                }
                by.hold_create(id);
            });
            assert!(pool.submit(of(CompileKind::Pipeline), first).is_ok());
            pool.wait_idle();
            if matches!(asked, Asked::WhileHeld | Asked::ThenLetGo) {
                pool.prioritize(&[id]);
            }
            if asked == Asked::ThenLetGo {
                pool.let_go_of_create(id);
            }
            let go = occupy(&pool, &starts);
            for (kind, n, name) in [
                (CompileKind::Pipeline, 2, "reply.2"),
                (CompileKind::Finish, 3, "finish.3"),
            ] {
                let starts = Arc::clone(&starts);
                let job: CompileJob = Box::new(move || starts.lock().push(name.to_owned()));
                assert!(pool.submit(CompileOf::new(kind, obj(1, n)), job).is_ok());
            }
            let (by, noted) = (Arc::clone(&pool), Arc::clone(&starts));
            let again: CompileJob = Box::new(move || {
                noted.lock().push("reply.1".to_owned());
                let finish: CompileJob = Box::new(move || noted.lock().push("finish.1".to_owned()));
                let of = CompileOf::new(CompileKind::Finish, id);
                assert!(by.submit(of, finish).is_ok());
            });
            assert!(pool.submit(of(CompileKind::Pipeline), again).is_ok());
            drop(go);
            let order = match asked {
                Asked::AsItRan | Asked::WhileHeld => {
                    ["held", "reply.1", "finish.1", "reply.2", "finish.3"]
                }
                Asked::Never | Asked::ThenLetGo => {
                    ["held", "reply.2", "reply.1", "finish.3", "finish.1"]
                }
            };
            assert_eq!(started(&starts, 5), order, "{asked:?}");
            pool.wait_idle();
            assert!(pool.held_creates().is_empty(), "{asked:?}");
        }
    }

    /// Three of the scanout owner's driver jobs are stuck. Its promoted finish and a pre-pass
    /// must each leave the last driver thread to the other context. The owner's own library and
    /// reply can still use it. Only one thread is free, so we can check the order the jobs start
    /// in.
    #[test]
    fn a_context_s_finishes_and_prepasses_leave_one_thread_free() {
        use CompileKind::{Finish, Library, Pipeline, Prepass};

        let pool = pool(5);
        let starts = Starts::default();
        pool.favour(1);
        let held = [(Finish, 2), (Prepass, 3), (Finish, 4)]
            .map(|(kind, id)| hold_compile(&pool, &starts, CompileOf::new(kind, obj(1, id))));
        let other = occupy(&pool, &starts);
        let go = occupy(&pool, &starts);
        for (kind, context, name) in [
            (Finish, 1, "finish.1"),
            (Prepass, 1, "prepass.1"),
            (Pipeline, 1, "reply.1"),
            (Library, 1, "library.1"),
            (Finish, 2, "finish.2"),
            (Prepass, 2, "prepass.2"),
        ] {
            compile(&pool, &starts, kind, context, name, Duration::ZERO);
        }
        pool.prioritize(&[obj(1, 1)]);
        drop(go);
        assert_eq!(
            &started(&starts, 9)[5..],
            ["library.1", "reply.1", "finish.2", "prepass.2"]
        );
        drop((held, other));
        pool.wait_idle();
        let mut rest = starts.lock()[9..].to_vec();
        rest.sort();
        assert_eq!(rest, ["finish.1", "prepass.1"]);
    }

    /// A guess at a later create goes behind every compile something waits for, and in its turn
    /// among the dispatches made ahead.
    #[test]
    fn a_guess_goes_behind_every_compile_waited_for() {
        use CompileKind::{Finish, Guess, Library, Pipeline, Prepass};

        let pool = pool(1);
        let starts = Starts::default();
        let go = occupy(&pool, &starts);
        for (kind, name) in [
            (Guess, "guess"),
            (Prepass, "prepass"),
            (Finish, "finish"),
            (Pipeline, "reply"),
            (Library, "library"),
        ] {
            compile(&pool, &starts, kind, 1, name, Duration::ZERO);
        }
        drop(go);
        assert_eq!(
            &started(&starts, 6)[1..],
            ["library", "reply", "finish", "guess", "prepass"]
        );
    }

    /// The scanout owner's reply and finish can run even with a promoted finish of the other
    /// context already waiting. A pool with two driver threads can do this with one stuck and the
    /// thread they leave busy.
    #[test]
    fn a_slow_finish_leaves_a_thread_for_the_scanout_owner() {
        let pool = Arc::new(pool(3));
        let starts = Starts::default();
        let held = hold_compile(
            &pool,
            &starts,
            CompileOf::new(CompileKind::Finish, obj(1, 0)),
        );
        let busy = occupy(&pool, &starts);
        let go = occupy(&pool, &starts);
        pool.favour(2);
        // A query waiting for the pool to empty sleeps apart from the workers. Wake it
        // once to check it reached its wait. It must go back to sleep with the job held.
        let other = Arc::clone(&pool);
        let drain = std::thread::spawn(move || other.wait_idle());
        assert!(crate::graphics::tests::eventually(|| pool
            .shared
            .idle
            .notify_one()));
        compile(
            &pool,
            &starts,
            CompileKind::Finish,
            1,
            "finish.1",
            Duration::ZERO,
        );
        pool.prioritize(&[obj(1, 1)]);
        compile(
            &pool,
            &starts,
            CompileKind::Pipeline,
            2,
            "reply.2",
            Duration::ZERO,
        );
        drop(go);
        assert_eq!(&started(&starts, 4)[3..], ["reply.2"]);
        compile(
            &pool,
            &starts,
            CompileKind::Finish,
            2,
            "finish.2",
            Duration::ZERO,
        );
        assert_eq!(&started(&starts, 5)[4..], ["finish.2"]);
        assert!(!drain.is_finished());
        drop((held, busy));
        drain.join().expect("the query waited for every compile");
        assert_eq!(&starts.lock()[5..], ["finish.1"]);
    }

    /// Two contexts' finishes leave the scanout owner a driver thread between them, not only each
    /// alone: the second context's waits, one a command buffer asked for too, and the owner's
    /// runs. The owner's own do not count against them: the second's runs beside it once the
    /// first's has ended.
    #[test]
    fn two_contexts_slow_finishes_leave_a_driver_thread_for_the_scanout_owner() {
        use CompileKind::Finish;

        let pool = pool(3);
        pool.favour(9);
        let starts = Starts::default();
        let first = hold_compile(&pool, &starts, CompileOf::new(Finish, obj(1, 0)));
        compile(&pool, &starts, Finish, 2, "finish.2", Duration::ZERO);
        pool.prioritize(&[obj(2, 1)]);
        let owner = hold_compile(&pool, &starts, CompileOf::new(Finish, obj(9, 0)));
        assert_eq!(*starts.lock(), ["held", "held"]);
        drop(first);
        assert_eq!(&started(&starts, 3)[2..], ["finish.2"]);
        drop(owner);
    }

    /// Two contexts' finishes, stuck in the driver, hold every driver thread. Neither another
    /// context's finish nor one a command buffer asked for takes the thread they leave, and a
    /// create's reply and a library make start on it at once.
    #[test]
    fn two_contexts_slow_finishes_leave_a_thread_for_another_s_create() {
        use CompileKind::{Finish, Library, Pipeline};

        let pool = pool(3);
        let starts = Starts::default();
        let held = [1, 2]
            .map(|context| hold_compile(&pool, &starts, CompileOf::new(Finish, obj(context, 0))));
        compile(&pool, &starts, Finish, 3, "finish.3", Duration::ZERO);
        pool.prioritize(&[obj(3, 1)]);
        compile(&pool, &starts, Pipeline, 3, "reply.3", Duration::ZERO);
        assert_eq!(&started(&starts, 3)[2..], ["reply.3"]);
        compile(&pool, &starts, Library, 1, "library.1", Duration::ZERO);
        assert_eq!(&started(&starts, 4)[3..], ["library.1"]);
        drop(held);
        pool.wait_idle();
        assert_eq!(&starts.lock()[4..], ["finish.3"]);
    }

    #[test]
    fn adaptive_pool_sizing_reserves_cores_for_rendering() {
        assert_eq!(compile_pool_threads(1), 2);
        assert_eq!(compile_pool_threads(2), 2);
        assert_eq!(compile_pool_threads(4), 4);
        assert_eq!(compile_pool_threads(6), 4);
        assert_eq!(compile_pool_threads(8), 5);
        assert_eq!(compile_pool_threads(10), 7);
        assert_eq!(compile_pool_threads(16), 8);
        assert_eq!(driver_threads(0), 1);
        assert_eq!(driver_threads(1), 1);
        assert_eq!(driver_threads(3), 2);
        assert_eq!(driver_threads(9), 8);
        assert_eq!(pool(9).driver_threads(), 8);
        // The host's own pool runs its cores' driver threads, and the one thread more beside them.
        let cores = std::thread::available_parallelism().map_or(MIN_THREADS, |n| n.get());
        let host = CompilePool::new(Box::new(|| MonoTime::from_nanos(since_start())));
        assert_eq!(host.driver_threads(), compile_pool_threads(cores));
        assert_eq!(prepass_limit(1), 1);
        assert_eq!(prepass_limit(2), 1);
        assert_eq!(prepass_limit(4), 3);
        assert_eq!(prepass_limit(5), 3);
        assert_eq!(prepass_limit(8), 6);
    }
}
