//! A GPU's CUDA context, open only while something uses it: [`OnDemand`], whose [`Lease`]s the
//! decoders and encoders hold, by the [`GpuSource`] they are made with.
//!
//! - **Why.** An idle primary context holds a GPU's clocks. **Measured** with a Vulkan load beside
//!   it (2026-12-25), for about 8 s from the retain on: on an RTX 2080 a load that fills the GPU
//!   ran in P2 with its memory at 6,800 MHz while the context was retained, 3.2 % longer than in
//!   P0 at 7,000 MHz, where it ran before the retain and at once after the release. `cuInit` alone changed nothing, so libcuda
//!   stays loaded and initialised. An RTX 3090 did the same, 9,501 of 9,751 MHz and up to 2.7 %
//!   longer. On an RTX 5080 a retained context changed no such load's clocks. In a guest the RTX
//!   2080's memory stayed at 6,800 MHz for minutes, at about 1 % longer. A load that leaves the GPU
//!   idle most of the time has its clocks held up for the first seconds alone: an RTX 5080 was at
//!   its lowest state 19 to 21 s after the retain, the context still there (docs/video/nvidia.md).
//! - **Opened** as the first lease is taken, on a thread of its own: the retain took 0.09 to
//!   0.3 s on those GPUs, and up to 0.7 s on a busy host. What needs the GPU waits for it
//!   ([`Lease::gpu`]): a session's first decode, or an encoder's make. A thread that others wait
//!   for asks first whether it would wait ([`GpuSource::opening`]). An open that failed fails
//!   the one call that waited for it, and the next tries again.
//! - **Let go** once no lease has been held for the time it lingers, on a thread of its own, so
//!   that a player that makes one session after another opens it once, and one that skips through
//!   videos with pauses between them too. First what else holds the
//!   GPU goes, which outlives the sessions that made it: the kept decoders (`nvdec::decoder`), the
//!   registrations of guest memory (`zero_copy`), and the owner's own ([`OnDemand::new`]'s
//!   `before_let_go`).
//! - **A lease taken as the context goes** waits until it is gone, then has it opened again: what
//!   the old context held is let go before the new one holds the same memory, a range of which is
//!   registered once in a process. No lock is held as a context is opened or let go.
//! - **A limit.** A session a guest's app keeps open without using it, a paused video's, holds its
//!   lease, and with it the context and the GPU's clocks.

use std::sync::{Arc, Weak};
use std::time::Duration;

use crate::core::runtime::{Bell, MonoTime, Runtime, park_for_good};
use crate::core::sync::Mutex;

use crate::nvidia::cuda::Gpu;
use crate::nvidia::error::Error;
use crate::nvidia::room::{Room, made_in_room};

/// How long the context stays open once its last lease is dropped. The first picture after it went
/// comes 0.11 to 0.15 s later (**measured**, `docs/video/nvidia.md`), which a person who starts one
/// video after another should not pay at each; a game has its clocks back a minute after a video.
const LINGER: Duration = Duration::from_secs(60);

/// The name of the thread that opens a context for a lease (ours).
const OPEN_THREAD_NAME: &str = "reims-vgpu-video.nvidia-open";

/// The name of the thread that lets an idle context go (ours).
const LET_GO_THREAD_NAME: &str = "reims-vgpu-video.nvidia-let-go";

/// A GPU whose context is open while a [`Lease`] of it is held, and a while after (module doc).
/// `T` is the open GPU, which a test makes up.
pub struct OnDemand<T: Send + Sync + 'static = Gpu> {
    shared: Arc<Shared<T>>,
}

/// Opens the GPU.
type Opens<T> = Box<dyn Fn() -> Result<T, Error> + Send + Sync>;

/// Drops what holds the GPU but its leases.
type Empties<T> = Box<dyn Fn(&Arc<T>) + Send + Sync>;

struct Shared<T> {
    runtime: Arc<dyn Runtime>,
    open: Opens<T>,
    before_let_go: Empties<T>,
    /// What gives some of the GPU's memory back where it is full.
    room: Arc<Room>,
    state: Mutex<State<T>>,
    /// Rung as `state.gpu` changes, and as the owner goes.
    bell: Bell,
}

struct State<T> {
    gpu: Held<T>,
    /// How long the context stays open with no lease held.
    linger: Duration,
    leases: usize,
    /// When the last lease was dropped, or the GPU handed over with none.
    idle_since: MonoTime,
    /// Whether the thread that lets the context go runs, or is being started.
    watched: bool,
    /// Whether the owner went: the context goes with the last lease then.
    gone: bool,
}

/// Where the context is.
enum Held<T> {
    Closed,
    /// Being opened, by the thread a lease started or by a caller of [`Lease::gpu`].
    Opening,
    Open(Arc<T>),
    /// A lease's thread did not open it: the next [`Lease::gpu`] says why.
    Failed(Error),
    /// Being let go: no one opens it until it is gone.
    LettingGo,
}

impl OnDemand<Gpu> {
    /// `gpu`, open now, whose context is let go once it is idle, and opened again for a lease;
    /// `before_let_go` drops what the caller keeps that holds it. The threads and the clock are
    /// `runtime`'s.
    pub fn new(
        gpu: Arc<Gpu>,
        runtime: &Arc<dyn Runtime>,
        before_let_go: impl Fn(&Arc<Gpu>) + Send + Sync + 'static,
    ) -> Self {
        let address = gpu.info().pci_bus_id.clone();
        let selector = crate::nvidia::cuda::GpuSelector::PciBusId(address);
        let room = Arc::new(Room::default());
        let (clock, full) = (Arc::clone(runtime), Arc::clone(&room));
        Self::of(
            gpu,
            runtime,
            LINGER,
            Box::new(move || {
                made_in_room(
                    &*clock,
                    Some(&full),
                    || "CUDA's context",
                    |_| Gpu::open(&selector),
                )
            }),
            Box::new(move |gpu| {
                before_let_go(gpu);
                crate::nvidia::zero_copy::drop_registrations(gpu);
                crate::nvidia::nvdec::decoder::destroy_kept_on(gpu);
            }),
            room,
        )
    }
}

impl<T: Send + Sync + 'static> OnDemand<T> {
    fn of(
        gpu: Arc<T>,
        runtime: &Arc<dyn Runtime>,
        linger: Duration,
        open: Opens<T>,
        before_let_go: Empties<T>,
        room: Arc<Room>,
    ) -> Self {
        let shared = Arc::new(Shared {
            runtime: Arc::clone(runtime),
            open,
            before_let_go,
            room,
            state: Mutex::new(State {
                gpu: Held::Open(gpu),
                linger,
                leases: 0,
                idle_since: runtime.now(),
                watched: true,
                gone: false,
            }),
            bell: Bell::new(),
        });
        shared.watch();
        Self { shared }
    }

    /// A lease of the GPU, whose opening starts now, on a thread of its own, where it is closed.
    pub fn lease(&self) -> Arc<Lease<T>> {
        let shared = &self.shared;
        let opens = {
            let mut state = shared.state.lock();
            state.leases += 1;
            let closed = matches!(state.gpu, Held::Closed | Held::Failed(_));
            if closed {
                state.gpu = Held::Opening;
            }
            closed
        };
        if opens {
            shared.open_on_a_thread();
        }
        Arc::new(Lease {
            shared: Arc::clone(shared),
        })
    }

    /// Has `gives` asked, from any thread, each time the GPU has not the memory a decoder or its
    /// context takes: it gives back what of the GPU's memory it can do without, and says what, for
    /// the log (`crate::nvidia::room`).
    pub fn give_back_by(&self, gives: impl Fn() -> String + Send + Sync + 'static) {
        self.shared.room.give_back_by(Box::new(gives));
    }

    /// Has the context stay open for `linger` after its last lease from now on, for a test.
    #[cfg(any(test, feature = "testkit"))]
    pub fn linger_for(&self, linger: Duration) {
        self.shared.state.lock().linger = linger;
        self.shared.bell.ring();
    }

    /// Whether the context is open, or being opened or let go.
    pub fn is_open(&self) -> bool {
        !matches!(self.shared.state.lock().gpu, Held::Closed | Held::Failed(_))
    }
}

impl<T: Send + Sync + 'static> Drop for OnDemand<T> {
    /// Lets the context go now where no lease is held, else as the last one drops.
    fn drop(&mut self) {
        let gone = {
            let mut state = self.shared.state.lock();
            state.gone = true;
            state.take_idle(Held::Closed)
        };
        drop(gone);
        self.shared.bell.ring();
    }
}

impl<T> State<T> {
    /// The open GPU, taken out where no lease is held, `then` in its place; `None` otherwise.
    fn take_idle(&mut self, then: Held<T>) -> Option<Arc<T>> {
        if self.leases != 0 || !matches!(self.gpu, Held::Open(_)) {
            return None;
        }
        match std::mem::replace(&mut self.gpu, then) {
            Held::Open(gpu) => Some(gpu),
            _ => None,
        }
    }
}

impl<T: Send + Sync + 'static> Shared<T> {
    /// Opens the GPU, which `state` says is being opened, on this thread, with no lock held.
    fn open_now(&self) -> Result<Arc<T>, Error> {
        let start = self.runtime.now();
        let gpu = (self.open)()?;
        log::info!(
            "NVIDIA's context opened again in {} ms",
            self.runtime.elapsed_since(start).as_millis()
        );
        Ok(Arc::new(gpu))
    }

    /// Says what came of an opening: the GPU, where a lease or its owner is there to use it.
    fn opened(&self, gpu: Held<T>) {
        let unused = {
            let mut state = self.state.lock();
            state.gpu = gpu;
            if state.gone {
                state.take_idle(Held::Closed)
            } else {
                None
            }
        };
        self.bell.ring();
        drop(unused);
    }

    /// Opens the GPU for the leases there are, on a thread of its own; where none starts, the
    /// first [`Lease::gpu`] opens it.
    fn open_on_a_thread(self: &Arc<Self>) {
        let shared = Arc::clone(self);
        let started = self.runtime.spawn(
            OPEN_THREAD_NAME,
            Box::new(move || {
                let Some(_step) = shared.runtime.exit_step() else {
                    // A waiter may be within a step of its own, which the exit waits for.
                    shared.opened(Held::Failed(Error::Unsupported(
                        "the process is exiting".to_owned(),
                    )));
                    park_for_good()
                };
                shared.opened(shared.open_now().map_or_else(Held::Failed, Held::Open));
            }),
        );
        if let Err(error) = started {
            log::warn!("no thread {OPEN_THREAD_NAME} starts: {error}");
            self.opened(Held::Closed);
        }
    }

    /// Starts the thread that lets the context go once it is idle, `watched` set for it.
    fn watch(self: &Arc<Self>) {
        let shared = Arc::clone(self);
        let started = (self.runtime).spawn(LET_GO_THREAD_NAME, Box::new(move || shared.let_go()));
        if let Err(error) = started {
            log::warn!(
                "no thread {LET_GO_THREAD_NAME} starts, and the GPU's context stays open: {error}"
            );
            self.state.lock().watched = false;
        }
    }

    /// Waits until the context has been idle for its time, then lets it go. Returns too where a
    /// lease is held at the end of a wait, whose drop starts the next watch, where there is no
    /// context, and once the owner went.
    fn let_go(self: &Arc<Self>) {
        let idle = loop {
            let until = {
                let mut state = self.state.lock();
                let ends = state.gone
                    || state.leases != 0
                    || matches!(state.gpu, Held::Closed | Held::Failed(_));
                if ends {
                    state.watched = false;
                    return;
                }
                let until = state.idle_since.saturating_add(state.linger);
                if self.runtime.now() >= until
                    && let Some(idle) = state.take_idle(Held::LettingGo)
                {
                    break idle;
                }
                // An opening no lease waits for any more is waited out.
                if matches!(state.gpu, Held::Opening) {
                    None
                } else {
                    Some(until)
                }
            };
            // Or had another time to linger (`OnDemand::linger_for`).
            let gone = |until| {
                let state = self.state.lock();
                (state.gone || state.idle_since.saturating_add(state.linger) < until).then_some(())
            };
            match until {
                Some(until) => (self.bell).wait_until(&*self.runtime, until, || gone(until)),
                None => self.bell.wait(&*self.runtime, || {
                    let state = self.state.lock();
                    (state.gone || !matches!(state.gpu, Held::Opening)).then_some(())
                }),
            };
        };
        let Some(_step) = self.runtime.exit_step() else {
            park_for_good()
        };
        let start = self.runtime.now();
        (self.before_let_go)(&idle);
        drop(idle);
        log::info!(
            "NVIDIA's idle context let go in {} ms",
            self.runtime.elapsed_since(start).as_millis()
        );
        let wanted = {
            let mut state = self.state.lock();
            state.watched = false;
            // A lease taken meanwhile started no thread to open it.
            let wanted = state.leases != 0;
            state.gpu = if wanted { Held::Opening } else { Held::Closed };
            wanted
        };
        self.bell.ring();
        if wanted {
            self.opened(self.open_now().map_or_else(Held::Failed, Held::Open));
        }
    }
}

/// A hold of an [`OnDemand`] GPU's context: a session's, which its decoder and its pictures share.
pub struct Lease<T: Send + Sync + 'static = Gpu> {
    shared: Arc<Shared<T>>,
}

impl<T: Send + Sync + 'static> Lease<T> {
    /// The open GPU, waited for while it is being opened. `Err` says why it did not open; the next
    /// call has it opened again.
    pub fn gpu(&self) -> Result<Arc<T>, Error> {
        loop {
            self.wait_until_open();
            let mut state = self.shared.state.lock();
            match &state.gpu {
                Held::Open(gpu) => return Ok(Arc::clone(gpu)),
                Held::Failed(error) => {
                    let error = error.clone();
                    state.gpu = Held::Closed;
                    return Err(error);
                }
                // Another caller took the failure: this one tries for itself.
                Held::Opening | Held::LettingGo | Held::Closed => {}
            }
        }
    }

    /// Whether the [`OnDemand`] it was taken of is still there: without it the context goes with
    /// the last lease.
    fn has_owner(&self) -> bool {
        !self.shared.state.lock().gone
    }

    /// Whether [`Self::gpu`] would wait: the GPU is neither open nor failed to open.
    pub fn is_opening(&self) -> bool {
        !matches!(
            self.shared.state.lock().gpu,
            Held::Open(_) | Held::Failed(_)
        )
    }

    /// Returns once the GPU is open, or failed to open, which the next [`Self::gpu`] says: opens it
    /// on this thread where no other opens it.
    pub fn wait_until_open(&self) {
        let shared = &self.shared;
        loop {
            {
                let mut state = shared.state.lock();
                match &state.gpu {
                    Held::Open(_) | Held::Failed(_) => return,
                    Held::Opening | Held::LettingGo => {}
                    Held::Closed => {
                        state.gpu = Held::Opening;
                        drop(state);
                        shared.opened(shared.open_now().map_or_else(Held::Failed, Held::Open));
                        return;
                    }
                }
            }
            shared.bell.wait(&*shared.runtime, || {
                let changing = matches!(shared.state.lock().gpu, Held::Opening | Held::LettingGo);
                (!changing).then_some(())
            });
        }
    }
}

impl<T: Send + Sync + 'static> Drop for Lease<T> {
    /// The last one's drop starts the time after which the context goes, or, with the owner gone,
    /// lets it go now.
    fn drop(&mut self) {
        let shared = &self.shared;
        let (gone, watch) = {
            let mut state = shared.state.lock();
            state.leases -= 1;
            if state.leases != 0 {
                return;
            }
            state.idle_since = shared.runtime.now();
            if state.gone {
                (state.take_idle(Held::Closed), false)
            } else {
                let watch = !state.watched && matches!(state.gpu, Held::Open(_) | Held::Opening);
                state.watched |= watch;
                (None, watch)
            }
        };
        drop(gone);
        if watch {
            shared.watch();
        }
    }
}

/// Runs `work` up to `times` times on the open GPU of `lease`, each with its number, until it
/// answers `false`: a thread's work that no session waits for, each time a step of the exit gate
/// ([`Runtime::exit_step_at`]). It ends where the session's lease, or the GPU's owner, went, and a
/// lease is held for each run alone, so that the work keeps the context open no longer than the one
/// run a session's end finds it in; what a run left on the GPU goes with the context, after it
/// ([`OnDemand::new`]'s `before_let_go`).
pub(crate) fn optional_work<T: Send + Sync + 'static>(
    runtime: &dyn Runtime,
    lease: &Weak<Lease<T>>,
    times: usize,
    mut work: impl FnMut(usize, &Arc<T>) -> bool,
) {
    for n in 0..times {
        let Some(_step) = runtime.exit_step() else {
            park_for_good()
        };
        let Some(lease) = lease.upgrade().filter(|lease| lease.has_owner()) else {
            return;
        };
        let Ok(gpu) = lease.gpu() else { return };
        if !work(n, &gpu) {
            return;
        }
    }
}

/// Where a decoder or an encoder has its GPU from: one held open, or a lease of one that is
/// opened on demand, which what is made with it holds as long as it lives.
#[derive(Clone)]
pub enum GpuSource {
    /// A GPU held open.
    Held(Arc<Gpu>),
    /// A lease of one opened on demand.
    Leased(Arc<Lease>),
}

impl GpuSource {
    /// The open GPU ([`Lease::gpu`]).
    pub fn gpu(&self) -> Result<Arc<Gpu>, Error> {
        match self {
            Self::Held(gpu) => Ok(Arc::clone(gpu)),
            Self::Leased(lease) => lease.gpu(),
        }
    }

    /// What gives some of the GPU's memory back where it is full: a leased one's.
    pub(crate) fn room(&self) -> Option<&Room> {
        match self {
            Self::Held(_) => None,
            Self::Leased(lease) => Some(&lease.shared.room),
        }
    }

    /// What waits until the GPU is open or failed to open ([`Lease::wait_until_open`]), where
    /// [`Self::gpu`] would wait; `None` where it would not.
    pub fn opening(&self) -> Option<Box<dyn FnOnce() + Send>> {
        match self {
            Self::Leased(lease) if lease.is_opening() => {
                let lease = Arc::clone(lease);
                Some(Box::new(move || lease.wait_until_open()))
            }
            Self::Held(_) | Self::Leased(_) => None,
        }
    }
}

impl From<Arc<Gpu>> for GpuSource {
    fn from(gpu: Arc<Gpu>) -> Self {
        Self::Held(gpu)
    }
}

impl From<&Arc<Gpu>> for GpuSource {
    fn from(gpu: &Arc<Gpu>) -> Self {
        Self::Held(Arc::clone(gpu))
    }
}

impl From<Arc<Lease>> for GpuSource {
    fn from(lease: Arc<Lease>) -> Self {
        Self::Leased(lease)
    }
}

impl From<&GpuSource> for GpuSource {
    fn from(source: &GpuSource) -> Self {
        source.clone()
    }
}

#[cfg(test)]
mod tests;
