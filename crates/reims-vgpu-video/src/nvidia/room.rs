//! Room on a GPU whose memory is full ([`Room`], [`made_in_room`]).
//!
//! CUDA and NVDEC take the GPU's own memory or answer `CUDA_ERROR_OUT_OF_MEMORY`. The host's
//! Vulkan device goes on in the host's memory where the GPU's is full, so a guest's app that takes
//! all it is told of leaves nothing for the video engine, and nothing says so until a decoder is
//! made. A picture that fails there costs the guest more than the picture: VideoToolbox's HEVC
//! decoder answers the rest of its session with an error. So what the video engine needs is asked
//! for again, for [`WAIT`] at most, before it is refused:
//!
//! - What the GPU's owner can do without is given back first ([`Room::give_back_by`]: the images
//!   of surfaces no texture uses, the memory the Vulkan device was given back and has yet to free),
//!   and again before each try, as more of it comes free as the GPU's work ends.
//! - Where a wait ran out, no other is waited within [`RESTED`]: what is asked for meanwhile is
//!   asked for once more, after memory is given back, as an app may ask for a decoder at every
//!   picture, and each would hold up the guest's other work.
//! - The caller then has a last way to ask for less (`nvdec::decoder`: fewer decode surfaces).
//!
//! NVENC's sessions wait the same way (`nvenc::in_room`).
//!
//! Each wait is logged at warn with what was asked for, what the GPU had free and how it ended, as
//! a report's log is the only place a user's full GPU shows; a try without one, at debug.

use std::fmt::Display;
use std::time::Duration;

use crate::core::runtime::{MonoTime, Runtime};
use crate::core::sync::Mutex;
use crate::nvidia::error::Error;

/// How long a GPU that is out of memory is asked again. The thread that asks may take the guest's
/// command buffers, whose other work waits meanwhile, and a guest's player that sees no picture for
/// longer gives up by itself.
const WAIT: Duration = Duration::from_secs(2);

/// How long after a wait that ran out a GPU out of memory is not waited for again.
const RESTED: Duration = Duration::from_secs(10);

/// The first pause between two tries, doubled at each up to [`LONGEST_PAUSE`].
const FIRST_PAUSE: Duration = Duration::from_millis(10);

/// The longest pause between two tries: the host's Vulkan runtime frees what it holds idle once it
/// has been quiet for a second.
const LONGEST_PAUSE: Duration = Duration::from_millis(160);

/// Gives back what it can do without of a GPU's memory, on the calling thread, and says what, for
/// the log.
type GivesBack = Box<dyn Fn() -> String + Send + Sync>;

/// What can give back some of a GPU's memory, for the video engine to have it.
#[derive(Default)]
pub(crate) struct Room {
    givers: Mutex<Vec<GivesBack>>,
    /// When a GPU that is out of memory may be waited for again ([`RESTED`]).
    rested: Mutex<MonoTime>,
}

impl Room {
    /// Has `gives` asked too each time the GPU is out of memory, from any thread.
    pub(crate) fn give_back_by(&self, gives: GivesBack) {
        self.givers.lock().push(gives);
    }

    /// Asks each, and says what they gave.
    pub(crate) fn give_back(&self) -> String {
        let gave: Vec<String> = self.givers.lock().iter().map(|gives| gives()).collect();
        if gave.is_empty() {
            return "nothing to give back".to_owned();
        }
        gave.join("; ")
    }

    /// How long from `now` the GPU may be waited for.
    fn wait(&self, now: MonoTime) -> Duration {
        if now < *self.rested.lock() {
            Duration::ZERO
        } else {
            WAIT
        }
    }

    /// A wait ran out at `now`.
    fn ran_out(&self, now: MonoTime) {
        *self.rested.lock() = now.saturating_add(RESTED);
    }
}

/// What `make` makes, asked again on `runtime`'s clock for [`WAIT`] at most while it answers that
/// the GPU is out of memory ([`Error::is_out_of_memory`]), `room` asked for some before each try.
/// `make` is given how long it was waited so far, [`WAIT`] in the one try where a wait ran out within
/// [`RESTED`]. Any other answer is `make`'s at once. `what`
/// names it in the log, with what the GPU has free.
pub(crate) fn made_in_room<T, W: Display>(
    runtime: &dyn Runtime,
    room: Option<&Room>,
    what: impl Fn() -> W,
    mut make: impl FnMut(Duration) -> Result<T, Error>,
) -> Result<T, Error> {
    let first = match make(Duration::ZERO) {
        Err(error) if error.is_out_of_memory() => error,
        made => return made,
    };
    let give_back = || room.map_or_else(|| "no memory to give back".to_owned(), Room::give_back);
    // Not among the line's arguments, which are left out where no log takes it.
    let gave = give_back();
    let start = runtime.now();
    let wait = room.map_or(WAIT, |room| room.wait(start));
    let level = if wait.is_zero() {
        log::Level::Debug
    } else {
        log::Level::Warn
    };
    log::log!(
        level, kind:% = first;
        "the GPU is out of memory for {}: {first}; asked again for {} ms at most: {gave}",
        what(),
        wait.as_millis()
    );
    let deadline = start.saturating_add(wait);
    let (mut pause, mut tries) = (FIRST_PAUSE, 1u32);
    loop {
        // The one try where nothing is waited for takes what the last of a wait would.
        let answer = make(if wait.is_zero() {
            WAIT
        } else {
            runtime.elapsed_since(start)
        });
        tries += 1;
        let now = runtime.now();
        match answer {
            Err(error) if error.is_out_of_memory() && now < deadline => {}
            Err(error) => {
                if let Some(room) = room
                    && !wait.is_zero()
                    && error.is_out_of_memory()
                {
                    room.ran_out(now);
                }
                log::log!(
                    level, kind:% = error;
                    "no room for {} after {tries} tries in {} ms: {error}",
                    what(),
                    runtime.elapsed_since(start).as_millis()
                );
                return Err(error);
            }
            Ok(made) => {
                log::log!(
                    level,
                    "room for it after {} ms, at try {tries}",
                    runtime.elapsed_since(start).as_millis()
                );
                return Ok(made);
            }
        }
        runtime.sleep_until(now.saturating_add(pause).min(deadline));
        pause = (pause * 2).min(LONGEST_PAUSE);
        give_back();
    }
}

/// The video engine's memory refused to a test, as on a full GPU, with the GPU's memory left free.
#[cfg(any(test, feature = "testkit"))]
pub mod refused {
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::core::sync::Mutex;
    use crate::nvidia::cuda::ffi::CUDA_ERROR_OUT_OF_MEMORY;
    use crate::nvidia::error::Error;
    use crate::nvidia::nvenc::ffi::NV_ENC_ERR_OUT_OF_MEMORY;

    /// How many makes of a decoder are refused from now on, each taken off as it is.
    pub static DECODERS: AtomicU32 = AtomicU32::new(0);

    /// The most decode surfaces a decoder is made with, where it isn't 0.
    pub static MOST_SURFACES: AtomicU32 = AtomicU32::new(0);

    /// How many opens of a GPU's context are refused from now on, each taken off as it is.
    pub static CONTEXTS: AtomicU32 = AtomicU32::new(0);

    /// The NVENC call that is refused from now on, and how often, each taken off as it is.
    pub static ENCODER: Mutex<Option<(&'static str, u32)>> = Mutex::new(None);

    /// `NV_ENC_ERR_OUT_OF_MEMORY` of NVENC's `call`, where [`ENCODER`] has one left of it.
    pub(crate) fn encoder_at(call: &'static str) -> Result<(), Error> {
        match &mut *ENCODER.lock() {
            Some((refused, left)) if *refused == call && *left > 0 => *left -= 1,
            _ => return Ok(()),
        }
        Err(Error::Nvenc {
            call,
            status: NV_ENC_ERR_OUT_OF_MEMORY,
            message: "refused for a test".to_owned(),
        })
    }

    /// `CUDA_ERROR_OUT_OF_MEMORY` of `call`, where one of `of` is left.
    pub(crate) fn one_of(of: &AtomicU32, call: &'static str) -> Result<(), Error> {
        let left = of.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
        left.map_or(Ok(()), |_| Err(out_of_memory(call)))
    }

    /// The same of a decoder with `surfaces` decode surfaces ([`MOST_SURFACES`]).
    pub(crate) fn decoder_of(surfaces: u32) -> Result<(), Error> {
        let most = MOST_SURFACES.load(Ordering::SeqCst);
        if most != 0 && surfaces > most {
            return Err(out_of_memory("cuvidCreateDecoder"));
        }
        one_of(&DECODERS, "cuvidCreateDecoder")
    }

    pub(crate) fn out_of_memory(call: &'static str) -> Error {
        Error::Cuda {
            call,
            code: CUDA_ERROR_OUT_OF_MEMORY,
            message: "refused for a test".to_owned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::core::runtime::MonoTime;

    /// A clock that a sleep moves on at once.
    #[derive(Default)]
    struct Slept(Mutex<MonoTime>);

    impl Runtime for Slept {
        fn spawn(&self, _: &'static str, _: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
            unreachable!("no thread is started")
        }

        fn now(&self) -> MonoTime {
            *self.0.lock()
        }

        fn wait_until(
            &self,
            _: &crate::core::sync::Condvar,
            _: &mut crate::core::sync::MutexGuard<'_, crate::core::runtime::Rings>,
            _: MonoTime,
        ) -> crate::core::runtime::TimedOut {
            unreachable!("no bell is waited for")
        }

        fn sleep_until(&self, deadline: MonoTime) {
            let mut now = self.0.lock();
            *now = deadline.max(*now);
        }
    }

    fn full() -> Error {
        refused::out_of_memory("cuvidCreateDecoder")
    }

    /// A GPU that is out of memory until the third time its owner gives some back is asked again
    /// until then, with more given back before each try; and its maker answers what it made.
    #[test]
    fn a_full_gpu_is_asked_again_once_its_owner_gave_memory_back() {
        let (room, given) = (Room::default(), Arc::new(AtomicU32::new(0)));
        let gives = Arc::clone(&given);
        room.give_back_by(Box::new(move || {
            format!("{} given", gives.fetch_add(1, Ordering::SeqCst) + 1)
        }));
        let (clock, tries) = (Slept::default(), Cell::new(0));
        let made = made_in_room(
            &clock,
            Some(&room),
            || "a decoder",
            |_| {
                tries.set(tries.get() + 1);
                if given.load(Ordering::SeqCst) < 3 {
                    Err(full())
                } else {
                    Ok(7)
                }
            },
        );
        assert_eq!((made, tries.get()), (Ok(7), 4));
        assert_eq!(
            clock.now(),
            MonoTime::from_nanos(30_000_000),
            "10 and 20 ms"
        );
    }

    /// A GPU that stays full is waited for once in a while, not for each picture of an app that asks
    /// for a decoder again at each: until then it is asked once more, with memory given back.
    #[test]
    fn a_gpu_that_stays_full_is_not_waited_for_again_at_once() {
        let (clock, room, tries) = (Slept::default(), Room::default(), Cell::new(0));
        let ask = || {
            let (start, before) = (clock.now(), tries.get());
            let made = made_in_room(
                &clock,
                Some(&room),
                || "a decoder",
                |_| {
                    tries.set(tries.get() + 1);
                    Err::<(), _>(full())
                },
            );
            assert_eq!(made, Err(full()));
            (clock.elapsed_since(start), tries.get() - before)
        };
        assert_eq!(ask().0, WAIT);
        assert_eq!(ask(), (Duration::ZERO, 2));
        clock.sleep_until(clock.now().saturating_add(RESTED));
        assert_eq!(ask().0, WAIT);
    }

    /// One that stays full is refused once the wait is over, and an error of another kind at once.
    #[test]
    fn a_gpu_that_stays_full_is_refused_after_the_wait_and_another_error_at_once() {
        let clock = Slept::default();
        let refused = made_in_room(&clock, None, || "a decoder", |_| Err::<(), _>(full()));
        assert_eq!(refused, Err(full()));
        assert_eq!(clock.now(), MonoTime::default().saturating_add(WAIT));

        let (clock, tries) = (Slept::default(), Cell::new(0));
        let other = Error::Unsupported("a size".to_owned());
        let refused = made_in_room(
            &clock,
            None,
            || "a decoder",
            |_| {
                tries.set(tries.get() + 1);
                Err::<(), _>(other.clone())
            },
        );
        assert_eq!((refused, tries.get()), (Err(other), 1));
        assert_eq!(clock.now(), MonoTime::default());
    }
}
