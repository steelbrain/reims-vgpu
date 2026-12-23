//! [`polled`]: a look repeated until it finds what it waits for, or a bound of time has passed.
//!
//! The bound is read from the clock at each look. One counted in the sleeps between the looks runs
//! late by what each sleep does: 1,000 sleeps of 1 ms took 1.3 s on Linux, and 7 to 8 s on busy
//! macOS and Windows hosts (**measured** 2026-12-23), with the VM standing still for all of it
//! where its thread or QEMU's lock waits.

use std::time::Duration;

use reims_vgpu_graphics::trip::now_ns;

/// Calls `look` every `step` until it answers `Ok`, or an answer comes `bound` or more after the
/// start: its last answer. It is called once at the least.
pub(crate) fn polled<T, E>(
    bound: Duration,
    step: Duration,
    look: impl FnMut() -> Result<T, E>,
) -> Result<T, E> {
    polled_on(now_ns, || std::thread::sleep(step), bound, look)
}

/// [`polled`] on the clock `now`, in nanoseconds, with `pause` between two looks.
fn polled_on<T, E>(
    now: impl Fn() -> u64,
    mut pause: impl FnMut(),
    bound: Duration,
    mut look: impl FnMut() -> Result<T, E>,
) -> Result<T, E> {
    let by = now().saturating_add(u64::try_from(bound.as_nanos()).unwrap_or(u64::MAX));
    loop {
        let found = look();
        if found.is_ok() || now() >= by {
            return found;
        }
        pause();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// The looks a wait of 1 s makes, and the milliseconds it takes, where each pause takes
    /// `pause_ms` and the look `at` finds it.
    fn looks(pause_ms: u64, at: u32) -> (Result<u32, u32>, u64) {
        let (clock, mut looks) = (Cell::new(5_000_000), 0);
        let found = polled_on(
            || clock.get(),
            || clock.set(clock.get() + pause_ms * 1_000_000),
            Duration::from_secs(1),
            || {
                looks += 1;
                if looks == at { Ok(looks) } else { Err(looks) }
            },
        );
        (found, clock.get() / 1_000_000 - 5)
    }

    /// A host whose sleeps run late does not stretch the bound: it ends at the first look past it.
    #[test]
    fn late_sleeps_do_not_stretch_the_bound() {
        assert_eq!(looks(1, 0), (Err(1001), 1000));
        assert_eq!(looks(7, 0), (Err(144), 1001));
        assert_eq!(looks(3000, 0), (Err(2), 3000));
    }

    /// What a look finds ends the wait at once, at the last look too.
    #[test]
    fn a_look_that_finds_it_ends_the_wait() {
        assert_eq!(looks(7, 1), (Ok(1), 0));
        assert_eq!(looks(7, 3), (Ok(3), 14));
        assert_eq!(looks(3000, 2), (Ok(2), 3000));
    }
}
