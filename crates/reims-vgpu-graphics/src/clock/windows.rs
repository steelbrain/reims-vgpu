//! The clock on Windows: the performance counter (`QueryPerformanceCounter`), the host time domain
//! Vulkan's calibrated timestamps name there (`VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR`), so
//! the GPU's times the device reports and this clock are one.

use std::num::NonZeroU64;
use std::sync::OnceLock;

use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

/// Returns the cached `QueryPerformanceFrequency` (fixed at boot on Windows).
fn qpc_frequency() -> Option<NonZeroU64> {
    static FREQ: OnceLock<Option<NonZeroU64>> = OnceLock::new();
    *FREQ.get_or_init(|| {
        let mut frequency = 0i64;
        // SAFETY: writes one integer; cannot fail on Windows XP or later.
        unsafe { QueryPerformanceFrequency(&mut frequency) };
        u64::try_from(frequency).ok().and_then(NonZeroU64::new)
    })
}

/// The host's monotonic clock, in nanoseconds: the counter's ticks scaled by its frequency, which
/// is fixed at boot.
pub(crate) fn now_ns() -> u64 {
    let mut ticks = 0i64;
    // SAFETY: writes the one integer it is given, and cannot fail on Windows XP or later.
    unsafe { QueryPerformanceCounter(&mut ticks) };
    let ticks = u128::from(u64::try_from(ticks).unwrap_or(0));
    let Some(frequency) = qpc_frequency() else {
        return 0;
    };
    let nanos = ticks.saturating_mul(1_000_000_000) / u128::from(frequency.get());
    u64::try_from(nanos).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cached performance counter frequency is non-zero and consistent across calls.
    #[test]
    fn qpc_frequency_is_cached_and_nonzero() {
        assert!(qpc_frequency().is_some());
        assert_eq!(qpc_frequency(), qpc_frequency());
    }
}
