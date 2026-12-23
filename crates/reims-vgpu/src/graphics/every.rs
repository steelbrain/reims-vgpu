//! The threads that write a diagnostic's lines at a period, each where the filter names its target
//! (`super::summary`, `super::trip`, `super::copy_counts`, `super::decode::work`).

use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, Deadline};

/// Starts a thread named `name` that calls `lines` every `period` with `platform`'s clock, on
/// which it waits, and the time since the call before, where the filter names `target`
/// (`core::logging::asked`): whether it did.
pub(crate) fn every<P: Platform>(
    target: &str,
    name: &str,
    period: Duration,
    platform: &Arc<P>,
    mut lines: impl FnMut(&P::Clock, Duration) + Send + 'static,
) -> bool {
    if !reims_vgpu_vulkan::core::logging::asked(target) {
        return false;
    }
    let platform = Arc::clone(platform);
    #[expect(
        clippy::disallowed_types,
        reason = "no driver runs on it: it logs counters"
    )]
    let made = std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            reims_vgpu_vulkan::pacing::name_this_thread();
            // Off the guest's wake path, maybe started from a thread on it.
            reims_vgpu_vulkan::os::keep_kernel_slice();
            let clock = platform.clock();
            let mut since = clock.now_mono();
            loop {
                clock.sleep_until(Deadline::Mono(since.saturating_add(period)));
                let now = clock.now_mono();
                let over = now.saturating_duration_since(since);
                since = now;
                lines(clock, over);
            }
        });
    made.is_ok()
}
