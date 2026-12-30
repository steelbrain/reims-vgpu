//! The process-wide platform and the panic-hook install.
//!
//! The process-wide state (the serial number set, the latest IOSurface host device) lives in one
//! platform instance (D17), so every public constructor goes through the process's: [`platform`],
//! one `RtPlatform` per process, made on first use. Making it installs the aborting panic hook
//! first (6.5), and on Windows the handler whose lines name a fault's module and offset
//! (`faults.rs`), then the stderr logger if `REIMS_VGPU_LOG` asks for it
//! (`reims_vgpu_vulkan::core::logging::init`), and has the graphics device's threads keep their
//! whole names for the pacing line (`reims_vgpu_graphics::threads`). Every function of the C API
//! installs the hook too, before its body runs, since some make no platform.

use std::sync::{Arc, Once, OnceLock};

use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::work::{is_our_thread, spawn_driver};
use reims_vgpu_vulkan::rt_platform::device::serves_a_device;

static PLATFORM: OnceLock<Arc<RtPlatform>> = OnceLock::new();
static HOOK: Once = Once::new();

/// The process's platform where [`platform`] has made it, without making it.
pub(crate) fn made() -> Option<&'static Arc<RtPlatform>> {
    PLATFORM.get()
}

/// The process's platform (D17), made on first use: the panic hook first, the logger, then one
/// `RtPlatform`.
pub fn platform() -> Arc<RtPlatform> {
    let platform = PLATFORM
        .get_or_init(|| {
            install_panic_hook();
            reims_vgpu_vulkan::core::logging::init();
            reims_vgpu_graphics::threads::on_start(device_thread_started);
            reims_vgpu_graphics::threads::hand_to(reims_vgpu_vulkan::core::work::standby::hand);
            #[cfg(target_os = "linux")]
            log::info!(
                "on the guest's wake path, QEMU's KVM vCPU threads and main loop and the device's \
                 control, ring 0, queue and refresh threads and rt's submit and completion threads \
                 ask the scheduler for a {} us CPU slice; the lane, compile, into-pages and decode \
                 workers' threads, the UI thread and the device's other threads keep its own",
                reims_vgpu_vulkan::os::WAKE_SLICE_NS / 1000
            );
            Arc::new(RtPlatform::new())
        })
        .clone();
    // A unit test's process lets go of the device as the test's thread ends (`rt_test_end`).
    #[cfg(all(test, unix))]
    crate::rt_test_end::process_platform(&platform);
    platform
}

/// What each thread the graphics device starts runs first (`reims_vgpu_graphics::threads`): its
/// control, refresh, ring 0 and queue threads. It is the library's for its life
/// ([`install_panic_hook`]), keeps its whole name for the pacing line
/// (`reims_vgpu_vulkan::pacing`), and, on the guest's wake path, asks the scheduler for the
/// shortest CPU slice it grants on Linux, and for the walk threads' QoS class on macOS
/// (`reims_vgpu_vulkan::os::ask_wake_slice`).
fn device_thread_started() {
    reims_vgpu_vulkan::core::work::become_ours();
    reims_vgpu_vulkan::pacing::name_this_thread();
    reims_vgpu_vulkan::os::ask_wake_slice();
}

/// [`reims_vgpu_vulkan::core::work::standby::start`]: `body` on a thread named `name` that was born
/// before, where one stands ready.
/// For work a guest may wait for, off its wake path: the thread asks for no CPU slice of its own.
pub(crate) use reims_vgpu_vulkan::core::work::standby::start as start_waited;

/// [`spawn_driver`] for a thread whose birth no guest waits for, off its wake path: `why` says how
/// that is. A birth can wait for the disk (`reims_vgpu_vulkan::core::work::standby`); work a guest
/// may wait for goes to [`start_waited`]. It keeps its whole name for the pacing line
/// (`reims_vgpu_vulkan::pacing`).
pub(crate) fn spawn_unwaited<T: Send + 'static>(
    name: impl Into<String>,
    why: &'static str,
    body: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<T>> {
    debug_assert!(!why.is_empty());
    spawn_driver(name, move || {
        reims_vgpu_vulkan::pacing::name_this_thread();
        body()
    })
}

/// Whether a panic on the current thread is the library's ([`install_panic_hook`]).
fn panics_here_are_ours() -> bool {
    is_our_thread() || (std::thread::current().name()).is_some_and(serves_a_device)
}

/// The line the hook writes before it aborts.
pub(crate) fn hook_message(info: &dyn std::fmt::Display) -> String {
    format!("reims-vgpu: panic: {info}\n")
}

/// Installs the panic hook of architecture 6.5, once per process. A panic is a bug, and a panic
/// in the library's code (on one of its threads, in one of its queue blocks, in a Metal completion
/// handler, inside a public entry point or a C export, each marked by `work::enter_ours`, or on one
/// of the runtime's threads that serve the device, [`serves_a_device`]) ends the
/// process as a death does: one line on stderr, then `abort()`, before anything unwinds, so no
/// panic crosses into the host's frames and no drop runs first. Inside a refusal scope (the
/// graphics lane's ops) it is refused as a death there is: the line is written, and the panic
/// unwinds to the scope, which refuses the op (`reims_vgpu_vulkan::core::raise::refusals`, "Panics"). A
/// panic anywhere else is the host's own, and goes to the previous hook.
///
/// On Windows it adds, with the hook, the exception handler whose lines name a fault's module
/// and offset (`faults.rs`): a fault anywhere in the process, the host's or a driver's too.
pub fn install_panic_hook() {
    HOOK.call_once(|| {
        #[cfg(all(windows, target_arch = "x86_64"))]
        crate::faults::install();
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if panics_here_are_ours() {
                let line = hook_message(info);
                if reims_vgpu_vulkan::core::raise::refusals::refuses_panics() {
                    reims_vgpu_vulkan::core::logging::write_stderr(&line);
                    return;
                }
                reims_vgpu_vulkan::core::logging::write_last(&line);
                #[allow(clippy::disallowed_methods)] // a panic's abort (6.5)
                std::process::abort();
            }
            previous(info);
        }));
    });
}

#[cfg(test)]
mod tests {

    use std::process::Command;

    use reims_vgpu_vulkan::core::testkit::child::{exit_signal, no_core_at_spawn};
    use reims_vgpu_vulkan::rt_platform::device::{RUNTIME_THREADS, STANDBY_THREADS};

    use super::*;

    /// Re-runs this test binary on one test with `var`, a name and its value, set, leaving no core
    /// should it die.
    fn child(test: &str, (var, value): (&str, &str)) -> std::process::Output {
        no_core_at_spawn(&mut Command::new(std::env::current_exe().unwrap()))
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(var, value)
            .output()
            .unwrap()
    }

    /// A panic of ours inside a refusal scope is refused there, its line written, and the process
    /// goes on; outside every scope the hook still ends the process. In a child, with the
    /// capture off, as the product runs.
    #[test]
    fn a_panic_in_a_refusal_scope_is_refused_and_the_process_goes_on() {
        use reims_vgpu_vulkan::core::raise::death::DeathId;
        use reims_vgpu_vulkan::core::raise::refusals::refusing;
        if std::env::var_os("RVG_SCOPED_PANIC_CHILD").is_some() {
            reims_vgpu_vulkan::core::testkit::capture::set_capture_enabled(false);
            install_panic_hook();
            let _ours = reims_vgpu_vulkan::core::work::enter_ours();
            let r: Result<(), _> = refusing(|| panic!("in a guest op"));
            assert_eq!(r.unwrap_err().id, DeathId::Panic);
            // This child writes the next line itself, not through the log's thread, which may still
            // have the refused panic's line to write.
            reims_vgpu_vulkan::core::logging::finish();
            let _ = std::io::Write::write_all(&mut std::io::stderr(), b"the process goes on\n");
            panic!("outside every scope");
        }
        let out = child(
            "singleton::tests::a_panic_in_a_refusal_scope_is_refused_and_the_process_goes_on",
            ("RVG_SCOPED_PANIC_CHILD", "1"),
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(exit_signal(out.status), Some(6), "{out:?}");
        let refused = stderr
            .find("reims-vgpu: panic: ")
            .expect("the refused panic's line");
        let goes_on = stderr
            .find("the process goes on")
            .expect("the process went on");
        let ended = stderr
            .rfind("outside every scope")
            .expect("the panic outside");
        assert!(refused < goes_on && goes_on < ended, "{stderr}");
    }

    /// platform() is one per process (D17). In a child: making the platform installs the aborting
    /// hook, which must not meet the death-capture panics of this binary's fake-platform tests.
    #[test]
    fn one_platform_per_process() {
        if std::env::var_os("RVG_PLATFORM_CHILD").is_some() {
            let a = platform();
            let b = platform();
            assert!(Arc::ptr_eq(&a, &b));
            // The hook is in: a panic on our thread now aborts.
            let _ours = reims_vgpu_vulkan::core::work::enter_ours();
            panic!("after platform()");
        }
        let out = child(
            "singleton::tests::one_platform_per_process",
            ("RVG_PLATFORM_CHILD", "1"),
        );
        assert_eq!(exit_signal(out.status), Some(6), "{out:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("reims-vgpu: "));
    }

    /// The hook message names the crate and the panic
    #[test]
    fn hook_message_text() {
        assert_eq!(hook_message(&"boom"), "reims-vgpu: panic: boom\n");
    }

    /// A panic on our thread aborts before unwinding (6.5, D9): the child panics inside
    /// `enter_ours` holding a value whose drop would print.
    #[test]
    fn panic_on_our_thread_aborts_before_unwinding() {
        if std::env::var_os("RVG_HOOK_OURS_CHILD").is_some() {
            struct Loud;
            impl Drop for Loud {
                fn drop(&mut self) {
                    println!("DROPPED");
                }
            }
            install_panic_hook();
            let _ours = reims_vgpu_vulkan::core::work::enter_ours();
            let _l = Loud;
            panic!("ours panic");
        }
        let out = child(
            "singleton::tests::panic_on_our_thread_aborts_before_unwinding",
            ("RVG_HOOK_OURS_CHILD", "1"),
        );
        assert_eq!(exit_signal(out.status), Some(6), "{out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stdout.contains("DROPPED"), "{stdout}");
        assert!(
            stderr.contains("reims-vgpu: ") && stderr.contains("ours panic"),
            "{stderr}"
        );
    }

    /// A panic on a thread of the device's, of the decoder's or of the runtime's that serve the
    /// device ends the process, outside every entry point too, so that none of them goes alone and
    /// leaves the guest waiting for good
    #[test]
    fn a_panic_on_a_thread_that_serves_the_guest_ends_the_process() {
        if let Some(at) = std::env::var_os("RVG_HOOK_THREAD_CHILD") {
            install_panic_hook();
            let gone = || -> () { panic!("on its own thread") };
            let thread = match at.to_str().unwrap() {
                "device" => std::thread::Builder::new().spawn(move || {
                    device_thread_started();
                    gone();
                }),
                "decoder" => spawn_driver("x", gone),
                runtime => (std::thread::Builder::new().name(runtime.to_owned())).spawn(gone),
            };
            let _ = thread.unwrap().join();
            return;
        }
        let test = "singleton::tests::a_panic_on_a_thread_that_serves_the_guest_ends_the_process";
        let ours = ["device", "decoder", STANDBY_THREADS];
        for at in ours.iter().chain(&RUNTIME_THREADS) {
            let out = child(test, ("RVG_HOOK_THREAD_CHILD", at));
            assert_eq!(exit_signal(out.status), Some(6), "{at}: {out:?}");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(stderr.contains("reims-vgpu: panic: "), "{at}: {stderr}");
        }
    }

    /// A panic on another thread goes to the previous hook and unwinds (the host's own panic is not
    /// ours to end)
    #[test]
    fn panic_elsewhere_defers_to_the_previous_hook() {
        if std::env::var_os("RVG_HOOK_OTHER_CHILD").is_some() {
            struct Loud;
            impl Drop for Loud {
                fn drop(&mut self) {
                    println!("DROPPED");
                }
            }
            install_panic_hook();
            install_panic_hook(); // once only: a second install changes nothing
            let _l = Loud;
            panic!("host panic");
        }
        let out = child(
            "singleton::tests::panic_elsewhere_defers_to_the_previous_hook",
            ("RVG_HOOK_OTHER_CHILD", "1"),
        );
        assert_eq!(exit_signal(out.status), None, "{out:?}");
        assert!(!out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stdout.contains("DROPPED"), "{stdout}");
        assert!(!stderr.contains("reims-vgpu: "), "{stderr}");
        assert!(stderr.contains("host panic"), "{stderr}");
    }
}
