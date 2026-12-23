//! [`run`]: what every public entry point runs inside, its last release included.
//!
//! An entry marks its thread as the library's (a panic then aborts at its op, 6.5) and pushes a
//! real autorelease pool. No handler is live in it, so a raise in it dies at the raise. When the
//! entry's work returns, the pool pops, before the call returns to the host: what Metal
//! autoreleases on the host's thread (a `+0` result, such as a frame's command buffer) goes there,
//! not in the host's pool, which a host in C does not have, so no uncommitted buffer outlives the
//! call and holds one of its queue's 64 slots.
//!
//! An entry is also a step of the exit gate ([`reims_vgpu_vulkan::exit_gate`]), since any may
//! call the GPU's driver: the C API's calls, the device's callbacks on its threads and on the
//! host's, and the jobs of its lanes, compile threads and surface workers, which run inside one.
//! The process's exit waits for the entries in progress, and an entry begun after it began on any
//! thread but the exiting one parks its thread for good before its body runs, so no work of the
//! library's runs beside the driver's destructors. An entry inside another is part of it.

use reims_vgpu_vulkan::core::raise::RaiseResult;
use reims_vgpu_vulkan::core::rt::{Pool, enter_ours};

/// A raise that reaches an entry point: nothing catches it there, so it ends the process.
pub(crate) fn no_catch<T>(r: RaiseResult<T>) -> T {
    r.unwrap_or_else(|raised| raised.fatal())
}

/// Runs one entry's `body` marked as ours, inside a real pool, which pops when `body` returns
/// (module doc). An entry reached inside another (a release of the last reference inside a call)
/// pushes its own. Once the process's exit began, an entry on any thread but the exiting one
/// parks its thread for good instead (module doc).
pub(crate) fn run<T>(body: impl FnOnce() -> T) -> T {
    let Some(_step) = reims_vgpu_vulkan::exit_gate::step() else {
        reims_vgpu_vulkan::exit_gate::stay()
    };
    let _ours = enter_ours();
    let pool = Pool::here();
    let r = body();
    drop(pool);
    r
}

/// Runs `body` on this thread as a part of an entry in progress on another, which waits for it
/// to end (a helper's walk of a range of the command buffer a lane's job walks,
/// `graphics/decode/helpers.rs`): marked as ours and inside a real pool, as [`run`]
/// does, but no step of the exit gate of its own. The entry it is part of holds one
/// until `body` ends, so no work of `body`'s runs beside the driver's destructors; one of its
/// own, begun once the process's exit began, would park this thread for good, and the entry
/// waiting for it, and so the exit, would never end.
pub(crate) fn run_within<T>(body: impl FnOnce() -> T) -> T {
    let _ours = enter_ours();
    let pool = Pool::here();
    let r = body();
    drop(pool);
    r
}

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::core::rt::is_our_thread;

    use super::*;

    /// The body of an entry, and of work within one, runs marked as ours, and the mark goes after
    /// it; an entry inside another restores the outer one's.
    #[test]
    fn an_entry_runs_marked_as_ours_and_the_mark_goes_after() {
        let got = run(|| {
            assert!(is_our_thread());
            assert!(run(is_our_thread));
            assert!(is_our_thread());
            7
        });
        assert_eq!(got, 7);
        assert!(!is_our_thread());
        assert!(run_within(is_our_thread));
        assert!(!is_our_thread());
    }

    /// With the real pool: what the body autoreleases goes when the pool pops, before `run`
    /// returns. In a child, since the pool is installed for the process.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_entry_pops_its_pool_before_it_returns() {
        use objc2::rc::Retained;
        use objc2::runtime::{AnyObject, NSObject};

        fn retain_count(o: &NSObject) -> usize {
            // SAFETY: `-retainCount` of a live object.
            unsafe { objc2::msg_send![o, retainCount] }
        }

        if std::env::var_os("RVG_ENTRY_POOL_CHILD").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "entry::tests::an_entry_pops_its_pool_before_it_returns",
                    "--test-threads=1",
                ])
                .env("RVG_ENTRY_POOL_CHILD", "1")
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            assert!(
                String::from_utf8_lossy(&out.stdout).contains(" 1 passed"),
                "{out:?}"
            );
            return;
        }
        reims_vgpu_vulkan::os::install_process_services();
        let object = NSObject::new();
        let alone = retain_count(&object);
        let body = || {
            let pooled = Retained::autorelease_ptr(object.clone());
            assert!(!pooled.cast::<AnyObject>().is_null());
            retain_count(&object)
        };
        for inside in [run(body), run_within(body)] {
            // The pool's reference while the body ran; after it only ours is left.
            assert_eq!(inside, alone + 1);
            assert_eq!(retain_count(&object), alone);
        }
    }
}
