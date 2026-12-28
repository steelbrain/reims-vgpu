//! The line the library writes on stderr where the guest's graphics drivers are of another build
//! than the host (docs/api.md, "The guest drivers' lines"; docs/graphics-kext/design.md, "The
//! guest's bundle, told to the host"), once a boot, in one write, whatever `REIMS_VGPU_LOG` says,
//! so what starts the VM can tell its user why the guest's desktop runs without Metal (reims-ctl
//! reads it from QEMU's log):
//! - [`LEFT`], where the guest's graphics driver left the device at its read of `VERSION`
//!   (`Host::guest_driver_left`): its kexts are of another wire version;
//! - [`BUNDLE`], where the guest's accelerator found a Metal bundle of another build, or none,
//!   as WindowServer opened the display (`Host::guest_bundle`), with RgfxGate's install pass;
//! - [`BUNDLE_USED`], where it found its own bundle on a later boot of the same run, after a
//!   [`BUNDLE`] line: the guest's restart let RgfxGate replace the bundle.
//!
//! And, each time the VM came back from a suspend or a stop, or the host from its sleep, whether
//! the guest's kext set macOS's clock (`Host::guest_clock`): [`CLOCK_SET`] or [`CLOCK_NOT_SET`].
//!
//! A guest whose drivers and bundle are the host's version gets no line of them, and so does the
//! installer's or Recovery's, which RgfxGate installs nothing into: they draw without Metal on
//! every host.

use reims_vgpu_graphics::GuestBundle;
use reims_vgpu_graphics::wire::{
    RGFX_GATE_FAILED, RGFX_GATE_INSTALLED, RGFX_GATE_NO_DATA_VOLUME, RGFX_GATE_NONE,
    RGFX_GATE_PRESENT, RGFX_GATE_REFUSED, RGFX_GATE_RUNNING, RGFX_GATE_SKIPPED, RGFX_GATE_TAGGED,
    RGFX_GATE_UNTOLD, RGFX_GUEST_BUNDLE_ABSENT, RGFX_GUEST_BUNDLE_GATE_BUSY,
    RGFX_GUEST_BUNDLE_NOT_ADMITTED, RGFX_GUEST_BUNDLE_OTHER_VERSION, RGFX_GUEST_BUNDLE_OURS,
    RGFX_VERSION,
};
use std::sync::atomic::{AtomicBool, Ordering};

/// How the line starts where the guest's graphics driver left the device at `VERSION`.
pub(crate) const LEFT: &str = "reims-vgpu: guest drivers left: ";

/// How the line starts where the guest's accelerator found no Metal bundle of its build.
pub(crate) const BUNDLE: &str = "reims-vgpu: guest bundle not used: ";

/// How the line starts where the guest's accelerator found its own bundle after a [`BUNDLE`] line.
pub(crate) const BUNDLE_USED: &str = "reims-vgpu: guest bundle used: ";

/// How the line starts where the guest's kext set macOS's clock.
pub(crate) const CLOCK_SET: &str = "reims-vgpu: guest clock set: ";

/// How the line starts where the guest's kext found no way to set macOS's clock.
pub(crate) const CLOCK_NOT_SET: &str = "reims-vgpu: guest clock not set: ";

/// The line for whether the guest's kext `set` macOS's clock.
pub(crate) fn clock_line(set: bool) -> String {
    if set {
        format!("{CLOCK_SET}macOS counts the time the VM stood still as time asleep\n")
    } else {
        format!(
            "{CLOCK_NOT_SET}the guest's graphics driver didn't find the step macOS's kernel takes \
             at a wake, so macOS's clock may be behind by the time the VM stood still\n"
        )
    }
}

/// What this process told of the guest's bundle: whether its last line was a [`BUNDLE`] line.
#[derive(Default)]
pub(crate) struct Told {
    not_used: AtomicBool,
}

impl Told {
    /// The line for `bundle`, what the guest's accelerator found on this boot: [`bundle_line`]'s,
    /// or the [`BUNDLE_USED`] line where it found its own after a [`BUNDLE`] line; none where it
    /// found its own and no line said otherwise.
    pub(crate) fn line(&self, bundle: GuestBundle) -> Option<String> {
        match bundle_line(bundle) {
            Some(line) => {
                self.not_used.store(true, Ordering::Relaxed);
                Some(line)
            }
            None if bundle.found == RGFX_GUEST_BUNDLE_OURS
                && self.not_used.swap(false, Ordering::Relaxed) =>
            {
                Some(format!(
                    "{BUNDLE_USED}the guest's Metal bundle is of this host's wire version, \
                     {RGFX_VERSION}, on this boot, so macOS draws its desktop with Metal again\n"
                ))
            }
            None => None,
        }
    }
}

/// The line where the guest's graphics driver left the device at its read of `VERSION`.
pub(crate) fn left_line() -> String {
    format!(
        "{LEFT}macOS's graphics driver read the device's wire version, {RGFX_VERSION}, and left \
         the device: the guest's reims-vgpu kexts are of another build than this host's, so \
         macOS draws its desktop in software, without Metal\n"
    )
}

/// The line for `bundle`, what the guest's accelerator found; none where it found its own, or in
/// the installer or Recovery, where RgfxGate skips its install (`RGFX_GATE_SKIPPED`).
fn bundle_line(bundle: GuestBundle) -> Option<String> {
    if bundle.gate == RGFX_GATE_SKIPPED {
        return None;
    }
    let found = match bundle.found {
        RGFX_GUEST_BUNDLE_OURS => return None,
        RGFX_GUEST_BUNDLE_OTHER_VERSION if bundle.version != 0 => format!(
            "the guest's Metal bundle is of wire version {}, and its graphics driver and this \
             host speak {RGFX_VERSION}",
            bundle.version
        ),
        RGFX_GUEST_BUNDLE_OTHER_VERSION => format!(
            "the guest's Metal bundle is of another wire version than its graphics driver and \
             this host, which speak {RGFX_VERSION}"
        ),
        RGFX_GUEST_BUNDLE_ABSENT => {
            "the guest has no Metal bundle in /Library/GPUBundles".to_string()
        }
        RGFX_GUEST_BUNDLE_GATE_BUSY => {
            "RgfxGate's install of the guest's Metal bundle had not ended as WindowServer opened \
             the display"
                .to_string()
        }
        RGFX_GUEST_BUNDLE_NOT_ADMITTED => {
            "RgfxGate did not put its own Metal bundle in place, and macOS loads no other"
                .to_string()
        }
        other => format!("the guest's accelerator found its Metal bundle unusable ({other})"),
    };
    Some(format!(
        "{BUNDLE}{found}, so macOS draws its desktop in software, without Metal; RgfxGate, which \
         replaces the bundle as macOS boots: {}\n",
        gate(bundle)
    ))
}

/// RgfxGate's install pass, as `bundle` gives it, in words.
fn gate(bundle: GuestBundle) -> String {
    match bundle.gate {
        RGFX_GATE_NONE => "none ran".to_string(),
        RGFX_GATE_RUNNING => "its pass had not ended".to_string(),
        RGFX_GATE_UNTOLD => {
            "an RgfxGate older than the graphics driver ran, which installs its own bundle"
                .to_string()
        }
        RGFX_GATE_PRESENT => "found its own bundle in place".to_string(),
        RGFX_GATE_INSTALLED => "installed its own bundle".to_string(),
        RGFX_GATE_TAGGED => "tagged its own bundle in place".to_string(),
        RGFX_GATE_FAILED => match bundle.errno {
            0 => "its write of the bundle failed".to_string(),
            e => format!("its write of the bundle failed ({})", errno(e)),
        },
        RGFX_GATE_NO_DATA_VOLUME => {
            "gave up waiting for the Data volume, which had not mounted about 60 s into the boot"
                .to_string()
        }
        RGFX_GATE_SKIPPED => "installs nothing in the installer or Recovery".to_string(),
        RGFX_GATE_REFUSED => "could not start its install".to_string(),
        other => format!("pass {other}"),
    }
}

/// macOS's `errno` `e`, named where it is one a write of the bundle meets.
fn errno(e: u32) -> String {
    let name = match e {
        1 => "EPERM, the operation is not permitted",
        5 => "EIO, an input/output error",
        13 => "EACCES, permission denied",
        28 => "ENOSPC, no space left on macOS's disk",
        30 => "EROFS, a read-only file system",
        _ => return format!("error {e}"),
    };
    format!("error {e}, {name}")
}

/// Writes `line` on stderr after its time, in one write, so it never interleaves with another
/// thread's (`reims_vgpu_vulkan::core::logging::write_stderr`).
pub(crate) fn write(line: &str) {
    reims_vgpu_vulkan::core::logging::write_stderr(line);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle(found: u32, version: u32, gate: u32, errno: u32) -> GuestBundle {
        GuestBundle {
            found,
            version,
            gate,
            errno,
        }
    }

    /// The line of a driver that left at `VERSION` names the host's version and says the desktop
    /// runs without Metal, in one line.
    #[test]
    fn a_driver_that_left_gets_one_line() {
        let line = left_line();
        assert!(line.starts_with(LEFT) && line.ends_with('\n'), "{line}");
        assert_eq!(line.matches('\n').count(), 1);
        assert!(
            line.contains(&format!("wire version, {RGFX_VERSION},"))
                && line.contains("without Metal"),
            "{line}"
        );
    }

    /// A bundle of the host's version gets no line; another version's names both versions and
    /// RgfxGate's pass, its failure's errno by name; one RgfxGate did not put there, none, or a
    /// pass under way, say so.
    #[test]
    fn a_bundle_of_another_version_names_both_and_rgfxgate() {
        assert_eq!(
            bundle_line(bundle(RGFX_GUEST_BUNDLE_OURS, 0, RGFX_GATE_PRESENT, 0)),
            None
        );
        let other = bundle_line(bundle(
            RGFX_GUEST_BUNDLE_OTHER_VERSION,
            2,
            RGFX_GATE_UNTOLD,
            0,
        ))
        .unwrap();
        assert!(
            other.starts_with(BUNDLE) && other.ends_with('\n'),
            "{other}"
        );
        assert!(
            other.contains("wire version 2, and its graphics driver and this host speak 3")
                && other.contains("an RgfxGate older than the graphics driver ran"),
            "{other}"
        );
        let full = bundle_line(bundle(
            RGFX_GUEST_BUNDLE_OTHER_VERSION,
            2,
            RGFX_GATE_FAILED,
            28,
        ))
        .unwrap();
        assert!(full.contains("error 28, ENOSPC, no space left"), "{full}");
        let late = bundle_line(bundle(
            RGFX_GUEST_BUNDLE_OTHER_VERSION,
            2,
            RGFX_GATE_NO_DATA_VOLUME,
            0,
        ))
        .unwrap();
        assert!(
            late.contains("gave up waiting for the Data volume"),
            "{late}"
        );
        // An older build's of the same wire version, which an update left at a full disk.
        let kept = bundle_line(bundle(
            RGFX_GUEST_BUNDLE_NOT_ADMITTED,
            0,
            RGFX_GATE_FAILED,
            28,
        ))
        .unwrap();
        assert!(
            kept.contains("macOS loads no other, so macOS draws its desktop in software")
                && kept.contains("error 28, ENOSPC, no space left"),
            "{kept}"
        );
        let none = bundle_line(bundle(RGFX_GUEST_BUNDLE_ABSENT, 0, RGFX_GATE_NONE, 0)).unwrap();
        assert!(
            none.contains("no Metal bundle") && none.contains("none ran"),
            "{none}"
        );
        let busy =
            bundle_line(bundle(RGFX_GUEST_BUNDLE_GATE_BUSY, 0, RGFX_GATE_RUNNING, 0)).unwrap();
        assert!(busy.contains("had not ended"), "{busy}");
        // The installer and Recovery: no line, whatever was found.
        assert_eq!(
            bundle_line(bundle(RGFX_GUEST_BUNDLE_ABSENT, 0, RGFX_GATE_SKIPPED, 0)),
            None
        );
    }

    /// A boot that finds the host's bundle after one that did not says so once; one that finds it
    /// with no line before says nothing.
    #[test]
    fn a_later_boot_with_the_bundle_says_it_is_used_again() {
        let told = Told::default();
        let ours = bundle(RGFX_GUEST_BUNDLE_OURS, 0, RGFX_GATE_PRESENT, 0);
        assert_eq!(told.line(ours), None);
        let old = told
            .line(bundle(
                RGFX_GUEST_BUNDLE_OTHER_VERSION,
                2,
                RGFX_GATE_NO_DATA_VOLUME,
                0,
            ))
            .unwrap();
        assert!(old.starts_with(BUNDLE), "{old}");
        let again = told
            .line(bundle(RGFX_GUEST_BUNDLE_OURS, 0, RGFX_GATE_INSTALLED, 0))
            .unwrap();
        assert!(
            again.starts_with(BUNDLE_USED) && again.ends_with('\n') && again.contains("with Metal"),
            "{again}"
        );
        assert_eq!(told.line(ours), None);
    }

    /// Whether the clock was set gets one line, each with the start reims-ctl looks for.
    #[test]
    fn a_clock_set_or_not_gets_one_line() {
        for (set, starts) in [(true, CLOCK_SET), (false, CLOCK_NOT_SET)] {
            let line = clock_line(set);
            assert!(line.starts_with(starts) && line.ends_with('\n'), "{line}");
            assert_eq!(line.matches('\n').count(), 1);
        }
    }
}
