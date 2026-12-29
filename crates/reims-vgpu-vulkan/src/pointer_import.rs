//! What a test asks before it has the GPU import the process's memory by its pointer
//! (`VK_EXT_external_memory_host`): whether that can lock up the machine it runs on. On a Radeon,
//! Linux older than 7.3.10 can lock up the whole machine as such an import is closed while the kernel
//! compacts memory (docs/testing.md, "Tests that disturb the host"). A landing's runs leave these
//! tests out there, by nextest's `radeon-userptr` profile, and a run that names no profile meets
//! this: the test fails, and makes no import. Only the tests' builds have it (`testkit`).

use crate::rt_platform::RtDevice;

/// AMD's PCI vendor ID.
const AMD: u32 = 0x1002;

/// The first Linux whose amdgpu closes such an import right.
const MENDED: (u32, u32, u32) = (7, 3, 10);

/// Panics, as the test fails, where an import of this process's memory by its pointer into `device`
/// can lock up the machine (the module doc). A test that makes such an import calls it as it has its
/// device, before anything else; `scripts/internal/test_archive_test.py` holds that each test the
/// profile names does, and that the profile names each that does.
#[allow(clippy::panic)] // A test's failure, in the `testkit` build other crates' tests link
pub fn check(device: &RtDevice) {
    let kernel = cfg!(target_os = "linux")
        .then(|| std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default());
    if let Some(why) = refusal(device.facts().vendor_id, kernel.as_deref()) {
        panic!("{why}");
    }
}

/// Why a test makes no such import into a GPU of PCI vendor `vendor` under the Linux of release
/// `kernel`, `None` on another system; `None` where it may. A release that does not read as one
/// counts as older.
fn refusal(vendor: u32, kernel: Option<&str>) -> Option<String> {
    let kernel = kernel?.trim();
    if vendor != AMD || release(kernel).is_some_and(|release| release >= MENDED) {
        return None;
    }
    Some(format!(
        "not run: this test has the GPU import the process's memory by its pointer, which on a \
         Radeon can lock up the whole machine under a Linux older than 7.3.10, and this is \
         {kernel:?}: run the tests here with nextest's --profile radeon-userptr, which leaves it out"
    ))
}

/// The version of the kernel release `7.3.8-1-x`: 7, 3 and 8, a part it does not give 0. `None`
/// where it starts with no number.
fn release(kernel: &str) -> Option<(u32, u32, u32)> {
    let numbers = kernel
        .split(|c: char| !c.is_ascii_digit() && c != '.')
        .next()?;
    let mut parts = numbers.split('.').map(|part| part.parse().ok());
    let mut next = || parts.next().flatten();
    Some((next()?, next().unwrap_or(0), next().unwrap_or(0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Radeon's test makes no import by pointer under a Linux older than 7.3.10, compared by its
    /// numbers, or one whose release cannot be read, and says which kernel it met.
    #[test]
    fn a_radeon_under_an_older_linux_makes_no_import_by_pointer() {
        for kernel in [
            "7.3.9",
            "7.3.9-3-x",
            "7.3",
            "7.3-rc4",
            "7.2.90\n",
            "6.12.1",
            "",
            "x",
        ] {
            let why = refusal(AMD, Some(kernel)).expect(kernel);
            assert!(why.contains(&format!("{:?}", kernel.trim())), "{why}");
        }
        for kernel in [
            "7.3.10",
            "7.3.10-1-x\n",
            "7.3.11",
            "7.4.0-rc1",
            "7.4",
            "7.10.1",
            "8.0",
        ] {
            assert_eq!(refusal(AMD, Some(kernel)), None, "{kernel}");
        }
    }

    /// Another vendor's card, and another system, take the import whatever the version.
    #[test]
    fn another_vendors_gpu_or_another_system_makes_it() {
        for vendor in [0x10de, 0x8086, 0x106b] {
            assert_eq!(refusal(vendor, Some("7.3.9")), None);
        }
        assert_eq!(refusal(AMD, None), None);
    }
}
