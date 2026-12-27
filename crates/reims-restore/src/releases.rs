//! The earlier macOS releases offered to download beside the current one, which Apple's catalog
//! lists (catalog.rs): the catalog drops a release as the next one comes, but its IPSW stays on
//! Apple's CDN, where only its whole URL finds it, and Apple goes on signing it for virtual Macs
//! for as long as it chooses (signed.rs asks before a download).
//!
//! An entry is a promise that its release installs. It is here once a restore by this tool has
//! reached Setup Assistant, and once these were read from Apple: the file's size, the version
//! and build its BuildManifest gives, and a ticket for each request a restore makes
//! (docs/design.md, "Downloading IPSWs"). The list is short on purpose: the last release of each
//! major version from macOS 14 (macOS 27's was 27.3.1 on 2026-12-22), and 27.2.1, the release the
//! restore's tickets and layout were checked against. One the catalog still lists is offered once
//! ([`crate::catalog::offered`]).

use anyhow::{Result, bail, ensure};

use crate::catalog::{self, Entry};

/// The size of the kernel's display class, `IOMobileFramebufferLegacy`, in each arm64 macOS whose
/// IPSW Apple serves, oldest first, as its metaclass gives it (read from each IPSW's kernelcache).
/// The class changes between releases, and the guest's display driver shows nothing on one of a
/// size it has no row for. macOS 14.0 is Darwin 23.0, the first the driver loads on.
const DISPLAY_CLASSES: &[(&str, u32)] = &[
    ("14.0", 0x1880),
    ("14.1", 0x1880),
    ("14.1.1", 0x1880),
    ("14.1.2", 0x1880),
    ("14.2", 0x1880),
    ("14.2.1", 0x1880),
    ("14.3", 0x1888),
    ("14.3.1", 0x1888),
    ("14.4", 0x1888),
    ("14.4.1", 0x1888),
    ("14.5", 0x18a0),
    ("14.6", 0x18a0),
    ("14.6.1", 0x18a0),
    ("15.0", 0x1958),
    ("15.0.1", 0x1958),
    ("15.1", 0x1958),
    ("15.1.1", 0x1958),
    ("15.2", 0x1980),
    ("15.3", 0x1980),
    ("15.3.1", 0x1980),
    ("15.3.2", 0x1980),
    ("15.4", 0x1980),
    ("15.4.1", 0x1980),
    ("15.5", 0x1980),
    ("15.6", 0x19c0),
    ("15.6.1", 0x19c0),
    ("26.0", 0x1a78),
    ("26.0.1", 0x1a78),
    ("26.1", 0x1aa8),
    ("26.2", 0x1aa8),
    ("26.3", 0x1af8),
    ("26.3.1", 0x1af8),
    ("26.4", 0x1af8),
    ("26.4.1", 0x1af8),
    ("26.5", 0x1af8),
    ("26.5.1", 0x1af8),
    ("26.5.2", 0x1af8),
    ("26.6", 0x1af8),
    ("26.6.1", 0x1af8),
    ("26.6.2", 0x1af8),
    ("27.0", 0x1dd8),
    ("27.0.1", 0x1dd8),
    ("27.2", 0x1de0),
    ("27.2.1", 0x1de0),
    ("27.3", 0x23a0),
    ("27.3.1", 0x23a0),
];

/// The sizes the driver has a row for: guest/kext/src/RgfxLegacySwapLayout.hpp's, in its order.
const DRIVEN: &[u32] = &[
    0x1880, 0x1888, 0x18a0, 0x1958, 0x1980, 0x19c0, 0x1a78, 0x1aa8, 0x1af8, 0x1dd8, 0x1de0, 0x23a0,
];

/// The newest macOS, its version's first two numbers, whose display class was looked at: the last
/// of [`DISPLAY_CLASSES`]. A new release goes in there once its class is read, with a row of the
/// driver's where it changed.
fn newest_display() -> [u32; 2] {
    let [major, minor, _] = numbers(DISPLAY_CLASSES[DISPLAY_CLASSES.len() - 1].0);
    [major, minor]
}

/// A version's three numbers, 0 for each it leaves out.
pub(crate) fn numbers(version: &str) -> [u32; 3] {
    let mut n = version.split('.').map(|n| n.parse().unwrap_or(0));
    [(); 3].map(|()| n.next().unwrap_or(0))
}

/// Refuses macOS `version` where the guest's display driver shows nothing on it, naming one to take
/// instead: before a download, which would be for nothing, and before a restore. That is one newer
/// than any the driver was held against, or one of a display class it has no row for. One nobody
/// looked at goes on, with what to tell the user first.
pub fn check_display(version: &str) -> Result<Option<String>> {
    check_display_of(version, DRIVEN)
}

/// [`check_display`] for a driver that shows the sizes in `driven`.
fn check_display_of(version: &str, driven: &[u32]) -> Result<Option<String>> {
    let asked = numbers(version);
    let [major, minor] = newest_display();
    ensure!(
        [asked[0], asked[1]] <= [major, minor],
        "macOS {version} is newer than this version of reims-vgpu knows: its display driver has \
         been checked up to macOS {major}.{minor}, and the VM's window could stay black. Update \
         reims-vgpu, or install one of {}",
        catalog::entry_names(&entries())
    );
    let class = DISPLAY_CLASSES.iter().find(|(v, _)| numbers(v) == asked);
    match class {
        Some((_, size)) if driven.contains(size) => Ok(None),
        Some(_) => bail!(
            "macOS {version} isn't supported yet: with reims-vgpu's display driver, the VM's \
             window would stay black. {}",
            instead(asked[0])
        ),
        None => Ok(Some(format!(
            "nobody has tried macOS {version} with reims-vgpu's display driver, and the VM's \
             window could stay black. {}",
            instead(asked[0])
        ))),
    }
}

/// [`check_display`] for a macOS already on a disk, whose kernel says the size of its display class,
/// `class`: one Apple serves no IPSW of, as 26.7.5, is known by it too. Where the kernel didn't say,
/// what is known of `version`.
pub fn check_display_class(version: &str, class: Option<u32>) -> Result<Option<String>> {
    match class {
        Some(size) if DRIVEN.contains(&size) => Ok(None),
        Some(_) => bail!(
            "macOS {version} isn't supported yet: with reims-vgpu's display driver, the VM's window \
             would stay black. The newest ones that work are {}",
            catalog::entry_names(&entries())
        ),
        None => check_display(version),
    }
}

/// Whether macOS `version` is one the guest's display driver is known to show: what `latest` is
/// chosen from ([`catalog::pick`]).
pub fn works(version: &str) -> bool {
    matches!(check_display(version), Ok(None))
}

/// What to install in place of a macOS `major` that shows no picture: the table's of that major,
/// else all of them.
fn instead(major: u32) -> String {
    let same = RELEASES.iter().find(|r| numbers(r.version)[0] == major);
    match same {
        Some(r) => format!(
            "Install macOS {} instead: --ipsw {0} downloads it",
            r.version
        ),
        None => format!(
            "Install one of {} instead",
            catalog::entry_names(&entries())
        ),
    }
}

/// A release in the table.
pub struct Release {
    pub version: &'static str,
    pub build: &'static str,
    pub url: &'static str,
    /// The IPSW's length in bytes.
    pub size: u64,
    /// The IPSW's SHA-1, in lowercase hex.
    pub sha1: &'static str,
}

/// The table, newest first.
pub const RELEASES: &[Release] = &[
    Release {
        version: "27.3.1",
        build: "26C91",
        url: "https://updates.cdn-apple.com/2026FallFCS/b4fd2908-58c9-4027-b19b-0a631089ba22/UniversalMac_27.3.1_26C91_Restore.ipsw",
        size: 25_731_481_818,
        sha1: "5069a448777fa91c545c0175efa9fae459804ea1",
    },
    Release {
        version: "27.2.1",
        build: "26B131",
        url: "https://updates.cdn-apple.com/2026FallFCS/c202a724-db7e-4d56-917b-110aa0226507/UniversalMac_27.2.1_26B131_Restore.ipsw",
        size: 25_595_954_706,
        sha1: "834e8fd6d68520b2cabf0dc66cea28c2fc1462df",
    },
    Release {
        version: "26.6.2",
        build: "25G83",
        url: "https://updates.cdn-apple.com/2026SummerFCS/fullrestores/140-75212/A2A24B94-1FC1-45A3-93F7-C51B02AF1F4D/UniversalMac_26.6.2_25G83_Restore.ipsw",
        size: 19_772_231_540,
        sha1: "4833c12d9d8d330d47216edbcaaf8cb4b926c99a",
    },
    Release {
        version: "15.6.1",
        build: "24G90",
        url: "https://updates.cdn-apple.com/2025SummerFCS/fullrestores/093-10809/CFD6DD38-DAF0-40DA-854F-31AAD1294C6F/UniversalMac_15.6.1_24G90_Restore.ipsw",
        size: 16_814_137_790,
        sha1: "a19ba56bb931769580060647a466c5b2d09da761",
    },
    Release {
        version: "14.6.1",
        build: "23G93",
        url: "https://updates.cdn-apple.com/2024SummerFCS/fullrestores/062-52859/932E0A8F-6644-4759-82DA-F8FA8DEA806A/UniversalMac_14.6.1_23G93_Restore.ipsw",
        size: 14_790_601_661,
        sha1: "eb53bb5843675c4ab86765353322841941926c90",
    },
];

/// The table's releases as entries to download, newest first.
pub fn entries() -> Vec<Entry> {
    RELEASES
        .iter()
        .map(|r| Entry {
            version: r.version.to_owned(),
            build: r.build.to_owned(),
            url: r.url.to_owned(),
            sha1: Some(r.sha1.to_owned()),
            size: Some(r.size),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each entry is one a download takes and a guest runs: on Apple's CDN, under Apple's name
    /// for its version and build, with a whole SHA-1 and an IPSW's size, of macOS 14 or later,
    /// and no build whose first boot always fails.
    #[test]
    fn the_table_holds_only_releases_that_can_be_downloaded_and_installed() {
        for r in RELEASES {
            let e = format!("{} ({})", r.version, r.build);
            crate::http::check_url(r.url).unwrap();
            let name = r.url.rsplit('/').next().unwrap();
            assert_eq!(
                catalog::name_parts(name),
                Some((r.version.to_owned(), r.build.to_owned())),
                "{e}"
            );
            assert_eq!(r.sha1.len(), 40, "{e}");
            assert!(
                r.sha1
                    .bytes()
                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
                "{e}"
            );
            assert!((10_000_000_000..40_000_000_000).contains(&r.size), "{e}");
            let major: u32 = r.version.split('.').next().unwrap().parse().unwrap();
            assert!(major >= 14, "{e}");
            assert!(!crate::pipeline::ALWAYS_FAILS.contains(&r.build), "{e}");
        }
    }

    /// A release newer than the display driver knows is refused, and the message names what can be
    /// installed; the table's releases are taken, with nothing to tell.
    #[test]
    fn a_release_newer_than_the_display_driver_knows_is_refused() {
        for r in RELEASES {
            assert_eq!(check_display(r.version).unwrap(), None, "{}", r.version);
            assert!(works(r.version), "{}", r.version);
        }
        assert_eq!(check_display("27").unwrap(), None);
        for newer in ["27.4", "27.10.1", "28", "28.0"] {
            let e = check_display(newer).unwrap_err().to_string();
            assert!(e.contains(&format!("macOS {newer} is newer")), "{e}");
            assert!(e.contains("27.3.1 (26C91)"), "{e}");
            assert!(!works(newer), "{newer}");
        }
    }

    /// The driver shows every release looked at. One it does not show is refused by name, with the
    /// one to take instead; one nobody looked at goes on, and the user is told.
    #[test]
    fn a_release_the_driver_shows_nothing_on_is_refused_by_name() {
        for (version, size) in DISPLAY_CLASSES {
            assert!(works(version), "{version}");
            let others: Vec<u32> = DRIVEN.iter().copied().filter(|s| s != size).collect();
            let e = check_display_of(version, &others).unwrap_err().to_string();
            assert!(
                e.starts_with(&format!("macOS {version} isn't supported")),
                "{e}"
            );
            let major = numbers(version)[0];
            let other = RELEASES.iter().find(|r| numbers(r.version)[0] == major);
            let other = other.unwrap().version;
            assert!(e.ends_with(&format!("--ipsw {other} downloads it")), "{e}");
        }
        for unread in ["14.9", "15.7.1", "13.6", "27.3.9"] {
            let told = check_display(unread).unwrap().expect("a warning");
            assert!(told.contains(&format!("macOS {unread} with")), "{told}");
            assert!(told.contains("nstall"), "{told}");
            assert!(!works(unread), "{unread}");
        }
    }

    /// The sizes held as driven are the driver's own rows, and each is some release's.
    #[test]
    fn the_driven_display_classes_are_the_drivers_rows() {
        let rows = include_str!("../../../guest/kext/src/RgfxLegacySwapLayout.hpp");
        let rows: Vec<u32> = (rows.lines())
            .filter_map(|l| l.trim().strip_prefix("{\"")?.split(", 0x").nth(1))
            .map(|size| u32::from_str_radix(size, 16).unwrap())
            .collect();
        assert_eq!(rows, DRIVEN);
        for size in DRIVEN {
            assert!(DISPLAY_CLASSES.iter().any(|(_, s)| s == size), "{size:#x}");
        }
        let sorted = DISPLAY_CLASSES.is_sorted_by(|a, b| numbers(a.0) < numbers(b.0));
        assert!(sorted, "oldest first, each release once");
    }

    /// docs/using-reims-ctl.md names the table's releases, for a user who reads it before the tool.
    #[test]
    fn the_docs_name_the_tables_releases() {
        let doc = include_str!("../../../docs/using-reims-ctl.md");
        for r in RELEASES {
            assert!(
                doc.contains(r.version),
                "docs/using-reims-ctl.md: {}",
                r.version
            );
        }
    }

    #[test]
    fn the_table_is_newest_first_with_each_release_once() {
        for w in RELEASES.windows(2) {
            assert_eq!(
                catalog::newer(w[0].version, w[0].build, w[1].version, w[1].build),
                std::cmp::Ordering::Greater,
                "{} before {}",
                w[0].version,
                w[1].version
            );
        }
    }
}
