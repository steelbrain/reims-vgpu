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

use anyhow::{Result, ensure};

use crate::catalog::{self, Entry};

/// The newest macOS, its version's first two numbers, whose display the guest's display driver
/// knows: the last row of guest/kext/src/RgfxLegacySwapLayout.hpp. macOS's display class changes
/// between releases, and the driver shows nothing on one whose class it doesn't know, so a new
/// release goes in here once its class is checked, with a row of its own there where it changed.
const NEWEST_DISPLAY: [u32; 2] = [27, 3];

/// Refuses macOS `version` where it is newer than the newest the guest's display driver knows:
/// before a download, which would be for nothing, and before a restore.
pub fn check_display(version: &str) -> Result<()> {
    let [major, minor] = NEWEST_DISPLAY;
    let mut asked = version.split('.').map(|n| n.parse().unwrap_or(0));
    let asked = [asked.next().unwrap_or(0), asked.next().unwrap_or(0)];
    ensure!(
        asked <= NEWEST_DISPLAY,
        "macOS {version} is newer than this version of reims-vgpu knows: its display driver has \
         been checked up to macOS {major}.{minor}, and the VM's window could stay black. Update \
         reims-vgpu, or install one of {}",
        catalog::entry_names(&entries())
    );
    Ok(())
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
    /// installed; every release it knows is taken, the table's among them. The newest one is the
    /// last the driver lists.
    #[test]
    fn a_release_newer_than_the_display_driver_knows_is_refused() {
        for r in RELEASES {
            check_display(r.version).unwrap();
        }
        for known in ["14.0", "27", "27.0.1", "27.3", "27.3.9"] {
            check_display(known).unwrap();
        }
        for newer in ["27.4", "27.10.1", "28", "28.0"] {
            let e = check_display(newer).unwrap_err().to_string();
            assert!(e.contains(&format!("macOS {newer} is newer")), "{e}");
            assert!(e.contains("27.3.1 (26C91)"), "{e}");
        }
        let layouts = include_str!("../../../guest/kext/src/RgfxLegacySwapLayout.hpp");
        let last = layouts
            .lines()
            .filter_map(|l| l.trim().strip_prefix("{\"")?.split('"').next())
            .next_back()
            .unwrap();
        assert_eq!(last, NEWEST_DISPLAY.map(|n| n.to_string()).join("."));
    }

    /// README.md names the table's releases, for a user who reads it before the tool.
    #[test]
    fn the_readme_names_the_tables_releases() {
        let readme = include_str!("../../../README.md");
        for r in RELEASES {
            assert!(readme.contains(r.version), "README.md: {}", r.version);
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
