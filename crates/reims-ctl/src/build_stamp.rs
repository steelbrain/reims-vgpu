//! reims-ctl's build stamp, which its build script reads at each build (`build.rs`), and
//! `reims-ctl --version` and a report's system.txt show (`REIMS_CTL_STAMP`; the crate compiles
//! this module for its tests alone): the commit the checkout is at, `git rev-parse HEAD`, with
//! `-dirty` where a tracked file of the tree differed from it or git could not say, and `unknown`
//! for a build outside a checkout (no git, or no commit), which never fails the build. Left aside as the tree is compared: submodules, and the workspace's `Cargo.lock`,
//! which is committed without metal2vulkan's git `source` lines and which every build of the
//! library writes them back into. The build script reads it again where the checkout's HEAD or
//! index moves, or reims-ctl's sources change. A diagnostic: nothing decides on it.
//!
//! It reads the build's version too ([`read_version`]), which `reims-ctl --version` shows before
//! the stamp (`REIMS_CTL_VERSION`), and reims-restore's build script, which includes this module,
//! gives `reims-restore --version` (`REIMS_RESTORE_VERSION`): a commit's version is its committer
//! date in UTC and the first 7 characters of its hash, `2026-12-05.c5bc54c`, a property of the
//! commit, so every build of one commit has the same. The release workflow
//! (`.github/workflows/release.yml`) gives it in [`VERSION_VAR`]; a build given none reads it from
//! git, and one outside a checkout is [`UNVERSIONED`]. A diagnostic too: nothing decides on it.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The stamp of a tree whose `git rev-parse HEAD` answered `head` and whose status
/// ([`STATUS`]) answered `status`, each `None` where git failed (the module doc).
pub fn stamp(head: Option<&str>, status: Option<&str>) -> String {
    let Some(head) = head.map(str::trim).filter(|h| !h.is_empty()) else {
        return "unknown".to_owned();
    };
    match status {
        Some(status) if status.trim().is_empty() => head.to_owned(),
        _ => format!("{head}-dirty"),
    }
}

/// The status the stamp reads: the tracked files that differ from HEAD, but those the module doc
/// leaves aside.
pub const STATUS: [&str; 7] = [
    "status",
    "--porcelain",
    "--untracked-files=no",
    "--ignore-submodules",
    "--",
    ".",
    ":(exclude)Cargo.lock",
];

/// What `git -C <dir> <args>` writes on its stdout, where it runs and succeeds.
pub fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The stamp of the tree at `root`, read from git.
pub fn read(root: &Path) -> String {
    let head = git(root, &["rev-parse", "HEAD"]);
    let status = head.as_ref().and_then(|_| git(root, &STATUS));
    stamp(head.as_deref(), status.as_deref())
}

/// The files of the checkout at `root` whose change moves HEAD or the index: its HEAD and index,
/// the branch's ref HEAD names, and the packed refs, those that exist (Cargo runs a build script
/// again at every build for a path that does not).
pub fn git_files(root: &Path) -> Vec<PathBuf> {
    let dir = |args: &[&str]| git(root, args).map(|d| PathBuf::from(d.trim()));
    let mut files = Vec::new();
    if let Some(own) = dir(&["rev-parse", "--absolute-git-dir"]) {
        files.push(own.join("HEAD"));
        files.push(own.join("index"));
    }
    if let Some(common) = dir(&["rev-parse", "--path-format=absolute", "--git-common-dir"]) {
        if let Some(branch) = git(root, &["symbolic-ref", "-q", "HEAD"]) {
            files.push(common.join(branch.trim()));
        }
        files.push(common.join("packed-refs"));
    }
    files.retain(|f| f.exists());
    files
}

/// The variable a build is given its version in, by the release workflow: a version as
/// [`is_version`] reads one. Empty is the same as unset.
pub const VERSION_VAR: &str = "REIMS_VGPU_VERSION";

/// The version of a build given none, outside a checkout.
pub const UNVERSIONED: &str = "unversioned";

/// The version of the commit whose `git show -s --format='%H %ct'` answered `show`: its committer
/// date in UTC, `yyyy-mm-dd`, a dot, and the first 7 characters of its hash. `None` where `show`
/// is not such an answer.
pub fn version_of(show: &str) -> Option<String> {
    let (hash, time) = show.trim().split_once(' ')?;
    let time: i64 = time.parse().ok()?;
    if hash.len() < 7 || !hash.bytes().all(is_hex) {
        return None;
    }
    let (year, month, day) = civil_date(time.div_euclid(86_400));
    Some(format!("{year:04}-{month:02}-{day:02}.{}", &hash[..7]))
}

/// Whether `v` is a version as [`version_of`] writes one: `yyyy-mm-dd.` and 7 lowercase hex digits.
pub fn is_version(v: &str) -> bool {
    v.len() == 18
        && v.bytes().enumerate().all(|(i, c)| match i {
            4 | 7 => c == b'-',
            10 => c == b'.',
            0..=9 => c.is_ascii_digit(),
            _ => is_hex(c),
        })
}

/// A lowercase hex digit, as git writes a hash.
fn is_hex(c: u8) -> bool {
    c.is_ascii_digit() || (b'a'..=b'f').contains(&c)
}

/// The date, (year, month, day), of the day `days` after 1970-01-01 in the proleptic Gregorian
/// calendar (Howard Hinnant's `civil_from_days`).
fn civil_date(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

/// The build's version: `given`, [`VERSION_VAR`]'s value, where the build is given one, which
/// must be a version; else that of the commit whose `git show` answered `show` ([`version_of`]);
/// else [`UNVERSIONED`]. An error names a given value that is not a version.
pub fn version(given: Option<&str>, show: Option<&str>) -> Result<String, String> {
    match given.filter(|v| !v.is_empty()) {
        Some(v) if is_version(v) => Ok(v.to_owned()),
        Some(v) => Err(format!(
            "{VERSION_VAR} is {v:?}, which is no version: the commit's date in UTC and the first \
             7 characters of its hash, as 2026-12-05.c5bc54c"
        )),
        None => Ok(show
            .and_then(version_of)
            .unwrap_or_else(|| UNVERSIONED.to_owned())),
    }
}

/// What [`version_of`] reads: HEAD's hash and committer time, in seconds since the epoch, with no
/// signature check a `log.showSignature` setting would print.
pub const SHOW: [&str; 5] = [
    "show",
    "-s",
    "--no-show-signature",
    "--format=%H %ct",
    "HEAD",
];

/// The version of a build of the tree at `root`: [`version`], of [`VERSION_VAR`] and of git's
/// answer for HEAD ([`SHOW`]).
pub fn read_version(root: &Path) -> Result<String, String> {
    let given = std::env::var(VERSION_VAR).ok();
    let show = git(root, &SHOW);
    version(given.as_deref(), show.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "41f0bba449c1e1f1b2e5d3c4a5b6c7d8e9f00112";

    /// A clean tree's stamp is its commit.
    #[test]
    fn a_clean_tree_is_stamped_with_its_commit() {
        assert_eq!(stamp(Some(&format!("{HEAD}\n")), Some("")), HEAD);
    }

    /// A tree with a tracked file changed, or whose status git could not give, is marked dirty.
    #[test]
    fn a_changed_tree_is_stamped_dirty() {
        let dirty = format!("{HEAD}-dirty");
        assert_eq!(
            stamp(Some(HEAD), Some(" M crates/reims-ctl/src/logs.rs\n")),
            dirty
        );
        assert_eq!(stamp(Some(HEAD), None), dirty);
    }

    /// A build outside a checkout, where git answers no commit, is stamped unknown.
    #[test]
    fn a_build_outside_a_checkout_is_unknown() {
        assert_eq!(stamp(None, None), "unknown");
        assert_eq!(stamp(Some("\n"), Some("")), "unknown");
        let nowhere = std::env::temp_dir().join("reims-ctl-no-checkout-here");
        assert_eq!(git(&nowhere, &["rev-parse", "HEAD"]), None);
        assert_eq!(read(&nowhere), "unknown");
        assert!(git_files(&nowhere).is_empty());
    }

    /// The build stamped reims-ctl with this checkout's commit, the one the tests run at.
    #[test]
    fn reims_ctl_carries_its_build_s_stamp() {
        let built = env!("REIMS_CTL_STAMP");
        // Read at run time, so the test names no worktree (docs/development.md).
        let manifest = std::env::var_os("CARGO_MANIFEST_DIR").unwrap();
        let root = Path::new(&manifest).join("../..");
        match git(&root, &["rev-parse", "HEAD"]) {
            Some(head) => assert!(built.starts_with(head.trim()), "{built} {head}"),
            None => assert_eq!(built, "unknown"),
        }
    }

    /// A commit's version is its committer date in UTC, whatever zone it was committed in, and
    /// its hash's first 7 characters.
    #[test]
    fn a_commit_s_version_is_its_utc_date_and_short_hash() {
        // 2026-12-05 14:07:57 -0800.
        let show = "c5bc54c041feaf4cc5e12158b9e7664bc79f56bb 1796508477\n";
        assert_eq!(version_of(show).as_deref(), Some("2026-12-05.c5bc54c"));
        // 2026-12-04 21:57:39 -0800, the 5th in UTC.
        let show = "c9bab26a5b508db4b6e3c3f6d3b64fad24b3750f 1796450259";
        assert_eq!(version_of(show).as_deref(), Some("2026-12-05.c9bab26"));
        // 2026-12-05 20:38:25 +0800, the 5th in UTC too.
        let show = "b592c6fae9d3f730a7c46b4ace16f17ad27cb0e1 1796474305";
        assert_eq!(version_of(show).as_deref(), Some("2026-12-05.b592c6f"));
    }

    /// The dates of days around the epoch, leap days and century years.
    #[test]
    fn days_are_dated_in_the_gregorian_calendar() {
        let date = |secs: i64| civil_date(secs.div_euclid(86_400));
        assert_eq!(date(0), (1970, 1, 1));
        assert_eq!(date(-1), (1969, 12, 31));
        assert_eq!(date(951_782_400), (2000, 2, 29));
        assert_eq!(date(1_709_164_800), (2024, 2, 29));
        assert_eq!(date(1_709_251_199), (2024, 2, 29));
        assert_eq!(date(1_709_251_200), (2024, 3, 1));
        assert_eq!(date(4_107_542_400), (2100, 3, 1));
        assert_eq!(date(4_107_542_399), (2100, 2, 28));
        assert_eq!(date(1_798_761_599), (2026, 12, 31));
        assert_eq!(date(1_798_761_600), (2027, 1, 1));
    }

    /// What is not git's answer for a commit gives no version.
    #[test]
    fn a_malformed_answer_gives_no_version() {
        for show in [
            "",
            "c5bc54c041feaf4cc5e12158b9e7664bc79f56bb",
            "c5bc54c041feaf4cc5e12158b9e7664bc79f56bb yesterday",
            "c5bc54 1796508477",
            "C5BC54C041FEAF4CC5E12158B9E7664BC79F56BB 1796508477",
        ] {
            assert_eq!(version_of(show), None, "{show:?}");
        }
    }

    /// A version given to the build wins over git's, and must be one; a build given none and
    /// outside a checkout is unversioned.
    #[test]
    fn a_given_version_wins_and_must_be_one() {
        let show = Some("c5bc54c041feaf4cc5e12158b9e7664bc79f56bb 1796508477");
        let given = "2026-12-01.0123abc";
        assert_eq!(version(Some(given), show).as_deref(), Ok(given));
        assert_eq!(version(None, show).as_deref(), Ok("2026-12-05.c5bc54c"));
        assert_eq!(version(Some(""), show).as_deref(), Ok("2026-12-05.c5bc54c"));
        assert_eq!(version(None, None).as_deref(), Ok(UNVERSIONED));
        assert_eq!(version(None, Some("no commit")).as_deref(), Ok(UNVERSIONED));
        for bad in [
            "0.1.0",
            "2026-12-05",
            "2026-12-05.c5bc54",
            "2026-12-05.c5bc54c0",
            "2026-12-05.C5BC54C",
            "2026-12-05-c5bc54c",
            "nightly-2026-12-05.c5bc54c",
        ] {
            let e = version(Some(bad), show).unwrap_err();
            assert!(e.contains(VERSION_VAR) && e.contains(bad), "{e}");
        }
        assert!(is_version("2026-12-05.c5bc54c"));
    }

    /// The build gave reims-ctl the version of this checkout's commit, the one the tests run at,
    /// or the one it was given.
    #[test]
    fn reims_ctl_carries_its_build_s_version() {
        let built = env!("REIMS_CTL_VERSION");
        let manifest = std::env::var_os("CARGO_MANIFEST_DIR").unwrap();
        let root = Path::new(&manifest).join("../..");
        assert_eq!(Ok(built.to_owned()), read_version(&root));
    }
}
