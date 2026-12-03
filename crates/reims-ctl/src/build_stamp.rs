//! reims-ctl's build stamp, which its build script reads at each build (`build.rs`), and
//! `reims-ctl --version` and a report's system.txt show (`REIMS_CTL_STAMP`; the crate compiles
//! this module for its tests alone): the commit the checkout is at, `git rev-parse HEAD`, with
//! `-dirty` where a tracked file of the tree differed from it or git could not say, and `unknown`
//! for a build outside a checkout (no git, or no commit), which never fails the build. Left aside as the tree is compared: submodules, and the workspace's `Cargo.lock`,
//! which is committed without metal2vulkan's git `source` lines and which every build of the
//! library writes them back into. The build script reads it again where the checkout's HEAD or
//! index moves, or reims-ctl's sources change. A diagnostic: nothing decides on it.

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
}
