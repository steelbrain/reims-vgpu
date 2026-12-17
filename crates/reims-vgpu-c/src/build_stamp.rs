//! The library's build stamp, which the crate's build script reads at each build (`build.rs`) and
//! the library's first call hands on (`crate::ffi::export`, `reims_vgpu_vulkan::stamp`): the
//! commit the tree is at, `git rev-parse HEAD`, with `-dirty` where a tracked file of the tree
//! differs from it or git cannot say, and `unknown` for a build outside a checkout (no git, or no
//! commit), which never fails the build. Left aside as the tree is compared: submodules,
//! `crates/reims-ctl` (a workspace of its own, linking nothing of the library), and `Cargo.lock`,
//! which is committed without metal2vulkan's git `source` lines and which every build writes them
//! back into. A diagnostic: nothing decides on it.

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
pub const STATUS: [&str; 8] = [
    "status",
    "--porcelain",
    "--untracked-files=no",
    "--ignore-submodules",
    "--",
    ".",
    ":(exclude)crates/reims-ctl",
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

/// The files of the checkout at `root` whose change moves HEAD or the index ([`watched`]), those
/// that exist (Cargo runs a build script again at every build for a path that does not).
pub fn git_files(root: &Path) -> Vec<PathBuf> {
    let dir = |args: &[&str]| git(root, args).map(|d| PathBuf::from(d.trim()));
    let own = dir(&["rev-parse", "--absolute-git-dir"]);
    let common = dir(&["rev-parse", "--path-format=absolute", "--git-common-dir"]);
    let branch = git(root, &["symbolic-ref", "-q", "HEAD"]);
    let mut files = watched(own.as_deref(), common.as_deref(), branch.as_deref());
    files.retain(|f| f.exists());
    files
}

/// The files whose change moves the HEAD or the index of a checkout whose own git directory is
/// `own`, whose common directory is `common` and whose HEAD names the ref `branch` (`None` where
/// HEAD is detached), each `None` where git could not say: its HEAD and index, and where HEAD names
/// a branch, that branch's ref and the packed refs. A detached HEAD holds its commit itself, so no
/// ref moves it: a worktree of a shared repository would otherwise have its build script run again,
/// and the library built again, whenever a fetch into that repository rewrote its packed refs.
pub fn watched(own: Option<&Path>, common: Option<&Path>, branch: Option<&str>) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if let Some(own) = own {
        files.push(own.join("HEAD"));
        files.push(own.join("index"));
    }
    let branch = branch.map(str::trim).filter(|b| !b.is_empty());
    if let (Some(common), Some(branch)) = (common, branch) {
        files.push(common.join(branch));
        files.push(common.join("packed-refs"));
    }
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
            stamp(Some(HEAD), Some(" M crates/reims-vgpu/src/graphics.rs\n")),
            dirty
        );
        assert_eq!(stamp(Some(HEAD), None), dirty);
    }

    /// A build outside a checkout, where git answers no commit, is stamped unknown.
    #[test]
    fn a_build_outside_a_checkout_is_unknown() {
        assert_eq!(stamp(None, None), "unknown");
        assert_eq!(stamp(Some("\n"), Some("")), "unknown");
        let nowhere = std::env::temp_dir().join("reims-vgpu-c-no-checkout-here");
        assert_eq!(git(&nowhere, &["rev-parse", "HEAD"]), None);
        assert_eq!(read(&nowhere), "unknown");
        assert!(git_files(&nowhere).is_empty());
    }

    /// A detached HEAD's stamp is watched through the checkout's own HEAD and index alone, not
    /// through the refs of the repository it shares, which a fetch into it may rewrite; where HEAD
    /// names a branch, that branch's ref and the packed refs are watched too.
    #[test]
    fn a_detached_checkout_watches_its_own_head_and_index_alone() {
        let own = Path::new("/repo.git/worktrees/w");
        let common = Path::new("/repo.git");
        let ours = [own.join("HEAD"), own.join("index")];
        assert_eq!(watched(Some(own), Some(common), None), ours);
        assert_eq!(watched(Some(own), Some(common), Some("\n")), ours);
        assert_eq!(
            watched(Some(own), Some(common), Some("refs/heads/development\n")),
            [
                own.join("HEAD"),
                own.join("index"),
                common.join("refs/heads/development"),
                common.join("packed-refs"),
            ]
        );
        assert_eq!(
            watched(None, Some(common), Some("refs/heads/development")),
            [
                common.join("refs/heads/development"),
                common.join("packed-refs")
            ]
        );
        assert!(watched(None, None, None).is_empty());
    }

    /// The build stamped the library with this checkout's commit, the one the tests run at.
    #[test]
    fn the_library_carries_its_build_s_stamp() {
        let built = env!("RVG_BUILD_STAMP");
        // Read at run time, so the test names no worktree (docs/development.md).
        let manifest = std::env::var_os("CARGO_MANIFEST_DIR").unwrap();
        let root = Path::new(&manifest).join("../..");
        match git(&root, &["rev-parse", "HEAD"]) {
            Some(head) => assert!(built.starts_with(head.trim()), "{built} {head}"),
            None => assert_eq!(built, "unknown"),
        }
    }
}
