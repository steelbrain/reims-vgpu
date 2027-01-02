//! `reims-ctl update`, which has as many ways as reims-ctl is installed ([`Source`]). Built from a
//! checkout, it builds ([`from_checkout`], below). Unpacked from a release archive, or a package
//! of a system that follows the releases, it takes the newest prebuilt release and never builds
//! (release.rs, whose channels are the weekly releases and the nightly ones).
//!
//! From a checkout: the checkout pulls, and scripts/install-ctl.sh
//! builds and installs the new reims-ctl and QEMU. The new QEMU goes beside the old one, so
//! running VMs keep theirs; the new reims-ctl replaces this binary, so restart it afterwards.
//!
//! Windows refuses to replace a program's file while it runs, as this one does through the
//! update, so there the script first renames the installed reims-ctl and reims-util beside
//! themselves (`NAME.old-N`, which the processes running them keep) and copies them back, and the
//! install replaces the copies. reims-ctl removes the files set aside as it starts, once no
//! process runs them ([`remove_set_aside`]).
//!
//! The checkout's branch is the channel an update follows: master is stable, and development
//! gets changes first. Choosing a channel checks its branch out before the script runs, so the
//! script that builds is that branch's own, and later updates stay on it.
//!
//! A reims-ctl that an operating system's package installed (`packaged.toml` beside its tree,
//! [`crate::install::packaged`]) with no program that follows the releases updates nothing: the
//! system's updates replace it, and `update` names the command that runs them.

use crate::ask::{LIMIT, LONG, ask_within};
use crate::bluetooth_sharing;
use crate::host::{Host, Os};
use crate::install::Install;
use crate::install::Packaged;
use crate::paths;
use crate::release::{self, Kind, Site, archive, system};
use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::SystemTime;

/// What an update can follow: a checkout one of two branches, another install the weekly or the
/// nightly releases ([`Channel::releases`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Channel {
    /// The weekly releases; for a reims-ctl built from a checkout, the master branch
    Stable,
    /// The nightly releases
    Nightly,
    /// For a reims-ctl built from a checkout, the development branch, which gets changes before
    /// stable; for any other, the same as nightly
    Development,
}

impl Channel {
    /// The channels a checkout follows, each a branch.
    pub const BRANCHES: [Channel; 2] = [Channel::Stable, Channel::Development];

    /// The releases an install that built nothing follows on this channel.
    pub fn releases(self) -> Kind {
        match self {
            Channel::Stable => Kind::Weekly,
            Channel::Nightly | Channel::Development => Kind::Nightly,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Channel::Stable => "stable",
            Channel::Nightly => "nightly",
            Channel::Development => "development",
        }
    }

    /// The branch a checkout follows on this channel; None for the nightly releases, which are
    /// built from master and are no branch.
    pub fn branch(self) -> Option<&'static str> {
        match self {
            Channel::Stable => Some("master"),
            Channel::Nightly => None,
            Channel::Development => Some("development"),
        }
    }

    /// The channel that follows `branch`, if one does.
    pub fn of(branch: &str) -> Option<Channel> {
        (Channel::BRANCHES.into_iter()).find(|c| c.branch() == Some(branch))
    }
}

/// The branch checked out in `repo`; None on a detached HEAD.
pub fn current_branch(repo: &Path) -> Option<String> {
    git_output(repo, &["symbolic-ref", "--short", "-q", "HEAD"])
}

/// What an update of `repo` follows, for people: "the stable channel (master)", "the branch
/// NAME", or "a detached HEAD".
pub fn following(repo: &Path) -> String {
    match current_branch(repo) {
        Some(b) => match Channel::of(&b) {
            Some(c) => format!("the {} channel ({b})", c.name()),
            None => format!("the branch {b}"),
        },
        None => "a detached HEAD".into(),
    }
}

/// What an update did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// It installed another build.
    Updated,
    /// The install was already the latest, and stays: the latest commit of the branch the checkout
    /// follows ([`current`]), or as new as the newest release.
    Current,
}

/// How this reims-ctl was installed, which decides what an update of it is.
#[derive(Clone, Debug)]
pub enum Source {
    /// Built from a checkout by scripts/install-ctl.sh; so is one that nothing says otherwise of.
    Checkout,
    /// Unpacked from a release archive.
    Archive(archive::Tree),
    /// A package of the operating system, which follows the releases by the program named.
    System(Packaged, PathBuf),
    /// A package of the operating system, whose updates alone replace it.
    Package(Packaged),
}

impl Source {
    /// How the running reims-ctl was installed. An error where a package's file can't be read.
    pub fn here() -> Result<Source> {
        match crate::install::this_exe() {
            Some(exe) => Source::of(&exe),
            None => Ok(Source::Checkout),
        }
    }

    pub(crate) fn of(exe: &Path) -> Result<Source> {
        Ok(match crate::install::packaged(exe)? {
            Some(p) => match p.channels.clone() {
                Some(program) => Source::System(p, program),
                None => Source::Package(p),
            },
            None => match archive::Tree::of(exe, release::VERSION) {
                Some(tree) => Source::Archive(tree),
                None => Source::Checkout,
            },
        })
    }

    /// The releases this install follows; None for one that follows none. An error where it can't
    /// tell which.
    pub fn follows(&self) -> Result<Option<Kind>> {
        match self {
            Source::Archive(tree) => tree.follows().map(Some),
            Source::System(_, program) => system::follows(program).map(Some),
            Source::Checkout | Source::Package(_) => Ok(None),
        }
    }

    /// What an update can lose, where VMs are suspended: one of the whole system can bring another
    /// graphics driver, on which none of them comes back ([`crate::suspend::before_an_update`]).
    /// None where it brings reims-ctl alone, and where the list of VMs can't be read, which holds
    /// off no update.
    pub fn loses_suspended(&self) -> Option<String> {
        let Source::System(..) = self else {
            return None;
        };
        let vms = crate::vm::Registry::load().ok()?.vms;
        let names: Vec<_> = (vms.iter().filter(|e| crate::suspend::saved_in(&e.dir)))
            .map(|e| e.name.as_str())
            .collect();
        (!names.is_empty()).then(|| {
            format!(
                "Suspended: {}. Start every suspended VM before this update: it can bring this \
                 computer a new graphics driver, and then a suspended VM can't be brought back, \
                 only booted fresh, and what was unsaved in its open apps is lost.",
                names.join(", ")
            )
        })
    }

    /// Refuses an update that can lose what is unsaved in a suspended VM, unless `go_on` says to
    /// go on.
    fn keep_suspended(&self, go_on: impl FnOnce(&str) -> bool) -> Result<()> {
        match self.loses_suspended() {
            Some(what) if !go_on(&what) => bail!("nothing was updated"),
            _ => Ok(()),
        }
    }
}

/// Updates this reims-ctl and its QEMU in the way it was installed ([`Source`]), first switching to
/// `channel` where one is given. A package that follows no releases is refused, with the system's
/// own update command: `reims-ctl update` exits with 1 on it, as on any error, so a script tells
/// "nothing was updated" from an update. Where it can lose what is unsaved in a suspended VM
/// ([`Source::loses_suspended`]), it stops unless `go_on`, told what it can lose, says to go on.
pub fn update(channel: Option<Channel>, go_on: impl FnOnce(&str) -> bool) -> Result<Outcome> {
    let kind = channel.map(Channel::releases);
    let source = Source::here()?;
    source.keep_suspended(go_on)?;
    let _awake = crate::awake::hold();
    // A checkout's install downloads the arm64 VMs' firmware itself (__record-install).
    let prebuilt = !matches!(source, Source::Checkout);
    let done = match source {
        Source::Checkout => from_checkout(channel),
        Source::Archive(tree) => {
            let host = archive::Host {
                free: &|p| reims_restore::pipeline::free_space(p),
                runs: &archive::runs,
            };
            archive::update(&tree, &Site::new(), kind, &host)
        }
        Source::System(p, program) => {
            let exe = restart_path(std::env::current_exe()?);
            system::update(&p, &program, &exe, &Site::new(), kind)
        }
        Source::Package(p) => Err(packages_own(&p, &Services::here(), &mut |l| {
            println!("{l}")
        })),
    }?;
    if let Some(slower) = slower_start(Host::current()).filter(|_| done == Outcome::Updated) {
        println!("{slower}");
    }
    if done == Outcome::Updated {
        let vms = crate::vm::Registry::load().unwrap_or_default().vms;
        let vms = vms.iter().filter_map(|e| crate::vm::Vm::load(&e.dir).ok());
        // The new reims-ctl of a prebuilt release says the rest (__fetch-ambrosia): this one finds
        // the QEMU of its own version.
        let monitor = |vm: &crate::vm::Vm| match prebuilt {
            true => None,
            false => crate::engine::old_monitor(vm, Host::current()),
        };
        for old in
            vms.filter_map(|vm| crate::suspend::left_by_an_update(&vm).or_else(|| monitor(&vm)))
        {
            println!("{old}");
        }
    }
    // Last, as sudo waits for a password.
    if done == Outcome::Updated && prebuilt {
        // The new reims-ctl's, whose Ambrosia and Bluetooth sharing service this one does not know;
        // it says itself what failed, and renews the service. A checkout's does that as it records
        // its install.
        let new = restart_path(std::env::current_exe()?);
        let _ = run_on_console(Command::new(new).arg("__fetch-ambrosia"));
    }
    if done == Outcome::Current {
        Services::here().renew(&mut |line| println!("{line}"));
    }
    Ok(done)
}

/// The Bluetooth sharing and AirDrop services, as an update ends: the user installed them, so it
/// renews older ones without a question of its own ([`Services::renew`]). The reims-ctl the update
/// installed does it, which carries their new programs.
pub struct Services<'a> {
    /// That they are older than this reims-ctl, with the command that renews them
    /// ([`bluetooth_sharing::renewal`]), told to root as well.
    pub older: &'a dyn Fn() -> Option<String>,
    /// What is said before they are renewed ([`bluetooth_sharing::renewal_begins`]).
    pub begins: &'a dyn Fn() -> Option<String>,
    /// Renews them, for which sudo may ask for a password at the terminal
    /// ([`bluetooth_sharing::renew`]).
    pub renewed: &'a dyn Fn() -> Result<String>,
    /// Whether someone is at a terminal to type one, who is not root: the services are a user's.
    pub terminal: bool,
}

impl Services<'_> {
    /// This host's.
    pub fn here() -> Services<'static> {
        use std::io::IsTerminal;
        Services {
            older: &|| {
                bluetooth_sharing::renewal().or_else(bluetooth_sharing::renewal_told_to_root)
            },
            begins: &bluetooth_sharing::renewal_begins,
            renewed: &|| bluetooth_sharing::renew(bluetooth_sharing::Asks::Terminal),
            terminal: std::io::stdin().is_terminal()
                && std::io::stdout().is_terminal()
                && !crate::release::system::is_root(),
        }
    }

    /// Renews them where they are older, and gives `out` what to tell. Without a terminal, or where
    /// that fails, as with no password given, they stay as they are, and the command that renews
    /// them is told: the update is done all the same.
    pub fn renew(&self, out: &mut dyn FnMut(String)) {
        let Some(older) = (self.older)() else {
            return;
        };
        if self.terminal {
            (self.begins)().into_iter().for_each(&mut *out);
            match (self.renewed)() {
                Ok(done) => return out(done),
                Err(e) => out(format!("warning: {e:#}")),
            }
        }
        out(format!("warning: {older}"));
    }
}

/// What the user of `host` is told of the VMs' next starts after an update. On a Mac a new build's
/// shaders can differ, and its graphics driver then compiles them again: 69 to 297 s of compiling
/// at the boot after such an update, against 0.3 to 28 s at another (measured on an arm64 macOS
/// guest).
pub fn slower_start(host: Host) -> Option<&'static str> {
    (host.os == Os::Mac).then_some(
        "The next start of each VM may be slower once, while this Mac compiles its graphics \
         shaders again.",
    )
}

/// The error of an update of a package whose system's updates alone replace it: that says nothing of
/// the `services` that share this host's radios, so older ones are renewed here first
/// ([`Services::renew`]).
fn packages_own(p: &Packaged, services: &Services, out: &mut dyn FnMut(String)) -> anyhow::Error {
    services.renew(out);
    anyhow!("{}", p.note())
}

/// Updates from the checkout, first switching it to `channel`'s branch where one is given. Where
/// the install is already the latest commit of that branch ([`current`]), it says so and builds
/// nothing; scripts/install-ctl.sh run by hand builds it again.
fn from_checkout(channel: Option<Channel>) -> Result<Outcome> {
    let i = Install::load()?.with_context(|| {
        format!(
            "no install record: run {} in your reims-vgpu checkout once, and reims-ctl update \
             can use it from then on",
            crate::install::INSTALL_SCRIPT
        )
    })?;
    if let Some(c) = channel {
        switch(&i.repo, c)?;
    }
    if let Some(commit) = current(&i) {
        println!("{}", nothing_to_build(&i, &commit));
        return Ok(Outcome::Current);
    }
    let script = i.repo.join("scripts").join("install-ctl.sh");
    if !script.is_file() {
        bail!("{} is missing: was the checkout moved?", script.display());
    }
    let mut bash = crate::os::install_script(&i.shell, &script)?;
    for v in GIT_REPOSITORY_ENV {
        bash.env_remove(v);
    }
    bash.arg("--update").current_dir(&i.repo);
    let status = run_on_console(&mut bash)
        .with_context(|| format!("run {}", bash.get_program().to_string_lossy()))?;
    if !status.success() {
        bail!("the update failed (exit {})", status.code().unwrap_or(-1));
    }
    Ok(Outcome::Updated)
}

/// What an update says of the install `i`, already `commit`'s, the latest of the branch its
/// checkout follows; and how to install it again all the same, as for a part a missing tool kept
/// out of it, or a rule on the host the user said no to.
fn nothing_to_build(i: &Install, commit: &str) -> String {
    format!(
        "reims-ctl is up to date: it and its QEMU were installed from {commit}, the latest commit \
         of {}. Nothing to build. To install it again anyway, run {}",
        following(&i.repo),
        i.repo.join(crate::install::INSTALL_SCRIPT).display()
    )
}

/// Runs `cmd`, which an update runs on the console (the install script's bash, git), to its end,
/// and gives the console back the modes it had before (`os::keep_console_modes`), before
/// reims-ctl writes anything after it or starts the new reims-ctl. On Windows these are MSYS2's
/// programs where the install ran in MSYS2's shell, and an update that ran there left a Windows
/// Terminal's console writing reims-ctl's line ends and escape sequences as characters.
#[expect(clippy::disallowed_methods, reason = "a build, or git's work")]
pub(crate) fn run_on_console(cmd: &mut Command) -> std::io::Result<std::process::ExitStatus> {
    let _console = crate::os::keep_console_modes();
    cmd.status()
}

/// The install's commit, as recorded, where an update would build it again and change nothing:
/// the checkout's HEAD is the commit the install was built from, its QEMU build is that commit's
/// (an install with --skip-qemu keeps an older one, named for the commit it was built at) and
/// still runs, which one does not once an update of the system took a library it loads, and has
/// all of Rootstock where it can run arm64 VMs on it ([`crate::engine::lacks_monitor`]), and the
/// remote branch the checkout's branch tracks is at HEAD now. The remote's branch is read
/// with `git ls-remote`, which moves no ref, so the script's pull sees the remote-tracking ref as
/// it was. None wherever one of those does not hold or cannot be read: a detached HEAD, a branch
/// that tracks none, a remote that does not answer. The script then runs as before.
fn current(i: &Install) -> Option<String> {
    let repo = &i.repo;
    if i.commit.is_empty() {
        return None;
    }
    let head = git_output(repo, &["rev-parse", "--verify", "-q", "HEAD^{commit}"])?;
    let installed = git_output(
        repo,
        &[
            "rev-parse",
            "--verify",
            "-q",
            &format!("{}^{{commit}}", i.commit),
        ],
    )?;
    let qemu_of_it = i.qemu.is_dir()
        && i.qemu
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(&format!("-{}", i.commit)));
    if installed != head || !qemu_of_it {
        return None;
    }
    let branch = current_branch(repo)?;
    let remote = git_output(repo, &["config", &format!("branch.{branch}.remote")])?;
    let latest = if remote == "." {
        git_output(repo, &["rev-parse", "--verify", "-q", "@{u}"])?
    } else {
        let merge = git_output(repo, &["config", &format!("branch.{branch}.merge")])?;
        let listed = git_output(repo, &["ls-remote", &remote, &merge])?;
        listed
            .lines()
            .find_map(|l| l.split_once('\t').filter(|(_, r)| *r == merge))
            .map(|(sha, _)| sha.to_string())?
    };
    if latest != head {
        return None;
    }
    if let Err(why) = archive::qemus_run(&i.qemu) {
        println!("The installed QEMU doesn't run any more: {why:#}\nBuilding it again.\n");
        return None;
    }
    if crate::engine::lacks_monitor(Host::current(), &i.qemu) {
        println!(
            "The installed QEMU lacks Rootstock's part, which could not be downloaded then.\n\
             Installing it again.\n"
        );
        return None;
    }
    Some(i.commit.clone())
}

/// Checks out `c`'s branch in `repo`, fetched from the remote the current branch tracks (origin
/// where it tracks none). A branch the checkout lacks is made tracking the remote's, and one
/// that tracks nothing is set to track it, so the script's pull moves it on. git tracks only a
/// branch the remote's fetch refspecs cover, which a single-branch clone's do not: the branch is
/// added to them there. The committed Cargo.lock goes back first: the build writes it again, and
/// git refuses to switch over a changed file the branches differ in.
fn switch(repo: &Path, c: Channel) -> Result<()> {
    let Some(branch) = c.branch() else {
        bail!(
            "this reims-ctl was built from {}, whose channels are its branches: stable (master) \
             and development. The nightly releases are for one unpacked from a release",
            paths::tilde(repo)
        );
    };
    if !repo.join(".git").exists() {
        bail!("{} is not a git checkout: was it moved?", repo.display());
    }
    let current = current_branch(repo);
    if current.as_deref() == Some(branch) {
        return Ok(());
    }
    let remote = current
        .and_then(|b| git_output(repo, &["config", &format!("branch.{b}.remote")]))
        .filter(|r| r != ".")
        .unwrap_or_else(|| "origin".into());
    let upstream = format!("{remote}/{branch}");
    println!(
        "Switching {} to the {} channel ({branch})",
        paths::tilde(repo),
        c.name()
    );
    let src = format!("refs/heads/{branch}");
    let covered = git_output(
        repo,
        &["config", "--get-all", &format!("remote.{remote}.fetch")],
    )
    .unwrap_or_default()
    .lines()
    .filter_map(|r| r.trim_start_matches('+').split_once(':'))
    .any(|(from, _)| from == "refs/heads/*" || from == src);
    if !covered {
        git(repo, &["remote", "set-branches", "--add", &remote, branch])?;
    }
    git(
        repo,
        &["fetch", &remote, &format!("+{src}:refs/remotes/{upstream}")],
    )
    .with_context(|| format!("fetch {branch} from {remote}"))?;
    git(repo, &["checkout", "-q", "HEAD", "--", "Cargo.lock"])?;
    let have = git_output(repo, &["rev-parse", "--verify", "-q", &src]);
    if have.is_none() {
        git(repo, &["switch", "--track", "-c", branch, &upstream])
    } else {
        git(repo, &["switch", branch])
    }
    .with_context(|| {
        format!(
            "switch {} to {branch}: commit or set aside its local changes, then update again",
            paths::tilde(repo)
        )
    })?;
    if git_output(repo, &["config", &format!("branch.{branch}.remote")]).is_none() {
        git(repo, &["branch", "--set-upstream-to", &upstream, branch])?;
    }
    Ok(())
}

/// The variables through which git takes its repository from the environment, which a git hook
/// and `git rebase -x` export to what they run. `git -C` does not override them, so each git and
/// script reims-ctl runs on a checkout drops them, as it names the checkout itself.
pub(crate) const GIT_REPOSITORY_ENV: [&str; 6] = [
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
];

/// git on `repo` alone, whatever repository the environment names ([`GIT_REPOSITORY_ENV`]).
pub(crate) fn git_command(repo: &Path) -> Command {
    let mut c = Command::new("git");
    c.arg("-C").arg(repo);
    for v in GIT_REPOSITORY_ENV {
        c.env_remove(v);
    }
    crate::os::no_glob(&mut c);
    c
}

fn git(repo: &Path, args: &[&str]) -> Result<()> {
    let status = run_on_console(git_command(repo).args(args)).context("run git")?;
    if !status.success() {
        bail!("git {} failed", args.join(" "));
    }
    Ok(())
}

/// `git args`' output, trimmed; None where it fails or prints nothing.
fn git_output(repo: &Path, args: &[&str]) -> Option<String> {
    let limit = if args[0] == "ls-remote" { LONG } else { LIMIT };
    let o = ask_within(git_command(repo).args(args), limit).ok()?;
    let out = String::from_utf8_lossy(&o.stdout).trim().to_string();
    (o.status.success() && !out.is_empty()).then_some(out)
}

/// Removes the programs in `bin` that scripts/install-ctl.sh set aside on Windows before it
/// installed new ones over them (its `set_aside`: reims-ctl's, reims-ctl-gui's and reims-util's
/// files, and those of reims-restore, which earlier installs had, each renamed `NAME.old-N`). One
/// a process still runs stays where Windows refuses to delete it (as NTFS does), for a later
/// start. Other files stay.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn remove_set_aside(bin: &Path) {
    const PROGRAMS: [&str; 4] = [
        "reims-ctl.exe",
        "reims-ctl-gui.exe",
        "reims-util.exe",
        "reims-restore.exe",
    ];
    let Ok(entries) = std::fs::read_dir(bin) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name();
        let set_aside = name.to_str().is_some_and(|name| {
            PROGRAMS.iter().any(|&p| {
                name.strip_prefix(p)
                    .and_then(|n| n.strip_prefix(".old-"))
                    .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            })
        });
        if set_aside {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// A program's file as reims-ctl tells one build's from another's at the same path: its length,
/// its time of last write and its identity ([`crate::os::file_id`]), the last of which an install
/// that writes the new build anew there changes, whatever times it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryFile {
    len: u64,
    modified: Option<SystemTime>,
    id: Option<(u64, u64)>,
}

impl BinaryFile {
    pub fn of(path: &Path) -> Option<BinaryFile> {
        let m = std::fs::metadata(path).ok()?;
        Some(BinaryFile {
            len: m.len(),
            modified: m.modified().ok(),
            id: crate::os::file_id(path, &m),
        })
    }
}

/// This process's binary as it started ([`note_binary`]): its path, and its file then.
static STARTED_FROM: OnceLock<Option<(PathBuf, BinaryFile)>> = OnceLock::new();

/// Notes this process's binary, its path and its file, as reims-ctl starts, before an update from
/// another terminal can install a new one there ([`binary_replaced`]).
pub fn note_binary() {
    STARTED_FROM.get_or_init(|| {
        let exe = restart_path(std::env::current_exe().ok()?);
        let file = BinaryFile::of(&exe)?;
        Some((exe, file))
    });
}

/// Where this process's binary has been replaced since it started ([`note_binary`]): the path
/// that holds another build now, as an update run from another terminal leaves it while this
/// interface stays open. None where it was not noted, or its path holds it still, or nothing.
pub fn binary_replaced() -> Option<PathBuf> {
    let (exe, then) = STARTED_FROM.get()?.as_ref()?;
    replaced(exe, then).then(|| exe.clone())
}

/// Whether the file at `path` is no longer `then`, the file noted there: another file is there
/// now. A path that holds nothing now holds no other build, and is not taken for one.
fn replaced(path: &Path, then: &BinaryFile) -> bool {
    BinaryFile::of(path).is_some_and(|now| now != *then)
}

/// Refuses, with [`replaced_note`], where this process's binary was replaced since it started
/// ([`binary_replaced`]). What it carries of its own build, the guest's kexts, the device's
/// option ROM and an arm64 VM's bundle, is not the build of the QEMU and library the install
/// holds now, so it refuses what would pair them: a VM's start, an OpenCore image made with the
/// kexts, a VM's create and the QEMU command it prints.
pub fn refuse_replaced() -> Result<()> {
    refuse(binary_replaced())
}

/// [`refuse_replaced`]'s answer where `replaced` is what [`binary_replaced`] found.
fn refuse(replaced: Option<PathBuf>) -> Result<()> {
    match replaced {
        Some(exe) => bail!("{}", replaced_note(&exe)),
        None => Ok(()),
    }
}

/// What [`refuse_replaced`] says where this process's binary, at `exe`, was replaced since it
/// started.
pub fn replaced_note(exe: &Path) -> String {
    format!(
        "reims-ctl was updated since this one started ({} holds another build now): quit it and \
         run reims-ctl again. This one carries the macOS drivers and option ROM of its own \
         build, which don't match the installed QEMU and can keep the guest from using its GPU",
        paths::tilde(exe)
    )
}

/// The binary to run after an update, from the path this process was started from
/// (`std::env::current_exe`), read before the update, which on Windows renames this running
/// binary aside ([`remove_set_aside`]). The update installs the new reims-ctl over that path
/// (cargo install --force writes it anew), so it names the new binary. On Linux the path is read
/// from /proc/self/exe, which names a file replaced since as "PATH (deleted)": PATH is the new
/// one.
pub fn restart_path(exe: PathBuf) -> PathBuf {
    if exe.exists() {
        return exe;
    }
    match exe.to_str().and_then(|p| p.strip_suffix(" (deleted)")) {
        Some(p) => PathBuf::from(p),
        None => exe,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A package that its system's updates replace is not updated here, but the older services are
    /// renewed all the same, before the error that names the system's command.
    #[test]
    fn a_package_has_its_older_services_renewed() {
        let packaged = Packaged {
            update: "sudo pacman -Syu".into(),
            channels: None,
        };
        for (old, says) in [(true, &["begins", "done"][..]), (false, &[])] {
            let services = Services {
                older: &|| old.then(|| "older".into()),
                begins: &|| Some("begins".into()),
                renewed: &|| Ok("done".into()),
                terminal: true,
            };
            let mut lines = Vec::new();
            let e = packages_own(&packaged, &services, &mut |line| lines.push(line));
            assert_eq!(lines, says);
            assert_eq!(e.to_string(), packaged.note());
        }
    }

    /// The way of an update is told from what is beside reims-ctl's `bin`: a system's package, with
    /// a program that follows the releases or without, whose note then names the system's own
    /// command; an unpacked release archive; and else a checkout's install, as cargo's bin is.
    /// packaged.toml wins over the archive's files, which the package has too, and one that can't
    /// be read is an error.
    #[test]
    fn an_update_follows_how_reims_ctl_was_installed() {
        let env = crate::testenv::Env::new("update-source");
        let root = env.root.join("reims");
        let exe = root.join("bin").join("reims-ctl");
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::fs::write(&exe, "").unwrap();
        assert!(matches!(Source::of(&exe).unwrap(), Source::Checkout));
        assert_eq!(Source::Checkout.follows().unwrap(), None);
        std::fs::write(
            root.join("VERSION"),
            "reims-vgpu 2026-12-05.c5bc54c\ncommit c5bc54c0\nplatform linux-x86_64\n",
        )
        .unwrap();
        // A checkout's own files are not an archive: it has no QEMU there.
        assert!(matches!(Source::of(&exe).unwrap(), Source::Checkout));
        std::fs::create_dir_all(root.join("qemu")).unwrap();
        let archive = Source::of(&exe).unwrap();
        assert!(matches!(&archive, Source::Archive(t) if t.platform == "linux-x86_64"));
        assert_eq!(archive.follows().unwrap(), Some(Kind::Weekly));
        let packaged = |text: &str| {
            std::fs::write(root.join(crate::install::PACKAGED_FILE), text).unwrap();
            Source::of(&exe)
        };
        let Source::Package(p) = packaged("update = \"sudo pacman -Syu\"\n").unwrap() else {
            panic!("not a package");
        };
        assert!(p.note().contains("run sudo pacman -Syu"), "{}", p.note());
        let follows = "update = \"sudo pacman -Syu\"\nchannels = \"/usr/lib/x/channel\"\n";
        let Source::System(_, program) = packaged(follows).unwrap() else {
            panic!("not a system that follows the releases");
        };
        assert_eq!(program, Path::new("/usr/lib/x/channel"));
        assert!(packaged("update = 1\n").is_err());
    }

    /// A binary replaced since this process started is run from its path again, which holds the
    /// new one; a path that is there, or names no replaced file, is run as it is.
    #[test]
    fn a_restart_runs_the_binary_the_update_installed_at_the_same_path() {
        let d = std::env::temp_dir().join(format!("reims-ctl-restart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let bin = d.join("reims-ctl");
        std::fs::write(&bin, "new").unwrap();
        assert_eq!(restart_path(d.join("reims-ctl (deleted)")), bin);
        assert_eq!(restart_path(bin.clone()), bin);
        // A file of that name is the one to run.
        let named = d.join("odd (deleted)");
        std::fs::write(&named, "").unwrap();
        assert_eq!(restart_path(named.clone()), named);
        assert_eq!(restart_path(d.join("gone")), d.join("gone"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A binary another is installed over at its path since it was noted, as an update installs
    /// the new reims-ctl over the one an open interface runs, is told from the one noted: by its
    /// file, whether the new one is written beside it and renamed over it, as cargo install
    /// does, or written in its place, and even where it keeps its length and time of last
    /// write. The one noted, left as it was, is not; nor is a path that holds nothing now.
    #[test]
    fn a_binary_installed_over_the_one_noted_is_seen() {
        let d = std::env::temp_dir().join(format!("reims-ctl-replaced-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let bin = d.join("reims-ctl");
        std::fs::write(&bin, "build a").unwrap();
        let noted = BinaryFile::of(&bin).unwrap();
        let kept = replaced(&bin, &noted);
        // Written beside it and renamed over it, of the same length and time of last write.
        let new = d.join("reims-ctl.new");
        std::fs::write(&new, "build b").unwrap();
        let f = std::fs::File::options().write(true).open(&new).unwrap();
        f.set_modified(std::fs::metadata(&bin).unwrap().modified().unwrap())
            .unwrap();
        drop(f);
        std::fs::rename(&new, &bin).unwrap();
        let renamed_over = replaced(&bin, &noted);
        let noted = BinaryFile::of(&bin).unwrap();
        // Written in its place.
        std::fs::write(&bin, "build c, longer").unwrap();
        let written_over = replaced(&bin, &noted);
        std::fs::remove_file(&bin).unwrap();
        let gone = replaced(&bin, &noted);
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(
            (kept, renamed_over, written_over, gone),
            (false, true, true, false),
            "(kept, renamed over, written over, gone)"
        );
        let note = replaced_note(Path::new("/opt/bin/reims-ctl"));
        // The note shows the path in the host's own separators (`paths::tilde`).
        let shown = if cfg!(windows) {
            r"\opt\bin\reims-ctl"
        } else {
            "/opt/bin/reims-ctl"
        };
        assert!(
            note.starts_with(&format!(
                "reims-ctl was updated since this one started ({shown} holds another build now): \
                 quit it and run reims-ctl again."
            )),
            "{note}"
        );
    }

    /// On Windows the installer sets the running reims-ctl aside before it installs the new one:
    /// it renames it beside itself (`NAME.old-N`), which the process keeps running, and copies
    /// it back to its path. The copy has the same bytes, length and time of last write, but it is
    /// another file, so the binary noted there counts as replaced from then on, before the
    /// install writes the new build over the copy. The file set aside is still the one noted.
    /// Until the binary is replaced nothing is refused; after that, what would pair this build's
    /// kexts and ROM with the install's QEMU is refused with the note.
    #[test]
    fn a_binary_set_aside_and_copied_back_is_replaced() {
        let d = std::env::temp_dir().join(format!("reims-ctl-copied-back-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let bin = d.join("reims-ctl.exe");
        std::fs::write(&bin, "build a").unwrap();
        let noted = BinaryFile::of(&bin).unwrap();
        let before = refuse(replaced(&bin, &noted).then(|| bin.clone())).is_ok();
        let aside = d.join("reims-ctl.exe.old-0");
        std::fs::rename(&bin, &aside).unwrap();
        std::fs::copy(&aside, &bin).unwrap();
        let f = std::fs::File::options().write(true).open(&bin).unwrap();
        f.set_modified(std::fs::metadata(&aside).unwrap().modified().unwrap())
            .unwrap();
        drop(f);
        let copied_back = replaced(&bin, &noted);
        let aside_kept = !replaced(&aside, &noted);
        let refused = refuse(copied_back.then(|| bin.clone())).map_err(|e| format!("{e:#}"));
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(
            (before, copied_back, aside_kept),
            (true, true, true),
            "(nothing refused before, the copy is another file, the one set aside is the same)"
        );
        assert_eq!(refused, Err(replaced_note(&bin)));
    }

    /// A start removes what the installer set aside, the `NAME.old-N` of reims-ctl, reims-util and
    /// reims-restore, and leaves the programs themselves and every other file, a near name's among
    /// them.
    #[test]
    fn a_start_removes_the_programs_the_installer_set_aside() {
        let d = std::env::temp_dir().join(format!("reims-ctl-set-aside-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let gone = [
            "reims-ctl.exe.old-0",
            "reims-ctl.exe.old-12",
            "reims-ctl-gui.exe.old-0",
            "reims-util.exe.old-3",
            "reims-restore.exe.old-0",
        ];
        let kept = [
            "reims-ctl.exe",
            "reims-util.exe",
            "reims-restore.exe",
            "reims-ctl.exe.old-",
            "reims-ctl.exe.old-1x",
            "reims-ctl.old-0",
            "qemu.exe.old-0",
            "reims-ctl.exe.old-0.txt",
        ];
        for n in gone.iter().chain(&kept) {
            std::fs::write(d.join(n), n).unwrap();
        }
        remove_set_aside(&d);
        let mut left: Vec<_> = std::fs::read_dir(&d)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        let mut want: Vec<_> = kept.iter().map(|n| n.to_string()).collect();
        want.sort();
        assert_eq!(left, want);
        // A directory that is not there is no error.
        remove_set_aside(&d.join("none"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// What /proc/self/exe names for a running binary replaced as an update replaces it: the
    /// path with " (deleted)", which [`restart_path`] maps back to the path, now the new binary.
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_names_a_replaced_running_binary_deleted() {
        let d = std::env::temp_dir().join(format!("reims-ctl-exe-deleted-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let bin = d.join("sleeper");
        // The running binary is this test binary, copied, idling in install's idle test, as the
        // prune test's QEMU does: a copy of /bin/sleep ran no sleep where /bin/sleep is uutils'
        // one binary of every utility (Ubuntu 26.04's coreutils), which picks the utility by its
        // file's name, whatever argv[0] says ("coreutils: unknown program 'sleeper'", GitHub's
        // ubuntu-26.04 runner, 2026-12-04).
        let this = std::env::current_exe().unwrap();
        std::fs::copy(&this, &bin).unwrap();
        // The copy's write handle is closed, but another test's child forked while it was open
        // holds it until that child execs, and an exec of a file open for writing fails with
        // ETXTBSY: spawn again until that child has let go of it.
        let busy = std::time::Instant::now();
        let mut child = loop {
            let spawned = Command::new(&bin)
                .args(["--exact", "install::tests::idle_as_a_qemu"])
                .env("REIMS_CTL_TEST_IDLE", "1")
                .stdout(std::process::Stdio::null())
                .spawn();
            match spawned {
                Err(e)
                    if e.raw_os_error() == Some(libc::ETXTBSY)
                        && busy.elapsed() < std::time::Duration::from_secs(10) =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                spawned => break spawned.unwrap(),
            }
        };
        // spawn returns once the child's exec lets go of this process's memory, which the kernel
        // does a moment before it names the new binary as the child's exe: wait for that name.
        let exe = format!("/proc/{}/exe", child.id());
        let start = std::time::Instant::now();
        while std::fs::read_link(&exe).ok().as_deref() != Some(bin.as_path()) {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "the sleeper never ran"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // cargo install --force: the new binary written beside, then renamed over the old.
        let new = d.join("sleeper.new");
        std::fs::copy(&this, &new).unwrap();
        std::fs::rename(&new, &bin).unwrap();
        let named = std::fs::read_link(format!("/proc/{}/exe", child.id())).unwrap();
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(named, d.join("sleeper (deleted)"));
        assert_eq!(restart_path(named), bin);
        let _ = std::fs::remove_dir_all(&d);
    }

    fn run(dir: &Path, args: &[&str]) {
        let ok = git_command(dir)
            .args(args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap()
            .status
            .success();
        assert!(ok, "git {}", args.join(" "));
    }

    #[test]
    fn git_drops_every_variable_that_names_another_repository() {
        let c = git_command(Path::new("/checkout"));
        let dropped: Vec<_> = c
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| k)
            .collect();
        for v in GIT_REPOSITORY_ENV {
            assert!(dropped.contains(&std::ffi::OsStr::new(v)), "{v}");
        }
    }

    /// The update of a whole system, whose graphics driver comes with it, names the suspended VMs
    /// and goes on only where the user says so. One of reims-ctl alone asks nothing, nor does one
    /// where no VM is suspended.
    #[test]
    fn an_update_of_the_system_asks_first_where_a_vm_is_suspended() {
        let env = crate::testenv::Env::new("update-suspended");
        let package = Packaged {
            update: "sudo pacman -Syu".into(),
            channels: Some("/c".into()),
        };
        let system = Source::System(package, "/c".into());
        let unasked = |s: &Source| s.keep_suspended(|what| panic!("asked: {what}"));
        unasked(&system).unwrap();
        let entry = |name: &str| crate::vm::Entry {
            name: name.into(),
            dir: env.root.join(name),
        };
        let vms = vec![entry("mac"), entry("off")];
        crate::suspend::suspended_on(&vms[0].dir, &[]);
        crate::vm::Registry { vms }.save().unwrap();

        let mut said = String::new();
        let asked = system.keep_suspended(|what| {
            said = what.into();
            false
        });
        assert_eq!(asked.unwrap_err().to_string(), "nothing was updated");
        assert!(said.starts_with("Suspended: mac. Start every"), "{said}");
        system.keep_suspended(|_| true).unwrap();
        unasked(&Source::Checkout).unwrap();
        let root = env.root.join("reims");
        for d in ["bin", "qemu"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        let version = "reims-vgpu 2026-12-05.c5bc54c\ncommit c5bc54c0\nplatform linux-x86_64\n";
        std::fs::write(root.join("VERSION"), version).unwrap();
        let archive = Source::of(&root.join("bin").join("reims-ctl")).unwrap();
        assert!(matches!(archive, Source::Archive(_)));
        unasked(&archive).unwrap();
    }

    #[test]
    fn channels_follow_their_branches() {
        assert_eq!(Channel::of("master"), Some(Channel::Stable));
        assert_eq!(Channel::of("development"), Some(Channel::Development));
        assert_eq!(Channel::of("steelbrain/feature"), None);
        // The nightly releases are no branch, and a checkout says which channels it has.
        assert_eq!(Channel::Nightly.branch(), None);
        let e = switch(Path::new("/checkout"), Channel::Nightly).unwrap_err();
        assert!(
            e.to_string().contains("stable (master) and development"),
            "{e}"
        );
    }

    /// An update tells of a slower next start on a Mac alone.
    #[test]
    fn an_update_tells_of_a_slower_start_on_a_mac_alone() {
        let on = |os| {
            let arch = crate::host::Arch::Aarch64;
            slower_start(Host { os, arch })
        };
        let said = on(Os::Mac).unwrap();
        assert!(said.contains("next start of each VM may be slower once"));
        for os in [Os::Linux, Os::Windows, Os::Other] {
            assert_eq!(on(os), None);
        }
    }

    /// Where nothing is built, development is the nightly releases, and stable the weekly.
    #[test]
    fn channels_follow_the_releases_where_nothing_is_built() {
        let of = |c: Channel| c.releases();
        assert_eq!(of(Channel::Stable), Kind::Weekly);
        assert_eq!(of(Channel::Nightly), Kind::Nightly);
        assert_eq!(of(Channel::Development), Kind::Nightly);
    }

    /// An update builds nothing only where the checkout's HEAD, the remote branch it tracks, the
    /// install's commit and its QEMU build's commit are one: a commit on the remote, a checkout
    /// moved past the install, a QEMU kept from another commit (--skip-qemu), one that no longer
    /// runs and a detached HEAD each build.
    #[test]
    fn an_update_builds_nothing_where_the_install_is_the_remotes_latest_commit() {
        let d = crate::testenv::git_dir().join(format!("reims-ctl-current-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let (origin, clone) = (d.join("origin"), d.join("clone"));
        std::fs::create_dir_all(&origin).unwrap();
        run(&origin, &["init", "-q", "-b", "master"]);
        run(&origin, &["config", "user.name", "t"]);
        run(&origin, &["config", "user.email", "t@t"]);
        let commit_on = |dir: &Path, s: &str| {
            std::fs::write(dir.join("file"), s).unwrap();
            run(dir, &["add", "file"]);
            run(dir, &["commit", "-q", "-m", s]);
        };
        commit_on(&origin, "one");
        run(
            &d,
            &[
                "clone",
                "-q",
                origin.to_str().unwrap(),
                clone.to_str().unwrap(),
            ],
        );
        let short = || git_output(&clone, &["rev-parse", "--short", "HEAD"]).unwrap();
        // As install-ctl.sh names a QEMU build: its time, then the commit it was built at.
        let qemu_at = |c: &str| {
            let q = d.join(format!("qemu/20261116-010203-{c}"));
            std::fs::create_dir_all(q.join("bin")).unwrap();
            q
        };
        let install = |commit: &str, qemu: PathBuf| Install {
            repo: clone.clone(),
            commit: commit.into(),
            qemu,
            installed_at: String::new(),
            shell: PathBuf::new(),
        };
        let first = short();
        assert_eq!(
            current(&install(&first, qemu_at(&first))),
            Some(first.clone())
        );
        assert_eq!(
            nothing_to_build(&install(&first, qemu_at(&first)), &first),
            format!(
                "reims-ctl is up to date: it and its QEMU were installed from {first}, the latest \
                 commit of the stable channel (master). Nothing to build. To install it again \
                 anyway, run {}",
                clone.join(crate::install::INSTALL_SCRIPT).display()
            )
        );
        // A commit on the remote: the update builds it.
        commit_on(&origin, "two");
        assert_eq!(current(&install(&first, qemu_at(&first))), None);
        // The checkout pulled it, and the install is still the first commit's.
        run(&clone, &["pull", "-q", "--ff-only"]);
        let second = short();
        assert_eq!(current(&install(&first, qemu_at(&first))), None);
        // reims-ctl installed from it, with the first commit's QEMU kept.
        assert_eq!(current(&install(&second, qemu_at(&first))), None);
        assert_eq!(current(&install(&second, d.join("qemu/gone"))), None);
        assert_eq!(
            current(&install(&second, qemu_at(&second))),
            Some(second.clone())
        );
        // A library its QEMU loads went with an update of the system.
        #[cfg(unix)]
        {
            let qemu = qemu_at(&second).join("bin/qemu-system-x86_64");
            crate::testenv::program(&qemu, "#!/bin/sh\necho 'QEMU emulator version 11.0'\n");
            assert!(current(&install(&second, qemu_at(&second))).is_some());
            crate::testenv::program(&qemu, "#!/bin/sh\necho 'no libfdt.so.1' >&2\nexit 127\n");
            assert_eq!(current(&install(&second, qemu_at(&second))), None);
            std::fs::remove_file(&qemu).unwrap();
        }
        // No record of a commit, and a detached HEAD, which follows no remote branch.
        assert_eq!(current(&install("", qemu_at(&second))), None);
        run(&clone, &["switch", "-q", "--detach"]);
        assert_eq!(current(&install(&second, qemu_at(&second))), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn switching_fetches_and_tracks_the_channels_branch() {
        let d = crate::testenv::git_dir().join(format!("reims-ctl-channel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let (origin, clone) = (d.join("origin"), d.join("clone"));
        std::fs::create_dir_all(&origin).unwrap();
        run(&origin, &["init", "-q", "-b", "master"]);
        run(&origin, &["config", "user.name", "t"]);
        run(&origin, &["config", "user.email", "t@t"]);
        // The branches' locks differ, as a pull of a lock change finds them.
        let lock = |dir: &Path, s: &str| std::fs::write(dir.join("Cargo.lock"), s).unwrap();
        lock(&origin, "stable");
        run(&origin, &["add", "Cargo.lock"]);
        run(&origin, &["commit", "-q", "-m", "stable"]);
        run(&origin, &["switch", "-q", "-c", "development"]);
        lock(&origin, "development");
        run(&origin, &["commit", "-q", "-a", "-m", "development"]);
        run(&origin, &["switch", "-q", "master"]);
        // A single-branch clone, whose fetches keep only master.
        run(
            &d,
            &[
                "clone",
                "-q",
                "--single-branch",
                "-b",
                "master",
                origin.to_str().unwrap(),
                "clone",
            ],
        );
        // The build rewrote the clone's lock.
        lock(&clone, "built");

        switch(&clone, Channel::Development).unwrap();
        assert_eq!(current_branch(&clone).as_deref(), Some("development"));
        assert_eq!(
            std::fs::read_to_string(clone.join("Cargo.lock")).unwrap(),
            "development"
        );
        assert_eq!(
            git_output(&clone, &["rev-parse", "--abbrev-ref", "@{u}"]).as_deref(),
            Some("origin/development")
        );
        assert_eq!(following(&clone), "the development channel (development)");

        switch(&clone, Channel::Stable).unwrap();
        assert_eq!(following(&clone), "the stable channel (master)");
        let _ = std::fs::remove_dir_all(&d);
    }
}
