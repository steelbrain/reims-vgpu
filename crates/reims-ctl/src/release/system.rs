//! The update of reims-ctl where it is a package of its operating system that follows the
//! releases: Reims OS, whose pacman has a repository of them, `[reimsos]`.
//!
//! The package's `packaged.toml` names the system's program for it
//! ([`Packaged::channels`]), `/usr/lib/reimsos/reimsos-channel`
//! (`os/pkg/reimsos-settings/reimsos-channel`): `show` prints the channel followed, and `update
//! stable` or `update nightly TAG`, as root, names that repository's servers and runs `pacman
//! -Syu`, which brings this package together with the system's others: a new one is linked to the
//! system's libraries of its day, and pacman refuses it where they are older. A nightly release's
//! address holds its version, which changes each day, so each update names the newest here.
//!
//! pacman asks its questions, and sudo its password, on the terminal, so what pacman says is not
//! read. Where it fails, it is run again to print what it would do ([`waiting`]), which changes
//! nothing, to tell the user which package waits for which.

use super::{Age, Kind, Site};
use crate::install::Packaged;
use crate::update::Outcome;
use anyhow::{Context, Result, bail};
use std::path::Path;
use std::process::Command;

/// The releases the system follows, as its program `channels` says.
pub fn follows(channels: &Path) -> Result<Kind> {
    let out = Command::new(channels)
        .arg("show")
        .stdin(std::process::Stdio::null())
        .output()
        .with_context(|| format!("run {}", channels.display()))?;
    let said = String::from_utf8_lossy(&out.stdout);
    Kind::named(said.trim()).with_context(|| {
        format!(
            "{} names no channel: {}",
            channels.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        )
    })
}

/// Updates the system `packaged` is of, whose program is `channels`, to the newest release of
/// `kind`, which it follows from then on, or of the kind it follows. `exe` is this reims-ctl.
pub fn update(
    packaged: &Packaged,
    channels: &Path,
    exe: &Path,
    site: &Site,
    kind: Option<Kind>,
) -> Result<Outcome> {
    let kind = match kind {
        Some(k) => k,
        None => follows(channels)?,
    };
    let version = site.newest(kind)?;
    let noun = kind.noun();
    let age = super::age(&version, super::VERSION);
    match age {
        Age::Same => println!("reims-ctl is {version} already, the newest {noun} release."),
        Age::Older => println!("{}", super::older_note(kind, &version, super::VERSION)),
        Age::SameDay | Age::Newer => println!("The newest {noun} release is {version}."),
    }
    println!(
        "Updating this system and reims-ctl with it, as {} does. It asks before it changes \
         anything.\n",
        packaged.update
    );
    let status = crate::os::run_in_terminal(command(channels, kind, &version, is_root()))
        .with_context(|| format!("run {} as root", channels.display()))?;
    if !status.success() {
        let why = would_do().and_then(|said| waiting(&said));
        let Some(w) = why else {
            bail!("the update ended early: what pacman says is above");
        };
        let newer =
            |k| (site.newest(k).ok()).is_some_and(|v| super::age(&v, super::VERSION) == Age::Newer);
        bail!(
            "{}",
            waits_note(&w, kind, kind == Kind::Weekly && newer(Kind::Nightly))
        );
    }
    let now = installed(exe).unwrap_or_default();
    if now == super::VERSION {
        println!("\n{}", stays_note(age, &version, &now));
        return Ok(Outcome::Current);
    }
    println!(
        "\nUpdated reims-ctl and its QEMU from {} to {now}.",
        super::VERSION
    );
    println!("VMs that are running keep the QEMU they started with until they are turned off.");
    Ok(Outcome::Updated)
}

/// What an update says that left reims-ctl at `now`, the newest release, `version`, being `age`
/// against it: a newer one has no packages for the system where its Reims OS jobs failed.
pub(super) fn stays_note(age: Age, version: &str, now: &str) -> String {
    let why = match age {
        Age::Newer => format!(": pacman found no packages of the release {version}"),
        _ => String::new(),
    };
    format!("The system is up to date, and reims-ctl stays at {now}{why}.")
}

/// The command that has the system's program `channels` name the release of `version`, one of
/// `kind`, and update the system: by sudo, which asks for the password, unless `root` says that
/// this user is root.
pub(super) fn command(channels: &Path, kind: Kind, version: &str, root: bool) -> Command {
    let mut c = Command::new(if root { channels } else { Path::new("sudo") });
    if !root {
        c.arg(channels);
    }
    c.args(["update", kind.channel()]);
    if kind == Kind::Nightly {
        c.arg(format!("nightly-{version}"));
    }
    c
}

fn is_root() -> bool {
    #[cfg(unix)]
    return crate::os::uid() == 0;
    #[cfg(not(unix))]
    false
}

/// The version that the reims-ctl at `exe` prints, `reims-ctl 2026-12-05.c5bc54c (...)`.
fn installed(exe: &Path) -> Option<String> {
    let out = Command::new(exe).arg("--version").output().ok()?;
    let said = String::from_utf8_lossy(&out.stdout);
    said.split_whitespace().nth(1).map(str::to_owned)
}

/// What pacman says of the update of the system as its databases are now, changing nothing.
fn would_do() -> Option<String> {
    let out = Command::new("pacman")
        .args(["-Su", "--print", "--noconfirm"])
        .env("LC_ALL", "C")
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout))
}

/// Why pacman refuses an update over what our packages need.
#[derive(Clone, Debug, PartialEq)]
pub enum Waiting {
    /// The system's newer `package` no longer has the library `needs`, which the installed
    /// reims-vgpu loads.
    System { package: String, needs: String },
    /// The new reims-vgpu needs `needs`, which no package of the system has yet.
    Ours { needs: String },
}

/// What `said`, pacman's output, refuses over one of our packages, if that is why.
pub fn waiting(said: &str) -> Option<Waiting> {
    let ours = |name: &str| ["reims-vgpu", "reimsos", "reimsos-settings"].contains(&name);
    let quoted = |s: &str| s.trim_matches(['\'', '"', '`', ',', '.']).to_owned();
    said.lines().find_map(|line| {
        let line = line.trim_start_matches([':', ' ']);
        // installing libslirp (5.0-1) breaks dependency 'libslirp.so=0-64' required by reims-vgpu
        if let Some((package, rest)) = line
            .strip_prefix("installing ")
            .and_then(|l| l.split_once(" breaks dependency "))
        {
            let (needs, by) = rest.split_once(" required by ")?;
            return ours(by.trim()).then(|| Waiting::System {
                package: package.split(' ').next().unwrap_or(package).to_owned(),
                needs: quoted(needs),
            });
        }
        // unable to satisfy dependency 'glibc>=2.44' required by reims-vgpu
        if let Some((needs, by)) = line
            .split_once("unable to satisfy dependency ")
            .and_then(|(_, l)| l.split_once(" required by "))
        {
            return ours(by.trim()).then(|| Waiting::Ours {
                needs: quoted(needs),
            });
        }
        // warning: cannot resolve "glibc>=2.44", a dependency of "reims-vgpu"
        let (needs, by) = line
            .split_once("cannot resolve ")?
            .1
            .split_once(" a dependency of ")?;
        ours(&quoted(by)).then(|| Waiting::Ours {
            needs: quoted(needs),
        })
    })
}

/// What an update that pacman refused for `w` says; `nightly` is whether a nightly release newer
/// than the installed one is there to offer.
pub fn waits_note(w: &Waiting, kind: Kind, nightly: bool) -> String {
    let next = if nightly {
        "To update now, run reims-ctl update --channel nightly, which follows the nightly \
         releases from then on; a newer one is out"
            .to_owned()
    } else {
        format!(
            "Run the update again after the next {} release",
            kind.noun()
        )
    };
    match w {
        Waiting::System { package, needs } => format!(
            "nothing was changed. The system's new {package} has to wait for a new reims-vgpu: \
             the installed one needs {needs}, which that {package} no longer has. {next}"
        ),
        Waiting::Ours { needs } => format!(
            "nothing was changed. The new reims-vgpu has to wait for the system: it needs \
             {needs}, which the system's repositories don't have yet. Run the update again in a \
             day or two"
        ),
    }
}
