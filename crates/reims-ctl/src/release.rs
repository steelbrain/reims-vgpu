//! reims-vgpu's prebuilt releases, which an install that built nothing updates from: a release
//! archive someone unpacked (`archive`), and Reims OS's packages (`system`). `.github/release.sh`
//! publishes them: a weekly release, tagged with its version, which GitHub calls the latest, and
//! nightly ones, tagged `nightly-<version>`, each deleted a week after it.
//!
//! The newest of each is read from GitHub's web pages, not from its API, which refuses a host
//! more than 60 unauthenticated requests an hour: the weekly from where `releases/latest`
//! redirects, a nightly from `releases.atom`, the last published of the latest day
//! ([`newest_nightly`]). A release's files are `releases/download/<tag>/<name>`. `gh release
//! create` keeps a release a draft, which none of these pages shows, until its last file is up.
//!
//! A request's User-Agent is `reims-ctl`, and no header names the host, its user, its system or
//! the version installed.
//!
//! `REIMS_CTL_RELEASES` names another address than GitHub's, for the tests' own server.

pub mod archive;
pub mod system;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, bail};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Duration;

/// This reims-ctl's own version, `2026-12-05.c5bc54c`, as its build read it.
pub const VERSION: &str = env!("REIMS_CTL_VERSION");

/// Where the releases are.
pub const RELEASES: &str = "https://github.com/steelbrain/reims-vgpu/releases";

/// The most a page read whole may hold: SHA256SUMS or `releases.atom`.
const PAGE_LIMIT: u64 = 8 << 20;

/// How often a download that gets no further tries again, and how long it waits before each.
const TRIES: u32 = 5;
const WAIT: Duration = Duration::from_millis(if cfg!(test) { 5 } else { 3000 });

/// The releases an install follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Weekly,
    Nightly,
}

impl Kind {
    /// The kind, as sentences name it.
    pub fn noun(self) -> &'static str {
        match self {
            Kind::Weekly => "weekly",
            Kind::Nightly => "nightly",
        }
    }

    /// The channel's name, as `update --channel` takes it and an install records it.
    pub fn channel(self) -> &'static str {
        match self {
            Kind::Weekly => "stable",
            Kind::Nightly => "nightly",
        }
    }

    /// The kind whose [`Kind::channel`] is `name`.
    pub fn named(name: &str) -> Option<Kind> {
        [Kind::Weekly, Kind::Nightly]
            .into_iter()
            .find(|k| k.channel() == name)
    }

    /// The version of the release tagged `tag`, where it is one of this kind.
    pub fn version(self, tag: &str) -> Option<&str> {
        let v = match self {
            Kind::Weekly => tag,
            Kind::Nightly => tag.strip_prefix("nightly-")?,
        };
        crate::build_version::is_version(v).then_some(v)
    }
}

/// A release's version against the installed one's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Age {
    Same,
    Older,
    /// Another commit of the same day: a version holds no time, so which is newer isn't known
    /// from the two.
    SameDay,
    Newer,
}

/// How old the version `offered` is against `installed`. An install with no version of its own
/// (`unversioned`) is older than any.
pub fn age(offered: &str, installed: &str) -> Age {
    let day = |v: &str| v.get(..10).unwrap_or_default().to_owned();
    if offered == installed {
        Age::Same
    } else if !crate::build_version::is_version(installed) {
        Age::Newer
    } else {
        match day(offered).cmp(&day(installed)) {
            std::cmp::Ordering::Less => Age::Older,
            std::cmp::Ordering::Equal => Age::SameDay,
            std::cmp::Ordering::Greater => Age::Newer,
        }
    }
}

/// What an update says where the newest release is older than what is installed: nothing goes
/// back to an older build.
pub fn older_note(kind: Kind, offered: &str, installed: &str) -> String {
    format!(
        "The newest {kind} release, {offered}, is older than the installed {installed}, which \
         stays until a newer {kind} release is out.",
        kind = kind.noun()
    )
}

/// The releases' pages.
pub struct Site {
    base: String,
    agent: ureq::Agent,
}

impl Site {
    pub fn new() -> Site {
        Site::at(&std::env::var("REIMS_CTL_RELEASES").unwrap_or_else(|_| RELEASES.into()))
    }

    /// The releases at `base`: over HTTPS alone, its redirects included, unless `base` itself is
    /// HTTP, as a test's server is. A request ends where its connection, its answer's head or any
    /// read of its body stalls for a minute.
    pub fn at(base: &str) -> Site {
        let minute = Some(Duration::from_secs(60));
        let agent = ureq::Agent::config_builder()
            .user_agent("reims-ctl")
            .https_only(!base.starts_with("http://"))
            .http_status_as_error(false)
            .timeout_connect(minute)
            .timeout_recv_response(minute)
            .timeout_per_read(minute)
            .build()
            .into();
        Site {
            base: base.trim_end_matches('/').into(),
            agent,
        }
    }

    /// The version of the newest release of `kind`.
    pub fn newest(&self, kind: Kind) -> Result<String> {
        match kind {
            Kind::Weekly => self.latest(),
            Kind::Nightly => {
                let feed = self.page(&format!("{}.atom", self.base))?;
                newest_nightly(&feed)
                    .map(str::to_owned)
                    .context("there is no nightly release now: try again tomorrow")
            }
        }
    }

    /// The version in the tag that `releases/latest` redirects to.
    fn latest(&self) -> Result<String> {
        let url = format!("{}/latest", self.base);
        let request = (self.agent.get(&url).config()).max_redirects(0).build();
        let answer = request.call().map_err(unreachable)?;
        let status = answer.status();
        if !status.is_redirection() {
            refuse(status.as_u16(), "the newest release")?;
        }
        let to = answer.headers().get("location");
        let tag = to.and_then(|l| l.to_str().ok()?.rsplit_once("/tag/"));
        tag.and_then(|(_, tag)| Kind::Weekly.version(tag))
            .map(str::to_owned)
            .context("GitHub named no weekly release: try again later")
    }

    /// The address of the file `name` of the release tagged `tag`.
    fn file(&self, tag: &str, name: &str) -> String {
        format!("{}/download/{tag}/{name}", self.base)
    }

    /// The page at `url`, read whole.
    fn page(&self, url: &str) -> Result<String> {
        let mut answer = self.agent.get(url).call().map_err(unreachable)?;
        refuse(answer.status().as_u16(), last(url))?;
        (answer.body_mut().with_config().limit(PAGE_LIMIT))
            .read_to_string()
            .map_err(unreachable)
    }

    /// The SHA-256 that the SHA256SUMS of the release tagged `tag` gives its file `name`.
    pub fn sum(&self, tag: &str, name: &str) -> Result<String> {
        let sums = self.page(&self.file(tag, "SHA256SUMS"))?;
        sum_of(&sums, name).map(str::to_owned).with_context(|| {
            format!("the release {tag} has no {name}: reims-vgpu publishes none for this system")
        })
    }

    /// The length of the file `name` of the release tagged `tag`.
    pub fn len(&self, tag: &str, name: &str) -> Result<u64> {
        let answer = (self.agent.head(self.file(tag, name)).call()).map_err(unreachable)?;
        refuse(answer.status().as_u16(), name)?;
        let length = answer.headers().get("content-length");
        length
            .and_then(|l| l.to_str().ok()?.parse().ok())
            .with_context(|| format!("GitHub gave no length for {name}: try again later"))
    }

    /// Downloads the file `name` of the release tagged `tag`, of `len` bytes, to `to`, going on
    /// from what `to` holds, and tells `progress` how much it has. A connection that breaks is
    /// taken up again, up to [`TRIES`] times in a row that bring nothing.
    pub fn fetch(
        &self,
        tag: &str,
        name: &str,
        len: u64,
        to: &Path,
        progress: &mut dyn FnMut(u64),
    ) -> Result<()> {
        let shown = || format!("write {}", crate::paths::tilde(to));
        // Not opened to append: Windows lets no such handle shorten its file.
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(to)
            .with_context(shown)?;
        let mut have = file.seek(SeekFrom::End(0)).with_context(shown)?;
        if have > len {
            empty(&mut file).with_context(shown)?;
            have = 0;
        }
        let mut failed = 0;
        while have < len {
            let before = have;
            let ended = self.go_on(tag, name, &mut file, &mut have, progress);
            if have >= len {
                break;
            }
            failed = if have > before { 0 } else { failed + 1 };
            if failed == TRIES {
                ended?;
                bail!("GitHub ended the download of {name} early: try again later");
            }
            if let Err(e) = &ended
                && e.downcast_ref::<Refused>().is_some()
            {
                return ended;
            }
            std::thread::sleep(WAIT);
        }
        reims_restore::sys::synced(&file).with_context(shown)
    }

    /// One request of [`Site::fetch`], for what follows the first `have` bytes.
    fn go_on(
        &self,
        tag: &str,
        name: &str,
        file: &mut std::fs::File,
        have: &mut u64,
        progress: &mut dyn FnMut(u64),
    ) -> Result<()> {
        let mut request = self.agent.get(self.file(tag, name));
        if *have > 0 {
            request = request.header("Range", format!("bytes={have}-"));
        }
        let mut answer = request.call().map_err(unreachable)?;
        let status = answer.status().as_u16();
        refuse(status, name)?;
        if status != 206 && *have > 0 {
            // The whole file, not its rest.
            empty(file).map_err(unwritten)?;
            *have = 0;
        }
        let mut body = answer.body_mut().as_reader();
        let mut piece = vec![0; 1 << 18];
        loop {
            let n = (body.read(&mut piece)).context("the connection to GitHub broke")?;
            if n == 0 {
                return Ok(());
            }
            file.write_all(&piece[..n]).map_err(unwritten)?;
            *have += n as u64;
            progress(*have);
        }
    }
}

/// Empties `file` and goes back to its start: a write past the end would leave zeros before it.
fn empty(file: &mut std::fs::File) -> std::io::Result<()> {
    file.set_len(0)?;
    file.rewind()
}

/// The error that ends a download whose bytes can't be written.
fn unwritten(e: std::io::Error) -> Refused {
    Refused(format!("write the download: {e}"))
}

/// An error another try does not end.
#[derive(Debug)]
struct Refused(String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// Why GitHub could not be asked.
fn unreachable(e: ureq::Error) -> anyhow::Error {
    let e = anyhow::Error::from(e);
    if let Some(clock) = crate::downloads::wrong_clock(&e) {
        return anyhow::anyhow!(
            "GitHub, where the releases are, answered with a certificate that isn't valid ({e}). \
             {clock}"
        );
    }
    anyhow::anyhow!("can't reach GitHub, where the releases are: is this computer online? ({e})")
}

/// An error where `status` is no answer with `what`.
fn refuse(status: u16, what: &str) -> Result<()> {
    let why = match status {
        200 | 206 => return Ok(()),
        404 | 410 => format!(
            "GitHub has no {what} now: the release may still be going up, or was just deleted. Try \
             again in a few minutes"
        ),
        403 | 429 => "GitHub is refusing requests from this network for now, as it does after \
                      too many: try again later"
            .into(),
        _ => format!("GitHub answered {status} for {what}: try again later"),
    };
    Err(Refused(why).into())
}

/// The last part of `url`.
fn last(url: &str) -> &str {
    url.rsplit('/').next().unwrap_or(url)
}

/// The version of the newest nightly release that `releases.atom`, `feed`, lists: one of the latest
/// day, and of that day's the last published, as its entry's `<updated>` says, since GitHub doesn't
/// list two of one day in the order they came out. The day comes first, so that an older release
/// doesn't come back once its notes are edited. Where the feed has no entry, its first nightly.
fn newest_nightly(feed: &str) -> Option<&str> {
    let entries = feed.split("<entry>").skip(1).filter_map(|entry| {
        // The first link is the entry's own release's: its notes may name another.
        let version = Kind::Nightly.version(tag_at(entry.split_once(TAG)?.1))?;
        let published = (entry.split_once("<updated>"))
            .and_then(|(_, rest)| rest.split_once('<'))
            .map_or("", |(time, _)| time);
        Some(((version.get(..10)?, published), version))
    });
    let newest = entries.max_by_key(|(when, _)| *when);
    newest.map(|(_, version)| version).or_else(|| {
        let mut links = feed.split(TAG).skip(1);
        links.find_map(|rest| Kind::Nightly.version(tag_at(rest)))
    })
}

/// What a link to a release's page has before the release's tag.
const TAG: &str = "/releases/tag/";

/// The tag that `rest`, what follows [`TAG`] in a page, begins with.
fn tag_at(rest: &str) -> &str {
    rest.split(['"', '<', '&']).next().unwrap_or(rest)
}

/// The SHA-256 that `sums`, a SHA256SUMS, gives the file `name`.
fn sum_of<'a>(sums: &'a str, name: &str) -> Option<&'a str> {
    sums.lines().find_map(|l| {
        let (sum, file) = l.split_once(' ')?;
        let named = file.trim_start_matches([' ', '*']) == name;
        (named && sum.len() == 64 && sum.bytes().all(|b| b.is_ascii_hexdigit())).then_some(sum)
    })
}

/// The SHA-256 of the file at `path`, in lowercase hex.
pub(crate) fn sha256_of(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut piece = vec![0; 1 << 20];
    loop {
        match file.read(&mut piece)? {
            0 => break,
            n => hash.update(&piece[..n]),
        }
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// What the archive at `path` takes unpacked, from its own record: a .zip's list of its files,
/// or the length a .tar.gz ends with, which counts to 4 GiB.
fn unpacked_len(path: &Path) -> Result<u64> {
    let mut file = std::fs::File::open(path)?;
    if path.extension().is_some_and(|x| x == "zip") {
        let mut zip = zip::ZipArchive::new(file)?;
        return (0..zip.len())
            .map(|i| Ok(zip.by_index_raw(i)?.size()))
            .sum();
    }
    let mut end = [0; 4];
    file.seek(std::io::SeekFrom::End(-4))?;
    file.read_exact(&mut end)?;
    Ok(u32::from_le_bytes(end).into())
}
