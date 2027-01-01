use super::archive::{Host, Tree, update};
use super::system::{Waiting, waiting, waits_note};
use super::*;
use crate::testenv::{Env, bash, between, repo, repo_file, script_function};
use crate::update::Outcome;
use reims_restore::test_server::{Reply, Seen, Server};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const OLD: &str = "2026-12-14.9260837";
const NEW: &str = "2026-12-22.6f5b0c8";
const EXE: &str = std::env::consts::EXE_SUFFIX;

/// What the releases' pages hold: each release's files by its tag, newest first.
type Releases = Vec<(String, BTreeMap<String, Vec<u8>>)>;

/// A stand-in for GitHub's release pages, as they answered on 2026-12-22: `releases/latest`
/// redirects to the newest weekly's page, `releases.atom` lists the releases, and each file is at
/// `releases/download/<tag>/<name>`, by ranges.
struct Pages {
    server: Server,
    releases: Arc<Mutex<Releases>>,
}

impl Pages {
    fn new(releases: Releases) -> Pages {
        let releases = Arc::new(Mutex::new(releases));
        let held = releases.clone();
        let server = Server::start(move |path, seen| answer(&held.lock().unwrap(), path, seen));
        Pages { server, releases }
    }

    fn site(&self) -> Site {
        Site::at(&self.server.url("/o/r/releases"))
    }

    /// The files asked for so far, but the pages.
    fn downloads(&self) -> usize {
        let paths = self.server.paths();
        paths.iter().filter(|p| p.contains("linux-x86_64")).count()
    }
}

fn answer(releases: &Releases, path: &str, seen: &Seen) -> Reply {
    let not_found = || Reply::from((404, vec![], b"Not Found".to_vec()));
    let weekly = |t: &str| Kind::Weekly.version(t).is_some();
    if path == "/o/r/releases/latest" {
        let tag = releases.iter().find(|(t, _)| weekly(t));
        let to = tag.map_or("/o/r/releases".into(), |(t, _)| {
            format!("https://example.invalid/o/r/releases/tag/{t}")
        });
        return Reply::from((302, vec![("Location".into(), to)], vec![]));
    }
    if path == "/o/r/releases.atom" {
        return Reply::from((200, vec![], feed(releases).into_bytes()));
    }
    let file = path
        .strip_prefix("/o/r/releases/download/")
        .and_then(|p| p.split_once('/'))
        .and_then(|(tag, name)| {
            let (_, files) = releases.iter().find(|(t, _)| t == tag)?;
            files.get(name)
        });
    let Some(bytes) = file else {
        return not_found();
    };
    let from = seen.header("range").and_then(|r| {
        let from = r.strip_prefix("bytes=")?.strip_suffix('-')?;
        from.parse::<usize>().ok()
    });
    match from {
        Some(from) => {
            let range = format!("bytes {from}-{}/{}", bytes.len() - 1, bytes.len());
            let headers = vec![("Content-Range".into(), range)];
            Reply::from((206, headers, bytes[from..].to_vec()))
        }
        None => Reply::from((200, vec![], bytes.clone())),
    }
}

/// `releases.atom` as GitHub writes it, of its fields those a reader could take for another's.
fn feed(releases: &Releases) -> String {
    let entry = |tag: &str| {
        format!(
            "  <entry>\n    <id>tag:github.com,2008:Repository/1/{tag}</id>\n    \
             <updated>2026-12-22T08:41:22Z</updated>\n    <link rel=\"alternate\" \
             type=\"text/html\" href=\"https://github.com/o/r/releases/tag/{tag}\"/>\n    \
             <title>{tag}</title>\n  </entry>\n"
        )
    };
    let entries: String = releases.iter().map(|(t, _)| entry(t)).collect();
    format!("<feed>\n  <title>Release notes from r</title>\n{entries}</feed>\n")
}

/// A release's files for one platform, as [`packed`] gives them, of a tree that [`lay_out`] makes.
fn files_of(dir: &Path, version: &str, committed: &str) -> BTreeMap<String, Vec<u8>> {
    let name = format!("reims-vgpu-{version}-linux-x86_64");
    let _ = std::fs::remove_dir_all(dir.join(&name));
    lay_out(&dir.join(&name), version, committed);
    packed(dir, &name)
}

/// The archive of the tree `name` in `dir`, made by tar as the release workflow makes it, and
/// SHA256SUMS; the tree goes.
fn packed(dir: &Path, name: &str) -> BTreeMap<String, Vec<u8>> {
    let archive = dir.join(format!("{name}.tar.gz"));
    let tar = match std::env::var_os("SystemRoot") {
        Some(root) if cfg!(windows) => PathBuf::from(root).join(r"System32\tar.exe"),
        _ => "tar".into(),
    };
    let made = std::process::Command::new(tar)
        .env("COPYFILE_DISABLE", "1")
        .current_dir(dir)
        .arg("-czf")
        .arg(format!("{name}.tar.gz"))
        .arg(name)
        .status();
    assert!(made.unwrap().success());
    let bytes = std::fs::read(&archive).unwrap();
    let sum = sha256_of(&archive).unwrap();
    std::fs::remove_dir_all(dir.join(name)).unwrap();
    std::fs::remove_file(&archive).unwrap();
    let sums = format!("{sum}  {name}.tar.gz\n");
    BTreeMap::from([
        (format!("{name}.tar.gz"), bytes),
        ("SHA256SUMS".into(), sums.into_bytes()),
    ])
}

/// The program a person opens at the top of the Windows archive, as .github/release.sh names it.
fn opener() -> String {
    let release = repo_file(".github/release.sh");
    let line = between(&release, "\nOPENER=\"", "\"\n");
    line.trim_start_matches("\nOPENER=\"").to_owned()
}

/// An archive's tree of `version` at `root`, each file holding the version. [`OLD`]'s has nothing
/// to open at its top, as the first releases that update themselves had not.
fn lay_out(root: &Path, version: &str, committed: &str) {
    let put = |file: &str, text: &str| {
        let file = root.join(file);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    };
    for p in ["reims-ctl", "reims-util"] {
        put(&format!("bin/{p}{EXE}"), version);
    }
    put(&format!("qemu/bin/qemu-system-x86_64{EXE}"), version);
    put("qemu/share/qemu/bios.bin", version);
    put("guest/prebuilt/set.toml", version);
    if version != OLD {
        put(&opener(), version);
    }
    put(
        "VERSION",
        &format!(
            "reims-vgpu {version}\ncommit 0\ncommitted {committed}\nvendor/qemu 0 url\nplatform \
             linux-x86_64\n"
        ),
    );
}

/// An archive of [`OLD`] unpacked at `env`, with a file of the user's own in it, in a folder whose
/// name has a letter that most of Windows' code pages lack.
fn unpacked(env: &Env) -> Tree {
    let root = env.root.join("Łuk's reims");
    lay_out(&root, OLD, "2026-12-14T03:00:00Z");
    std::fs::write(root.join("notes.txt"), "mine").unwrap();
    tree_at(&root, OLD)
}

/// The install at `root` whose reims-ctl is of `version`.
fn tree_at(root: &Path, version: &str) -> Tree {
    Tree::of(&root.join("bin").join(format!("reims-ctl{EXE}")), version).unwrap()
}

/// The releases of a day: `NEW`, as both kinds, over `OLD`.
fn pages(env: &Env) -> Pages {
    let new = files_of(&env.root, NEW, "2026-12-22T03:00:00Z");
    Pages::new(vec![
        (NEW.into(), new.clone()),
        (format!("nightly-{NEW}"), new),
        (OLD.into(), BTreeMap::new()),
    ])
}

const PLENTY: Host = Host {
    free: &|_| Ok(1 << 40),
    runs: &|_, _| Ok(()),
};

/// Every file below `root` with what it holds, but the lock's.
fn holds(root: &Path) -> BTreeMap<String, String> {
    let mut all = BTreeMap::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(d).unwrap().flatten() {
            if e.file_type().unwrap().is_dir() {
                dirs.push(e.path());
            } else {
                let name = e.path().strip_prefix(root).unwrap().to_path_buf();
                let name = name.to_string_lossy().replace('\\', "/");
                if name != ".update.lock" && !name.contains(".old-") {
                    all.insert(name, std::fs::read_to_string(e.path()).unwrap());
                }
            }
        }
    }
    all
}

/// The newest weekly is the release `releases/latest` redirects to, and the newest nightly the
/// feed's of the latest day; each request says `reims-ctl` and nothing of the host, and none goes
/// to an API.
#[test]
fn the_newest_releases_are_read_from_the_pages() {
    let none = BTreeMap::new;
    let pages = Pages::new(vec![
        ("arm64-last-capable".into(), none()),
        ("nightly-manual".into(), none()),
        ("nightly-2026-12-22.6f5b0c8".into(), none()),
        (OLD.into(), none()),
        ("nightly-2026-12-17.85d71eb".into(), none()),
        ("2026-12-07.abc5591".into(), none()),
    ]);
    let site = pages.site();
    assert_eq!(site.newest(Kind::Weekly).unwrap(), OLD);
    assert_eq!(site.newest(Kind::Nightly).unwrap(), NEW);
    assert_eq!(
        pages.server.paths(),
        ["/o/r/releases/latest", "/o/r/releases.atom"]
    );
    for r in pages.server.requests() {
        assert_eq!(r.header("user-agent"), Some("reims-ctl"));
        let sent: Vec<_> = r.headers.iter().map(|(k, _)| k.as_str()).collect();
        let known = ["host", "user-agent", "accept", "accept-encoding"];
        assert!(sent.iter().all(|h| known.contains(h)), "{sent:?}");
    }
    pages.releases.lock().unwrap().clear();
    for kind in [Kind::Weekly, Kind::Nightly] {
        assert!(site.newest(kind).is_err());
    }
}

/// A version's day orders it, and another commit of the same day is neither older nor newer by
/// it; a build with no version is older than any release.
#[test]
fn a_version_s_day_tells_its_age() {
    assert_eq!(age(OLD, OLD), Age::Same);
    assert_eq!(age(OLD, NEW), Age::Older);
    assert_eq!(age(NEW, OLD), Age::Newer);
    assert_eq!(age("2026-12-22.0000000", NEW), Age::SameDay);
    assert_eq!(age("2027-01-01.0000000", NEW), Age::Newer);
    assert_eq!(age(OLD, "unversioned"), Age::Newer);
}

/// A host that is offline, a file that is not there and a host GitHub refuses each end in what to
/// do, at once.
#[test]
fn each_answer_that_is_none_says_what_to_do() {
    let said = |status: u16| {
        let server = Server::start(move |_, _| (status, vec![], vec![]));
        let site = Site::at(&server.url("/o/r/releases"));
        let to = Env::new(&format!("release-{status}"));
        let file = to.root.join("f");
        let e = site.fetch(NEW, "f", 10, &file, &mut |_| ()).unwrap_err();
        assert_eq!(server.paths().len(), 1, "{status} is asked once");
        format!("{e:#}")
    };
    assert!(said(404).contains("may still be going up"), "{}", said(404));
    assert!(said(429).contains("refusing requests"), "{}", said(429));
    assert!(said(403).contains("refusing requests"), "{}", said(403));
    assert!(said(502).contains("answered 502"), "{}", said(502));
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = closed.local_addr().unwrap().port();
    drop(closed);
    let site = Site::at(&format!("http://127.0.0.1:{port}/o/r/releases"));
    let e = format!("{:#}", site.newest(Kind::Weekly).unwrap_err());
    assert!(e.contains("is this computer online?"), "{e}");
}

/// A download whose connection breaks goes on where it was, whether in one run or the next, and
/// one that a server answers from its start again starts over, as does one that holds more than
/// the file; one that gets nothing ends.
#[test]
fn a_download_goes_on_where_it_stopped() {
    let env = Env::new("release-resume");
    let bytes: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let file = env.root.join("part");
    for ranges in [true, false] {
        let whole = bytes.clone();
        let asked = Arc::new(Mutex::new(0));
        let server = Server::start(move |_, seen| {
            let mut n = asked.lock().unwrap();
            *n += 1;
            let range = seen.header("range").and_then(|r| {
                let from = r.strip_prefix("bytes=")?.strip_suffix('-')?;
                from.parse::<usize>().ok()
            });
            let from = range.filter(|_| ranges).unwrap_or(0);
            let status = if from > 0 { 206 } else { 200 };
            let mut r = Reply::from((status, vec![], whole[from..].to_vec()));
            r.cut = (*n == 1).then_some(100_000);
            r
        });
        std::fs::write(&file, &bytes[..50_000]).unwrap();
        let site = Site::at(&server.url("/r"));
        site.fetch("t", "f", bytes.len() as u64, &file, &mut |_| ())
            .unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), bytes, "ranges {ranges}");
        let asked: Vec<_> = (server.requests().iter())
            .map(|r| r.header("range").map(str::to_owned))
            .collect();
        assert_eq!(asked[0].as_deref(), Some("bytes=50000-"));
        assert_eq!(asked.len(), 2);
    }
    std::fs::write(&file, [7u8; 20]).unwrap();
    let server = Server::start(|_, _| (200, vec![], vec![1; 10]));
    let site = Site::at(&server.url("/r"));
    site.fetch("t", "f", 10, &file, &mut |_| ()).unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), [1u8; 10]);
    let server = Server::start(|_, _| {
        let mut r = Reply::from((200, vec![], vec![0; 10]));
        r.cut = Some(0);
        r
    });
    let _ = std::fs::remove_file(&file);
    let site = Site::at(&server.url("/r"));
    assert!(site.fetch("t", "f", 10, &file, &mut |_| ()).is_err());
    assert_eq!(server.paths().len(), TRIES as usize);
}

/// An update asks for the archive by the name .github/release.sh gives it, on Windows too, and
/// reads the VERSION it writes: the lines are release.sh's own, run here. Both releases are of
/// this checkout's commit, so the update finds the new one no newer and stays, which it does only
/// where it reads all of VERSION's words in both.
#[test]
fn an_update_reads_what_release_sh_writes() {
    let release = repo_file(".github/release.sh");
    let package = script_function(&release, "package");
    for (platform, end) in [("linux-x86_64", ".tar.gz"), ("windows-x86_64", ".zip")] {
        let env = Env::new("release-sh");
        // The archive's name and its tree, but not packed.
        let pack = |version: &str| {
            let mut bash = bash();
            for v in crate::update::GIT_REPOSITORY_ENV {
                bash.env_remove(v);
            }
            let script = [
                "set -euo pipefail\nversion=$1 platform=$2\n",
                &script_function(&release, "unix"),
                "out=$(unix \"$OUT\")\n",
                between(&package, "  name=", "\n"),
                "\nroot=$out/$name\nmkdir -p \"$root\"\n",
                between(&package, "  {\n    echo \"reims-vgpu ", "\n  third_party "),
                "\n",
                between(&package, &format!("    f=$out/$name{end}"), "\n"),
                "\necho \"${f##*/}\"\n",
            ];
            let out = (bash.arg("-c").arg(script.concat()))
                .args(["pack", version, platform])
                .env("ROOT", repo())
                .env("OUT", &env.root)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            let archive = String::from_utf8(out.stdout).unwrap().trim().to_owned();
            let name = archive.strip_suffix(end).unwrap().to_owned();
            let root = env.root.join(&name);
            let written = std::fs::read(root.join("VERSION")).unwrap();
            lay_out(&root, version, "");
            std::fs::write(root.join("VERSION"), written).unwrap();
            (archive, name)
        };
        let tree = tree_at(&env.root.join(pack(OLD).1), OLD);
        assert_eq!(tree.platform, platform);
        let committed = tree.committed.as_deref().unwrap();
        assert!(
            committed.len() == 20 && committed.ends_with('Z'),
            "{committed}"
        );

        let (archive, name) = pack(NEW);
        let linux = platform.starts_with("linux");
        let files = if linux {
            packed(&env.root, &name)
        } else {
            // Of a zip, which not every host's tar makes, what an update asks for is enough.
            BTreeMap::from([(
                "SHA256SUMS".into(),
                format!("{:064}  {archive}\n", 0).into_bytes(),
            )])
        };
        let pages = Pages::new(vec![(NEW.into(), files)]);
        let updated = update(&tree, &pages.site(), None, &PLENTY);
        let asked = pages.server.paths();
        assert!(
            asked
                .last()
                .unwrap()
                .ends_with(&format!("/{NEW}/{archive}"))
        );
        assert_eq!(updated.ok(), linux.then_some(Outcome::Current));
    }
}

/// The check of an archive takes the Windows one only with the program to open at its top, one that
/// opens no console and finds the window's in bin, and no other platform's with it.
#[test]
fn the_program_to_open_is_at_the_top_of_the_windows_archive() {
    let release = repo_file(".github/release.sh");
    let script = [
        between(&release, "\nOPENER=", "\n# "),
        "\n",
        &script_function(&release, "opens"),
        "opens . \"$1\"\n",
    ]
    .concat();
    let env = Env::new("release-opener");
    let root = env.root.join("a folder");
    std::fs::create_dir_all(root.join("bin")).unwrap();
    let takes = |platform: &str| {
        let out = (bash().arg("-c").arg(&script).args(["opens", platform]))
            .current_dir(&root)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stderr).into_owned()
            + if out.status.success() { "" } else { "refused" }
    };
    assert_eq!(takes("linux-x86_64"), "");
    assert!(takes("windows-x86_64").contains("at its top"));
    // A program's file as far as its Subsystem: a console's, then a window's.
    let program = |subsystem: u8| {
        let mut b = vec![0; 256];
        b[60] = 128;
        b[128 + 92] = subsystem;
        std::fs::write(root.join(opener()), b).unwrap();
    };
    program(2);
    assert!(takes("windows-x86_64").contains("finds no bin"));
    std::fs::write(root.join("bin/reims-ctl-gui.exe"), "").unwrap();
    assert_eq!(takes("windows-x86_64"), "");
    program(3);
    assert!(takes("windows-x86_64").contains("a console"));
    assert!(takes("macos-arm64").contains("which is Windows'"));

    // Packing puts it there, on Windows alone.
    let package = script_function(&release, "package");
    assert!(package.contains("[[ $platform != windows-* ]] || opener \"$root\"\n"));
}

/// An update puts the new release in place of the old one, in the same directory: its programs,
/// its other files, one the old release lacks among them, and its QEMU beside the old one's, which goes as nothing runs it. What the
/// user put there stays, and nothing of the update's own is left. The next finds nothing newer.
#[test]
fn an_update_replaces_the_release_in_its_directory() {
    let env = Env::new("release-update");
    let tree = unpacked(&env);
    let pages = pages(&env);
    let updated = update(&tree, &pages.site(), None, &PLENTY).unwrap();
    assert_eq!(updated, Outcome::Updated);
    let mut want = BTreeMap::new();
    for f in ["reims-ctl", "reims-util"] {
        want.insert(format!("bin/{f}{EXE}"), NEW.to_owned());
    }
    let qemu = format!("qemu-{NEW}");
    want.insert(format!("{qemu}/bin/qemu-system-x86_64{EXE}"), NEW.into());
    want.insert(format!("{qemu}/share/qemu/bios.bin"), NEW.into());
    want.insert("guest/prebuilt/set.toml".into(), NEW.into());
    want.insert(opener(), NEW.into());
    want.insert("notes.txt".into(), "mine".into());
    let mut have = holds(&tree.root);
    let version = have.remove("VERSION").unwrap();
    assert!(version.starts_with(&format!("reims-vgpu {NEW}\n")));
    assert_eq!(have, want);
    assert!(!tree.root.join(".update").exists() && !tree.root.join("qemu").exists());

    let tree = tree_at(&tree.root, NEW);
    let asked = pages.downloads();
    let again = update(&tree, &pages.site(), None, &PLENTY).unwrap();
    assert_eq!(again, Outcome::Current);
    assert_eq!(pages.downloads(), asked);
}

/// A switch to the nightly releases holds for later updates, and one back to the weekly ones
/// leaves a nightly newer than the newest weekly where it is; so does a nightly made from an
/// earlier commit of the installed one's day, which only its archive tells.
#[test]
fn a_switch_holds_and_never_goes_back_to_an_older_build() {
    let env = Env::new("release-channel");
    let tree = unpacked(&env);
    assert_eq!(tree.follows().unwrap(), Kind::Weekly);
    let pages = pages(&env);
    pages.releases.lock().unwrap().remove(0);
    let site = pages.site();
    // OLD is the newest weekly, and installed.
    let weekly = update(&tree, &site, None, &PLENTY).unwrap();
    assert_eq!(weekly, Outcome::Current);
    let nightly = update(&tree, &site, Some(Kind::Nightly), &PLENTY).unwrap();
    assert_eq!(nightly, Outcome::Updated);
    let tree = tree_at(&tree.root, NEW);
    assert_eq!(tree.follows().unwrap(), Kind::Nightly);

    let earlier = "2026-12-22.0000000";
    let files = files_of(&env.root, earlier, "2026-12-22T01:00:00Z");
    let mut held = pages.releases.lock().unwrap();
    held.insert(0, (format!("nightly-{earlier}"), files));
    drop(held);
    let before = holds(&tree.root);
    let same_day = update(&tree, &site, None, &PLENTY).unwrap();
    assert_eq!((same_day, holds(&tree.root)), (Outcome::Current, before));

    let back = update(&tree, &site, Some(Kind::Weekly), &PLENTY).unwrap();
    assert_eq!(back, Outcome::Current);
    let tree = tree_at(&tree.root, NEW);
    assert_eq!(tree.follows().unwrap(), Kind::Weekly);
    let note = super::archive::older_note(Kind::Weekly, OLD, NEW);
    assert!(note.contains("which stays"), "{note}");
    // A nightly that is bad is left by the weekly's own archive.
    assert!(note.contains(&format!("/releases/tag/{OLD} ")), "{note}");
    let note = super::archive::older_note(Kind::Nightly, OLD, NEW);
    assert!(note.ends_with("release is out."), "{note}");

    std::fs::write(tree.root.join("update-channel"), "beta\n").unwrap();
    let e = update(&tree, &site, None, &PLENTY).unwrap_err();
    assert!(e.to_string().contains("--channel stable"), "{e}");
}

/// Whatever ends an update before its files go in leaves the install as it was: too little space,
/// said before anything is downloaded; a file that is not the one SHA256SUMS lists, which is
/// deleted; programs that don't run here; and a release with nothing for this platform.
#[test]
fn a_refused_update_changes_nothing() {
    let env = Env::new("release-refused");
    let tree = unpacked(&env);
    let pages = pages(&env);
    let site = pages.site();
    let before = holds(&tree.root);
    let refused = |host: &Host| {
        let e = format!("{:#}", update(&tree, &site, None, host).unwrap_err());
        let mut now = holds(&tree.root);
        now.retain(|name, _| !name.starts_with(".update/"));
        assert_eq!(now, before, "{e}");
        e
    };
    let full = Host {
        free: &|_| Ok(1 << 20),
        ..PLENTY
    };
    let e = refused(&full);
    assert!(e.contains("free some space"), "{e}");
    assert!(holds(&tree.root).keys().all(|f| !f.starts_with(".update/")));

    let broken = Host {
        runs: &|_, _| bail!("qemu-system-x86_64: libslirp.so.0: cannot open shared object file"),
        ..PLENTY
    };
    let e = refused(&broken);
    assert!(e.contains("libslirp.so.0") && e.contains(OLD), "{e}");
    assert!(!tree.root.join(".update").exists());

    let name = format!("reims-vgpu-{NEW}-linux-x86_64.tar.gz");
    pages.releases.lock().unwrap()[0].1.get_mut(&name).unwrap()[40] ^= 1;
    let e = refused(&PLENTY);
    assert!(e.contains("SHA-256"), "{e}");
    assert!(!tree.root.join(".update").join(&name).exists());

    let sums = b"0  other.tar.gz\n".to_vec();
    pages.releases.lock().unwrap()[0]
        .1
        .insert("SHA256SUMS".into(), sums);
    let e = refused(&PLENTY);
    assert!(e.contains("publishes none for this system"), "{e}");
}

/// An update stopped just before its last step left the new QEMU and files with the old
/// reims-ctl, which still runs its own QEMU, and the next update ends what that one began.
#[test]
fn an_update_stopped_before_its_last_step_is_done_again() {
    let env = Env::new("release-stopped");
    let tree = unpacked(&env);
    let pages = pages(&env);
    lay_out(&tree.root.join("half"), NEW, "2026-12-22T03:00:00Z");
    let half = tree.root.join("half");
    std::fs::rename(half.join("qemu"), tree.root.join(format!("qemu-{NEW}"))).unwrap();
    std::fs::rename(half.join("VERSION"), tree.root.join("VERSION")).unwrap();
    std::fs::remove_dir_all(half).unwrap();
    let old = tree_at(&tree.root, OLD);
    assert_eq!(old.committed, None);
    assert!(tree.root.join("qemu").join("bin").is_dir());
    let updated = update(&old, &pages.site(), None, &PLENTY).unwrap();
    assert_eq!(updated, Outcome::Updated);
    let ctl = tree.root.join("bin").join(format!("reims-ctl{EXE}"));
    assert_eq!(std::fs::read_to_string(ctl).unwrap(), NEW);
}

/// Two updates of one install don't run at once.
#[test]
fn a_second_update_at_once_is_refused() {
    let env = Env::new("release-lock");
    let tree = unpacked(&env);
    let held = std::fs::File::create(tree.root.join(".update.lock")).unwrap();
    held.try_lock().unwrap();
    let site = Site::at("http://127.0.0.1:9/none");
    let e = update(&tree, &site, None, &PLENTY).unwrap_err();
    assert!(e.to_string().contains("another update"), "{e}");
}

/// The QEMU that a VM runs stays through updates, and goes with the first one after it ended.
#[test]
fn a_qemu_that_runs_stays_until_it_ends() {
    let env = Env::new("release-running");
    let tree = unpacked(&env);
    let pages = pages(&env);
    let program = tree.root.join(format!("qemu/bin/qemu-system-x86_64{EXE}"));
    std::fs::remove_file(&program).unwrap();
    std::fs::copy(std::env::current_exe().unwrap(), &program).unwrap();
    // A child of another test can hold the copy open for writing until it execs (ETXTBSY).
    let start = std::time::Instant::now();
    let mut vm = loop {
        let spawned = std::process::Command::new(&program)
            .args(["--exact", "install::tests::idle_as_a_qemu"])
            .env("REIMS_CTL_TEST_IDLE", "1")
            .stdout(std::process::Stdio::null())
            .spawn();
        match spawned {
            Ok(c) => break c,
            Err(e) if start.elapsed() > Duration::from_secs(10) => panic!("{e}"),
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    let updated = update(&tree, &pages.site(), None, &PLENTY);
    let kept = program.is_file();
    let tree = tree_at(&tree.root, NEW);
    let again = std::time::Instant::now();
    let used = super::archive::remove_unused(&tree);
    let again = again.elapsed();
    let _ = vm.kill();
    let _ = vm.wait();
    assert_eq!(updated.unwrap(), Outcome::Updated);
    assert!(kept, "the QEMU a VM runs was removed");
    // It is told by its program that runs, with no wait for its folder.
    assert_eq!(used.unwrap(), 1);
    assert!(again < Duration::from_secs(5), "{again:?}");
    let current = update(&tree, &pages.site(), None, &PLENTY).unwrap();
    assert_eq!(current, Outcome::Current);
    assert!(!program.exists() && tree.root.join(format!("qemu-{NEW}")).is_dir());
}

/// A QEMU that nothing runs goes with the update though another program reads a file of it at the
/// time, as a virus scanner does with a program just run: Windows refuses to move the folder until
/// it is done.
#[cfg(windows)]
#[test]
fn a_qemu_another_program_reads_goes_too() {
    let env = Env::new("release-read");
    let old = unpacked(&env);
    let root = &old.root;
    std::fs::rename(root.join("qemu"), root.join(format!("qemu-{OLD}"))).unwrap();
    std::fs::create_dir(root.join(format!("qemu-{NEW}"))).unwrap();
    let program = root.join(format!("qemu-{OLD}/bin/qemu-system-x86_64{EXE}"));
    // Rust's open shares it for everything, a delete too.
    let read = std::fs::File::open(&program).unwrap();
    let done = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(3));
        drop(read);
    });
    let used = super::archive::remove_unused(&tree_at(root, NEW)).unwrap();
    done.join().unwrap();
    assert_eq!(used, 0);
    assert!(!root.join(format!("qemu-{OLD}")).exists());
}

/// The new programs are run before anything is replaced: a reims-ctl of another version, and a
/// QEMU that ends with an error, are each named with what they said.
#[cfg(unix)]
#[test]
fn the_new_programs_are_run_first() {
    use super::archive::runs;
    let env = Env::new("release-runs");
    let root = env.root.join("new");
    lay_out(&root, NEW, "2026-12-22T03:00:00Z");
    let put = |at: &str, script: &str| crate::testenv::program(&root.join(at), script);
    put(
        "bin/reims-ctl",
        "#!/bin/sh\necho 'reims-ctl 2026-12-22.6f5b0c8 (0)'\n",
    );
    put("qemu/bin/qemu-system-x86_64", "#!/bin/sh\necho QEMU\n");
    runs(&root, NEW).unwrap();
    let e = runs(&root, OLD).unwrap_err();
    assert!(e.to_string().contains("says it is"), "{e}");
    let script = "#!/bin/sh\necho 'libslirp.so.0: not found' >&2\nexit 127\n";
    put("qemu/bin/qemu-system-aarch64", script);
    let e = runs(&root, NEW).unwrap_err().to_string();
    assert!(e.starts_with("qemu-system-aarch64: "), "{e}");
    assert!(e.ends_with("libslirp.so.0: not found"), "{e}");
    let script = "#!/bin/sh\necho 'q: error while loading shared libraries: libslirp.so.0: gone' \
                  >&2\nexit 127\n";
    put("qemu/bin/qemu-system-aarch64", script);
    std::fs::write(root.join("THIRD-PARTY.txt"), "").unwrap();
    let e = runs(&root, NEW).unwrap_err().to_string();
    assert!(
        e.contains("a library this system doesn't have, libslirp.so.0."),
        "{e}"
    );
}

/// What an archive takes unpacked is read from it: a zip's from its list, a .tar.gz's from its end.
#[test]
fn an_archive_says_what_it_takes_unpacked() {
    let env = Env::new("release-unpacked");
    let zip = env.root.join("a.zip");
    let mut w = zip::ZipWriter::new(std::fs::File::create(&zip).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, n) in [("a", 1000), ("b/c", 234)] {
        w.start_file(name, stored).unwrap();
        w.write_all(&vec![7; n]).unwrap();
    }
    w.finish().unwrap();
    assert_eq!(unpacked_len(&zip).unwrap(), 1234);
    let gz = env.root.join("a.tar.gz");
    let mut e = flate2::write::GzEncoder::new(
        std::fs::File::create(&gz).unwrap(),
        flate2::Compression::fast(),
    );
    e.write_all(&vec![0; 700_000]).unwrap();
    e.finish().unwrap();
    assert_eq!(unpacked_len(&gz).unwrap(), 700_000);
}

/// A system's update is its own program's, as root, with the nightly's tag, whose address holds
/// it; and its `show` says which releases it follows.
#[cfg(unix)]
#[test]
fn a_system_is_updated_by_its_own_program() {
    let env = Env::new("release-system");
    let program = env.root.join("channel");
    let line = |kind, root| {
        let c = system::command(Path::new("/x/channel"), kind, NEW, root);
        let args = std::iter::once(c.get_program()).chain(c.get_args());
        args.map(|a| a.to_str().unwrap())
            .collect::<Vec<_>>()
            .join(" ")
    };
    assert_eq!(line(Kind::Weekly, false), "sudo /x/channel update stable");
    let nightly = "/x/channel update nightly nightly-2026-12-22.6f5b0c8";
    assert_eq!(line(Kind::Nightly, true), nightly);
    crate::testenv::program(&program, "#!/bin/sh\n[ $1 = show ] && echo nightly\n");
    assert_eq!(system::follows(&program).unwrap(), Kind::Nightly);
    crate::testenv::program(&program, "#!/bin/sh\necho 'no channel' >&2; exit 1\n");
    let e = system::follows(&program).unwrap_err().to_string();
    assert!(e.ends_with("no channel"), "{e}");
    // A release whose Reims OS jobs failed has no packages, and the update passes without them.
    let note = system::stays_note(Age::Newer, NEW, OLD);
    let says =
        "stays at 2026-12-14.9260837: pacman found no packages of the release 2026-12-22.6f5b0c8.";
    assert!(note.ends_with(says), "{note}");
    let note = system::stays_note(Age::Same, NEW, NEW);
    assert!(
        note.ends_with("reims-ctl stays at 2026-12-22.6f5b0c8."),
        "{note}"
    );
}

/// What pacman 7.1 refuses over a library of ours is told as which package waits for which, and
/// what else it says is not.
#[test]
fn a_package_that_waits_for_a_library_is_named() {
    let system = ":: installing libslirp (5.0.0-1) breaks dependency 'libslirp.so=0-64' required \
                  by reims-vgpu\n";
    let w = waiting(&format!("error: failed to prepare transaction\n{system}")).unwrap();
    let named = Waiting::System {
        package: "libslirp".into(),
        needs: "libslirp.so=0-64".into(),
    };
    assert_eq!(w, named);
    let note = waits_note(&w, Kind::Weekly, true);
    assert!(
        note.starts_with("nothing was changed. The system's new libslirp"),
        "{note}"
    );
    assert!(note.contains("--channel nightly"), "{note}");
    let note = waits_note(&w, Kind::Weekly, false);
    assert!(
        !note.contains("--channel") && note.contains("next weekly release"),
        "{note}"
    );

    let ours = Waiting::Ours {
        needs: "glibc>=2.44".into(),
    };
    for said in [
        ":: unable to satisfy dependency 'glibc>=2.44' required by reims-vgpu\n",
        "warning: cannot resolve \"glibc>=2.44\", a dependency of \"reims-vgpu\"\n",
    ] {
        assert_eq!(waiting(said).as_ref(), Some(&ours), "{said}");
    }
    let note = waits_note(&ours, Kind::Nightly, false);
    assert!(note.contains("needs glibc>=2.44"), "{note}");
    for other in [
        ":: installing libfoo (2-1) breaks dependency 'libfoo.so=1-64' required by firefox\n",
        "error: failed to synchronize all databases (unexpected error)\n",
    ] {
        assert_eq!(waiting(other), None, "{other}");
    }
}

/// Of two nightlies of one day the last published is the newest, though GitHub lists it second, as
/// it did on 2026-12-31 with these.
#[test]
fn newest_nightly_picks_latest_updated_entry() {
    let feed = r#"
<feed>
  <updated>2026-12-30T05:05:21Z</updated>
  <entry>
    <updated>2026-12-30T08:59:03Z</updated>
    <link href="https://github.com/steelbrain/reims-vgpu/releases/tag/nightly-2026-12-30.383581f"/>
  </entry>
  <entry>
    <updated>2026-12-31T09:06:51Z</updated>
    <link href="https://github.com/steelbrain/reims-vgpu/releases/tag/nightly-2026-12-30.2924cec"/>
  </entry>
  <entry>
    <updated>2026-12-29T08:52:39Z</updated>
    <link href="https://github.com/steelbrain/reims-vgpu/releases/tag/nightly-2026-12-29.18e7a27"/>
  </entry>
</feed>
"#;
    assert_eq!(newest_nightly(feed), Some("2026-12-30.2924cec"));
}

/// A day goes before a time: a release whose notes were edited after the newest came out is no
/// newer for it. And a nightly that a weekly's notes link to has no time from that weekly.
#[test]
fn an_older_nightly_does_not_come_back() {
    let entry = |updated: &str, tag: &str, notes: &str| {
        let link = format!("https://github.com/o/r/releases/tag/{tag}");
        format!("<entry><updated>{updated}</updated><link href=\"{link}\"/>{notes}</entry>")
    };
    let older = entry("2027-01-02T10:00:00Z", "nightly-2026-12-30.383581f", "");
    let newest = entry("2026-12-31T09:06:51Z", "nightly-2026-12-31.2924cec", "");
    assert_eq!(
        newest_nightly(&(older + &newest)),
        Some("2026-12-31.2924cec")
    );

    let notes = "&quot;https://github.com/o/r/releases/tag/nightly-2026-12-31.383581f&quot;";
    let weekly = entry("2026-12-31T10:00:00Z", "2026-12-31.2924cec", notes);
    assert_eq!(
        newest_nightly(&(weekly + &newest)),
        Some("2026-12-31.2924cec")
    );
}

#[test]
fn newest_nightly_falls_back_without_entry_tags() {
    let feed = r#"<link href="https://github.com/steelbrain/reims-vgpu/releases/tag/nightly-2026-12-30.2924cec"/>"#;
    assert_eq!(newest_nightly(feed), Some("2026-12-30.2924cec"));
}
