//! Tests of scripts/get.sh, the one line that downloads a release and opens it: run by the host's
//! `sh`, in a home of its own, against a release made here. Stand-ins answer what it asks of the
//! network and the system (`curl`, `uname`, `getconf`, `sysctl`, `xattr`, `open`), so each case is
//! the same on every host.

use crate::testenv::{Env, program, repo};
use std::path::{Path, PathBuf};
use std::process::Command;

const VERSION: &str = "2026-12-29.0123abc";

/// The home's folder, whose name a shell takes for more than one word unless it is quoted.
const HOME: &str = "home of O'Hara";

/// A home, and a release of `platform` to be had with the stand-in `curl`, which serves the files
/// of `served`.
struct Release {
    env: Env,
    platform: &'static str,
}

impl Release {
    /// One whose programs need glibc 2.39, on a computer that `uname -s` calls `system`.
    fn new(tag: &str, system: &str, platform: &'static str) -> Release {
        let release = Release {
            env: Env::new(tag),
            platform,
        };
        let root = &release.env.root;
        let name = release.name();
        let bin = root.join(&name).join("bin");
        for dir in [
            &bin,
            &root.join("served"),
            &root.join(HOME),
            &root.join("stand-ins"),
        ] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(root.join(&name).join("VERSION"), VERSION).unwrap();
        let needs = "- glibc 2.39 or later\n";
        std::fs::write(root.join(&name).join("THIRD-PARTY.txt"), needs).unwrap();
        // Each says that it ran.
        for p in ["reims-ctl", "reims-ctl-gui"] {
            let script = format!(
                "#!/bin/sh\necho \"{p} $*\" >>{}\n",
                crate::testenv::sh(&release.ran_file())
            );
            program(&bin.join(p), &script);
        }
        let packed = format!("{name}.tar.gz");
        release.sh(&format!(
            "tar -czf 'served/{packed}' '{name}' && cd served && \
             {{ sha256sum '{packed}' 2>/dev/null || shasum -a 256 '{packed}'; }} >SHA256SUMS"
        ));
        // The last word is the address. It writes the file of its last name where `-o` says, or
        // names the newest release, which GitHub's `latest` leads to.
        release.answers(
            "curl",
            &format!(
                "to=/dev/stdout\nwhile [ $# -gt 1 ]; do\n  [ \"$1\" != -o ] || to=$2\n  shift\ndone\n\
                 case $1 in\n  */latest) printf '%s' 'https://host.test/releases/tag/{VERSION}' ;;\n  \
                 *) cat {}/served/\"${{1##*/}}\" >\"$to\" ;;\nesac",
                crate::testenv::sh(root)
            ),
        );
        release.answers(
            "uname",
            &format!("[ \"$1\" = -s ] && echo {system} || echo x86_64"),
        );
        release.answers("sysctl", "echo 1");
        release.answers("getconf", "exit 1");
        release.answers("xattr", ":");
        release.answers("open", "exit 1");
        release
    }

    fn name(&self) -> String {
        format!("reims-vgpu-{VERSION}-{}", self.platform)
    }

    /// Has the script find `body` as the program `name`.
    fn answers(&self, name: &str, body: &str) {
        let at = self.env.root.join("stand-ins").join(name);
        let _ = std::fs::remove_file(&at);
        program(&at, &format!("#!/bin/sh\n{body}\n"));
    }

    fn sh(&self, script: &str) {
        let mut sh = Command::new("/bin/sh");
        let done = sh
            .args(["-ec", script])
            .current_dir(&self.env.root)
            .status();
        assert!(done.unwrap().success(), "{script}");
    }

    fn home(&self) -> PathBuf {
        self.env.root.join(HOME)
    }

    /// The folder it goes in.
    fn folder(&self) -> PathBuf {
        self.home().join("reims-ctl")
    }

    fn ran_file(&self) -> PathBuf {
        self.env.root.join("ran")
    }

    /// The release's programs that ran, one a line.
    fn ran(&self) -> String {
        std::fs::read_to_string(self.ran_file()).unwrap_or_default()
    }

    /// Runs the script: whether it succeeded, and what it said.
    fn get(&self) -> (bool, String) {
        self.get_with(&[])
    }

    /// [`Release::get`], with `args`.
    fn get_with(&self, args: &[&str]) -> (bool, String) {
        let path = format!(
            "{}:/usr/bin:/bin:/usr/sbin:/sbin",
            self.env.root.join("stand-ins").display()
        );
        let out = Command::new("/bin/sh")
            .arg(repo().join("scripts/get.sh"))
            .args(args)
            .env_clear()
            .env("PATH", path)
            .env("HOME", self.home())
            .env("TMPDIR", &self.env.root)
            .env("REIMS_CTL_RELEASES", "https://host.test/releases")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let said = [out.stdout, out.stderr].concat();
        (out.status.success(), String::from_utf8(said).unwrap())
    }

    /// What is in the home, which is nothing where the script kept nothing.
    fn kept(&self) -> Vec<PathBuf> {
        let list = std::fs::read_dir(self.home()).unwrap();
        list.map(|e| e.unwrap().path()).collect()
    }
}

/// The newest nightly is the last published of the latest day, as reims-ctl's own update takes it,
/// wherever GitHub's feed lists it, and whatever an older release's notes were edited to since.
#[test]
fn the_last_published_nightly_of_the_latest_day_is_taken() {
    let release = Release::new("get-nightly", "Linux", "linux-x86_64");
    let entry = |updated: &str, tag: &str| {
        format!(
            "  <entry>\n    <updated>{updated}</updated>\n    <link type=\"text/html\" \
             href=\"https://host.test/releases/tag/{tag}\"/>\n    <title>{tag}</title>\n    \
             <content>https://host.test/releases/tag/nightly-2026-12-31.fffffff</content>\n  \
             </entry>\n"
        )
    };
    let feed = [
        entry("2026-12-29T08:59:03Z", "nightly-2026-12-29.383581f"),
        entry("2026-12-30T09:06:51Z", &format!("nightly-{VERSION}")),
        entry("2026-12-30T10:00:00Z", "2026-12-29.fedcba9"),
        entry("2026-12-31T10:00:00Z", "nightly-2026-12-28.18e7a27"),
    ];
    let feed = format!(
        "<feed>\n  <updated>2026-12-31T05:05:21Z</updated>\n{}</feed>\n",
        feed.concat()
    );
    std::fs::write(release.env.root.join("served/releases.atom"), feed).unwrap();
    let (done, said) = release.get_with(&["--channel", "nightly"]);
    assert!(done, "{said}");
    let took = format!("Downloading reims-ctl {VERSION}, the newest nightly release");
    assert!(said.contains(&took), "{said}");
}

/// On a system as new as the release needs it is kept, and reims-ctl's own check runs; on an older
/// one nothing is kept, though reims-ctl itself would run there, and both versions are said.
#[test]
fn a_release_is_refused_on_a_system_older_than_it_takes() {
    let release = Release::new("get-older", "Linux", "linux-x86_64");
    release.answers("getconf", "echo glibc 2.36");
    let (done, said) = release.get();
    assert!(!done, "{said}");
    let versions = "it needs glibc 2.39 or later, and this system has 2.36";
    assert!(said.contains(versions), "{said}");
    assert_eq!(release.kept(), Vec::<PathBuf>::new());

    release.answers("getconf", "echo glibc 2.41");
    let (done, said) = release.get();
    assert!(done, "{said}");
    assert!(release.folder().join("bin/reims-ctl").is_file(), "{said}");
    assert!(release.ran().contains("reims-ctl doctor\n"), "{said}");
}

/// Where macOS marks the unpacked programs, it asks about each before it runs, which stops the
/// script until someone answers: none is run, the release is put in its folder all the same, and
/// the person is told what macOS will ask and where to allow it.
#[test]
fn a_release_that_macos_will_ask_about_runs_nothing_and_says_so() {
    let release = Release::new("get-marked", "Darwin", "macos-arm64");
    release.answers("xattr", "echo \"$2/reims-ctl: com.apple.quarantine\"");
    let (done, said) = release.get();
    assert!(done, "{said}");
    assert!(release.folder().join("bin/reims-ctl").is_file(), "{said}");
    assert!(!release.ran().contains("reims-ctl "), "{}", release.ran());
    for part in [
        "macOS will say that Apple could not verify reims-ctl",
        "Open Anyway",
    ] {
        assert!(said.contains(part), "{said}");
    }
}

/// `path` between apostrophes, as the app names the program it starts (app_entry.rs).
fn word(path: &Path) -> String {
    format!("'{}'", path.to_str().unwrap().replace('\'', r"'\''"))
}

/// On a Mac the window opens as the app that reims-ctl put among the person's, whose name and icon
/// the Dock then has; and as the program where the app is another install's.
#[test]
fn a_mac_opens_the_app_and_not_the_program() {
    let opened = |tag: &str, theirs: &dyn Fn(&Release) -> PathBuf| {
        let release = Release::new(tag, "Darwin", "macos-arm64");
        let app = release.home().join("Applications/reims-ctl.app");
        let starts = app.join("Contents/MacOS/reims-ctl");
        std::fs::create_dir_all(starts.parent().unwrap()).unwrap();
        let gui = theirs(&release).join("bin/reims-ctl-gui");
        std::fs::write(&starts, format!("exec {} \"$@\"\n", word(&gui))).unwrap();
        let ran = release.ran_file();
        release.answers(
            "open",
            &format!("echo \"open $*\" >>{}", crate::testenv::sh(&ran)),
        );
        let (done, said) = release.get();
        assert!(done, "{said}");
        let run = format!("run {};", word(&release.folder().join("bin/reims-ctl")));
        assert!(said.contains(&run), "{said}");
        let app = format!("open {}\n", app.display());
        // The program is started beside the script, which may end first.
        let program = "reims-ctl-gui \n";
        for _ in 0..500 {
            if release.ran().contains(&app) || release.ran().contains(program) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let ran = release.ran();
        [ran.contains(&app), ran.contains(program)]
    };
    assert_eq!(opened("get-app", &Release::folder), [true, false]);
    let elsewhere = |_: &Release| Path::new("/opt/another").to_path_buf();
    assert_eq!(opened("get-app-of-another", &elsewhere), [false, true]);
}
