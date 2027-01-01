//! Tests that set reims-ctl's environment (its directories, the QEMU and reims-util it runs)
//! hold an [`Env`] while they run: the environment is the process's, shared by the tests that
//! run at once.
//!
//! A test's own temporary directory, `reims-ctl-<tag>-<pid>`, an [`Env`]'s or [`SocketDir`]'s or
//! one it names itself, has a tag no other test's has: the tests are threads of one process, and
//! each removes its directory as it starts or ends (`no_two_tests_name_one_temporary_directory`).

use std::cell::RefCell;
use std::ffi::{OsStr, OsString};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde_json::{Value, json};

use crate::os::{UnixListener, UnixStream};

static LOCK: Mutex<()> = Mutex::new(());

const VARS: [&str; 11] = [
    "PATH",
    "REIMS_CTL_CONFIG_DIR",
    "REIMS_CTL_DATA_DIR",
    "REIMS_CTL_QEMU",
    "REIMS_CTL_UTIL",
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DESKTOP_DIR",
    "XDG_DOWNLOAD_DIR",
];

/// A temporary directory holding reims-ctl's config, data and cache directories, `config`,
/// `data` and `cache`, named in the environment until it drops, with no QEMU or reims-util
/// named.
pub struct Env {
    pub root: PathBuf,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: MutexGuard<'static, ()>,
}

impl Env {
    pub fn new(tag: &str) -> Env {
        let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!("reims-ctl-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let saved = VARS.iter().map(|v| (*v, std::env::var_os(v))).collect();
        let env = Env {
            root,
            saved,
            _lock: lock,
        };
        env.set("REIMS_CTL_CONFIG_DIR", env.root.join("config"));
        env.set("REIMS_CTL_DATA_DIR", env.root.join("data"));
        env.set("XDG_CACHE_HOME", env.root.join("cache"));
        // SAFETY: the tests that set the environment hold LOCK.
        unsafe {
            std::env::remove_var("REIMS_CTL_QEMU");
            std::env::remove_var("REIMS_CTL_UTIL");
        }
        env
    }

    /// Sets `var`, one of those the Env puts back, until it drops.
    pub fn set(&self, var: &str, value: impl AsRef<OsStr>) {
        assert!(VARS.contains(&var), "{var} is not put back");
        // SAFETY: the tests that set the environment hold LOCK.
        unsafe { std::env::set_var(var, value) };
    }
}

/// The tests that take `$test`'s steps between them, each refused in its turn, or the operation cut
/// off at it: in processes of their own under nextest, as one alone takes a minute. With the name
/// of a step that `fails`, more of them cut it off as it undoes itself after that one.
macro_rules! share_turns {
    ($test:ident $(, $fails:literal)?) => {
        crate::testenv::share_turns!($test:
            first false None, 0, second false None, 1, third false None, 2, fourth false None, 3,
            cut_first true None, 0, cut_second true None, 1, cut_third true None, 2,
            cut_fourth true None, 3 $(,
            undo_first true Some($fails), 0, undo_second true Some($fails), 1,
            undo_third true Some($fails), 2, undo_fourth true Some($fails), 3)?);
    };
    ($test:ident: $($name:ident $cut:literal $fails:expr, $nth:literal),*) => {
        mod $test {
            $(#[test]
            fn $name() {
                let turns = reims_restore::sys::steps::Turns {
                    cut: $cut,
                    fails: $fails,
                    nth: $nth,
                    of: 4,
                };
                super::$test(turns);
            })*
        }
    };
}
pub(crate) use share_turns;

/// The programs on PATH that reims-ctl asks of the host's hardware, but for `vulkaninfo`, whose
/// name a test gives a report (logs.rs): of its GPUs and displays, `nvidia-smi` through NVIDIA's
/// driver, `nmcli` and `iw` of its Wi-Fi, `bluetoothctl` and `busctl` of its Bluetooth, and
/// `journalctl` and `systemctl` of the services that share the two.
#[cfg(unix)]
const HOST_TOOLS: [&str; 10] = [
    "nvidia-smi",
    "lspci",
    "system_profiler",
    "nmcli",
    "iw",
    "bluetoothctl",
    "busctl",
    "journalctl",
    "dmesg",
    "systemctl",
];

/// Puts stand-ins for [`HOST_TOOLS`] before the host's own on PATH, until `env` drops, so that a
/// test asks nothing of the hardware it runs on. Each writes its [`stand_in_line`].
#[cfg(unix)]
pub fn no_host_tools(env: &Env) {
    let dir = env.root.join("stand-ins");
    std::fs::create_dir_all(&dir).unwrap();
    for tool in HOST_TOOLS {
        let script = format!("#!/bin/sh\necho '{}'\n", stand_in_line(tool));
        program(&dir.join(tool), &script);
    }
    let old = std::env::var_os("PATH").unwrap_or_default();
    let dirs = std::iter::once(dir).chain(std::env::split_paths(&old));
    env.set("PATH", std::env::join_paths(dirs).unwrap());
}

/// The folder a test on Windows gives a report in the Windows folder's place, where it does
/// ([`no_host_tools`]).
#[cfg(windows)]
static WINDOWS: Mutex<Option<PathBuf>> = Mutex::new(None);

/// [`WINDOWS`].
#[cfg(windows)]
pub fn windows_folder() -> Option<PathBuf> {
    WINDOWS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Has a report find no PowerShell, until `env` drops, so that a test asks nothing of the Windows it
/// runs on: a report asks it six times, and each ask waits 30 s where WMI gives no answer.
#[cfg(windows)]
pub fn no_host_tools(env: &Env) {
    let folder = env.root.join("no-windows");
    *WINDOWS.lock().unwrap_or_else(|e| e.into_inner()) = Some(folder);
}

thread_local! {
    /// The folder that holds the Bluetooth sharing and AirDrop services of the test on this thread,
    /// and its Bluetooth adapters, where it has made up a host's ([`wifi_alone`]).
    static SERVICES: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// Where the services and the adapters are that reims-ctl takes for the host's
/// ([`crate::bluetooth_sharing::Files::host`]), and its bridge ([`crate::bridge`]): the host's own, but in a test that made some up.
pub fn services_root() -> PathBuf {
    SERVICES.with_borrow(|root| root.clone().unwrap_or_else(|| "/".into()))
}

/// A host, until `env` drops, with none of the services and nothing of the bridge that reims-ctl
/// sets up, nor a network interface: the real one's are not looked at.
pub fn made_up_host(env: &Env) {
    SERVICES.set(Some(env.root.join("host")));
}

/// As [`made_up_host`], a host that systemd runs.
#[cfg(unix)]
pub fn systemd_host(env: &Env) {
    made_up_host(env);
    std::fs::create_dir_all(env.root.join("host/run/systemd/system")).unwrap();
}

/// As [`made_up_host`], a host that is set up for Bridge ([`crate::bridge`]).
pub fn bridging_host(env: &Env) {
    made_up_host(env);
    let host = env.root.join("host");
    let at = |path: &str| host.join(path.trim_start_matches('/'));
    for folder in ["br0/bridge", "br0/brif/enp1s0", "enp1s0/device"] {
        std::fs::create_dir_all(at("/sys/class/net").join(folder)).unwrap();
    }
    let list = at(crate::bridge::LIST);
    std::fs::create_dir_all(list.parent().unwrap()).unwrap();
    std::fs::write(list, "allow br0\n").unwrap();
    let helper = at(crate::bridge::HELPER);
    std::fs::create_dir_all(helper.parent().unwrap()).unwrap();
    #[cfg(unix)]
    program(&helper, "#!/bin/sh\n");
    #[cfg(windows)]
    std::fs::write(helper, "").unwrap();
}

/// A host, until `env` drops, whose NetworkManager gives a VM Wi-Fi, whose Wi-Fi card can carry
/// AirDrop's link, and which has no Bluetooth adapter and neither sharing service. The real host's
/// hardware, services and systemd are asked nothing ([`no_host_tools`]), and its services' files and
/// sockets are not looked at.
#[cfg(unix)]
pub fn wifi_alone(env: &Env) {
    no_host_tools(env);
    systemd_host(env);
    for tool in ["systemd-run", "loginctl"] {
        program(
            &env.root.join("stand-ins").join(tool),
            "#!/bin/sh\nexit 1\n",
        );
    }
    program(
        &env.root.join("stand-ins/nmcli"),
        "#!/bin/sh\ncase \"$*\" in\n\
         *RUNNING*) echo running;;\n\
         *TYPE,STATE*) echo wifi:disconnected;;\n\
         *PERMISSION*) echo org.freedesktop.NetworkManager.network-control:yes;;\n\
         *) exit 4;; esac\n",
    );
    let qemu = env.root.join("qemu/qemu-system-x86_64");
    std::fs::create_dir_all(qemu.parent().unwrap()).unwrap();
    program(
        &qemu,
        "#!/bin/sh\ncase \"$*\" in\n\
         *reims-wlan*) printf '  %s=<str>\\n' awdl wired;;\n\
         *) echo '  address=<str>';; esac\n",
    );
    program(
        &qemu.with_file_name(crate::airdrop::NAME),
        "#!/bin/sh\necho \"This computer's Wi-Fi card can carry AirDrop.\"\n\
         echo \"This computer's Wi-Fi can carry AirPlay for a VM that starts now.\"\n",
    );
    env.set("REIMS_CTL_QEMU", &qemu);
}

/// What the stand-in for `tool` writes ([`no_host_tools`]): a line a report keeps of `lspci`'s, as
/// it names a display.
#[cfg(unix)]
pub fn stand_in_line(tool: &str) -> String {
    format!("the display of a stand-in for {tool}")
}

impl Drop for Env {
    fn drop(&mut self) {
        SERVICES.set(None);
        #[cfg(windows)]
        {
            *WINDOWS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        for (var, old) in &self.saved {
            // SAFETY: as in set.
            unsafe {
                match old {
                    Some(v) => std::env::set_var(var, v),
                    None => std::env::remove_var(var),
                }
            }
        }
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Whether `dir`'s file system keeps a file's permissions, as FAT's does not, whose files all have
/// what its mount gives (`.github/fat-disk.sh`).
#[cfg(unix)]
pub fn keeps_modes(dir: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    let tried = dir.join("mode.try");
    std::fs::write(&tried, "").unwrap();
    let mut kept = [0o600, 0o640].into_iter().map(|mode| {
        let _ = std::fs::set_permissions(&tried, std::fs::Permissions::from_mode(mode));
        std::fs::metadata(&tried).unwrap().permissions().mode() & 0o777 == mode
    });
    let kept = kept.all(|k| k);
    std::fs::remove_file(&tried).unwrap();
    kept
}

/// Makes `at` a link to `to`, and whether its file system takes one, as FAT and exFAT do not, which
/// CI runs the tests of a VM's own files on too (`.github/fat-disk.sh`): a test goes on there without
/// what the link is for.
#[cfg(unix)]
#[must_use]
pub fn links(to: impl AsRef<Path>, at: &Path) -> bool {
    match std::os::unix::fs::symlink(to, at) {
        Ok(()) => true,
        Err(e) if e.raw_os_error() == Some(libc::EPERM) => false,
        Err(e) => panic!("link {}: {e}", at.display()),
    }
}

/// A new, empty directory for a test's Unix sockets, `reims-qmp-<tag>-<pid>`, where a socket's
/// path fits in `sun_path`: in `/tmp` on Linux and macOS, whose `$TMPDIR` can be too long for one,
/// as a CI job's can, and in the temporary directory on Windows, as `paths::short_runtime_dir`
/// is. It is never an [`Env`]'s directory, which a test may give the same tag. It is removed when
/// it drops.
pub struct SocketDir(pub PathBuf);

impl SocketDir {
    pub fn new(tag: &str) -> SocketDir {
        let name = format!("reims-qmp-{tag}-{}", std::process::id());
        #[cfg(unix)]
        let d = Path::new("/tmp").join(name);
        #[cfg(windows)]
        let d = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        SocketDir(d)
    }
}

impl Drop for SocketDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Leaves a socket at `sock` that nothing listens on any more, which refuses each client. A
/// program that another test starts holds a copy of the listener from its fork to its exec, so the
/// listener may outlive its close here for some milliseconds, in which a client is taken and then
/// cut off: this returns once a client is refused, when no copy is left.
#[cfg(unix)]
pub fn unattended_socket(sock: &Path) {
    drop(UnixListener::bind(sock).unwrap());
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let said = match UnixStream::connect(sock) {
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => return,
            Err(e) => e.to_string(),
            Ok(_) => "a client is taken".to_string(),
        };
        assert!(
            std::time::Instant::now() < deadline,
            "{}: {said}, 30 s after its listener closed",
            sock.display()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A listener at `sock`, whose directory is made where it is not there. A VM's socket goes into the
/// runtime directory on Windows (`Vm::qmp_socket_made`), which a start makes, and which a computer
/// that never started a VM lacks: a bind says WSAENETDOWN there.
fn listen(sock: &Path) -> UnixListener {
    std::fs::create_dir_all(sock.parent().unwrap()).unwrap();
    UnixListener::bind(sock).unwrap()
}

/// A QMP server at `sock` that greets, replies to each command but qmp_capabilities with the whole
/// reply `reply` gives for it, its `return` or QMP's `error`, and records those commands' names.
/// Each client is served on a thread of its own, where QEMU serves one at a time (qmp.rs,
/// [`one_client_qmp`]), so a client whose close the fake has not read yet holds up none after it;
/// a line that is not JSON, or a client whose socket can't be cloned, ends that client alone, and
/// a failed accept the next accept, never the fake. A command is recorded before its reply is
/// sent, so a client's commands come before those of each client it connects after it has its
/// replies.
pub fn fake_qmp(
    sock: &Path,
    reply: impl Fn(&Value) -> Value + Send + 'static,
) -> Arc<Mutex<Vec<String>>> {
    let listener = listen(sock);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    let reply = Arc::new(Mutex::new(reply));
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(conn) = conn else {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            };
            let (record, reply) = (record.clone(), reply.clone());
            std::thread::spawn(move || {
                serve_qmp(conn, |asked| {
                    let command = asked["execute"].as_str().unwrap_or_default();
                    record.lock().unwrap().push(command.to_string());
                    (*reply.lock().unwrap_or_else(|e| e.into_inner()))(asked)
                })
            });
        }
    });
    seen
}

/// A QMP server at `sock` as QEMU serves one: a client at a time, greeted and each of its
/// commands answered, and the next accepted only once that one has left (qmp.rs).
pub fn one_client_qmp(sock: &Path) {
    let listener = listen(sock);
    std::thread::spawn(move || {
        for conn in listener.incoming().map_while(Result::ok) {
            serve_qmp(conn, |_| json!({ "return": {} }));
        }
    });
}

/// Serves one client of a fake QMP server: greets it, then replies to each command it sends,
/// qmp_capabilities with an empty `return` and every other with what `reply` gives for it, until
/// it leaves or sends a line that is not JSON.
fn serve_qmp(mut conn: UnixStream, reply: impl Fn(&Value) -> Value) {
    let _ = conn.write_all(b"{\"QMP\": {}}\n");
    let Ok(read) = conn.try_clone() else {
        return;
    };
    for line in BufReader::new(read).lines().map_while(Result::ok) {
        let Ok(asked) = serde_json::from_str::<Value>(&line) else {
            return;
        };
        let reply = if asked["execute"] == "qmp_capabilities" {
            json!({ "return": {} })
        } else {
            reply(&asked)
        };
        let mut bytes = serde_json::to_vec(&reply).unwrap_or_default();
        bytes.push(b'\n');
        let _ = conn.write_all(&bytes);
    }
}

/// `p` as the inside of a TOML string: Windows' `\` escaped.
pub fn toml_path(p: &Path) -> String {
    p.display().to_string().replace('\\', "\\\\")
}

/// A qemu-img for the tests that run one: `REIMS_CTL_TEST_QEMU_IMG`, else one on the PATH, else
/// the one of the reims-ctl installed here; and the environment set so that the code under test
/// runs it (`install::qemu_img`). A host without one fails `test`, since a run that left it out
/// would read as green. `REIMS_CTL_TEST_QEMU_IMG=none` leaves these tests out on purpose: they
/// get None.
pub fn qemu_img_for(env: &Env, test: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        "qemu-img.exe"
    } else {
        "qemu-img"
    };
    let on_path = || {
        std::env::var_os("PATH").and_then(|p| {
            std::env::split_paths(&p)
                .map(|d| d.join(exe))
                .find(|p| p.is_file())
        })
    };
    let installed = || {
        Some(
            crate::paths::home()
                .join(".local/share/reims-ctl/qemu/current/bin")
                .join(exe),
        )
        .filter(|p| p.is_file())
    };
    let named = std::env::var_os("REIMS_CTL_TEST_QEMU_IMG");
    let img = qemu_img_among(named, || on_path().or_else(installed), test)?;
    let qemu = if cfg!(windows) {
        "qemu-system-x86_64.exe"
    } else {
        "qemu-system-x86_64"
    };
    env.set("REIMS_CTL_QEMU", img.with_file_name(qemu));
    Some(img)
}

/// The qemu-img `named` for the tests, else the one `here` finds; None where `named` is `none`.
fn qemu_img_among(
    named: Option<OsString>,
    here: impl FnOnce() -> Option<PathBuf>,
    test: &str,
) -> Option<PathBuf> {
    if named.as_deref() == Some(OsStr::new("none")) {
        eprintln!("{test}: skipped, as REIMS_CTL_TEST_QEMU_IMG=none asks");
        return None;
    }
    let found = named.map(PathBuf::from).or_else(here);
    Some(found.unwrap_or_else(|| {
        panic!(
            "{test} needs a qemu-img, and there is none here: install QEMU's, or name one in \
             REIMS_CTL_TEST_QEMU_IMG (none leaves out the tests that need one)"
        )
    }))
}

/// Runs the qemu-img at `img` with `args`, failing the test where it fails.
pub fn run_qemu_img(img: &Path, args: &[&OsStr]) {
    let mut cmd = std::process::Command::new(img);
    let out = cmd.args(args).output().unwrap();
    assert!(
        out.status.success(),
        "qemu-img {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The checkout the tests are built from.
pub fn repo() -> PathBuf {
    let dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
    Path::new(&dir).join("../..")
}

/// What the file at `path` in the checkout holds.
pub fn repo_file(path: &str) -> String {
    let file = repo().join(path);
    std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
}

/// `text` from its first `start` to the first `end` after it, `end` left out.
pub fn between<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    let from = text.find(start).unwrap_or_else(|| panic!("no {start}"));
    let len = (text[from..].find(end)).unwrap_or_else(|| panic!("no {end} after {start}"));
    &text[from..from + len]
}

/// The shell function `name` of `script`, as the script defines it.
pub fn script_function(script: &str, name: &str) -> String {
    let start = script.find(&format!("\n{name}() {{")).expect(name) + 1;
    let len = script[start..].find("\n}\n").expect(name) + 3;
    script[start..start + len].to_string()
}

/// The folder for the directory of a test that clones a repository in it: the temporary one, or on
/// Windows the nearest above it with no apostrophe in its path, as git clones from no folder there
/// whose path has one. reims-ctl and its installers clone from an address on the web alone.
pub fn git_dir() -> PathBuf {
    let temp = std::env::temp_dir();
    let plain = |d: &&Path| !cfg!(windows) || !d.to_string_lossy().contains('\'');
    temp.ancestors().find(plain).unwrap().to_path_buf()
}

/// `path` as a word of a shell's script, whatever letters it has: a person's home, and GitHub's
/// runs of these tests (.github/odd-host.sh), have a space and an apostrophe in it.
pub fn sh(path: &Path) -> String {
    let path = path.to_string_lossy();
    sh_text(&match cfg!(windows) {
        true => path.replace('\\', "/"),
        false => path.into_owned(),
    })
}

/// `text`, which may hold a path, as JSON does, as a word of a shell's script. In quotes whether it
/// needs them or not, by which [`program`] tells it from a path put there by hand.
pub fn sh_text(text: &str) -> String {
    let word = format!("'{}'", text.replace('\'', "'\\''"));
    let mut words = WORDS.lock().unwrap_or_else(|e| e.into_inner());
    words.push(word.clone());
    word
}

/// The words that [`sh_text`] made.
static WORDS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Fails a test whose stand-in program's `script` has a path of the test's own in it that is no word
/// of [`sh`]'s or [`sh_text`]'s: it runs here, and not where that path has a space or an apostrophe.
fn refuse_unquoted(script: &str) {
    let mut left = script.to_string();
    for word in WORDS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        left = left.replace(word, "");
    }
    let temp = std::env::temp_dir().to_string_lossy().into_owned();
    let temp = temp.trim_end_matches(['/', '\\']);
    // On Windows also with the slashes sh takes, and as JSON has it.
    for at in [
        temp.to_string(),
        temp.replace('\\', "/"),
        temp.replace('\\', r"\\"),
    ] {
        assert!(
            !left.contains(&at),
            "a path by hand in a stand-in program's script: put it there with testenv::sh, or the \
             text that holds it with testenv::sh_text: {left}"
        );
    }
}

/// bash, as a shell finds it on PATH: on Windows MSYS2's, which the installer runs in. A
/// `Command::new("bash")` there looks in System32 before PATH, and takes WSL's launcher where
/// WSL is installed: it ran none of these tests on GitHub's Windows runners, which have WSL
/// and no distribution for it (2026-12-03).
pub fn bash() -> std::process::Command {
    #[cfg(windows)]
    let program = (std::env::var_os("PATH").iter())
        .flat_map(std::env::split_paths)
        .map(|dir| dir.join("bash.exe"))
        .find(|exe| exe.is_file())
        .unwrap_or_else(|| "bash".into());
    #[cfg(not(windows))]
    let program = "bash";
    std::process::Command::new(program)
}

/// A stand-in program at `path` that runs `script`, a POSIX shell script, and the path to run it
/// by: `path` itself, made executable. On Windows, which runs no script by its `#!` line, `path`
/// holds the script and `path.cmd` runs it in MSYS2's or Git's `sh`, the path returned.
///
/// On Unix a child, `sh`, writes it, not this process: a file this process held open for writing
/// would be held too by each child another test forks meanwhile, until that child execs, and
/// Linux refuses to exec a file open for writing anywhere (ETXTBSY). The child's descriptor ends
/// with it, before this returns.
#[cfg(unix)]
pub fn program(path: &Path, script: &str) -> PathBuf {
    refuse_unquoted(script);
    use std::io::Write;
    let mut sh = std::process::Command::new("/bin/sh")
        .args(["-c", "cat > \"$1\" && chmod 755 \"$1\"", "sh"])
        .arg(path)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    sh.stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    assert!(
        sh.wait().unwrap().success(),
        "{} not written",
        path.display()
    );
    path.to_path_buf()
}

/// A stand-in program at `path` that runs `script`, a POSIX shell script, and the path to run it
/// by: `path` itself, made executable. On Windows, which runs no script by its `#!` line, `path`
/// holds the script and `path.cmd` runs it in MSYS2's or Git's `sh`, the path returned.
#[cfg(windows)]
pub fn program(path: &Path, script: &str) -> PathBuf {
    refuse_unquoted(script);
    let on_path: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| {
            std::env::split_paths(&p)
                .map(|d| d.join("sh.exe"))
                .collect()
        })
        .unwrap_or_default();
    let sh = on_path
        .into_iter()
        .chain([
            PathBuf::from(r"C:\msys64\usr\bin\sh.exe"),
            PathBuf::from(r"C:\Program Files\Git\usr\bin\sh.exe"),
        ])
        .find(|p| p.is_file())
        .expect("the tests' stand-in programs are sh scripts: install MSYS2 or Git for Windows");
    std::fs::write(path, script).unwrap();
    let name = path.file_name().unwrap().to_string_lossy();
    let cmd = path.with_file_name(format!("{name}.cmd"));
    std::fs::write(
        &cmd,
        format!("@\"{}\" \"%~dp0{name}\" %*\r\n", sh.display()),
    )
    .unwrap();
    cmd
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use super::qemu_img_among;

    /// The tags of the tests' own temporary directories in `text`, each with its line: the tag of
    /// each [`super::Env`] and [`super::SocketDir`], and of each directory a test names
    /// `reims-ctl-<tag>-<pid>` itself, a string `"reims-ctl-<tag>-{}"`. Each is the directory
    /// `reims-ctl-<tag>-<pid>`, in the temporary directory or `/tmp`, which are one on a host
    /// whose `$TMPDIR` is unset.
    fn directory_tags(text: &str) -> Vec<(String, usize)> {
        let tag = |s: &str| -> Option<(String, usize)> {
            let n = s
                .bytes()
                .take_while(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
                .count();
            (n > 0).then(|| (s[..n].to_string(), n))
        };
        // Spelled so that this file's own text holds none of them.
        let quote = '"';
        let makers = [
            format!("Env::new({quote}"),
            format!("SocketDir::new({quote}"),
            format!("FakeQemu::new({quote}"),
            format!("FakeQemu::refusing({quote}"),
        ];
        let named = format!("{quote}reims-ctl-");
        let mut tags = Vec::new();
        for (i, line) in text.lines().enumerate() {
            for m in &makers {
                for (at, _) in line.match_indices(m.as_str()) {
                    let rest = &line[at + m.len()..];
                    if let Some((t, n)) = tag(rest)
                        && rest[n..].starts_with('"')
                    {
                        tags.push((t, i + 1));
                    }
                }
            }
            for (at, _) in line.match_indices(named.as_str()) {
                let rest = &line[at + named.len()..];
                if let Some((t, n)) = tag(rest)
                    && t.ends_with('-')
                    && rest[n..].starts_with("{}\"")
                {
                    tags.push((t.trim_end_matches('-').to_string(), i + 1));
                }
            }
        }
        tags
    }

    /// A host without a qemu-img fails the tests that need one, and only `none` leaves them out: a
    /// run on Windows without one had passed with 59 tests unrun, which then failed on GitHub.
    #[test]
    fn no_qemu_img_fails_a_test_that_needs_one() {
        let without = std::panic::catch_unwind(|| qemu_img_among(None, || None, "t"));
        let why = *without.unwrap_err().downcast::<String>().unwrap();
        assert!(why.contains("REIMS_CTL_TEST_QEMU_IMG"), "{why}");
        let here = || Some(PathBuf::from("here"));
        assert_eq!(qemu_img_among(None, here, "t"), here());
        let named = |n: &str| qemu_img_among(Some(n.into()), here, "t");
        assert_eq!(named("one"), Some(PathBuf::from("one")));
        assert_eq!(named("none"), None);
    }

    /// The operations whose steps a test refuses, or cuts off at each ([`super::share_turns`]), write,
    /// read and look through [`reims_restore::sys::steps`] alone, so that a step added to one of
    /// these modules has its turn by itself. A rename is refused elsewhere by clippy.toml.
    #[test]
    fn what_has_its_steps_refused_goes_through_them_alone() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        // Of what is read already, or renamed as clippy.toml has it.
        let no_step = [
            "std::fs::rename(",
            "m.is_file()",
            "file_type()?.is_dir()",
            "steps::",
        ];
        let calls = [
            "std::fs::",
            "File::open(",
            "File::create(",
            "File::create_new(",
            "OpenOptions::new(",
            ".exists()",
            ".is_file()",
            ".is_dir()",
            ".read_dir()",
            ".read_link()",
            ".canonicalize()",
        ];
        // The types of std::fs, which are no calls.
        let types = ["File", "Metadata", "Permissions", "TryLockError"];
        let mut plain = Vec::new();
        for module in [
            "compact", "create", "migrate", "new_disk", "opencore", "upgrade",
        ] {
            let text = std::fs::read_to_string(src.join(module).with_extension("rs")).unwrap();
            let own = [
                "\n#[cfg(test)]\nmod tests",
                "\n#[cfg(test)]\npub(crate) mod tests",
            ];
            let end = own.iter().find_map(|m| text.find(m)).unwrap();
            for (n, line) in text[..end].lines().enumerate() {
                let mut left = line.trim().to_string();
                for allowed in no_step {
                    left = left.replace(allowed, "");
                }
                for of in types {
                    left = left.replace(&format!("std::fs::{of}"), of);
                }
                if !left.starts_with("//") && calls.iter().any(|c| left.contains(c)) {
                    plain.push(format!("{module}.rs:{}: {}", n + 1, line.trim()));
                }
            }
        }
        assert!(plain.is_empty(), "no steps: {plain:#?}");
    }

    /// No path is told by a `/` alone, which begins and parts none of Windows's own: `has_root`,
    /// `is_absolute` and `std::path::is_separator` know the host's. Where a `/` is right, as for a file
    /// of Linux's own, a comment before the line says so, beginning with "`/` alone: "
    #[test]
    fn no_path_is_told_by_a_slash_alone() {
        fn files(dir: &Path, found: &mut Vec<PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap().map(Result::unwrap) {
                match e.path() {
                    p if p.is_dir() => files(&p, found),
                    p if p.extension().is_some_and(|x| x == "rs") => found.push(p),
                    _ => {}
                }
            }
        }
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut sources = Vec::new();
        for src in ["src", "../reims-ctl-gui/src"] {
            files(&here.join(src), &mut sources);
        }
        let slash = |call: &str| [format!("{call}('/')"), format!("{call}(['/', ' '])")];
        let told: Vec<String> = ["starts_with", "find"]
            .iter()
            .flat_map(|c| slash(c))
            .collect();
        let mut alone = Vec::new();
        for file in sources {
            let text = std::fs::read_to_string(&file).unwrap();
            let own = text.find("mod tests {\n").unwrap_or(text.len());
            let mut before = "";
            for (n, line) in text[..own].lines().enumerate() {
                if told.iter().any(|t| line.contains(t)) && !before.contains("// `/` alone: ") {
                    alone.push(format!("{}:{}: {}", file.display(), n + 1, line.trim()));
                }
                before = line;
            }
        }
        assert!(alone.is_empty(), "{alone:#?}");
    }

    /// The tests that CI runs on a FAT disk make their links through [`super::links`], which says
    /// where the disk takes none: one made by hand passes on every other disk.
    #[test]
    fn the_tests_run_on_a_fat_disk_make_no_link_by_hand() {
        let ci = super::repo_file(".github/workflows/ci.yml");
        let run = "test(/^(snapshot|suspend|vm)::/)";
        assert!(ci.contains(run), "ci.yml's FAT disk runs other tests");
        fn tests(at: &Path, found: &mut Vec<(PathBuf, String)>) {
            if at.is_dir() {
                for e in std::fs::read_dir(at).unwrap() {
                    tests(&e.unwrap().path(), found);
                }
            } else if let Ok(text) = std::fs::read_to_string(at) {
                let own = match at.ends_with("tests.rs") {
                    true => Some(text.as_str()),
                    false => text.split_once("mod tests {\n").map(|(_, t)| t),
                };
                found.extend(own.map(|t| (at.to_owned(), t.to_owned())));
            }
        }
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut found = Vec::new();
        for module in ["snapshot", "suspend", "vm"] {
            let before = found.len();
            tests(&src.join(module), &mut found);
            tests(&src.join(module).with_extension("rs"), &mut found);
            assert!(found.len() > before, "{module}'s tests");
        }
        for (file, text) in found {
            let by_hand = text.lines().find(|l| l.contains("symlink("));
            assert_eq!(by_hand, None, "{}: use testenv::links", file.display());
        }
    }

    /// A stand-in program's script with a path by hand in it is refused on every host, not only
    /// where that path has a space or an apostrophe.
    #[test]
    fn a_path_by_hand_in_a_stand_in_program_is_refused() {
        let env = super::Env::new("stand-in-words");
        let (at, held) = (env.root.join("program"), env.root.join("it's held"));
        std::fs::write(&held, "held").unwrap();
        let json = format!("{{\"held\": {:?}}}", held.to_string_lossy());
        let script = format!(
            "#!/bin/sh\ncat {}\nprintf %s {}\n",
            super::sh(&held),
            super::sh_text(&json)
        );
        let said = std::process::Command::new(super::program(&at, &script))
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&said.stdout).trim_end(),
            format!("held{json}")
        );
        for by_hand in [
            format!("cat {}", held.display()),
            format!("cat \"{}\"", held.display()),
            format!("echo '{json}'"),
        ] {
            let made = std::panic::catch_unwind(|| super::program(&at, &by_hand));
            assert!(made.is_err(), "{by_hand}");
        }
    }

    /// No two tests name one temporary directory. cargo test runs the tests as threads of one
    /// process, so a directory named for the process's id alone is one for every test that names
    /// it, and each such test's start or end, which removes it, takes the files another is using
    /// from under it. Two of reims-ctl's update tests met so in a Linux CI run: one's remove_file
    /// of the binary it had written found nothing (NotFound), the other having removed the
    /// directory meanwhile.
    #[test]
    fn no_two_tests_name_one_temporary_directory() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        let mut dirs = vec![src.clone()];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    files.push(p);
                }
            }
        }
        let mut seen: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for f in &files {
            let text = std::fs::read_to_string(f).unwrap();
            let shown = f.strip_prefix(&src).unwrap().display().to_string();
            for (t, line) in directory_tags(&text) {
                seen.entry(t).or_default().push(format!("{shown}:{line}"));
            }
        }
        // The scan finds what it is for: an Env's tag, and a directory a test names itself.
        assert_eq!(seen.get("report-pacing").map(Vec::len), Some(1));
        assert_eq!(seen.get("restart").map(Vec::len), Some(1));
        assert_eq!(seen.get("clipboard-live").map(Vec::len), Some(1));
        let shared: Vec<_> = seen.iter().filter(|(_, at)| at.len() > 1).collect();
        assert!(
            shared.is_empty(),
            "tags of more than one test's directory: {shared:?}"
        );
    }

    /// A stand-in program runs as soon as it is written while other tests fork: each forked
    /// child holds this process's descriptors until it execs, and Linux refuses to exec a file
    /// open for writing anywhere (ETXTBSY). Here eight threads keep forking children that wait 1
    /// ms before they exec, as a busy test run's do, and each of 100 programs, 256 KiB long so
    /// that a write takes a while, must run at once.
    #[cfg(unix)]
    #[test]
    fn a_program_runs_at_once_while_other_tests_fork() {
        use std::os::unix::process::CommandExt;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let d = std::env::temp_dir().join(format!("reims-ctl-forks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let forkers: Vec<_> = (0..8)
            .map(|_| {
                let done = done.clone();
                std::thread::spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        let mut c = std::process::Command::new("/bin/sh");
                        c.args(["-c", ":"]);
                        // SAFETY: usleep is async-signal-safe, all a forked child may call.
                        unsafe {
                            c.pre_exec(|| {
                                libc::usleep(1000);
                                Ok(())
                            });
                        }
                        let _ = c.status();
                    }
                })
            })
            .collect();
        let script = format!("#!/bin/sh\nexit 0\n{}", "# padding\n".repeat(26 << 10));
        let mut failed = None;
        for i in 0..100 {
            let p = super::program(&d.join(format!("p{i}")), &script);
            match std::process::Command::new(&p).status() {
                Ok(s) if s.success() => {}
                other => {
                    failed = Some(format!("program {i}: {other:?}"));
                    break;
                }
            }
        }
        done.store(true, Ordering::Relaxed);
        for f in forkers {
            f.join().unwrap();
        }
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(failed, None);
    }
}
