//! Tests that set reims-ctl's environment (its directories, the QEMU and reims-util it runs)
//! hold an [`Env`] while they run: the environment is the process's, shared by the tests that
//! run at once.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

static LOCK: Mutex<()> = Mutex::new(());

const VARS: [&str; 5] = [
    "REIMS_CTL_CONFIG_DIR",
    "REIMS_CTL_DATA_DIR",
    "REIMS_CTL_QEMU",
    "REIMS_CTL_UTIL",
    "XDG_CACHE_HOME",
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

impl Drop for Env {
    fn drop(&mut self) {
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

/// A new, empty directory for a test's Unix sockets, `reims-ctl-<tag>-<pid>`, where a socket's
/// path fits in `sun_path`: in `/tmp` on Linux and macOS, whose `$TMPDIR` can be too long for one,
/// as a CI job's can, and in the temporary directory on Windows, as `paths::short_runtime_dir`
/// is. It is removed when it drops.
pub struct SocketDir(pub PathBuf);

impl SocketDir {
    pub fn new(tag: &str) -> SocketDir {
        let name = format!("reims-ctl-{tag}-{}", std::process::id());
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

/// `p` as the inside of a TOML string: Windows' `\` escaped.
pub fn toml_path(p: &Path) -> String {
    p.display().to_string().replace('\\', "\\\\")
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
