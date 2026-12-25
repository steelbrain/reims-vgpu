//! Where the tests' sockets are: in the temporary directory, whatever its name. A socket's address
//! holds at most 107 bytes of a path on Linux and 103 on macOS, and a job's TMPDIR alone can be
//! longer. reims-vgpu-bt-arbiter's tests take this file too.

use std::path::{Path, PathBuf};

/// The longest path given as it is, with room for a short name in it.
const LONGEST: usize = 90;

/// The path of `name` in the temporary directory, for a socket or for a folder with one.
pub fn path(name: &str) -> PathBuf {
    let dir = std::path::absolute(std::env::temp_dir()).unwrap();
    let path = dir.join(name);
    if path.as_os_str().len() <= LONGEST {
        path
    } else {
        short(&dir).join(name)
    }
}

/// Another name of the directory `dir`: this process's descriptor of it, which stays open and which
/// a program the test starts can follow too.
#[cfg(not(target_os = "macos"))]
fn short(dir: &Path) -> PathBuf {
    use std::os::fd::AsRawFd;
    static DIR: std::sync::OnceLock<std::fs::File> = std::sync::OnceLock::new();
    let dir = DIR.get_or_init(|| std::fs::File::open(dir).unwrap());
    format!("/proc/{}/fd/{}", std::process::id(), dir.as_raw_fd()).into()
}

/// Another name of the directory `dir`: its volume's number and its own, by which macOS finds it.
#[cfg(target_os = "macos")]
fn short(dir: &Path) -> PathBuf {
    use std::os::unix::fs::MetadataExt;
    let dir = std::fs::metadata(dir).unwrap();
    format!("/.vol/{}/{}", dir.dev(), dir.ino()).into()
}

/// The other name is the same directory's, and short enough.
#[test]
fn a_long_temporary_directory_has_a_short_name() {
    let name = format!("rvg-test-socket-{}", std::process::id());
    let dir = std::path::absolute(std::env::temp_dir()).unwrap();
    let path = short(&dir).join(&name);
    assert!(path.as_os_str().len() <= LONGEST, "{}", path.display());
    let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
    assert!(dir.join(&name).exists());
    std::os::unix::net::UnixStream::connect(&path).unwrap();
    listener.accept().unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(!dir.join(&name).exists());
}
