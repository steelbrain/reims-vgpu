//! The `crate::os` items on macOS and Linux.

use anyhow::{Context, Result, bail};
use std::io;
use std::path::Path;
use std::process::{Command, ExitStatus};

pub use std::os::unix::fs::FileExt;
pub use std::os::unix::net::UnixListener;
pub use std::os::unix::net::UnixStream;

/// A connection to the Unix socket at `path`, made within `timeout`, which its writes keep as well:
/// where the queue of who listens there is full, Linux has a connect wait for room, for good but
/// for the socket's own timeout for sending, and then says EAGAIN.
#[cfg(target_os = "linux")]
pub fn connect_within(path: &Path, timeout: std::time::Duration) -> io::Result<UnixStream> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    // SAFETY: a sockaddr_un is integers alone, which may all be 0.
    let mut to: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    to.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let name = path.as_os_str().as_bytes();
    if name.len() >= to.sun_path.len() {
        let why = "the path is too long for a Unix socket's";
        return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
    }
    for (to, from) in to.sun_path.iter_mut().zip(name) {
        *to = *from as libc::c_char;
    }
    // SAFETY: socket gives a descriptor of its own, which `s` then owns, or -1.
    let s = unsafe {
        match libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) {
            -1 => return Err(io::Error::last_os_error()),
            s => UnixStream::from(OwnedFd::from_raw_fd(s)),
        }
    };
    s.set_write_timeout(Some(timeout))?;
    // SAFETY: `to` is a sockaddr_un of the size given, its path ended by a 0, alive for the call.
    let made = unsafe {
        let size = std::mem::size_of::<libc::sockaddr_un>() as libc::socklen_t;
        libc::connect(s.as_raw_fd(), (&raw const to).cast(), size)
    };
    match made {
        0 => Ok(s),
        _ => Err(io::Error::last_os_error()),
    }
}

/// What a write to a closed pipe fails with: EPIPE.
pub const CLOSED_PIPE: i32 = libc::EPIPE;

/// Sets `p`'s permissions to `mode`.
pub fn set_mode(p: &Path, mode: u32) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode))
}

/// Lets the user read and write `p`, its other permissions kept.
pub fn make_writable(p: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut perm = std::fs::metadata(p)?.permissions();
    perm.set_mode(perm.mode() | 0o600);
    std::fs::set_permissions(p, perm)
}

/// Whether `dir`'s file system holds no Unix socket, as the bind of one there says, which goes at
/// once: exFAT's and FAT32's do not (measured on macOS), nor do some network shares'. False where
/// `dir` is not there, which says nothing.
pub fn refuses_sockets(dir: &Path) -> bool {
    // No longer than the VM's own, whose length is judged apart.
    let tried = dir.join("qmp.try");
    let bound = std::os::unix::net::UnixListener::bind(&tried);
    let _ = std::fs::remove_file(&tried);
    use io::ErrorKind::{AddrInUse, NotFound};
    bound.is_err_and(|e| !matches!(e.kind(), AddrInUse | NotFound))
}

/// The local time now, as strftime(3) writes it in `fmt`.
pub fn now_stamp(fmt: &str) -> String {
    // SAFETY: time and localtime_r fill the structs given; strftime writes at most buf's size.
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        let mut buf = [0u8; 64];
        let f = std::ffi::CString::new(fmt).unwrap();
        let n = libc::strftime(buf.as_mut_ptr().cast(), buf.len(), f.as_ptr(), &tm);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

/// The local date and time now.
pub fn local_now() -> super::LocalTime {
    // SAFETY: as in now_stamp.
    let tm = unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        tm
    };
    super::LocalTime {
        year: tm.tm_year + 1900,
        month: (tm.tm_mon + 1) as u32,
        day: tm.tm_mday as u32,
        hour: tm.tm_hour as u32,
        minute: tm.tm_min as u32,
        second: tm.tm_sec as u32,
    }
}

/// Whether this process's security session reaches the window server, where a window can open:
/// a signed-in user's session does, and an SSH login's does not. Security's `SessionGetInfo` for
/// the caller's session, its `sessionHasGraphicAccess` bit (the SDK's AuthSession.h).
#[cfg(target_os = "macos")]
pub fn session_has_graphics() -> bool {
    #[link(name = "Security", kind = "framework")]
    unsafe extern "C" {
        fn SessionGetInfo(session: u32, session_id: *mut u32, attributes: *mut u32) -> i32;
    }
    /// `callerSecuritySession`: the session of the process that asks.
    const CALLER_SESSION: u32 = u32::MAX;
    /// `sessionHasGraphicAccess`.
    const GRAPHIC_ACCESS: u32 = 0x0010;
    let (mut id, mut attributes) = (0u32, 0u32);
    // SAFETY: both pointers are to locals, which the call writes.
    let status = unsafe { SessionGetInfo(CALLER_SESSION, &mut id, &mut attributes) };
    status == 0 && attributes & GRAPHIC_ACCESS != 0
}

/// The host's RAM in MiB, where the host says.
#[cfg(target_os = "macos")]
pub fn memory_mib() -> Option<u64> {
    let mut v: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    // SAFETY: hw.memsize is a u64.
    if unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut v as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    } == 0
    {
        return Some(v / (1024 * 1024));
    }
    None
}

/// The host's RAM in MiB, where the host says.
#[cfg(not(target_os = "macos"))]
pub fn memory_mib() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| {
            m.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map(|kib| kib / 1024)
}

/// The host's cores, as Linux's sysfs states them ([`crate::create::HostCores::of_files`]); None
/// where it cannot be read, and on arm64, whose sysfs has no list of a CPU's smaller cores.
#[cfg(target_os = "linux")]
pub fn host_cores() -> Option<crate::create::HostCores> {
    if cfg!(target_arch = "aarch64") {
        return None;
    }
    crate::create::HostCores::of_files(|p| std::fs::read_to_string(p).ok())
}

/// The host's cores: a Mac's are not read.
#[cfg(not(target_os = "linux"))]
pub fn host_cores() -> Option<crate::create::HostCores> {
    None
}

/// The Mac's cores, of every kind, each once.
#[cfg(target_os = "macos")]
pub fn physical_cores() -> Option<u32> {
    let mut n: libc::c_int = 0;
    let mut size = std::mem::size_of::<libc::c_int>();
    // SAFETY: hw.physicalcpu is an int.
    let read = unsafe {
        libc::sysctlbyname(
            c"hw.physicalcpu".as_ptr(),
            (&mut n as *mut libc::c_int).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    u32::try_from(n).ok().filter(|n| read == 0 && *n > 0)
}

/// The logical CPUs this process may run on, where std's count misses a limit
/// ([`crate::create::host_cpus`]): none here, as std's count takes Linux's affinity mask and
/// cgroup quota, and a Mac has neither.
pub fn affinity_cpus() -> Option<u32> {
    None
}

/// Whether the computer has no network at all: no route leads out of it
/// ([`reims_restore::net::no_route`]), as on one whose only addresses are its virtual networks' or
/// link-local; or no interface but the loopback's holds an address and has its link, a cable in it
/// or a Wi-Fi network joined ([`is_network`]), as a route can stay while its cable is out.
#[cfg(target_os = "linux")]
pub fn no_network() -> bool {
    let mut list: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs writes a list it allocates to `list`, or fails and writes none.
    if unsafe { libc::getifaddrs(&mut list) } != 0 {
        return false;
    }
    let (mut at, mut network) = (list, false);
    // SAFETY: every entry of the list, and the address it points to where it has one, stays
    // valid until freeifaddrs, which is called once and after the last read.
    unsafe {
        while let Some(i) = at.as_ref() {
            let family = i.ifa_addr.as_ref().map(|a| libc::c_int::from(a.sa_family));
            network |= is_network(i.ifa_flags, family);
            at = i.ifa_next;
        }
        libc::freeifaddrs(list);
    }
    !network || reims_restore::net::no_route()
}

/// Whether an interface with `flags` and an address of `family` is a network: up, not the
/// loopback, its link there (`IFF_RUNNING`, which a bridge of Docker's or libvirt's with nothing
/// on it lacks), and the address IPv4's or IPv6's (Linux lists each interface's hardware address
/// too).
#[cfg(target_os = "linux")]
fn is_network(flags: libc::c_uint, family: Option<libc::c_int>) -> bool {
    let has = |flag: libc::c_int| flags & flag as libc::c_uint != 0;
    has(libc::IFF_UP)
        && has(libc::IFF_RUNNING)
        && !has(libc::IFF_LOOPBACK)
        && matches!(family, Some(libc::AF_INET | libc::AF_INET6))
}

/// Whether the computer has no network at all: no route leads out of it. Its interfaces say nothing
/// of that on a Mac, whose own to nearby devices are up with no network too.
#[cfg(not(target_os = "linux"))]
pub fn no_network() -> bool {
    reims_restore::net::no_route()
}

/// The host's page size: 4 KiB on x86-64, 16 KiB on an Apple silicon Mac, and 4, 16 or 64 KiB on
/// an arm64 Linux, as its kernel is built.
pub fn page_size() -> u64 {
    // SAFETY: a sysconf query, which cannot fail for this name.
    u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096)
}

/// The memory a new process can take now, in MiB, where the host says: `MemAvailable` in Linux's
/// `/proc/meminfo`. A Mac says nothing.
pub fn memory_room_mib() -> Option<u64> {
    mem_available_mib(Path::new("/proc/meminfo"))
}

/// The memory the host can give now without swapping, in MiB, where it says: Linux's
/// `MemAvailable`.
#[cfg(not(target_os = "macos"))]
pub fn memory_free_mib() -> Option<u64> {
    memory_room_mib()
}

/// The memory the host can give now without swapping, in MiB, where it says: the share of the
/// Mac's RAM its kernel counts as available (`kern.memorystatus_level`, a percentage, which
/// `memory_pressure` prints as the free percentage).
#[cfg(target_os = "macos")]
pub fn memory_free_mib() -> Option<u64> {
    let mut level: libc::c_int = 0;
    let mut size = std::mem::size_of::<libc::c_int>();
    // SAFETY: kern.memorystatus_level is an int.
    let read = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_level".as_ptr(),
            (&mut level as *mut libc::c_int).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    let level = u64::try_from(level)
        .ok()
        .filter(|l| read == 0 && *l <= 100)?;
    Some(memory_mib()? * level / 100)
}

/// `MemAvailable` in `file`, as `/proc/meminfo` gives it, in MiB; None where it isn't there.
fn mem_available_mib(file: &Path) -> Option<u64> {
    std::fs::read_to_string(file)
        .ok()?
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
        .map(|kib| kib / 1024)
}

/// The user's id.
pub fn uid() -> u32 {
    // SAFETY: getuid has no preconditions.
    unsafe { libc::getuid() }
}

/// Whether the file at `p` is there and another user's.
pub fn is_anothers(p: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(p).is_ok_and(|m| m.uid() != uid())
}

/// What tells the file `m` describes, at `_path`, from another put there since: its device and
/// inode, which a new file has its own of.
pub fn file_id(_path: &Path, m: &std::fs::Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((m.dev(), m.ino()))
}

/// Whether a QEMU has the disk image at `disk` open to write: whether the lock it then holds on the
/// file, on byte 101 (block/file-posix.c, RAW_LOCK_PERM_BASE and BLK_PERM_WRITE), keeps another's
/// off it, which is asked as QEMU asks (util/osdep.c, qemu_lock_fd_test) and takes none. It says so
/// of an image of any format, where `qemu-img info` meets no lock on a raw one. False where the
/// file doesn't open or its file system has no such locks.
pub fn qemu_writes(disk: &Path) -> bool {
    use std::os::fd::AsRawFd;
    let Ok(f) = std::fs::File::open(disk) else {
        return false;
    };
    // SAFETY: a flock of zeroes is one, and its fields are set below.
    let mut lock: libc::flock = unsafe { std::mem::zeroed() };
    let unlocked: libc::c_short = libc::F_UNLCK as _;
    lock.l_type = libc::F_WRLCK as _;
    lock.l_whence = libc::SEEK_SET as _;
    (lock.l_start, lock.l_len) = (101, 1);
    // SAFETY: an open file's descriptor and a flock that outlives the call.
    let asked = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_OFD_GETLK, &mut lock) };
    asked == 0 && lock.l_type != unlocked
}

/// The group that owns the file `m` describes.
pub fn gid(m: &std::fs::Metadata) -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    Some(m.gid())
}

/// When the inode of the file `m` describes, at `_path`, last changed (its ctime): any write to
/// the file, or change of its times, sets it to the present, and no program can set it otherwise.
pub fn changed(_path: &Path, m: &std::fs::Metadata) -> Option<std::time::SystemTime> {
    use std::os::unix::fs::MetadataExt;
    let secs = u64::try_from(m.ctime()).ok()?;
    let nanos = u32::try_from(m.ctime_nsec()).ok()?;
    Some(std::time::UNIX_EPOCH + std::time::Duration::new(secs, nanos))
}

/// Makes `d`, a directory for QMP sockets outside the VMs' own, the user's alone (0700) where it
/// is new, and refuses one that is not a directory, another user owns, or others may write into:
/// whoever could write there could put a socket of theirs in QMP's place and drive the VM. Some
/// of them are under `/tmp`, which every user writes into (`paths::short_runtime_dir`).
pub fn private_dir(d: &Path) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(d)
        .with_context(|| format!("create {}", d.display()))?;
    let m = std::fs::symlink_metadata(d).with_context(|| format!("read {}", d.display()))?;
    if !m.is_dir() || m.uid() != uid() || m.mode() & 0o022 != 0 {
        bail!(
            "{} is not a directory of this user's that others cannot write into, so it holds no \
             QMP socket: remove it, or make it so",
            d.display()
        );
    }
    Ok(())
}

/// Makes the directory `d`, which must not exist, the user's alone (0700).
pub fn create_private_dir(d: &Path) -> io::Result<()> {
    reims_restore::sys::steps::step("create_private_dir", d)?;
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new().mode(0o700).create(d)
}

/// Has the kernel begin to write the `len` bytes at `at` of `f` to the disk, and waits for none of
/// it: a hint, whose failure changes nothing. macOS has no such call.
pub fn begin_write_back(f: &std::fs::File, at: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let (Ok(at), Ok(len)) = (i64::try_from(at), i64::try_from(len)) else {
            return;
        };
        // SAFETY: a call on an open file, which it neither closes nor changes.
        unsafe { libc::sync_file_range(f.as_raw_fd(), at, len, libc::SYNC_FILE_RANGE_WRITE) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (f, at, len);
}

/// Whether the file `m` describes is this user's.
pub fn owned_by_me(m: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    m.uid() == uid()
}

/// The group of the user's own.
pub fn group() -> u32 {
    // SAFETY: getgid has no preconditions.
    unsafe { libc::getgid() }
}

/// Whether this process may run the file `p`.
pub fn may_run(p: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(f) = std::ffi::CString::new(p.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: f is a NUL-terminated path; access only reads it.
    unsafe { libc::access(f.as_ptr(), libc::X_OK) == 0 }
}

/// Whether this process may open the file `p` to read and write it.
pub fn may_read_write(p: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(f) = std::ffi::CString::new(p.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: f is a NUL-terminated path; access only reads it.
    unsafe { libc::access(f.as_ptr(), libc::R_OK | libc::W_OK) == 0 }
}

/// Whether process `pid` runs: it exists, though it may be another user's.
pub fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks the pid.
    let r = unsafe { libc::kill(pid, 0) };
    r == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// The process that had a pid as it was looked at. On Linux it is held by a descriptor (pidfd), which
/// stays that process's once it has ended and another has its pid.
pub struct Held {
    pid: i32,
    #[cfg(target_os = "linux")]
    fd: Option<std::os::fd::OwnedFd>,
}

impl Held {
    /// The process that has the pid `pid` now.
    pub fn of(pid: i32) -> Held {
        Held {
            pid,
            #[cfg(target_os = "linux")]
            fd: {
                use std::os::fd::{FromRawFd, OwnedFd};
                // SAFETY: pidfd_open takes a pid and flags, and gives a new descriptor or -1.
                let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) } as i32;
                // SAFETY: the descriptor is new, and this Held's own.
                (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) })
            },
        }
    }

    /// Whether it stays that process, whichever has its pid later. macOS has no hold on a process
    /// that is not this one's child.
    pub fn keeps(&self) -> bool {
        #[cfg(target_os = "linux")]
        return self.fd.is_some();
        #[cfg(not(target_os = "linux"))]
        false
    }

    /// [`alive`], of the process.
    pub fn alive(&self) -> bool {
        self.signal(0) || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }

    /// Sends it `signal`: whether it was there to take it.
    fn signal(&self, signal: i32) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(fd) = &self.fd {
            use std::os::fd::AsRawFd;
            let info = std::ptr::null::<libc::siginfo_t>();
            // SAFETY: pidfd_send_signal only sends the signal to the descriptor's process, and with
            // no siginfo it reads nothing.
            let r = unsafe {
                libc::syscall(libc::SYS_pidfd_send_signal, fd.as_raw_fd(), signal, info, 0)
            };
            return r == 0;
        }
        // SAFETY: kill only sends the signal, to a pid that runtime::Qemu has just looked at.
        unsafe { libc::kill(self.pid, signal) == 0 }
    }
}

/// Whether no process `pid` exists.
pub fn gone(pid: i32) -> bool {
    // SAFETY: signal 0 sends nothing; it asks only whether the process exists.
    let r = unsafe { libc::kill(pid, 0) };
    r == -1 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

/// Process `pid`'s command line, its arguments each ended by a NUL; None for a process that
/// has none to read.
#[cfg(target_os = "linux")]
pub fn cmdline(pid: i32) -> Option<Vec<u8>> {
    let b = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    // A zombie's command line is empty.
    (!b.is_empty()).then_some(b)
}

/// Process `pid`'s command line, as `KERN_PROCARGS2` gives it: its argument count, its
/// executable's path, and its arguments, each ended by a NUL.
#[cfg(target_os = "macos")]
pub fn cmdline(pid: i32) -> Option<Vec<u8>> {
    let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
    let mut size: libc::size_t = 0;
    // SAFETY: a size query; mib names a valid sysctl.
    if unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            3,
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    } != 0
    {
        return None;
    }
    let mut buf = vec![0u8; size];
    // SAFETY: buf holds size bytes.
    if unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            3,
            buf.as_mut_ptr().cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    } != 0
    {
        return None;
    }
    buf.truncate(size);
    Some(buf)
}

/// The file process `pid` holds open as its descriptor `fd`: on Linux, `/proc/PID/fd/FD`'s device
/// and inode and the path the kernel names for it; None where it can't be read, and off Linux.
#[cfg(target_os = "linux")]
pub fn open_file(pid: i32, fd: u32) -> Option<super::OpenFile> {
    use std::os::unix::fs::MetadataExt;
    let link = format!("/proc/{pid}/fd/{fd}");
    let m = std::fs::metadata(&link).ok()?;
    let path = std::fs::read_link(&link).ok()?;
    Some(super::OpenFile {
        id: (m.dev(), m.ino()),
        path,
    })
}

#[cfg(not(target_os = "linux"))]
pub fn open_file(_pid: i32, _fd: u32) -> Option<super::OpenFile> {
    None
}

/// The program process `pid` runs: on Linux, `/proc/PID/exe`, the file it executed, which the
/// kernel names with ` (deleted)` after it where it has been removed since; None off Linux.
#[cfg(target_os = "linux")]
pub fn exe(pid: i32) -> Option<std::path::PathBuf> {
    std::fs::read_link(format!("/proc/{pid}/exe")).ok()
}

#[cfg(not(target_os = "linux"))]
pub fn exe(_pid: i32) -> Option<std::path::PathBuf> {
    None
}

/// Whether a process runs one of `programs`. One this can't tell of counts as run.
///
/// Linux refuses to open the file of a running program for writing (ETXTBSY), whoever runs it,
/// and the open changes nothing. /proc names the programs of this user's processes, and those
/// whose files were renamed since.
#[cfg(target_os = "linux")]
pub fn any_running(programs: &[std::path::PathBuf]) -> bool {
    let busy = |p: &std::path::PathBuf| match std::fs::OpenOptions::new().write(true).open(p) {
        Ok(_) => false,
        Err(e) => e.kind() != io::ErrorKind::NotFound,
    };
    let pids = std::fs::read_dir("/proc").into_iter().flatten().flatten();
    let run: Vec<_> = pids
        .filter_map(|e| exe(e.file_name().to_str()?.parse().ok()?))
        .collect();
    programs
        .iter()
        .any(|p| run.contains(&crate::paths::real(p)) || busy(p))
}

/// Whether a process runs one of `programs`, by the path macOS gives for each process, of any
/// user. Where it lists none, one counts as run.
#[cfg(target_os = "macos")]
pub fn any_running(programs: &[std::path::PathBuf]) -> bool {
    use std::os::unix::ffi::OsStringExt;
    let mut pids = vec![0i32; 1 << 16];
    let bytes = std::mem::size_of_val(&pids[..]) as libc::c_int;
    // SAFETY: the buffer is `bytes` long.
    let n = unsafe { libc::proc_listallpids(pids.as_mut_ptr().cast(), bytes) };
    if n <= 0 {
        return true;
    }
    pids.truncate(n as usize);
    let programs: Vec<_> = programs.iter().map(|p| crate::paths::real(p)).collect();
    let mut path = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    pids.into_iter().any(|pid| {
        // SAFETY: the buffer is as long as it says.
        let n = unsafe { libc::proc_pidpath(pid, path.as_mut_ptr().cast(), path.len() as u32) };
        let n = usize::try_from(n).unwrap_or(0);
        let run = std::path::PathBuf::from(std::ffi::OsString::from_vec(path[..n].to_vec()));
        n > 0 && programs.contains(&run)
    })
}

/// When process `pid` started: on Linux, `/proc/PID/stat`'s start time, in clock ticks after the
/// boot, after `/proc/stat`'s boot time; None off Linux.
#[cfg(target_os = "linux")]
pub fn started(pid: i32) -> Option<std::time::SystemTime> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The second field, the program's name, is in parentheses and may hold spaces and
    // parentheses: the fields after it follow its last `)`, the start time 20th of them.
    let (_, after) = stat.rsplit_once(')')?;
    let ticks: u64 = after.split_whitespace().nth(19)?.parse().ok()?;
    let boot: u64 = std::fs::read_to_string("/proc/stat")
        .ok()?
        .lines()
        .find_map(|l| l.strip_prefix("btime "))?
        .trim()
        .parse()
        .ok()?;
    // SAFETY: sysconf has no preconditions.
    let hz = u64::try_from(unsafe { libc::sysconf(libc::_SC_CLK_TCK) })
        .ok()
        .filter(|&h| h > 0)?;
    let nanos = u64::try_from(u128::from(ticks) * 1_000_000_000 / u128::from(hz)).ok()?;
    Some(
        std::time::UNIX_EPOCH
            + std::time::Duration::from_secs(boot)
            + std::time::Duration::from_nanos(nanos),
    )
}

#[cfg(not(target_os = "linux"))]
pub fn started(_pid: i32) -> Option<std::time::SystemTime> {
    None
}

/// Whether process `pid` may be the QEMU that writes the pid file its command line names: any
/// process here, whose program [`cmdline`] does not tell apart.
pub fn may_be_qemu(_pid: i32) -> bool {
    true
}

/// Runs `cmd` detached, its standard input empty and its output and errors into `log`, and
/// returns once it runs: in a session of its own, so closing the terminal does not end it, and
/// reparented away from this process by a double fork, so a process that stays open never holds
/// it as a zombie once it exits. The first fork's child sends this process the pid of the second,
/// which runs `cmd`, before it exits, so the [`Detached`] it returns tells when `cmd` ends.
///
/// On macOS `cmd` gets only the descriptors that this process was given for it (`GIVEN`). macOS makes
/// a pipe or a socket first and has it close on exec after, and a fork in between, beside a thread
/// that starts a program or asks a QEMU, would leave `cmd` a copy. The thread would then see no end
/// of its pipe for as long as `cmd` runs: for a QEMU, until its VM is off.
pub fn spawn_detached(mut cmd: Command, log: std::fs::File) -> io::Result<Detached> {
    use std::io::Read;
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;
    cmd.stdin(std::process::Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    // Both ends close on exec, so `cmd` holds neither.
    let (mut pids, tell) = std::io::pipe()?;
    let fd = tell.as_raw_fd();
    #[cfg(target_os = "macos")]
    let given = GIVEN.get().map_or(&[][..], Vec::as_slice);
    // SAFETY: only reads this process's limit.
    #[cfg(target_os = "macos")]
    let end = unsafe { libc::getdtablesize() };
    // SAFETY: only async-signal-safe calls between fork and exec: setsid, fork, fcntl, write, _exit.
    unsafe {
        cmd.pre_exec(move || {
            if libc::setsid() < 0 {
                return Err(io::Error::last_os_error());
            }
            match libc::fork() {
                -1 => Err(io::Error::last_os_error()),
                0 => {
                    // One that is not open is left at that.
                    #[cfg(target_os = "macos")]
                    for fd in (3..end).filter(|fd| !given.contains(fd)) {
                        libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
                    }
                    Ok(())
                }
                pid => {
                    let b = pid.to_ne_bytes();
                    libc::write(fd, b.as_ptr().cast(), b.len());
                    libc::_exit(0)
                }
            }
        });
    }
    let first = cmd.spawn()?;
    // With this end closed, a pipe the first child wrote no pid to reads empty once it has exited.
    drop(tell);
    let mut b = [0; 4];
    let pid = pids.read_exact(&mut b).ok().map(|_| i32::from_ne_bytes(b));
    Ok(Detached { pid, first })
}

/// The descriptors past the first three that whoever started this process gave it, by their numbers
/// ([`note_given`]): a shell's `3<file`, for a QEMU that one of the VM's extra arguments tells of it.
#[cfg(target_os = "macos")]
static GIVEN: std::sync::OnceLock<Vec<std::os::fd::RawFd>> = std::sync::OnceLock::new();

/// Notes which descriptors this process was given, for [`spawn_detached`] to pass on: those open
/// that do not close on exec. Called as the process starts, as one that a thread of its own makes
/// can look the same for a moment.
#[cfg(target_os = "macos")]
pub fn note_given() {
    // SAFETY: F_GETFD only reads a descriptor's flags, and says where there is none.
    let stays = |fd: i32| unsafe { libc::fcntl(fd, libc::F_GETFD) } & libc::FD_CLOEXEC == 0;
    GIVEN.get_or_init(|| {
        let open = std::fs::read_dir("/dev/fd").into_iter().flatten().flatten();
        open.filter_map(|e| e.file_name().to_str()?.parse().ok())
            .filter(|fd| *fd > 2 && stays(*fd))
            .collect()
    });
}

/// A process [`spawn_detached`] ran.
pub struct Detached {
    /// Its pid, where the first fork's child sent it.
    pid: Option<i32>,
    /// The first fork's child, whose session and process group it runs in. It has exited, or is
    /// about to, and is not collected before this drops: until then the system gives its pid, the
    /// group's number, to no other process.
    first: std::process::Child,
}

impl Drop for Detached {
    fn drop(&mut self) {
        #[expect(clippy::disallowed_methods, reason = "it forks and ends")]
        let _ = self.first.wait();
    }
}

impl Detached {
    /// Kills it and what it started, but for what left its process group.
    pub fn end_all(&self) {
        // SAFETY: a plain signal, to a group that is still its own: its first process is not
        // collected.
        unsafe { libc::kill(-self.first.id().cast_signed(), libc::SIGKILL) };
    }

    /// Whether it has ended: no process has its pid, or, on Linux, the process is a zombie its
    /// new parent has not collected yet. Never where its pid did not come.
    ///
    /// A pid that the process's new parent has collected, and that the system has given to
    /// another process since, reads as not ended: a start then waits for QEMU's pid file as long
    /// as for one that runs (`START_WAIT`, in `crate::runtime`), and never takes a QEMU that runs
    /// for one that exited.
    pub fn ended(&self) -> bool {
        self.pid.is_some_and(|p| gone(p) || zombie(p))
    }

    /// Whether [`Self::ended`] can tell: its pid came.
    pub fn watched(&self) -> bool {
        self.pid.is_some()
    }

    /// Whether `pid` may be its pid: it is, or its own did not come.
    pub fn may_be(&self, pid: i32) -> bool {
        self.pid.is_none_or(|p| p == pid)
    }
}

/// Whether process `pid` has ended and waits, a zombie, for its parent to collect it: its state
/// in `/proc/PID/stat`, the field after its name in parentheses, is `Z`.
#[cfg(target_os = "linux")]
fn zombie(pid: i32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| {
        s.rsplit_once(')')
            .is_some_and(|(_, rest)| rest.trim_start().starts_with('Z'))
    })
}

/// Whether process `pid` is a zombie: not told here, where a process that ended counts as ended
/// once its parent has collected it ([`gone`]).
#[cfg(not(target_os = "linux"))]
fn zombie(_pid: i32) -> bool {
    false
}

/// How long a stop waits for QEMU to end after QMP's `quit` before it ends it (`ENDS`): QEMU's
/// bounded exit ([`super::qemu_exit_bound`]) with [`QEMU_EXIT_MEASURED`], 18.95 s, rounded up to
/// the second: 19 s. The same on macOS, whose QEMU waits as Linux's at its exit, and where
/// neither the flush nor the exit is measured.
pub const QUIT_WAIT: std::time::Duration =
    whole_seconds_up(super::qemu_exit_bound(QEMU_EXIT_MEASURED));

/// `d` rounded up to the whole second.
const fn whole_seconds_up(d: std::time::Duration) -> std::time::Duration {
    if d.subsec_nanos() == 0 {
        d
    } else {
        std::time::Duration::from_secs(d.as_secs().saturating_add(1))
    }
}

/// The longest QEMU took to end on Linux, from the guest's shutdown to the process's end: the
/// rest of QEMU's exit past its bounded waits ([`super::qemu_exit_bound`]). **Measured** on a
/// Radeon 780M, 2026-11-20: 0.44 s, a macOS 26.7.2 guest stopped after Apple's browser ran a
/// WebGL page. Not measured on macOS hosts.
pub const QEMU_EXIT_MEASURED: std::time::Duration = std::time::Duration::from_millis(440);

const _: () = assert!(super::covers_qemu_exit(QUIT_WAIT, QEMU_EXIT_MEASURED));

/// The ways a stop ends a QEMU that QMP's `quit` did not, in order: SIGTERM, which QEMU takes as a
/// `quit`, then SIGKILL.
pub const ENDS: &[super::End] = &[
    super::End {
        send: sigterm,
        said: "powered off (SIGTERM)",
        quits: true,
    },
    super::End {
        send: sigkill,
        said: "killed (SIGKILL)",
        quits: false,
    },
];

fn sigterm(p: &Held) {
    p.signal(libc::SIGTERM);
}

fn sigkill(p: &Held) {
    p.signal(libc::SIGKILL);
}

/// Runs `cmd` in this process's place; returns only why it could not.
pub fn exec(mut cmd: Command) -> io::Error {
    use std::os::unix::process::CommandExt;
    cmd.exec()
}

/// The command that runs the install script `script`, scripts/install-ctl.sh: `bash`, from PATH,
/// as its `#!/usr/bin/env bash` would. The install records no shell here.
pub fn install_script(_shell: &Path, script: &Path) -> Result<Command> {
    let mut c = Command::new("bash");
    c.arg(script);
    Ok(c)
}

/// Both: the one backend a VM's sound differs on by the host's devices, DirectSound, is Windows'
/// ([`crate::qemu::input_apart`]).
pub fn sound_devices() -> super::SoundDevices {
    super::SoundDevices {
        output: true,
        input: true,
    }
}

/// Nothing: on Windows this keeps an MSYS2 program from expanding wildcards in the arguments
/// reims-ctl gives it, which a Unix program never does itself.
pub fn no_glob(_c: &mut Command) {}

/// Nothing: macOS and Linux replace a running program's file like any other, and the installer
/// sets no program aside here (`update::remove_set_aside`).
pub fn remove_set_aside_programs() {}

/// Nothing: on Windows this gives the console back the modes [`keep_console_modes`] found, which
/// a program run on it can leave changed. A terminal here has no console modes.
pub struct ConsoleModes;

/// [`ConsoleModes`]: nothing to keep.
pub fn keep_console_modes() -> ConsoleModes {
    ConsoleModes
}

/// Nothing: on Windows this turns on the console's processing of line ends and escape sequences,
/// which a program run on it before may have left off. A terminal here has no console modes.
pub fn console_for_drawing() {}

/// Runs `cmd` in the terminal to its end, as system(3) runs a command: Ctrl+C and Ctrl+\ reach
/// the terminal's whole foreground process group, so this process ignores them until `cmd`
/// exits, and `cmd` gets them as it would from a shell.
pub fn run_in_terminal(mut cmd: Command) -> io::Result<ExitStatus> {
    use std::os::unix::process::CommandExt;
    // SAFETY: only signal, which is async-signal-safe, between fork and exec.
    unsafe {
        cmd.pre_exec(|| {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::signal(libc::SIGQUIT, libc::SIG_DFL);
            Ok(())
        });
    }
    // SAFETY: dispositions set to ignore, then back to what they were.
    let (int, quit) = unsafe {
        (
            libc::signal(libc::SIGINT, libc::SIG_IGN),
            libc::signal(libc::SIGQUIT, libc::SIG_IGN),
        )
    };
    #[expect(clippy::disallowed_methods, reason = "a person ends it")]
    let status = cmd.status();
    unsafe {
        libc::signal(libc::SIGINT, int);
        libc::signal(libc::SIGQUIT, quit);
    }
    status
}

/// Discards what the terminal sent on stdin that was not read yet.
pub fn flush_input() {
    // SAFETY: tcflush only discards stdin's queued input.
    unsafe { libc::tcflush(0, libc::TCIFLUSH) };
}

/// While it lives, [`read_terminal`] reads what the terminal sends as the terminal sent it, as
/// stdin always gives it here.
pub struct TerminalAnswers;

/// [`TerminalAnswers`], from now.
pub fn terminal_answers() -> TerminalAnswers {
    TerminalAnswers
}

/// Reads what the terminal on stdin sends into `buf`, waiting at most `timeout` for it: Ok(0)
/// where it sent nothing in that time, or stdin ended or could not be read; the wait's error,
/// [`io::ErrorKind::Interrupted`] where a signal cut it short.
pub fn read_terminal(buf: &mut [u8], timeout: std::time::Duration) -> io::Result<usize> {
    let mut pfd = libc::pollfd {
        fd: 0,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one pollfd, for stdin.
    let n = unsafe { libc::poll(&mut pfd, 1, timeout.as_millis().max(1) as libc::c_int) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    if n == 0 {
        return Ok(0);
    }
    // SAFETY: buf holds its length in bytes.
    let r = unsafe { libc::read(0, buf.as_mut_ptr().cast(), buf.len()) };
    Ok(r.max(0) as usize)
}

/// The space the file `m` describes takes on its file system: its 512-byte blocks, fewer than
/// its length where it is sparse.
pub fn allocated(m: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt as _;
    m.blocks() * 512
}

/// The space the file at `p` takes on its file system, its holes left out ([`allocated`]).
pub fn bytes_on_disk(p: &Path) -> io::Result<u64> {
    std::fs::metadata(p).map(|m| allocated(&m))
}

/// Makes `link` lead to the directory `to`, beside it, in place of what it led to: at no moment is
/// there none.
pub fn link_dir(to: &Path, link: &Path) -> io::Result<()> {
    let new = crate::record::beside(link);
    #[expect(
        clippy::disallowed_methods,
        reason = "the link is all it makes: where none can be, it says so"
    )]
    std::os::unix::fs::symlink(to.file_name().unwrap_or(to.as_os_str()), &new)?;
    super::rename_held(&new, link, super::HELD_FILE).inspect_err(|_| {
        let _ = std::fs::remove_file(&new);
    })
}

/// The bytes of the file at `p` that no other file shares, as the file system counts its
/// reflinks: the extents FIEMAP does not mark shared, as btrfs and XFS mark them (on a file
/// system that makes no reflinks, all of them); None where it answers no FIEMAP (tmpfs).
#[cfg(target_os = "linux")]
pub fn private_bytes(p: &Path) -> Option<u64> {
    use std::os::fd::AsRawFd;
    /// struct fiemap and struct fiemap_extent (linux/fiemap.h).
    #[repr(C)]
    struct Fiemap {
        start: u64,
        length: u64,
        flags: u32,
        mapped: u32,
        count: u32,
        reserved: u32,
        extents: [Extent; 256],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Extent {
        logical: u64,
        physical: u64,
        length: u64,
        reserved64: [u64; 2],
        flags: u32,
        reserved: [u32; 3],
    }
    /// _IOWR('f', 11, struct fiemap), the header of 32 bytes.
    const FS_IOC_FIEMAP: u64 = 0xc020_660b;
    const FIEMAP_FLAG_SYNC: u32 = 1;
    const FIEMAP_EXTENT_LAST: u32 = 1;
    const FIEMAP_EXTENT_SHARED: u32 = 0x2000;
    let f = std::fs::File::open(p).ok()?;
    let mut private = 0;
    let mut at = 0u64;
    loop {
        // SAFETY: all zeros is a valid Fiemap.
        let mut m: Box<Fiemap> = Box::new(unsafe { std::mem::zeroed() });
        m.start = at;
        m.length = u64::MAX - at;
        m.flags = FIEMAP_FLAG_SYNC;
        m.count = m.extents.len() as u32;
        // SAFETY: m is a struct fiemap with room for `count` extents, alive for the call.
        if unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_FIEMAP as _, &mut *m as *mut Fiemap) } != 0 {
            return None;
        }
        let got = &m.extents[..(m.mapped as usize).min(m.extents.len())];
        for e in got {
            if e.flags & FIEMAP_EXTENT_SHARED == 0 {
                private += e.length;
            }
        }
        match got.last() {
            Some(e) if e.flags & FIEMAP_EXTENT_LAST == 0 => at = e.logical + e.length,
            _ => return Some(private),
        }
    }
}

/// The bytes of the file at `p` that no other file shares, as APFS counts its clones: its private
/// size (getattrlist's ATTR_CMNEXT_PRIVATESIZE); None where the file system answers none.
#[cfg(target_os = "macos")]
pub fn private_bytes(p: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    #[repr(C, packed(4))]
    struct Answer {
        length: u32,
        returned: libc::attribute_set_t,
        private: libc::off_t,
    }
    let path = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut list = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: libc::ATTR_CMN_RETURNED_ATTRS,
        volattr: 0,
        dirattr: 0,
        fileattr: 0,
        forkattr: libc::ATTR_CMNEXT_PRIVATESIZE,
    };
    // SAFETY: all zeros is a valid Answer.
    let mut a: Answer = unsafe { std::mem::zeroed() };
    // SAFETY: path is NUL-terminated, and list and a are alive for the call, a of its size.
    let r = unsafe {
        libc::getattrlist(
            path.as_ptr(),
            (&mut list as *mut libc::attrlist).cast(),
            (&mut a as *mut Answer).cast(),
            std::mem::size_of::<Answer>(),
            libc::FSOPT_ATTR_CMN_EXTENDED,
        )
    };
    let returned = { a.returned };
    let private = { a.private };
    (r == 0 && returned.forkattr & libc::ATTR_CMNEXT_PRIVATESIZE != 0)
        .then(|| u64::try_from(private).ok())
        .flatten()
}

/// Whether `a` and `b`, which exist, are on one file system: the same device.
pub fn same_file_system(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(a), Ok(b)) => a.dev() == b.dev(),
        _ => false,
    }
}

/// Whether another process holds the file `p` open so that it can be neither deleted nor
/// replaced: never here, where a file's name is removed or replaced while processes hold it
/// open, and they keep the file they opened.
pub fn held_against_delete(_p: &Path) -> bool {
    false
}

/// Marks the file `p` as in use while the file returned lives, for [`marked_in_use`] in another
/// reims-ctl or this one: a shared lock (flock), which stops nothing else done with the file, and
/// which the OS lets go of however its holder ends. `None` where the file doesn't open, or its
/// file system takes no lock.
pub fn mark_in_use(p: &Path) -> Option<std::fs::File> {
    let f = std::fs::File::open(p).ok()?;
    f.try_lock_shared().ok()?;
    Some(f)
}

/// Whether a reims-ctl has the file `p` marked as in use ([`mark_in_use`]).
pub fn marked_in_use(p: &Path) -> bool {
    let held = |f| matches!(reims_restore::download::try_lock_let_go(&f), Ok(false));
    std::fs::File::open(p).is_ok_and(held)
}

/// The flag [`set_at_interrupt`] gave, for its signal handler.
static INTERRUPT_FLAG: std::sync::atomic::AtomicPtr<std::sync::atomic::AtomicBool> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// From now, Ctrl-C (SIGINT), SIGTERM and the terminal's close (SIGHUP, but where it is ignored,
/// as under nohup) set `flag`, and end the process no more. What it says from then on goes through
/// [`super::say`], as `println!` ends the process once the terminal is gone.
pub fn set_at_interrupt(flag: &'static std::sync::atomic::AtomicBool) {
    INTERRUPT_FLAG.store(
        std::ptr::from_ref(flag).cast_mut(),
        std::sync::atomic::Ordering::SeqCst,
    );
    // SAFETY: stop does only what a signal handler may.
    unsafe {
        libc::signal(libc::SIGINT, handler());
        libc::signal(libc::SIGTERM, handler());
    }
    at_hangup(handler());
}

/// The signal handler of [`set_at_interrupt`] and [`at_close_while`]. It loads, stores and swaps
/// atomics and calls dup2, all of which a signal handler may do.
extern "C" fn stop(signal: libc::c_int) {
    use std::sync::atomic::Ordering;
    if signal == libc::SIGINT && super::take_first_interrupt() {
        return;
    }
    let flag = INTERRUPT_FLAG.load(Ordering::SeqCst);
    // SAFETY: a null pointer, or the &'static flag set_at_interrupt stored.
    if let Some(flag) = unsafe { flag.as_ref() } {
        flag.store(true, Ordering::SeqCst);
    }
    if signal == libc::SIGINT || !CLOSE_WATCHED.load(Ordering::SeqCst) {
        return;
    }
    if signal == libc::SIGHUP {
        for (fd, stand_in) in (0..).zip(&STAND_INS) {
            let stand_in = stand_in.load(Ordering::SeqCst);
            if stand_in >= 0 {
                // SAFETY: at_close_while opened stand_in, for the process's life.
                unsafe { libc::dup2(stand_in, fd) };
            }
        }
    }
    CLOSED.store(true, Ordering::SeqCst);
}

/// [`stop`], as signal(2) takes it.
fn handler() -> libc::sighandler_t {
    stop as extern "C" fn(libc::c_int) as libc::sighandler_t
}

/// Whether an [`at_close_while`] guard lives.
static CLOSE_WATCHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What [`closed`] gives.
static CLOSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What [`stop`] puts in the place of stdin, stdout and stderr as the terminal closes; -1 for one
/// that is no terminal, which stays.
static STAND_INS: [std::sync::atomic::AtomicI32; 3] =
    [const { std::sync::atomic::AtomicI32::new(-1) }; 3];

/// While the guard lives, the terminal's close (SIGHUP, but where it is ignored, as under nohup)
/// and SIGTERM have [`closed`] say so in place of ending the process, which then ends what it does
/// as it would at its own quit. A closed terminal's stdin, stdout and stderr are replaced: stdin by
/// a pipe nothing is written to, as crossterm reads a stdin that has ended again and again and
/// never returns, and the other two by /dev/null, as `println!` and `eprintln!` end the process
/// where they can't write. Ctrl-C does what it did.
pub fn at_close_while() -> io::Result<AtClose> {
    use std::io::IsTerminal;
    use std::os::fd::{AsRawFd, IntoRawFd};
    use std::sync::atomic::Ordering;
    let null = std::fs::OpenOptions::new().write(true).open("/dev/null")?;
    let (empty, never_written) = io::pipe()?;
    // SAFETY: sets a flag of the pipe just made.
    if unsafe { libc::fcntl(empty.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // All three stay open for the process's life, as the handler may run while the guard drops.
    let _ = never_written.into_raw_fd();
    let (empty, null) = (empty.into_raw_fd(), null.into_raw_fd());
    let terminals = [
        (io::stdin().is_terminal(), empty),
        (io::stdout().is_terminal(), null),
        (io::stderr().is_terminal(), null),
    ];
    for (stand_in, (terminal, fd)) in STAND_INS.iter().zip(terminals) {
        stand_in.store(if terminal { fd } else { -1 }, Ordering::SeqCst);
    }
    CLOSED.store(false, Ordering::SeqCst);
    CLOSE_WATCHED.store(true, Ordering::SeqCst);
    // SAFETY: stop does only what a signal handler may.
    unsafe { libc::signal(libc::SIGTERM, handler()) };
    at_hangup(handler());
    Ok(AtClose(()))
}

/// Whether the terminal closed, or SIGTERM came, while an [`at_close_while`] guard lived.
pub fn closed() -> bool {
    CLOSED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Whether `e`, of a read or write of the terminal, says that it closed: EIO, which can come before
/// the signal that sets [`closed`].
pub fn says_closed(e: &io::Error) -> bool {
    e.raw_os_error() == Some(libc::EIO)
}

/// What [`at_close_while`] gives, which ends it as it drops.
pub struct AtClose(());

impl Drop for AtClose {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        CLOSE_WATCHED.store(false, Ordering::SeqCst);
        if INTERRUPT_FLAG.load(Ordering::SeqCst).is_null() {
            // SAFETY: SIG_DFL is always a valid disposition.
            unsafe { libc::signal(libc::SIGTERM, libc::SIG_DFL) };
            at_hangup(libc::SIG_DFL);
        }
    }
}

/// Has the terminal's close (SIGHUP) do `action`, but where it is ignored.
fn at_hangup(action: libc::sighandler_t) {
    // SAFETY: action is SIG_DFL or stop, which does only what a signal handler may.
    unsafe {
        if libc::signal(libc::SIGHUP, action) == libc::SIG_IGN {
            libc::signal(libc::SIGHUP, libc::SIG_IGN);
        }
    }
}

/// From now, the terminal's close (SIGHUP) and SIGTERM, as when the person logs out, end this
/// process no more: it finishes what it does first.
pub fn outlive_the_session() {
    // SAFETY: SIG_IGN is always a valid disposition.
    unsafe {
        libc::signal(libc::SIGHUP, libc::SIG_IGN);
        libc::signal(libc::SIGTERM, libc::SIG_IGN);
    }
}

/// Ctrl-C (SIGINT), SIGTERM and the terminal's close set `flag` while the guard lives
/// ([`set_at_interrupt`]), and then do what they did before: set the flag an earlier
/// [`set_at_interrupt`] gave, or end the process; under [`at_close_while`], SIGTERM and the
/// terminal's close do that too, throughout.
pub fn at_interrupt_while(flag: &'static std::sync::atomic::AtomicBool) -> AtInterrupt {
    let before = INTERRUPT_FLAG.load(std::sync::atomic::Ordering::SeqCst);
    set_at_interrupt(flag);
    AtInterrupt { before }
}

/// What [`at_interrupt_while`] puts back as it drops.
pub struct AtInterrupt {
    before: *mut std::sync::atomic::AtomicBool,
}

impl Drop for AtInterrupt {
    fn drop(&mut self) {
        INTERRUPT_FLAG.store(self.before, std::sync::atomic::Ordering::SeqCst);
        if self.before.is_null() {
            let at_close = if CLOSE_WATCHED.load(std::sync::atomic::Ordering::SeqCst) {
                handler()
            } else {
                libc::SIG_DFL
            };
            // SAFETY: SIG_DFL is always a valid disposition, and stop does only what a signal
            // handler may.
            unsafe {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                libc::signal(libc::SIGTERM, at_close);
            }
            at_hangup(at_close);
        }
    }
}

/// Whether the system's loader finds the library `name` and opens it; it then stays open.
#[cfg(target_os = "linux")]
pub fn loads(name: &str) -> bool {
    let Ok(name) = std::ffi::CString::new(name) else {
        return false;
    };
    // SAFETY: the name is NUL-terminated, and the libraries asked for are a desktop's own, whose
    // initialisers every program with a window there runs.
    !unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY) }.is_null()
}

/// The version of glibc this system has; None on a system without one.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn glibc() -> Option<(u32, u32)> {
    // SAFETY: takes nothing, and gives a NUL-terminated string that lives as long as glibc.
    let version = unsafe { std::ffi::CStr::from_ptr(libc::gnu_get_libc_version()) };
    crate::install::version(version.to_str().ok()?)
}

/// The version of glibc this system has: it has none.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn glibc() -> Option<(u32, u32)> {
    None
}

/// The Windows Hypervisor Platform's answer: none, as no other OS has it.
pub fn whpx_present() -> Option<bool> {
    None
}

/// The Wi-Fi adapters Windows' Wi-Fi service lists: none, as no other OS has it.
pub fn wifi_adapters() -> Result<u32, u32> {
    Ok(0)
}

/// How each of them stands: none, as no other OS has it.
pub fn wifi_states() -> Result<Vec<i32>, u32> {
    Ok(Vec::new())
}

/// Whether Windows' location is on, without which it shows programs no Wi-Fi networks: no other OS
/// asks for it.
pub fn wifi_location() -> Option<bool> {
    None
}

/// The number of Windows' build: none, as this is another OS.
pub fn windows_build() -> Option<u32> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program that runs detached keeps no pipe that another thread was just making, which that
    /// thread would wait on until the program ends, and does get the descriptor that this process
    /// was given for it. The test runs itself again with one.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_detached_program_gets_what_it_was_given_and_no_pipe_in_the_making() {
        use std::io::Read;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        const CHILD: &str = "REIMS_CTL_TEST_GIVEN";
        if let Some(given) = std::env::var_os(CHILD) {
            note_given();
            let env = crate::testenv::Env::new("detached-given");
            let (mut ends, read) = ([0; 2], env.root.join("read"));
            // SAFETY: pipe fills the two descriptors, which these then own. They stay open on exec,
            // as std's are until it has them close.
            let (ours, theirs) = unsafe {
                assert_eq!(libc::pipe(ends.as_mut_ptr()), 0);
                (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1]))
            };
            let mut cmd = Command::new("/bin/sh");
            cmd.args([
                "-c",
                "cat <&\"$1\" >\"$0.new\"; mv \"$0.new\" \"$0\"; exec sleep 60",
            ]);
            cmd.arg(&read).arg(given);
            let log = std::fs::File::create(env.root.join("log")).unwrap();
            let detached = spawn_detached(cmd, log).unwrap();
            drop(theirs);
            let mut end = libc::pollfd {
                fd: ours.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: one pollfd, alive for the call.
            let ended = unsafe { libc::poll(&mut end, 1, 10_000) } == 1;
            let got = crate::work::until(std::time::Duration::from_secs(10), || read.exists());
            let runs = !detached.ended();
            // SAFETY: a signal to the program this test started, which runs for a minute.
            unsafe { libc::kill(detached.pid.unwrap(), libc::SIGKILL) };
            assert!(runs, "it ended by itself");
            assert!(ended, "it holds the pipe");
            let mut left = Vec::new();
            std::fs::File::from(ours).read_to_end(&mut left).unwrap();
            assert_eq!(left, b"");
            let log = std::fs::read_to_string(env.root.join("log")).unwrap();
            assert!(got, "it read nothing: {log}");
            assert_eq!(std::fs::read_to_string(&read).unwrap(), "given", "{log}");
            return;
        }
        let env = crate::testenv::Env::new("detached-gives");
        let file = env.root.join("file");
        std::fs::write(&file, "given").unwrap();
        let file = std::fs::File::open(&file).unwrap();
        // SAFETY: dup gives a descriptor of its own, one that stays open on exec.
        let given = unsafe {
            let fd = libc::dup(file.as_raw_fd());
            assert!(fd > 2, "{}", io::Error::last_os_error());
            OwnedFd::from_raw_fd(fd)
        };
        let name = "a_detached_program_gets_what_it_was_given_and_no_pipe_in_the_making";
        let ran = Command::new(std::env::current_exe().unwrap())
            .args([
                &format!("os::unix::tests::{name}"),
                "--exact",
                "--test-threads=1",
            ])
            .env(CHILD, given.as_raw_fd().to_string())
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&ran.stdout);
        assert!(ran.status.success(), "{said}");
        assert!(said.contains("1 passed"), "{said}");
    }

    /// The number of a detached program's process group stays its own after the program and all
    /// else in the group have ended, for as long as `end_all` can signal it: given to another
    /// group meanwhile, it would have that one killed.
    #[test]
    fn a_detached_program_s_group_is_its_own_until_nothing_can_signal_it() {
        let env = crate::testenv::Env::new("detached-group");
        let log = std::fs::File::create(env.root.join("log")).unwrap();
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "exit 0"]);
        let detached = spawn_detached(cmd, log).unwrap();
        let ended = crate::work::until(std::time::Duration::from_secs(10), || detached.ended());
        assert!(ended);
        let first = detached.first.id();
        // The first child, exited and not collected, which this look leaves so.
        let kept = || {
            // SAFETY: waitid fills the siginfo, plain data, and WNOWAIT collects nothing.
            unsafe {
                let mut info: libc::siginfo_t = std::mem::zeroed();
                let how = libc::WEXITED | libc::WNOWAIT;
                libc::waitid(libc::P_PID, first, &mut info, how) == 0
            }
        };
        assert!(kept(), "its number is free for another group");
        detached.end_all();
        assert!(kept(), "its number is free for another group");
        drop(detached);
        assert!(!kept(), "it stays a zombie");
    }

    /// The first Ctrl-C under [`super::super::first_interrupt_while`] sets its flag alone; the
    /// next one sets the other, as SIGTERM does at once and a Ctrl-C does without that guard.
    #[test]
    fn the_first_ctrl_c_gives_up_one_step_and_the_next_the_rest() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static FIRST: AtomicBool = AtomicBool::new(false);
        static REST: AtomicBool = AtomicBool::new(false);
        // Held against the other tests that take the signals.
        let _env = crate::testenv::Env::new("first-interrupt");
        let _rest = at_interrupt_while(&REST);
        // SAFETY: the handler above takes both signals.
        let raise = |signal| unsafe { libc::raise(signal) };
        let set = || [&FIRST, &REST].map(|f| f.swap(false, Ordering::SeqCst));
        let first = crate::os::first_interrupt_while(&FIRST);
        raise(libc::SIGINT);
        assert!(FIRST.load(Ordering::SeqCst) && !REST.load(Ordering::SeqCst));
        raise(libc::SIGINT);
        assert_eq!(set(), [true, true]);
        raise(libc::SIGTERM);
        assert_eq!(set(), [false, true]);
        drop(first);
        raise(libc::SIGINT);
        assert_eq!(set(), [false, true]);
    }

    /// A process held as it ran gets the signals, and one that has its pid once it ended gets none:
    /// here a second child, as the system gives a pid out again when it pleases.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_signal_reaches_no_other_process_that_has_the_pid_later() {
        let sleeper = || {
            let mut sleep = std::process::Command::new("sleep");
            sleep.arg("60").spawn().unwrap()
        };
        let (mut held, mut other) = (sleeper(), sleeper());
        let mut to = Held::of(held.id() as i32);
        assert!(to.keeps() && to.alive());
        sigkill(&to);
        held.wait().unwrap();
        to.pid = other.id() as i32;
        assert!(!to.alive());
        for end in ENDS {
            (end.send)(&to);
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
        let ended = other.try_wait().unwrap();
        let _ = other.kill();
        let _ = other.wait();
        assert!(ended.is_none(), "{ended:?}");
    }

    /// The terminal's close sets the flag while the guard lives and ends the process again after
    /// it; where it was ignored before, as under nohup, it stays ignored throughout.
    #[test]
    fn a_closed_terminal_interrupts_but_where_it_is_ignored() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static FLAG: AtomicBool = AtomicBool::new(false);
        // Held against the other tests that take the signals.
        let _env = crate::testenv::Env::new("hangup");
        let hangup = || {
            // SAFETY: a null action only reads the signal's, into a structure of its own.
            unsafe {
                let mut now: libc::sigaction = std::mem::zeroed();
                assert_eq!(libc::sigaction(libc::SIGHUP, std::ptr::null(), &mut now), 0);
                now.sa_sigaction
            }
        };
        // SAFETY: SIG_DFL is always a valid disposition.
        let before = unsafe { libc::signal(libc::SIGHUP, libc::SIG_DFL) };
        let guard = at_interrupt_while(&FLAG);
        assert!(![libc::SIG_DFL, libc::SIG_IGN].contains(&hangup()));
        // SAFETY: the handler above takes it.
        unsafe { libc::raise(libc::SIGHUP) };
        assert!(FLAG.load(Ordering::SeqCst));
        drop(guard);
        assert_eq!(hangup(), libc::SIG_DFL);
        // SAFETY: SIG_IGN is always a valid disposition.
        unsafe { libc::signal(libc::SIGHUP, libc::SIG_IGN) };
        let guard = at_interrupt_while(&FLAG);
        assert_eq!(hangup(), libc::SIG_IGN);
        drop(guard);
        assert_eq!(hangup(), libc::SIG_IGN);
        // SAFETY: the disposition the test found.
        unsafe { libc::signal(libc::SIGHUP, before) };
    }

    /// Under [`at_close_while`], SIGTERM says the interface is closed, during a start's compaction
    /// too, which it stops, and after one; without either it ends the process again.
    #[test]
    fn a_compactions_interrupts_leave_the_interfaces_close_watched() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static FLAG: AtomicBool = AtomicBool::new(false);
        // Held against the other tests that take the signals.
        let _env = crate::testenv::Env::new("closed");
        let does = |signal| {
            // SAFETY: a null action only reads the signal's, into a structure of its own.
            unsafe {
                let mut now: libc::sigaction = std::mem::zeroed();
                assert_eq!(libc::sigaction(signal, std::ptr::null(), &mut now), 0);
                now.sa_sigaction
            }
        };
        // SAFETY: SIG_DFL is always a valid disposition.
        let before = unsafe { libc::signal(libc::SIGHUP, libc::SIG_DFL) };
        // SAFETY: the handler takes it; its default would end the test, which then failed.
        let terminate = || unsafe { libc::raise(libc::SIGTERM) };
        let at_close = at_close_while().unwrap();
        assert!(!closed());
        let compaction = at_interrupt_while(&FLAG);
        terminate();
        assert!(closed() && FLAG.swap(false, Ordering::SeqCst));
        drop(compaction);
        CLOSED.store(false, Ordering::SeqCst);
        terminate();
        assert!(closed() && !FLAG.load(Ordering::SeqCst));
        assert_eq!(does(libc::SIGHUP), handler());
        assert_eq!(does(libc::SIGINT), libc::SIG_DFL);
        drop(at_close);
        CLOSED.store(false, Ordering::SeqCst);
        assert_eq!(
            [libc::SIGTERM, libc::SIGHUP].map(does),
            [libc::SIG_DFL, libc::SIG_DFL]
        );
        // SAFETY: the disposition the test found.
        unsafe { libc::signal(libc::SIGHUP, before) };
    }

    /// A VPN alone and link-local addresses alone are networks; the loopback, an interface with no
    /// link and one with no address are not.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_vpn_or_a_link_local_address_alone_is_a_network() {
        use libc::{AF_INET, AF_INET6, AF_PACKET};
        use libc::{IFF_BROADCAST, IFF_LOOPBACK, IFF_NOARP, IFF_POINTOPOINT, IFF_RUNNING, IFF_UP};
        let on = IFF_UP | IFF_RUNNING;
        for (flags, family, network, what) in [
            (
                on | IFF_BROADCAST,
                Some(AF_INET),
                true,
                "Ethernet, or an address of 169.254/16",
            ),
            (
                on | IFF_BROADCAST,
                Some(AF_INET6),
                true,
                "IPv6, or an address of fe80::/10",
            ),
            (
                on | IFF_POINTOPOINT | IFF_NOARP,
                Some(AF_INET),
                true,
                "a VPN's tunnel",
            ),
            (on | IFF_LOOPBACK, Some(AF_INET), false, "the loopback"),
            (
                IFF_UP | IFF_BROADCAST,
                Some(AF_INET),
                false,
                "a bridge with nothing on it",
            ),
            (
                IFF_BROADCAST,
                Some(AF_INET),
                false,
                "an interface that is down",
            ),
            (
                on | IFF_BROADCAST,
                Some(AF_PACKET),
                false,
                "a hardware address",
            ),
            (on | IFF_POINTOPOINT, None, false, "no address"),
        ] {
            assert_eq!(
                super::is_network(flags as libc::c_uint, family),
                network,
                "{what}"
            );
        }
    }

    /// The memory a Linux host has available is read from `MemAvailable` as the kernel writes it.
    #[test]
    fn available_memory_is_read_from_meminfo() {
        let env = crate::testenv::Env::new("meminfo");
        let file = env.root.join("meminfo");
        assert_eq!(mem_available_mib(&file), None);
        std::fs::write(
            &file,
            "MemTotal:       32000000 kB\nMemFree:         1000000 kB\nMemAvailable:    3145728 kB\n",
        )
        .unwrap();
        assert_eq!(mem_available_mib(&file), Some(3072));
    }
}
