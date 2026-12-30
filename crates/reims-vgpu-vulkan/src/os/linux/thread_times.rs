//! The process's threads for the pacing line (`crate::pacing`): each one's CPU time and name, read
//! from `/proc/self/task` at a host's ask ([`thread_times`]), and the whole names of ours that
//! Linux cuts ([`keep_thread_name`]).
//!
//! - **CPU time**: `/proc/self/task/<tid>/schedstat`'s first field, the thread's time on a CPU in
//!   nanoseconds; where Linux keeps no scheduler statistics, `stat`'s `utime` and `stime`, in
//!   clock ticks (`sysconf(_SC_CLK_TCK)`).
//! - **Name**: Linux keeps 15 bytes of a thread's name (`comm`), so the library's threads named
//!   `reims-vgpu.graphics-…` all read `reims-vgpu.grap` there. A thread of ours whose name is
//!   longer keeps it here while it lives ([`keep_thread_name`], which it calls first): in a
//!   fixed table of [`SLOTS`] names of up to [`NAME_BYTES`] bytes, by its thread ID, its slot
//!   given back as the thread ends. A thread that finds the table full is named by its `comm`.

use std::cell::Cell;

use crate::core::sync::Mutex;
use crate::pacing::ThreadTime;

/// The names the table keeps at once.
const SLOTS: usize = 512;

/// The bytes of a name the table keeps; a longer one is cut there, on a character boundary.
const NAME_BYTES: usize = 48;

/// The bytes of a thread's name Linux keeps (`TASK_COMM_LEN` less its NUL).
const COMM_BYTES: usize = 15;

/// A thread's whole name, by its ID; ID 0 for a free slot.
#[derive(Clone, Copy)]
struct Slot {
    tid: i32,
    len: u8,
    name: [u8; NAME_BYTES],
}

impl Slot {
    const FREE: Slot = Slot {
        tid: 0,
        len: 0,
        name: [0; NAME_BYTES],
    };
}

/// The whole names kept.
static NAMES: Mutex<[Slot; SLOTS]> = Mutex::new([Slot::FREE; SLOTS]);

/// The calling thread's ID while its name is kept: its slot is given back as the thread ends.
struct Kept(Cell<i32>);

impl Drop for Kept {
    fn drop(&mut self) {
        let tid = self.0.get();
        if tid == 0 {
            return;
        }
        if let Some(slot) = NAMES.lock().iter_mut().find(|s| s.tid == tid) {
            *slot = Slot::FREE;
        }
    }
}

thread_local! {
    static KEPT: Kept = const { Kept(Cell::new(0)) };
}

/// The calling thread's ID.
fn gettid() -> i32 {
    // SAFETY: gettid takes nothing and cannot fail.
    unsafe { libc::gettid() }
}

/// The calling thread keeps its whole name, where Linux cuts it, until it ends (the module doc).
pub(crate) fn keep_thread_name() {
    if let Some(name) = std::thread::current().name() {
        keep_name(name);
    }
}

/// The destructor that gives the calling thread's whole name back is registered now, not as the
/// thread first keeps one.
pub(crate) fn register_thread_name() {
    KEPT.with(|_| ());
}

/// The calling thread takes `name` in place of the one it was started with, which Linux kept whole.
pub(crate) fn name_this_thread(name: &str) {
    if let Ok(cut) = std::ffi::CString::new(super::threads::kept_name(name)) {
        // SAFETY: the calling thread, and a name of 15 bytes at most that ends in a NUL.
        unsafe { libc::pthread_setname_np(libc::pthread_self(), cut.as_ptr()) };
    }
    keep_name(name);
}

/// The calling thread keeps `name`, its whole name, where Linux cuts it, until it ends: for a
/// thread whose `std` name is already cut (`super::threads`).
pub(crate) fn keep_name(name: &str) {
    if name.len() <= COMM_BYTES || KEPT.with(|k| k.0.get()) != 0 {
        return;
    }
    let mut end = name.len().min(NAME_BYTES);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    let bytes = name.as_bytes().get(..end).unwrap_or_default();
    let tid = gettid();
    let mut names = NAMES.lock();
    let Some(slot) = names.iter_mut().find(|s| s.tid == 0 || s.tid == tid) else {
        return;
    };
    slot.tid = tid;
    slot.len = u8::try_from(bytes.len()).unwrap_or(0);
    if let Some(into) = slot.name.get_mut(..bytes.len()) {
        into.copy_from_slice(bytes);
    }
    drop(names);
    KEPT.with(|k| k.0.set(tid));
}

/// The whole name thread `tid` keeps, where it keeps one.
fn kept_name(tid: i32) -> Option<String> {
    let names = NAMES.lock();
    let slot = names.iter().find(|s| s.tid == tid)?;
    let bytes = slot.name.get(..usize::from(slot.len))?;
    Some(String::from_utf8_lossy(bytes).into_owned())
}

/// Each live thread of the process: its ID, its name (its whole name where it kept one, else its
/// `comm`) and its CPU time (the module doc). A thread whose files are gone as they are read (it
/// ended) is left out.
pub(crate) fn thread_times() -> Vec<ThreadTime> {
    let Ok(dir) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    // SAFETY: sysconf takes a constant and reads nothing of ours.
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    let tick_ns = u64::try_from(ticks)
        .ok()
        .filter(|&t| t > 0)
        .map_or(10_000_000, |t| 1_000_000_000 / t);
    let mut threads = Vec::new();
    for entry in dir.flatten() {
        let Some(tid) = entry
            .file_name()
            .to_str()
            .and_then(|t| t.parse::<i32>().ok())
        else {
            continue;
        };
        let path = entry.path();
        let Ok(stat) = std::fs::read_to_string(path.join("stat")) else {
            continue;
        };
        let Some((comm, ticks)) = parse_stat(&stat) else {
            continue;
        };
        let on_cpu = std::fs::read_to_string(path.join("schedstat"))
            .ok()
            .and_then(|s| s.split_whitespace().next()?.parse::<u64>().ok());
        threads.push(ThreadTime {
            id: u64::from(tid.unsigned_abs()),
            name: kept_name(tid).unwrap_or_else(|| comm.to_owned()),
            cpu_ns: on_cpu.unwrap_or_else(|| ticks.saturating_mul(tick_ns)),
        });
    }
    threads
}

/// A thread's `stat` line: its `comm`, between the first `(` and the last `)` (a name may hold
/// either), and its `utime` and `stime` summed, fields 14 and 15.
fn parse_stat(stat: &str) -> Option<(&str, u64)> {
    let open = stat.find('(')?;
    let close = stat.rfind(')')?;
    let comm = stat.get(open + 1..close)?;
    // The fields after the name start at field 3, the state.
    let mut fields = stat.get(close + 1..)?.split_whitespace().skip(11);
    let utime: u64 = fields.next()?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    Some((comm, utime.saturating_add(stime)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stat line's name may hold spaces and parentheses; its times are fields 14 and 15.
    #[test]
    fn a_stat_line_gives_its_name_and_ticks() {
        let stat = "4242 (CPU 0/KVM) S 1 4242 4242 0 -1 4194624 1 0 0 0 1500 250 0 0 20 0 9 0";
        assert_eq!(parse_stat(stat), Some(("CPU 0/KVM", 1750)));
        let odd = "7 (a) b (c)) R 1 7 7 0 -1 0 0 0 0 0 3 4 0 0 20 0 1 0";
        assert_eq!(parse_stat(odd), Some(("a) b (c)", 7)));
        assert_eq!(parse_stat("7 (cut"), None);
    }

    /// A thread of ours with a name Linux cuts keeps its whole name while it lives, and gives its
    /// slot back as it ends; a short name keeps none.
    #[test]
    fn a_long_name_is_kept_while_its_thread_lives() {
        let name = "reims-vgpu.graphics-lane-0x40000001";
        let (tx, rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let thread = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                keep_thread_name();
                let tid = gettid();
                let seen = thread_times()
                    .into_iter()
                    .find(|t| t.id == u64::from(tid.unsigned_abs()));
                tx.send((tid, seen)).unwrap();
                done_rx.recv().unwrap();
            })
            .unwrap();
        let (tid, seen) = rx.recv().unwrap();
        let seen = seen.unwrap();
        assert_eq!(seen.name, name);
        assert_eq!(kept_name(tid).as_deref(), Some(name));
        done_tx.send(()).unwrap();
        thread.join().unwrap();
        assert_eq!(kept_name(tid), None);
        let short = std::thread::Builder::new()
            .name("m2v-submit".to_owned())
            .spawn(|| {
                keep_thread_name();
                kept_name(gettid())
            })
            .unwrap();
        assert_eq!(short.join().unwrap(), None);
    }

    /// The process's own threads are read, the calling one among them, its CPU time counted.
    #[test]
    fn the_process_s_threads_are_read() {
        let mut spin = 0u64;
        for i in 0..5_000_000u64 {
            spin = std::hint::black_box(spin.wrapping_add(i));
        }
        let tid = u64::from(gettid().unsigned_abs());
        let threads = thread_times();
        let me = threads.iter().find(|t| t.id == tid).unwrap();
        assert!(me.cpu_ns > 0, "{threads:?}");
    }
}
