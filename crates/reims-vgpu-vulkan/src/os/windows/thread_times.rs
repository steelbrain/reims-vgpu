//! The process's threads for the pacing line (`crate::pacing`), read at a host's ask: a ToolHelp
//! snapshot of the system's threads (`CreateToolhelp32Snapshot`, `Thread32First`, `Thread32Next`)
//! names those of the process; each is opened for its limited information (`OpenThread`,
//! `THREAD_QUERY_LIMITED_INFORMATION`), its kernel and user time read (`GetThreadTimes`, in 100 ns
//! units) and its name (`GetThreadDescription`, which `std` and QEMU set whole).

use windows_sys::Win32::Foundation::{
    CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE, LocalFree,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThread, GetThreadDescription, GetThreadTimes, OpenThread,
    THREAD_QUERY_LIMITED_INFORMATION,
};

use crate::pacing::ThreadTime;

/// Each live thread of the process: its ID, name and CPU time (the module doc). A thread that
/// cannot be opened (it ended as it was read) is left out.
pub(crate) fn thread_times() -> Vec<ThreadTime> {
    // SAFETY: plain calls; the snapshot is closed below.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snapshot == INVALID_HANDLE_VALUE || snapshot.is_null() {
        return Vec::new();
    }
    // SAFETY: takes nothing.
    let process = unsafe { GetCurrentProcessId() };
    let mut entry = THREADENTRY32 {
        dwSize: u32::try_from(size_of::<THREADENTRY32>()).unwrap_or(0),
        ..THREADENTRY32::default()
    };
    let mut threads = Vec::new();
    // SAFETY: the snapshot is live, and `entry` says its size.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process
            && let Some(thread) = read(entry.th32ThreadID)
        {
            threads.push(thread);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: the snapshot this made, closed once.
    unsafe { CloseHandle(snapshot) };
    threads
}

/// The CPU time of the calling thread, in nanoseconds (`GetThreadTimes`, which counts whole clock
/// ticks, 15.6 ms each); `None` where Windows does not say.
pub(crate) fn thread_cpu_ns() -> Option<u64> {
    // SAFETY: takes nothing, and answers the pseudo-handle of the calling thread.
    times(unsafe { GetCurrentThread() })
}

/// Thread `id`'s name and CPU time.
fn read(id: u32) -> Option<ThreadTime> {
    // SAFETY: a plain call; the handle is closed below.
    let handle = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id) };
    if handle.is_null() {
        return None;
    }
    let cpu_ns = times(handle);
    let name = description(handle);
    // SAFETY: the handle this opened, closed once.
    unsafe { CloseHandle(handle) };
    Some(ThreadTime {
        id: u64::from(id),
        name,
        cpu_ns: cpu_ns?,
    })
}

/// The kernel and user time of the thread `handle` opens, in nanoseconds.
fn times(handle: HANDLE) -> Option<u64> {
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: a live handle with THREAD_QUERY_LIMITED_INFORMATION, and live out-parameters.
    let ok = unsafe { GetThreadTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) };
    if ok == 0 {
        return None;
    }
    let units = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    Some(
        units(kernel)
            .saturating_add(units(user))
            .saturating_mul(100),
    )
}

/// The name of the thread `handle` opens (`GetThreadDescription`); empty where it has none.
fn description(handle: HANDLE) -> String {
    let mut wide: *mut u16 = std::ptr::null_mut();
    // SAFETY: a live handle with THREAD_QUERY_LIMITED_INFORMATION, and a live out-parameter.
    let result = unsafe { GetThreadDescription(handle, &mut wide) };
    if result < 0 || wide.is_null() {
        return String::new();
    }
    let mut units = Vec::new();
    loop {
        // SAFETY: the system's NUL-terminated string, read up to its NUL.
        let unit = unsafe { wide.add(units.len()).read() };
        if unit == 0 {
            break;
        }
        units.push(unit);
    }
    // SAFETY: the string the system allocated for the call, freed once.
    unsafe { LocalFree(wide.cast()) };
    String::from_utf16_lossy(&units)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The process's own threads are read: a named one by its name, its CPU time counted.
    #[test]
    fn the_process_s_threads_are_read() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("reims-vgpu.graphics-lane-0x40000001".to_owned())
            .spawn(move || {
                let mut spin = 0u64;
                for i in 0..50_000_000u64 {
                    spin = std::hint::black_box(spin.wrapping_add(i));
                }
                tx.send(()).unwrap();
                done_rx.recv().unwrap();
            })
            .unwrap();
        rx.recv().unwrap();
        let threads = thread_times();
        let lane = threads
            .iter()
            .find(|t| t.name == "reims-vgpu.graphics-lane-0x40000001")
            .unwrap();
        assert!(lane.cpu_ns > 0, "{threads:?}");
        done_tx.send(()).unwrap();
        thread.join().unwrap();
    }
}
