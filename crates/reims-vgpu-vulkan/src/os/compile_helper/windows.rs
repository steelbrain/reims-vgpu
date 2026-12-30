//! A helper's watch on Windows: its private commit, a Job Object that ends it with the library's
//! process, an exception's end, and the host's memory and CPUs.

use std::ffi::c_void;
use std::io;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt as _;
use std::process::{Child, Command, ExitStatus};
use std::ptr::NonNull;

use windows_sys::Win32::Foundation::{
    CloseHandle, HANDLE, NTSTATUS, STATUS_ACCESS_VIOLATION, STATUS_BREAKPOINT,
    STATUS_HEAP_CORRUPTION, STATUS_ILLEGAL_INSTRUCTION, STATUS_IN_PAGE_ERROR,
    STATUS_INTEGER_DIVIDE_BY_ZERO, STATUS_STACK_BUFFER_OVERRUN, STATUS_STACK_OVERFLOW,
};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, K32QueryWorkingSetEx, PROCESS_MEMORY_COUNTERS,
    PROCESS_MEMORY_COUNTERS_EX, PSAPI_WORKING_SET_EX_BLOCK, PSAPI_WORKING_SET_EX_INFORMATION,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    ALL_PROCESSOR_GROUPS, CREATE_NO_WINDOW, GetActiveProcessorCount, GetCurrentProcess,
};

use crate::core::num::{ToU64 as _, ToUsize as _};
use crate::core::platform::os::vm::HostVm as _;

/// The most pages `QueryWorkingSetEx` is asked of at once: 16 MiB of 4 KiB pages.
const PAGES_ASKED: u64 = 4096;

/// The host's memory status; `None` where Windows does not say.
fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: a MEMORYSTATUSEX is plain data, which zero bytes make a valid one.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = u32::try_from(size_of::<MEMORYSTATUSEX>()).ok()?;
    // SAFETY: `status` is a MEMORYSTATUSEX whose length is set, as the call asks.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

/// The host's physical memory, in bytes; `None` where Windows does not say.
pub(super) fn host_memory() -> Option<u64> {
    memory_status().map(|status| status.ullTotalPhys)
}

/// What the host can give now, in bytes: its available physical memory, the free, zeroed and
/// standby pages; `None` where Windows does not say.
pub(super) fn free_memory() -> Option<u64> {
    memory_status().map(|status| status.ullAvailPhys)
}

/// [`free_memory`], which no cap of the process's own lowers here.
pub(super) use free_memory as available_memory;

/// What this process may still commit, in bytes: the least of what the system's commit limit,
/// its physical memory and page files, leaves, and a job's; `None` where Windows does not say.
pub(super) fn committable() -> Option<u64> {
    memory_status().map(|status| status.ullAvailPageFile)
}

/// How many bytes of `ranges` (each a host address and a length) are not resident in this
/// process, by `QueryWorkingSetEx`, page by page: what the guest takes as it touches them, or as
/// they come back from the page file. The guest's RAM is a section the page files back, charged
/// in full at its creation, which takes physical memory page by page as it is touched. A range it
/// cannot read counts as resident.
pub(super) fn unresident(ranges: &[(u64, u64)]) -> u64 {
    let page = crate::os::OsVm::new().page_size();
    let mut asked = Vec::new();
    let mut out = 0_u64;
    for &(host, length) in ranges {
        let end = host.saturating_add(length);
        let mut at = host - host % page;
        while at < end {
            let count = (end - at).div_ceil(page).min(PAGES_ASKED);
            asked.clear();
            asked.extend((0..count).map(|n| PSAPI_WORKING_SET_EX_INFORMATION {
                VirtualAddress: std::ptr::without_provenance_mut((at + n * page).to_usize()),
                VirtualAttributes: PSAPI_WORKING_SET_EX_BLOCK { Flags: 0 },
            }));
            let size = u32::try_from(size_of_val(asked.as_slice())).unwrap_or(0);
            // SAFETY: the pseudo-handle of this process, and a live buffer of `size` bytes, whose
            // attributes the call writes; it reads no memory at the addresses.
            let read = unsafe {
                K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), size)
            };
            if read != 0 {
                let not = (asked.iter())
                    // SAFETY: every form of the union is the same bits. The lowest is `Valid`.
                    .filter(|page| unsafe { page.VirtualAttributes.Flags } & 1 == 0)
                    .count();
                out = out.saturating_add(not.to_u64().saturating_mul(page));
            }
            at += count * page;
        }
    }
    out
}

/// The host's logical CPUs, in every processor group; `None` where Windows does not say.
pub(super) fn host_cpus() -> Option<u64> {
    // SAFETY: GetActiveProcessorCount takes a group number, and no pointer.
    let count = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
    (count > 0).then_some(u64::from(count))
}

/// Has the child run with no console window of its own, so a library's process with no console
/// (one started detached) shows none for its helper; its standard handles are the ones the
/// command names all the same. The Job Object ends it ([`Watched::new`]).
pub(super) fn prepare(command: &mut Command) {
    command.creation_flags(CREATE_NO_WINDOW);
}

/// Nothing: a write to a helper that has ended fails, and Windows raises no signal.
pub(super) fn mask_broken_pipes() {}

/// The helper's end comes with its parent's by the Job Object: nothing of the helper's is needed.
pub(super) fn watch_parent() -> io::Result<()> {
    Ok(())
}

/// The statuses an exception ends a process with ([`faulted`]).
const FAULTS: [NTSTATUS; 8] = [
    STATUS_ACCESS_VIOLATION,
    STATUS_IN_PAGE_ERROR,
    STATUS_ILLEGAL_INSTRUCTION,
    STATUS_INTEGER_DIVIDE_BY_ZERO,
    STATUS_STACK_OVERFLOW,
    STATUS_STACK_BUFFER_OVERRUN,
    STATUS_HEAP_CORRUPTION,
    STATUS_BREAKPOINT,
];

/// Whether a process that ended with `status` was ended by an exception: an access violation or
/// an in-page error, an illegal instruction, an integer division by zero, a stack overflow, a
/// fail-fast (`STATUS_STACK_BUFFER_OVERRUN`, which Rust's abort and the C runtime's buffer checks
/// end with), a heap corruption or a breakpoint.
pub(super) fn faulted(status: ExitStatus) -> bool {
    status.code().is_some_and(|code| FAULTS.contains(&code))
}

/// Nothing: Windows has no core-file limit of a process's own. Whether a crash leaves a dump is
/// Windows Error Reporting's, by the host's settings, which the helper leaves as they are.
pub(super) fn no_core_files() -> io::Result<()> {
    Ok(())
}

/// A running helper in a Job Object of its own, which kills it once the job's one handle, the
/// library's, closes: at the end of the watch, or of the library's process.
#[derive(Debug)]
pub(super) struct Watched {
    job: NonNull<c_void>,
    /// The child's handle, which outlives the watch (`run_watched` drops the watch first).
    process: HANDLE,
}

impl Watched {
    pub(super) fn new(child: &Child) -> io::Result<Watched> {
        // SAFETY: no attributes, and no name: a new job.
        let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        let job = NonNull::new(job).ok_or_else(io::Error::last_os_error)?;
        let watched = Watched {
            job,
            process: child.as_raw_handle(),
        };
        // SAFETY: a JOBOBJECT_EXTENDED_LIMIT_INFORMATION is plain data, which zero bytes make a
        // valid one: no limits.
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let size = u32::try_from(size_of_val(&limits)).map_err(io::Error::other)?;
        // SAFETY: the job is ours, and `limits` is the class's struct, of `size` bytes.
        let set = unsafe {
            SetInformationJobObject(
                job.as_ptr(),
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size,
            )
        };
        if set == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the job is ours, and the process handle the child's, which is open.
        if unsafe { AssignProcessToJobObject(job.as_ptr(), watched.process) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(watched)
    }

    /// Its private commit, in bytes (`PrivateUsage`).
    pub(super) fn footprint(&self) -> io::Result<u64> {
        // SAFETY: a PROCESS_MEMORY_COUNTERS_EX is plain data, which zero bytes make a valid one.
        let mut counters: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        let size =
            u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS_EX>()).map_err(io::Error::other)?;
        counters.cb = size;
        // SAFETY: the process handle is open, and `counters` the extended struct of `size` bytes,
        // which the call fills where `cb` names its size.
        let read = unsafe {
            K32GetProcessMemoryInfo(
                self.process,
                (&raw mut counters).cast::<PROCESS_MEMORY_COUNTERS>(),
                size,
            )
        };
        if read == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(u64::try_from(counters.PrivateUsage).unwrap_or(u64::MAX))
    }
}

impl Drop for Watched {
    /// Closes the job: a process still in it ends.
    fn drop(&mut self) {
        // SAFETY: the job handle is ours, closed once.
        unsafe { CloseHandle(self.job.as_ptr()) };
    }
}

/// Whether the process `pid` runs.
#[cfg(test)]
pub(super) fn alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject,
    };
    // SAFETY: a handle opened for waiting only, closed below.
    let process = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
    if process.is_null() {
        return false;
    }
    // SAFETY: the handle is open; a wait of 0 ms only looks.
    let ended = unsafe { WaitForSingleObject(process, 0) } == WAIT_OBJECT_0;
    // SAFETY: the handle is ours, closed once.
    unsafe { CloseHandle(process) };
    !ended
}
