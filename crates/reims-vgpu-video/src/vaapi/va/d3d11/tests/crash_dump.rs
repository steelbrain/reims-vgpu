//! A test process's minidump at a crash, on the Windows host: where `RVG_CRASH_DUMP_DIR` names a
//! directory, [`arm`] has an unhandled exception in the process write a minidump there, then lets
//! the process end as it would have, its exit code the exception's, so the test still fails. A
//! fault that a run alone does not repeat (an access violation inside a driver's DLL, say) then
//! leaves its faulting module and its threads' stacks to read. Unset or empty, nothing is armed.
//! A test diagnostic, not a gate of the library: the library never reads the variable.
//!
//! Not Windows Error Reporting's `LocalDumps`: the tests' processes run with
//! `SEM_NOGPFAULTERRORBOX`, which the shell the harness runs them under passes to every process
//! it starts, and WER makes no report for a process in that mode. **Read** on the Windows test
//! machine (2026-12-04, while a winleg's tests ran): Git's bash, cargo, cargo-nextest and the
//! test binary each at error mode 0x3; a test's access violation there (potluck job
//! m3-max-87568) left no Application Error event, while WER logged other programs' crashes. A
//! process's own top-level filter (`SetUnhandledExceptionFilter`) is asked first, whatever the
//! error mode.
//!
//! The filter only hands the exception to a thread [`arm`] started, which writes the dump
//! (`MiniDumpWriteDump`, from Windows' `dbghelp.dll`) and says when it is done; the faulting
//! thread allocates nothing and takes no lock meanwhile, as the fault may have left the heap or
//! a lock in any state. The file's name and the function are had at the arm. The filter waits
//! for the dump up to [`DUMP_WAIT_MS`], then asks the filter it replaced, if any, or answers
//! `EXCEPTION_CONTINUE_SEARCH`, which leaves the process to end.
//!
//! The directory keeps the [`KEPT`] newest dumps: each arm lets go of older ones first
//! ([`prune`]), so a crash adds one to at most [`KEPT`] left by earlier runs.

use std::ffi::{OsStr, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::{NonNull, null, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use crate::core::runtime::StdRuntime;

use super::super::super::d3d12::{CreateEventW, Handle, WaitForSingleObject, system_function};

/// The variable naming the directory the dumps go to.
const DIR_VARIABLE: &str = "RVG_CRASH_DUMP_DIR";

/// The dumps the directory keeps from earlier runs.
const KEPT: usize = 3;

/// How long a faulting thread waits for its dump before the process ends.
const DUMP_WAIT_MS: u32 = 60_000;

/// The dump's kind: a minidump (threads' stacks, the exception, the modules), with the modules
/// unloaded before the fault and each thread's times and state.
const DUMP_TYPE: u32 = MINI_DUMP_WITH_UNLOADED_MODULES | MINI_DUMP_WITH_THREAD_INFO;
/// `MiniDumpWithUnloadedModules` (dbghelp.h's `MINIDUMP_TYPE`).
const MINI_DUMP_WITH_UNLOADED_MODULES: u32 = 0x20;
/// `MiniDumpWithThreadInfo`.
const MINI_DUMP_WITH_THREAD_INFO: u32 = 0x1000;

/// `EXCEPTION_CONTINUE_SEARCH`: the process goes on to end as it would have.
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// `INFINITE`.
const INFINITE: u32 = u32::MAX;
/// `GENERIC_WRITE`.
const GENERIC_WRITE: u32 = 0x4000_0000;
/// `CREATE_ALWAYS`.
const CREATE_ALWAYS: u32 = 2;
/// `FILE_ATTRIBUTE_NORMAL`.
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;

/// A top-level exception filter (`LPTOP_LEVEL_EXCEPTION_FILTER`), given the exception's
/// `EXCEPTION_POINTERS`.
type TopLevelFilter = unsafe extern "system" fn(*const c_void) -> i32;

/// `MiniDumpWriteDump` (dbghelp.h).
type MiniDumpWriteDump = unsafe extern "system" fn(
    *mut c_void,
    u32,
    *mut c_void,
    u32,
    *const ExceptionInformation,
    *const c_void,
    *const c_void,
) -> i32;

/// `MINIDUMP_EXCEPTION_INFORMATION`, which dbghelp.h packs to 4 bytes.
#[repr(C, packed(4))]
struct ExceptionInformation {
    thread_id: u32,
    exception_pointers: *mut c_void,
    client_pointers: i32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetUnhandledExceptionFilter(filter: Option<TopLevelFilter>) -> Option<TopLevelFilter>;
    fn CreateFileW(
        name: *const u16,
        access: u32,
        share: u32,
        security: *const c_void,
        disposition: u32,
        flags: u32,
        template: *mut c_void,
    ) -> *mut c_void;
    fn SetEvent(event: *mut c_void) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn GetCurrentProcessId() -> u32;
    fn GetCurrentThreadId() -> u32;
}

/// What the filter and the dump's thread share, made at the arm.
struct Armed {
    /// The dump's path, NUL-terminated UTF-16.
    path: Vec<u16>,
    write: MiniDumpWriteDump,
    /// Set as the filter hands over an exception (auto-reset), and as the dump is done (manual
    /// reset, so that every faulting thread's wait sees it).
    asked: Handle,
    done: Handle,
    /// The exception handed over, its thread, and whether one was.
    exception: AtomicPtr<c_void>,
    thread: AtomicU32,
    handed: AtomicBool,
    /// The dump's thread, which waits for no dump of its own fault.
    dumper: AtomicU32,
    /// The filter the arm replaced.
    previous: OnceLock<Option<TopLevelFilter>>,
}

static ARMED: OnceLock<Armed> = OnceLock::new();

/// Arms the dump of this process for the test `test` where [`DIR_VARIABLE`] names a directory,
/// saying so on stderr with the dump's path; says why not where it cannot. Never fails the test.
pub(super) fn arm(test: &str) {
    let Some(dir) = dump_dir(std::env::var_os(DIR_VARIABLE).as_deref()) else {
        return;
    };
    match arm_in(&dir, test) {
        Ok(path) => eprintln!(
            "crash dump: armed: an unhandled exception in this process writes a minidump to {} \
             before the process ends",
            path.display()
        ),
        Err(why) => eprintln!("crash dump: not armed in {}: {why}", dir.display()),
    }
}

/// The directory `value` names: `None` where it is unset or empty.
fn dump_dir(value: Option<&OsStr>) -> Option<PathBuf> {
    value.filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// The dump's file name for the test `test` in the process `pid`: `rvg-<test>-<pid>.dmp`, each
/// character of the test's name but ASCII letters, digits, `-` and `_` written `_`.
fn dump_name(test: &str, pid: u32) -> String {
    let test: String = test
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("rvg-{test}-{pid}.dmp")
}

/// Whether `name` is a dump's file name ([`dump_name`]).
fn is_dump(name: &OsStr) -> bool {
    name.to_str()
        .is_some_and(|name| name.starts_with("rvg-") && name.ends_with(".dmp"))
}

/// Lets go of the dumps in `dir` past its `kept` newest, by their last write (then by name, last
/// first), leaving every other file; returns those let go of. A dump another process let go of
/// first is not an error.
fn prune(dir: &Path, kept: usize) -> std::io::Result<Vec<PathBuf>> {
    let mut dumps = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if !is_dump(&entry.file_name()) || !entry.file_type()?.is_file() {
            continue;
        }
        dumps.push((entry.metadata()?.modified()?, entry.path()));
    }
    // Newest first.
    dumps.sort();
    dumps.reverse();
    let mut gone = Vec::new();
    for (_, path) in dumps.into_iter().skip(kept) {
        match std::fs::remove_file(&path) {
            Ok(()) => gone.push(path),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(gone)
}

/// [`arm`] in `dir`: the dump's path.
fn arm_in(dir: &Path, test: &str) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("its directory: {e}"))?;
    prune(dir, KEPT).map_err(|e| format!("letting go of older dumps: {e}"))?;
    // SAFETY: `GetCurrentProcessId` takes nothing.
    let path = dir.join(dump_name(test, unsafe { GetCurrentProcessId() }));
    let write = system_function("dbghelp.dll", c"MiniDumpWriteDump")?;
    // SAFETY: the function is `MiniDumpWriteDump` (dbghelp.h), of that signature.
    let write = unsafe { std::mem::transmute::<NonNull<c_void>, MiniDumpWriteDump>(write) };
    let event = |manual_reset| {
        // SAFETY: no attributes, initially unset, unnamed.
        let made = unsafe { CreateEventW(null(), manual_reset, 0, null()) };
        NonNull::new(made)
            .map(Handle)
            .ok_or_else(|| format!("CreateEventW: {}", std::io::Error::last_os_error()))
    };
    let armed = Armed {
        path: path.as_os_str().encode_wide().chain([0]).collect(),
        write,
        asked: event(0)?,
        done: event(1)?,
        exception: AtomicPtr::new(null_mut()),
        thread: AtomicU32::new(0),
        handed: AtomicBool::new(false),
        dumper: AtomicU32::new(0),
        previous: OnceLock::new(),
    };
    if ARMED.set(armed).is_err() {
        return Err("armed already in this process".to_owned());
    }
    StdRuntime::thread("reims-vgpu-video.crash-dump", dump_when_asked)
        .map(drop)
        .map_err(|e| format!("its thread: {e}"))?;
    // SAFETY: `on_unhandled` is a top-level filter, which lives as long as the process.
    let previous = unsafe { SetUnhandledExceptionFilter(Some(on_unhandled)) };
    if let Some(armed) = ARMED.get() {
        let _ = armed.previous.set(previous);
    }
    Ok(path)
}

/// The dump's thread: waits for an exception handed over, writes the dump, says it is done.
fn dump_when_asked() {
    let Some(armed) = ARMED.get() else {
        return;
    };
    // SAFETY: `GetCurrentThreadId` takes nothing; the events live as long as the process.
    unsafe {
        armed.dumper.store(GetCurrentThreadId(), Ordering::Release);
        WaitForSingleObject(armed.asked.0.as_ptr(), INFINITE);
    }
    let info = ExceptionInformation {
        thread_id: armed.thread.load(Ordering::Acquire),
        exception_pointers: armed.exception.load(Ordering::Acquire),
        client_pointers: 0,
    };
    // SAFETY: `path` is NUL-terminated UTF-16; a new file for writing alone.
    let file = unsafe {
        CreateFileW(
            armed.path.as_ptr(),
            GENERIC_WRITE,
            0,
            null(),
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            null_mut(),
        )
    };
    // `INVALID_HANDLE_VALUE` is all bits set.
    if let Some(file) = NonNull::new(file).filter(|f| f.as_ptr().addr() != usize::MAX) {
        let file = Handle(file);
        // SAFETY: this process and its id, a file opened for writing, and the exception the
        // faulting thread handed over, whose pointers are this process's own; it waits for this.
        unsafe {
            (armed.write)(
                GetCurrentProcess(),
                GetCurrentProcessId(),
                file.0.as_ptr(),
                DUMP_TYPE,
                &info,
                null(),
                null(),
            );
        }
        drop(file);
    }
    // SAFETY: the event lives as long as the process.
    unsafe { SetEvent(armed.done.0.as_ptr()) };
}

/// The process's top-level exception filter while armed (module doc).
unsafe extern "system" fn on_unhandled(exception: *const c_void) -> i32 {
    let Some(armed) = ARMED.get() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    // SAFETY: `GetCurrentThreadId` takes nothing; the events live as long as the process.
    unsafe {
        let thread = GetCurrentThreadId();
        // The dump's own thread faulting waits for no dump.
        if thread != armed.dumper.load(Ordering::Acquire) {
            if !armed.handed.swap(true, Ordering::AcqRel) {
                armed
                    .exception
                    .store(exception.cast_mut(), Ordering::Release);
                armed.thread.store(thread, Ordering::Release);
                SetEvent(armed.asked.0.as_ptr());
            }
            WaitForSingleObject(armed.done.0.as_ptr(), DUMP_WAIT_MS);
        }
        match armed.previous.get().copied().flatten() {
            Some(previous) => previous(exception),
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
}

/// Nothing is armed where the variable is unset or empty; anything else names the directory.
#[test]
fn a_crash_dump_is_armed_only_where_its_directory_is_named() {
    assert_eq!(dump_dir(None), None);
    assert_eq!(dump_dir(Some(OsStr::new(""))), None);
    assert_eq!(
        dump_dir(Some(OsStr::new(r"P:\rvg-crashdumps"))),
        Some(PathBuf::from(r"P:\rvg-crashdumps"))
    );
}

/// A dump is named for its test and its process, each character of the test's path that a file
/// name might not take written `_`; only such names are dumps.
#[test]
fn a_crash_dump_is_named_for_its_test_and_its_process() {
    let name = dump_name("vaapi::va::d3d11::tests::each picture-drawn", 4242);
    assert_eq!(
        name,
        "rvg-vaapi__va__d3d11__tests__each_picture-drawn-4242.dmp"
    );
    assert!(is_dump(OsStr::new(&name)));
    assert!(!is_dump(OsStr::new("rvg-a.txt")));
    assert!(!is_dump(OsStr::new("other.dmp")));
}

/// Arming lets go of the dumps past the three newest, by their last write, and of nothing else:
/// files not named as dumps and directories stay.
#[test]
fn arming_keeps_the_three_newest_dumps_and_no_other_file_is_touched() {
    use std::time::{Duration, SystemTime};
    // SAFETY: `GetCurrentProcessId` takes nothing.
    let pid = unsafe { GetCurrentProcessId() };
    let dir = std::env::temp_dir().join(format!("rvg-crash-dump-prune-{pid}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("rvg-a-directory.dmp")).expect("the test's directory");
    let write = |name: &str, seconds: u64| {
        let path = dir.join(name);
        let file = std::fs::File::create(&path).expect("a file");
        file.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000 + seconds))
            .expect("its time of last write");
    };
    // Written out of time order, so that the names' order is not the times'.
    for (name, seconds) in [
        ("rvg-e-5.dmp", 10),
        ("rvg-a-1.dmp", 50),
        ("rvg-d-4.dmp", 20),
        ("rvg-b-2.dmp", 40),
        ("rvg-c-3.dmp", 30),
        ("other.dmp", 0),
        ("rvg-notes.txt", 0),
    ] {
        write(name, seconds);
    }
    let mut gone = prune(&dir, KEPT).expect("the prune");
    gone.sort();
    assert_eq!(gone, [dir.join("rvg-d-4.dmp"), dir.join("rvg-e-5.dmp")]);
    let mut left: Vec<String> = std::fs::read_dir(&dir)
        .expect("the directory")
        .map(|e| {
            e.expect("an entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    left.sort();
    assert_eq!(
        left,
        [
            "other.dmp",
            "rvg-a-1.dmp",
            "rvg-a-directory.dmp",
            "rvg-b-2.dmp",
            "rvg-c-3.dmp",
            "rvg-notes.txt"
        ]
    );
    assert_eq!(
        prune(&dir, KEPT).expect("a second prune"),
        Vec::<PathBuf>::new()
    );
    std::fs::remove_dir_all(&dir).expect("the test's directory removed");
}
