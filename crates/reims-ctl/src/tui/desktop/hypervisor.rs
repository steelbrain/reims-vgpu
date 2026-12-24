//! Turning the Windows Hypervisor Platform on, which x86-64 VMs run on, as scripts/install.ps1
//! does: the one thing here that Windows asks for an administrator for. Windows' own Dism.exe does
//! it, so that is the program its question names, and nothing of reims-ctl's runs elevated.

use anyhow::{Context, Result, bail};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_CANCELLED, ERROR_SUCCESS_REBOOT_REQUIRED, GetLastError, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Com::{
    COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoUninitialize,
};
use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
use windows_sys::Win32::System::Threading::{GetExitCodeProcess, INFINITE, WaitForSingleObject};
use windows_sys::Win32::UI::Shell::{
    SEE_MASK_NOASYNC, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, SW_HIDE};

const ARGS: &str = "/Online /Enable-Feature /FeatureName:HypervisorPlatform /All /NoRestart /Quiet";
const BY_HAND: &str = "turn it on in Windows Features (optionalfeatures), then restart Windows";

/// Has Windows turn it on, and returns once it did, minutes later perhaps; it works after a
/// restart. Runs on a thread of its own, as it makes that thread one of COM's for a while, which
/// ShellExecuteExW may use.
pub fn turn_on() -> Result<()> {
    if cfg!(test) {
        bail!("no administrator in a test");
    }
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
    let mut file = system_directory().context(BY_HAND)?;
    file.extend(wide(r"\Dism.exe"));
    let (verb, args) = (wide("runas"), wide(ARGS));
    let mut info = SHELLEXECUTEINFOW {
        cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
        // NOASYNC: this thread handles no messages, so all of the call is done when it returns.
        fMask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC,
        // The window that was pressed: Windows' question comes up over it, not behind it.
        // SAFETY: takes nothing.
        hwnd: unsafe { GetForegroundWindow() },
        lpVerb: verb.as_ptr(),
        lpFile: file.as_ptr(),
        lpParameters: args.as_ptr(),
        nShow: SW_HIDE,
        ..Default::default()
    };
    // The thread leaves COM before it waits: one of COM's that handles no messages holds up what
    // is sent to every window.
    // SAFETY: the thread is this function's own; `info` is a whole structure of its size, whose
    // strings end in NUL and outlive the call; and COM is left once, where it was joined.
    let started = unsafe {
        let com = CoInitializeEx(
            std::ptr::null(),
            (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
        );
        let started = match ShellExecuteExW(&mut info) {
            0 => Err(GetLastError()),
            _ => Ok(()),
        };
        if com >= 0 {
            CoUninitialize();
        }
        started
    };
    match started {
        Ok(()) => {}
        Err(ERROR_CANCELLED) => bail!("it is still off, as Windows wasn't allowed to turn it on"),
        Err(code) => bail!("Windows didn't start turning it on (error 0x{code:08X}): {BY_HAND}"),
    }
    match exit_code(info.hProcess) {
        Some(0 | ERROR_SUCCESS_REBOOT_REQUIRED) => Ok(()),
        Some(code) => bail!("Windows didn't turn it on (error 0x{code:08X}): {BY_HAND}"),
        None => bail!("Windows didn't say whether it turned it on. If it is still off, {BY_HAND}"),
    }
}

/// Windows' own directory of its programs, System32, with no NUL at its end. Not by a variable of
/// the environment, which whoever starts this program sets, as an administrator is to run what is
/// there.
fn system_directory() -> Option<Vec<u16>> {
    let mut dir = vec![0u16; 1024];
    // SAFETY: the buffer and its size.
    let n = unsafe { GetSystemDirectoryW(dir.as_mut_ptr(), dir.len() as u32) } as usize;
    // Longer than the buffer, it is the size that would do.
    if n == 0 || n >= dir.len() {
        return None;
    }
    dir.truncate(n);
    Some(dir)
}

/// The exit code of `process`, once it ended; None where Windows gave no process, or doesn't say.
fn exit_code(process: windows_sys::Win32::Foundation::HANDLE) -> Option<u32> {
    if process.is_null() {
        return None;
    }
    let mut code = 0;
    // SAFETY: the handle that SEE_MASK_NOCLOSEPROCESS gave, closed once, here.
    let known = unsafe {
        let known = WaitForSingleObject(process, INFINITE) == WAIT_OBJECT_0
            && GetExitCodeProcess(process, &mut code) != 0;
        CloseHandle(process);
        known
    };
    known.then_some(code)
}
