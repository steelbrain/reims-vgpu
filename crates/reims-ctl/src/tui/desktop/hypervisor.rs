//! Turning the Windows Hypervisor Platform on, which x86-64 VMs run on, as scripts/install.ps1
//! does: the one thing here that Windows asks for an administrator for. Windows' own dism.exe does
//! it, so that is the program its question names, and nothing of reims-ctl's runs elevated.

use anyhow::{Result, bail};
use std::path::Path;
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_CANCELLED, ERROR_SUCCESS_REBOOT_REQUIRED, GetLastError,
};
use windows_sys::Win32::System::Com::{
    COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoUninitialize,
};
use windows_sys::Win32::System::Threading::{GetExitCodeProcess, INFINITE, WaitForSingleObject};
use windows_sys::Win32::UI::Shell::{SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, SW_HIDE};

const ARGS: &str = "/Online /Enable-Feature /FeatureName:HypervisorPlatform /All /NoRestart /Quiet";
const BY_HAND: &str = "turn it on in Windows Features (optionalfeatures), then restart Windows";

/// Has Windows turn it on, and returns once it did, minutes later perhaps; it works after a
/// restart. Runs on a thread of its own, as it makes that thread one of COM's, which
/// ShellExecuteExW may use.
pub fn turn_on() -> Result<()> {
    if cfg!(test) {
        bail!("no administrator in a test");
    }
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let program = Path::new(&root).join(r"System32\Dism.exe");
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
    let (verb, file, args) = (wide("runas"), wide(&program.to_string_lossy()), wide(ARGS));
    // SAFETY: the thread is this function's own, and leaves COM below where it joined it.
    let com = unsafe {
        CoInitializeEx(
            std::ptr::null(),
            (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
        )
    };
    let info = SHELLEXECUTEINFOW {
        cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOCLOSEPROCESS,
        // The window that was pressed: Windows' question comes up over it, not behind it.
        // SAFETY: takes nothing.
        hwnd: unsafe { GetForegroundWindow() },
        lpVerb: verb.as_ptr(),
        lpFile: file.as_ptr(),
        lpParameters: args.as_ptr(),
        nShow: SW_HIDE,
        ..Default::default()
    };
    let done = run(info);
    if com >= 0 {
        // SAFETY: the pair of the call above, which succeeded.
        unsafe { CoUninitialize() };
    }
    match done {
        Ok(0 | ERROR_SUCCESS_REBOOT_REQUIRED) => Ok(()),
        Ok(code) => bail!("Windows didn't turn it on (error {code}): {BY_HAND}"),
        Err(ERROR_CANCELLED) => bail!("it is still off, as Windows wasn't allowed to turn it on"),
        Err(code) => bail!("Windows didn't start turning it on (error {code}): {BY_HAND}"),
    }
}

/// The exit code of the program of `info`, once it ended, or Windows' error where it did not run.
fn run(mut info: SHELLEXECUTEINFOW) -> Result<u32, u32> {
    // SAFETY: a whole structure of its size, whose strings end in NUL and outlive the call.
    if unsafe { ShellExecuteExW(&mut info) } == 0 {
        // SAFETY: takes nothing.
        return Err(unsafe { GetLastError() });
    }
    let mut code = 0;
    // SAFETY: the process's handle, which SEE_MASK_NOCLOSEPROCESS gave, closed once, here.
    unsafe {
        WaitForSingleObject(info.hProcess, INFINITE);
        GetExitCodeProcess(info.hProcess, &mut code);
        CloseHandle(info.hProcess);
    }
    Ok(code)
}
