//! A window that is never shown, for the tests of what a window's frames go through, on the thread
//! that makes it: Windows' drivers offer no headless surface.

use std::ffi::c_void;
use std::ptr::{NonNull, null, null_mut};

use ash::vk;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOZORDER, SetWindowPos,
    WS_POPUP,
};

/// A popup window of the system's `STATIC` class, with no border, so that its surface's size is
/// its own. Destroyed as it is dropped, on its thread.
pub(crate) struct HiddenWindow(NonNull<c_void>);

impl HiddenWindow {
    /// One of `size` pixels.
    pub(crate) fn new(size: (i32, i32)) -> HiddenWindow {
        // SAFETY: the class is the system's and both strings are constants; no menu, no parent.
        let window = unsafe {
            CreateWindowExW(
                0,
                windows_sys::w!("STATIC"),
                windows_sys::w!(""),
                WS_POPUP,
                0,
                0,
                size.0,
                size.1,
                null_mut(),
                null_mut(),
                GetModuleHandleW(null()),
                null::<c_void>(),
            )
        };
        let Some(window) = NonNull::new(window) else {
            panic!("{}", std::io::Error::last_os_error());
        };
        HiddenWindow(window)
    }

    /// Gives it `size` pixels.
    pub(crate) fn fit(&self, size: (i32, i32)) {
        let flags = SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE;
        // SAFETY: the window is live and this thread's.
        let sized = unsafe { SetWindowPos(self.handle(), null_mut(), 0, 0, size.0, size.1, flags) };
        assert_ne!(sized, 0, "{}", std::io::Error::last_os_error());
    }

    /// Its handle.
    pub(crate) fn handle(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    /// What a Vulkan surface over it is made from.
    pub(crate) fn surface_info(&self) -> vk::Win32SurfaceCreateInfoKHR<'static> {
        // SAFETY: asks for the process's own module, which stays loaded.
        let module = unsafe { GetModuleHandleW(null()) };
        vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(module as vk::HINSTANCE)
            .hwnd(self.handle() as vk::HWND)
    }
}

impl Drop for HiddenWindow {
    fn drop(&mut self) {
        // SAFETY: the window is live and this thread's, and its surface is gone.
        unsafe { DestroyWindow(self.handle()) };
    }
}
