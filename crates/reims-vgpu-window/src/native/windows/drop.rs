//! The host's drop target of a window: a live OLE drag of files into the guest.
//!
//! Explorer and other hosts drag files with an `IDataObject` carrying `CF_HDROP`. The window's
//! `IDropTarget` reads the files as the drag enters and reports the pointer's place at every move and
//! the drop. The events go to the host endpoint as they happen ([`crate::host_drag`]), so the guest
//! can run its own drag session under the pointer while the host drag is still held.
//!
//! OLE calls the target on the window's thread, and the drag's source waits for each answer, so none
//! waits for the launcher: a drop is answered as the copy that was offered. The answer is never a
//! move, whatever the launcher makes of the files: a source told of one may delete them.

use std::mem::ManuallyDrop;

use reims_vgpu_vulkan::core::sync::Mutex;
use windows::Win32::Foundation::{HWND, POINT, POINTL};
use windows::Win32::Graphics::Gdi::ScreenToClient;
use windows::Win32::System::Com::{
    DVASPECT_CONTENT, FORMATETC, IDataObject, STGMEDIUM, TYMED_HGLOBAL,
};
use windows::Win32::System::Ole::{
    CF_HDROP, DROPEFFECT, DROPEFFECT_COPY, DROPEFFECT_NONE, IDropTarget, IDropTarget_Impl,
    RegisterDragDrop, ReleaseStgMedium, RevokeDragDrop,
};
use windows::Win32::UI::Shell::{DragQueryFileW, HDROP};
use windows::core::{Ref, Result, implement};

use crate::env::{HostDragToken, settings};
use crate::host_drag::{
    DragPhase, DropSessions, HostDragEvent, HostDragUrl, offered, parse_host_drag_url, post,
};

/// The most files one drag may carry (the same cap as the live drag protocol).
const PATHS_MAX: usize = 64;

/// One registered target: the window it belongs to, the endpoint its events go to and the active
/// drag's session number.
#[implement(IDropTarget)]
struct WindowDropTarget {
    /// The shell window's id, which maps OLE points to the guest image.
    window_id: u64,
    /// The window handle, for client coordinates.
    hwnd: usize,
    /// The live host-drag endpoint.
    url: HostDragUrl,
    /// The bearer token each event carries.
    token: Option<HostDragToken>,
    /// The drag sessions over this window: their numbering and active one.
    sessions: Mutex<DropSessions>,
}

impl WindowDropTarget {
    /// The files of `data` as host paths, or `None` where it carries none or too many.
    ///
    /// # Safety
    ///
    /// `data` is an OLE data object for the call.
    unsafe fn paths_of(data: &IDataObject) -> Option<Vec<String>> {
        let format = FORMATETC {
            cfFormat: CF_HDROP.0,
            ptd: std::ptr::null_mut(),
            dwAspect: DVASPECT_CONTENT.0,
            lindex: -1,
            tymed: TYMED_HGLOBAL.0 as u32,
        };
        // SAFETY: `data` is a live data object and `format` is a CF_HDROP request.
        let mut medium: STGMEDIUM = unsafe { data.GetData(&format).ok()? };
        // SAFETY: the returned medium is HGLOBAL carrying a DROPFILES list.
        // SAFETY: a CF_HDROP medium carries a global handle in its hGlobal arm.
        let hdrop = HDROP(unsafe { medium.u.hGlobal.0 });
        let count = unsafe { DragQueryFileW(hdrop, u32::MAX, None) };
        let paths = if count == 0 || count as usize > PATHS_MAX {
            None
        } else {
            let mut paths = Vec::with_capacity(count as usize);
            for index in 0..count {
                let len = unsafe { DragQueryFileW(hdrop, index, None) };
                let mut buffer = vec![0u16; len as usize + 1];
                let written = unsafe { DragQueryFileW(hdrop, index, Some(&mut buffer)) };
                paths.push(String::from_utf16_lossy(&buffer[..written as usize]));
            }
            Some(paths)
        };
        // SAFETY: the medium came from GetData and is released once here.
        unsafe { ReleaseStgMedium(&mut medium) };
        let _ = ManuallyDrop::new(medium);
        paths
    }

    /// The pointer's place for the OLE screen point `pt`, as the shell maps a client point to its
    /// guest image: `(display_index, norm_x, norm_y, in_image)`.
    fn point(&self, pt: &POINTL) -> (u32, f64, f64, bool) {
        let mut client = POINT { x: pt.x, y: pt.y };
        // SAFETY: the window belongs to this thread; a plain coordinate conversion.
        let mapped =
            unsafe { ScreenToClient(HWND(self.hwnd as *mut core::ffi::c_void), &raw mut client) };
        let client = if mapped.as_bool() {
            (f64::from(client.x), f64::from(client.y))
        } else {
            (f64::from(pt.x), f64::from(pt.y))
        };
        crate::sdl::shell::drag_point(self.window_id, client).unwrap_or((0, 0.0, 0.0, false))
    }

    /// Has one event of the active drag sent, without waiting.
    fn report(
        &self,
        session: u64,
        phase: DragPhase,
        (display_index, norm_x, norm_y, in_image): (u32, f64, f64, bool),
        paths: Vec<String>,
    ) {
        post(
            self.url.clone(),
            self.token.clone(),
            HostDragEvent {
                session,
                phase,
                display_index,
                norm_x,
                norm_y,
                in_image,
                paths,
            },
        );
    }
}

impl IDropTarget_Impl for WindowDropTarget_Impl {
    fn DragEnter(
        &self,
        pdataobj: Ref<IDataObject>,
        _grfkeystate: windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> Result<()> {
        let data = pdataobj.ok()?;
        // SAFETY: OLE supplies a live data object for this call.
        let Some(paths) = (unsafe { WindowDropTarget::paths_of(data) }) else {
            // SAFETY: OLE passes a valid out pointer.
            unsafe { *pdweffect = DROPEFFECT_NONE };
            return Ok(());
        };
        let (session, replaced) = self.sessions.lock().enter();
        if let Some(old) = replaced {
            self.report(old, DragPhase::Leave, (0, 0.0, 0.0, false), Vec::new());
        }
        let place = self.point(pt);
        // SAFETY: OLE passes a valid pointer to the effects the source allows.
        unsafe { answer(pdweffect, offered(session, place.3)) };
        self.report(session, DragPhase::Enter, place, paths);
        Ok(())
    }

    fn DragOver(
        &self,
        _grfkeystate: windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> Result<()> {
        let Some(session) = self.sessions.lock().current() else {
            // SAFETY: OLE passes a valid out pointer.
            unsafe { *pdweffect = DROPEFFECT_NONE };
            return Ok(());
        };
        let place = self.point(pt);
        // SAFETY: OLE passes a valid pointer to the effects the source allows.
        unsafe { answer(pdweffect, offered(session, place.3)) };
        self.report(session, DragPhase::Over, place, Vec::new());
        Ok(())
    }

    fn DragLeave(&self) -> Result<()> {
        if let Some(session) = self.sessions.lock().leave() {
            self.report(session, DragPhase::Leave, (0, 0.0, 0.0, false), Vec::new());
        }
        Ok(())
    }

    fn Drop(
        &self,
        _pdataobj: Ref<IDataObject>,
        _grfkeystate: windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> Result<()> {
        let Some(session) = self.sessions.lock().drop_active() else {
            // SAFETY: OLE passes a valid out pointer.
            unsafe { *pdweffect = DROPEFFECT_NONE };
            return Ok(());
        };
        let place = self.point(pt);
        // SAFETY: OLE passes a valid pointer to the effects the source allows.
        let taken = unsafe { answer(pdweffect, offered(session, place.3)) };
        // Files the source is told were not taken do not reach the guest.
        let phase = if taken {
            DragPhase::Drop
        } else {
            DragPhase::Leave
        };
        self.report(session, phase, place, Vec::new());
        Ok(())
    }
}

/// Answers OLE at `effect`, which holds the effects the drag's source allows: a copy where the drag
/// is `offered` one and its source allows it, else none. Whether it is a copy.
///
/// # Safety
///
/// `effect` is valid to read and write for the call.
unsafe fn answer(effect: *mut DROPEFFECT, offered: bool) -> bool {
    // SAFETY: the caller's promise.
    let allowed = unsafe { *effect } & DROPEFFECT_COPY != DROPEFFECT_NONE;
    let copy = offered && allowed;
    // SAFETY: as above.
    unsafe {
        *effect = if copy {
            DROPEFFECT_COPY
        } else {
            DROPEFFECT_NONE
        };
    }
    copy
}

/// Registers the window's own drop target when a live host-drag endpoint is configured.
///
/// # Safety
///
/// On the UI thread, `sdl` an open SDL window of this thread.
pub(super) unsafe fn install(sdl: *mut sdl3_sys::everything::SDL_Window, window_id: u64) {
    let Some(url) = settings()
        .host_drag_url
        .as_deref()
        .and_then(parse_host_drag_url)
    else {
        return;
    };
    // SAFETY: SDL's window, on this thread (the caller's promise).
    let hwnd = unsafe { super::handle_of(sdl) };
    if hwnd.is_null() {
        return;
    }
    let target: IDropTarget = WindowDropTarget {
        window_id,
        hwnd: hwnd as usize,
        url,
        token: settings().host_drag_token.clone(),
        sessions: Mutex::new(DropSessions::new()),
    }
    .into();
    // SAFETY: the window's handle on its thread, and the target is live through the call.
    if let Err(error) = unsafe { RegisterDragDrop(HWND(hwnd), &target) } {
        log::warn!("window {window_id}: host drag target did not register: {error}");
    }
}

/// Revokes the window's own drop target.
///
/// # Safety
///
/// On the UI thread, while the window still lives.
pub(super) unsafe fn remove(sdl: *mut sdl3_sys::everything::SDL_Window) {
    // SAFETY: SDL's window, on this thread (the caller's promise).
    let hwnd = unsafe { super::handle_of(sdl) };
    if hwnd.is_null() {
        return;
    }
    // SAFETY: the window's handle on its thread; no target there is harmless.
    let _ = unsafe { RevokeDragDrop(HWND(hwnd)) };
}
