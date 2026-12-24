//! The OLE drag source of files dragged out of a window: the host's drag, started with host
//! files, so a drop target reads them as any other local file.
//!
//! `DoDragDrop` runs its own message loop until the drop, on the window's thread: OLE's loop
//! needs that thread's message queue to see the pointer and the button, which a thread of its
//! own does not have. The window's SDL loop is inside the drag for its length, and OLE's loop
//! pumps the window's messages meanwhile; the drag ends on the drop or the cancel, and the
//! pointer is the host's again. The files are the host's (a staged copy of the guest's).

use std::mem::ManuallyDrop;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;

use windows::Win32::Foundation::{
    DRAGDROP_S_CANCEL, DRAGDROP_S_DROP, DRAGDROP_S_USEDEFAULTCURSORS, DV_E_FORMATETC, E_NOTIMPL,
    GlobalFree, HGLOBAL, OLE_E_ADVISENOTSUPPORTED, S_FALSE, S_OK,
};
use windows::Win32::System::Com::{
    DATADIR_GET, DVASPECT_CONTENT, FORMATETC, IAdviseSink, IDataObject, IDataObject_Impl,
    IEnumFORMATETC, IEnumFORMATETC_Impl, IEnumSTATDATA, STGMEDIUM, STGMEDIUM_0, TYMED_HGLOBAL,
};
use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};
use windows::Win32::System::Ole::{
    CF_HDROP, DROPEFFECT, DROPEFFECT_COPY, DROPEFFECT_NONE, DoDragDrop, IDropSource,
    IDropSource_Impl, OleInitialize,
};
use windows::Win32::System::SystemServices::{MK_LBUTTON, MODIFIERKEYS_FLAGS};
use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON};
use windows::core::{BOOL, HRESULT, Interface, Result, implement};

use crate::drag_out::{Continue, continue_drag, trace};

/// The Windows `CF_HDROP` (`DROPFILES`) payload of `paths`: a 20-byte header (`pFiles = 20`,
/// point 0,0, `fNC = 0`, `fWide = 1`), each path NUL-terminated UTF-16LE, then a last NUL.
fn hdrop_payload(paths: &[PathBuf]) -> Vec<u8> {
    const HEADER: usize = 20;
    let mut bytes = Vec::with_capacity(HEADER);
    bytes.extend_from_slice(&(HEADER as u32).to_le_bytes());
    bytes.extend_from_slice(&0i32.to_le_bytes());
    bytes.extend_from_slice(&0i32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    for path in paths {
        for unit in path.to_string_lossy().encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes
}

/// Whether the physical left button is down, read globally: the same answer from any thread or
/// message loop, where OLE's `grfKeyState` only knows what the loop itself saw.
fn left_button_down() -> bool {
    // SAFETY: a plain query of the button's state.
    (unsafe { GetAsyncKeyState(VK_LBUTTON.0 as i32) } as u16) & 0x8000 != 0
}

thread_local! {
    /// Whether this thread's OLE apartment is up: taken once, and kept for the thread's life
    /// (uninitializing could pull it from under the window's own OLE use).
    static OLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Starts the host's drag of `paths` on this thread, the window's; nothing where the list is
/// empty. `generation` is the drag-out request's generation; `active` is the window's flag for
/// the drag's run, cleared here when it ends.
pub(crate) fn drag_out(generation: u64, paths: Vec<PathBuf>, active: Arc<AtomicBool>) {
    let paths = match crate::drag_out::checked(paths) {
        Ok(paths) => paths,
        Err(why) => {
            trace(&format!("gen={generation} no host drag: {why}"));
            active.store(false, Ordering::Release);
            crate::drag_out::record_result(generation, false);
            return;
        }
    };
    let count = paths.len();
    // The drag is the button's: one started after its release would only drop where the
    // pointer happens to be, unasked.
    if !left_button_down() {
        trace(&format!(
            "gen={generation} no host drag of {count} file(s): the button is up"
        ));
        active.store(false, Ordering::Release);
        crate::drag_out::record_result(generation, false);
        return;
    }
    OLE.with(|ready| {
        if !ready.get() {
            // SAFETY: the window's thread, once: the apartment is the drag's, and stays.
            if let Err(error) = unsafe { OleInitialize(None) } {
                trace(&format!(
                    "gen={generation} OLE did not start on this thread: {error}"
                ));
            }
            ready.set(true);
        }
    });
    trace(&format!(
        "gen={generation} begin host drag of {count} file(s)"
    ));
    let (answer, effect) = drag_files(&paths, generation);
    let dropped = answer == DRAGDROP_S_DROP && effect != DROPEFFECT_NONE;
    trace(&format!(
        "gen={generation} end answer={answer:?} effect={effect:?} dropped={dropped}"
    ));
    active.store(false, Ordering::Release);
    crate::drag_out::record_result(generation, dropped);
}

/// Now, on the monotonic clock the library's platform reads (`OsClock`).
fn now() -> MonoTime {
    OsClock::new().now_mono()
}

/// Waits for the host's `ready` for `generation` (an early request's
/// staged bytes may still stream): true where the staged files are
/// complete in time, false on the timeout. Runs inside OLE's drop callback,
/// so the drag loop holds where the pointer stopped until the target can
/// copy complete files.
fn wait_until_ready(generation: u64) -> bool {
    if crate::drag_out::ready_for(generation) {
        return true;
    }
    trace(&format!("gen={generation} drop waits for the staged files"));
    let started = now();
    loop {
        std::thread::sleep(Duration::from_millis(20));
        if crate::drag_out::ready_for(generation) {
            trace(&format!(
                "gen={generation} files ready after {} ms; dropping",
                now().saturating_duration_since(started).as_millis()
            ));
            return true;
        }
        if now().saturating_duration_since(started) >= Duration::from_secs(120) {
            trace(&format!(
                "gen={generation} files not ready within 120 s; cancelling the drop"
            ));
            return false;
        }
    }
}

/// Runs the drag of `paths` on this thread, which has an OLE apartment: OLE's answer and the
/// effect it ended with.
fn drag_files(paths: &[PathBuf], generation: u64) -> (HRESULT, DROPEFFECT) {
    let data: IDataObject = DragFiles {
        bytes: hdrop_payload(paths),
        generation,
        last_effect: AtomicU32::new(DROPEFFECT_NONE.0),
    }
    .into();
    let Ok(source) = data.cast::<IDropSource>() else {
        return (DRAGDROP_S_CANCEL, DROPEFFECT_NONE);
    };
    let mut effect: DROPEFFECT = DROPEFFECT_COPY;
    // SAFETY: both objects live for the call, and `effect` is its out parameter; the thread
    // has an OLE apartment.
    let answer = unsafe { DoDragDrop(&data, &source, DROPEFFECT_COPY, &mut effect) };
    (answer, effect)
}

/// The data object of a file drag: its `CF_HDROP` payload, given to the target as global memory
/// it owns.
#[implement(IDataObject, IDropSource)]
struct DragFiles {
    /// The `DROPFILES` payload from [`hdrop_payload`].
    bytes: Vec<u8>,
    /// The drag-out request's generation this drag carries; a drop waits
    /// for the request's `ready` of this generation when it needs to.
    generation: u64,
    /// The effect the target last told OLE to show; 0 (`DROPEFFECT_NONE`)
    /// while the pointer is over no target.
    last_effect: AtomicU32,
}

/// Whether `format` asks for a `CF_HDROP` in `HGLOBAL` at the content aspect.
///
/// # Safety
///
/// `format` is null or points to a `FORMATETC` for the call.
unsafe fn asks_for_hdrop(format: *const FORMATETC) -> bool {
    // SAFETY: the caller's promise.
    let Some(format) = (unsafe { format.as_ref() }) else {
        return false;
    };
    format.cfFormat == CF_HDROP.0
        && format.dwAspect == DVASPECT_CONTENT.0
        && format.tymed & TYMED_HGLOBAL.0 as u32 != 0
}

/// A movable global block holding `bytes`, which the receiver frees.
fn global_copy(bytes: &[u8]) -> Result<HGLOBAL> {
    // SAFETY: a plain allocation of the length given.
    let block = unsafe { GlobalAlloc(GMEM_MOVEABLE, bytes.len())? };
    // SAFETY: the block just allocated, locked for the copy below.
    let at = unsafe { GlobalLock(block) };
    if at.is_null() {
        // SAFETY: the block is this call's, and unlocked.
        unsafe { GlobalFree(Some(block)) }.ok();
        return Err(windows::core::Error::from_thread());
    }
    // SAFETY: `at` locks `bytes.len()` writable bytes of the block.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
        GlobalUnlock(block).ok();
    }
    Ok(block)
}

impl IDataObject_Impl for DragFiles_Impl {
    fn GetData(&self, pformatetcin: *const FORMATETC) -> Result<STGMEDIUM> {
        // SAFETY: the caller's format pointer, for this call.
        if !unsafe { asks_for_hdrop(pformatetcin) } {
            return Err(DV_E_FORMATETC.into());
        }
        Ok(STGMEDIUM {
            tymed: TYMED_HGLOBAL.0 as u32,
            u: STGMEDIUM_0 {
                hGlobal: global_copy(&self.bytes)?,
            },
            pUnkForRelease: ManuallyDrop::new(None),
        })
    }

    fn GetDataHere(&self, _pformatetc: *const FORMATETC, _pmedium: *mut STGMEDIUM) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn QueryGetData(&self, pformatetc: *const FORMATETC) -> HRESULT {
        // SAFETY: the caller's format pointer, for this call.
        if unsafe { asks_for_hdrop(pformatetc) } {
            S_OK
        } else {
            DV_E_FORMATETC
        }
    }

    fn GetCanonicalFormatEtc(
        &self,
        _pformatectin: *const FORMATETC,
        _pformatetcout: *mut FORMATETC,
    ) -> HRESULT {
        E_NOTIMPL
    }

    fn SetData(
        &self,
        _pformatetc: *const FORMATETC,
        _pmedium: *const STGMEDIUM,
        _frelease: BOOL,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn EnumFormatEtc(&self, dwdirection: u32) -> Result<IEnumFORMATETC> {
        trace(&format!("EnumFormatEtc dir={dwdirection}"));
        if dwdirection != DATADIR_GET.0 as u32 {
            return Err(E_NOTIMPL.into());
        }
        Ok(FormatEtcEnumerator {
            index: std::sync::atomic::AtomicUsize::new(0),
        }
        .into())
    }

    fn DAdvise(
        &self,
        _pformatetc: *const FORMATETC,
        _advf: u32,
        _padvsink: windows::core::Ref<IAdviseSink>,
    ) -> Result<u32> {
        Err(OLE_E_ADVISENOTSUPPORTED.into())
    }

    fn DUnadvise(&self, _dwconnection: u32) -> Result<()> {
        Err(OLE_E_ADVISENOTSUPPORTED.into())
    }

    fn EnumDAdvise(&self) -> Result<IEnumSTATDATA> {
        Err(OLE_E_ADVISENOTSUPPORTED.into())
    }
}

impl IDropSource_Impl for DragFiles_Impl {
    fn QueryContinueDrag(&self, fescapepressed: BOOL, grfkeystate: MODIFIERKEYS_FLAGS) -> HRESULT {
        let escape = fescapepressed.as_bool();
        let offered = grfkeystate.contains(MK_LBUTTON);
        let physical = left_button_down();
        // The physical button is the truth: OLE's announced state can miss a press that came
        // before its loop started, while the button the person still holds has not moved.
        let held = offered || physical;
        let answer = continue_drag(escape, held);
        static LAST: AtomicI32 = AtomicI32::new(-1);
        let state = i32::from(escape) | (i32::from(offered) << 1) | (i32::from(physical) << 2);
        if LAST.swap(state, Ordering::Relaxed) != state {
            trace(&format!(
                "query: escape={escape} ole_left={offered} physical_left={physical} -> {answer:?}"
            ));
        }
        match answer {
            Continue::Drag => S_OK,
            Continue::Drop => {
                if crate::drag_out::ready_for(self.generation) {
                    return DRAGDROP_S_DROP;
                }
                if self.last_effect.load(Ordering::Relaxed) == DROPEFFECT_NONE.0 {
                    // Released over nothing that accepts a drop: OLE
                    // cancels right away, so do not hold it for files.
                    trace(&format!(
                        "gen={} dropped outside a target while staging still ran",
                        self.generation
                    ));
                    return DRAGDROP_S_DROP;
                }
                if wait_until_ready(self.generation) {
                    DRAGDROP_S_DROP
                } else {
                    DRAGDROP_S_CANCEL
                }
            }
            Continue::Cancel => DRAGDROP_S_CANCEL,
        }
    }

    fn GiveFeedback(&self, dweffect: DROPEFFECT) -> HRESULT {
        if self.last_effect.swap(dweffect.0, Ordering::Relaxed) != dweffect.0 {
            trace(&format!("feedback effect={dweffect:?}"));
        }
        DRAGDROP_S_USEDEFAULTCURSORS
    }
}

/// The one format the drag offers, `CF_HDROP` in `HGLOBAL` at the content aspect, handed out
/// one FORMATETC at a time as OLE (and the Windows shell's drop targets) enumerate it.
#[implement(IEnumFORMATETC)]
struct FormatEtcEnumerator {
    /// How many the caller has taken.
    index: std::sync::atomic::AtomicUsize,
}

impl FormatEtcEnumerator {
    /// The drag's one format.
    fn format() -> FORMATETC {
        FORMATETC {
            cfFormat: CF_HDROP.0,
            ptd: std::ptr::null_mut(),
            dwAspect: DVASPECT_CONTENT.0,
            lindex: -1,
            tymed: TYMED_HGLOBAL.0 as u32,
        }
    }
}

impl IEnumFORMATETC_Impl for FormatEtcEnumerator_Impl {
    fn Next(&self, celt: u32, rgelt: *mut FORMATETC, pceltfetched: *mut u32) -> HRESULT {
        let taken = self.index.load(Ordering::Relaxed);
        let left = usize::from(taken < 1);
        let giving = (celt as usize).min(left);
        for step in 0..giving {
            // SAFETY: the caller passes room for `celt` entries.
            unsafe { *rgelt.add(step) = FormatEtcEnumerator::format() };
        }
        self.index.fetch_add(giving, Ordering::Relaxed);
        if !pceltfetched.is_null() {
            // SAFETY: the caller's out parameter, when not null.
            unsafe { *pceltfetched = giving as u32 };
        }
        if giving as u32 == celt { S_OK } else { S_FALSE }
    }

    fn Skip(&self, celt: u32) -> Result<()> {
        if celt == 0 {
            return Ok(());
        }
        let taken = self.index.load(Ordering::Relaxed);
        if taken == 0 {
            self.index.store(1, Ordering::Relaxed);
            return Ok(());
        }
        Err(windows::Win32::Foundation::S_FALSE.into())
    }

    fn Reset(&self) -> Result<()> {
        self.index.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn Clone(&self) -> Result<IEnumFORMATETC> {
        Ok(FormatEtcEnumerator {
            index: std::sync::atomic::AtomicUsize::new(self.index.load(Ordering::Relaxed)),
        }
        .into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn the_hdrop_payload_is_the_header_then_wide_paths_and_a_last_nul() {
        let paths = [Path::new("C:\\a b\\c.txt").to_path_buf()];
        let bytes = hdrop_payload(&paths);
        assert_eq!(&bytes[..4], &20u32.to_le_bytes());
        assert_eq!(&bytes[16..20], &1u32.to_le_bytes());
        let wide: Vec<u16> = bytes[20..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        let want: Vec<u16> = "C:\\a b\\c.txt".encode_utf16().chain([0, 0]).collect();
        assert_eq!(wide, want);
    }
}
