//! The host's own drag of files dragged out of a guest's window, on Windows: OLE's, whose drop
//! targets read the files as any others of the host's (`crate::drag_out` says which files, and
//! when).
//!
//! `DoDragDrop` runs a loop of its own on the window's thread until the person drops or cancels,
//! as moving a window does ("Modal loops" in `super`): it needs that thread's messages to see the
//! pointer and the button. The loop hands on the thread's messages, and the guest runs and its
//! windows draw meanwhile; the work posted to the thread and the windows' input wait for its end.
//! No window is borrowed while it runs.
//!
//! The guest's drag ends with nothing dropped: the window presses Escape in the guest as the
//! host's drag starts, and lets the guest's button go once that drag is over, and at the earliest
//! [`ESCAPE_MS`] after, since the keys and the pointer reach the guest through two devices. The
//! window's keyboard grab is let go for the drag: SDL's hook would keep Escape from OLE's loop
//! (read from SDL 3.4.22's code, `WIN_KeyboardHookProc`).
//!
//! The VM's own windows take no drop meanwhile ([`running`]): where a launcher takes files dropped on
//! them (`super::drop`), each is a drop target, which would take the files back into the VM and have
//! them told as dropped. SDL makes none of them one: its drop events stay off
//! (`crate::sdl::gate_drop_events`).

use std::cell::{Cell, RefCell};
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use sdl3_sys::everything::{
    SDL_GetTicks, SDL_GetWindowKeyboardGrab, SDL_ResetKeyboard, SDL_SetWindowKeyboardGrab,
};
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
    IDropSource_Impl,
};
use windows::Win32::System::SystemServices::{MK_LBUTTON, MODIFIERKEYS_FLAGS};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VIRTUAL_KEY, VK_LBUTTON, VK_RBUTTON,
};
use windows::core::{BOOL, HRESULT, Result, implement};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_SWAPBUTTON};

use crate::drag_out::{Continue, Exchange, LOOK_MS, Pass, Step, Taken, Watch, continue_drag};
use crate::handle::Window;
use crate::native::sdl_thread::sdl::keys_follow;
use crate::sdl::shell::{each_open, with_shell};

/// How long after Escape the guest's button goes up at the earliest, in ms.
const ESCAPE_MS: u64 = 100;

thread_local! {
    /// The window whose drag the host's took over and whose button is still down in the guest,
    /// and when it goes up, in SDL's ms.
    static LIFT: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
    /// When the UI thread looks at the exchange.
    static WATCH: RefCell<Watch> = RefCell::new(Watch::default());
    /// The request taken and not answered yet, on the UI thread.
    static TAKEN: RefCell<Option<Taken>> = const { RefCell::new(None) };
    /// Whether OLE's drag of files out of a window runs ([`running`]).
    static RUNNING: Cell<bool> = const { Cell::new(false) };
}

/// Whether the host drags files out of one of the VM's windows, on the UI thread, which every
/// window's drop target is called on: none takes them back.
pub(super) fn running() -> bool {
    RUNNING.get()
}

/// The window a drag that may leave the guest is under way in, and whether it is at an edge of
/// the guest's desktop.
fn dragging() -> Option<(u64, bool)> {
    let found = each_open(|shell| {
        let mode = shell
            .window
            .mode()
            .filter(|&(width, height)| width > 0 && height > 0)?;
        (!shell.closed && shell.input.drags()).then(|| {
            let leaving = shell.input.at_outer_edge(shell.layout.image, mode);
            (shell.window.id(), leaving)
        })
    });
    found.first().copied()
}

/// How long the UI thread may wait in SDL, in ms, while a drag that may leave the guest is under
/// way, as a request may come with the pointer still; `None` in every other case, and always with
/// no exchange named.
pub(in super::super) fn wait() -> Option<i32> {
    crate::env::settings().drag_out_dir.as_ref()?;
    dragging().map(|_| i32::try_from(LOOK_MS).unwrap_or(i32::MAX))
}

/// One pass of the UI thread, between its events, over the drag-out's exchange
/// (`crate::drag_out`): it takes a request whose files are ready while the guest's drag is at an
/// edge of its desktop, has a thread look them through and mark them, and once that thread is done
/// and the button still down, with the drag at the edge, runs the host's drag of them. Nothing with
/// no exchange named.
pub(in super::super) fn pass() {
    let Some(dir) = crate::env::settings().drag_out_dir.as_deref() else {
        return;
    };
    // SAFETY: SDL's clock.
    let now = unsafe { SDL_GetTicks() };
    if let Some((id, at)) = LIFT.get() {
        if now < at {
            return;
        }
        LIFT.set(None);
        with_shell(id, |shell| {
            shell.input.drag_out_ended();
            shell.flush();
        });
    }
    let exchange = Exchange::new(dir);
    let drag = dragging();
    let (held, leaving) = (drag.is_some(), drag.is_some_and(|(_, leaving)| leaving));
    let look = match WATCH.with_borrow_mut(|watch| watch.pass(held, leaving, now)) {
        Pass::Nothing => false,
        Pass::Cancel => {
            TAKEN.with_borrow(|taken| taken.iter().for_each(Taken::abandon));
            exchange.cancel();
            false
        }
        Pass::Look => true,
    };
    // One request at a time: the next waits until the one taken is answered.
    let step = TAKEN.with_borrow(|taken| {
        let taken = taken.as_ref()?;
        Some((taken.generation, taken.step(leaving && button_down())))
    });
    match step {
        Some((_, Step::Wait)) => {}
        Some((generation, step)) => {
            TAKEN.set(None);
            let dropped = match (step, drag) {
                (Step::Drag(files), Some((id, _))) => drag_out(id, &files),
                _ => false,
            };
            exchange.answer(generation, dropped);
        }
        None if look && button_down() => {
            if let Some((generation, paths)) = exchange.take() {
                let done = super::super::sdl_thread::make_a_pass;
                let taken = Taken::start(generation, dir.to_path_buf(), paths, mark, done);
                TAKEN.set(Some(taken));
            }
        }
        None => {}
    }
}

/// Marks `file` as from the internet, as a browser does a download (the Mark of the Web, its
/// stream `Zone.Identifier`), which a copy on NTFS keeps: Windows then asks before it runs a
/// program the guest gave. A file system with no streams, FAT's among them, refuses it.
fn mark(file: &Path) -> std::io::Result<()> {
    let mut stream = file.as_os_str().to_owned();
    stream.push(":Zone.Identifier");
    std::fs::write(stream, "[ZoneTransfer]\r\nZoneId=3\r\n")
}

/// Has the host drag `files` out of window `id` in the place of the guest's drag, which it ends,
/// the button to go up at a pass after (the module doc): whether they were dropped on a target
/// that took them.
fn drag_out(id: u64, files: &[PathBuf]) -> bool {
    let Some((window, sdl)) = with_shell(id, |shell| {
        shell.input.drag_out_starts();
        shell.flush();
        (Arc::clone(&shell.window), shell.sdl)
    }) else {
        return false;
    };
    // SAFETY: the window is SDL's, on this thread, which alone destroys it, in its work posted;
    // SDL lets go of the keys it holds, whose ups OLE's loop takes.
    let (now, grabbed) = unsafe {
        SDL_ResetKeyboard();
        let grabbed = SDL_GetWindowKeyboardGrab(sdl);
        SDL_SetWindowKeyboardGrab(sdl, false);
        (SDL_GetTicks(), grabbed)
    };
    super::take_volume_keys(sdl, false);
    LIFT.set(Some((id, now + ESCAPE_MS)));
    log::info!(
        "window {:?}: a drag leaves the guest with {} files",
        window.title(),
        files.len()
    );
    let (answer, effect) = ole_drag(files, Arc::clone(&window));
    let dropped = answer == DRAGDROP_S_DROP && effect != DROPEFFECT_NONE;
    log::info!(
        "window {:?}: the drag out of the guest ended ({answer:?}): {}",
        window.title(),
        if dropped { "dropped" } else { "cancelled" }
    );
    if grabbed {
        // SAFETY: as above; no work posted ran meanwhile.
        unsafe { SDL_SetWindowKeyboardGrab(sdl, true) };
        with_shell(id, |shell| keys_follow(shell));
    }
    dropped
}

/// Runs OLE's drag of `files` out of `window` on this thread, whose OLE SDL started with its video
/// (read from SDL 3.4.22's code, `WIN_VideoInit`): OLE's answer, an error where it did not start,
/// and the effect the drag ended with.
fn ole_drag(files: &[PathBuf], window: Arc<Window>) -> (HRESULT, DROPEFFECT) {
    let data = data_of(files);
    let source: IDropSource = DragSource { window }.into();
    let mut effect = DROPEFFECT_NONE;
    RUNNING.set(true);
    // SAFETY: both objects live for the call, and `effect` is its out parameter.
    let answer = unsafe { DoDragDrop(&data, &source, DROPEFFECT_COPY, &mut effect) };
    RUNNING.set(false);
    (answer, effect)
}

/// The data object of a drag of `files`.
fn data_of(files: &[PathBuf]) -> IDataObject {
    DragFiles {
        bytes: hdrop_payload(files),
    }
    .into()
}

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

/// Whether the person's left button is down now, whatever messages of it wait to be read: the
/// mouse's right one where they swapped the two, as `GetAsyncKeyState` answers for the mouse's own.
fn button_down() -> bool {
    // SAFETY: a plain query of a setting.
    let swapped = unsafe { GetSystemMetrics(SM_SWAPBUTTON) } != 0;
    // SAFETY: a plain query of the button's state.
    (unsafe { GetAsyncKeyState(i32::from(mouse_s_own(swapped).0)) } as u16) & 0x8000 != 0
}

/// The mouse's own button that is the person's left one, where they `swapped` the two or not.
fn mouse_s_own(swapped: bool) -> VIRTUAL_KEY {
    if swapped { VK_RBUTTON } else { VK_LBUTTON }
}

/// The data object of a drag: its files as `CF_HDROP`, given to a target as global memory it owns.
/// A target may keep it past the drag, so it holds nothing of the window's.
#[implement(IDataObject)]
struct DragFiles {
    /// The `DROPFILES` payload ([`hdrop_payload`]).
    bytes: Vec<u8>,
}

/// The source of a drag out of `window`: when it ends.
#[implement(IDropSource)]
struct DragSource {
    window: Arc<Window>,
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
        if dwdirection != DATADIR_GET.0 as u32 {
            return Err(E_NOTIMPL.into());
        }
        Ok(FormatEtcEnumerator {
            index: AtomicUsize::new(0),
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

impl IDropSource_Impl for DragSource_Impl {
    fn QueryContinueDrag(&self, fescapepressed: BOOL, grfkeystate: MODIFIERKEYS_FLAGS) -> HRESULT {
        // OLE's word of the button can miss a press from before its loop.
        let held = grfkeystate.contains(MK_LBUTTON) || button_down();
        match continue_drag(fescapepressed.as_bool(), self.window.is_closed(), held) {
            Continue::Drag => S_OK,
            Continue::Drop => DRAGDROP_S_DROP,
            Continue::Cancel => DRAGDROP_S_CANCEL,
        }
    }

    fn GiveFeedback(&self, _dweffect: DROPEFFECT) -> HRESULT {
        DRAGDROP_S_USEDEFAULTCURSORS
    }
}

/// The one format the drag offers, `CF_HDROP` in `HGLOBAL` at the content aspect, handed out
/// one FORMATETC at a time as OLE (and the Windows shell's drop targets) enumerate it.
#[implement(IEnumFORMATETC)]
struct FormatEtcEnumerator {
    /// How many the caller has taken.
    index: AtomicUsize,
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
            index: AtomicUsize::new(self.index.load(Ordering::Relaxed)),
        }
        .into())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// What `enter` answers of the data object of a drag of `files`, first as from another program,
    /// then as the one that runs out of the VM's own window.
    pub(in super::super) fn entered<T>(
        files: &[PathBuf],
        enter: impl Fn(&IDataObject) -> T,
    ) -> [T; 2] {
        let data = data_of(files);
        let others = enter(&data);
        RUNNING.set(true);
        let own = enter(&data);
        RUNNING.set(false);
        [others, own]
    }

    /// A person who swapped the mouse's buttons drags with its right one
    #[test]
    fn the_left_button_is_the_mouse_s_right_one_where_they_are_swapped() {
        assert_eq!(mouse_s_own(false), VK_LBUTTON);
        assert_eq!(mouse_s_own(true), VK_RBUTTON);
    }

    /// A file is marked as from the internet, its own bytes as they were
    #[test]
    fn a_file_is_marked_as_from_the_internet() {
        let file = std::env::temp_dir().join(format!("rvg-mark-{}", std::process::id()));
        std::fs::write(&file, "text").unwrap();
        mark(&file).unwrap();
        let mut stream = file.clone().into_os_string();
        stream.push(":Zone.Identifier");
        let marked = std::fs::read_to_string(stream).unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert_eq!(marked, "[ZoneTransfer]\r\nZoneId=3\r\n");
        assert_eq!(text, "text");
    }

    /// The files go out as `DROPFILES`: its header, each path in UTF-16 with its NUL, and one more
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
