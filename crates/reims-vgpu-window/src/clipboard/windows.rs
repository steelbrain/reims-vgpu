//! A message-only window on the SDL thread listens for Win32 clipboard changes.
//! Only Win32 owns the data. SDL's clipboard events never drive this adapter.
//! The worker opens the clipboard briefly to copy bytes or install prepared handles.

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering};

use windows_sys::Win32::Foundation::{GlobalFree, HGLOBAL, HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::System::DataExchange::{
    AddClipboardFormatListener, CloseClipboard, CountClipboardFormats, EmptyClipboard,
    GetClipboardData, GetClipboardOwner, GetClipboardSequenceNumber, IsClipboardFormatAvailable,
    OpenClipboard, RegisterClipboardFormatW, RemoveClipboardFormatListener, SetClipboardData,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Memory::{
    GMEM_MOVEABLE, GMEM_ZEROINIT, GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock,
};
use windows_sys::Win32::System::Ole::{CF_DIB, CF_DIBV5, CF_UNICODETEXT};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, HWND_MESSAGE, RegisterClassW,
    WM_CLIPBOARDUPDATE, WM_NCDESTROY, WNDCLASSW,
};
use windows_sys::w;

use super::{FORMATS, Format, Item, LIMIT};

mod formats;

static WINDOW: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

unsafe extern "system" fn message(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    if msg == WM_CLIPBOARDUPDATE {
        // SAFETY: the handle is only compared. Own writes must not echo back.
        if unsafe { GetClipboardOwner() } != hwnd {
            super::changed();
        }
        return 0;
    }
    if msg == WM_NCDESTROY {
        WINDOW.store(null_mut(), Ordering::Release);
        // SAFETY: this window was created by this thread.
        unsafe { RemoveClipboardFormatListener(hwnd) };
    }
    // SAFETY: unmodified arguments received from the window manager.
    unsafe { DefWindowProcW(hwnd, msg, w, l) }
}

fn listen() {
    let class = w!("ReimsClipboard");
    // SAFETY: the class and procedure live for the process. The UI thread owns the
    // message-only window until thread exit, which destroys it.
    unsafe {
        let module = GetModuleHandleW(null());
        let definition = WNDCLASSW {
            hInstance: module,
            lpszClassName: class,
            lpfnWndProc: Some(message),
            ..Default::default()
        };
        RegisterClassW(&definition);
        let window = CreateWindowExW(
            0,
            class,
            null(),
            0,
            0,
            0,
            0,
            0,
            HWND_MESSAGE,
            null_mut(),
            module,
            null(),
        );
        if !window.is_null() {
            if AddClipboardFormatListener(window) == 0 {
                DestroyWindow(window);
            } else {
                WINDOW.store(window, Ordering::Release);
            }
        }
    }
}

pub(super) fn listen_on_ui() {
    if WINDOW.load(Ordering::Acquire).is_null() {
        listen();
    }
}

pub(super) fn generation() -> u64 {
    // SAFETY: a query with no arguments.
    u64::from(unsafe { GetClipboardSequenceNumber() })
}

struct Clipboard;

impl Clipboard {
    fn open() -> Option<Self> {
        let hwnd = WINDOW.load(Ordering::Acquire);
        if hwnd.is_null() {
            return None;
        }
        // A clipboard manager can open the same generation on its notification.
        // Windows sends no second update when that reader releases the lock.
        // Bound this wait on the worker. Both callers recheck the generation.
        for attempt in 0..6 {
            if attempt != 0 {
                std::thread::sleep(std::time::Duration::from_millis(1 << attempt));
                if WINDOW.load(Ordering::Acquire) != hwnd {
                    return None;
                }
            }
            // SAFETY: Win32 validates the handle and grants exclusive access until close.
            if unsafe { OpenClipboard(hwnd) } != 0 {
                return Some(Self);
            }
        }
        None
    }

    fn get(&self, format: u32) -> Option<Vec<u8>> {
        // SAFETY: the clipboard stays open while the movable block is locked and
        // copied. The supported formats all use HGLOBAL, which remains system-owned.
        unsafe {
            let handle = GetClipboardData(format);
            if handle.is_null() {
                return None;
            }
            let size = GlobalSize(handle);
            if size > LIMIT * 2 + 2 {
                return None;
            }
            let data = GlobalLock(handle);
            if data.is_null() {
                return None;
            }
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            GlobalUnlock(handle);
            Some(bytes)
        }
    }
}

impl Drop for Clipboard {
    fn drop(&mut self) {
        // SAFETY: each successful open is closed once on the same thread.
        unsafe { CloseClipboard() };
    }
}

struct Types {
    native: [u32; 5],
    exclude: u32,
    history: u32,
}

fn types() -> Option<&'static Types> {
    static TYPES: OnceLock<Types> = OnceLock::new();
    // SAFETY: terminated static names. Registration reuses existing IDs.
    let types = TYPES.get_or_init(|| unsafe {
        Types {
            native: [
                u32::from(CF_UNICODETEXT),
                RegisterClipboardFormatW(w!("UniformResourceLocatorW")),
                RegisterClipboardFormatW(w!("HTML Format")),
                RegisterClipboardFormatW(w!("Rich Text Format")),
                RegisterClipboardFormatW(w!("PNG")),
            ],
            exclude: RegisterClipboardFormatW(w!("ExcludeClipboardContentFromMonitorProcessing")),
            history: RegisterClipboardFormatW(w!("CanIncludeInClipboardHistory")),
        }
    });
    (!types.native.contains(&0) && types.exclude != 0 && types.history != 0).then_some(types)
}

pub(super) fn read() -> super::ReadResult {
    let Some(types) = types() else {
        return Ok(None);
    };
    let clipboard = Clipboard::open().ok_or(super::Busy)?;
    // SAFETY: all IDs were registered above. Content marked private stays local.
    if unsafe {
        IsClipboardFormatAvailable(types.exclude) != 0
            || IsClipboardFormatAvailable(types.history) != 0
                && !formats::allows_history(clipboard.get(types.history).as_deref())
    } {
        return Ok(None);
    }
    // SAFETY: the clipboard is open.
    if unsafe { CountClipboardFormats() } == 0 {
        return Ok(Some(Item::default()));
    }
    let mut item = Item::default();
    for (format, id) in FORMATS.into_iter().zip(types.native) {
        let Some(bytes) = clipboard.get(id) else {
            continue;
        };
        let part = match format {
            Format::Text | Format::Url => formats::utf8(&bytes),
            Format::Html => formats::fragment(&bytes),
            Format::Rtf => formats::rtf(bytes),
            Format::Png => Some(bytes),
        };
        if let Some(bytes) = part {
            if format == Format::Url && !item.parts().iter().any(|(f, _)| *f == Format::Text) {
                item.add(Format::Text, bytes.clone());
            }
            item.add(format, bytes);
        }
    }
    if !item
        .parts()
        .iter()
        .any(|(format, _)| *format == Format::Png)
    {
        let version = generation();
        let first = clipboard.get(u32::from(CF_DIBV5));
        drop(clipboard);
        let png = first.and_then(|bytes| formats::png(&bytes)).or_else(|| {
            let clipboard = Clipboard::open()?;
            if generation() != version {
                return None;
            }
            let dib = clipboard.get(u32::from(CF_DIB))?;
            drop(clipboard);
            formats::png(&dib)
        });
        if let Some(png) = png {
            item.add(Format::Png, png);
        }
    }
    Ok((!item.parts().is_empty()).then_some(item))
}

struct Block(HGLOBAL);

impl Block {
    fn new(bytes: &[u8]) -> Option<Self> {
        // SAFETY: allocate at least one byte and hold the block locked for the copy.
        unsafe {
            let handle = GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, bytes.len().max(1));
            if handle.is_null() {
                return None;
            }
            let block = Self(handle);
            let data = GlobalLock(handle);
            if data.is_null() {
                return None;
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            GlobalUnlock(handle);
            Some(block)
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: only the blocks that Win32 did not take reach here.
        unsafe { GlobalFree(self.0) };
    }
}

pub(super) fn write(expected: u64, item: &Item, allowed: impl FnOnce() -> bool) -> Option<u64> {
    let types = types()?;
    let mut handles = Vec::new();
    for (format, bytes) in item.parts() {
        let native = types.native[*format as usize - 1];
        let block = match format {
            Format::Text | Format::Url => {
                let Some(wide) = formats::wide(bytes) else {
                    continue;
                };
                let text = u32::from(CF_UNICODETEXT);
                if *format == Format::Url
                    && !handles.iter().any(|(id, _)| *id == text)
                    && !item
                        .parts()
                        .iter()
                        .any(|(f, b)| *f == Format::Text && !b.contains(&0))
                {
                    handles.push((text, Block::new(&wide)?));
                }
                Block::new(&wide)?
            }
            Format::Html => Block::new(&formats::html(bytes))?,
            Format::Rtf => {
                let mut terminated = bytes.clone();
                terminated.push(0);
                Block::new(&terminated)?
            }
            Format::Png => {
                if let Some(dib) = formats::dib(bytes) {
                    handles.push((u32::from(CF_DIB), Block::new(&dib)?));
                }
                Block::new(bytes)?
            }
        };
        handles.push((native, block));
    }
    if handles.is_empty() && !item.parts().is_empty() {
        return None;
    }
    let clipboard = Clipboard::open()?;
    if expected == 0 || generation() != expected || !allowed() {
        return None;
    }
    // SAFETY: all representations have been prepared and the clipboard is exclusively
    // open. A successful SetClipboardData transfers ownership to Windows.
    unsafe {
        if EmptyClipboard() == 0 {
            return None;
        }
        for (format, block) in handles {
            if SetClipboardData(format, block.0).is_null() {
                EmptyClipboard();
                // This generation belongs to our cleanup. Observing it as an
                // external clear would erase the guest's only remaining copy.
                return Some(generation());
            }
            std::mem::forget(block);
        }
    }
    // Take the sequence while still holding exclusive access. After close
    // the next sequence could already be another application's copy.
    let written = generation();
    drop(clipboard);
    Some(written)
}
