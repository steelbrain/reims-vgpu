use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::status::RVG_ERR_UNSUPPORTED;

static DESTROYS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C-unwind" fn destroy(_ctx: *mut c_void) {
    DESTROYS.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "C-unwind" fn raise(_ctx: *mut c_void, _vector: u32) {}

fn callbacks() -> RvgGraphicsCallbacks {
    RvgGraphicsCallbacks {
        struct_size: size_of::<RvgGraphicsCallbacks>() as u32,
        ctx: std::ptr::null_mut(),
        destroy: Some(destroy),
        raise_interrupt: Some(raise),
        cursor_glyph: None,
        cursor_show: None,
        cursor_move: None,
        route_doorbell: None,
        route_doorbell_page: None,
        cursor_glyph_at: None,
        cursor_show_at: None,
        cursor_move_at: None,
        pool_add: None,
        pool_remove: None,
        scanout_written: None,
    }
}

fn config(callbacks: &RvgGraphicsCallbacks) -> RvgGraphicsDeviceConfig {
    RvgGraphicsDeviceConfig {
        struct_size: size_of::<RvgGraphicsDeviceConfig>() as u32,
        callbacks,
        window: std::ptr::null(),
        memory_map: std::ptr::null(),
        memory_files: std::ptr::null(),
        guest_arch: RVG_GUEST_ARCH_X86_64,
        doorbell_pages: 0,
        display_count: 0,
        display_windows: std::ptr::null(),
        pool_physical_address: 0,
        pool_physical_length: 0,
        pool_host_memory: 0,
        headless_mode_width: 0,
        headless_mode_height: 0,
        headless_modes: std::ptr::null(),
        connected_displays: 0,
        loads_snapshot: 0,
    }
}

/// A doorbell no host has open, and one it has, which the test owns: on Linux and macOS -1 and
/// stdin's descriptor.
#[cfg(not(windows))]
fn doorbells() -> (i32, i32, ()) {
    (-1, 0, ())
}

/// [`doorbells`] on Windows: NULL, which names no handle, and a manual-reset event, as QEMU's
/// EventNotifier makes one, closed with the handle the test keeps.
#[cfg(windows)]
fn doorbells() -> (*mut c_void, *mut c_void, std::os::windows::io::OwnedHandle) {
    use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle};

    use windows_sys::Win32::System::Threading::CreateEventW;
    // SAFETY: a new unnamed manual-reset event, not set.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!event.is_null(), "{}", std::io::Error::last_os_error());
    // SAFETY: `CreateEventW` made it, and nothing else owns it.
    let event = unsafe { OwnedHandle::from_raw_handle(event) };
    (std::ptr::null_mut(), event.as_raw_handle(), event)
}

/// A headless device: its region is mapped, its registers answer, a second doorbell or a closed
/// one is refused, and its table's destroy runs once its threads end after the release
#[test]
fn a_headless_graphics_device_lives_and_ends() {
    let cb = callbacks();
    let c = config(&cb);
    let (closed, open, _kept) = doorbells();
    let mut device = std::ptr::null_mut();
    // SAFETY: a live config and out-pointer.
    assert_eq!(
        unsafe { rvg_graphics_device_create(&c, &mut device) },
        RVG_OK
    );
    let mut size = 0;
    // SAFETY: a live device; the size is writable.
    let base = unsafe { rvg_graphics_device_region(device, &mut size) };
    assert!(!base.is_null() && base.addr() % 4096 == 0);
    assert_eq!(size, reims_vgpu_graphics::REGION_SIZE);
    // SAFETY: a live device.
    unsafe {
        assert_eq!(
            rvg_graphics_device_mmio_read(device, 0),
            reims_vgpu_graphics::wire::RGFX_MAGIC
        );
        rvg_graphics_device_mmio_write_taking(device, 0x10, 1);
        assert_eq!(rvg_graphics_device_mmio_read(device, 0x10), 1);
        rvg_graphics_device_reset(device);
        assert_eq!(rvg_graphics_device_mmio_read(device, 0x10), 0);
        assert_eq!(
            rvg_graphics_device_set_doorbell(device, closed),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(rvg_graphics_device_set_doorbell(device, open), RVG_OK);
        assert_eq!(
            rvg_graphics_device_set_doorbell(device, open),
            RVG_ERR_INVALID_ARGUMENT
        );
    }
    let before = DESTROYS.load(Ordering::SeqCst);
    // SAFETY: the device, not used again.
    unsafe { rvg_graphics_device_release(device) };
    for _ in 0..2000 {
        if DESTROYS.load(Ordering::SeqCst) > before {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(DESTROYS.load(Ordering::SeqCst), before + 1);
}

/// A config the library refuses for its size runs no destroy; NULL config and out-pointer are
/// refused
/// A NULL device is RVG_ERR_INVALID_ARGUMENT from every function that answers a status, as the
/// header's preamble says (a function without a status ends the process instead,
/// `c_harness_null_handle_aborts`): the pool's functions, the doorbell's, and the display reads,
/// which write nothing to the destination and a size of 0 by 0
#[test]
fn a_null_device_is_an_invalid_argument_where_a_status_answers() {
    let d = std::ptr::null_mut();
    let (_, open, _kept) = doorbells();
    let mut dst = [0u8; 16];
    // SAFETY: a NULL device, which each takes, and a live destination, sizes and doorbell.
    unsafe {
        assert_eq!(
            rvg_graphics_device_pool_added(d, 0),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rvg_graphics_device_pool_removed(d, 0),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rvg_graphics_device_pool_grow(d, 1 << 21),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rvg_graphics_device_set_doorbell(d, open),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rvg_graphics_device_set_display_connected(d, 1, 1),
            RVG_ERR_INVALID_ARGUMENT
        );
        let (mut w, mut h) = (7, 7);
        let read = rvg_graphics_device_read_display(d, dst.as_mut_ptr(), dst.len(), &mut w, &mut h);
        assert_eq!((read, w, h), (RVG_ERR_INVALID_ARGUMENT, 0, 0));
        let (mut w, mut h) = (7, 7);
        let read =
            rvg_graphics_device_read_display_at(d, 1, dst.as_mut_ptr(), dst.len(), &mut w, &mut h);
        assert_eq!((read, w, h), (RVG_ERR_INVALID_ARGUMENT, 0, 0));
        let (mut w, mut h, mut count) = (7, 7, 7);
        let mut frame = std::ptr::dangling_mut();
        let mut pixels = std::ptr::dangling_mut();
        let shown = rvg_graphics_device_display_frame_at(
            d,
            0,
            &mut count,
            &mut frame,
            &mut pixels,
            &mut w,
            &mut h,
        );
        assert_eq!((shown, w, h, count), (RVG_ERR_INVALID_ARGUMENT, 0, 0, 7));
        assert!(frame.is_null() && pixels.is_null());
        rvg_display_frame_release(frame);
    }
    assert_eq!(dst, [0; 16]);
}

/// A NULL device is RVG_ERR_INVALID_ARGUMENT from `rvg_graphics_device_snapshot_check`, as the
/// header's preamble says for every function that answers a status
#[test]
fn a_null_device_is_an_invalid_argument_to_the_snapshot_check() {
    // SAFETY: a NULL device, which it takes.
    let answer =
        unsafe { rvg_graphics_device_snapshot_check(std::ptr::null(), std::ptr::null_mut(), 0) };
    assert_eq!(answer, RVG_ERR_INVALID_ARGUMENT);
}

/// A NULL device is RVG_ERR_INVALID_ARGUMENT from `rvg_graphics_device_quiesce`, as the header's
/// preamble says for every function that answers a status
#[test]
fn a_null_device_is_an_invalid_argument_to_the_quiesce() {
    let mut why = [7; 4];
    // SAFETY: a NULL device, which it takes, and 4 writable bytes.
    let answer =
        unsafe { rvg_graphics_device_quiesce(std::ptr::null_mut(), why.as_mut_ptr(), why.len()) };
    assert_eq!((answer, why), (RVG_ERR_INVALID_ARGUMENT, [0, 7, 7, 7]));
}

/// A NULL device is RVG_ERR_INVALID_ARGUMENT from `rvg_graphics_device_unquiesce`, as the header's
/// preamble says for every function that answers a status
#[test]
fn a_null_device_is_an_invalid_argument_to_the_unquiesce() {
    // SAFETY: a NULL device, which it takes.
    let answer = unsafe { rvg_graphics_device_unquiesce(std::ptr::null_mut()) };
    assert_eq!(answer, RVG_ERR_INVALID_ARGUMENT);
}

/// A NULL device, and a NULL function, is RVG_ERR_INVALID_ARGUMENT from
/// `rvg_graphics_device_snapshot_save`, which then writes nothing
#[test]
fn a_null_device_is_an_invalid_argument_to_the_snapshot_save() {
    unsafe extern "C-unwind" fn write(_: *mut c_void, _: *const u8, _: usize) -> bool {
        unreachable!("a refused save writes nothing");
    }
    let null = std::ptr::null_mut();
    for write in [
        Some(write as unsafe extern "C-unwind" fn(_, _, _) -> _),
        None,
    ] {
        // SAFETY: a NULL device, which it takes, and a function that takes any context.
        let answer =
            unsafe { rvg_graphics_device_snapshot_save(null, write, null.cast(), null.cast(), 0) };
        assert_eq!(answer, RVG_ERR_INVALID_ARGUMENT);
    }
}

/// A NULL device, and a NULL function, is RVG_ERR_INVALID_ARGUMENT from
/// `rvg_graphics_device_snapshot_load`, which then reads nothing
#[test]
fn a_null_device_is_an_invalid_argument_to_the_snapshot_load() {
    unsafe extern "C-unwind" fn read(_: *mut c_void, _: *mut u8, _: usize) -> bool {
        unreachable!("a refused load reads nothing");
    }
    let null = std::ptr::null_mut();
    for read in [
        Some(read as unsafe extern "C-unwind" fn(_, _, _) -> _),
        None,
    ] {
        // SAFETY: a NULL device, which it takes, and a function that takes any context.
        let answer =
            unsafe { rvg_graphics_device_snapshot_load(null, read, null.cast(), null.cast(), 0) };
        assert_eq!(answer, RVG_ERR_INVALID_ARGUMENT);
    }
}

/// A refusal's reason is written with its NUL in the room the host gives, cut between
/// characters where it is longer, and nothing is written into no room
#[test]
fn a_refusal_s_reason_is_cut_to_the_host_s_room() {
    let written = |text: &str, room: usize| {
        let mut why = [0x7fu8; 8];
        write_why(text, why.as_mut_ptr().cast(), room);
        why
    };
    assert_eq!(&written("abc", 8), b"abc\0\x7f\x7f\x7f\x7f");
    assert_eq!(&written("abcdefgh", 8), b"abcdefg\0");
    assert_eq!(&written("ab\u{e9}d", 4), b"ab\0\x7f\x7f\x7f\x7f\x7f");
    assert_eq!(&written("abc", 1), b"\0\x7f\x7f\x7f\x7f\x7f\x7f\x7f");
    assert_eq!(&written("abc", 0), &[0x7f; 8]);
    write_why("abc", std::ptr::null_mut(), 8);
}

#[test]
fn refused_graphics_configs() {
    let cb = callbacks();
    let mut c = config(&cb);
    let mut device = std::ptr::null_mut();
    // SAFETY: NULLs and live pointers.
    unsafe {
        assert_eq!(
            rvg_graphics_device_create(std::ptr::null(), &mut device),
            RVG_ERR_INVALID_ARGUMENT
        );
        let before = DESTROYS.load(Ordering::SeqCst);
        assert_eq!(
            rvg_graphics_device_create(&c, std::ptr::null_mut()),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            DESTROYS.load(Ordering::SeqCst),
            before + 1,
            "a refusal's destroy"
        );
        c.struct_size = 4;
        assert_eq!(
            rvg_graphics_device_create(&c, &mut device),
            RVG_ERR_INVALID_ARGUMENT
        );
        // A config 8 bytes longer than the library's, aligned as the config is, with a byte set
        // past the library's size.
        let ours = size_of::<RvgGraphicsDeviceConfig>();
        let mut big = [0u64; size_of::<RvgGraphicsDeviceConfig>() / 8 + 1];
        let bytes = big.as_mut_ptr().cast::<u8>();
        std::ptr::copy_nonoverlapping(std::ptr::from_ref(&config(&cb)).cast::<u8>(), bytes, ours);
        bytes.cast::<u32>().write(u32::try_from(ours + 8).unwrap());
        bytes.add(ours).write(1);
        assert_eq!(
            rvg_graphics_device_create(big.as_ptr().cast(), &mut device),
            RVG_ERR_UNSUPPORTED
        );
        assert_eq!(
            DESTROYS.load(Ordering::SeqCst),
            before + 1,
            "no destroy for a size"
        );
        // Files without a map are refused, after the tables are the library's.
        let file = RvgMemoryRangeFile {
            #[cfg(not(windows))]
            fd: -1,
            #[cfg(windows)]
            handle: std::ptr::null_mut(),
            flags: 0,
            offset: 0,
        };
        let mut c = config(&cb);
        c.memory_files = &file;
        assert_eq!(
            rvg_graphics_device_create(&c, &mut device),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            DESTROYS.load(Ordering::SeqCst),
            before + 2,
            "a refusal's destroy"
        );
        // A guest architecture the library does not know is refused, after the tables are the
        // library's.
        let mut c = config(&cb);
        c.guest_arch = RVG_GUEST_ARCH_ARM64 + 1;
        assert_eq!(
            rvg_graphics_device_create(&c, &mut device),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            DESTROYS.load(Ordering::SeqCst),
            before + 3,
            "a refusal's destroy"
        );
    }
    assert!(device.is_null());
}

/// The device's answer of `isFramebufferReadSupported` in the blob the guest reads, of a device
/// made from `c`.
fn framebuffer_read(c: &RvgGraphicsDeviceConfig) -> u8 {
    use reims_vgpu_graphics::wire::{RGFX_DEVICE_INFO_OFFSET, RgfxDeviceInfo};
    // is_framebuffer_read_supported, third of the blob's flags.
    let at = RGFX_DEVICE_INFO_OFFSET as usize + std::mem::offset_of!(RgfxDeviceInfo, flags) + 2;
    let mut device = std::ptr::null_mut();
    // SAFETY: a live config and out-pointer; then a live device, whose region holds the blob
    // while it lives, released.
    unsafe {
        assert_eq!(rvg_graphics_device_create(c, &mut device), RVG_OK);
        let answer = rvg_graphics_device_region(device, std::ptr::null_mut())
            .cast::<u8>()
            .add(at)
            .read();
        rvg_graphics_device_release(device);
        answer
    }
}

/// The guest's architecture decides the device's `isFramebufferReadSupported`: an arm64 guest's
/// is the platform's (the fake's yes), an x86-64 guest's no; a config of the first version, whose
/// `struct_size` ends before `guest_arch`, serves an x86-64 guest whatever lies past its size
#[test]
fn the_guest_s_architecture_decides_framebuffer_read() {
    let cb = RvgGraphicsCallbacks {
        destroy: None,
        ..callbacks()
    };
    let mut c = config(&cb);
    assert_eq!(framebuffer_read(&c), 0);
    c.guest_arch = RVG_GUEST_ARCH_ARM64;
    assert_eq!(framebuffer_read(&c), 1);
    // The first version's size, with an arm64 guest past it, which the library does not read.
    c.struct_size = std::mem::offset_of!(RvgGraphicsDeviceConfig, guest_arch) as u32;
    assert_eq!(framebuffer_read(&c), 0);
}

/// A callback table of the first version, whose `struct_size` ends before `route_doorbell`, is
/// taken, whatever lies past its size: the host routes no doorbell
#[test]
fn a_callback_table_without_route_doorbell_is_taken() {
    let cb = RvgGraphicsCallbacks {
        struct_size: std::mem::offset_of!(RvgGraphicsCallbacks, route_doorbell) as u32,
        destroy: None,
        ..callbacks()
    };
    let c = config(&cb);
    let mut device = std::ptr::null_mut();
    // SAFETY: a live config and out-pointer; then a live device, released.
    unsafe {
        assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
        rvg_graphics_device_release(device);
    }
}

/// A host's scanout_written, which no device of these tests calls.
unsafe extern "C-unwind" fn scanout_written_cb(
    _ctx: *mut c_void,
    _display: u32,
    _bar: u32,
    _offset: u64,
    _length: u64,
) -> bool {
    true
}

/// A callback table whose `struct_size` ends before `scanout_written`, as a host built before the
/// field writes it, is taken, and the function past its size is not read: the host keeps no dirty
/// log, and each refresh draws the scanout again while the window shows it, at most 60 times a
/// second, as `reims-vgpu`'s
/// `a_refresh_draws_the_scanout_again_while_no_surface_shows` holds for a device without one
#[test]
fn a_callback_table_without_scanout_written_is_taken_and_keeps_no_log() {
    let cb = RvgGraphicsCallbacks {
        struct_size: std::mem::offset_of!(RvgGraphicsCallbacks, scanout_written) as u32,
        destroy: None,
        scanout_written: Some(scanout_written_cb),
        ..callbacks()
    };
    // SAFETY: a live table, its size the field's offset.
    let read = unsafe { sized::read(&cb) }.unwrap().unwrap();
    assert!(
        read.scanout_written.is_none(),
        "the field past the size was read"
    );
    let whole = RvgGraphicsCallbacks {
        struct_size: size_of::<RvgGraphicsCallbacks>() as u32,
        ..cb
    };
    // SAFETY: a live table of the library's size.
    let read = unsafe { sized::read(&whole) }.unwrap().unwrap();
    assert!(read.scanout_written.is_some());
    let c = config(&cb);
    let mut device = std::ptr::null_mut();
    // SAFETY: a live config and out-pointer; then a live device, released.
    unsafe {
        assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
        rvg_graphics_device_release(device);
    }
}

/// scanout_written names a span in BAR 2 by its region offset, one from `RGFX_SCANOUTS_OFFSET`
/// (display 1 and up on a device whose displays have a connected state) by its offset in BAR 5,
/// and a watch's end as BAR 0, offset 0 and length 0
#[test]
fn scanout_written_names_each_span_by_its_bar() {
    let (alloc, scanouts) = (
        RVG_GRAPHICS_ALLOCATIONS_OFFSET,
        reims_vgpu_graphics::wire::RGFX_SCANOUTS_OFFSET,
    );
    assert_eq!(
        scanout_bar(Some((alloc, 4096))),
        (RVG_GRAPHICS_PCI_BAR_REGION, alloc, 4096)
    );
    assert_eq!(
        scanout_bar(Some((scanouts + 0x1000, 64))),
        (RVG_GRAPHICS_PCI_BAR_SCANOUTS, 0x1000, 64)
    );
    assert_eq!(scanout_bar(None), (0, 0, 0));
}

/// The doorbell pages the host maps decide the wire's `DOORBELL_PAGES` (`FEATURES_HI` bit 14): a
/// config with `doorbell_pages` 1 offers it, one with 0 does not, and so does a config whose
/// `struct_size` ends before the field, whatever lies past it; any other value is refused. A
/// write of BAR 4 that names no bound page is dropped. A callback table whose `struct_size` ends
/// before `route_doorbell_page` is taken.
#[test]
fn the_doorbell_pages_the_host_maps_decide_the_feature() {
    const PAGES: u32 = 1 << 14;
    let offered = |c: &RvgGraphicsDeviceConfig| {
        let mut device = std::ptr::null_mut();
        // SAFETY: a live config and out-pointer; then a live device, released.
        unsafe {
            assert_eq!(rvg_graphics_device_create(c, &mut device), RVG_OK);
            let hi = rvg_graphics_device_mmio_read(device, 0x00c);
            rvg_graphics_device_doorbell_write(device, 0, 0x1000);
            rvg_graphics_device_release(device);
            hi & PAGES != 0
        }
    };
    let cb = RvgGraphicsCallbacks {
        struct_size: std::mem::offset_of!(RvgGraphicsCallbacks, route_doorbell_page) as u32,
        destroy: None,
        ..callbacks()
    };
    let mut c = config(&cb);
    assert!(!offered(&c));
    c.doorbell_pages = 1;
    assert!(offered(&c));
    c.struct_size = std::mem::offset_of!(RvgGraphicsDeviceConfig, doorbell_pages) as u32;
    assert!(!offered(&c));
    c.struct_size = size_of::<RvgGraphicsDeviceConfig>() as u32;
    c.doorbell_pages = 2;
    let mut device = std::ptr::null_mut();
    // SAFETY: a live config and out-pointer.
    assert_eq!(
        unsafe { rvg_graphics_device_create(&c, &mut device) },
        RVG_ERR_INVALID_ARGUMENT
    );
}

/// `MULTI_DISPLAY`, `FEATURES_HI` bit 16, read from a device made from `c`, with what reading
/// each display and one past them answers.
fn displays_of(c: &RvgGraphicsDeviceConfig) -> (bool, Vec<(RvgStatus, u32, u32)>, RvgDisplayCoord) {
    const MULTI_DISPLAY: u32 = 1 << 16;
    let mut device = std::ptr::null_mut();
    // SAFETY: a live config and out-pointer; then a live device, its reads given NULL buffers
    // and writable sizes, released.
    unsafe {
        assert_eq!(rvg_graphics_device_create(c, &mut device), RVG_OK);
        let hi = rvg_graphics_device_mmio_read(device, 0x00c);
        let reads = (0..=RVG_GRAPHICS_DISPLAYS_MAX)
            .map(|display| {
                let (mut width, mut height) = (7, 7);
                let status = rvg_graphics_device_read_display_at(
                    device,
                    display,
                    std::ptr::null_mut(),
                    0,
                    &mut width,
                    &mut height,
                );
                (status, width, height)
            })
            .collect();
        let past = rvg_graphics_device_cursor_position_at(device, RVG_GRAPHICS_DISPLAYS_MAX);
        rvg_graphics_device_release(device);
        (hi & MULTI_DISPLAY != 0, reads, past)
    }
}

/// A config's `display_count` makes that many displays, 0 and 1 one, as a config whose
/// `struct_size` ends before the field: two or more offer `MULTI_DISPLAY`, and each display reads
/// back at its mode, 1920 x 1080 with no window, where a display past them is refused with a
/// size of 0 x 0 and its cursor at (0, 0); a callback table whose `struct_size` ends before
/// `cursor_glyph_at` is taken
#[test]
fn the_display_count_makes_the_displays() {
    let cb = RvgGraphicsCallbacks {
        struct_size: std::mem::offset_of!(RvgGraphicsCallbacks, cursor_glyph_at) as u32,
        destroy: None,
        ..callbacks()
    };
    let shown = (RVG_ERR_INVALID_ARGUMENT, 1920, 1080);
    let past = (RVG_ERR_INVALID_ARGUMENT, 0, 0);
    let mut c = config(&cb);
    for count in 0..=RVG_GRAPHICS_DISPLAYS_MAX {
        c.display_count = count;
        let (multi, reads, cursor) = displays_of(&c);
        let made = count.max(1) as usize;
        assert_eq!(multi, made > 1, "{count} displays");
        assert!(
            reads[..made].iter().all(|r| *r == shown),
            "{count}: {reads:?}"
        );
        assert!(
            reads[made..].iter().all(|r| *r == past),
            "{count}: {reads:?}"
        );
        assert_eq!(cursor, RvgDisplayCoord { x: 0, y: 0 });
    }
    // A host built before the field reads one display whatever lies past its size.
    c.display_count = 3;
    c.struct_size = std::mem::offset_of!(RvgGraphicsDeviceConfig, display_count) as u32;
    let (multi, reads, _) = displays_of(&c);
    assert!(!multi);
    assert_eq!(reads[1], past);
}

/// A device with no window offers its config's headless mode, its width rounded down to a
/// multiple of 16 and its height to even, as each display's read answers it, a share of the
/// scanout's room on a device of several; 0 in either is 1920 x 1080, as it is for a config whose
/// `struct_size` ends before the fields
#[test]
fn a_headless_device_offers_the_configs_headless_mode() {
    let cb = RvgGraphicsCallbacks {
        destroy: None,
        ..callbacks()
    };
    let mut c = config(&cb);
    let read = |c: &RvgGraphicsDeviceConfig| displays_of(c).1[0];
    for ((w, h), size) in [
        ((2560, 1441), (2560, 1440)),
        ((1366, 768), (1360, 768)),
        ((3840, 0), (1920, 1080)),
        ((0, 0), (1920, 1080)),
    ] {
        (c.headless_mode_width, c.headless_mode_height) = (w, h);
        assert_eq!(
            read(&c),
            (RVG_ERR_INVALID_ARGUMENT, size.0, size.1),
            "{w}x{h}"
        );
    }
    // Two displays share the room, each offered the same mode where it fits.
    (c.headless_mode_width, c.headless_mode_height) = (2560, 1440);
    c.display_count = 2;
    let (_, reads, _) = displays_of(&c);
    assert_eq!(reads[0], reads[1]);
    // A host built before the fields offers 1920 x 1080 whatever lies past its size.
    c.display_count = 0;
    c.struct_size = std::mem::offset_of!(RvgGraphicsDeviceConfig, headless_mode_width) as u32;
    assert_eq!(read(&c), (RVG_ERR_INVALID_ARGUMENT, 1920, 1080));
}

/// Each display of a device without a window offers its own of the config's `headless_modes`, in
/// place of `headless_mode_width` x `headless_mode_height` for every display; NULL keeps those
/// for every display, as a config whose `struct_size` ends before the field does whatever lies
/// past its size
#[test]
fn each_headless_display_offers_its_own_of_the_configs_modes() {
    let cb = RvgGraphicsCallbacks {
        destroy: None,
        ..callbacks()
    };
    let mut c = config(&cb);
    (c.headless_mode_width, c.headless_mode_height) = (2560, 1440);
    c.display_count = 2;
    let one = displays_of(&c).1;
    let modes = [
        RvgDisplayCoord { x: 1920, y: 1080 },
        RvgDisplayCoord { x: 1366, y: 768 },
    ];
    c.headless_modes = modes.as_ptr();
    let reads = displays_of(&c).1;
    assert_eq!(reads[0], (RVG_ERR_INVALID_ARGUMENT, 1920, 1080));
    assert_eq!(reads[1], (RVG_ERR_INVALID_ARGUMENT, 1360, 768));
    c.struct_size = std::mem::offset_of!(RvgGraphicsDeviceConfig, headless_modes) as u32;
    assert_eq!(displays_of(&c).1, one);
    // Past that size the field is not read: not even a pointer no array of sizes can start at.
    c.headless_modes = std::ptr::without_provenance(1);
    assert_eq!(displays_of(&c).1, one);
}

/// A display count past `RVG_GRAPHICS_DISPLAYS_MAX`, display windows not given exactly where
/// display 0's window is, and a window whose ratio steps by more than 256 pixels, are refused once
/// the tables are the library's, running their destroys
#[test]
fn refused_display_configs() {
    let cb = callbacks();
    let window = RvgWindowConfig {
        struct_size: size_of::<RvgWindowConfig>() as u32,
        callbacks: std::ptr::null(),
        mode_width: 0,
        mode_height: 0,
        ratio_width: 0,
        ratio_height: 0,
    };
    let one: [*const RvgWindowConfig; 1] = [&window];
    let none: [*const RvgWindowConfig; 1] = [std::ptr::null()];
    let refused = |c: &RvgGraphicsDeviceConfig| {
        let mut device = std::ptr::null_mut();
        let before = DESTROYS.load(Ordering::SeqCst);
        // SAFETY: a live config and out-pointer.
        let status = unsafe { rvg_graphics_device_create(c, &mut device) };
        assert!(device.is_null());
        (status, DESTROYS.load(Ordering::SeqCst) - before)
    };
    let mut c = config(&cb);
    c.display_count = RVG_GRAPHICS_DISPLAYS_MAX + 1;
    assert_eq!(refused(&c), (RVG_ERR_INVALID_ARGUMENT, 1));
    // Windows of displays 1 and up with no window of display 0's.
    c.display_count = 2;
    c.display_windows = one.as_ptr();
    assert_eq!(refused(&c), (RVG_ERR_INVALID_ARGUMENT, 1));
    // Display 0's window with none of display 1's, or a NULL one.
    c.window = &window;
    c.display_windows = std::ptr::null();
    assert_eq!(refused(&c), (RVG_ERR_INVALID_ARGUMENT, 1));
    c.display_windows = none.as_ptr();
    assert_eq!(refused(&c), (RVG_ERR_INVALID_ARGUMENT, 1));
    // Windows given for a device of one display.
    c.display_count = 1;
    c.display_windows = one.as_ptr();
    assert_eq!(refused(&c), (RVG_ERR_INVALID_ARGUMENT, 1));
    // A window whose ratio, 43:18, steps by 688 x 288 pixels: display 0's, and display 1's.
    let wide = RvgWindowConfig {
        ratio_width: 43,
        ratio_height: 18,
        ..window
    };
    c.display_windows = std::ptr::null();
    c.window = &wide;
    assert_eq!(refused(&c), (RVG_ERR_INVALID_ARGUMENT, 1));
    let wide_second: [*const RvgWindowConfig; 1] = [&wide];
    c.display_count = 2;
    c.window = &window;
    c.display_windows = wide_second.as_ptr();
    assert_eq!(refused(&c), (RVG_ERR_INVALID_ARGUMENT, 1));
}

/// A config's `connected_displays` gives an x86-64 guest's device of several displays a
/// connected state: it offers DISPLAY_CONNECT, has scanouts of 256 MiB right past its region,
/// which open as the guest's write that takes the bit returns and close as a reset returns, and
/// takes plugs and unplugs; 0, and a config whose `struct_size` ends before the field, make a
/// device without one, which has no scanouts and refuses a plug. Refused: a mask without
/// display 0, with a bit past the count, on a device of one display or an arm64 guest's, and a
/// `connected` other than 0 or 1
#[test]
fn the_connected_displays_make_a_connected_state() {
    use reims_vgpu_graphics::wire;
    const DRIVER_FEATURES_EXT: u64 = wire::RGFX_REG_DRIVER_FEATURES_EXT as u64;
    const FEATURES_EXT: u64 = wire::RGFX_REG_FEATURES_EXT as u64;
    const STATUS: u64 = wire::RGFX_REG_STATUS as u64;
    let bit = wire::RGFX_FEATURE_EXT_DISPLAY_CONNECT;
    let cb = RvgGraphicsCallbacks {
        destroy: None,
        ..callbacks()
    };
    let made = |c: &RvgGraphicsDeviceConfig| {
        let mut device = std::ptr::null_mut();
        // SAFETY: a live config and out-pointer.
        let status = unsafe { rvg_graphics_device_create(c, &mut device) };
        (status, device)
    };
    let mut c = config(&cb);
    c.display_count = 4;
    c.connected_displays = 0b0011;
    let (status, device) = made(&c);
    assert_eq!(status, RVG_OK);
    // SAFETY: a live device, its sizes writable, released last.
    unsafe {
        assert_eq!(
            rvg_graphics_device_mmio_read(device, FEATURES_EXT) & bit,
            bit
        );
        let mut region = 0;
        let base = rvg_graphics_device_region(device, &mut region);
        let mut size = 7;
        let scanouts = rvg_graphics_device_scanouts(device, &mut size);
        assert_eq!(size, 256 << 20);
        assert_eq!(scanouts as usize - base as usize, region as usize);
        assert_eq!(rvg_graphics_device_scanouts_open(device), 0);
        rvg_graphics_device_mmio_write_taking(device, DRIVER_FEATURES_EXT, bit);
        assert_eq!(rvg_graphics_device_scanouts_open(device), 1);
        rvg_graphics_device_mmio_write_taking(device, STATUS, 0);
        assert_eq!(rvg_graphics_device_scanouts_open(device), 0);
        rvg_graphics_device_mmio_write_taking(device, DRIVER_FEATURES_EXT, bit);
        assert_eq!(rvg_graphics_device_scanouts_open(device), 1);
        rvg_graphics_device_reset(device);
        assert_eq!(rvg_graphics_device_scanouts_open(device), 0);
        // A plug while the guest has not taken the bit, here since the reset, is refused.
        assert_eq!(
            rvg_graphics_device_set_display_connected(device, 2, 1),
            RVG_ERR_INVALID_ARGUMENT
        );
        rvg_graphics_device_mmio_write_taking(device, DRIVER_FEATURES_EXT, bit);
        assert_eq!(
            rvg_graphics_device_set_display_connected(device, 2, 1),
            RVG_OK
        );
        assert_eq!(
            rvg_graphics_device_set_display_connected(device, 2, 1),
            RVG_OK
        );
        assert_eq!(
            rvg_graphics_device_set_display_connected(device, 1, 0),
            RVG_OK
        );
        assert_eq!(
            rvg_graphics_device_set_display_connected(device, 0, 0),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rvg_graphics_device_set_display_connected(device, 4, 1),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rvg_graphics_device_set_display_connected(device, 1, 2),
            RVG_ERR_INVALID_ARGUMENT
        );
        rvg_graphics_device_release(device);
    }
    let without = |c: &RvgGraphicsDeviceConfig| {
        let (status, device) = made(c);
        assert_eq!(status, RVG_OK);
        // SAFETY: a live device, its size writable, released last.
        unsafe {
            let offered = rvg_graphics_device_mmio_read(device, FEATURES_EXT) & bit;
            let mut size = 7;
            let scanouts = rvg_graphics_device_scanouts(device, &mut size);
            rvg_graphics_device_mmio_write_taking(device, DRIVER_FEATURES_EXT, bit);
            let open = rvg_graphics_device_scanouts_open(device);
            let plug = rvg_graphics_device_set_display_connected(device, 1, 1);
            rvg_graphics_device_release(device);
            (offered, scanouts.is_null(), size, open, plug)
        }
    };
    let plain = (0, true, 0, 0, RVG_ERR_INVALID_ARGUMENT);
    c.connected_displays = 0;
    assert_eq!(without(&c), plain);
    // A host built before the field makes none, whatever lies past its size.
    c.connected_displays = 0b1;
    c.struct_size = std::mem::offset_of!(RvgGraphicsDeviceConfig, connected_displays) as u32;
    assert_eq!(without(&c), plain);
    c.struct_size = size_of::<RvgGraphicsDeviceConfig>() as u32;
    for (count, mask, arch) in [
        (4, 0b0010, RVG_GUEST_ARCH_X86_64),
        (2, 0b0101, RVG_GUEST_ARCH_X86_64),
        (1, 0b0001, RVG_GUEST_ARCH_X86_64),
        (4, 0b0001, RVG_GUEST_ARCH_ARM64),
    ] {
        c.display_count = count;
        c.connected_displays = mask;
        c.guest_arch = arch;
        assert_eq!(made(&c), (RVG_ERR_INVALID_ARGUMENT, std::ptr::null_mut()));
    }
}

static MOVES: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C-unwind" fn cursor_moved(_ctx: *mut c_void) {
    MOVES.fetch_add(1, Ordering::SeqCst);
}

/// The host is told of each move of the cursor, a reset's among them, and reads where the hot
/// spot is
#[test]
fn the_host_is_told_of_the_cursor_s_moves() {
    let moves = || {
        let cb = RvgGraphicsCallbacks {
            destroy: None,
            cursor_move: Some(cursor_moved),
            ..callbacks()
        };
        let c = config(&cb);
        let mut device = std::ptr::null_mut();
        let before = MOVES.load(Ordering::SeqCst);
        // SAFETY: a live config and out-pointer; then a live device, released.
        let at = unsafe {
            assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
            rvg_graphics_device_reset(device);
            for _ in 0..2000 {
                if MOVES.load(Ordering::SeqCst) > before {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            // Past a move the display thread would run late.
            std::thread::sleep(std::time::Duration::from_millis(20));
            let at = rvg_graphics_device_cursor_position(device);
            rvg_graphics_device_release(device);
            at
        };
        assert_eq!(at, RvgDisplayCoord { x: 0, y: 0 });
        MOVES.load(Ordering::SeqCst) - before
    };
    assert_eq!(moves(), 1);
}

/// The read of the display: with no buffer it is refused, with the mode's size given, 1920 x
/// 1080 with no window; a buffer short of the mode's pixels is refused with nothing written; a
/// buffer of them is read, black where the guest has no scanout, the size pointers NULL
#[test]
fn a_graphics_device_s_display_reads_back() {
    let cb = RvgGraphicsCallbacks {
        destroy: None,
        ..callbacks()
    };
    let c = config(&cb);
    let mut device = std::ptr::null_mut();
    let (mut width, mut height) = (0, 0);
    let mut dst = vec![7u8; 1920 * 1080 * 4];
    // SAFETY: a live config and out-pointer; then a live device, `dst` holding the lengths
    // given, the size pointers writable or NULL; the device is released.
    unsafe {
        assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
        assert_eq!(
            rvg_graphics_device_read_display(
                device,
                std::ptr::null_mut(),
                0,
                &mut width,
                &mut height
            ),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!((width, height), (1920, 1080));
        assert_eq!(
            rvg_graphics_device_read_display(
                device,
                dst.as_mut_ptr(),
                dst.len() - 1,
                &mut width,
                &mut height
            ),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert!(dst.iter().all(|b| *b == 7), "a refused read wrote");
        assert_eq!(
            rvg_graphics_device_read_display(
                device,
                dst.as_mut_ptr(),
                dst.len(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            RVG_OK
        );
        rvg_graphics_device_release(device);
    }
    assert!(dst.chunks(4).all(|p| p == [0, 0, 0, 0xff]), "not black");
}

/// What the queue's service thread spends copying an out-of-line command buffer's message of each
/// length, under the allocator the library ships with (this crate's global one): the copy out of
/// its block (`Region::read_held`, the one copy the host makes), and that copy copied once more,
/// as the hand-off to the buffer's lane did before it kept the device's copy
/// (`reims_vgpu::graphics`, `Host::command_buffer`). Prints each one's p50 over 200 rounds from
/// the same block, and the second copy's share.
#[test]
#[ignore = "a measurement, run by hand in a release build: prints a command buffer's copy cost"]
#[allow(clippy::disallowed_methods)] // a measurement: the wall clock's time
fn command_buffer_copy_cost() {
    use std::hint::black_box;
    use std::time::Instant;

    use reims_vgpu_graphics::region::Region;
    use reims_vgpu_graphics::wire::RGFX_CONTEXT_ALLOCATIONS_OFFSET;

    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const SPAN: usize = 8 << 20;
    let region = Region::new(BLOCK as usize + SPAN).unwrap();
    region.grant(1, BLOCK, SPAN as u64);
    assert!(region.write(BLOCK, &vec![0x5a; SPAN]));
    let p50 = |f: &dyn Fn() -> usize| {
        let mut us: Vec<f64> = (0..200)
            .map(|_| {
                let t0 = Instant::now();
                black_box(f());
                t0.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        us.sort_by(f64::total_cmp);
        us[us.len() / 2]
    };
    for len in [32usize << 10, 64 << 10, 256 << 10, 1 << 20, 5 << 20] {
        let one = p50(&|| region.read_held(1, BLOCK, len).unwrap().len());
        let two = p50(&|| {
            let copy = region.read_held(1, BLOCK, len).unwrap();
            black_box(copy.to_vec()).len()
        });
        println!(
            "command_buffer_copy_cost: {} KiB: one copy p50 {one:.1} us, two {two:.1} us \
             (the second {:.1} us, {:.0}%)",
            len >> 10,
            two - one,
            100.0 * (two - one) / two
        );
    }
}

/// What the pool's host callbacks were asked, for [`a_pool_s_pieces_reach_the_host_and_back`].
static POOL_ASKS: parking_lot::Mutex<Vec<(bool, u64, u64)>> = parking_lot::Mutex::new(Vec::new());

unsafe extern "C-unwind" fn pool_add(
    _ctx: *mut c_void,
    physical_address: u64,
    host_address: *mut c_void,
    length: u64,
) {
    assert!(!host_address.is_null());
    POOL_ASKS.lock().push((true, physical_address, length));
}

unsafe extern "C-unwind" fn pool_remove(_ctx: *mut c_void, physical_address: u64, length: u64) {
    POOL_ASKS.lock().push((false, physical_address, length));
}

/// A host says its hypervisor takes no cacheable mapping of the GPU's own memory as guest memory
/// with `pool_host_memory` 1, and says nothing with 0, as a config whose `struct_size` ends before
/// the field does, whatever lies past it; any other value is refused. On the testkit's platform,
/// whose pool's blocks are the process's own memory, host memory already, a device with a pool
/// takes either, on every OS, the pool then answering its range; on the rt platform, which of the
/// pool's blocks the word picks is `reims_vgpu`'s (`graphics::pool_source`).
#[test]
fn a_pool_s_host_memory_blocks_are_the_host_s_ask() {
    const BASE: u64 = 52 << 30;
    let with_pool = RvgGraphicsCallbacks {
        pool_add: Some(pool_add),
        pool_remove: Some(pool_remove),
        destroy: None,
        ..callbacks()
    };
    let config = |host_memory: u32, struct_size: usize| RvgGraphicsDeviceConfig {
        struct_size: struct_size as u32,
        pool_physical_address: BASE,
        pool_physical_length: 2 << 20,
        pool_host_memory: host_memory,
        ..config(&with_pool)
    };
    let whole = size_of::<RvgGraphicsDeviceConfig>();
    let before = std::mem::offset_of!(RvgGraphicsDeviceConfig, pool_host_memory);
    let made = |host_memory, size| {
        let c = config(host_memory, size);
        let mut device = std::ptr::null_mut();
        // SAFETY: a live config and out-pointer; then a live device, released.
        unsafe {
            let status = rvg_graphics_device_create(&c, &mut device);
            if status == RVG_OK {
                let mut length = 0;
                assert_eq!(rvg_graphics_device_pool_range(device, &mut length), BASE);
                assert_eq!(length, 2 << 20);
                rvg_graphics_device_release(device);
            }
            status
        }
    };
    assert_eq!(made(0, whole), RVG_OK);
    assert_eq!(made(7, before), RVG_OK, "a size before the field: 0");
    assert_eq!(made(2, whole), RVG_ERR_INVALID_ARGUMENT);
    assert_eq!(made(1, whole), RVG_OK);
}

/// A pool needs both of its callbacks and a range of whole 2 MiB; a device without one refuses
/// the pool's calls and answers no range; a device with one takes as much of the range as the
/// GPU's memory heaps hold, in whole 2 MiB, at most all of it, grows on the host's ask, on its
/// pool thread, takes the host's word that it added the piece once, and its removal; a config of
/// the fourth version, whose `struct_size` ends before the pool's fields, has no pool whatever
/// lies past its size
#[test]
fn a_pool_s_pieces_reach_the_host_and_back() {
    const BASE: u64 = 52 << 30;
    let plain = RvgGraphicsCallbacks {
        destroy: None,
        ..callbacks()
    };
    let with_pool = RvgGraphicsCallbacks {
        pool_add: Some(pool_add),
        pool_remove: Some(pool_remove),
        ..plain
    };
    let mut device = std::ptr::null_mut();
    // SAFETY: live configs and out-pointers; then live devices, released.
    unsafe {
        for (cb, address, length) in [
            (&plain, BASE, 64 << 30),
            (&with_pool, BASE + 4096, 64 << 30),
            (&with_pool, BASE, (64 << 30) + 4096),
            (&with_pool, BASE, 0),
        ] {
            let c = RvgGraphicsDeviceConfig {
                pool_physical_address: address,
                pool_physical_length: length,
                ..config(cb)
            };
            assert_eq!(
                rvg_graphics_device_create(&c, &mut device),
                RVG_ERR_INVALID_ARGUMENT,
                "{address:#x} {length:#x}"
            );
        }
        // The fourth version: no pool, whatever its fields hold.
        let c = RvgGraphicsDeviceConfig {
            struct_size: std::mem::offset_of!(RvgGraphicsDeviceConfig, pool_physical_address)
                as u32,
            pool_physical_address: BASE,
            pool_physical_length: 64 << 30,
            ..config(&plain)
        };
        assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
        assert_eq!(
            rvg_graphics_device_pool_grow(device, 1),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rvg_graphics_device_pool_added(device, BASE),
            RVG_ERR_INVALID_ARGUMENT
        );
        let mut length = 1;
        assert_eq!(rvg_graphics_device_pool_range(device, &mut length), 0);
        assert_eq!(length, 0);
        rvg_graphics_device_release(device);

        // 2 MiB, less than any GPU's memory heaps: all of it.
        let c = RvgGraphicsDeviceConfig {
            pool_physical_address: BASE,
            pool_physical_length: 2 << 20,
            ..config(&with_pool)
        };
        assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
        assert_eq!(rvg_graphics_device_pool_range(device, &mut length), BASE);
        assert_eq!(length, 2 << 20);
        rvg_graphics_device_release(device);

        // 1 TiB, more than any GPU's memory heaps: the heaps', in whole 2 MiB.
        const ROOM: u64 = 1 << 40;
        let c = RvgGraphicsDeviceConfig {
            pool_physical_address: BASE,
            pool_physical_length: ROOM,
            ..config(&with_pool)
        };
        assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
        assert_eq!(
            rvg_graphics_device_pool_range(device, std::ptr::null_mut()),
            BASE
        );
        assert_eq!(rvg_graphics_device_pool_range(device, &mut length), BASE);
        assert!(length > 0 && length < ROOM, "{length:#x}");
        assert_eq!(length % (2 << 20), 0, "{length:#x}");
        assert_eq!(
            rvg_graphics_device_pool_grow(device, 0),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(rvg_graphics_device_pool_grow(device, 1), RVG_OK);
        for _ in 0..10_000 {
            if !POOL_ASKS.lock().is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(*POOL_ASKS.lock(), [(true, BASE, reims_vgpu::BLOCK_LEN)]);
        assert_eq!(rvg_graphics_device_pool_added(device, BASE), RVG_OK);
        assert_eq!(
            rvg_graphics_device_pool_added(device, BASE),
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rvg_graphics_device_pool_removed(device, BASE + reims_vgpu::BLOCK_LEN),
            RVG_ERR_INVALID_ARGUMENT
        );
        // The host removes its pieces before the release, and the release asks it nothing.
        assert_eq!(rvg_graphics_device_pool_removed(device, BASE), RVG_OK);
        rvg_graphics_device_release(device);
    }
    assert_eq!(POOL_ASKS.lock().len(), 1);
}

/// The quiesce ahead of the exit takes no handle: on a platform with nothing on a GPU it answers
/// true, whatever its bound, and again at a second call
#[test]
fn a_quiesce_ahead_of_the_exit_with_nothing_to_stop_answers_true() {
    assert!(rvg_quiesce_for_exit(0));
    assert!(rvg_quiesce_for_exit(5_000));
}

/// The write of the counts takes no handle and writes the process's degradation counts on stderr
/// before it returns, again only where they changed since, and the library's build line at each
/// write; and the pacing line at a write from 2 to 60 s after the one before it, over the span
/// between the two, none sooner; each line after its time: in a child, since the counts are the
/// process's
#[test]
fn a_write_of_the_counts_writes_their_line_before_it_returns() {
    use reims_vgpu_vulkan::core::logging::untimed;
    const CODE: &str = "test-c-api-write-counts";
    const CHILD: &str = "RVG_WRITE_COUNTS_CHILD";
    if std::env::var_os(CHILD).is_some() {
        reims_vgpu_vulkan::answer::count_kind(CODE);
        rvg_write_counts();
        eprintln!("first write returned");
        rvg_write_counts();
        eprintln!("second write returned");
        reims_vgpu_vulkan::answer::count_kind(CODE);
        rvg_write_counts();
        eprintln!("third write returned");
        std::thread::sleep(std::time::Duration::from_millis(2_100));
        rvg_write_counts();
        eprintln!("fourth write returned");
        return;
    }
    let test = "graphics::tests::a_write_of_the_counts_writes_their_line_before_it_returns";
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let ours: Vec<&str> = (stderr.lines())
        .filter(|l| untimed(l).starts_with("reims-vgpu: "))
        .collect();
    assert!(
        ours.len() >= 7 && ours.iter().all(|l| untimed(l) != *l),
        "each line after its time: {stderr}"
    );
    let seen: Vec<&str> = (stderr.lines().map(untimed))
        .filter(|l| l.starts_with("reims-vgpu: degradation counts:") || l.ends_with("returned"))
        .collect();
    let counted = |l: &str, n: u64| l.contains(&format!("{CODE} {n}"));
    assert!(
        matches!(
            seen[..],
            [one, "first write returned", "second write returned", two, "third write returned",
             "fourth write returned"]
                if counted(one, 1) && counted(two, 2)
        ),
        "{stderr}"
    );
    let builds = (stderr.lines().map(untimed))
        .filter(|l| l.starts_with("reims-vgpu: build "))
        .count();
    assert_eq!(builds, 4, "{stderr}");
    let pacing: Vec<&str> = (stderr.lines().map(untimed))
        .filter(|l| l.starts_with("reims-vgpu: pacing") || l.ends_with("returned"))
        .collect();
    assert!(
        matches!(
            pacing[..],
            [.., "third write returned", line, "fourth write returned"]
                if line.starts_with("reims-vgpu: pacing over 2.")
                    && line.contains(" s: presents 0.0/s; gpu ")
                    && line.contains("; cpu vcpu 0% (no threads), ours ")
        ),
        "{stderr}"
    );
}

/// The host's word that it slept, or that the VM runs again after a stop, reaches a guest whose
/// started driver took the wire's `RESUMED` (`FEATURES_EXT` bit 8), at each call, and no other
#[test]
fn a_resumed_guest_is_told_at_each_call_where_it_took_resumed() {
    use reims_vgpu_graphics::wire::{
        RGFX_CONTROL_COMPLETE_OFFSET, RGFX_EVT_RESUMED, RGFX_FEATURE_EXT_RESUMED,
        RGFX_FEATURE_EXT_STOP_REQUEST, RGFX_REG_DRIVER_FEATURES_EXT, RGFX_REG_STATUS,
        RGFX_STATUS_DRIVER_READY,
    };
    /// The ring's header, then its messages, of which a `RESUMED` is the 16 bytes of its header.
    const RING_HEADER: usize = 256;
    const TOLD: usize = 16;
    let cb = callbacks();
    let c = config(&cb);
    for (takes, told) in [
        (RGFX_FEATURE_EXT_RESUMED, 2),
        (RGFX_FEATURE_EXT_STOP_REQUEST, 0),
    ] {
        let mut device = std::ptr::null_mut();
        let mut size = 0;
        // SAFETY: a live config and out-pointer; then a live device, whose region is read inside
        // its bounds before the release.
        unsafe {
            assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
            rvg_graphics_device_resumed(device);
            rvg_graphics_device_mmio_write_taking(
                device,
                RGFX_REG_DRIVER_FEATURES_EXT.into(),
                takes,
            );
            rvg_graphics_device_mmio_write_taking(
                device,
                RGFX_REG_STATUS.into(),
                RGFX_STATUS_DRIVER_READY,
            );
            rvg_graphics_device_resumed(device);
            rvg_graphics_device_resumed(device);
            let ring = rvg_graphics_device_region(device, &mut size)
                .cast::<u8>()
                .add(RGFX_CONTROL_COMPLETE_OFFSET as usize + RING_HEADER);
            let posted = (0..4)
                .filter(|n| ring.add(n * TOLD).cast::<u32>().read_volatile() == RGFX_EVT_RESUMED)
                .count();
            rvg_graphics_device_release(device);
            assert_eq!(posted, told, "takes {takes:#x}");
        }
    }
}

/// Every host offers the wire's `STOP_REQUEST` (`FEATURES_EXT` bit 5), and a request reaches only
/// a guest whose driver took it since the last reset: 0 before any driver, 1 once one took it, 0
/// again after a reset
#[test]
fn a_stop_request_is_asked_only_of_a_guest_that_took_it() {
    use reims_vgpu_graphics::wire::{
        RGFX_FEATURE_EXT_STOP_REQUEST, RGFX_REG_DRIVER_FEATURES_EXT, RGFX_REG_FEATURES_EXT,
        RGFX_REG_STATUS, RGFX_STATUS_DRIVER_READY,
    };
    let cb = callbacks();
    let c = config(&cb);
    let mut device = std::ptr::null_mut();
    // SAFETY: a live config and out-pointer; then a live device, released.
    unsafe {
        assert_eq!(rvg_graphics_device_create(&c, &mut device), RVG_OK);
        assert_ne!(
            rvg_graphics_device_mmio_read(device, RGFX_REG_FEATURES_EXT.into())
                & RGFX_FEATURE_EXT_STOP_REQUEST,
            0,
            "offered"
        );
        assert_eq!(rvg_graphics_device_request_stop(device), 0, "no driver");
        rvg_graphics_device_mmio_write_taking(
            device,
            RGFX_REG_DRIVER_FEATURES_EXT.into(),
            RGFX_FEATURE_EXT_STOP_REQUEST,
        );
        rvg_graphics_device_mmio_write_taking(
            device,
            RGFX_REG_STATUS.into(),
            RGFX_STATUS_DRIVER_READY,
        );
        assert_eq!(
            rvg_graphics_device_mmio_read(device, RGFX_REG_DRIVER_FEATURES_EXT.into()),
            RGFX_FEATURE_EXT_STOP_REQUEST,
            "taken"
        );
        assert_eq!(rvg_graphics_device_request_stop(device), 1, "taken");
        rvg_graphics_device_reset(device);
        assert_eq!(rvg_graphics_device_request_stop(device), 0, "reset");
        rvg_graphics_device_release(device);
    }
}
