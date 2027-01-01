//! A device of several displays ([`GraphicsConfig::display_count`]): the counts and windows it
//! takes, each display's read-back, and each display's cursor at the host's callbacks; and a
//! window's pointer driving the guest's own mouse (`POINTER_MOTION`).

use reims_vgpu_graphics::Spot;
use reims_vgpu_window::beyond::Hold;
use reims_vgpu_window::game::Game;
use reims_vgpu_window::{GuestScroll, GuestTouch, Landed, MomentumPhase, ScrollPhase};

use super::*;

/// A headless device of `count` displays on the testkit's platform, with `callbacks`.
fn headless_of(count: u32, callbacks: GraphicsCallbacks) -> GraphicsDevice<FakePlatform> {
    let config = GraphicsConfig {
        callbacks,
        display_count: count,
        ..GraphicsConfig::default()
    };
    GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap()
}

/// Whether `device` offers `MULTI_DISPLAY`, in `FEATURES_HI`.
fn offers_multi_display(device: &GraphicsDevice<FakePlatform>) -> bool {
    let hi = u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32;
    hi & RGFX_FEATURE_MULTI_DISPLAY != 0
}

/// A count of 0 makes one display, as 1 does, and a device of one display offers no
/// `MULTI_DISPLAY`; 2 to 4 make that many, each offering it; 5 is refused, and so are display
/// windows not given exactly where display 0 has one: one for each display from 1
#[test]
fn the_display_count_makes_one_to_four_displays() {
    for (count, made) in [(0, 1), (1, 1), (2, 2), (3, 3), (4, 4)] {
        let device = headless_of(count, GraphicsCallbacks::default());
        assert_eq!(device.display_count(), made, "count {count}");
        assert_eq!(offers_multi_display(&device), made > 1, "count {count}");
    }
    let refused = |config: GraphicsConfig| {
        GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).err()
    };
    let five = GraphicsConfig {
        display_count: 5,
        ..GraphicsConfig::default()
    };
    assert_eq!(refused(five), Some(Error::InvalidArgument));
    let windows_without_window = GraphicsConfig {
        display_count: 2,
        display_windows: vec![WindowConfig::default()],
        ..GraphicsConfig::default()
    };
    assert_eq!(
        refused(windows_without_window),
        Some(Error::InvalidArgument)
    );
    let one_window_short = GraphicsConfig {
        display_count: 3,
        window: Some(WindowConfig::default()),
        display_windows: vec![WindowConfig::default()],
        ..GraphicsConfig::default()
    };
    assert_eq!(refused(one_window_short), Some(Error::InvalidArgument));
}

/// Each display of a headless device reads back at 1920 × 1080, black with no scanout, and its
/// cursor is at (0, 0); a read of a display past the count is refused, and its cursor is there too
#[test]
fn each_display_reads_back_and_one_past_the_count_is_refused() {
    let device = headless_of(2, GraphicsCallbacks::default());
    for display in 0..2 {
        let (size, pixels) = read_of(&device, display).unwrap();
        assert_eq!(size, (1920, 1080), "display {display}");
        assert_eq!(pixels.len(), 1920 * 1080 * 4, "display {display}");
        assert!(
            pixels.chunks(4).all(|px| px == [0, 0, 0, 0xff]),
            "display {display}"
        );
        assert_eq!(device.cursor_position(display), (0, 0));
    }
    assert_eq!(read_of(&device, 2), Err(Error::InvalidArgument));
    assert_eq!(device.cursor_position(2), (0, 0));
}

/// What the host's cursor callbacks of every display were told, in order: the display, then
/// what.
type ToldAt = Arc<Mutex<Vec<(u32, Told)>>>;

/// The host's cursor callbacks, recording what they are told of which display.
fn telling_at(told: &ToldAt) -> GraphicsCallbacks {
    let at = |told: &ToldAt| Arc::clone(told);
    let (glyph, show, moved) = (at(told), at(told), at(told));
    let glyph_of =
        |g: &CursorGlyph<'_>| Told::Glyph(g.width, g.height, g.hot_spot, g.rgba.to_vec());
    GraphicsCallbacks {
        cursor_glyph: Some(Arc::new(move |display, g: &CursorGlyph<'_>| {
            glyph.lock().push((display, glyph_of(g)));
        })),
        cursor_show: Some(Arc::new(move |display, s| {
            show.lock().push((display, Told::Show(s)));
        })),
        cursor_move: Some(Arc::new(move |display| {
            moved.lock().push((display, Told::Move));
        })),
        ..GraphicsCallbacks::default()
    }
}

/// `SET_CURSOR` of `display`, a 1 × 1 image at `slot`.
fn set_cursor(display: u32, slot: u64) -> Vec<u8> {
    RgfxSetCursor {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_CURSOR, 0, 0),
        display,
        width: 1,
        height: 1,
        hot_x: 0,
        hot_y: 0,
        reserved_24: 0,
        offset: slot,
    }
    .as_bytes()
    .to_vec()
}

/// `MOVE_CURSOR` of `display` to (`x`, `y`), shown.
fn move_cursor(display: u32, x: i32, y: i32) -> Vec<u8> {
    RgfxMoveCursor {
        header: RgfxMsgHeader::of(RGFX_CMD_MOVE_CURSOR, 0, 0),
        display,
        x,
        y,
        visible: 1,
    }
    .as_bytes()
    .to_vec()
}

/// Display 1's cursor, set and moved by a guest that took `MULTI_DISPLAY`, reaches the host by
/// the callbacks naming display 1, and `cursor_position(1)` reads it, while nothing is told of
/// display 0's, which stays at (0, 0); a reset puts display 1's at (0, 0) too
#[test]
fn display_1_s_cursor_reaches_the_host_under_its_number() {
    let told: ToldAt = Arc::new(Mutex::new(Vec::new()));
    let device = headless_of(2, telling_at(&told));
    let wait = |count: usize| {
        eventually(|| told.lock().len() >= count);
        let told = told.lock();
        assert_eq!(told.len(), count, "{told:?}");
        told.iter()
            .map(|(display, t)| format!("{display} {t:?}"))
            .collect::<Vec<_>>()
    };
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_MULTI_DISPLAY >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let slot = device.region_size() - RGFX_CURSOR_SPAN;
    // SAFETY: the slot lies in the device's region, mapped while the device lives.
    unsafe {
        guest.write(slot as usize, &[10, 20, 30, 255]);
    }
    assert_eq!(
        answered(&device, &mut guest, set_cursor(1, slot)),
        RGFX_STATUS_OK
    );
    guest.send(&device, move_cursor(1, 100, 50));
    let glyph = Told::Glyph(1, 1, (0, 0), vec![30, 20, 10, 255]);
    assert_eq!(
        wait(3),
        [format!("1 {glyph:?}"), "1 Show(1)".into(), "1 Move".into()]
    );
    assert_eq!(device.cursor_position(1), (100, 50));
    assert_eq!(device.cursor_position(0), (0, 0));

    device.reset();
    // Each display's cursor goes to (0, 0), display 0's first, and display 1's hides with its
    // image gone.
    assert_eq!(wait(6)[3..], ["0 Move", "1 Show(0)", "1 Move"]);
    assert_eq!(device.cursor_position(1), (0, 0));
}

/// A guest that did not take `MULTI_DISPLAY` sees display 0 alone: its `SET_CURSOR` of display 1
/// is answered `NO_DISPLAY`, and no callback of display 1's is told anything
#[test]
fn a_guest_that_did_not_take_multi_display_has_no_display_1_cursor() {
    let told: ToldAt = Arc::new(Mutex::new(Vec::new()));
    let device = headless_of(2, telling_at(&told));
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let slot = device.region_size() - RGFX_CURSOR_SPAN;
    // SAFETY: the slot lies in the device's region, mapped while the device lives.
    unsafe {
        guest.write(slot as usize, &[10, 20, 30, 255]);
    }
    assert_eq!(
        answered(&device, &mut guest, set_cursor(1, slot)),
        RGFX_STATUS_NO_DISPLAY
    );
    assert_eq!(
        answered(&device, &mut guest, set_cursor(0, slot)),
        RGFX_STATUS_OK
    );
    eventually(|| !told.lock().is_empty());
    assert!(told.lock().iter().all(|(display, _)| *display == 0));
}

/// A one-display window's pointer, moving the guest's tablet while a guest that reports where its
/// hidden cursor goes hides it, asks the guest where that cursor went (`POINTER_LOOK`), as each
/// window's pointer does on a device of several displays, and the position goes on to the tablet:
/// without the look, the hide of a game in a VM of one display would never count as a game's
#[test]
fn a_one_display_window_s_pointer_asks_where_the_hidden_cursor_goes() {
    let told: Arc<Mutex<Vec<(u16, u16)>>> = Arc::default();
    let tablet = Arc::clone(&told);
    let mut window = WindowConfig::default();
    window.callbacks.pointer = Some(Arc::new(move |x, y, _width, _height, _buttons| {
        tablet.lock().push((x, y));
    }));
    let config = GraphicsConfig {
        window: Some(window),
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POINTER_MOTION >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let places = RgfxHiddenPlaces {
        header: RgfxMsgHeader::of(RGFX_CMD_HIDDEN_PLACES, 0, 0),
        reports: 1,
        reserved_14: 0,
    };
    carried(&device, &mut guest, places.as_bytes().to_vec());
    let hide = RgfxMoveCursor {
        header: RgfxMsgHeader::of(RGFX_CMD_MOVE_CURSOR, 0, 0),
        display: 0,
        x: 10,
        y: 10,
        visible: 0,
    };
    carried(&device, &mut guest, hide.as_bytes().to_vec());
    let window = device.window_of(0).unwrap();
    window.pointer_from_beyond(20, 30, 1920, 1080, 0);
    let look = RgfxPointerLook::read_from_bytes(&guest.event().expect("a POINTER_LOOK")).unwrap();
    assert_eq!(
        (look.header.r#type, look.display),
        (RGFX_EVT_POINTER_LOOK, 0)
    );
    assert_eq!(
        *told.lock(),
        [(20, 30)],
        "the position goes on to the tablet"
    );
}

/// A window's pointer on a device of several displays tells a guest that took `POINTER_OVER`
/// that the host's pointer is over the window's display: `POINTER_OVER` of that display at the
/// event's point, with its buttons, is published, and the host's pointer callback, which moves
/// the guest's tablet, waits until the guest's cursor shows on the window's display, so the
/// tablet never puts the cursor at the event's spot of the display it is still on; a button's
/// change goes on at once, and the guest is told once
#[test]
fn a_window_s_pointer_tells_the_guest_its_display_and_waits_for_its_cursor() {
    let device = headless_of(2, GraphicsCallbacks::default());
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        ((RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER) >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let producer = device.region_base() as usize + RGFX_CONTROL_COMPLETE_OFFSET as usize;
    // Each call's point, buttons and the completion ring's producer as the call saw it.
    type Calls = Mutex<Vec<(u16, u16, u32, u64)>>;
    let seen: Arc<Calls> = Arc::default();
    let at = Arc::clone(&seen);
    let mut config = WindowConfig::default();
    config.callbacks.pointer = Some(Arc::new(move |x, y, _width, _height, buttons| {
        // SAFETY: the control completion ring's producer, in the device's region, which stays
        // mapped while the device lives.
        let produced = unsafe { AtomicU64::from_ptr(producer as *mut u64).load(Ordering::SeqCst) };
        at.lock().push((x, y, buttons, produced));
    }));
    let link = Arc::new(OnceLock::new());
    let _ = link.set(device.device.pointer_link());
    crate::window::tell_pointer(&mut config, 1, &link);
    let pointer = config.callbacks.pointer.clone().unwrap();
    pointer(100, 50, 1920, 1080, 0);
    let p = RgfxPointerOver::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!(
        (p.header.r#type, p.display, p.x, p.y, p.buttons),
        (RGFX_EVT_POINTER_OVER, 1, 100, 50, 0)
    );
    pointer(101, 51, 1920, 1080, 0);
    assert!(
        seen.lock().is_empty(),
        "held while the cursor is on display 0"
    );
    pointer(101, 51, 1920, 1080, reims_vgpu_window::BUTTON_LEFT);
    // The button's change went on, after the event was published.
    assert_eq!(
        *seen.lock(),
        [(101, 51, reims_vgpu_window::BUTTON_LEFT, 32)]
    );
    guest.send(&device, move_cursor(1, 101, 51));
    assert_eq!(answered(&device, &mut guest, vblank(0, 0)), RGFX_STATUS_OK);
    pointer(102, 52, 1920, 1080, reims_vgpu_window::BUTTON_LEFT);
    assert_eq!(seen.lock().len(), 2, "the cursor is on display 1");
    assert_eq!(seen.lock()[1].0, 102);
    assert!(guest.quiet_for(100), "told once");
}

/// `SET_VBLANK` of `display`.
fn vblank(display: u32, enabled: u32) -> Vec<u8> {
    RgfxSetVblank {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_VBLANK, 0, 0),
        display,
        enabled,
    }
    .as_bytes()
    .to_vec()
}

/// A command `command` of no answer, then one answered, so the first is carried out.
fn carried<P: ApiPlatform>(device: &GraphicsDevice<P>, guest: &mut Guest, command: Vec<u8>) {
    guest.send(device, command);
    assert_eq!(answered(device, guest, vblank(0, 0)), RGFX_STATUS_OK);
}

/// Two displays side by side as the guest placed them, display 1 right of display 0, each with a
/// window whose pointer callback records what it is told, and display 0's window's side of the
/// guest's desktop ([`crate::window::Desktop`]).
struct SideBySide {
    device: GraphicsDevice<FakePlatform>,
    guest: Guest,
    /// What the windows' pointer callbacks were told, in order.
    told: Arc<Mutex<Vec<String>>>,
    desktop: Arc<crate::window::Desktop>,
    /// Display 0's window's side of the desktop.
    beyond: Arc<dyn reims_vgpu_window::PointerBeyond>,
}

fn side_by_side() -> SideBySide {
    let told: Arc<Mutex<Vec<String>>> = Arc::default();
    let window = |display: u32| {
        let told = Arc::clone(&told);
        let mut config = WindowConfig::default();
        config.callbacks.pointer = Some(Arc::new(move |x, y, w, h, buttons| {
            told.lock()
                .push(format!("{display}: {x},{y} of {w}x{h} {buttons}"));
        }));
        config
    };
    let config = GraphicsConfig {
        display_count: 2,
        window: Some(window(0)),
        display_windows: vec![window(1)],
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        ((RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER | RGFX_FEATURE_DISPLAY_BOUNDS)
            >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    for display in 0..2u32 {
        let scanout = RgfxSetScanout {
            header: RgfxMsgHeader::of(RGFX_CMD_SET_SCANOUT, 0, 0),
            display,
            width: 1920,
            height: 1080,
            stride: 7680,
            offset: RGFX_ALLOCATIONS_OFFSET + u64::from(display) * (64 << 20),
        };
        assert_eq!(
            answered(&device, &mut guest, scanout.as_bytes().to_vec()),
            RGFX_STATUS_OK
        );
        let bounds = RgfxDisplayBounds {
            header: RgfxMsgHeader::of(RGFX_CMD_DISPLAY_BOUNDS, 0, 0),
            display,
            min_x: 1920 * display as i32,
            min_y: 0,
            max_x: 1920 * (display as i32 + 1),
            max_y: 1080,
            reserved_24: 0,
        };
        carried(&device, &mut guest, bounds.as_bytes().to_vec());
    }
    // Display 0's window as the device gives it its desktop.
    let link = Arc::new(OnceLock::new());
    let _ = link.set(device.device.pointer_link());
    let desktop = crate::window::Desktop::new(link);
    desktop.set_windows(
        (0..2)
            .map(|display| device.window_of(display).map(|w| Arc::downgrade(&w)))
            .collect(),
    );
    let mut config = WindowConfig::default();
    desktop.give(&mut config, 0);
    let beyond = config.callbacks.beyond.unwrap();
    SideBySide {
        device,
        guest,
        told,
        desktop,
        beyond,
    }
}

/// A drag's pointer held at display 0's window's edge where the guest placed display 1 goes on
/// through display 1's window: the guest is told `POINTER_OVER` of display 1 with the drag's
/// button, display 1's host callback gets the positions once the guest's cursor shows there, and
/// back over display 0 the pointer is display 0's window's again, the guest told it
#[test]
fn a_captured_pointer_past_the_shared_edge_goes_on_through_the_other_display_s_window() {
    let SideBySide {
        device,
        mut guest,
        told,
        beyond,
        ..
    } = side_by_side();
    let windows: Vec<_> = (0..2)
        .map(|display| Arc::downgrade(&device.window_of(display).unwrap()))
        .collect();
    let left = reims_vgpu_window::BUTTON_LEFT;
    let mode = (1920, 1080);

    // The drag's click and its move to the edge, through display 0's window.
    let zero = windows[0].upgrade().unwrap();
    zero.pointer_from_beyond(1919, 500, 1920, 1080, left);
    assert!(beyond.adjoins((1919, 500), mode, (1, 0)));
    assert!(!beyond.adjoins((1919, 500), mode, (0, 1)));
    assert!(beyond.leave((1919, 500), mode));
    assert_eq!(beyond.moved((2.0, 0.0), left), Landed::Elsewhere);
    let p = RgfxPointerOver::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!((p.display, p.x, p.y, p.buttons), (1, 1, 500, left));
    assert_eq!(beyond.moved((3.0, 0.0), left), Landed::Elsewhere);
    assert_eq!(
        *told.lock(),
        ["0: 1919,500 of 1920x1080 1"],
        "held until the cursor is on 1"
    );
    carried(&device, &mut guest, move_cursor(1, 4, 500));
    assert_eq!(beyond.moved((1.0, 2.0), left), Landed::Elsewhere);
    assert_eq!(told.lock()[1], "1: 5,502 of 1920x1080 1");
    // The button comes up on display 1; back over display 0, the guest is told it.
    assert_eq!(beyond.moved((0.0, 0.0), 0), Landed::Elsewhere);
    assert_eq!(told.lock()[2], "1: 5,502 of 1920x1080 0");
    assert_eq!(
        beyond.moved((-10.0, 0.0), 0),
        Landed::Here {
            at: (1915, 502),
            mode
        }
    );
    let p = RgfxPointerOver::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!((p.display, p.x, p.y, p.buttons), (0, 1915, 502, 0));
    beyond.come_back();
    assert_eq!(
        beyond.moved((1.0, 0.0), 0),
        Landed::Lost,
        "the window's again"
    );
}

/// A drag's last button up with its pointer over display 1 hands the drop to display 1's window,
/// at the guest's cursor there, which puts the host's pointer over that pixel of its image, so the
/// two agree; the pointer is display 0's window's again. A drag that came back first hands nothing
#[test]
fn a_drag_s_end_past_the_shared_edge_puts_the_host_s_pointer_on_the_guest_s_cursor() {
    let SideBySide {
        device,
        mut guest,
        told,
        desktop,
        beyond,
    } = side_by_side();
    let left = reims_vgpu_window::BUTTON_LEFT;
    let mode = (1920, 1080);
    device
        .window_of(0)
        .unwrap()
        .pointer_from_beyond(1919, 500, 1920, 1080, left);
    assert!(beyond.leave((1919, 500), mode));
    assert_eq!(beyond.moved((2.0, 0.0), left), Landed::Elsewhere);
    let p = RgfxPointerOver::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!((p.display, p.x, p.y), (1, 1, 500));
    carried(&device, &mut guest, move_cursor(1, 1, 500));
    assert_eq!(beyond.moved((4.0, 2.0), left), Landed::Elsewhere);
    // The button comes up over display 1, then the drag drops there.
    assert_eq!(beyond.moved((0.0, 0.0), 0), Landed::Elsewhere);
    assert_eq!(told.lock().last().unwrap(), "1: 5,502 of 1920x1080 0");
    beyond.dropped();
    assert_eq!(
        *desktop.handed.lock(),
        [Spot {
            display: 1,
            x: 5,
            y: 502,
            width: 1920,
            height: 1080
        }]
    );
    assert_eq!(
        beyond.moved((1.0, 0.0), 0),
        Landed::Lost,
        "the window's again"
    );
    // A drag that came back over display 0 before its end hands nothing.
    assert!(beyond.leave((1919, 500), mode));
    beyond.come_back();
    beyond.dropped();
    assert_eq!(desktop.handed.lock().len(), 1);
}

/// A device with a window offers `POINTER_MOTION`, and a headless one does not; a window the
/// device gives the guest's mouse ([`crate::window::give_motion`]), one with a pointer callback,
/// is told how long the guest has hidden its cursor, and its motion reaches a guest that took
/// `POINTER_MOTION` as the event, and its scrolling a guest that named its devices that scroll as
/// `SCROLL`, or as `SCROLL_STEP` with its phases where they glide; a window with no pointer
/// callback is given no mouse
#[test]
fn a_window_s_device_offers_pointer_motion_and_drives_the_guest_s_mouse() {
    let offers = |device: &GraphicsDevice<FakePlatform>| {
        let hi = u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32;
        hi & RGFX_FEATURE_POINTER_MOTION != 0
    };
    assert!(!offers(&headless_of(1, GraphicsCallbacks::default())));
    let with_pointer = || {
        let mut config = WindowConfig::default();
        config.callbacks.pointer = Some(Arc::new(|_x, _y, _width, _height, _buttons| {}));
        config
    };
    let config = GraphicsConfig {
        window: Some(with_pointer()),
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    assert!(offers(&device));
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POINTER_MOTION >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let link = Arc::new(OnceLock::new());
    let _ = link.set(device.device.pointer_link());
    let mut no_pointer = WindowConfig::default();
    crate::window::give_motion(&mut no_pointer, &link);
    assert!(
        no_pointer.callbacks.motion.is_none(),
        "no pointer, no mouse"
    );
    let mut config = with_pointer();
    crate::window::give_motion(&mut config, &link);
    let mouse = config.callbacks.motion.unwrap();
    assert_eq!(
        mouse.hidden_for(),
        None,
        "the guest has not hidden its cursor"
    );
    let hide = RgfxMoveCursor {
        header: RgfxMsgHeader::of(RGFX_CMD_MOVE_CURSOR, 0, 0),
        display: 0,
        x: 10,
        y: 10,
        visible: 0,
    };
    carried(&device, &mut guest, hide.as_bytes().to_vec());
    assert!(mouse.hidden_for().is_some(), "hidden on its one display");
    assert!(mouse.moved((5, -3), 1, reims_vgpu_window::BUTTON_LEFT));
    let m = RgfxPointerMotion::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!(
        (m.header.r#type, m.dx, m.dy, m.wheel, m.buttons),
        (RGFX_EVT_POINTER_MOTION, 5, -3, 1, RGFX_POINTER_BUTTON_LEFT)
    );
    carried(&device, &mut guest, move_cursor(0, 10, 10));
    assert_eq!(mouse.hidden_for(), None, "shown again");
    // The guest's devices that scroll take the window's scrolling, sideways to the right.
    let turned = |delta| GuestScroll {
        delta,
        glide: true,
        ..GuestScroll::default()
    };
    let swiped = |delta, phase, momentum| GuestScroll {
        delta,
        precise: true,
        phase,
        momentum,
        ..GuestScroll::default()
    };
    assert!(!mouse.scrolled(turned((1, 2))), "no devices named");
    let mut devices = RgfxScrollDevices {
        header: RgfxMsgHeader::of(RGFX_CMD_SCROLL_DEVICES, 0, 0),
        devices: RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_PRECISE,
        reserved_14: 0,
    };
    carried(&device, &mut guest, devices.as_bytes().to_vec());
    let scroll = |guest: &mut Guest| {
        let s = RgfxScroll::read_from_bytes(&guest.event().unwrap()).unwrap();
        assert_eq!(s.header.r#type, RGFX_EVT_SCROLL);
        (s.notches_up, s.notches_right, s.fine_up, s.fine_right)
    };
    assert!(mouse.scrolled(turned((1, 2))));
    assert_eq!(scroll(&mut guest), (1, -2, 0, 0));
    let began = swiped((256, 512), ScrollPhase::Began, MomentumPhase::None);
    assert!(mouse.scrolled(began));
    assert_eq!(scroll(&mut guest), (0, 0, 256, -512));
    devices.devices |= RGFX_SCROLL_DEVICE_GLIDE | RGFX_SCROLL_DEVICE_PHASES;
    carried(&device, &mut guest, devices.as_bytes().to_vec());
    let step = |guest: &mut Guest| {
        let s = RgfxScrollStep::read_from_bytes(&guest.event().unwrap()).unwrap();
        assert_eq!(s.header.r#type, RGFX_EVT_SCROLL_STEP);
        (
            (s.notches_up, s.notches_right, s.fine_up, s.fine_right),
            (s.flags, s.phase, s.momentum),
        )
    };
    assert!(mouse.scrolled(turned((1, 2))));
    assert_eq!(
        step(&mut guest),
        ((1, -2, 0, 0), (RGFX_SCROLL_STEP_GLIDE, 0, 0))
    );
    mouse.end_glide();
    assert_eq!(
        step(&mut guest),
        ((0, 0, 0, 0), (RGFX_SCROLL_STEP_END, 0, 0))
    );
    use {MomentumPhase as M, ScrollPhase as P};
    for (phase, momentum, sent) in [
        (P::MayBegin, M::None, (RGFX_SCROLL_PHASE_MAY_BEGIN, 0)),
        (P::Cancelled, M::None, (RGFX_SCROLL_PHASE_CANCELLED, 0)),
        (P::Began, M::None, (RGFX_SCROLL_PHASE_BEGAN, 0)),
        (P::Changed, M::None, (RGFX_SCROLL_PHASE_CHANGED, 0)),
        (P::Ended, M::None, (RGFX_SCROLL_PHASE_ENDED, 0)),
        (P::None, M::Began, (0, RGFX_SCROLL_PHASE_BEGAN)),
        (P::None, M::Changed, (0, RGFX_SCROLL_PHASE_CHANGED)),
        (P::None, M::Ended, (0, RGFX_SCROLL_PHASE_ENDED)),
    ] {
        assert!(mouse.scrolled(swiped((256, 512), phase, momentum)));
        assert_eq!(step(&mut guest), ((0, 0, 256, -512), (0, sent.0, sent.1)));
    }
    // A mouse of an arm64 guest's takes a wheel's notches but those the host accelerated.
    let named = std::mem::replace(&mut devices.devices, RGFX_SCROLL_DEVICE_NOTCHES);
    carried(&device, &mut guest, devices.as_bytes().to_vec());
    assert!(!mouse.scrolled(swiped((256, 512), P::None, M::None)));
    assert!(!mouse.scrolled(GuestScroll {
        accelerated: true,
        ..turned((1, 2))
    }));
    assert!(mouse.scrolled(turned((1, 2))));
    assert_eq!(
        step(&mut guest),
        ((1, -2, 0, 0), (RGFX_SCROLL_STEP_GLIDE, 0, 0))
    );
    devices.devices = named;
    // The guest's trackpad takes the fingers on the host's touchpad.
    let finger = GuestTouch {
        finger: 9,
        x: -300,
        y: 200,
    };
    assert!(!mouse.takes_touches() && !mouse.touched(&[finger], 77));
    devices.devices |= RGFX_SCROLL_DEVICE_TOUCHES;
    carried(&device, &mut guest, devices.as_bytes().to_vec());
    assert!(mouse.takes_touches() && mouse.touched(&[finger], 77));
    let t = RgfxTouches::read_from_bytes(&guest.event().unwrap()).unwrap();
    let on = t.fingers[0];
    assert_eq!(
        (t.header.r#type, t.count, t.time_us, on.finger, on.x, on.y),
        (RGFX_EVT_TOUCHES, 1, 77, 9, -300, 200)
    );
}

/// The modes display 0 lists in `device`'s answer to a `GET_DISPLAYS` (the guest took no
/// `DISPLAY_SCALE`), each its width, height and rate, in the order listed; a `DISPLAY_CHANGED`
/// before the answer is passed over.
fn listed_modes(device: &GraphicsDevice<FakePlatform>, guest: &mut Guest) -> Vec<[u32; 3]> {
    let ask = RgfxGetDisplays {
        header: RgfxMsgHeader::of(RGFX_CMD_GET_DISPLAYS, 0, 0),
    };
    guest.send(device, ask.as_bytes().to_vec());
    let bytes = loop {
        let bytes = guest.event().expect("DISPLAYS");
        if RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0.r#type == RGFX_EVT_DISPLAYS {
            break bytes;
        }
    };
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    (0..word(32) as usize)
        .map(|i| [0, 4, 8].map(|at| word(36 + i * 12 + at)))
        .collect()
}

/// The rates of [`listed_modes`], each once, in the order listed.
fn listed_rates(device: &GraphicsDevice<FakePlatform>, guest: &mut Guest) -> Vec<u32> {
    let mut rates: Vec<u32> = (listed_modes(device, guest).iter())
        .map(|&[_, _, rate]| rate)
        .collect();
    rates.dedup();
    rates
}

/// A display without a window offers first the mode the host sets while the device runs
/// ([`GraphicsDevice::set_headless_mode`]), each side rounded down to even, at the rate it
/// offered: the guest is told with one `DISPLAY_CHANGED`, the mode it offers already tells it
/// nothing, and frames are of the new mode. A display at or past the count is refused, and so is
/// one with a window, its window open or closed.
#[test]
fn a_headless_display_offers_the_mode_the_host_sets() {
    let device = headless_of(1, GraphicsCallbacks::default());
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let first = |guest: &mut Guest| listed_modes(&device, guest)[0];
    assert_eq!(first(&mut guest), [1920, 1080, 60_000]);
    device.set_headless_mode(0, 2560, 1441).unwrap();
    let changed = next_event(&mut guest, RGFX_EVT_DISPLAY_CHANGED);
    let changed = RgfxDisplayChanged::read_from_bytes(&changed).unwrap();
    assert_eq!(changed.display, 0);
    assert_eq!(first(&mut guest), [2560, 1440, 60_000]);
    let frame = device.display_frame_at(0, 0).unwrap().expect("a frame");
    assert_eq!(frame.size(), (2560, 1440));
    drop(frame);
    device.set_headless_mode(0, 2560, 1440).unwrap();
    assert!(
        guest.quiet_for(100),
        "no DISPLAY_CHANGED for the mode it offers"
    );
    // The width is rounded down to even, as the height, and not to a multiple of 16.
    device.set_headless_mode(0, 2059, 1373).unwrap();
    next_event(&mut guest, RGFX_EVT_DISPLAY_CHANGED);
    assert_eq!(first(&mut guest), [2058, 1372, 60_000]);
    let frame = device.display_frame_at(0, 0).unwrap().expect("a frame");
    assert_eq!(frame.size(), (2058, 1372));
    drop(frame);
    assert!(matches!(
        device.set_headless_mode(1, 1280, 720),
        Err(Error::InvalidArgument)
    ));
    let (windowed, _platform) = windowed();
    assert!(matches!(
        windowed.set_headless_mode(0, 1280, 720),
        Err(Error::InvalidArgument)
    ));
    // Display 1 has a window, closed while the display is unplugged: refused all the same.
    let unplugged = plugged_of(2, 0b01);
    assert!(unplugged.window_of(1).is_none());
    assert!(matches!(
        unplugged.set_headless_mode(1, 1280, 720),
        Err(Error::InvalidArgument)
    ));
}

/// The rate a host sets for a display without a window while the device runs
/// ([`GraphicsDevice::set_headless_refresh`]) is the one the display offers first, before 120 and
/// 60 Hz where they are below it, to a guest that took `DISPLAY_RATE`: the guest is told of each
/// change, the size stays, and a mode set later keeps the rate. A rate below 1 Hz or above 1000 is
/// refused, and so are the displays a mode is refused for.
#[test]
fn a_headless_display_refreshes_at_the_rate_the_host_sets() {
    let device = headless_of(1, GraphicsCallbacks::default());
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_DISPLAY_RATE,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(listed_rates(&device, &mut guest), [60_000]);
    for (rate, offered) in [
        (240_000, &[240_000, 120_000, 60_000][..]),
        (120_000, &[120_000, 60_000]),
        (59_940, &[59_940]),
        (144_000, &[144_000, 120_000, 60_000]),
    ] {
        device.set_headless_refresh(0, rate).unwrap();
        next_event(&mut guest, RGFX_EVT_DISPLAY_CHANGED);
        assert_eq!(listed_rates(&device, &mut guest), offered);
        assert_eq!(listed_modes(&device, &mut guest)[0], [1920, 1080, rate]);
    }
    device.set_headless_refresh(0, 144_000).unwrap();
    assert!(
        guest.quiet_for(100),
        "no DISPLAY_CHANGED for the rate it offers"
    );
    device.set_headless_mode(0, 2560, 1440).unwrap();
    next_event(&mut guest, RGFX_EVT_DISPLAY_CHANGED);
    assert_eq!(listed_modes(&device, &mut guest)[0], [2560, 1440, 144_000]);
    for (display, rate) in [(0, 999), (0, 1_000_001), (1, 60_000)] {
        assert!(matches!(
            device.set_headless_refresh(display, rate),
            Err(Error::InvalidArgument)
        ));
    }
    let (windowed, _platform) = windowed();
    assert!(matches!(
        windowed.set_headless_refresh(0, 120_000),
        Err(Error::InvalidArgument)
    ));
}

/// A window's game takes no pointer of a guest that stands still at the hide's first move, with
/// nothing else on its ring: typing's hide, whose cursor the guest shows once it goes on, drives
/// nothing, and a game's hide drives the guest's mouse once the guest has answered for the settle
#[test]
fn a_guest_that_stands_still_keeps_its_pointer_until_it_answers() {
    let mut config = WindowConfig::default();
    config.callbacks.pointer = Some(Arc::new(|_x, _y, _width, _height, _buttons| {}));
    let config_of = GraphicsConfig {
        window: Some(config.clone()),
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config_of).unwrap();
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POINTER_MOTION >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let link = Arc::new(OnceLock::new());
    let _ = link.set(device.device.pointer_link());
    crate::window::give_motion(&mut config, &link);
    let mouse = config.callbacks.motion.unwrap();
    let hide = RgfxMoveCursor {
        header: RgfxMsgHeader::of(RGFX_CMD_MOVE_CURSOR, 0, 0),
        display: 0,
        x: 10,
        y: 10,
        visible: 0,
    };
    let mut game = Game::new();
    let at = (5.0, 5.0);
    // The guest takes the asks that are there and waits for none: display 0's refresh thread looks
    // at them too, so a move that begins nothing may be the last before the settle is done, with
    // no further ask to come. For the same reason the hide is waited for by its effect, not by an
    // answer an ask could come before.
    let takes = |guest: &mut Guest| {
        while let Some(ask) = guest.event_now() {
            let (header, _) = RgfxMsgHeader::read_from_prefix(&ask).unwrap();
            assert_eq!(header.r#type, RGFX_EVT_SUBMIT_ROOM);
        }
    };
    for shows in [true, false] {
        guest.send(&device, hide.as_bytes().to_vec());
        assert!(eventually(|| mouse.hidden_for().is_some()));
        assert_eq!(game.begin(mouse.as_ref(), at), None, "the first move");
        for _ in 0..200 {
            std::thread::sleep(Duration::from_millis(1));
            assert_eq!(game.begin(mouse.as_ref(), at), None, "it stands still");
        }
        if shows {
            guest.send(&device, move_cursor(0, 10, 10));
            assert!(eventually(|| mouse.hidden_for().is_none()));
            assert_eq!(game.begin(mouse.as_ref(), at), None, "shown");
            takes(&mut guest);
            continue;
        }
        let mut hold = None;
        assert!(
            eventually(|| {
                takes(&mut guest);
                hold = game.begin(mouse.as_ref(), at);
                hold.is_some()
            }),
            "it answers, and the settle is never done"
        );
        assert_eq!(hold, Some(Hold::Raw));
    }
}

/// A borderless window whose whole points come to a column less than its screen's pixels (1706
/// points at 1.5 on a 2560 × 1440 screen) offers its guest the screen's own size first; the same
/// window titled offers its own, to the step
#[test]
fn a_window_a_column_short_of_the_screen_it_fills_offers_the_screen_s_size() {
    let (device, _platform) = windowed();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    *device.shown.as_ref().unwrap().drawable.lock() = Some(Drawable {
        pixels: (2559, 1440),
        scale: 1.5,
    });
    let first = |guest: &mut Guest| listed_modes(&device, guest)[0];
    assert_eq!(first(&mut guest), [2544, 1440, 60_000]);
    let window = device.window_of(0).unwrap();
    window.fills(Some(reims_vgpu_window::HostScreen {
        id: 1,
        pixels: (2560, 1440),
        scale: 1.5,
        refresh_hz: 180.0,
        rates_hz: vec![180.0],
    }));
    assert_eq!(first(&mut guest), [2560, 1440, 180_000]);
    window.fills(None);
    assert_eq!(first(&mut guest), [2544, 1440, 60_000]);
}

/// A titled window's display offers each of its sizes at the rate of the screen it opened on
/// alone; a borderless one's, to a guest that took `DISPLAY_RATE`, at the rate of the screen it
/// fills, then again at each lower rate that screen lists at its size, and the rates of the next
/// screen it fills once it fills another
#[test]
fn a_borderless_window_s_display_offers_the_rates_of_the_screen_it_fills() {
    let (device, _platform) = windowed();
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_DISPLAY_RATE,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    assert_eq!(
        device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into()),
        RGFX_FEATURE_EXT_DISPLAY_RATE,
        "every host offers it"
    );
    let mut guest = Guest::new(&device);
    // Titled: the screen it opened on, 60 Hz in the tests, alone.
    assert_eq!(listed_rates(&device, &mut guest), [60_000]);
    // Borderless on a laptop panel, which lists 120 and 60 Hz at 3840 × 2400.
    let window = device.window_of(0).unwrap();
    let panel = reims_vgpu_window::HostScreen {
        id: 1,
        pixels: (3840, 2400),
        scale: 2.0,
        refresh_hz: 120.0,
        rates_hz: vec![120.0, 60.0],
    };
    window.fills(Some(panel));
    assert_eq!(listed_rates(&device, &mut guest), [120_000, 60_000]);
    // Moved to a 4K screen at 60 Hz, which lists 50 and 30 Hz too.
    window.fills(Some(reims_vgpu_window::HostScreen {
        id: 2,
        pixels: (3840, 2160),
        scale: 1.0,
        refresh_hz: 60.0,
        rates_hz: vec![60.0, 50.0, 30.0],
    }));
    assert_eq!(listed_rates(&device, &mut guest), [60_000, 50_000, 30_000]);
    // No screen found: the rate of the screen it opened on, alone.
    window.fills(None);
    assert_eq!(listed_rates(&device, &mut guest), [60_000]);
}

/// A titled window's display offers each of its sizes at the rate of the screen the window is on
/// alone, as the window system last told it ([`reims_vgpu_window::Window::is_on`]); before it
/// tells, the screen it opened on, 60 Hz in the tests. Dragged back and forth between a 120 Hz
/// screen and a 60 Hz one, the display tells the guest of each tell of a screen of another rate
/// with one `DISPLAY_CHANGED`, and of a tell of the screen it is on, or of another at its rate,
/// with none
#[test]
fn a_titled_window_s_display_offers_the_rate_of_the_screen_it_is_on() {
    let (device, _platform) = windowed();
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_DISPLAY_RATE,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(listed_rates(&device, &mut guest), [60_000]);
    let window = device.window_of(0).unwrap();
    let screen = |id, refresh_hz, rates_hz| reims_vgpu_window::HostScreen {
        id,
        pixels: (3840, 2160),
        scale: 2.0,
        refresh_hz,
        rates_hz,
    };
    // A 120 Hz panel that lists 60 Hz too, a 60 Hz screen, and another 60 Hz screen.
    let fast = screen(1, 120.0, vec![120.0, 60.0]);
    let slow = screen(2, 60.0, vec![60.0]);
    let other = screen(3, 60.0, vec![60.0, 50.0]);
    for (told, rate, changes) in [
        (&fast, 120_000_u32, true),
        (&fast, 120_000, false),
        (&slow, 60_000, true),
        (&other, 60_000, false),
        (&fast, 120_000, true),
        (&slow, 60_000, true),
    ] {
        window.is_on(Some(told.clone()));
        if changes {
            let changed = next_event(&mut guest, RGFX_EVT_DISPLAY_CHANGED);
            let changed = RgfxDisplayChanged::read_from_bytes(&changed).unwrap();
            assert_eq!(changed.display, 0, "on screen {}", told.id);
        }
        assert!(
            guest.quiet_for(100),
            "one DISPLAY_CHANGED at most, on screen {}",
            told.id
        );
        assert_eq!(
            listed_rates(&device, &mut guest),
            [rate],
            "on screen {}",
            told.id
        );
    }
}

/// The screen the device is given for a display, its window's or the headless one behind the
/// host's cursor ([`ScreenSlot`]), passes on its mode, its rates and the refresh rate set for
/// it ([`Screen::fixed_rate`]), which the device's list of modes is made from
#[test]
fn a_display_s_screen_passes_on_the_rate_set_for_it() {
    struct Set;
    impl Screen for Set {
        fn mode(&self) -> Mode {
            Mode {
                width: 1920,
                height: 1200,
                refresh_mhz: 120_000,
                scale_120ths: 240,
            }
        }
        fn rates(&self) -> Vec<u32> {
            vec![120_000, 60_000]
        }
        fn fixed_rate(&self) -> Option<u32> {
            Some(60_000)
        }
        fn host_rate(&self) -> Option<u32> {
            Some(120_000)
        }
        fn scanout(&self, _scanout: Option<Scanout>) {}
        fn present(&self) {}
        fn cursor_image(&self, _image: Option<CursorImage>) {}
        fn cursor_moved(&self, _x: i32, _y: i32, _visible: bool) {}
        fn power(&self, _on: bool) {}
    }
    let platform = Arc::new(FakePlatform::new());
    let cursor = Arc::new(HostCursor::new(&platform, &GraphicsCallbacks::default(), 0));
    let slot = ScreenSlot::new(Arc::new(Set), cursor, None);
    assert_eq!(
        (slot.mode(), slot.rates(), slot.fixed_rate()),
        (Set.mode(), Set.rates(), Some(60_000))
    );
    assert_eq!(slot.host_rate(), Some(120_000));
}

/// A device of `count` displays with a connected state, display `i` plugged in where bit `i` of
/// `mask` is set, each with a window (none open on the testkit's platform, which draws no sink).
fn plugged_of(count: u32, mask: u32) -> GraphicsDevice<FakePlatform> {
    let config = GraphicsConfig {
        display_count: count,
        window: Some(WindowConfig::default()),
        display_windows: (1..count).map(|_| WindowConfig::default()).collect(),
        connected_displays: Some(mask),
        ..GraphicsConfig::default()
    };
    GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap()
}

/// A connected state is made only for an x86-64 guest's device of two displays or more, with
/// display 0 plugged in and no bit at or past the count; only such a device offers
/// `DISPLAY_CONNECT` and has scanouts (BAR 5), right past its region. A device without one, an
/// arm64 guest's among them, offers no bit, has no scanouts, and refuses a plug
#[test]
fn a_connected_state_is_made_only_for_an_x86_64_guest_of_several_displays() {
    let refused = |count: u32, mask: u32, guest_arch: GuestArch| {
        let config = GraphicsConfig {
            display_count: count,
            connected_displays: Some(mask),
            guest_arch,
            ..GraphicsConfig::default()
        };
        GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).err()
    };
    let x86 = GuestArch::X86_64;
    assert_eq!(
        refused(1, 0b1, x86),
        Some(Error::InvalidArgument),
        "one display"
    );
    assert_eq!(
        refused(2, 0b10, x86),
        Some(Error::InvalidArgument),
        "display 0 out"
    );
    assert_eq!(
        refused(2, 0b101, x86),
        Some(Error::InvalidArgument),
        "a bit past"
    );
    assert_eq!(
        refused(4, 0b1, GuestArch::Arm64),
        Some(Error::InvalidArgument),
        "an arm64 guest"
    );
    let bit = RGFX_FEATURE_EXT_DISPLAY_CONNECT;
    let device = plugged_of(4, 0b1001);
    assert_eq!(device.mmio_read(RGFX_REG_FEATURES_EXT.into()) & bit, bit);
    let (scanouts, length) = device.scanouts().expect("scanouts");
    assert_eq!(length, RGFX_SCANOUTS_SPAN);
    assert_eq!(
        scanouts as usize - device.region_base() as usize,
        device.region_size() as usize
    );
    for guest_arch in [GuestArch::X86_64, GuestArch::Arm64] {
        let config = GraphicsConfig {
            display_count: 4,
            guest_arch,
            ..GraphicsConfig::default()
        };
        let plain = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
        assert_eq!(plain.mmio_read(RGFX_REG_FEATURES_EXT.into()) & bit, 0);
        assert!(plain.scanouts().is_none());
        assert_eq!(
            plain.set_display_connected(1, true),
            Err(Error::InvalidArgument)
        );
        plain.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bit);
        assert!(!plain.scanouts_open(), "{guest_arch:?}");
    }
}

/// The scanouts read open the moment the guest's write that takes `DISPLAY_CONNECT` returns,
/// and closed before it, once a write without the bit returns, and once a reset returns: the
/// host maps BAR 5 by it after each
#[test]
fn the_scanouts_open_as_the_take_returns_and_close_at_a_reset() {
    let device = plugged_of(2, 0b01);
    let bit = RGFX_FEATURE_EXT_DISPLAY_CONNECT;
    assert!(!device.scanouts_open());
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bit);
    assert!(device.scanouts_open());
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), 0);
    assert!(!device.scanouts_open());
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bit);
    assert!(device.scanouts_open());
    device.reset();
    assert!(!device.scanouts_open());
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bit);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert!(!device.scanouts_open(), "the guest's reset");
}

/// A plug while the guest has not taken `DISPLAY_CONNECT` (before its driver's take, or with a
/// driver that does not take the bit) is refused and opens no window, as the guest would not see
/// the display; once the guest takes it, the same plug opens the window
#[test]
fn a_plug_before_the_guest_s_take_opens_no_window() {
    let device = plugged_of(2, 0b01);
    assert_eq!(
        device.set_display_connected(1, true),
        Err(Error::InvalidArgument),
        "before any driver"
    );
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), 0);
    assert_eq!(
        device.set_display_connected(1, true),
        Err(Error::InvalidArgument),
        "a driver without the bit"
    );
    assert!(device.window_of(1).is_none());
    assert_eq!(
        device.set_display_connected(1, false),
        Ok(()),
        "an unplug of one unplugged"
    );
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_DISPLAY_CONNECT,
    );
    assert_eq!(device.set_display_connected(1, true), Ok(()));
    assert!(device.window_of(1).is_some());
}

/// On a device with a connected state, display 0's window opens at the start and those of the
/// other displays plugged in at the guest's take of `DISPLAY_CONNECT`, before its write returns:
/// a driver that writes the register without the bit, as one from before it does, opens none.
/// A display unplugged stays without one, and the windows stay open across a reset
#[test]
fn a_display_plugged_in_at_the_start_opens_its_window_at_the_guest_s_take() {
    let device = plugged_of(4, 0b0011);
    assert!(device.window_of(0).is_some());
    assert!(device.window_of(1).is_none(), "before the take");
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), 0);
    assert!(device.window_of(1).is_none(), "a driver without the bit");
    device.mmio_write_taking(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_DISPLAY_CONNECT,
    );
    assert!(device.window_of(1).is_some(), "at the take");
    assert!(
        device.window_of(2).is_none() && device.window_of(3).is_none(),
        "unplugged"
    );
    device.reset();
    assert!(device.window_of(1).is_some(), "across a reset");
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_DISPLAY_CONNECT,
    );
    assert_eq!(
        (0..4).filter(|&d| device.window_of(d).is_some()).count(),
        2,
        "a second take opens none again"
    );
}

/// A window opens only for a display plugged in. A plug opens the display's window, which takes
/// what the guest last told the display while it was unplugged (its scanout's mode, its cursor
/// image and place), and the guest is told with `DISPLAY_CHANGED`; an unplug closes the window,
/// and the display goes on with its mode at the window's rate alone, read back as before.
/// Display 0 is never unplugged, a display past the count is refused, and an unplug of a display
/// unplugged does nothing
#[test]
fn a_plug_opens_the_display_s_window_and_an_unplug_closes_it() {
    let device = plugged_of(2, 0b01);
    assert!(device.window_of(0).is_some());
    assert!(device.window_of(1).is_none(), "unplugged at the start");
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_MULTI_DISPLAY >> 32) as u32,
    );
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_DISPLAY_CONNECT,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    // Display 1's scanout, 64 x 32, in its room of BAR 5, and its cursor, while it is unplugged.
    let scanout = RgfxSetScanout {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_SCANOUT, 0, 0),
        display: 1,
        width: 64,
        height: 32,
        stride: 256,
        offset: RGFX_SCANOUTS_OFFSET,
    };
    assert_eq!(
        answered(&device, &mut guest, scanout.as_bytes().to_vec()),
        RGFX_STATUS_OK
    );
    let slot = device.region_size() - RGFX_CURSOR_SPAN;
    // SAFETY: the slot lies in the device's region, mapped while the device lives.
    unsafe {
        guest.write(slot as usize, &[10, 20, 30, 255]);
    }
    assert_eq!(
        answered(&device, &mut guest, set_cursor(1, slot)),
        RGFX_STATUS_OK
    );
    carried(&device, &mut guest, move_cursor(1, 10, 20));

    assert_eq!(device.set_display_connected(1, true), Ok(()));
    let window = device.window_of(1).expect("display 1's window");
    let changed = RgfxDisplayChanged::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!(
        (changed.header.r#type, changed.display),
        (RGFX_EVT_DISPLAY_CHANGED, 1)
    );
    assert_eq!(device.set_display_connected(1, true), Ok(()), "plugged in");
    // The window took the replayed place as its first, so the next move is the guest's own.
    carried(&device, &mut guest, move_cursor(1, 11, 20));
    let drawn = window.drawn_cursor().expect("the guest's cursor, replayed");
    assert_eq!((drawn.mode, drawn.at), ((64, 32), (11, 20)));
    assert_eq!((drawn.glyph.width, drawn.glyph.height), (1, 1));

    // On a screen above 120 Hz, whose rate alone a titled window's display offers.
    window.is_on(Some(reims_vgpu_window::HostScreen {
        id: 1,
        pixels: (3840, 2160),
        scale: 1.0,
        refresh_hz: 144.0,
        rates_hz: vec![144.0, 120.0, 60.0],
    }));
    let offered = || {
        let screen = device.plugs.slots[1].slot.screen();
        (screen.mode().refresh_mhz, screen.rates())
    };
    next_event(&mut guest, RGFX_EVT_DISPLAY_CHANGED);
    assert_eq!(offered(), (144_000, Vec::new()));
    assert_eq!(device.set_display_connected(1, false), Ok(()));
    assert_eq!(offered(), (144_000, Vec::new()), "as the window offered");
    assert!(window.is_closed());
    assert!(device.window_of(1).is_none());
    let changed = RgfxDisplayChanged::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!(changed.display, 1);
    assert_eq!(read_of(&device, 1).unwrap().0, (1920, 1080));
    assert_eq!(device.set_display_connected(1, false), Ok(()), "unplugged");
    assert_eq!(
        device.set_display_connected(0, false),
        Err(Error::InvalidArgument)
    );
    assert_eq!(
        device.set_display_connected(2, true),
        Err(Error::InvalidArgument)
    );
    assert!(device.window_of(0).is_some());
}

/// A save holds which displays are plugged in and the pictures in BAR 5, and its load into a
/// device made with display 1 unplugged plugs it in: BAR 5 is the guest's again and holds the
/// saved bytes, the display scans out where it did, and its window is open. The load of a save
/// whose guest never took display changes opens no window
#[test]
fn a_load_plugs_a_display_in_with_its_picture_and_its_window() {
    let saver = plugged_of(2, 0b01);
    let hi = (RGFX_FEATURE_MULTI_DISPLAY >> 32) as u32;
    saver.mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), hi);
    saver.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_DISPLAY_CONNECT,
    );
    saver.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let unplugged = saved(&saver).unwrap();
    assert_eq!(saver.set_display_connected(1, true), Ok(()));
    let mut guest = Guest::new(&saver);
    // Past the event of the plug: its DISPLAY_CHANGED.
    guest.event().unwrap();
    let scanout = RgfxSetScanout {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_SCANOUT, 0, 0),
        display: 1,
        width: 64,
        height: 32,
        stride: 256,
        offset: RGFX_SCANOUTS_OFFSET,
    };
    assert_eq!(
        answered(&saver, &mut guest, scanout.as_bytes().to_vec()),
        RGFX_STATUS_OK
    );
    let picture: Vec<u8> = (0..32 * 256).map(|i| (i % 251) as u8).collect();
    let (scanouts, length) = saver.scanouts().unwrap();
    // SAFETY: the picture and the last byte lie in the scanouts, mapped while the device lives and
    // written by nothing else.
    unsafe {
        std::ptr::copy_nonoverlapping(picture.as_ptr(), scanouts, picture.len());
        scanouts.add(length as usize - 1).write(77);
    }
    let bytes = saved(&saver).unwrap();
    assert!(!saver.device.is_quiesced(), "left running");

    let load = |bytes: &[u8]| {
        let loader = plugged_of(2, 0b01);
        // The host's part: BAR 2, of which this guest used the control rings.
        // SAFETY: both regions are mapped while their devices live and are longer than the rings,
        // and neither device touches them: one is idle, the other not loaded.
        unsafe {
            std::ptr::copy_nonoverlapping(
                saver.region_base(),
                loader.region_base(),
                RGFX_ALLOCATIONS_OFFSET as usize,
            );
        }
        assert_eq!(loaded(&loader, bytes), Ok(()));
        loader
    };
    let loader = load(&bytes);
    assert!(loader.scanouts_open());
    assert_eq!(loader.device.connected(1), Some(true));
    assert!(loader.window_of(1).is_some());
    let shown = loader.device.export_snapshot().displays[1].scanout.unwrap();
    assert_eq!((shown.width, shown.height), (64, 32));
    assert_eq!(shown.offset, RGFX_SCANOUTS_OFFSET);
    let (scanouts, length) = loader.scanouts().unwrap();
    // SAFETY: as above.
    let (first, last) = unsafe {
        (
            std::slice::from_raw_parts(scanouts, picture.len()),
            scanouts.add(length as usize - 1).read(),
        )
    };
    assert!(first == picture);
    assert_eq!(last, 77);

    let raised = Arc::new(AtomicU32::new(0));
    let one_display = headless(&raised);
    let (refused, lines) = with_error_lines(|| kind(loaded(&one_display, &bytes)));
    assert_eq!(refused, Err(Error::InvalidArgument));
    assert!(!one_display.device.is_quiesced());
    assert_eq!(lines.len(), 1, "{lines:?}");

    drop(loader);
    let loader = plugged_of(2, 0b01);
    assert_eq!(loaded(&loader, &unplugged), Ok(()));
    assert_eq!(loader.device.connected(1), Some(false));
    assert!(loader.window_of(1).is_none());
}

/// A load opens the window at the size the guest was last told, not at its config's: a window the
/// person had resized keeps its size over a suspend, and the guest its mode
#[test]
fn a_load_opens_the_window_at_the_size_the_guest_was_told() {
    let made = |loads_snapshot| {
        let config = GraphicsConfig {
            window: Some(WindowConfig::default()),
            loads_snapshot,
            ..GraphicsConfig::default()
        };
        GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap()
    };
    let saver = made(false);
    *saver.plugs.slots[0].shown.drawable.lock() = Some(Drawable {
        pixels: (1600, 900),
        scale: 1.0,
    });
    ask_displays(&saver);
    let told = || {
        let told = saver.device.export_snapshot().displays[0].told.clone();
        told.and_then(|modes| modes.first().copied())
    };
    for _ in 0..10_000 {
        if told().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let bytes = saved(&saver).unwrap();

    let loader = made(true);
    assert!(loader.window_of(0).is_none(), "before the load");
    // The host's part: BAR 2, of which this guest used the control rings.
    // SAFETY: both regions are mapped while their devices live and are longer than the rings, and
    // neither device touches them: one is idle, the other not loaded.
    unsafe {
        std::ptr::copy_nonoverlapping(
            saver.region_base(),
            loader.region_base(),
            RGFX_ALLOCATIONS_OFFSET as usize,
        );
    }
    assert_eq!(loaded(&loader, &bytes), Ok(()));
    let window = loader.window_of(0).expect("the load opens the window");
    assert_eq!(window.offered(), Some((1600, 900)));
    let mode = loader.plugs.slots[0].slot.screen().mode();
    assert_eq!((mode.width, mode.height), (1600, 900));
    assert_eq!(told().map(|m| (m.width, m.height)), Some((1600, 900)));
    // Its scale and its screen's rates are its own once it has drawn: until then the guest is told
    // of no other mode than before the save.
    let settled = |device: &GraphicsDevice<FakePlatform>| {
        let screen = device.plugs.slots[0].slot.screen();
        screen.settled()
    };
    assert!(settled(&saver), "opened at the device's start");
    assert!(!settled(&loader), "opened by the load, not drawn yet");
    loader.plugs.slots[0].shown.drawn(Drawable {
        pixels: (1600, 900),
        scale: 1.0,
    });
    assert!(settled(&loader), "drawn");
}

/// Blocks a load takes again at their addresses, each take in the platform's call log.
struct Replays {
    log: reims_vgpu_vulkan::core::testkit::CallLog,
}

/// The name a [`Replays`]' take has in the log.
const REPLAYED: &str = "takeBlockReplayed";

impl crate::pool::BlockSource for Replays {
    fn take_block(
        &self,
        _class: crate::pool::MemoryClass,
        _len: u64,
    ) -> Result<crate::pool::BlockInfo, crate::pool::BlockError> {
        (self.log).push(ObjId(0), "BlockSource", "takeBlock", Vec::new());
        Err(crate::pool::BlockError::OutOfMemory)
    }

    fn release_block(&self, _block: crate::pool::BlockId) -> Result<(), crate::pool::BlockError> {
        Ok(())
    }

    fn replay_identity(&self) -> Result<crate::pool::ReplayIdentity, String> {
        Ok(crate::pool::ReplayIdentity::default())
    }

    fn take_block_replayed(
        &self,
        cap: crate::pool::BlockCapture,
        _identity: &[u8],
    ) -> Result<crate::pool::BlockInfo, crate::pool::BlockError> {
        (self.log).push(ObjId(0), "BlockSource", REPLAYED, Vec::new());
        Ok(crate::pool::BlockInfo {
            id: crate::pool::BlockId(cap.gpu_address),
            class: cap.class,
            len: cap.len,
            gpu_address: cap.gpu_address,
            contents: None,
        })
    }

    fn write_private_block(
        &self,
        _block: crate::pool::BlockId,
        from: &mut dyn FnMut(&mut [u8]) -> Result<(), Refused>,
    ) -> Result<(), Refused> {
        from(&mut [0; REPLAYED_LEN])
    }
}

/// The length of each block [`Replays`] takes again.
const REPLAYED_LEN: usize = 0x1_0000;

/// A device made to load a snapshot takes nothing of the GPU before the load has every block of
/// the guest's again at its address: no window opens at its start or at the host's reset, a read
/// of a display is black and asks for no draw, and the pool takes no ask; the windows open at the
/// load. A device not made to refuses a snapshot that has blocks, and takes none
#[test]
fn a_load_takes_the_guest_s_blocks_before_the_device_takes_anything() {
    use crate::pool::{BlockCapture, MemoryClass, PrivateBlockSnapshot};

    let on = |loads_snapshot: bool| {
        let platform = Arc::new(FakePlatform::new());
        let log = platform.call_log().clone();
        crate::platform::fake_block_source(&platform, Arc::new(Replays { log }));
        let config = GraphicsConfig {
            display_count: 2,
            window: Some(WindowConfig::default()),
            display_windows: vec![WindowConfig::default()],
            loads_snapshot,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
        (device, platform)
    };
    let (saver, _platform) = on(false);
    assert!(saver.window_of(0).is_some());
    saver.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut snap = header_of(&saved(&saver).unwrap());
    snap.private_blocks.blocks = (1..3)
        .map(|n| {
            let gpu_address = (1 << 44) + n * (1 << 20);
            PrivateBlockSnapshot {
                gpu_address,
                context: 1,
                len: REPLAYED_LEN as u64,
                serial: n,
                holds: crate::pool::BlockHolds::Anything,
                capture: Some(BlockCapture {
                    class: MemoryClass::Private,
                    alloc_len: REPLAYED_LEN as u64,
                    offset: 0,
                    len: REPLAYED_LEN as u64,
                    gpu_address,
                    opaque_buffer_address: gpu_address,
                    opaque_memory_address: 0,
                    imported: false,
                    buffers_only: false,
                }),
            }
        })
        .collect();
    let mut bytes = Vec::new();
    let mut to = |next: &[u8]| {
        bytes.extend_from_slice(next);
        true
    };
    let mut writer = Writer::new(&mut to);
    writer.header(&snap.encode()).unwrap();
    for _ in &snap.private_blocks.blocks {
        writer.memory(&[0; REPLAYED_LEN]).unwrap();
    }
    writer.raw(&snapshot::SNAPSHOT_END).unwrap();

    let (loader, platform) = on(true);
    loader.reset();
    let (_, pixels) = read_of(&loader, 1).unwrap();
    assert!(pixels.chunks(4).all(|pixel| pixel == [0, 0, 0, 0xff]));
    assert!(loader.window_of(0).is_none() && loader.window_of(1).is_none());
    assert_eq!(loaded(&loader, &bytes), Ok(()));
    assert!(loader.window_of(0).is_some() && loader.window_of(1).is_some());
    let calls = platform.call_log().sels();
    let last = calls.iter().rposition(|sel| *sel == REPLAYED).unwrap();
    let before: Vec<&str> = (calls[..last].iter().copied())
        .filter(|sel| sel.starts_with("new") || sel.starts_with("commit") || *sel == "takeBlock")
        .collect();
    assert!(
        before.is_empty(),
        "taken before the guest's blocks: {before:?}"
    );
    assert_eq!(platform.call_log().count(REPLAYED), 2);

    let (other, platform) = on(false);
    assert_eq!(kind(loaded(&other, &bytes)), Err(Error::InvalidArgument));
    assert_eq!(platform.call_log().count(REPLAYED), 0);
}

/// Who is told of the displays' sleep hears of it as the last one that shows anything turns its
/// panel off, and of the wake as the first turns it on; a display no guest drives keeps none awake.
#[test]
fn the_displays_sleep_once_the_last_one_does() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let sleeps = Arc::new(Sleeps::new(3));
    let hears = Arc::clone(&told);
    sleeps.tell(Box::new(move |asleep| hears.lock().push(asleep)));
    let shows = |display, shows| sleeps.change(display, |of| of.shows = shows);
    let off = |display, off| sleeps.change(display, |of| of.off = off);
    shows(0, true);
    shows(1, true);
    off(0, true);
    assert!(told.lock().is_empty(), "display 1 is awake");
    off(1, true);
    off(1, true);
    assert_eq!(*told.lock(), [true]);
    shows(2, true);
    assert_eq!(*told.lock(), [true, false], "display 2 shows a scanout");
    shows(2, false);
    off(0, false);
    off(1, false);
    assert_eq!(*told.lock(), [true, false, true, false]);
}
