//! What a suspended VM's guest finds again of what it told the device before the save
//! (docs/architecture.md, "A VM's suspend"): the guest goes on at the instruction it stopped at,
//! so a command it sends once, as its driver starts or as something of it changes, is not sent
//! again, and what the device holds of it has to come with the snapshot.

use super::*;

/// A host that offers what the commands of the displays, the cursor and the pointing devices
/// need.
struct StateHost;

impl Host for StateHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn features(&self) -> u64 {
        RGFX_FEATURE_POINTER_MOTION | RGFX_FEATURE_CURSOR_COLOR
    }
    fn features_ext(&self) -> u32 {
        RGFX_FEATURE_EXT_DISPLAY_RATE
    }
}

/// A device of two displays that nothing has used.
fn unused() -> Rig {
    Rig::with_displays(Box::new(StateHost), Lanes::default(), 2)
}

/// [`unused`], started by a driver that took every bit of the offer's upper words.
fn guest() -> Rig {
    let rig = unused();
    for (offer, take) in [
        (RGFX_REG_FEATURES_HI, RGFX_REG_DRIVER_FEATURES_HI),
        (RGFX_REG_FEATURES_EXT, RGFX_REG_DRIVER_FEATURES_EXT),
    ] {
        let offered = rig.device.mmio_read(offer.into());
        rig.device.mmio_write(take.into(), offered);
    }
    rig.start();
    rig
}

/// `command`'s bytes, its header naming `type`.
fn of<T: IntoBytes + zerocopy::Immutable>(r#type: u32, command: &T) -> Vec<u8> {
    let mut bytes = command.as_bytes().to_vec();
    bytes[..4].copy_from_slice(&r#type.to_le_bytes());
    bytes
}

/// Asks for the displays, which has every message before it carried out.
fn asked(rig: &mut Rig) {
    rig.send(get_displays());
    rig.event().expect("DISPLAYS");
}

/// Sends `command`, which has no answer, and has it carried out.
fn sent(rig: &mut Rig, command: Vec<u8>) {
    rig.send(command);
    asked(rig);
}

/// Sends `command`, which is answered OK.
fn answered(rig: &mut Rig, command: Vec<u8>) {
    let s = rig.send(command);
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
}

/// A `MOVE_CURSOR` of display 0.
fn cursor_at(x: i32, y: i32, visible: bool) -> Vec<u8> {
    let command = RgfxMoveCursor {
        x,
        y,
        visible: u32::from(visible),
        ..Default::default()
    };
    of(RGFX_CMD_MOVE_CURSOR, &command)
}

/// A `DISPLAY_BOUNDS` of `display`, 1920 by 1080 points at (`x`, 0).
fn bounds(display: u32, x: i32) -> Vec<u8> {
    let command = RgfxDisplayBounds {
        display,
        min_x: x,
        max_x: x + 1920,
        max_y: 1080,
        ..Default::default()
    };
    of(RGFX_CMD_DISPLAY_BOUNDS, &command)
}

/// A `HIDDEN_PLACES` of a guest that reports them.
fn hidden_places() -> Vec<u8> {
    let command = RgfxHiddenPlaces {
        reports: 1,
        ..Default::default()
    };
    of(RGFX_CMD_HIDDEN_PLACES, &command)
}

/// A `SCROLL_DEVICES` of a mouse and a precise scroller.
fn scroll_devices() -> Vec<u8> {
    let command = RgfxScrollDevices {
        devices: RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_PRECISE,
        ..Default::default()
    };
    of(RGFX_CMD_SCROLL_DEVICES, &command)
}

/// A `SET_CURSOR` of display 0, one pixel.
fn one_pixel_cursor(rig: &Rig) -> Vec<u8> {
    let offset = RGFX_ALLOCATIONS_OFFSET;
    assert!(rig.region().write(offset, &[1, 2, 3, 255]));
    let command = RgfxSetCursor {
        width: 1,
        height: 1,
        offset,
        ..Default::default()
    };
    of(RGFX_CMD_SET_CURSOR, &command)
}

/// A `CURSOR_COLOR` of display 0 that turns its chain on.
fn cursor_color() -> Vec<u8> {
    let half = [0.5f32, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5].map(f32::to_bits);
    let command = RgfxCursorColor {
        on: 1,
        to_xyz: half,
        from_xyz: half,
        ..Default::default()
    };
    of(RGFX_CMD_CURSOR_COLOR, &command)
}

/// What of a command outlives its answer.
enum Leaves {
    /// State of the device's, which a snapshot of it holds once the function has sent the
    /// command and it is carried out.
    Device(fn(&mut Rig)),
    /// What another part of the VM's snapshot holds, or nothing: which, in words.
    Elsewhere(&'static str),
}

/// Every command of the wire, by its name after `RGFX_CMD_`, and what it leaves. A command added
/// to the wire gets a line here, and its state a place in the snapshot
/// ([`every_command_s_state_survives_a_load`]).
const COMMANDS: &[(&[&str], Leaves)] = &[
    (&["GET_DISPLAYS"], Leaves::Device(asked)),
    (
        &["SET_SCANOUT"],
        Leaves::Device(|rig| {
            answered(rig, scanout(64, 32, 256, RGFX_ALLOCATIONS_OFFSET));
        }),
    ),
    (
        &["SET_CURSOR"],
        Leaves::Device(|rig| {
            let command = one_pixel_cursor(rig);
            answered(rig, command);
        }),
    ),
    (
        &["MOVE_CURSOR"],
        Leaves::Device(|rig| sent(rig, cursor_at(30, 40, false))),
    ),
    (
        &["SET_VBLANK"],
        Leaves::Device(|rig| answered(rig, vblank(1))),
    ),
    (
        &["SET_DISPLAY_POWER"],
        Leaves::Device(|rig| answered(rig, display_power(0, 0))),
    ),
    (
        &["DISPLAY_BOUNDS"],
        Leaves::Device(|rig| sent(rig, bounds(1, -1920))),
    ),
    (
        &["CURSOR_COLOR"],
        Leaves::Device(|rig| sent(rig, cursor_color())),
    ),
    (
        &["SCROLL_DEVICES"],
        Leaves::Device(|rig| sent(rig, scroll_devices())),
    ),
    (
        &["HIDDEN_PLACES"],
        Leaves::Device(|rig| sent(rig, hidden_places())),
    ),
    (
        &["SET_DISPLAY_RATE"],
        Leaves::Device(|rig| answered(rig, display_rate(0, 60_000))),
    ),
    (
        &["PRESENT_SURFACE", "DISPLAY_COLOR"],
        Leaves::Elsewhere("what each display shows, its colour and the stages staged"),
    ),
    (
        &["QUEUE_CREATE"],
        Leaves::Elsewhere("the device's queues, and the queue's record"),
    ),
    (
        &[
            "HEAP_CREATE",
            "HEAP_OVER_HOST_MEMORY",
            "HEAP_OVER_POOL",
            "BUFFER_CREATE",
            "BUFFER_OVER_HOST_MEMORY",
            "BUFFER_AT_OFFSET",
            "BUFFER_OVER_SURFACE_PAGES",
            "BUFFER_OVER_PAGES",
            "MANAGED_BUFFER_CREATE",
            "TEXTURE_CREATE",
            "TEXTURE_FROM_BUFFER",
            "TEXTURE_FROM_IOSURFACE",
            "TEXTURE_VIEW",
            "LINEAR_TEXTURE_FROM_BUFFER",
            "MANAGED_TEXTURE_CREATE",
            "SHARED_TEXTURE_CREATE",
            "SHARED_TEXTURE_IMPORT",
            "SAMPLER_CREATE",
            "DEPTH_STENCIL_CREATE",
            "LIBRARY_CREATE",
            "LIBRARY_FROM_REGION",
            "LIBRARY_LOOKUP",
            "DYNAMIC_LIBRARY_CREATE",
            "RENDER_PIPELINE_CREATE",
            "MESH_RENDER_PIPELINE_CREATE",
            "COMPUTE_PIPELINE_CREATE",
            "FUNCTION_HANDLE_CREATE",
            "FUNCTION_TABLE_CREATE",
            "EVENT_CREATE",
            "SHARED_EVENT_CREATE",
            "SHARED_EVENT_IMPORT",
            "FENCE_CREATE",
            "ICB_CREATE",
            "RATE_MAP_CREATE",
            "VIDEO_SESSION_CREATE",
        ],
        Leaves::Elsewhere("the object's record, and a video session's stream"),
    ),
    (
        &["RATE_MAP_RESET", "BUFFER_ESCAPED"],
        Leaves::Elsewhere("the object's record, as the last change of the whole object"),
    ),
    (
        &["CLIPBOARD"],
        Leaves::Elsewhere("nothing: the guest sends READY on resume to begin a new session"),
    ),
    (
        &["MESSAGE_IN_BLOCK"],
        Leaves::Elsewhere(
            "what the message in the block leaves: it is copied out as it is carried out",
        ),
    ),
    (
        &["OBJECT_DESTROY"],
        Leaves::Elsewhere("nothing: the object's record goes with it"),
    ),
    (
        &["SHARED_EVENT_SET_VALUE"],
        Leaves::Elsewhere("the live values, the shared event's"),
    ),
    (
        &[
            "BUFFER_DID_MODIFY_RANGE",
            "TEXTURE_REPLACE_REGION",
            "TEXTURE_DID_MODIFY_DATA",
        ],
        Leaves::Elsewhere("the contents: a save settles the Managed copies first"),
    ),
    (
        &["ICB_WRITE", "ICB_SLOTS", "ICB_SLOTS_IN_PAGES"],
        Leaves::Elsewhere("the commands in the object blocks' bytes, and those dropped"),
    ),
    (
        &["FUNCTION_TABLE_SET"],
        Leaves::Elsewhere("the entries in the object blocks' bytes"),
    ),
    (
        &[
            "SHARED_EVENT_NAME",
            "SHARED_EVENT_UNNAME",
            "SHARED_TEXTURE_NAME",
            "SHARED_TEXTURE_UNNAME",
        ],
        Leaves::Elsewhere("the shares and the storages, with their names and holders"),
    ),
    (
        &["PAGES_BUFFER_ADDRESS"],
        Leaves::Elsewhere("the pages block's view: whether the guest was told its address"),
    ),
    (
        &[
            "HEAP_TEXTURE_SIZE_AND_ALIGN",
            "ARGUMENT_LAYOUT",
            "RATE_MAP_QUERY",
            "MANAGED_TEXTURE_PLACE",
            "PIPELINE_AWAIT",
        ],
        Leaves::Elsewhere("nothing: a question, answered"),
    ),
    (
        &["CONTEXT_CLOSE"],
        Leaves::Elsewhere("nothing: the context's objects and blocks go"),
    ),
    (
        &["RESOURCE_ID_SMALL_CHUNK"],
        Leaves::Elsewhere("the id chunks"),
    ),
    (
        &[
            "BLOCK_GRANT",
            "BLOCK_SHARE",
            "BLOCK_UNSHARE",
            "BLOCK_RELEASE",
        ],
        Leaves::Elsewhere("the region's blocks and their holders"),
    ),
    (
        &["POOL_TAKE", "POOL_GIVE"],
        Leaves::Elsewhere("the Shared pool's pieces and their carves"),
    ),
    (
        &["PRIVATE_TAKE", "PRIVATE_GIVE"],
        Leaves::Elsewhere("the Private blocks and their holders"),
    ),
    (
        &["SURFACE_PAGES"],
        Leaves::Elsewhere("the surface pages, made again in their order"),
    ),
    (
        &["SURFACE_DOWNLOAD"],
        Leaves::Elsewhere("nothing: the bytes lie in the guest's pages"),
    ),
    (
        &["VT_MESSAGE"],
        Leaves::Elsewhere("nothing: an x86-64 guest sends none, and an arm64 VM is not suspended"),
    ),
    (
        &[
            "COMMAND_BUFFER",
            "COMMAND_BUFFER_IN_REGION",
            "SCHEDULED_ASK",
        ],
        Leaves::Elsewhere("the queue's counts: a save waits for each buffer's completion"),
    ),
    (
        &["COMMAND_BUFFER_PIECE"],
        Leaves::Elsewhere("the host's: a save writes the ops of each buffer not yet committed"),
    ),
];

/// The wire's commands by their names after `RGFX_CMD_`, from its source.
fn wire_commands() -> Vec<&'static str> {
    (include_str!("../../wire.rs").lines())
        .filter_map(|line| {
            line.strip_prefix("pub const RGFX_CMD_")?
                .split_once(": u32 =")
        })
        .map(|(name, _)| name)
        .collect()
}

/// What a snapshot of the device holds of the guest's commands: its displays, and its cursor,
/// desktop and pointing devices.
fn held(rig: &Rig) -> (Vec<DisplaySnapshot>, PointerSnapshot) {
    let snap = rig.device.export_snapshot();
    (snap.displays, snap.pointer)
}

/// Every command of the wire has a line in [`COMMANDS`], and each that leaves state in the device
/// leaves it in the device's snapshot, and in a device loaded from that snapshot: the guest sends
/// it once, and goes on after a load as if it had sent it there
#[test]
fn every_command_s_state_survives_a_load() {
    let mut listed: Vec<&str> = (COMMANDS.iter())
        .flat_map(|(names, _)| names.iter().copied())
        .collect();
    let mut wire = wire_commands();
    listed.sort_unstable();
    wire.sort_unstable();
    assert!(
        wire.contains(&"SCROLL_DEVICES"),
        "the wire's source is read"
    );
    assert_eq!(listed, wire, "each command's line, once, in COMMANDS");
    for (names, leaves) in COMMANDS {
        let send = match leaves {
            Leaves::Device(send) => send,
            Leaves::Elsewhere(what) => {
                assert!(!what.is_empty(), "{names:?}");
                continue;
            }
        };
        let mut saver = guest();
        // The others are carried out once a GET_DISPLAYS after them is, which leaves its own.
        if *names != ["GET_DISPLAYS"] {
            asked(&mut saver);
        }
        let before = held(&saver);
        send(&mut saver);
        let left = held(&saver);
        assert_ne!(left, before, "{names:?} leaves nothing a snapshot holds");
        let mut loader = unused();
        load(&saver, &mut loader);
        assert_eq!(held(&loader), left, "{names:?} after the load");
    }
}

/// A resumed guest scrolls by its own devices, drags across its displays, and a game's hidden
/// cursor drives its mouse, as before the save, with none of it told again
#[test]
fn a_resumed_guest_s_pointing_goes_on_as_it_was() {
    let mut saver = guest();
    let room = RGFX_SCANOUT_SPAN / 2;
    for display in 0..2 {
        let command = RgfxSetScanout {
            display,
            width: 1920,
            height: 1080,
            stride: 7680,
            offset: RGFX_ALLOCATIONS_OFFSET + u64::from(display) * room,
            ..Default::default()
        };
        answered(&mut saver, of(RGFX_CMD_SET_SCANOUT, &command));
    }
    sent(&mut saver, scroll_devices());
    sent(&mut saver, hidden_places());
    sent(&mut saver, bounds(0, 0));
    sent(&mut saver, bounds(1, 1920));
    sent(&mut saver, cursor_at(100, 100, true));
    sent(&mut saver, cursor_at(100, 100, false));
    sent(&mut saver, cursor_at(130, 115, false));
    let hidden = saver.device.pointer_link().cursor_hidden_for();
    assert!(hidden.is_some(), "a game's hide");

    let mut rig = unused();
    load(&saver, &mut rig);
    let link = rig.device.pointer_link();
    let step = ScrollStep {
        fine: (100, -200),
        ..ScrollStep::default()
    };
    assert!(link.scroll(step), "the guest's devices take it");
    let scrolled = RgfxScroll::read_from_bytes(&rig.event().expect("a SCROLL")).unwrap();
    assert_eq!(scrolled.header.r#type, RGFX_EVT_SCROLL);
    assert_eq!((scrolled.fine_up, scrolled.fine_right), (100, -200));
    assert_eq!((scrolled.notches_up, scrolled.notches_right), (0, 0));
    assert!(
        link.cursor_hidden_for().is_some(),
        "the game's hide goes on"
    );
    assert!(link.adjoins(0, (1919, 500), (1920, 1080), (1, 0)));
    assert!(
        rig.told().contains(&Told::Moved(130, 115, false)),
        "the display's screen takes the cursor's place"
    );
}

/// A button that was down on the guest's mouse as the VM was saved comes up in the resumed guest,
/// before anyone moves the pointer, and once; a mouse with none down is sent nothing
#[test]
fn a_resumed_guest_s_mouse_has_no_button_down() {
    for buttons in [1, 0] {
        let mut saver = guest();
        assert!(saver.device.pointer_link().motion(3, 0, 0, buttons));
        let event = |rig: &mut Rig| {
            let bytes = rig.event().expect("a POINTER_MOTION");
            let motion = RgfxPointerMotion::read_from_bytes(&bytes).unwrap();
            assert_eq!(motion.header.r#type, RGFX_EVT_POINTER_MOTION);
            (motion.dx, motion.dy, motion.wheel, motion.buttons)
        };
        assert_eq!(event(&mut saver), (3, 0, 0, buttons));

        let mut rig = unused();
        load(&saver, &mut rig);
        rig.refresh();
        if buttons != 0 {
            assert_eq!(event(&mut rig), (0, 0, 0, 0));
        }
        let mut again = unused();
        load(&rig, &mut again);
        again.refresh();
        assert!(again.quiet_for(200), "{buttons}");
    }
}

/// A resumed guest's display goes on at the rate the guest set, and the guest is told no change of
/// the modes it knows: not before its window knows its own (`Screen::settled`), whatever that
/// answers meanwhile, nor after where they are the same; where they differ, it is told then
#[test]
fn a_resumed_guest_is_told_only_a_change_of_its_modes() {
    const AT_60: u64 = 16_666_666;
    let at = |refresh_mhz, scale_120ths| Mode {
        refresh_mhz,
        scale_120ths,
        ..MODE
    };
    let mut saver = guest();
    *saver.mode.lock() = at(120_000, 240);
    *saver.rates.lock() = vec![60_000];
    asked(&mut saver);
    answered(&mut saver, display_rate(0, 60_000));
    for (moved_to, told) in [(240, false), (120, true)] {
        let mut rig = unused();
        // The window as a load opens it: its scale and its screen's rates not known yet.
        *rig.mode.lock() = at(120_000, 0);
        rig.settled.store(false, Ordering::SeqCst);
        load(&saver, &mut rig);
        rig.refresh();
        assert!(rig.quiet_for(50), "not settled");
        assert_eq!(refresh_period(&rig), AT_60, "the rate the guest set");
        *rig.mode.lock() = at(120_000, moved_to);
        *rig.rates.lock() = vec![60_000];
        rig.settled.store(true, Ordering::SeqCst);
        rig.refresh();
        if told {
            changed(&mut rig);
        }
        assert!(rig.quiet_for(50), "scale {moved_to}");
        assert_eq!(refresh_period(&rig), AT_60);
        saver.device.unquiesce();
    }
}
