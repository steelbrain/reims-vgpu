//! The refreshes' redraws of a display's scanout while its screen shows it, before the guest's
//! first present and after its last (the firmware's, the boot's and the installer's frames): a
//! redraw only where the host's dirty log said the guest wrote the scanout, and at most
//! [`SCANOUT_REDRAWS_A_SECOND`] a second whatever the display's refresh rate, while the guest's
//! `VBLANK`s, and the host's asks and refreshes, keep every refresh. Each test drives the
//! refresh thread's step ([`Shared::refresh_on_grid`]) over one second of a grid's ticks, with
//! the host's answer set ([`ScanoutLog`]), and counts the redraws as the screen is told them
//! ([`Told::Present`]): each is one draw of the whole scanout by the window, which on a discrete
//! GPU copies the scanout's pages into the GPU's memory (`reims-vgpu`'s `graphics/sink.rs`, "The
//! import").

use super::*;

/// A tick of the grids here: whole sixtieths of a second from the clock's start.
const START: u64 = 1_000_000_000;

/// A 3840 x 2160 scanout's row, in bytes.
const STRIDE_4K: u32 = 3840 * 4;

/// A rig of one display whose host keeps a dirty log where `kept` (else it answers every ask
/// that the guest wrote the scanout, as a host that cannot tell does), the guest's scanout 3840 x
/// 2160 and `VBLANK` on, with nothing the screen was told left. Its scanout's span.
fn redraw_rig(kept: bool) -> (Rig, u64) {
    let mut rig = Rig::new();
    rig.scanout_log.lock().kept = kept;
    rig.start();
    rig.send(scanout(3840, 2160, STRIDE_4K, RGFX_ALLOCATIONS_OFFSET));
    assert_eq!(rig.complete().1, RGFX_STATUS_OK);
    let s = rig.send(vblank(1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    rig.told();
    let span = Scanout {
        width: 3840,
        height: 2160,
        stride: STRIDE_4K,
        offset: RGFX_ALLOCATIONS_OFFSET,
    }
    .span();
    (rig, span)
}

/// One second of display 0's refreshes at `mhz` thousandths of a hertz, a refresh at each tick of
/// a grid from [`START`] as its refresh thread takes them, each with `before` run first (given the
/// refresh's number from 1) and `after` run with the refresh's number, its tick and whether it
/// redrew the scanout. The refreshes that redrew it.
fn second_of_refreshes(
    rig: &mut Rig,
    mhz: u32,
    mut before: impl FnMut(&mut Rig, u64),
    mut after: impl FnMut(&mut Rig, u64, u64, bool),
) -> Vec<u64> {
    let period = Mode {
        refresh_mhz: mhz,
        ..MODE
    }
    .period_ns();
    let shared = Arc::clone(&rig.device.shared);
    let mut grid = crate::device::RefreshGrid::new(START);
    let mut redrew = Vec::new();
    let mut now = START;
    for n in 1..=u64::from(mhz / 1000) {
        before(rig, n);
        let mut tick = 0;
        assert!(shared.refresh_on_grid(0, &mut grid, period, now, |t| {
            tick = t;
            true
        }));
        now = tick;
        let drew = match rig.told().as_slice() {
            [] => false,
            [Told::Present] => true,
            told => panic!("refresh {n} told the screen {told:?}"),
        };
        if drew {
            redrew.push(n);
        }
        after(rig, n, tick, drew);
    }
    redrew
}

/// Where the host cannot tell whether the guest wrote the scanout (it answers every ask that it
/// did), the scanout is redrawn 60 times a second whatever the display's refresh rate: at 240 Hz
/// a quarter of the refreshes redraw it, so the window reads (and on a discrete GPU copies) a
/// quarter of the bytes, 60 times 33,177,600 a second for a 3840 x 2160 scanout; at 144 Hz 60 of
/// 144; at 60 Hz and below every refresh
#[test]
fn a_host_that_cannot_tell_has_the_scanout_redrawn_60_times_a_second() {
    for (mhz, redraws) in [(240_000, 60), (144_000, 60), (60_000, 60), (50_000, 50)] {
        let (mut rig, span) = redraw_rig(false);
        let redrew = second_of_refreshes(
            &mut rig,
            mhz,
            |_, _| {},
            |rig, _, _, _| {
                rig.event().expect("a VBLANK");
            },
        );
        assert_eq!(redrew.len(), redraws, "at {mhz} mHz: {redrew:?}");
        if mhz == 240_000 {
            assert_eq!(redrew, (1..=240).step_by(4).collect::<Vec<_>>());
            let bytes = redrew.len() as u64 * span;
            assert_eq!((span, bytes), (33_177_600, 1_990_656_000));
            assert_eq!(bytes * 4, 240 * span, "a quarter of every refresh's bytes");
        }
        assert_eq!(
            rig.scanout_log.lock().asks.len(),
            (mhz / 1000) as usize,
            "one ask a refresh"
        );
    }
}

/// Where the host's dirty log saw no write, no refresh redraws the scanout, while each asks the
/// host once, naming the scanout's span
#[test]
fn a_dirty_log_that_saw_no_write_has_no_redraw() {
    let (mut rig, span) = redraw_rig(true);
    let redrew = second_of_refreshes(
        &mut rig,
        240_000,
        |_, _| {},
        |rig, _, _, _| {
            rig.event().expect("a VBLANK");
        },
    );
    assert_eq!(
        redrew,
        [],
        "a refresh over unwritten pages redrew the scanout"
    );
    assert_eq!(
        std::mem::take(&mut rig.scanout_log.lock().asks),
        vec![(0, Some((RGFX_ALLOCATIONS_OFFSET, span))); 240]
    );
}

/// A write the host's dirty log saw is redrawn at the next refresh, however long the scanout went
/// unwritten: the cap holds back no first frame. A second write the log sees inside the sixtieth
/// of a second that redrew the first is redrawn at the first refresh of the next sixtieth, at
/// most a sixtieth late, though the log has said nothing since: it is never lost. At 240 Hz from a
/// sixtieth's start, refreshes 1 to 4 are one sixtieth, 5 to 8 the next, and so on
#[test]
fn a_write_is_redrawn_at_the_next_refresh_and_one_in_a_redrawn_sixtieth_at_the_next() {
    let (mut rig, _) = redraw_rig(true);
    let redrew = second_of_refreshes(
        &mut rig,
        240_000,
        |rig, n| {
            // The guest writes before refresh 9 (the first of a sixtieth), and again before 10.
            if n == 9 || n == 10 {
                rig.scanout_log.lock().written = true;
            }
        },
        |rig, _, _, _| {
            rig.event().expect("a VBLANK");
        },
    );
    assert_eq!(redrew, [9, 13]);
}

/// The cap on the scanout's redraws leaves the guest's `VBLANK`s as they were: at 240 Hz, with the
/// host answering every ask that the guest wrote the scanout, each refresh posts one `VBLANK`, its
/// count one past the one before and stamped with the refresh's tick on the grid, the host is
/// asked once and told of the refresh once, while 60 of the 240 refreshes redraw the scanout
#[test]
fn capped_redraws_leave_each_vblank_s_count_and_stamp() {
    let (mut rig, _) = redraw_rig(false);
    let mut vblanks = Vec::new();
    let redrew = second_of_refreshes(
        &mut rig,
        240_000,
        |_, _| {},
        |rig, _, tick, _| {
            let v = RgfxVblank::read_from_bytes(&rig.event().expect("a VBLANK")).unwrap();
            assert_eq!((v.header.r#type, v.display), (RGFX_EVT_VBLANK, 0));
            vblanks.push((v.count, v.host_time_ns, tick));
        },
    );
    assert_eq!(vblanks.len(), 240);
    let first = vblanks[0].0;
    for (i, &(count, stamp, tick)) in vblanks.iter().enumerate() {
        assert_eq!(count, first + i as u64, "VBLANK {i}'s count");
        assert_eq!(stamp, tick, "VBLANK {i}'s stamp");
        assert_eq!(
            tick,
            START + (i as u64 + 1) * 4_166_666,
            "refresh {i}'s tick"
        );
    }
    assert!(rig.quiet_for(5), "one VBLANK a refresh");
    assert_eq!(rig.scanout_log.lock().asks.len(), 240, "one ask a refresh");
    assert_eq!(
        rig.refreshes.load(Ordering::SeqCst),
        240,
        "one refreshed a refresh"
    );
    assert_eq!(redrew.len(), 60);
}
