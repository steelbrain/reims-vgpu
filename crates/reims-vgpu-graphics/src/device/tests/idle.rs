//! A display plugged in with nothing to refresh (`Shared::wait_idle`): its refresh thread waits
//! with no timer where it woke at each tick of its grid, what ends the wait wakes it, and its grid
//! keeps its phase and count across the wait.

use super::*;

/// The period of [`Rig::at_rate`]'s displays at [`RATE_MHZ`]: 5 ms.
const PERIOD: u64 = 5_000_000;

/// 200 Hz.
const RATE_MHZ: u32 = 200_000;

/// The events of the completion ring up to and with the `COMPLETE` of `seqno`, as the device
/// posts them: its answer, and the `VBLANK`s a display's refresh thread posts around it.
fn up_to_answer(rig: &mut Rig, seqno: u64) -> Vec<Vec<u8>> {
    let mut events = Vec::new();
    loop {
        let bytes = rig.event().expect("the answer");
        let header = RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0;
        let answered = header.r#type == RGFX_EVT_COMPLETE && header.seqno == seqno;
        events.push(bytes);
        if answered {
            return events;
        }
    }
}

/// The `VBLANK`s among `events`.
fn vblanks(events: &[Vec<u8>]) -> Vec<RgfxVblank> {
    (events.iter())
        .filter_map(|bytes| RgfxVblank::read_from_bytes(bytes).ok())
        .filter(|v| v.header.r#type == RGFX_EVT_VBLANK)
        .collect()
}

/// The next `VBLANK`, past any other event.
fn next_vblank(rig: &mut Rig) -> RgfxVblank {
    loop {
        let bytes = rig.event().expect("a VBLANK");
        if let Ok(v) = RgfxVblank::read_from_bytes(&bytes)
            && v.header.r#type == RGFX_EVT_VBLANK
        {
            return v;
        }
    }
}

/// Whether display 0's refresh thread waits with no timer, having looked at every wake given it
/// so far: a wake given just before its wait is not still to be seen.
fn waits_idle(rig: &Rig) -> bool {
    let display = &rig.device.shared.displays[0];
    let nudged = display.nudges.load(Ordering::SeqCst);
    display.idle.load(Ordering::SeqCst) == nudged + 1
}

/// A grid's ticks that pass while its thread waits with no timer count in its next refresh, which
/// lands on the grid's first tick after the wake, in the grid's phase; a wake before the next tick
/// passes none
#[test]
fn a_grid_s_ticks_passed_in_a_wait_count_in_its_next_refresh_on_the_grid() {
    let start = 1_000_000_000;
    let mut grid = super::super::RefreshGrid::new(start);
    assert_eq!(grid.advance(PERIOD, start + 10), (start + PERIOD, 1));
    // A wait from there to 10.4 periods after the start: the ticks at 2 to 10 periods pass.
    let woke = start + PERIOD * 104 / 10;
    grid.pass(PERIOD, woke);
    assert_eq!(
        grid.advance(PERIOD, woke + 10),
        (start + 11 * PERIOD, 10),
        "the first tick after the wake, counting the ten since the last refresh"
    );
    assert_eq!(
        grid.advance(PERIOD, start + 11 * PERIOD + 10),
        (start + 12 * PERIOD, 1)
    );
    grid.pass(PERIOD, start + 12 * PERIOD + 5);
    assert_eq!(
        grid.advance(PERIOD, start + 12 * PERIOD + 6),
        (start + 13 * PERIOD, 1)
    );
}

/// A display plugged in, its `VBLANK` off, with no scanout, no change to tell and nothing owed,
/// has no refresh: its refresh thread waits with no timer, where it woke at each tick of its
/// grid, and the host is told of no refresh over fifty of its periods
#[test]
fn an_idle_display_s_refresh_thread_waits_with_no_timer() {
    let rig = Rig::at_rate(RATE_MHZ);
    rig.start();
    assert!(eventually(|| waits_idle(&rig)), "it waits");
    let display = &rig.device.shared.displays[0];
    let (wakes, refreshes) = (
        display.wakes.load(Ordering::SeqCst),
        rig.refreshes.load(Ordering::SeqCst),
    );
    std::thread::sleep(Duration::from_millis(250));
    assert_eq!(
        display.wakes.load(Ordering::SeqCst),
        wakes,
        "fifty periods, and no wake"
    );
    assert_eq!(
        rig.refreshes.load(Ordering::SeqCst),
        refreshes,
        "no refresh"
    );
}

/// `VBLANK` on ends the wait: the first `VBLANK` after it is stamped with the grid's first tick
/// after the wake, in the phase of the `VBLANK`s before the wait, and counts every tick of the grid
/// since the last of them, so the guest's vblank clock (the stamps' gap over the counts' gap) keeps
/// the display's period across the wait; off again, the thread waits again
#[test]
fn the_first_vblank_after_a_wait_with_no_timer_lands_on_the_grid() {
    let mut rig = Rig::at_rate(RATE_MHZ);
    rig.start();
    assert!(eventually(|| waits_idle(&rig)), "it waits");
    let s = rig.send(vblank(1));
    up_to_answer(&mut rig, s);
    let first = next_vblank(&mut rig);
    let before = next_vblank(&mut rig);
    assert_eq!(
        before.host_time_ns - first.host_time_ns,
        (before.count - first.count) * PERIOD,
        "on the grid, every tick counted"
    );
    let s = rig.send(vblank(0));
    let mut last = vblanks(&up_to_answer(&mut rig, s)).pop().unwrap_or(before);
    assert!(eventually(|| waits_idle(&rig)), "off, it waits again");
    // A VBLANK posted after the answer, by a refresh that read VBLANK on before the take.
    while let Some(bytes) = rig.event_now() {
        if let Ok(v) = RgfxVblank::read_from_bytes(&bytes) {
            last = v;
        }
    }
    std::thread::sleep(Duration::from_millis(60));
    let asked = crate::clock::now_ns();
    let s = rig.send(vblank(1));
    let events = up_to_answer(&mut rig, s);
    let after = vblanks(&events)
        .first()
        .copied()
        .unwrap_or_else(|| next_vblank(&mut rig));
    assert!(
        after.host_time_ns > asked,
        "the grid's first tick after the wake, not one before it"
    );
    assert_eq!(
        after.host_time_ns - last.host_time_ns,
        (after.count - last.count) * PERIOD,
        "in the grid's phase, each tick of the wait counted"
    );
    assert!(
        after.count - last.count >= 12,
        "the wait's sixty ms of ticks"
    );
}

/// A change of what an idle display's screen offers is told when the screen wakes its thread
/// ([`ScreenWake`]), within a refresh, and the thread then waits again; the device looks at the
/// screen for no change while it waits, which is why the screen wakes it
#[test]
fn an_idle_display_s_screen_change_is_told_at_its_screen_s_wake() {
    let mut rig = Rig::at_rate(RATE_MHZ);
    rig.start();
    rig.send(get_displays());
    rig.event().unwrap();
    assert!(eventually(|| waits_idle(&rig)), "it waits");
    rig.mode.lock().width = 1024;
    assert!(rig.quiet_for(50), "nothing told with no wake");
    let wake = ScreenWake {
        shared: Arc::downgrade(&rig.device.shared),
        display: 0,
    };
    wake.wake();
    changed(&mut rig);
    assert!(eventually(|| waits_idle(&rig)), "then it waits again");
    assert!(rig.quiet_for(50), "told once");
}

/// A present of an idle display ends its wait for a refresh after it, which the host is told of
/// ([`Host::refreshed`]: reims-vgpu lets go there of what the display showed before), though no
/// answer is owed by then; the thread then waits again
#[test]
fn a_present_of_an_idle_display_has_a_refresh_after_it() {
    let mut rig = Rig::at_rate(RATE_MHZ);
    rig.start();
    assert!(eventually(|| waits_idle(&rig)), "it waits");
    let refreshes = rig.refreshes.load(Ordering::SeqCst);
    let s = rig.send(present_surface(0, HELD_SURFACE));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert!(
        eventually(|| rig.refreshes.load(Ordering::SeqCst) > refreshes),
        "a refresh after the present"
    );
    assert!(eventually(|| waits_idle(&rig)), "then it waits again");
}
