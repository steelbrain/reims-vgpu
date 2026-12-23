//! Ring 0's threads (`lanes`, "Threads"), on a clock the tests move: a steady load's lanes keep
//! the threads it ran at once through its pauses, and the threads only a burst ran go once they
//! have waited [`KEEP`].

use parking_lot::Condvar;

use super::*;
use crate::device::lanes::Ring0Threads;
use crate::keep::{KEEP, Keep, TestClock};

/// A host that holds each `BUFFER_CREATE` in its call while shut, counting those it holds, and
/// carries out every other message doing nothing, counting every message it is handed.
#[derive(Clone, Default)]
struct GateHost(Arc<Gate>);

#[derive(Default)]
struct Gate {
    state: Mutex<Gated>,
    moved: Condvar,
}

#[derive(Default)]
struct Gated {
    shut: bool,
    held: usize,
    seen: usize,
}

impl GateHost {
    fn shut(&self) {
        self.0.state.lock().shut = true;
    }

    fn open(&self) {
        self.0.state.lock().shut = false;
        self.0.moved.notify_all();
    }

    /// How many messages it was handed.
    fn seen(&self) -> usize {
        self.0.state.lock().seen
    }

    /// Waits for `n` creates to be held.
    fn wait_held(&self, n: usize) {
        let mut gated = self.0.state.lock();
        while gated.held < n {
            let waited = self.0.moved.wait_for(&mut gated, Duration::from_secs(10));
            assert!(!waited.timed_out(), "{} creates held of {n}", gated.held);
        }
    }
}

impl Host for GateHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn stage3_message(&self, _completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        let mut gated = self.0.state.lock();
        gated.seen += 1;
        if header.r#type != RGFX_CMD_BUFFER_CREATE {
            return;
        }
        gated.held += 1;
        self.0.moved.notify_all();
        while gated.shut {
            self.0.moved.wait(&mut gated);
        }
        gated.held -= 1;
    }
}

/// A rig over `host` whose ring 0's threads wait [`KEEP`] of `clock`'s time for a lane.
fn rig_on(clock: &Arc<TestClock>, host: GateHost) -> Rig {
    let rig = Rig::with_lanes(Box::new(host), Lanes::with_keep(Keep::on(clock, KEEP)));
    rig.start();
    rig
}

/// Waits for `done` as the device tests wait ([`super::eventually`]), failing with `what` where it
/// never came.
fn until(what: &str, done: impl Fn() -> bool) {
    assert!(super::eventually(done), "{what}");
}

/// Object `n` of `context`.
fn obj(context: u64, n: u64) -> u64 {
    (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n
}

/// Waits until `host` was handed `seen` messages, the lanes have carried out what they were
/// handed, and `spares` of ring 0's threads wait for a lane.
fn settled(host: &GateHost, lanes: &Lanes, seen: usize, spares: usize) {
    until(
        &format!("{seen} messages, {spares} threads waiting"),
        || host.seen() >= seen && lanes.idle() && lanes.threads().spares == spares,
    );
}

/// Contexts' lanes busy one at a time, each after a pause longer than a lane's thread was once
/// kept (1 s), are served by the one thread the first made, and no lane holds it in between; with
/// no lane busy for [`KEEP`], it goes.
#[test]
fn a_steady_load_s_lanes_are_served_by_one_thread_through_its_pauses() {
    let clock = TestClock::new();
    let host = GateHost::default();
    let mut rig = rig_on(&clock, host.clone());
    let lanes = Arc::clone(&rig.device.shared.lanes);
    for n in 0..30 {
        let context = 4 + n % 3;
        rig.send(object_message(RGFX_CMD_EVENT_CREATE, obj(context, n + 1)));
        settled(&host, &lanes, n as usize + 1, 1);
        assert!(
            !lanes.served(Key::Context(context as u32)),
            "an idle lane holds its thread"
        );
        clock.advance(Duration::from_secs(2));
    }
    let threads = Ring0Threads {
        live: 1,
        spares: 1,
        made: 1,
        gone: 0,
    };
    assert_eq!(lanes.threads(), threads);
    clock.advance(KEEP);
    until("the idle thread did not go", || lanes.threads().live == 0);
    assert_eq!(
        lanes.threads(),
        Ring0Threads {
            live: 0,
            spares: 0,
            made: 1,
            gone: 1
        }
    );
    // The next message makes a thread again.
    rig.send(object_message(RGFX_CMD_EVENT_CREATE, obj(4, 99)));
    settled(&host, &lanes, 31, 1);
    assert_eq!(lanes.threads().made, 2);
}

/// Three contexts' lanes busy at once have a thread each; then one lane at a time, each after a
/// pause of 2 s, is served by the thread that went idle last, and the other two go once they have
/// waited [`KEEP`] since the burst, while the one that serves stays.
#[test]
fn a_burst_s_other_threads_go_once_they_have_waited_keep() {
    let clock = TestClock::new();
    let host = GateHost::default();
    let mut rig = rig_on(&clock, host.clone());
    let lanes = Arc::clone(&rig.device.shared.lanes);
    host.shut();
    for context in [4, 5, 6] {
        rig.send(object_message(RGFX_CMD_BUFFER_CREATE, obj(context, 1)));
    }
    host.wait_held(3);
    assert_eq!(lanes.threads().live, 3, "a thread a busy lane");
    host.open();
    settled(&host, &lanes, 3, 3);
    let pauses = KEEP.as_secs() / 2;
    for n in 0..pauses {
        clock.advance(Duration::from_secs(2));
        rig.send(object_message(RGFX_CMD_EVENT_CREATE, obj(7, n + 1)));
        if n + 1 < pauses {
            settled(&host, &lanes, 4 + n as usize, 3);
            assert_eq!(lanes.threads().gone, 0, "{} s after the burst", 2 * (n + 1));
        }
    }
    let seen = 3 + pauses as usize;
    until("the burst's other threads stayed", || {
        host.seen() >= seen
            && lanes.idle()
            && lanes.threads()
                == Ring0Threads {
                    live: 1,
                    spares: 1,
                    made: 3,
                    gone: 2,
                }
    });
    clock.advance(KEEP);
    until("the last thread stayed", || lanes.threads().live == 0);
    assert_eq!(lanes.threads().gone, 3);
}

/// A device's end ends the threads that wait for a lane, however long they had left to wait.
#[test]
fn the_device_s_end_ends_the_threads_that_wait_for_a_lane() {
    let clock = TestClock::new();
    let host = GateHost::default();
    let mut rig = rig_on(&clock, host.clone());
    let lanes = Arc::clone(&rig.device.shared.lanes);
    rig.send(object_message(RGFX_CMD_EVENT_CREATE, obj(4, 1)));
    settled(&host, &lanes, 1, 1);
    rig.device.shared.end();
    until("the waiting thread stayed past the end", || {
        lanes.threads().live == 0
    });
}
