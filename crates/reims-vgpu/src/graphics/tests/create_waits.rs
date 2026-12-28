//! A pipeline create's wait for its reply on the counts line (`create_waits`), on the platform's
//! virtual clock: a create whose make is held waits from its take to its reply, two held at once
//! wait in one span below their sum, and a create refused as it is prepared is counted at its
//! reply as every other. And a `PIPELINE_AWAIT`'s wait to its pipeline's store.

use std::time::Duration;

use reims_vgpu_graphics::open_wait;
use reims_vgpu_vulkan::core::testkit::logs::{self, Capture};
use reims_vgpu_vulkan::core::testkit::{Step, World};

use super::prepass::{CONTEXT, with_states};
use super::*;
use crate::graphics::create_waits::{
    AWAIT_MAX_NS_CODE, AWAIT_NS_CODE, AWAITS_CODE, OWNER_AWAITS_CODE, REPLIES_CODE,
    REPLIES_OVER_16MS_CODE, REPLY_MAX_NS_CODE, REPLY_NS_CODE, WAITING_NS_CODE,
};
use crate::platform::counted;

/// The fake's selector of a compute state's make.
const MAKE: &str = "newComputePipelineStateWithDescriptor:options:reflection:error:";

/// How long a test waits for a held make to be reached.
const REACHED: Duration = Duration::from_secs(60);

/// A millisecond of the clock, in nanoseconds.
const MS: u64 = 1_000_000;

/// The codes [`amounts`] reads, in its order.
const CODES: [&str; 5] = [
    REPLIES_CODE,
    REPLY_NS_CODE,
    REPLY_MAX_NS_CODE,
    REPLIES_OVER_16MS_CODE,
    WAITING_NS_CODE,
];

/// The process's counts of [`CODES`].
fn amounts() -> [u64; 5] {
    CODES.map(counted)
}

/// Holds the next compute state's make of `world` that no earlier hold takes, until the test lets
/// it go.
fn hold_make(world: &World) -> HeldCall {
    let held = HeldCall::new();
    world.script.push(MAKE, Step::Hold(held.clone()));
    held
}

/// Waits until the process has counted `n` replies more than `before` ([`amounts`]): a reply is
/// counted after its post, on the thread that posted it.
fn replies_counted(before: &[u64; 5], n: u64) -> bool {
    eventually(|| amounts()[0] == before[0] + n)
}

/// A create whose make is held waits from its take to its reply: one reply, whose wait is the
/// time the make was held, 20 ms, the longest so far where no longer one came, a frame or more,
/// and the span of the waits the same
#[test]
fn a_held_make_gives_one_reply_with_its_wait() {
    let (device, platform, mut guest, _ring) = with_states(&[]);
    let world = platform.world();
    let held = hold_make(world);
    let before = amounts();
    let id = obj(CONTEXT, 11);
    guest.send(&device, compute_pipeline_create(id, obj(CONTEXT, 10)));
    assert!(held.reached(REACHED), "the make was never reached");
    platform.virtual_clock().advance(Duration::from_millis(20));
    held.open();
    expect_reflection(&mut guest, id, RGFX_PIPELINE_OK);
    assert!(replies_counted(&before, 1), "the reply was not counted");
    assert_eq!(
        amounts(),
        [
            before[0] + 1,
            before[1] + 20 * MS,
            before[2].max(20 * MS),
            before[3] + 1,
            before[4] + 20 * MS,
        ]
    );
}

/// Two creates whose makes are held at once wait in one span: the first replied 20 ms after
/// both were taken and the second 40 ms after, so their waits sum to 60 ms, the longest is
/// 40 ms, and the span, their union, is 40 ms, below the sum
#[test]
fn two_creates_held_at_once_wait_in_a_span_below_their_sum() {
    let (device, platform, mut guest, _ring) = with_states(&[]);
    let world = platform.world();
    let (first, second) = (hold_make(world), hold_make(world));
    let before = amounts();
    for n in [11, 12] {
        guest.send(
            &device,
            compute_pipeline_create(obj(CONTEXT, n), obj(CONTEXT, 10)),
        );
    }
    assert!(
        first.reached(REACHED) && second.reached(REACHED),
        "the two makes were never held at once"
    );
    let clock = platform.virtual_clock();
    clock.advance(Duration::from_millis(20));
    first.open();
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    assert!(
        replies_counted(&before, 1),
        "the first reply was not counted"
    );
    clock.advance(Duration::from_millis(20));
    second.open();
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    assert!(
        replies_counted(&before, 2),
        "the second reply was not counted"
    );
    let after = amounts();
    assert_eq!(
        after,
        [
            before[0] + 2,
            before[1] + 60 * MS,
            before[2].max(40 * MS),
            before[3] + 2,
            before[4] + 40 * MS,
        ]
    );
    assert!(after[4] - before[4] < after[1] - before[1]);
}

/// A create refused as it is prepared, naming no library, is answered at once and counted at its
/// reply as every other, with the wait it had: none, on a clock that did not move
#[test]
fn a_create_refused_as_it_is_prepared_is_counted_at_its_reply() {
    let (device, _platform, mut guest, _ring) = with_states(&[]);
    let before = amounts();
    let id = obj(CONTEXT, 11);
    guest.send(&device, compute_pipeline_create(id, obj(CONTEXT, 99)));
    expect_reflection(&mut guest, id, RGFX_PIPELINE_REFUSED);
    assert!(replies_counted(&before, 1), "the refusal was not counted");
    assert_eq!(
        amounts(),
        [before[0] + 1, before[1], before[2], before[3], before[4]]
    );
}

/// An await counts its time from its take to its pipeline's store, 20 ms, and the scanout owner's
/// apart from the others': its compiles are the ones that go first
#[test]
fn an_await_counts_its_wait_and_the_scanout_owner_s_apart() {
    use reims_vgpu_vulkan::core::testkit::impls::resource::FINISH;

    const CODES: [&str; 4] = [
        AWAITS_CODE,
        OWNER_AWAITS_CODE,
        AWAIT_NS_CODE,
        AWAIT_MAX_NS_CODE,
    ];
    let (device, platform, mut guest, _ring) = with_states(&[]);
    let id = obj(CONTEXT, 11);
    let ask = RgfxPipelineAwait {
        header: RgfxMsgHeader::of(RGFX_CMD_PIPELINE_AWAIT, 0, 0),
        obj_id: id,
    };
    for owner in [false, true] {
        let before = CODES.map(counted);
        if owner {
            device.control.pool.favour(CONTEXT);
        }
        let held = HeldCall::new();
        platform
            .world()
            .script
            .push(FINISH, Step::Hold(held.clone()));
        guest.send(&device, compute_pipeline_create(id, obj(CONTEXT, 10)));
        guest.event_unstored().expect("a reflection");
        guest.send(&device, ask.as_bytes().to_vec());
        assert!(
            eventually(|| counted(AWAITS_CODE) == before[0] + 1),
            "the await was not taken"
        );
        assert!(eventually(|| device.control.pending.awaited() == 1));
        platform.virtual_clock().advance(Duration::from_millis(20));
        held.open();
        next_event(&mut guest, RGFX_EVT_COMPLETE);
        assert!(eventually(|| device.control.pending.awaited() == 0));
        assert_eq!(
            CODES.map(counted),
            [
                before[0] + 1,
                before[1] + u64::from(owner),
                before[2] + 20 * MS,
                before[3].max(20 * MS),
            ]
        );
        guest.send(&device, object_destroy(id));
    }
}

/// The fake's selector of a library's make.
const MAKE_LIBRARY: &str = "newLibraryWithData:error:";

/// The first line of `logs` that says `what`, looked for as the counts' thread does.
fn said(logs: &Capture, what: &str) -> Option<String> {
    let mut found = None;
    eventually(|| {
        if open_wait::sleep_owed(open_wait::after(Duration::ZERO)) {
            open_wait::say_owed();
        }
        found = (logs.take().into_iter())
            .map(|(_, _, line)| line)
            .find(|line| line.contains(what));
        found.is_some()
    });
    found
}

/// A pipeline create its process waits for longer than 2 s is said in the log while it stands,
/// with its context and where its compile is, and again as it is answered
#[test]
fn a_pipeline_create_that_stands_is_said_in_the_log() {
    let (device, platform, mut guest, _ring) = with_states(&[]);
    let held = hold_make(platform.world());
    let logs = logs::capture();
    let id = obj(CONTEXT, 11);
    guest.send(&device, compute_pipeline_create(id, obj(CONTEXT, 10)));
    assert!(held.reached(REACHED), "the make was never reached");
    let what = format!(
        "context {CONTEXT}'s create of compute pipeline {id:#x} (kernel cmain) waits for its \
         reply: its functions are translated"
    );
    let line = said(&logs, &what).expect("the create is said while it stands");
    assert!(line.starts_with("a wait is open for "), "{line}");
    held.open();
    expect_reflection(&mut guest, id, RGFX_PIPELINE_OK);
    let line = said(&logs, "'s create of compute pipeline ").expect("its end is said");
    assert!(line.starts_with("a wait ended after "), "{line}");
}

/// So is a library's create
#[test]
fn a_library_create_that_stands_is_said_in_the_log() {
    let (device, platform, mut guest, _ring) = with_states(&[]);
    let held = HeldCall::new();
    (platform.world().script).push(MAKE_LIBRARY, Step::Hold(held.clone()));
    let logs = logs::capture();
    let id = obj(CONTEXT, 12);
    guest.send(&device, keyed_library_create(id, &[5, 6, 7, 8], None));
    assert!(held.reached(REACHED), "the make was never reached");
    let what = format!("context {CONTEXT}'s create of library {id:#x} waits for its make");
    let line = said(&logs, &what).expect("the create is said while it stands");
    assert!(line.starts_with("a wait is open for "), "{line}");
    held.open();
    next_event(&mut guest, RGFX_EVT_COMPLETE);
    let line = said(&logs, &what).expect("its end is said");
    assert!(line.starts_with("a wait ended after "), "{line}");
}
