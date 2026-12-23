//! The host's settle at the device's reset (`GraphicsControl::settle_for_reset`) and the queue
//! walks begun before the reset (`walks`): the reset returns only once each has ended, its work
//! committed, within the reset's bound, and the settle first cuts short every wait a walk can sit
//! in when the reset comes, as the control thread's reset does, so each walk ends without that
//! thread, which may wait for the host's lock around the reset (QEMU's BQL). The tests hold the
//! control thread behind a ring-0 message whose platform call is held, standing for that lock,
//! and each wait must end with no time passed on the platform's clock: inside the bound.

use std::thread::JoinHandle;

use reims_vgpu_graphics::ops::{
    RGFX_OP_COMMIT_ORDER, RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SURFACE_ORDER,
    RgfxSurfaceOrderWait,
};
use reims_vgpu_vulkan::core::raise::death::{DeathKind, DeathSite};
use reims_vgpu_vulkan::core::testkit::capture::catch_death;
use reims_vgpu_vulkan::core::testkit::impls::resource::FINISH;
use reims_vgpu_vulkan::core::testkit::{Step, World};

use super::prepass::{self, CONTEXT, begin, end, set_state, threads, with_states};
use super::*;

/// The fake's selector of a [`threads`] dispatch.
const THREADS: &str = "dispatchThreads:threadsPerThreadgroup:";

/// The fake's selector of a GPU wait on an event.
const WAIT: &str = "encodeWaitForEvent:value:";

/// A blit encoder's begin and end: a command buffer's work that names nothing.
const BLIT: [(u16, &[u8]); 2] = [
    (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
    (RGFX_OP_ENCODER_END, &[]),
];

/// `message` with its `seqno` set to `seqno`.
fn at(mut message: Vec<u8>, seqno: u64) -> Vec<u8> {
    message[8..16].copy_from_slice(&seqno.to_le_bytes());
    message
}

/// A command buffer `cb_obj_id` of queue `queue_obj_id` whose `op` names `waits` and that then
/// blits, at seqno `seqno`.
fn naming(queue_obj_id: u64, cb_obj_id: u64, seqno: u64, op: u16, waits: &[(u64, u64)]) -> Vec<u8> {
    let body: Vec<u8> = (waits.iter())
        .flat_map(|&(queue_obj_id, seqno)| {
            RgfxSurfaceOrderWait {
                queue_obj_id,
                seqno,
            }
            .as_bytes()
            .to_vec()
        })
        .collect();
    let mut ops: Vec<(u16, &[u8])> = vec![(op, body.as_slice())];
    ops.extend(BLIT);
    at(command_buffer_of(queue_obj_id, cb_obj_id, &ops), seqno)
}

/// Holds the control thread's telling of the next reset: a ring-0 sampler create of `obj_id`,
/// held in its platform call, which the control thread tells the host of a reset only after, as
/// one waiting for the host's lock around the reset holds it. The hold, once the create reached
/// it.
fn control_thread_held(
    device: &GraphicsDevice<FakePlatform>,
    platform: &FakePlatform,
    guest: &mut Guest,
    obj_id: u64,
) -> HeldCall {
    let held = HeldCall::new();
    (platform.faults()).at(
        "MTLDevice",
        "newSamplerStateWithDescriptor:",
        0,
        Fault::Hold(held.clone()),
    );
    guest.send(device, sampler_create(obj_id));
    assert!(
        held.reached(Duration::from_secs(60)),
        "the sampler's create was not held"
    );
    held
}

/// The device's reset on a thread of its own, as the host's, its death caught.
fn resetting(device: &Arc<GraphicsDevice<FakePlatform>>) -> JoinHandle<Result<(), DeathSite>> {
    let resetter = Arc::clone(device);
    std::thread::Builder::new()
        .name("host".into())
        .spawn(move || catch_death(|| resetter.reset()))
        .unwrap()
}

/// Waits ([`eventually`]) for the reset on `reset` to return with no time passed on `world`'s
/// clock, so inside its bound; where it has not, moves the clock past the bound, where a settle
/// still waiting ends the process. What the reset came to.
fn returned_inside_the_bound(
    world: &World,
    reset: JoinHandle<Result<(), DeathSite>>,
) -> Result<(), DeathSite> {
    if !eventually(|| reset.is_finished()) {
        world.clock.advance(RESET_SETTLE_BOUND);
    }
    reset.join().unwrap()
}

/// The death of a reset whose settle ran past its bound.
const PAST_THE_BOUND: DeathSite = DeathSite {
    kind: DeathKind::Abort,
    file: "the device's reset",
    line: 0,
};

/// A device with process 1's queue 1 and a sampler 4 of process 1, the walks of buffers on
/// lanes held at the gate: the device, its platform, the guest's ring 0 and the queue's ring.
fn one_queue_gated() -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    Guest,
    QueueRing,
) {
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK
    );
    let ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    (device, platform, guest, ring)
}

/// A reset returns only once each queue walk begun before it has ended, its work committed, so
/// the settle's wait for the GPU sees that work: a walk held long, as a cold pipeline make holds
/// one, is waited for, with the control thread's reset held too
#[test]
fn a_reset_waits_for_a_walk_begun_before_it() {
    let (device, platform, mut guest, mut ring) = one_queue_gated();
    let gate = WalkGate::on(&device);
    ring.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
    assert!(gate.reached(), "the walk did not start");
    let held = control_thread_held(&device, &platform, &mut guest, obj(2, 5));
    let commits = platform.call_log().count("commit");
    let device = Arc::new(device);
    let reset = resetting(&device);
    assert!(
        eventually(|| device.control.settles_begun.load(Ordering::SeqCst) == 1),
        "the reset did not settle"
    );
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        !reset.is_finished(),
        "the reset returned with a walk begun before it under way"
    );
    gate.open();
    assert_eq!(returned_inside_the_bound(platform.world(), reset), Ok(()));
    assert!(
        platform.call_log().count("commit") > commits,
        "the walk was not committed before the reset returned"
    );
    held.open();
    reset_done(&device);
    platform.world().complete_all(CompleteOn::Caller);
}

/// A reset whose walk begun before it has not ended [`RESET_SETTLE_BOUND`] on, on the platform's
/// clock, ends the process there, as one whose GPU work runs past the bound does. Before the
/// bound it waits
#[test]
fn a_reset_whose_walk_runs_past_the_bound_ends_the_process() {
    let (device, platform, _guest, mut ring) = one_queue_gated();
    let world = platform.world();
    let gate = WalkGate::on(&device);
    ring.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
    assert!(gate.reached(), "the walk did not start");
    let device = Arc::new(device);
    let reset = resetting(&device);
    assert!(
        eventually(|| device.control.settles_begun.load(Ordering::SeqCst) == 1),
        "the reset did not settle"
    );
    world
        .clock
        .advance(RESET_SETTLE_BOUND - Duration::from_millis(1));
    std::thread::sleep(Duration::from_millis(100));
    assert!(!reset.is_finished(), "the reset ended before the bound");
    world.clock.advance(Duration::from_millis(1));
    assert_eq!(reset.join().unwrap(), Err(PAST_THE_BOUND));
    gate.open();
    world.complete_all(CompleteOn::Caller);
}

/// A reset of the machine whose device's GPU is lost ends the process, so the guest does not start
/// again with nothing to draw it. One before the loss returns, and so does a guest's own write of 0
/// to `STATUS` after it, the guest running on
#[test]
fn a_machine_s_reset_after_the_gpu_is_lost_ends_the_process() {
    let (device, platform, _guest, _ring) = with_states(&[11]);
    assert_eq!(catch_death(|| device.reset()), Ok(()));
    platform.world().lose();
    let write = || device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(catch_death(write), Ok(()));
    let lost = DeathSite {
        kind: DeathKind::Abort,
        file: "the device's reset",
        line: 0,
    };
    assert_eq!(catch_death(|| device.reset()), Err(lost));
}

/// A walk waiting, as the reset comes, for another queue's buffer its `COMMIT_ORDER` names that
/// the host has not taken, is cut short by the settle (`commit_order::Cancel`) and goes on: the
/// reset returns inside its bound, with the control thread's reset held
#[test]
fn a_reset_ends_a_walk_s_wait_for_a_buffer_its_commit_order_names() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, [mut first, mut second, _]) =
        two_processes_taking(&raised, u64::from(RGFX_FEATURE_COMMIT_ORDER));
    // Queue 1's buffer at seqno 1, published with its ring asleep and no doorbell rung: the host
    // never takes it.
    assert!(
        eventually(|| first.consumer_idle() == RGFX_CONSUMER_ASLEEP),
        "queue 1's ring did not sleep"
    );
    first.publish(at(command_buffer_of(obj(1, 1), 100, &BLIT), 1));
    // Queue 2's buffer names it: its walk waits for its commit.
    let named = naming(obj(1, 2), 200, 1, RGFX_OP_COMMIT_ORDER, &[(obj(1, 1), 1)]);
    second.send(&device, named);
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        platform.world().committed().is_empty(),
        "queue 2's buffer was committed before the buffer it names"
    );
    let held = control_thread_held(&device, &platform, &mut guest, obj(2, 5));
    let device = Arc::new(device);
    let reset = resetting(&device);
    assert_eq!(returned_inside_the_bound(platform.world(), reset), Ok(()));
    held.open();
    reset_done(&device);
    platform.world().complete_all(CompleteOn::Caller);
}

/// A walk waiting at its commit, as the reset comes, for a buffer of its process's other queue
/// answered `CB_SUBMITTED` on its doorbell's thread before the walk began (`sequencer`), whose
/// queue the reset ended before the queue's thread took it, so that it is never begun and its
/// ticket is given back only as the control thread's reset drops its queue, is cut short by the
/// settle and goes on: the reset returns inside its bound, with the control thread's reset held
#[test]
fn a_reset_ends_a_walk_s_wait_for_a_buffer_answered_at_its_doorbell() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, [mut first, mut second, _]) = two_processes(&raised);
    let world = platform.world();
    let gate = WalkGate::in_place(&device);
    // Queue 1's short buffer, walked on the queue's service thread and held there, and behind it
    // one that asks for its `CB_SUBMITTED`, answered as the walk begins, before the thread takes
    // it.
    wait_idle(&device, first.submit_off);
    first.publish(at(command_buffer_of(obj(1, 1), 100, &BLIT), 1));
    first.publish(at(asking(obj(1, 1), 101), 2));
    device.mmio_write(RGFX_REG_DOORBELL.into(), first.submit_off as u32);
    assert!(
        gate.reached(),
        "queue 1's first buffer's walk did not start"
    );
    let walked_on = gate.taken_on().unwrap_or_default();
    assert!(
        walked_on.starts_with("reims-vgpu.graphics-queue-"),
        "queue 1's first buffer walked on {walked_on:?}"
    );
    assert!(
        first.has_event(),
        "queue 1's second buffer was not answered at its doorbell"
    );
    // Queue 2's buffer, begun after that answer: committed only after the answered buffer.
    second.send(&device, at(command_buffer_of(obj(1, 2), 200, &BLIT), 1));
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        world.committed().is_empty(),
        "queue 2's buffer was committed before the buffer answered before it"
    );
    let held = control_thread_held(&device, &platform, &mut guest, obj(2, 5));
    let device = Arc::new(device);
    let reset = resetting(&device);
    // The reset has ended the queues once its settle begins: queue 1's thread, past its walk,
    // takes nothing more.
    assert!(
        eventually(|| device.control.settles_begun.load(Ordering::SeqCst) == 1),
        "the reset did not settle"
    );
    gate.open();
    assert_eq!(returned_inside_the_bound(world, reset), Ok(()));
    held.open();
    reset_done(&device);
    world.complete_all(CompleteOn::Caller);
}

/// A walk whose begin waits, as the reset comes, for another process's buffer its
/// `SURFACE_ORDER` names that the host has not taken (`surface_order`, "A buffer named before the
/// host walks it") is cut short by the settle and goes on: it is committed waiting on the GPU for
/// that buffer's queue's timeline, which the settle then sets, as the buffer is never taken
/// (`surface_order`, "Nor across the device's reset"); the reset returns once that work has run,
/// inside its bound, with the control thread's reset held
#[test]
fn a_reset_ends_a_begin_s_wait_for_a_buffer_its_surface_order_names() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, [mut writer, _, mut reader]) = two_processes(&raised);
    let world = platform.world();
    world.hold_settles();
    assert!(
        eventually(|| writer.consumer_idle() == RGFX_CONSUMER_ASLEEP),
        "the writer's ring did not sleep"
    );
    writer.publish(at(command_buffer_of(obj(1, 1), 100, &BLIT), 1));
    let read = naming(obj(2, 1), 200, 1, RGFX_OP_SURFACE_ORDER, &[(obj(1, 1), 1)]);
    reader.send(&device, read);
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        world.committed().is_empty(),
        "the reader was committed before the buffer it names"
    );
    let held = control_thread_held(&device, &platform, &mut guest, obj(1, 5));
    let device = Arc::new(device);
    let mark = platform.call_log().mark();
    let reset = resetting(&device);
    // The GPU: the reader's buffer runs once the timeline it waits on reaches its value.
    let ran = eventually(|| {
        let calls = platform.call_log().since(mark);
        let waited = (calls.iter())
            .filter(|c| c.sel == WAIT)
            .find_map(|c| Some((c.args[0].as_obj()?, c.args[1].as_u64()?)));
        let Some((timeline, value)) = waited else {
            return false;
        };
        let set = (calls.iter()).any(|c| {
            c.obj == timeline
                && c.sel == "setSignaledValue:"
                && c.args[0].as_u64().is_some_and(|v| v >= value)
        });
        set && world.complete_all(CompleteOn::Caller) > 0
    });
    assert_eq!(returned_inside_the_bound(world, reset), Ok(()));
    assert!(ran, "the reader's buffer did not run");
    held.open();
    reset_done(&device);
    world.complete_all(CompleteOn::Caller);
}

/// A walk whose dispatch waits, as the reset comes, for its stage's fill outside the process is
/// cut short by the settle (`GpuDevice::reset_begins`): the fill ends cancelled, the dispatch is
/// refused, and the reset returns inside its bound, with the control thread's reset held
#[test]
fn a_reset_ends_a_walk_s_wait_for_its_stage_s_fill() {
    let (device, platform, mut guest, mut ring) = with_states(&[11]);
    let world = platform.world();
    world.script.push(THREADS, Step::Stage(7));
    let ops = [
        begin(),
        set_state(11),
        threads([64, 1, 1], [32, 1, 1]),
        end(),
    ];
    ring.send(&device, prepass::command_buffer_of(100, &ops));
    assert!(
        eventually(|| world.stages().started() == [7]),
        "no fill started"
    );
    let held = control_thread_held(&device, &platform, &mut guest, obj(CONTEXT + 1, 5));
    let device = Arc::new(device);
    let reset = resetting(&device);
    assert_eq!(returned_inside_the_bound(world, reset), Ok(()));
    assert_eq!(world.stages().cancels(), 1, "the fill was not cancelled");
    held.open();
    reset_done(&device);
    world.complete_all(CompleteOn::Caller);
}

/// A walk waiting, as the reset comes, for a pipeline its buffer names whose create was answered
/// and whose finish is slow is cut short by the settle (`Pending::resetting`): it goes on, and
/// the reset returns inside its bound, with the control thread's reset held
#[test]
fn a_reset_ends_a_walk_s_wait_for_a_pipeline_still_compiling() {
    let (device, platform, mut guest, mut ring) = with_states(&[]);
    let world = platform.world();
    let finish = HeldCall::new();
    world.script.push(FINISH, Step::Hold(finish.clone()));
    let id = obj(CONTEXT, 11);
    guest.send(&device, compute_pipeline_create(id, obj(CONTEXT, 10)));
    assert!(guest.event_unstored().is_some(), "no reflection");
    assert!(
        finish.reached(Duration::from_secs(60)),
        "the make was never finished"
    );
    let ops = [
        begin(),
        set_state(11),
        threads([64, 1, 1], [32, 1, 1]),
        end(),
    ];
    ring.send(&device, prepass::command_buffer_of(100, &ops));
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        world.committed().is_empty(),
        "the buffer was committed before the pipeline it names was stored"
    );
    let held = control_thread_held(&device, &platform, &mut guest, obj(CONTEXT + 1, 5));
    let device = Arc::new(device);
    let reset = resetting(&device);
    assert_eq!(returned_inside_the_bound(world, reset), Ok(()));
    finish.open();
    held.open();
    reset_done(&device);
    world.complete_all(CompleteOn::Caller);
}

/// A walk's end waiting, as the reset comes, for a make ahead of a dispatch the walk never
/// reached that is still being made (`prepass`, "Not across a reset") is cut short by the settle
/// (`Decoders::resetting`): it goes on, and the reset returns inside its bound while the make
/// still runs, with the control thread's reset held
#[test]
fn a_reset_ends_a_walk_s_end_s_wait_for_a_make_ahead() {
    let (device, platform, mut guest, mut ring) = with_states(&[11]);
    let world = platform.world();
    let make = HeldCall::new();
    world.hold_prepare(make.clone());
    // An op no decoder knows: the walk faults the buffer there, before its dispatch, and its end
    // waits for the make ahead of that dispatch.
    let ops = [
        begin(),
        prepass::op(0x20ff, &[]),
        set_state(11),
        threads([64, 1, 1], [32, 1, 1]),
        end(),
    ];
    let gate = WalkGate::on(&device);
    ring.send(&device, prepass::command_buffer_of(100, &ops));
    assert!(gate.reached(), "the walk did not start");
    assert!(
        make.reached(Duration::from_secs(60)),
        "nothing was made ahead"
    );
    gate.open();
    assert!(
        eventually(|| device.control.decoders.prepass_closes_waiting() == 1),
        "the walk's end did not wait for the make ahead"
    );
    let held = control_thread_held(&device, &platform, &mut guest, obj(CONTEXT + 1, 5));
    let device = Arc::new(device);
    let reset = resetting(&device);
    assert_eq!(returned_inside_the_bound(world, reset), Ok(()));
    assert_eq!(device.control.decoders.prepass_closes_waiting(), 0);
    make.open();
    held.open();
    reset_done(&device);
    world.complete_all(CompleteOn::Caller);
}
