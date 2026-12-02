//! The host's settle at the device's reset (`GraphicsControl::settle_for_reset`) where a buffer
//! committed before the reset waits on the GPU, on another process's queue's surface timeline,
//! for that queue's buffer whose walk is held as the reset comes: its dispatch waiting for its
//! stage's fill outside the process, or for a pipeline still compiling. The control thread's
//! reset waits behind a ring-0 message held in its platform call, as one waiting for the host's
//! lock around the reset (QEMU's BQL) holds it. The settle cuts either wait short itself
//! (`GpuDevice::reset_begins`, `Pending::resetting`) and waits for the walk to end. The walk held
//! in a fill ends with its dispatch refused and commits its buffer, whose completion signals the
//! timeline: the settle waits for both buffers on the GPU. The walk held by a compile ends
//! without a commit; the reset ended its queue, so the settle sets that queue's timeline on the
//! CPU to the value waited for (`surface_order`, "Nor across the device's reset") and the waiting
//! buffer runs. Either way the reset returns with no time passed on the platform's clock: inside
//! its bound.

use std::thread::JoinHandle;

use reims_vgpu_graphics::ops::{
    RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SURFACE_ORDER, RgfxSurfaceOrderWait,
};
use reims_vgpu_vulkan::core::raise::death::DeathSite;
use reims_vgpu_vulkan::core::testkit::capture::catch_death;
use reims_vgpu_vulkan::core::testkit::impls::resource::FINISH;
use reims_vgpu_vulkan::core::testkit::{Step, World};

use super::prepass::{self, CONTEXT, begin, end, set_state, threads, with_states};
use super::*;

/// The fake's selector of a [`threads`] dispatch.
const THREADS: &str = "dispatchThreads:threadsPerThreadgroup:";

/// The fake's selector of a GPU wait on an event.
const WAIT: &str = "encodeWaitForEvent:value:";

/// The reader's process: [`CONTEXT`]'s queue 1 is the writer's.
const READER: u32 = CONTEXT + 1;

/// The reader's queue's rings: blocks past the writer's ([`with_states`]).
const READER_RINGS: (u64, u64) = (
    RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4_0000,
    RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x6_0000,
);

/// The rings' data size, as [`with_states`] makes them.
const RING_DATA: u32 = 0x1_0000;

/// `message` with its `seqno` set to `seqno`.
fn at(mut message: Vec<u8>, seqno: u64) -> Vec<u8> {
    message[8..16].copy_from_slice(&seqno.to_le_bytes());
    message
}

/// The writer's buffer: a dispatch of [`CONTEXT`]'s compute state `state`, at seqno 1.
fn dispatching(state: u64) -> Vec<u8> {
    let ops = [
        begin(),
        set_state(state),
        threads([64, 1, 1], [32, 1, 1]),
        end(),
    ];
    at(prepass::command_buffer_of(100, &ops), 1)
}

/// What [`chain`] leaves: the device, the reset's thread, the reader's committed buffer, the
/// writer's timeline it waits on, the call log's mark before the reset, and the control thread's
/// hold.
struct Chain {
    device: Arc<GraphicsDevice<FakePlatform>>,
    reset: JoinHandle<Result<(), DeathSite>>,
    reader: ObjId,
    timeline: ObjId,
    mark: u64,
    held: HeldCall,
}

/// The chain the module doc names, on `device` (of [`with_states`]): process [`READER`]'s queue
/// 1 made, its buffer naming the writer's seqno 1 (`SURFACE_ORDER`) is held at its command
/// buffer's make, after its begin looked and found that seqno not yet published, so the begin
/// waits for nothing; `send_writer` then sends the writer's buffer at seqno 1 and returns once its
/// walk is held, and the reader's buffer is committed waiting on the GPU on the writer's
/// timeline for 1, a buffer the host has not taken (`ahead`). Then the control thread is held
/// and the device reset on a thread of its own, as the host's.
fn chain(
    device: GraphicsDevice<FakePlatform>,
    platform: &FakePlatform,
    guest: &mut Guest,
    send_writer: impl FnOnce(&GraphicsDevice<FakePlatform>),
) -> Chain {
    let world = platform.world();
    world.hold_settles();
    assert_eq!(
        create_queue(&device, guest, READER, 1, READER_RINGS, RING_DATA, 0),
        RGFX_STATUS_OK
    );
    handle_made(&device, READER_RINGS.0);
    let mut reader = QueueRing::new(
        &device,
        READER_RINGS.0,
        READER_RINGS.1,
        u64::from(RING_DATA),
    );
    let made = HeldCall::new();
    (platform.faults()).at(
        "MTLCommandQueue",
        "commandBuffer",
        0,
        Fault::Hold(made.clone()),
    );
    let wait = RgfxSurfaceOrderWait {
        queue_obj_id: obj(CONTEXT, 1),
        seqno: 1,
    };
    let ops: [(u16, &[u8]); 3] = [
        (RGFX_OP_SURFACE_ORDER, wait.as_bytes()),
        (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
        (RGFX_OP_ENCODER_END, &[]),
    ];
    let read = at(command_buffer_of(obj(READER, 1), 200, &ops), 1);
    let mark = platform.call_log().mark();
    reader.send(&device, read);
    assert!(
        made.reached(Duration::from_secs(60)),
        "the reader's begin did not make its command buffer"
    );
    send_writer(&device);
    made.open();
    let reader_cb = committed(platform, 1)[0];
    let waits: Vec<(Option<ObjId>, Option<u64>)> = (platform.call_log().since(mark).iter())
        .filter(|c| c.sel == WAIT)
        .map(|c| (c.args[0].as_obj(), c.args[1].as_u64()))
        .collect();
    let &[(Some(timeline), Some(1))] = waits.as_slice() else {
        panic!("the reader does not wait on the GPU for the writer's seqno 1: {waits:?}");
    };
    assert_eq!(device.control.decoder().surface_order_counts().ahead, 1);
    let held = HeldCall::new();
    (platform.faults()).at(
        "MTLDevice",
        "newSamplerStateWithDescriptor:",
        0,
        Fault::Hold(held.clone()),
    );
    guest.send(&device, sampler_create(obj(READER, 5)));
    assert!(
        held.reached(Duration::from_secs(60)),
        "the sampler's create was not held"
    );
    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let mark = platform.call_log().mark();
    let reset = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || catch_death(|| resetter.reset()))
        .unwrap();
    Chain {
        device,
        reset,
        reader: reader_cb,
        timeline,
        mark,
        held,
    }
}

/// The GPU, for the reader's buffer of `chain`: it runs once the writer's timeline is set to the
/// value it waits for, as [`eventually`] sees; where it is not, the platform's clock moves past
/// the reset's bound, where a settle still waiting ends the process. Whether the timeline was
/// set, and what the reset came to.
fn reader_run(world: &World, platform: &FakePlatform, chain: &Chain) -> bool {
    let set = eventually(|| {
        (platform.call_log().since(chain.mark).iter()).any(|c| {
            c.obj == chain.timeline
                && c.sel == "setSignaledValue:"
                && c.args[0].as_u64().is_some_and(|value| value >= 1)
        })
    });
    if set {
        assert!(world.complete(
            chain.reader,
            CommandBufferStatus::COMPLETED,
            None,
            CompleteOn::Caller
        ));
    } else {
        world.clock.advance(RESET_SETTLE_BOUND);
    }
    set
}

/// A reset whose control thread is held returns inside its bound where a buffer committed before
/// it waits on the GPU, on another process's queue's surface timeline, for that queue's buffer
/// whose walk waits for its dispatch's stage fill outside the process: the settle cancels the
/// fill, the walk ends and commits the writer's buffer, and the GPU runs it, then the reader's
/// (the module doc)
#[test]
fn a_reset_with_its_control_thread_held_releases_a_wait_for_a_walk_held_in_a_stage_fill() {
    let (device, platform, mut guest, mut writer) = with_states(&[11]);
    let world = platform.world();
    world.script.push(THREADS, Step::Stage(7));
    let chain = chain(device, &platform, &mut guest, |device| {
        writer.send(device, dispatching(11));
        assert!(
            eventually(|| world.stages().started() == [7]),
            "the writer's dispatch did not wait for its stage's fill"
        );
    });
    assert!(
        eventually(|| world.stages().cancels() == 1),
        "the settle did not cancel the fill"
    );
    let writer_cb = committed(&platform, 2)
        .into_iter()
        .find(|&cb| cb != chain.reader)
        .expect("the writer's buffer");
    for cb in [writer_cb, chain.reader] {
        assert!(world.complete(cb, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller));
    }
    if !eventually(|| chain.reset.is_finished()) {
        world.clock.advance(RESET_SETTLE_BOUND);
    }
    assert_eq!(
        chain.reset.join().unwrap(),
        Ok(()),
        "the reset's settle waited past its bound for a buffer that waits on a walk held in a \
         stage fill"
    );
    chain.held.open();
    reset_done(&chain.device);
    world.complete_all(CompleteOn::Caller);
}

/// A reset whose control thread is held returns inside its bound where a buffer committed before
/// it waits on the GPU, on another process's queue's surface timeline, for that queue's buffer
/// whose walk waits for a pipeline it names whose create was answered and whose finish is slow:
/// the settle cuts the walk's wait short and sets the timeline (the module doc), and the compile
/// itself was not waited for
#[test]
fn a_reset_with_its_control_thread_held_releases_a_wait_for_a_walk_held_by_a_compile() {
    let (device, platform, mut guest, mut writer) = with_states(&[]);
    let world = platform.world();
    let finish = HeldCall::new();
    world.script.push(FINISH, Step::Hold(finish.clone()));
    guest.send(
        &device,
        compute_pipeline_create(obj(CONTEXT, 11), obj(CONTEXT, 10)),
    );
    assert!(guest.event_unstored().is_some(), "no reflection");
    assert!(
        finish.reached(Duration::from_secs(60)),
        "the make was never finished"
    );
    let chain = chain(device, &platform, &mut guest, |device| {
        let mark = platform.call_log().mark();
        let called = |sel: &str| (platform.call_log().since(mark).iter()).any(|c| c.sel == sel);
        writer.send(device, dispatching(11));
        // The writer's walk waits for the pipeline's store, after its begin made its buffer.
        assert!(
            eventually(|| called("commandBuffer")),
            "the writer's walk did not begin"
        );
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            !called(THREADS),
            "the writer's walk did not wait for the pipeline it names"
        );
    });
    let set = reader_run(world, &platform, &chain);
    if !eventually(|| chain.reset.is_finished()) {
        world.clock.advance(RESET_SETTLE_BOUND);
    }
    assert_eq!(
        chain.reset.join().unwrap(),
        Ok(()),
        "the reset's settle waited past its bound for a buffer that waits on a walk held by a \
         compile"
    );
    assert!(set, "the settle did not set the writer's timeline");
    finish.open();
    chain.held.open();
    reset_done(&chain.device);
    world.complete_all(CompleteOn::Caller);
}
