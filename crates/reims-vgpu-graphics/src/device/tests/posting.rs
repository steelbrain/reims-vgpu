//! Posts onto a command queue's completion ring from the host's threads, as a decoder's
//! handlers make them: what a full ring tells the host, and in what order its records reach the
//! guest.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use parking_lot::Mutex;
use zerocopy::{FromBytes, IntoBytes};

use super::{
    QUEUE_COMPLETE, QUEUE_RING_DATA, QUEUE_SUBMIT, Rig, Taking, TakingHost, eventually,
    object_message, present, send_queue_create, vblank,
};
use crate::device::{
    CompletionPoster, Host, MIN_QUEUE_RING_DATA, PresentAnswer, QUIESCE_WITHIN, RingDegradation,
    Then,
};
use crate::wire::*;

/// The queue the tests make, in context 5.
const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;

/// The posts a host timed for the trace: each one's kind and values ([`Host::trace`]).
type Timed = Arc<Mutex<Vec<(&'static str, Vec<u64>)>>>;

/// A host that keeps each queue's completion poster as the device tells it of the queue, and
/// records what the device told it of its completion rings, the threads it raised on, and the
/// posts it timed for the trace, which it times on the tests' platform handler thread
/// ([`returns_at_once`]) alone.
#[derive(Clone, Default)]
struct PostingHost {
    posters: Arc<Mutex<Vec<CompletionPoster>>>,
    degraded: Arc<Mutex<Vec<RingDegradation>>>,
    raised_on: Arc<Mutex<Vec<Option<String>>>>,
    timed: Timed,
}

impl Host for PostingHost {
    fn raise_interrupt(&self, _vector: u32) {
        let thread = std::thread::current();
        self.raised_on.lock().push(thread.name().map(str::to_owned));
    }
    fn queue_made(&self, completion: &CompletionPoster) {
        self.posters.lock().push(completion.clone());
    }
    fn ring_degraded(&self, kind: RingDegradation) {
        self.degraded.lock().push(kind);
    }
    fn trace(&self, kind: &'static str, values: &[u64]) {
        if matches!(kind, "qraise" | "qhanded") {
            self.timed.lock().push((kind, values.to_vec()));
        }
    }
    fn times_posts_here(&self) -> bool {
        std::thread::current().name() == Some("platform-handler")
    }
    /// `QUIET_SCHEDULED` and `SCHEDULED_ASK`, which no test's driver takes but the quiet queues'
    /// ([`quiet_queue_rig`]).
    fn features(&self) -> u64 {
        u64::from(RGFX_FEATURE_QUIET_SCHEDULED) | RGFX_FEATURE_SCHEDULED_ASK
    }
    /// Wants the `CB_SCHEDULED` the ask names, before anything else of it, as the graphics host
    /// does (`reims-vgpu`'s `GraphicsControl::scheduled_ask`).
    fn scheduled_ask(&self, completion: &CompletionPoster, message: &[u8]) {
        if let Ok((ask, _)) = RgfxScheduledAsk::read_from_prefix(message) {
            completion.want_scheduled(ask.cb_seqno);
        }
    }
}

impl PostingHost {
    /// The poster of the last queue made.
    fn poster(&self) -> CompletionPoster {
        self.posters.lock().last().cloned().expect("a queue made")
    }

    fn degraded(&self) -> Vec<RingDegradation> {
        self.degraded.lock().clone()
    }

    /// The timed posts' kinds and values ([`Host::trace`]).
    fn timed(&self) -> Vec<(&'static str, Vec<u64>)> {
        self.timed.lock().clone()
    }
}

/// A started device with [`QUEUE`] made over the tests' rings, its host `host`.
fn queue_rig(host: &PostingHost) -> Rig {
    let mut rig = Rig::with_host(Box::new(host.clone()));
    rig.start();
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    rig
}

/// The `CB_SCHEDULED` of the command buffer at submission `seqno`.
fn scheduled(seqno: u64) -> Vec<u8> {
    RgfxCbScheduled {
        header: RgfxMsgHeader::of(RGFX_EVT_CB_SCHEDULED, size_of::<RgfxCbScheduled>(), seqno),
        cb_obj_id: 0x100_u64.wrapping_add(seqno),
    }
    .as_bytes()
    .to_vec()
}

/// The `CB_COMPLETE` of command buffer `cb_obj_id`, 48 bytes: the tests' 64 KiB ring holds 1365.
fn record(cb_obj_id: u64) -> Vec<u8> {
    RgfxCbComplete {
        header: RgfxMsgHeader::of(RGFX_EVT_CB_COMPLETE, size_of::<RgfxCbComplete>(), cb_obj_id),
        cb_obj_id,
        gpu_start_ns: 0,
        gpu_end_ns: 0,
        status: RGFX_CB_OK,
        error_code: 0,
    }
    .as_bytes()
    .to_vec()
}

/// How many records of [`record`]'s size the tests' ring holds from empty.
const HOLDS: u64 = QUEUE_RING_DATA as u64 / size_of::<RgfxCbComplete>() as u64;

/// The tests' queue completion ring's producer count.
fn produced(rig: &Rig) -> u64 {
    rig.region()
        .atomic_u64(QUEUE_COMPLETE)
        .load(Ordering::SeqCst)
}

/// The guest takes every record on the tests' queue completion ring and rings nothing: the
/// cb ids of those it took, in ring order, past `consumed`, its count before; its count after.
fn take_all(rig: &Rig, consumed: u64) -> (Vec<u64>, u64) {
    let data = u64::from(QUEUE_RING_DATA);
    let end = produced(rig);
    let mut at = consumed;
    let mut taken = Vec::new();
    while at < end {
        let off = QUEUE_COMPLETE + 256 + at % data;
        let head = rig.region().read(off, 16).unwrap();
        let ty = u32::from_le_bytes(head[0..4].try_into().unwrap());
        let size = u64::from(u32::from_le_bytes(head[4..8].try_into().unwrap()));
        if ty == RGFX_EVT_CB_COMPLETE {
            let body = rig.region().read(off + 16, 8).unwrap();
            taken.push(u64::from_le_bytes(body[0..8].try_into().unwrap()));
        }
        at += size;
    }
    rig.region()
        .atomic_u64(QUEUE_COMPLETE + 0x40)
        .store(end, Ordering::SeqCst);
    (taken, end)
}

/// On a queue created with `RGFX_QUEUE_QUIET_SCHEDULED`, its driver having taken
/// `QUIET_SCHEDULED`, a `CB_SCHEDULED` no one wants is posted with no raise and leaves the guest's
/// arm as it is; one whose buffer is wanted before its post raises
/// ([`CompletionPoster::want_scheduled`]); a want of a record posted quiet raises then, posting
/// nothing; and the queue's `CB_COMPLETE` raises as on any queue
#[test]
fn a_quiet_queue_s_scheduled_record_raises_only_where_wanted() {
    let host = PostingHost::default();
    let rig = quiet_queue_rig(&host);
    let poster = host.poster();
    let armed = rig.region().atomic_u32(QUEUE_COMPLETE + 0xc0);
    let raised = || host.raised_on.lock().len();
    let arm = || armed.store(1, Ordering::SeqCst);

    arm();
    poster.post(&scheduled(1));
    assert_eq!(produced(&rig), size_of::<RgfxCbScheduled>() as u64);
    assert_eq!(raised(), 0, "no one wants it");
    assert_eq!(armed.load(Ordering::SeqCst), 1, "the arm stands");
    poster.want_scheduled(1);
    assert_eq!(raised(), 1, "wanted once posted");
    assert_eq!(armed.load(Ordering::SeqCst), 0);

    arm();
    super::publish_queue_message(&rig, 0, 2, super::command_buffer(QUEUE, 0x102, 2));
    assert!(
        eventually(|| poster.quiet_kept() == Some((1, 0))),
        "buffer 2 begun"
    );
    poster.want_scheduled(2);
    assert_eq!(raised(), 1, "wanted before its post: nothing raised yet");
    poster.post(&scheduled(2));
    assert_eq!(raised(), 2, "wanted before its post");

    arm();
    poster.post(&record(3));
    assert_eq!(raised(), 3, "a completion raises");
}

/// A started device whose driver took `QUIET_SCHEDULED` and `SCHEDULED_ASK`, its host `host`,
/// with [`QUEUE`] made over the tests' rings with `RGFX_QUEUE_QUIET_SCHEDULED`, its completion
/// ring the smallest a queue may have ([`QUIET_COMPLETE_DATA`]).
fn quiet_queue_rig(host: &PostingHost) -> Rig {
    quiet_rig(Box::new(host.clone()))
}

/// The size of a quiet queue's completion ring in the tests: the smallest a queue may have.
const QUIET_COMPLETE_DATA: u32 = MIN_QUEUE_RING_DATA as u32;

/// How many buffers begun a quiet queue's ring of the tests keeps at most: as many
/// `CB_SCHEDULED` records as its completion ring holds (`ring`'s module doc).
const KEPT_MOST: usize = QUIET_COMPLETE_DATA as usize / size_of::<RgfxCbScheduled>();

/// [`quiet_queue_rig`] over `host`.
fn quiet_rig(host: Box<dyn Host>) -> Rig {
    let mut rig = Rig::with_host(host);
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_LO.into(),
        RGFX_FEATURE_QUIET_SCHEDULED,
    );
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_SCHEDULED_ASK >> 32) as u32,
    );
    rig.start();
    let context = (QUEUE >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32;
    let span = u64::from(RGFX_RING_HEADER_SIZE + QUEUE_RING_DATA);
    for ring in [super::QUEUE_SUBMIT, QUEUE_COMPLETE] {
        rig.send(super::block_message(
            RGFX_CMD_BLOCK_GRANT,
            context,
            ring,
            span,
        ));
    }
    let made = super::queue_create(QUEUE);
    let (mut create, _) = RgfxQueueCreate::read_from_prefix(&made).unwrap();
    create.complete_data_size = QUIET_COMPLETE_DATA;
    let mut create = create.as_bytes().to_vec();
    create.extend_from_slice(
        RgfxQueueCreateFlags {
            flags: RGFX_QUEUE_QUIET_SCHEDULED,
            max_command_buffer_count: 0,
        }
        .as_bytes(),
    );
    let seqno = rig.send(create);
    assert_eq!(
        rig.complete(),
        (seqno, RGFX_STATUS_OK),
        "the quiet queue is made"
    );
    rig
}

/// A guest's `SCHEDULED_ASK`s on a quiet queue's ring, a thousand of seqnos past every buffer the
/// queue took, each wanted by the host as the graphics host wants it: the ring keeps none of
/// them, and keeps the one buffer begun until its `CB_SCHEDULED`, which raises where an ask
/// wanted it; and a `CB_SCHEDULED` of seqno `u64::MAX` posts after it, keeping nothing
#[test]
fn a_quiet_queue_keeps_no_want_of_a_seqno_no_buffer_holds() {
    const ASKS: u64 = 1000;
    let host = PostingHost::default();
    let rig = quiet_queue_rig(&host);
    let poster = host.poster();
    let ask = |cb_seqno: u64| {
        RgfxScheduledAsk {
            header: RgfxMsgHeader::of(RGFX_CMD_SCHEDULED_ASK, size_of::<RgfxScheduledAsk>(), 0),
            cb_obj_id: 0x101,
            cb_seqno,
        }
        .as_bytes()
        .to_vec()
    };
    let taken = |at: u64| wait_taken(&rig, at);
    let mut at = super::publish_queue_message(&rig, 0, 1, super::command_buffer(QUEUE, 0x101, 1));
    for n in 0..ASKS {
        at = super::publish_queue_message(&rig, at, 2 + n, ask(2 + n * 7_919));
    }
    at = super::publish_queue_message(&rig, at, ASKS + 2, ask(u64::MAX));
    assert!(taken(at), "every ask taken");
    assert_eq!(poster.quiet_kept(), Some((1, 0)), "buffer 1 alone is kept");

    let armed = rig.region().atomic_u32(QUEUE_COMPLETE + 0xc0);
    let raised = || host.raised_on.lock().len();
    super::publish_queue_message(&rig, at, ASKS + 3, ask(1));
    assert!(
        eventually(|| poster.quiet_kept() == Some((1, 1))),
        "buffer 1 wanted"
    );
    let before = raised();
    armed.store(1, Ordering::SeqCst);
    poster.post(&scheduled(1));
    assert_eq!(raised(), before + 1, "wanted by its ask");
    assert_eq!(poster.quiet_kept(), Some((0, 0)));
    armed.store(1, Ordering::SeqCst);
    poster.post(&scheduled(u64::MAX));
    assert_eq!(poster.quiet_kept(), Some((0, 0)));
}

/// Waits, `PATIENCE` polls at most, for the queue's thread to take the tests' queue
/// submission ring through count `at` and go to sleep: whether it did.
fn wait_taken(rig: &Rig, at: u64) -> bool {
    let ring =
        |offset: u64| (rig.region().atomic_u64(QUEUE_SUBMIT + offset)).load(Ordering::SeqCst);
    eventually(|| ring(0x40) == at && ring(0x80) == 1)
}

/// How many buffers begun the quiet queue [`QUEUE`]'s ring keeps, and how many of them are
/// wanted.
fn quiet_kept(rig: &Rig) -> (usize, usize) {
    let queue = rig.device.shared.queues.lock().by_obj.get(&QUEUE).cloned();
    let kept = queue.and_then(|queue| queue.complete.lock().quiet_kept());
    kept.expect("the quiet queue lives")
}

/// Publishes `messages` on the tests' queue submission ring at count `at`, rings its doorbell
/// and waits for the queue's thread to take them all: the count past them.
fn publish_taken(rig: &Rig, at: u64, messages: &[Vec<u8>]) -> u64 {
    let at = super::publish_unrung(rig, at, messages);
    rig.device
        .mmio_write(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert!(wait_taken(rig, at), "the queue's thread took them");
    at
}

/// More messages than a quiet queue's ring of the tests keeps buffers begun.
const PAST_KEPT: u64 = 2 * KEPT_MOST as u64 + 60;

/// `COMMAND_BUFFER_IN_REGION`s that name no whole `COMMAND_BUFFER` on a quiet queue's ring, more
/// than the ring keeps buffers begun: each begun at its take and refused there with nothing
/// posted, so the ring keeps none of them
#[test]
fn a_quiet_queue_keeps_no_buffer_of_a_refused_reference() {
    let host = PostingHost::default();
    let rig = quiet_queue_rig(&host);
    let refused = |seqno| {
        RgfxCommandBufferInRegion {
            header: RgfxMsgHeader::of(
                RGFX_CMD_COMMAND_BUFFER_IN_REGION,
                size_of::<RgfxCommandBufferInRegion>(),
                seqno,
            ),
            region_offset: 0,
            byte_length: 0,
        }
        .as_bytes()
        .to_vec()
    };
    let messages: Vec<_> = (1..=PAST_KEPT).map(refused).collect();
    publish_taken(&rig, 0, &messages);
    let (begun, wanted) = quiet_kept(&rig);
    assert!(begun <= KEPT_MOST, "{begun} begun, past {KEPT_MOST}");
    assert_eq!((begun, wanted), (0, 0), "each refused is forgotten");
}

/// `COMMAND_BUFFER`s of 16, 24 and 32 bytes on a quiet queue's ring, too short to name their
/// buffer, more than the ring keeps buffers begun: the host can post no record of one, so the
/// ring begins none
#[test]
fn a_quiet_queue_begins_no_command_buffer_too_short_to_name_its_buffer() {
    let host = PostingHost::default();
    let rig = quiet_queue_rig(&host);
    let short = |seqno: u64| {
        let len = [16, 24, 32][(seqno % 3) as usize];
        let mut message = vec![0; len];
        let header = RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER, len, seqno);
        message[..16].copy_from_slice(header.as_bytes());
        message
    };
    let messages: Vec<_> = (1..=PAST_KEPT).map(short).collect();
    publish_taken(&rig, 0, &messages);
    let (begun, wanted) = quiet_kept(&rig);
    assert!(begun <= KEPT_MOST, "{begun} begun, past {KEPT_MOST}");
    assert_eq!((begun, wanted), (0, 0), "none begun");
}

/// Command buffers on a quiet queue's ring whose completion ring the guest broke, more than the
/// ring keeps buffers begun: each buffer's `CB_SCHEDULED` or `CB_COMPLETE` is dropped, and the
/// ring forgets the buffer there
#[test]
fn a_quiet_queue_forgets_a_buffer_whose_record_finds_its_ring_broken() {
    const ROUND: u64 = 50;
    let host = PostingHost::default();
    let rig = quiet_queue_rig(&host);
    let poster = host.poster();
    rig.region()
        .atomic_u64(QUEUE_COMPLETE + 0x40)
        .store(u64::from(QUIET_COMPLETE_DATA) + 8, Ordering::SeqCst);
    let mut at = 0;
    for first in (1..=PAST_KEPT).step_by(ROUND as usize) {
        let seqnos = first..first + ROUND;
        let messages: Vec<_> = (seqnos.clone())
            .map(|seqno| super::command_buffer(QUEUE, 0x100 + seqno, seqno))
            .collect();
        at = publish_taken(&rig, at, &messages);
        for seqno in seqnos {
            if seqno % 2 == 0 {
                poster.post(&scheduled(seqno));
            } else {
                poster.post(&record(seqno));
            }
        }
        let (begun, wanted) = quiet_kept(&rig);
        assert!(begun <= KEPT_MOST, "{begun} begun, past {KEPT_MOST}");
        assert_eq!(
            (begun, wanted),
            (0, 0),
            "each dropped record's buffer forgotten"
        );
    }
    assert_eq!(produced(&rig), 0, "nothing posted on the broken ring");
}

/// A doorbell's offer of a command buffer at one seqno, which the guest rewrites to another
/// before the queue's thread takes it, on a quiet queue, round after round, more rounds than the
/// ring keeps buffers begun: the offered seqno is begun at the doorbell and no record of it
/// follows, the buffer's records naming the seqno taken; the ring keeps no more buffers than its
/// bound
#[test]
fn a_quiet_queue_keeps_at_most_its_bound_of_buffers_rewritten_after_their_offer() {
    const ROUNDS: u64 = KEPT_MOST as u64 + 30;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    taking.quiet.store(true, Ordering::SeqCst);
    let rig = quiet_rig(Box::new(TakingHost(Arc::clone(&taking))));
    super::wait_queue_idle(&rig);
    let mut at = 0;
    for round in 0..ROUNDS {
        let (offered, taken) = (1_000_000 + round, round + 1);
        super::wait_parked(&rig);
        let message = super::command_buffer(QUEUE, 0x100 + round, offered);
        let region = Arc::clone(&rig.device.shared.region);
        let seqno_at = QUEUE_SUBMIT + 256 + at + 8;
        *taking.on_answer.lock() = Some(Box::new(move || {
            region.write(seqno_at, &taken.to_le_bytes());
        }));
        at = super::publish_unrung(&rig, at, &[message]);
        rig.device
            .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
        assert!(
            taking.answered.lock().contains_key(&offered),
            "round {round}: offered at the doorbell"
        );
        assert!(
            eventually(|| taking.carried.lock().len() as u64 == round + 1),
            "round {round}: carried out"
        );
        rig.region()
            .atomic_u64(QUEUE_COMPLETE + 0x40)
            .store(produced(&rig), Ordering::SeqCst);
        let (begun, _) = quiet_kept(&rig);
        assert!(
            begun <= KEPT_MOST,
            "round {round}: {begun} begun, past {KEPT_MOST}"
        );
    }
    let seen = taking.carried.lock().len() as u64;
    assert_eq!(seen, ROUNDS);
}

/// A command queue's completion ring's full spell is told to the host once, at its first post
/// that waits for room and found none, and the post that waited once it goes on; posts that find
/// room tell nothing, and the next spell is told again
#[test]
fn a_full_queue_ring_tells_its_spell_and_its_waited_posts() {
    use RingDegradation::{QueuePostWaited, QueueRingFull};
    let host = PostingHost::default();
    let rig = queue_rig(&host);
    let poster = host.poster();
    for cb in 0..HOLDS {
        poster.post(&record(cb));
    }
    assert_eq!(produced(&rig), HOLDS * 48);
    assert_eq!(host.degraded(), []);

    // One more waits for room, on a thread of its own: the spell is told, no waited post yet.
    let waiting = {
        let poster = poster.clone();
        std::thread::Builder::new()
            .name("waiting-poster".into())
            .spawn(move || poster.post(&record(HOLDS)))
            .unwrap()
    };
    assert!(
        eventually(|| !host.degraded().is_empty()),
        "the full ring was never told"
    );
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(host.degraded(), [QueueRingFull]);
    assert!(!waiting.is_finished(), "posted onto a full ring");

    // The guest takes every record: the post goes on, and is told.
    let (taken, consumed) = take_all(&rig, 0);
    assert_eq!(taken, (0..HOLDS).collect::<Vec<_>>());
    waiting.join().unwrap();
    assert_eq!(host.degraded(), [QueueRingFull, QueuePostWaited]);

    // Room: nothing is told. Full again: a spell of its own.
    poster.post(&record(HOLDS + 1));
    assert_eq!(host.degraded(), [QueueRingFull, QueuePostWaited]);
    let mut cb = HOLDS + 2;
    while poster.try_post(&record(cb)) {
        cb += 1;
    }
    assert_eq!(
        host.degraded(),
        [QueueRingFull, QueuePostWaited],
        "a post that waits for nothing told a spell"
    );
    let waiting = {
        let poster = poster.clone();
        std::thread::Builder::new()
            .name("waiting-poster".into())
            .spawn(move || poster.post(&record(cb)))
            .unwrap()
    };
    assert!(
        eventually(|| host.degraded().len() == 3),
        "the second spell was never told"
    );
    assert_eq!(host.degraded()[2], QueueRingFull);
    take_all(&rig, consumed);
    waiting.join().unwrap();
    assert_eq!(
        host.degraded(),
        [
            QueueRingFull,
            QueuePostWaited,
            QueueRingFull,
            QueuePostWaited
        ]
    );
}

/// What ran after a record ([`Then`]): its tag, the thread it ran on and the ring's producer
/// count then.
type Ran = Arc<Mutex<Vec<(u64, Option<String>, u64)>>>;

/// What follows a record: notes `tag` in `ran`, with its thread and the ring's producer count.
fn noting(rig: &Rig, ran: &Ran, tag: u64) -> Option<Then> {
    let (ran, region) = (Arc::clone(ran), Arc::clone(&rig.device.shared.region));
    Some(Box::new(move || {
        let produced = region.atomic_u64(QUEUE_COMPLETE).load(Ordering::SeqCst);
        let thread = std::thread::current();
        ran.lock()
            .push((tag, thread.name().map(str::to_owned), produced));
    }))
}

/// Runs `post` on a thread of its own, as a platform's handler thread: whether it returned
/// within ten seconds.
fn returns_at_once(post: impl FnOnce() + Send + 'static) -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("platform-handler".into())
        .spawn(move || {
            post();
            let _ = tx.send(());
        })
        .unwrap();
    rx.recv_timeout(Duration::from_secs(10)).is_ok()
}

/// A quiesce with completions of a queue's that found no room on its ring is refused at its
/// bound, a post that waits among them handed over with them; once the device goes on the guest
/// gets each in its order, once, what follows each run once; then a quiesce stops the device
#[test]
fn a_quiesce_with_completions_waiting_for_room_is_refused_and_none_is_lost() {
    let host = PostingHost::default();
    let rig = queue_rig(&host);
    *rig.device.shared.quiesce_within.lock() = Duration::from_millis(200);
    let poster = host.poster();
    for cb in 0..HOLDS {
        poster.post(&record(cb));
    }
    let ran = Ran::default();
    poster.post_unwaiting(&record(HOLDS), noting(&rig, &ran, 1));
    poster.post_unwaiting(&record(HOLDS + 1), noting(&rig, &ran, 2));
    assert!(rig.device.quiesce().is_err(), "completions held back");
    assert!(!rig.device.is_quiesced());
    poster.post(&record(HOLDS + 2));

    let (taken, consumed) = take_all(&rig, 0);
    assert_eq!(taken, (0..HOLDS).collect::<Vec<_>>());
    // Past the 16 bytes of padding at the ring's end.
    let end = consumed + 16 + 3 * 48;
    assert!(
        eventually(|| produced(&rig) >= end),
        "the completions were never posted"
    );
    let (taken, _) = take_all(&rig, consumed);
    assert_eq!(taken, [HOLDS, HOLDS + 1, HOLDS + 2]);
    rig.device.set_quiesce_within(QUIESCE_WITHIN);
    assert_eq!(rig.device.quiesce(), Ok(()));
    assert_eq!(produced(&rig), end, "a completion posted twice");
    let ran: Vec<u64> = ran.lock().iter().map(|r| r.0).collect();
    assert_eq!(ran, [1, 2]);
    rig.device.unquiesce();
}

/// A quiesce waits for a post under way on each ring, the control ring's and a queue's: an event
/// whose thread looked at the quiesce before it began is whole on its ring before a save reads
/// the ring's page and its count
#[test]
fn a_quiesce_waits_for_a_post_under_way_on_each_ring() {
    let host = PostingHost::default();
    let rig = queue_rig(&host);
    let shared = &rig.device.shared;
    let queue = Arc::clone(&shared.queues.lock().by_obj[&QUEUE]);
    for (ring, posting) in [("control", &shared.completion), ("queue", &queue.complete)] {
        std::thread::scope(|scope| {
            let held = posting.lock();
            let quiesce = scope.spawn(|| rig.device.quiesce());
            assert!(eventually(|| rig.device.is_quiesced()), "{ring}");
            std::thread::sleep(Duration::from_millis(50));
            let waited = !quiesce.is_finished();
            drop(held);
            assert_eq!(quiesce.join().unwrap(), Ok(()), "{ring}");
            assert!(waited, "ended beside a post on the {ring} ring");
        });
        rig.device.unquiesce();
    }
}

/// Whether `name` is the tests' queue's service thread's.
fn on_service_thread(name: &Option<String>) -> bool {
    name.as_deref() == Some(&*format!("reims-vgpu.graphics-queue-{QUEUE:#x}"))
}

/// Waits, after a post handed a record over onto the tests' queue's full ring, until the queue's
/// service thread sleeps with no wake pending ([`crate::wake::Wake::parked`]). The hand-over woke
/// it, and each take of a wake is followed by a look at the records handed over, so it has looked
/// since and found no room, the record still handed over; with the device's poll for room at a
/// minute, it looks again only when woken, which the guest's take of the ring does not do.
fn wait_service_thread_parked(rig: &Rig) {
    let queue = rig.device.shared.queues.lock().by_obj[&QUEUE].clone();
    assert!(
        eventually(|| queue.wake.parked(None)),
        "the queue's service thread did not park"
    );
}

/// A post that waits for nothing onto a full queue ring returns at once, the record handed to
/// the queue's service thread with what follows it; a post that waits goes behind them, and waits
/// for nothing either. Once the guest takes the ring, the service thread posts them in their
/// order, each followed by what follows it, then the waiting post's; it tells the ring's full
/// spell, and each of the three as a post that waited
#[test]
fn a_post_unwaiting_onto_a_full_queue_ring_returns_at_once_and_its_records_follow_in_order() {
    use RingDegradation::{QueuePostWaited, QueueRingFull};
    let host = PostingHost::default();
    let rig = queue_rig(&host);
    let poster = host.poster();
    for cb in 0..HOLDS {
        poster.post(&record(cb));
    }
    let ran = Ran::default();
    let posted = {
        let (poster, a, b) = (poster.clone(), noting(&rig, &ran, 1), noting(&rig, &ran, 2));
        returns_at_once(move || {
            poster.post_unwaiting(&record(HOLDS), a);
            poster.post_unwaiting(&record(HOLDS + 1), b);
            poster.post(&record(HOLDS + 2));
        })
    };
    assert!(posted, "a post behind records handed over waited for room");
    assert_eq!(rig.device.handed_over(), 2);
    assert_eq!(produced(&rig), HOLDS * 48, "posted onto a full ring");
    assert!(ran.lock().is_empty(), "ran before its record was posted");
    assert!(
        eventually(|| host.degraded() == [QueueRingFull]),
        "the spell was not told: {:?}",
        host.degraded()
    );

    let (taken, consumed) = take_all(&rig, 0);
    assert_eq!(taken, (0..HOLDS).collect::<Vec<_>>());
    assert!(
        eventually(|| produced(&rig) >= consumed + 16 + 3 * 48),
        "the handed records were never posted"
    );
    let (taken, _) = take_all(&rig, consumed);
    assert_eq!(taken, [HOLDS, HOLDS + 1, HOLDS + 2]);
    // Each ran on the service thread right after its own record: the first with its record on
    // the ring and the second's not yet, past the 16 bytes of padding at the ring's end.
    let ran = ran.lock().clone();
    assert_eq!(ran.iter().map(|r| r.0).collect::<Vec<_>>(), [1, 2]);
    assert!(
        ran.iter().all(|(_, thread, _)| on_service_thread(thread)),
        "{ran:?}"
    );
    assert_eq!(ran[0].2, consumed + 16 + 48);
    assert_eq!(ran[1].2, consumed + 16 + 2 * 48);
    let told = [
        QueueRingFull,
        QueuePostWaited,
        QueuePostWaited,
        QueuePostWaited,
    ];
    assert!(
        eventually(|| host.degraded() == told),
        "{:?}",
        host.degraded()
    );
}

/// A post that waits for nothing, finding records handed over and not yet posted, goes behind
/// them though the ring has room by then, and they are posted first, here or on the service
/// thread its hand-over wakes; a tried post goes nowhere: here the guest takes the ring while the
/// service thread, waiting for room, has not looked again
#[test]
fn a_post_unwaiting_goes_behind_records_handed_over_though_the_ring_has_room() {
    let host = PostingHost::default();
    let rig = queue_rig(&host);
    rig.device
        .shared
        .room_poll_ns
        .store(60_000_000_000, Ordering::Relaxed);
    let poster = host.poster();
    for cb in 0..HOLDS {
        poster.post(&record(cb));
    }
    poster.post_unwaiting(&record(HOLDS), None);
    // The service thread found no room for the record and looks again only after its poll; the
    // guest makes room, ringing nothing.
    wait_service_thread_parked(&rig);
    let (taken, consumed) = take_all(&rig, 0);
    assert_eq!(taken.len() as u64, HOLDS);
    assert!(!poster.try_post(&record(99)), "a tried post went ahead");
    assert_eq!(
        produced(&rig),
        consumed,
        "a post went ahead of a record handed over"
    );

    // Its hand-over wakes the service thread, which may take the records first: whichever
    // thread posts them posts both, in their order.
    poster.post_unwaiting(&record(HOLDS + 1), None);
    assert!(
        eventually(|| produced(&rig) == consumed + 16 + 2 * 48),
        "the records handed over were not posted: produced {}",
        produced(&rig)
    );
    let (taken, _) = take_all(&rig, consumed);
    assert_eq!(taken, [HOLDS, HOLDS + 1]);
    assert_eq!(rig.device.handed_over(), 2);
}

/// On a thread where the host times posts, a raise of a queue's vector is traced as `qraise`, with
/// the queue, and a post of the records handed over on its ring as `qhanded`, with the queue and
/// how many it posted, after the raises among them; on another thread neither is
#[test]
fn a_host_that_times_posts_on_a_thread_is_told_of_the_raises_and_handed_posts_there() {
    let host = PostingHost::default();
    let rig = queue_rig(&host);
    rig.device
        .shared
        .room_poll_ns
        .store(60_000_000_000, Ordering::Relaxed);
    let arm = || {
        rig.region()
            .atomic_u32(QUEUE_COMPLETE + 0xc0)
            .store(1, Ordering::SeqCst);
    };
    let poster = host.poster();
    let raised = host.raised_on.lock().len();
    arm();
    let posted = {
        let poster = poster.clone();
        returns_at_once(move || poster.post_unwaiting(&record(0), None))
    };
    assert!(posted);
    arm();
    poster.post(&record(1));
    assert_eq!(host.raised_on.lock().len(), raised + 2);
    let timed = host.timed();
    assert_eq!(timed.len(), 1, "{timed:?}");
    assert_eq!((timed[0].0, timed[0].1[0]), ("qraise", QUEUE));

    // A record handed over behind a full ring: the service thread finds no room and looks again
    // only after its poll, and the guest makes room, ringing nothing.
    for cb in 2..HOLDS {
        poster.post(&record(cb));
    }
    poster.post_unwaiting(&record(HOLDS), None);
    wait_service_thread_parked(&rig);
    let (taken, consumed) = take_all(&rig, 0);
    assert_eq!(taken.len() as u64, HOLDS);
    arm();
    let queue = rig.device.shared.queues.lock().by_obj[&QUEUE].clone();
    let shared = Arc::clone(&rig.device.shared);
    assert!(returns_at_once(move || assert!(shared.post_handed(&queue))));
    assert_eq!(produced(&rig), consumed + 16 + 48);
    let timed = host.timed();
    let kinds: Vec<_> = timed
        .iter()
        .map(|(kind, values)| (*kind, values[0]))
        .collect();
    assert_eq!(
        kinds,
        [("qraise", QUEUE), ("qraise", QUEUE), ("qhanded", QUEUE)]
    );
    assert_eq!(timed[2].1[1], 1, "the records it posted");
    assert!(timed[2].1[2] >= timed[1].1[1], "its time holds its raise's");
}

/// The records handed over to a queue's service thread when the device is reset are dropped,
/// none posted, and what follows each is run there; a post through the poster after the reset
/// posts nothing and runs what follows it at once
#[test]
fn a_reset_drops_the_records_handed_over_and_runs_what_follows_them() {
    let host = PostingHost::default();
    let rig = queue_rig(&host);
    let poster = host.poster();
    for cb in 0..HOLDS {
        poster.post(&record(cb));
    }
    let ran = Ran::default();
    poster.post_unwaiting(&record(HOLDS), noting(&rig, &ran, 1));
    poster.post_unwaiting(&record(HOLDS + 1), noting(&rig, &ran, 2));
    std::thread::sleep(Duration::from_millis(20));
    assert!(ran.lock().is_empty());

    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert!(eventually(|| ran.lock().len() == 2), "{:?}", ran.lock());
    poster.post_unwaiting(&record(HOLDS + 2), noting(&rig, &ran, 3));
    let ran = ran.lock().clone();
    assert_eq!(ran.iter().map(|r| r.0).collect::<Vec<_>>(), [1, 2, 3]);
    assert!(ran.iter().all(|&(_, _, produced)| produced == HOLDS * 48));
    assert_eq!(produced(&rig), HOLDS * 48, "posted after the reset");
}

/// The records handed over to a queue's service thread when the queue is destroyed are dropped
/// and what follows each is run, in order; a post after the destroy runs what follows it at once
#[test]
fn a_queue_s_destroy_drops_its_handed_records_and_runs_what_follows_them() {
    let host = PostingHost::default();
    let mut rig = queue_rig(&host);
    let poster = host.poster();
    for cb in 0..HOLDS {
        poster.post(&record(cb));
    }
    let ran = Ran::default();
    poster.post_unwaiting(&record(HOLDS), noting(&rig, &ran, 1));
    poster.post_unwaiting(&record(HOLDS + 1), noting(&rig, &ran, 2));

    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, QUEUE));
    assert!(eventually(|| ran.lock().len() == 2), "{:?}", ran.lock());
    assert!(eventually(|| rig.device.queue_count() == 0));
    poster.post_unwaiting(&record(HOLDS + 2), noting(&rig, &ran, 3));
    let ran = ran.lock().clone();
    assert_eq!(ran.iter().map(|r| r.0).collect::<Vec<_>>(), [1, 2, 3]);
    assert_eq!(produced(&rig), HOLDS * 48, "posted after the destroy");
}

/// A queue that ends while another thread, having found no room for a record handed over, is about
/// to put it back loses none: what follows that record runs on that thread, then what follows the
/// one behind it, once each, with nothing posted
#[test]
fn a_record_about_to_be_put_back_as_its_queue_ends_is_dropped_and_what_follows_it_runs() {
    let host = PostingHost::default();
    let mut rig = queue_rig(&host);
    // The service thread looks again only when woken.
    rig.device
        .shared
        .room_poll_ns
        .store(60_000_000_000, Ordering::Relaxed);
    let poster = host.poster();
    for cb in 0..HOLDS {
        poster.post(&record(cb));
    }
    let ran = Ran::default();
    poster.post_unwaiting(&record(HOLDS), noting(&rig, &ran, 1));
    poster.post_unwaiting(&record(HOLDS + 1), noting(&rig, &ran, 2));
    wait_service_thread_parked(&rig);

    let (at, stopped) = std::sync::mpsc::channel();
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let (at, wait) = (Mutex::new(at), Mutex::new(wait));
    *rig.device.shared.before_put_back.lock() = Some(Arc::new(move |_| {
        at.lock().send(()).unwrap();
        // Ends as `go` is dropped too, should the test fail first.
        let _ = wait.lock().recv();
    }));
    let queue = rig.device.shared.queues.lock().by_obj[&QUEUE].clone();
    let shared = Arc::clone(&rig.device.shared);
    let handler = std::thread::Builder::new()
        .name("platform-handler".into())
        .spawn(move || shared.post_handed(&queue))
        .unwrap();
    stopped.recv_timeout(Duration::from_secs(5)).unwrap();
    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, QUEUE));
    assert!(
        eventually(|| rig.device.queues_serving() == 0),
        "the queue's service thread did not end"
    );
    go.send(()).unwrap();
    handler.join().unwrap();

    let ran = ran.lock().clone();
    assert_eq!(ran.iter().map(|r| r.0).collect::<Vec<_>>(), [1, 2]);
    assert!(
        ran.iter()
            .all(|(_, thread, _)| thread.as_deref() == Some("platform-handler")),
        "{ran:?}"
    );
    assert_eq!(produced(&rig), HOLDS * 48, "posted after the queue's end");
}

/// A host that keeps each present's answer for the test to give, and records what the device
/// told it of its completion rings.
#[derive(Clone, Default)]
struct AnsweringHost {
    answers: Arc<Mutex<Vec<PresentAnswer>>>,
    degraded: Arc<Mutex<Vec<RingDegradation>>>,
}

impl Host for AnsweringHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn present_surface(
        &self,
        _display: u32,
        _iosurface_id: u32,
        _generation: Option<u64>,
        answer: PresentAnswer,
    ) {
        self.answers.lock().push(answer);
    }
    fn ring_degraded(&self, kind: RingDegradation) {
        self.degraded.lock().push(kind);
    }
}

/// An answer given off the control thread onto a full control ring returns at once: handed to the
/// control thread, it goes behind the answer the control thread waits to post and ahead of that
/// thread's next, and tells nothing itself. A `VBLANK` that finds it handed over is dropped though
/// the guest made room meanwhile, ringing nothing, and a tried post goes nowhere; once the guest
/// rings, every answer comes in that order
#[test]
fn an_answer_given_onto_a_full_control_ring_waits_for_nothing_and_keeps_its_place() {
    use RingDegradation::{ControlRingFull, VblankDropped};
    let host = AnsweringHost::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    rig.start();
    let shown = rig.send(present(0));
    assert!(eventually(|| host.answers.lock().len() == 1), "no present");
    rig.device
        .shared
        .room_poll_ns
        .store(60_000_000_000, Ordering::Relaxed);
    // 24-byte answers: the 32 KiB ring holds 1365 of them, and the control thread waits for room
    // for the next.
    let count = 1400;
    for _ in 0..count {
        rig.send(vblank(1));
    }
    assert!(
        eventually(|| *host.degraded.lock() == [ControlRingFull]),
        "the ring never filled"
    );
    let answer = host.answers.lock().pop().unwrap();
    assert!(
        returns_at_once(move || answer.answer(RGFX_STATUS_OK)),
        "an answer waited for room"
    );

    // The guest takes the ring, ringing nothing: the control thread looks again only after its
    // long poll.
    let mut seqnos = Vec::new();
    while let Some(bytes) = rig.event_now() {
        seqnos.push(complete_seqno(&bytes));
    }
    assert!(
        !seqnos.contains(&shown),
        "the answer went ahead of the post waiting"
    );
    rig.refresh();
    assert_eq!(*host.degraded.lock(), [ControlRingFull, VblankDropped]);
    assert!(
        !(rig.device.shared)
            .control_poster(rig.device.shared.epoch.load(Ordering::Acquire))
            .try_post(&crate::control::complete(1, 0)),
        "a tried post went ahead of the answer handed over"
    );
    assert!(
        rig.event_now().is_none(),
        "posted ahead of the answer handed over"
    );

    // The guest rings: the answer the control thread waited to post, then the one handed over,
    // then the rest of its answers.
    rig.device
        .mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    while seqnos.len() < count as usize + 1 {
        seqnos.push(complete_seqno(&rig.event().expect("an answer")));
    }
    let at = seqnos.iter().position(|&s| s == shown).unwrap();
    let waited = seqnos[at - 1];
    let mut expected: Vec<u64> = (shown + 1..=waited).collect();
    expected.push(shown);
    expected.extend(waited + 1..=shown + count);
    assert_eq!(seqnos, expected);
}

/// The seqno of the `COMPLETE` in `bytes`.
fn complete_seqno(bytes: &[u8]) -> u64 {
    let (header, _) = RgfxMsgHeader::read_from_prefix(bytes).unwrap();
    assert_eq!(header.r#type, RGFX_EVT_COMPLETE);
    header.seqno
}
