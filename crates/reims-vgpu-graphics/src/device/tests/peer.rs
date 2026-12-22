//! The wire round trip with a fake peer: [`FakeGuest`] speaks the wire to the real [`Device`] as
//! the guest's kext and bundle do, against a host that answers as a decoder would, with no GPU.
//! It records what crosses the wire as lines of a trace:
//! - every register read and write, doorbells among them;
//! - every record the guest publishes, and every record it takes from a completion ring;
//! - each arm of a completion ring and its re-check;
//! - each interrupt the guest takes;
//! - each ring header where the traffic has settled, every nonzero word of it.
//!
//! A script's trace is kept in a file beside this one (`peer_wire2.trace` for the wire-2
//! guest's). The test fails where the device's traffic differs from it. Where a change means
//! to alter that traffic, the file is recorded again from its own build
//! (`RVG_PEER_RECORD=1 cargo nextest run -p reims-vgpu-graphics -E 'test(/peer/)'`), and its diff is
//! reviewed with the change.
//!
//! The script fixes every choice the wire leaves to timing:
//! - the guest arms a completion ring before it publishes what that ring answers, and waits for
//!   the interrupt rather than polling, so each answer raises exactly once;
//! - it publishes on a submission ring only once the host has taken everything on it and sleeps,
//!   so each post rings the doorbell;
//! - it takes a header snapshot only where every submission ring is idle and every answer it
//!   waits for is taken.

use std::collections::VecDeque;

use parking_lot::Condvar;

use super::*;
use crate::ops::{RGFX_COMMAND_BUFFER_OPS_OFFSET, RgfxCommandBuffer};

/// The feature bits the peer host offers: the real host's.
const PEER_FEATURES: u64 =
    (RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_SURFACE_CACHE | RGFX_FEATURE_CB_SUBMITTED) as u64;

/// How many 1 ms looks the guest takes for what the host owes it: the device tests'
/// [`super::PATIENCE`], a guard against a hang alone.
const PATIENCE_MS: u32 = super::PATIENCE;

/// The interrupts the host raised and the guest has not yet taken, in order.
#[derive(Default)]
struct Raised {
    vectors: Mutex<VecDeque<u32>>,
    moved: Condvar,
}

/// Every feature bit the wire names, which a host offering all of them offers.
const EVERY_FEATURE: u64 = PEER_FEATURES
    | (RGFX_FEATURE_QUIET_SCHEDULED
        | RGFX_FEATURE_CONSUMED_DOORBELL
        | RGFX_FEATURE_QUEUE_BARRIER
        | RGFX_FEATURE_CB_PARTS
        | RGFX_FEATURE_PAGES_BUFFERS
        | RGFX_FEATURE_QUEUE_VECTORS
        | RGFX_FEATURE_UNSHARED_QUEUES
        | RGFX_FEATURE_SUBMIT_ROOM) as u64;

/// A host that offers `features`, answers each `COMMAND_BUFFER` with its `CB_COMPLETE`
/// (`RGFX_CB_OK`, GPU times 0) on the queue's completion ring, as [`QueueTestHost`] does, keeps
/// every interrupt for the guest to take, and keeps each `QUEUE_CREATE` it is handed, whole.
struct PeerHost {
    raised: Arc<Raised>,
    features: u64,
    /// The feature bits 64 to 95 it offers (`FEATURES_EXT`).
    features_ext: u32,
    creates: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl Host for PeerHost {
    fn raise_interrupt(&self, vector: u32) {
        self.raised.vectors.lock().push_back(vector);
        self.raised.moved.notify_all();
    }
    fn features(&self) -> u64 {
        self.features
    }
    fn features_ext(&self) -> u32 {
        self.features_ext
    }
    fn stage3_message(&self, completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        if header.r#type == RGFX_CMD_QUEUE_CREATE {
            self.creates.lock().push(message.to_vec());
        }
        if header.r#type != RGFX_CMD_COMMAND_BUFFER {
            return;
        }
        let (cb, _) = RgfxCommandBuffer::read_from_prefix(message).unwrap();
        let done = RgfxCbComplete {
            header: RgfxMsgHeader {
                r#type: RGFX_EVT_CB_COMPLETE,
                size: size_of::<RgfxCbComplete>() as u32,
                seqno: header.seqno,
            },
            cb_obj_id: cb.cb_obj_id,
            gpu_start_ns: 0,
            gpu_end_ns: 0,
            status: RGFX_CB_OK,
            error_code: 0,
        };
        completion.post(done.as_bytes());
    }
}

/// A register's name in the trace.
fn register_name(offset: u32) -> String {
    match offset {
        RGFX_REG_MAGIC => "MAGIC".into(),
        RGFX_REG_VERSION => "VERSION".into(),
        RGFX_REG_FEATURES_LO => "FEATURES_LO".into(),
        RGFX_REG_FEATURES_HI => "FEATURES_HI".into(),
        RGFX_REG_STATUS => "STATUS".into(),
        RGFX_REG_REGION_SIZE_LO => "REGION_SIZE_LO".into(),
        RGFX_REG_REGION_SIZE_HI => "REGION_SIZE_HI".into(),
        RGFX_REG_DOORBELL => "DOORBELL".into(),
        RGFX_REG_DRIVER_FEATURES_LO => "DRIVER_FEATURES_LO".into(),
        RGFX_REG_DRIVER_FEATURES_HI => "DRIVER_FEATURES_HI".into(),
        RGFX_REG_CONSUMED => "CONSUMED".into(),
        other => format!("{other:#05x}"),
    }
}

/// A message type's name in the trace, for the types the script meets.
fn type_name(r#type: u32) -> String {
    match r#type {
        RGFX_MSG_PAD => "PAD".into(),
        RGFX_CMD_GET_DISPLAYS => "GET_DISPLAYS".into(),
        RGFX_CMD_BLOCK_GRANT => "BLOCK_GRANT".into(),
        RGFX_CMD_QUEUE_CREATE => "QUEUE_CREATE".into(),
        RGFX_CMD_OBJECT_DESTROY => "OBJECT_DESTROY".into(),
        RGFX_CMD_CONTEXT_CLOSE => "CONTEXT_CLOSE".into(),
        RGFX_CMD_COMMAND_BUFFER => "COMMAND_BUFFER".into(),
        RGFX_EVT_COMPLETE => "COMPLETE".into(),
        RGFX_EVT_DISPLAYS => "DISPLAYS".into(),
        RGFX_EVT_CB_COMPLETE => "CB_COMPLETE".into(),
        RGFX_EVT_SUBMIT_ROOM => "SUBMIT_ROOM".into(),
        other => format!("{other:#x}"),
    }
}

/// The 8-byte words of `bytes` past the 16-byte header, little-endian, in hex.
fn body_words(bytes: &[u8]) -> String {
    let words: Vec<String> = bytes[16.min(bytes.len())..]
        .chunks(8)
        .map(|w| {
            let mut word = [0u8; 8];
            word[..w.len()].copy_from_slice(w);
            format!("{:#x}", u64::from_le_bytes(word))
        })
        .collect();
    words.join(" ")
}

/// One ring pair as the guest keeps it: a submission ring it produces into and a completion ring
/// it consumes from, with its counts.
struct GuestRing {
    /// The pair's name in the trace.
    name: &'static str,
    submit: u64,
    complete: u64,
    submit_data: u64,
    complete_data: u64,
    /// The id its doorbell writes.
    ring_id: u32,
    /// The MSI-X vector its completion ring raises.
    vector: u32,
    /// The guest's count of the submission ring.
    produced: u64,
    /// The guest's count of the completion ring.
    consumed: u64,
    /// The last seqno it stamped.
    seqno: u64,
}

impl GuestRing {
    /// Ring 0, the control ring pair.
    fn control() -> GuestRing {
        GuestRing {
            name: "ring0",
            submit: RGFX_CONTROL_SUBMIT_OFFSET,
            complete: RGFX_CONTROL_COMPLETE_OFFSET,
            submit_data: RGFX_CONTROL_RING_DATA_SIZE.into(),
            complete_data: RGFX_CONTROL_RING_DATA_SIZE.into(),
            ring_id: RGFX_CONTROL_RING_ID,
            vector: 0,
            produced: 0,
            consumed: 0,
            seqno: 0,
        }
    }

    /// The tests' queue ring pair ([`QUEUE_SUBMIT`], [`QUEUE_COMPLETE`]), raising vector 3.
    fn queue(name: &'static str) -> GuestRing {
        GuestRing {
            name,
            submit: QUEUE_SUBMIT,
            complete: QUEUE_COMPLETE,
            submit_data: QUEUE_RING_DATA.into(),
            complete_data: QUEUE_RING_DATA.into(),
            ring_id: QUEUE_SUBMIT as u32,
            vector: 3,
            produced: 0,
            consumed: 0,
            seqno: 0,
        }
    }
}

/// The guest: the device it drives, what it has seen, and its rings.
struct FakeGuest {
    rig: Rig,
    raised: Arc<Raised>,
    trace: Vec<String>,
    control: GuestRing,
    /// The `QUEUE_CREATE`s the host was handed, in order ([`PeerHost`]).
    creates: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl FakeGuest {
    /// A guest of a device whose host offers the real host's features ([`PEER_FEATURES`]).
    fn new() -> FakeGuest {
        FakeGuest::offered(PEER_FEATURES)
    }

    /// A guest of a device whose host offers `features`.
    fn offered(features: u64) -> FakeGuest {
        FakeGuest::offered_ext(features, 0)
    }

    /// A guest of a device whose host offers `features`, and `features_ext` of bits 64 to 95.
    fn offered_ext(features: u64, features_ext: u32) -> FakeGuest {
        let raised = Arc::new(Raised::default());
        let creates = Arc::default();
        let rig = Rig::with_host(Box::new(PeerHost {
            raised: Arc::clone(&raised),
            features,
            features_ext,
            creates: Arc::clone(&creates),
        }));
        FakeGuest {
            rig,
            raised,
            trace: Vec::new(),
            control: GuestRing::control(),
            creates,
        }
    }

    fn region(&self) -> &Region {
        self.rig.region()
    }

    fn note(&mut self, line: String) {
        self.trace.push(line.trim_end().to_owned());
    }

    /// A register read, as the kext makes it.
    fn read(&mut self, offset: u32) -> u32 {
        let value = self.rig.device.mmio_read(offset.into());
        self.note(format!("read {} = {value:#x}", register_name(offset)));
        value
    }

    /// A register write, as the vCPU makes it (QEMU's write path, which offers the host a
    /// doorbell's command buffer on the vCPU's thread).
    fn write(&mut self, offset: u32, value: u32) {
        self.note(format!("write {} = {value:#x}", register_name(offset)));
        self.rig.device.mmio_write_taking(offset.into(), value);
    }

    /// Waits, [`PATIENCE_MS`] looks at most, for `done`, panicking with `what` where it never
    /// holds.
    fn wait_for(&self, what: &str, done: impl Fn(&FakeGuest) -> bool) {
        for _ in 0..PATIENCE_MS {
            if done(self) {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(done(self), "{what}");
    }

    /// Whether the host has taken everything on `ring`'s submission ring and its consumer
    /// sleeps, with no wake pending on any of the device's threads ([`Device::parked`]). A wake
    /// that came while a thread was awake (the guest's `STATUS` writes, a doorbell for what it
    /// already took) has it wake once more with nothing to take, clearing `consumer_idle` until
    /// it sleeps again: a header read, or a post's look at `consumer_idle` for its doorbell, in
    /// that window would make the trace depend on timing.
    fn submit_idle(&self, ring: &GuestRing) -> bool {
        let region = self.region();
        region.atomic_u64(ring.submit + 0x40).load(Ordering::SeqCst) == ring.produced
            && region.atomic_u32(ring.submit + 0x80).load(Ordering::SeqCst) == 1
            && self.rig.device.parked()
    }

    /// The wire-2 kext's start: the device checked, reset, the rings' counts taken as they
    /// stand, then the driver ready, with no feature written.
    fn start(&mut self) {
        self.start_taking(None);
    }

    /// The kext's start, which, given `wanted`, writes `DRIVER_FEATURES` after the reset and
    /// before the driver is ready: the bits of `wanted` the host offers, read back as the ones it
    /// took. What it took, 0 where nothing was written.
    fn start_taking(&mut self, wanted: Option<u64>) -> u64 {
        self.start_taking_ext(wanted, 0).0
    }

    /// [`Self::start_taking`], which also writes `DRIVER_FEATURES_EXT` with `wanted_ext`, where it
    /// is not 0, after `DRIVER_FEATURES`: what it took of each, the bits 64 to 95 read back.
    fn start_taking_ext(&mut self, wanted: Option<u64>, wanted_ext: u32) -> (u64, u32) {
        assert_eq!(self.read(RGFX_REG_MAGIC), RGFX_MAGIC);
        assert_eq!(self.read(RGFX_REG_VERSION), RGFX_VERSION);
        let size = (u64::from(self.read(RGFX_REG_REGION_SIZE_HI)) << 32)
            | u64::from(self.read(RGFX_REG_REGION_SIZE_LO));
        assert_eq!(size, REGION_SIZE);
        let offered = u64::from(self.read(RGFX_REG_FEATURES_LO))
            | (u64::from(self.read(RGFX_REG_FEATURES_HI)) << 32);
        self.write(RGFX_REG_STATUS, RGFX_STATUS_RESET);
        let taken = wanted.map_or(0, |wanted| self.write_driver_features(wanted & offered));
        let taken_ext = if wanted_ext == 0 {
            0
        } else {
            self.write(RGFX_REG_DRIVER_FEATURES_EXT, wanted_ext);
            self.read(RGFX_REG_DRIVER_FEATURES_EXT)
        };
        let region = self.rig.region();
        self.control.produced = region
            .atomic_u64(RGFX_CONTROL_SUBMIT_OFFSET)
            .load(Ordering::SeqCst);
        self.control.consumed = region
            .atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET + 0x40)
            .load(Ordering::SeqCst);
        self.write(RGFX_REG_STATUS, RGFX_STATUS_DRIVER_READY);
        self.read(RGFX_REG_STATUS);
        (taken, taken_ext)
    }

    /// Writes both halves of `DRIVER_FEATURES` with `features`, then reads them back: what the
    /// device answers.
    fn write_driver_features(&mut self, features: u64) -> u64 {
        self.write(RGFX_REG_DRIVER_FEATURES_LO, features as u32);
        self.write(RGFX_REG_DRIVER_FEATURES_HI, (features >> 32) as u32);
        self.driver_features()
    }

    /// `DRIVER_FEATURES` as the device reads it.
    fn driver_features(&mut self) -> u64 {
        u64::from(self.read(RGFX_REG_DRIVER_FEATURES_LO))
            | (u64::from(self.read(RGFX_REG_DRIVER_FEATURES_HI)) << 32)
    }

    /// The control ring armed, as the kext's service leaves it before its first command.
    fn arm_control(&mut self) {
        let control = std::mem::replace(&mut self.control, GuestRing::control());
        assert!(!self.arm_and_check(&control));
        self.control = control;
    }

    /// Publishes `messages` on `ring`'s submission ring with one producer store, each stamped
    /// with the ring's next seqno and its size, then rings the doorbell where the host's consumer
    /// sleeps (`consumer_idle` 1). Waits first for the host to take what came before and sleep,
    /// so the doorbell is rung. The messages' seqnos.
    fn post(&mut self, ring: &mut GuestRing, messages: Vec<Vec<u8>>) -> Vec<u64> {
        self.wait_for("the host never took the ring", |g| g.submit_idle(ring));
        let data = ring.submit_data;
        let mut seqnos = Vec::new();
        for mut message in messages {
            ring.seqno += 1;
            message[8..16].copy_from_slice(&ring.seqno.to_le_bytes());
            set_size_of(&mut message);
            let len = message.len() as u64;
            let left = data - ring.produced % data;
            assert!(
                len + if left < len { left } else { 0 } <= data,
                "the script fills the ring"
            );
            if left < len {
                let mut pad = [0u8; 8];
                pad[4..8].copy_from_slice(&(left as u32).to_le_bytes());
                self.region()
                    .write(ring.submit + 256 + ring.produced % data, &pad);
                ring.produced += left;
                self.note(format!("post {} PAD size={left}", ring.name));
            }
            self.region()
                .write(ring.submit + 256 + ring.produced % data, &message);
            ring.produced += len;
            self.note(format!(
                "post {} {} seqno={} size={len} {}",
                ring.name,
                type_name(u32::from_le_bytes(message[0..4].try_into().unwrap())),
                ring.seqno,
                body_words(&message)
            ));
            seqnos.push(ring.seqno);
        }
        self.region()
            .atomic_u64(ring.submit)
            .store(ring.produced, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        let idle = self
            .region()
            .atomic_u32(ring.submit + 0x80)
            .load(Ordering::SeqCst);
        if idle == 1 {
            self.write(RGFX_REG_DOORBELL, ring.ring_id);
        }
        seqnos
    }

    /// Sets `ring`'s completion ring's `armed`, fences, then reads its `producer`: whether a
    /// record came that the guest has not taken (the bundle's `armAndCheck`).
    fn arm_and_check(&mut self, ring: &GuestRing) -> bool {
        self.region()
            .atomic_u32(ring.complete + 0xc0)
            .store(1, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        let produced = self
            .region()
            .atomic_u64(ring.complete)
            .load(Ordering::SeqCst);
        let more = produced != ring.consumed;
        self.note(format!(
            "arm {} recheck {}",
            ring.name,
            if more { "more" } else { "empty" }
        ));
        more
    }

    /// Waits for the host to raise `ring`'s vector, and takes that interrupt: the oldest one
    /// raised, which must be `ring`'s.
    fn take_interrupt(&mut self, ring: &GuestRing) {
        let vector = {
            let mut vectors = self.raised.vectors.lock();
            for _ in 0..PATIENCE_MS {
                if !vectors.is_empty() {
                    break;
                }
                self.raised
                    .moved
                    .wait_for(&mut vectors, Duration::from_millis(1));
            }
            let vector = vectors.pop_front();
            assert!(vector.is_some(), "no interrupt for {}", ring.name);
            vector.unwrap_or_default()
        };
        self.note(format!("interrupt {vector}"));
        assert_eq!(vector, ring.vector, "the interrupt of another ring");
    }

    /// Takes `count` records from `ring`'s completion ring, waiting for each, storing the
    /// consumer count after each, passing over pads.
    fn take(&mut self, ring: &mut GuestRing, count: usize) -> Vec<Vec<u8>> {
        let data = ring.complete_data;
        let mut taken = Vec::new();
        while taken.len() < count {
            self.wait_for("the host never posted the answer", |g| {
                g.region().atomic_u64(ring.complete).load(Ordering::SeqCst) != ring.consumed
            });
            let at = ring.complete + 256 + ring.consumed % data;
            let head = self.region().read(at, 8).unwrap();
            let r#type = u32::from_le_bytes(head[0..4].try_into().unwrap());
            let size = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
            let bytes = self.region().read(at, size).unwrap();
            ring.consumed += size as u64;
            self.region()
                .atomic_u64(ring.complete + 0x40)
                .store(ring.consumed, Ordering::SeqCst);
            if r#type == RGFX_MSG_PAD {
                self.note(format!("take {} PAD size={size}", ring.name));
                continue;
            }
            let seqno = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            self.note(format!(
                "take {} {} seqno={seqno} size={size} {}",
                ring.name,
                type_name(r#type),
                body_words(&bytes)
            ));
            taken.push(bytes);
        }
        taken
    }

    /// What the bundle's completion thread and the kext's service do once woken: take the
    /// interrupt, take `count` records, then arm and look again until nothing more came.
    fn answers(&mut self, ring: &mut GuestRing, count: usize) -> Vec<Vec<u8>> {
        self.take_interrupt(ring);
        let mut taken = self.take(ring, count);
        while self.arm_and_check(ring) {
            taken.extend(self.take(ring, 1));
        }
        taken
    }

    /// A ring-0 command and its one answer.
    fn command(&mut self, message: Vec<u8>) -> Vec<u8> {
        let mut control = std::mem::replace(&mut self.control, GuestRing::control());
        self.post(&mut control, vec![message]);
        let mut answer = self.answers(&mut control, 1);
        self.control = control;
        answer.pop().unwrap()
    }

    /// A ring-0 command the host does not answer.
    fn command_unanswered(&mut self, message: Vec<u8>) {
        let mut control = std::mem::replace(&mut self.control, GuestRing::control());
        self.post(&mut control, vec![message]);
        self.control = control;
    }

    /// The headers of the four rings once the traffic settled: ring 0's submission ring and
    /// each of `live`'s taken and idle, and no interrupt the guest has not taken. Each header's
    /// nonzero 8-byte words, by offset.
    fn settle(&mut self, live: &[&GuestRing]) {
        self.wait_for("ring 0 never went idle", |g| g.submit_idle(&g.control));
        for ring in live {
            self.wait_for("a submission ring never went idle", |g| g.submit_idle(ring));
        }
        let unclaimed: Vec<u32> = self.raised.vectors.lock().drain(..).collect();
        if !unclaimed.is_empty() {
            self.note(format!("unclaimed interrupts {unclaimed:?}"));
        }
        for (name, at) in [
            ("ring0.submit", RGFX_CONTROL_SUBMIT_OFFSET),
            ("ring0.complete", RGFX_CONTROL_COMPLETE_OFFSET),
            ("queue.submit", QUEUE_SUBMIT),
            ("queue.complete", QUEUE_COMPLETE),
        ] {
            let header = self.region().read(at, 256).unwrap();
            let words: Vec<String> = header
                .chunks(8)
                .enumerate()
                .filter_map(|(i, w)| {
                    let word = u64::from_le_bytes(w.try_into().unwrap());
                    (word != 0).then(|| format!("+{:#04x}={word:#x}", i * 8))
                })
                .collect();
            self.note(format!("header {name} {}", words.join(" ")));
        }
    }

    /// Makes the tests' queue rings new (zeroed headers, as the bundle hands them over) and
    /// creates queue `obj_id` over them on ring 0; arms its completion ring, as the bundle's
    /// completion thread does when it takes the ring.
    fn create_queue(&mut self, obj_id: u64, name: &'static str) -> GuestRing {
        for at in [QUEUE_SUBMIT, QUEUE_COMPLETE] {
            self.region().write(at, &[0u8; 256]);
        }
        let answer = self.command(queue_create(obj_id));
        let complete = RgfxComplete::read_from_bytes(&answer).unwrap();
        assert_eq!(complete.status, RGFX_STATUS_OK);
        let queue = GuestRing::queue(name);
        assert!(!self.arm_and_check(&queue));
        queue
    }

    /// Creates queue `obj_id` over the tests' rings, new, with a `QUEUE_CREATE` that carries the
    /// flags tail with `flags`, as the kext sends it where its process asked for a flag. The
    /// status the host answers.
    fn create_queue_flagged(&mut self, obj_id: u64, flags: u32) -> u32 {
        self.create_queue_tailed(
            obj_id,
            RgfxQueueCreateFlags {
                flags,
                max_command_buffer_count: 0,
            },
        )
    }

    /// [`Self::create_queue_flagged`], with the whole `tail` as the kext sends it: its flags and
    /// the queue's count. The status the host answers.
    fn create_queue_tailed(&mut self, obj_id: u64, tail: RgfxQueueCreateFlags) -> u32 {
        for at in [QUEUE_SUBMIT, QUEUE_COMPLETE] {
            self.region().write(at, &[0u8; 256]);
        }
        let mut create = queue_create(obj_id);
        create.extend_from_slice(tail.as_bytes());
        let answer = self.command(create);
        RgfxComplete::read_from_bytes(&answer).unwrap().status
    }

    /// Grants the tests' queue rings' blocks to `context`, as the kext does before its first
    /// queue's create.
    fn grant_queue_rings(&mut self, context: u32) {
        let span = u64::from(RGFX_RING_HEADER_SIZE + QUEUE_RING_DATA);
        for ring in [QUEUE_SUBMIT, QUEUE_COMPLETE] {
            self.command_unanswered(block_message(RGFX_CMD_BLOCK_GRANT, context, ring, span));
        }
    }
}

/// A `COMMAND_BUFFER` of `cb_obj_id` on queue `queue`, with no ops.
fn empty_command_buffer(queue: u64, cb_obj_id: u64) -> Vec<u8> {
    RgfxCommandBuffer {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_COMMAND_BUFFER,
            size: RGFX_COMMAND_BUFFER_OPS_OFFSET,
            seqno: 0,
        },
        queue_obj_id: queue,
        cb_obj_id,
        op_bytes: 0,
    }
    .as_bytes()
    .to_vec()
}

/// The wire-2 guest's script: what today's kext and bundle do, with every feature register
/// left unwritten.
/// - start, then `GET_DISPLAYS` and a command of no known type;
/// - the rings' blocks granted to the queue's process (no answer), as the kext grants them before
///   its first queue's create;
/// - a queue, a buffer on it alone, then two in one post and one doorbell, which raise once;
/// - the queue's `OBJECT_DESTROY` (no answer), seen through by the next ring-0 answer;
/// - a second queue over the same rings, a buffer on it, then its context's `CONTEXT_CLOSE`;
/// - a reset.
fn wire2_script(guest: &mut FakeGuest) {
    const CONTEXT: u32 = 7;
    const QUEUE_A: u64 = ((CONTEXT as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const QUEUE_B: u64 = ((CONTEXT as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 2;

    guest.start();
    guest.settle(&[]);
    // The control ring is armed before its first command, as the kext's service leaves it.
    let control = std::mem::replace(&mut guest.control, GuestRing::control());
    assert!(!guest.arm_and_check(&control));
    guest.control = control;

    guest.command(get_displays());
    let unknown = guest.command(object_message(0x7777, 0));
    let unknown = RgfxComplete::read_from_bytes(&unknown).unwrap();
    assert_ne!(unknown.status, RGFX_STATUS_OK);
    guest.settle(&[]);

    let span = u64::from(RGFX_RING_HEADER_SIZE + QUEUE_RING_DATA);
    for ring in [QUEUE_SUBMIT, QUEUE_COMPLETE] {
        guest.command_unanswered(block_message(RGFX_CMD_BLOCK_GRANT, CONTEXT, ring, span));
    }
    let mut a = guest.create_queue(QUEUE_A, "queueA");
    guest.settle(&[&a]);
    guest.post(&mut a, vec![empty_command_buffer(QUEUE_A, 0x100)]);
    assert_eq!(guest.answers(&mut a, 1).len(), 1);
    guest.post(
        &mut a,
        vec![
            empty_command_buffer(QUEUE_A, 0x101),
            empty_command_buffer(QUEUE_A, 0x102),
        ],
    );
    assert_eq!(guest.answers(&mut a, 2).len(), 2);
    guest.settle(&[&a]);

    guest.command_unanswered(object_message(RGFX_CMD_OBJECT_DESTROY, QUEUE_A));
    guest.command(get_displays());
    assert_eq!(guest.rig.device.queue_count(), 0);
    guest.settle(&[]);

    let mut b = guest.create_queue(QUEUE_B, "queueB");
    guest.settle(&[&b]);
    guest.post(&mut b, vec![empty_command_buffer(QUEUE_B, 0x200)]);
    assert_eq!(guest.answers(&mut b, 1).len(), 1);
    guest.settle(&[&b]);
    let closed = guest.command(context_close(CONTEXT));
    assert_eq!(
        RgfxComplete::read_from_bytes(&closed).unwrap().status,
        RGFX_STATUS_OK
    );
    assert_eq!(guest.rig.device.queue_count(), 0);
    guest.settle(&[]);

    guest.write(RGFX_REG_STATUS, RGFX_STATUS_RESET);
    guest.read(RGFX_REG_STATUS);
}

/// The trace of `script` against a new device, as text: one line a step.
fn trace_of(script: fn(&mut FakeGuest)) -> String {
    let mut guest = FakeGuest::new();
    script(&mut guest);
    let mut text = guest.trace.join("\n");
    text.push('\n');
    text
}

/// `trace` against the recorded file `name` beside this one; with `RVG_PEER_RECORD=1`, writes
/// it there instead, under the crate's directory, which cargo and nextest give the test process:
/// read at run time, so the test is the same binary in every worktree (docs/development.md,
/// "Building through kache").
fn check_recorded(name: &str, recorded: &str, trace: &str) {
    if std::env::var_os("RVG_PEER_RECORD").is_some_and(|v| v == "1") {
        let crate_dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR is unset: run the tests with cargo or nextest");
        let path = std::path::Path::new(&crate_dir)
            .join("src/device/tests")
            .join(name);
        std::fs::write(&path, trace).unwrap();
        return;
    }
    if recorded == trace {
        return;
    }
    let first = recorded
        .lines()
        .zip(trace.lines())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| recorded.lines().count().min(trace.lines().count()));
    panic!(
        "the wire traffic differs from {name} at line {}:\n  recorded: {:?}\n  now:      {:?}\n\
         (RVG_PEER_RECORD=1 records it again from this build)",
        first + 1,
        recorded.lines().nth(first),
        trace.lines().nth(first),
    );
}

/// A wire-2 guest's traffic with the device is the recorded one: the registers it reads, what
/// the host answers, the interrupts, and the rings' headers where the traffic settled.
#[test]
fn peer_wire2_traffic_is_the_recorded_one() {
    check_recorded(
        "peer_wire2.trace",
        include_str!("peer_wire2.trace"),
        &trace_of(wire2_script),
    );
}

/// The script's traffic is the same from run to run: the trace holds nothing that depends on
/// timing.
#[test]
fn peer_wire2_traffic_is_the_same_each_run() {
    let first = trace_of(wire2_script);
    for _ in 0..4 {
        assert_eq!(trace_of(wire2_script), first);
    }
}

/// A wire-2 guest on a host that offers every feature the wire names, which never writes
/// `DRIVER_FEATURES`, gets the recorded wire-2 traffic: only the `FEATURES_LO` it reads differs.
#[test]
fn peer_wire2_traffic_is_the_same_on_a_host_offering_every_feature() {
    let mut guest = FakeGuest::offered(EVERY_FEATURE);
    wire2_script(&mut guest);
    let offered = format!("read FEATURES_LO = {:#x}", PEER_FEATURES);
    let every = format!("read FEATURES_LO = {:#x}", EVERY_FEATURE);
    let recorded: Vec<&str> = include_str!("peer_wire2.trace").lines().collect();
    let trace: Vec<String> = guest
        .trace
        .iter()
        .map(|line| {
            if *line == every {
                offered.clone()
            } else {
                line.clone()
            }
        })
        .collect();
    assert!(guest.trace.contains(&every));
    assert_eq!(trace, recorded);
}

/// Where the guest took `SUBMIT_ROOM`, a producer that set a submission ring's `producer_waiting`
/// gets a header-only `SUBMIT_ROOM` (seqno 0) on the ring's completion ring after the host's next
/// take of the ring, and the flag is cleared: on ring 0 ahead of the taken command's answer, and on
/// a queue's ring ahead of the taken buffer's completion. A guest that did not take the bit gets
/// none, and its flag is left as it set it.
#[test]
fn a_producer_waiting_for_room_gets_a_record_after_the_host_s_take() {
    const CONTEXT: u32 = 7;
    const QUEUE: u64 = ((CONTEXT as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let room = u64::from(RGFX_FEATURE_SUBMIT_ROOM);
    for taken in [true, false] {
        let mut guest = FakeGuest::offered(EVERY_FEATURE);
        let wanted = taken.then_some(room);
        assert_eq!(guest.start_taking(wanted), wanted.unwrap_or(0));
        guest.arm_control();
        guest.grant_queue_rings(CONTEXT);
        let mut queue = guest.create_queue(QUEUE, "queue");
        fn waiting(guest: &FakeGuest, ring: u64) -> &std::sync::atomic::AtomicU32 {
            guest.region().atomic_u32(ring + 0x10)
        }
        // Each record's type; a room record is its header alone, at seqno 0.
        let types = |records: &[Vec<u8>]| -> Vec<u32> {
            records
                .iter()
                .map(|r| {
                    let (h, _) = RgfxMsgHeader::read_from_prefix(r).unwrap();
                    if h.r#type == RGFX_EVT_SUBMIT_ROOM {
                        assert_eq!((h.size, h.seqno), (16, 0));
                    }
                    h.r#type
                })
                .collect()
        };
        let expected = |answer: u32| {
            if taken {
                vec![RGFX_EVT_SUBMIT_ROOM, answer]
            } else {
                vec![answer]
            }
        };

        waiting(&guest, RGFX_CONTROL_SUBMIT_OFFSET).store(1, Ordering::SeqCst);
        let mut control = std::mem::replace(&mut guest.control, GuestRing::control());
        guest.post(&mut control, vec![vblank(0)]);
        let records = guest.answers(&mut control, expected(RGFX_EVT_COMPLETE).len());
        guest.control = control;
        assert_eq!(
            types(&records),
            expected(RGFX_EVT_COMPLETE),
            "ring 0, taken {taken}"
        );
        assert_eq!(
            waiting(&guest, RGFX_CONTROL_SUBMIT_OFFSET).load(Ordering::SeqCst),
            u32::from(!taken)
        );

        waiting(&guest, QUEUE_SUBMIT).store(1, Ordering::SeqCst);
        guest.post(&mut queue, vec![empty_command_buffer(QUEUE, 100)]);
        let records = guest.answers(&mut queue, expected(RGFX_EVT_CB_COMPLETE).len());
        assert_eq!(
            types(&records),
            expected(RGFX_EVT_CB_COMPLETE),
            "a queue's, taken {taken}"
        );
        assert_eq!(
            waiting(&guest, QUEUE_SUBMIT).load(Ordering::SeqCst),
            u32::from(!taken)
        );
    }
}

/// A `DRIVER_FEATURES` write takes the bits written that the host offers and knows, each half on
/// its own, and a later write before the driver is ready replaces what an earlier one took.
#[test]
fn driver_features_take_what_is_written_offered_and_known() {
    // Bits 3, 5 and 31 of the new ones, bit 45 of the high half, bit 10 (reserved) and bit 54,
    // which the host does not know.
    let offered = PEER_FEATURES
        | u64::from(RGFX_FEATURE_QUIET_SCHEDULED | RGFX_FEATURE_QUEUE_BARRIER)
        | RGFX_FEATURE_UNCHANGING_PAGES
        | RGFX_FEATURE_READ_ONLY_PAGES
        | (1 << 10)
        | (1 << 54);
    let mut guest = FakeGuest::offered(offered);
    assert_eq!(guest.driver_features(), 0, "unwritten, it reads 0");
    guest.write(RGFX_REG_STATUS, RGFX_STATUS_RESET);
    assert_eq!(
        guest.write_driver_features(u64::MAX),
        PEER_FEATURES
            | u64::from(RGFX_FEATURE_QUIET_SCHEDULED | RGFX_FEATURE_QUEUE_BARRIER)
            | RGFX_FEATURE_UNCHANGING_PAGES
            | RGFX_FEATURE_READ_ONLY_PAGES
    );
    assert_eq!(
        guest.write_driver_features(u64::from(RGFX_FEATURE_CONSUMED_DOORBELL)),
        0,
        "a bit not offered is not taken, and the write replaces the last"
    );
    guest.write(RGFX_REG_DRIVER_FEATURES_LO, RGFX_FEATURE_QUEUE_BARRIER);
    guest.write(RGFX_REG_DRIVER_FEATURES_HI, 1 << 8);
    assert_eq!(
        guest.driver_features(),
        u64::from(RGFX_FEATURE_QUEUE_BARRIER)
    );
    // The kext's start writes the bits it wants of the offer and reads back the same.
    let wanted = u64::from(RGFX_FEATURE_QUIET_SCHEDULED | RGFX_FEATURE_CB_SUBMITTED);
    assert_eq!(guest.start_taking(Some(wanted)), wanted);
}

/// A snapshot holds the driver features its guest took, and a device whose host offers what the
/// saving host did loads it, whatever was taken: the offer holds everything a save of a device
/// made so can hold. A device whose host does not offer a bit the guest took (`QUEUE_BARRIER` of
/// the low word, `QUEUE_COUNT` of the extended one, as a host built before each) names it and
/// refuses the snapshot, as it was: its features untaken and the device not quiesced.
#[test]
fn a_snapshot_loads_only_where_the_device_offers_every_feature_its_guest_took() {
    let barrier = u64::from(RGFX_FEATURE_QUEUE_BARRIER);
    let count = RGFX_FEATURE_EXT_QUEUE_COUNT;
    let offered = EVERY_FEATURE | RGFX_FEATURE_UNCHANGING_PAGES;
    for (wanted, wanted_ext) in [(0, 0), (barrier, 0), (u64::MAX, 0), (u64::MAX, u32::MAX)] {
        let mut saver = FakeGuest::offered_ext(offered, count);
        let (taken, taken_ext) = saver.start_taking_ext(Some(wanted), wanted_ext);
        saver.rig.device.quiesce().unwrap();
        let snap = saver.rig.device.export_snapshot();
        let what = format!("taken {taken:#x}, extended {taken_ext:#x}");
        assert_eq!(
            (snap.driver_features, snap.driver_features_ext),
            (taken, taken_ext),
            "{what}"
        );

        let mut same = FakeGuest::offered_ext(offered, count);
        assert_eq!(same.rig.device.snapshot_unoffered(&snap), None, "{what}");
        assert_eq!(same.rig.device.import_snapshot(&snap), Ok(()), "{what}");
        assert_eq!(same.driver_features(), taken, "{what}");
        assert_eq!(same.read(RGFX_REG_DRIVER_FEATURES_EXT), taken_ext, "{what}");

        let older_hosts = [
            (offered & !barrier, count, (taken & barrier, 0)),
            (offered, 0, (0, taken_ext & count)),
        ];
        for (offered, offered_ext, unoffered) in older_hosts {
            let mut older = FakeGuest::offered_ext(offered, offered_ext);
            if unoffered == (0, 0) {
                assert_eq!(older.rig.device.import_snapshot(&snap), Ok(()), "{what}");
                continue;
            }
            let device = &older.rig.device;
            assert_eq!(device.snapshot_unoffered(&snap), Some(unoffered), "{what}");
            assert!(device.import_snapshot(&snap).is_err(), "{what}");
            assert!(!device.is_quiesced(), "{what}");
            assert_eq!(older.driver_features(), 0, "{what}");
            assert_eq!(older.read(RGFX_REG_DRIVER_FEATURES_EXT), 0, "{what}");
        }
    }
}

/// Once the driver is ready, `DRIVER_FEATURES` writes are ignored until a reset, which clears it:
/// the guest's `STATUS` 0 and the host's own.
#[test]
fn driver_features_are_fixed_while_ready_and_cleared_by_a_reset() {
    let mut guest = FakeGuest::offered(EVERY_FEATURE);
    let wanted = u64::from(RGFX_FEATURE_QUIET_SCHEDULED | RGFX_FEATURE_CB_PARTS);
    assert_eq!(guest.start_taking(Some(wanted)), wanted);
    assert_eq!(guest.write_driver_features(EVERY_FEATURE), wanted);
    assert_eq!(guest.write_driver_features(0), wanted);
    guest.write(RGFX_REG_STATUS, RGFX_STATUS_RESET);
    assert_eq!(guest.driver_features(), 0);

    assert_eq!(guest.start_taking(Some(wanted)), wanted);
    guest.rig.device.reset();
    assert_eq!(guest.driver_features(), 0);
}

/// A `QUEUE_CREATE` whose tail asks for a flag the host does not carry out for the features the
/// driver took is refused, making no rings, whether or not the driver took the flag's feature:
/// the host carries out no `CONSUMED_DOORBELL`, and `RGFX_QUEUE_QUIET_SCHEDULED` only where the
/// driver took `QUIET_SCHEDULED`, which then makes the queue. A tail of no flag makes the queue,
/// as a create without one.
#[test]
fn a_queue_flag_the_host_does_not_carry_out_refuses_the_create() {
    const CONTEXT: u32 = 7;
    const QUEUE: u64 = ((CONTEXT as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taken = u64::from(RGFX_FEATURE_QUIET_SCHEDULED | RGFX_FEATURE_CONSUMED_DOORBELL);
    for wanted in [None, Some(taken)] {
        let mut guest = FakeGuest::offered(EVERY_FEATURE);
        assert_eq!(guest.start_taking(wanted), wanted.unwrap_or(0));
        guest.arm_control();
        guest.grant_queue_rings(CONTEXT);
        for flags in [
            RGFX_QUEUE_CONSUMED_DOORBELL,
            RGFX_QUEUE_QUIET_SCHEDULED | RGFX_QUEUE_CONSUMED_DOORBELL,
            1 << 5,
        ] {
            assert_eq!(
                guest.create_queue_flagged(QUEUE, flags),
                RGFX_STATUS_INVALID_ARGUMENT,
                "flags {flags:#x} with {wanted:?} taken"
            );
            assert_eq!(guest.rig.device.queue_count(), 0);
        }
        let quiet = if wanted.is_some() {
            RGFX_STATUS_OK
        } else {
            RGFX_STATUS_INVALID_ARGUMENT
        };
        assert_eq!(
            guest.create_queue_flagged(QUEUE, RGFX_QUEUE_QUIET_SCHEDULED),
            quiet,
            "a quiet queue with {wanted:?} taken"
        );
        assert_eq!(guest.create_queue_flagged(QUEUE, 0), RGFX_STATUS_OK);
        assert_eq!(guest.rig.device.queue_count(), 1);
    }
}

/// The `QUEUE_CREATE` of the `n`th queue the host was handed, once it was: the service thread hands
/// it as it starts.
fn handed_create(guest: &FakeGuest, n: usize) -> Vec<u8> {
    guest.wait_for("the host was never handed the queue's create", |g| {
        g.creates.lock().len() > n
    });
    guest.creates.lock()[n].clone()
}

/// Where the driver took `UNSHARED_QUEUES`, a `QUEUE_CREATE` whose tail asks for
/// `RGFX_QUEUE_UNSHARED` makes the queue, and the host is handed the create with the flag in its
/// tail, as the guest sent it. A create with no flag, whether it has no tail or a tail of none, is
/// handed with no tail, as a wire-2 kext sends it.
#[test]
fn an_unshared_queue_is_handed_to_the_host_with_its_flag() {
    const CONTEXT: u32 = 7;
    const QUEUE: u64 = ((CONTEXT as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taken = u64::from(RGFX_FEATURE_UNSHARED_QUEUES);
    let mut guest = FakeGuest::offered(EVERY_FEATURE);
    assert_eq!(guest.start_taking(Some(taken)), taken);
    guest.arm_control();
    guest.grant_queue_rings(CONTEXT);

    assert_eq!(
        guest.create_queue_flagged(QUEUE, RGFX_QUEUE_UNSHARED),
        RGFX_STATUS_OK
    );
    assert_eq!(guest.rig.device.queue_count(), 1);
    let handed = handed_create(&guest, 0);
    let flags_at = RGFX_QUEUE_CREATE_FLAGS_OFFSET as usize;
    assert_eq!(handed.len(), flags_at + size_of::<RgfxQueueCreateFlags>());
    let (create, _) = RgfxQueueCreate::read_from_prefix(&handed).unwrap();
    assert_eq!(
        (create.obj_id, create.header.size),
        (QUEUE, handed.len() as u32)
    );
    let tail = RgfxQueueCreateFlags::read_from_bytes(&handed[flags_at..]).unwrap();
    assert_eq!(tail.flags, RGFX_QUEUE_UNSHARED);

    // Each re-open over the same rings ends the queue before it.
    assert_eq!(guest.create_queue_flagged(QUEUE + 1, 0), RGFX_STATUS_OK);
    let handed = handed_create(&guest, 1);
    assert_eq!(handed.len(), flags_at);
    assert_eq!(
        RgfxQueueCreate::read_from_prefix(&handed).unwrap().0.obj_id,
        QUEUE + 1
    );
    guest.create_queue(QUEUE + 2, "plain");
    assert_plain_create(&handed_create(&guest, 2), QUEUE + 2);
    assert_eq!(guest.rig.device.queue_count(), 1);
}

/// `RGFX_QUEUE_UNSHARED` where the driver did not take `UNSHARED_QUEUES` refuses the create, and
/// the host is handed nothing: a host that does not offer the feature (one built before it)
/// leaves it untaken whatever the driver writes, and a driver may also not write it.
#[test]
fn an_unshared_queue_the_driver_did_not_negotiate_is_refused() {
    const CONTEXT: u32 = 7;
    const QUEUE: u64 = ((CONTEXT as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let unshared = u64::from(RGFX_FEATURE_UNSHARED_QUEUES);
    for (offered, wanted) in [
        (EVERY_FEATURE & !unshared, Some(unshared)),
        (EVERY_FEATURE, None),
        (EVERY_FEATURE, Some(u64::from(RGFX_FEATURE_QUIET_SCHEDULED))),
    ] {
        let mut guest = FakeGuest::offered(offered);
        let taken = guest.start_taking(wanted);
        assert_eq!(
            taken & unshared,
            0,
            "{offered:#x} offered, {wanted:?} wanted"
        );
        guest.arm_control();
        guest.grant_queue_rings(CONTEXT);
        assert_eq!(
            guest.create_queue_flagged(QUEUE, RGFX_QUEUE_UNSHARED),
            RGFX_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(guest.rig.device.queue_count(), 0);
        // The next queue is made, and is the first the host is handed.
        guest.create_queue(QUEUE + 1, "plain");
        assert_plain_create(&handed_create(&guest, 0), QUEUE + 1);
        assert_eq!(guest.creates.lock().len(), 1);
    }
}

/// Where the driver took `QUEUE_COUNT`, a `QUEUE_CREATE` whose tail carries `RGFX_QUEUE_COUNT`
/// makes the queue, and the host is handed the create with the flag and the queue's
/// `maxCommandBufferCount` in its tail, as the guest sent them: 8 and 100, either side of the 64
/// a queue of no count holds, and the largest a tail carries, `u32::MAX`.
#[test]
fn a_queue_s_count_is_handed_to_the_host_in_its_create_s_tail() {
    const CONTEXT: u32 = 7;
    const QUEUE: u64 = ((CONTEXT as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let mut guest = FakeGuest::offered_ext(EVERY_FEATURE, RGFX_FEATURE_EXT_QUEUE_COUNT);
    let (_, taken_ext) = guest.start_taking_ext(Some(0), RGFX_FEATURE_EXT_QUEUE_COUNT);
    assert_eq!(taken_ext, RGFX_FEATURE_EXT_QUEUE_COUNT);
    guest.arm_control();
    guest.grant_queue_rings(CONTEXT);

    let flags_at = RGFX_QUEUE_CREATE_FLAGS_OFFSET as usize;
    for (n, count) in [8, 100, u32::MAX].into_iter().enumerate() {
        let tail = RgfxQueueCreateFlags {
            flags: RGFX_QUEUE_COUNT,
            max_command_buffer_count: count,
        };
        assert_eq!(
            guest.create_queue_tailed(QUEUE + n as u64, tail),
            RGFX_STATUS_OK,
            "a count of {count}"
        );
        let handed = handed_create(&guest, n);
        assert_eq!(handed.len(), flags_at + size_of::<RgfxQueueCreateFlags>());
        let handed_tail = RgfxQueueCreateFlags::read_from_bytes(&handed[flags_at..]).unwrap();
        assert_eq!(handed_tail, tail);
    }
    assert_eq!(guest.rig.device.queue_count(), 1);
}

/// `TEXTURE_CREATOR` is taken where the host offers it, and is not where it does not (a host
/// built before it), whatever the driver writes: a guest then sends neither of its records. So is
/// `MANAGED_TWO_COPIES`, without which a guest's creates ask for no texture of two copies, and so
/// is `MANAGED_PLACE`, without which the guest asks no texture's place and keeps to its creates.
#[test]
fn texture_creator_and_the_managed_textures_features_are_taken_only_where_offered() {
    for feature in [
        RGFX_FEATURE_EXT_TEXTURE_CREATOR,
        RGFX_FEATURE_EXT_MANAGED_TWO_COPIES,
        RGFX_FEATURE_EXT_MANAGED_PLACE,
    ] {
        for offered in [0, feature] {
            let mut guest = FakeGuest::offered_ext(EVERY_FEATURE, offered);
            let (_, taken_ext) = guest.start_taking_ext(Some(0), feature);
            assert_eq!(taken_ext, offered, "{offered:#x} offered of {feature:#x}");
        }
    }
}

/// `RGFX_QUEUE_COUNT` where the driver did not take `QUEUE_COUNT` refuses the create, as a host
/// that does not offer the feature (one built before it) leaves it untaken whatever the driver
/// writes; and so does a count of 0, a queue of no command buffer, where it took it. The host is
/// handed none of them.
#[test]
fn a_queue_count_of_0_or_one_the_driver_did_not_take_is_refused() {
    const CONTEXT: u32 = 7;
    const QUEUE: u64 = ((CONTEXT as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let feature = RGFX_FEATURE_EXT_QUEUE_COUNT;
    for (offered, wanted, carried) in [(0, feature, 64), (feature, 0, 64), (feature, feature, 0)] {
        let mut guest = FakeGuest::offered_ext(EVERY_FEATURE, offered);
        let (_, taken_ext) = guest.start_taking_ext(Some(0), wanted);
        assert_eq!(
            taken_ext,
            offered & wanted,
            "{offered:#x} offered, {wanted:#x} wanted"
        );
        guest.arm_control();
        guest.grant_queue_rings(CONTEXT);
        let tail = RgfxQueueCreateFlags {
            flags: RGFX_QUEUE_COUNT,
            max_command_buffer_count: carried,
        };
        assert_eq!(
            guest.create_queue_tailed(QUEUE, tail),
            RGFX_STATUS_INVALID_ARGUMENT,
            "{offered:#x} offered, {wanted:#x} wanted, {carried} carried"
        );
        assert_eq!(guest.rig.device.queue_count(), 0);
        guest.create_queue(QUEUE + 1, "plain");
        assert_plain_create(&handed_create(&guest, 0), QUEUE + 1);
        assert_eq!(guest.creates.lock().len(), 1);
    }
}

/// `handed` is `queue_create(obj_id)` as the guest posted it, with no tail: its size its own, its
/// seqno the ring's.
fn assert_plain_create(handed: &[u8], obj_id: u64) {
    let sent = queue_create(obj_id);
    assert_eq!(handed.len(), sent.len());
    assert_eq!(&handed[4..8], &(sent.len() as u32).to_le_bytes());
    assert_eq!(&handed[16..], &sent[16..]);
}
