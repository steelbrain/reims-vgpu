//! One worker per VM with a connected clipboard client. Neither a guest command
//! nor a focus event waits for the other side. A new host copy invalidates a
//! guest transfer even if its final chunk was already posted to the UI.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Duration;

use reims_vgpu_graphics::clipboard::{Guest, Incoming, Link, Receiver, Stamp};
use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::os::OsClock;
use reims_vgpu_window::clipboard::{self, FORMATS, Item, Listener};

const TIMEOUT: Duration = Duration::from_secs(5);
const RETRY: Duration = Duration::from_millis(100);

enum Retry {
    Read,
    Send,
    Publish(Arc<Item>),
}

enum Event {
    Focus(u64, u64),
    Changed(u64),
    Observed(Stamp, u64),
    Policy,
    Reset,
    Guest(Guest, Link),
    Read(Stamp, clipboard::ReadResult),
    Published(Stamp, Option<u64>),
    Stop,
}

struct Gate {
    // Low bit is the setting. An off/on cycle cancels work even before the
    // worker receives the policy notifications.
    policy: AtomicU64,
    // Low bit indicates focus. A round trip through another window must
    // invalidate an old read even if both notifications are still queued.
    focus: AtomicU64,
    revision: AtomicU64,
    queued: AtomicUsize,
    controls: AtomicUsize,
    link: Mutex<Option<Link>>,
}

pub(super) struct Sync {
    gate: Arc<Gate>,
    worker: OnceLock<Option<mpsc::Sender<Event>>>,
}

impl Sync {
    pub(super) fn new(enabled: bool) -> Arc<Self> {
        Arc::new(Self {
            gate: Arc::new(Gate {
                policy: AtomicU64::new(u64::from(enabled)),
                focus: AtomicU64::new(0),
                revision: AtomicU64::new(0),
                queued: AtomicUsize::new(0),
                controls: AtomicUsize::new(0),
                link: Mutex::default(),
            }),
            worker: OnceLock::new(),
        })
    }

    fn notify(&self, event: Event) {
        if let Some(Some(tx)) = self.worker.get() {
            let _ = tx.send(event);
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.gate.policy.load(Ordering::Acquire) & 1 != 0
    }

    pub(super) fn enable(&self, enabled: bool) {
        if self
            .gate
            .policy
            .try_update(Ordering::AcqRel, Ordering::Acquire, |p| {
                (p & 1 != u64::from(enabled)).then(|| p.wrapping_add(1))
            })
            .is_ok()
        {
            if !enabled {
                self.revoke();
            }
            self.notify(Event::Policy);
        }
    }

    pub(super) fn reset(&self) {
        self.gate.link.lock().take();
        self.gate.revision.fetch_add(1, Ordering::AcqRel);
        self.notify(Event::Reset);
    }

    fn revoke(&self) {
        let link = self.gate.link.lock().clone();
        if let Some(link) = link {
            link.revoke();
        }
    }

    pub(super) fn guest(&self, incoming: Incoming<'_>) -> bool {
        let command = incoming.command();
        if matches!(command, Guest::Closed) && self.worker.get().is_none_or(Option::is_none) {
            // A restored guest may owe CLOSED before the first READY.
            return incoming.accept().is_some();
        }
        if matches!(command, Guest::Push { .. }) && !self.enabled() {
            return false;
        }
        if !matches!(command, Guest::Ready) && self.worker.get().is_none() {
            return false;
        }
        let worker = self.worker.get_or_init(|| {
            let (tx, rx) = mpsc::channel();
            let worker = Worker::new(self.gate.clone(), tx.clone());
            // This thread processes clipboard bytes only. It never calls a GPU driver.
            #[expect(
                clippy::disallowed_types,
                reason = "clipboard processing calls no GPU driver"
            )]
            std::thread::Builder::new()
                .name("reims-vgpu.clipboard".into())
                .spawn(move || worker.run(rx))
                .map_err(|error| log::warn!("clipboard worker unavailable: {error}"))
                .ok()?;
            Some(tx)
        });
        let Some(tx) = worker else { return false };
        let slots = self.gate.slots(command);
        if slots.fetch_add(1, Ordering::AcqRel) >= 8 {
            slots.fetch_sub(1, Ordering::AcqRel);
            return false;
        }
        let Some((command, link)) = incoming.accept() else {
            slots.fetch_sub(1, Ordering::AcqRel);
            return false;
        };
        match command {
            Guest::Ready => *self.gate.link.lock() = Some(link.clone()),
            Guest::Closed => *self.gate.link.lock() = None,
            _ => {}
        }
        if tx.send(Event::Guest(command, link)).is_err() {
            slots.fetch_sub(1, Ordering::AcqRel);
            return false;
        }
        true
    }
}

impl Gate {
    fn slots(&self, command: &Guest) -> &AtomicUsize {
        if matches!(command, Guest::Push { .. }) {
            &self.queued
        } else {
            &self.controls
        }
    }
}

impl Drop for Sync {
    fn drop(&mut self) {
        self.gate.policy.fetch_and(!1, Ordering::Release);
        self.notify(Event::Stop);
    }
}

impl Listener for Sync {
    fn focus(&self, focused: bool, generation: u64) {
        let Ok(before) = self
            .gate
            .focus
            .try_update(Ordering::AcqRel, Ordering::Acquire, |f| {
                (f & 1 != u64::from(focused)).then(|| f.wrapping_add(1))
            })
        else {
            return;
        };
        if !focused {
            self.revoke();
        }
        self.notify(Event::Focus(before.wrapping_add(1), generation));
    }

    fn changed(&self, generation: u64) {
        if self.enabled() && self.gate.focus.load(Ordering::Acquire) & 1 != 0 {
            self.notify(Event::Changed(generation));
        }
    }
}

fn encode(item: &Item) -> Vec<u8> {
    let mut bytes = (item.parts().len() as u32).to_le_bytes().to_vec();
    for (format, part) in item.parts() {
        bytes.extend_from_slice(&(*format as u32).to_le_bytes());
        bytes.extend_from_slice(&(part.len() as u32).to_le_bytes());
        bytes.extend_from_slice(part);
    }
    bytes
}

fn decode(mut bytes: &[u8]) -> Option<Item> {
    fn word(input: &mut &[u8]) -> Option<u32> {
        let (word, rest) = input.split_first_chunk::<4>()?;
        *input = rest;
        Some(u32::from_le_bytes(*word))
    }
    let mut item = Item::default();
    for _ in 0..word(&mut bytes)? {
        let id = word(&mut bytes)?;
        let format = FORMATS.into_iter().find(|f| *f as u32 == id)?;
        let len = word(&mut bytes)? as usize;
        let (part, rest) = bytes.split_at_checked(len)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).ok()?;
        data.extend_from_slice(part);
        if !item.add(format, data) {
            return None;
        }
        bytes = rest;
    }
    bytes.is_empty().then_some(item)
}

struct Sending {
    bytes: Vec<u8>,
    end: u32,
}

#[derive(Default)]
struct State {
    focused: bool,
    active: bool,
    stamp: Stamp,
    generation: Option<u64>,
    synced: Option<u64>,
    sending: Option<Sending>,
    receiving: Receiver,
    deadline: Option<MonoTime>,
    last_push: u64,
    publishing: bool,
    // Focus can sample our native write before its callback reaches the worker.
    confirm_generation: Option<u64>,
    // A single complete replacement may wait for a native write in flight.
    next: Option<Item>,
    observe_after_publish: bool,
    reading: bool,
    retry: Option<(MonoTime, Retry)>,
    read_retries: u8,
    publishing_item: Option<Arc<Item>>,
}

impl State {
    fn cancel(&mut self) {
        self.retry = None;
        self.read_retries = 0;
        self.publishing_item = None;
        self.sending = None;
        self.receiving = Receiver::default();
        self.deadline = None;
        self.publishing = false;
        self.confirm_generation = None;
        self.next = None;
        self.observe_after_publish = false;
        self.reading = false;
    }

    fn start(&mut self, active: bool) {
        self.cancel();
        self.active = active;
        self.stamp.session += 1;
        self.last_push = 0;
        self.generation = None;
    }

    fn change(&mut self, generation: u64) -> bool {
        if !self.active || self.generation == Some(generation) {
            return false;
        }
        self.cancel();
        self.generation = Some(generation);
        self.reading = self.synced != Some(generation);
        if self.reading {
            self.stamp.set_epoch += 1;
        }
        self.reading
    }

    fn leave(&mut self, generation: u64, now: MonoTime) {
        self.active = false;
        // Only a final copy from this session may finish. A host change that
        // preceded focus loss wins even when its notification is still queued.
        let changed = self.generation != Some(generation);
        if (changed && !self.publishing) || self.sending.is_some() || self.reading {
            self.start(false);
        } else {
            self.confirm_generation = changed.then_some(generation);
            self.deadline
                .get_or_insert_with(|| now.saturating_add(TIMEOUT));
        }
    }

    // Reuse only a still-live final-copy window. A focus bounce is not progress.
    fn resume(&mut self, generation: u64, now: MonoTime) -> bool {
        if self.active || self.generation.is_none() || self.deadline.is_none_or(|d| d <= now) {
            return false;
        }
        if self.generation != Some(generation) {
            if !self.publishing {
                return false;
            }
            self.confirm_generation = Some(generation);
        }
        self.active = true;
        if !self.publishing && !self.receiving.pending() {
            self.deadline = None;
        }
        true
    }

    fn published(&mut self, generation: Option<u64>) {
        self.publishing = false;
        if let Some(expected) = self.confirm_generation.take()
            && generation != Some(expected)
        {
            // A different application made the copy sampled at focus loss.
            self.start(false);
            return;
        }
        if let Some(generation) = generation {
            self.synced = Some(generation);
            self.generation = Some(generation);
        }
    }

    fn accepts(&self, stamp: Stamp, transfer: u64) -> bool {
        self.generation.is_some()
            && self.stamp == stamp
            && transfer > self.last_push
            && !self.reading
            && self.sending.is_none()
    }

    fn receive(&mut self, command: Guest, transfer: u64, now: MonoTime) -> Option<Item> {
        let result = match self.receiving.push(command) {
            Ok(None) => None,
            Ok(Some(bytes)) => decode(&bytes),
            Err(_) => None,
        };
        if result.is_none() && !self.receiving.pending() {
            if self.active && !self.publishing {
                self.deadline = None;
            }
            return None;
        }
        // Never extend the final-copy allowance past its original deadline.
        if self.active {
            self.deadline = Some(now.saturating_add(TIMEOUT));
        }
        let item = result?;
        self.last_push = transfer;
        if self.publishing {
            self.next = Some(item);
            None
        } else {
            Some(item)
        }
    }
}

struct Worker {
    policy: u64,
    focus: u64,
    retry_active: Option<MonoTime>,
    gate: Arc<Gate>,
    tx: mpsc::Sender<Event>,
    link: Option<Link>,
    state: State,
}

impl Worker {
    fn new(gate: Arc<Gate>, tx: mpsc::Sender<Event>) -> Self {
        Self {
            focus: gate.focus.load(Ordering::Acquire),
            gate,
            policy: 0,
            retry_active: None,
            tx,
            link: None,
            state: State::default(),
        }
    }

    fn run(mut self, rx: mpsc::Receiver<Event>) {
        let clock = OsClock::new();
        loop {
            let now = clock.now_mono();
            // An idle final-copy window expires on the next incoming event.
            // Wake for a timeout only when there are actual resources to release.
            let deadline = self.state.deadline.filter(|_| {
                self.state.active || self.state.publishing || self.state.receiving.pending()
            });
            let mut wait = deadline
                .into_iter()
                .chain(self.retry_active)
                .chain(self.state.retry.as_ref().map(|(when, _)| *when))
                .min()
                .map(|d| d.saturating_duration_since(now));
            if cfg!(target_os = "macos") && self.state.active && self.retry_active.is_none() {
                let poll = Duration::from_millis(100);
                wait = Some(wait.map_or(poll, |d| d.min(poll)));
            }
            let event = match wait {
                Some(delay) => rx.recv_timeout(delay),
                None => rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected),
            };
            let now = clock.now_mono();
            let mut serviced = false;
            if self.state.deadline.is_some_and(|d| d <= now) {
                serviced = true;
                if self.state.active {
                    // Unresponsive clients must not make us keep reading the
                    // same native clipboard indefinitely. A fresh copy, focus
                    // gain or reconnect will try again.
                    let timed_out = self.state.sending.is_some() || self.state.reading;
                    let previous = self.state.generation;
                    self.restart();
                    if timed_out && self.state.active {
                        self.state.generation = previous;
                    }
                } else {
                    self.gate.revision.fetch_add(1, Ordering::AcqRel);
                    self.state.start(false);
                }
            }
            if self.retry_active.is_some_and(|d| d <= now) {
                serviced = true;
                self.announce();
            }
            if let Some((_, retry)) = self.state.retry.take_if(|(when, _)| *when <= now) {
                serviced = true;
                match retry {
                    Retry::Read if self.can_send() => self.read(),
                    Retry::Send => self.send_chunk(now),
                    Retry::Publish(item) if self.permitted() => self.publish(item, false),
                    _ => {}
                }
            }
            match event {
                Ok(Event::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => return,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if !serviced && self.state.active && self.retry_active.is_none() {
                        self.observe();
                    }
                }
                Ok(event) => self.handle(event, now),
            }
        }
    }

    fn observe(&self) {
        let tx = self.tx.clone();
        let stamp = self.state.stamp;
        clipboard::observe(move |generation| {
            let _ = tx.send(Event::Observed(stamp, generation));
        });
    }

    fn read(&self) {
        let Some(generation) = self.state.generation else {
            return;
        };
        let stamp = self.state.stamp;
        let tx = self.tx.clone();
        clipboard::read(generation, move |item| {
            let _ = tx.send(Event::Read(stamp, item));
        });
    }

    fn permitted(&self) -> bool {
        self.policy & 1 != 0 && self.gate.policy.load(Ordering::Acquire) == self.policy
    }

    // The focus notification can be behind a read or an ACK already queued.
    // Only guest-to-host copies have a grace period after loss of focus.
    fn can_send(&self) -> bool {
        self.state.active
            && self.focus & 1 != 0
            && self.gate.focus.load(Ordering::Acquire) == self.focus
            && self.permitted()
    }

    fn restart(&mut self) {
        self.gate.revision.fetch_add(1, Ordering::AcqRel);
        self.policy = self.gate.policy.load(Ordering::Acquire);
        let connected = self.link.as_ref().is_some_and(Link::live);
        self.state
            .start(self.state.focused && self.permitted() && connected);
        self.announce();
    }

    fn announce(&mut self) {
        self.retry_active = None;
        let Some(link) = &self.link else { return };
        if !link.active(self.state.stamp, self.state.active) {
            // The completion ring can be full. A lost ACTIVE(false) would leave
            // the guest polling, a lost ACTIVE(true) would strand a new client.
            if link.live() {
                self.retry_active = Some(
                    OsClock::new()
                        .now_mono()
                        .saturating_add(Duration::from_millis(100)),
                );
            } else {
                self.state.start(false);
            }
        } else if self.state.active {
            self.observe();
        }
    }

    fn handle(&mut self, event: Event, now: MonoTime) {
        match event {
            Event::Policy if self.policy != self.gate.policy.load(Ordering::Acquire) => {
                self.restart()
            }
            Event::Reset => {
                self.link = None;
                self.state.synced = None;
                self.restart();
            }
            Event::Focus(focus, generation) => {
                let focused = focus & 1 != 0;
                self.focus = focus;
                if self.state.focused == focused {
                    return;
                }
                self.state.focused = focused;
                if focused
                    && self.permitted()
                    && self.link.as_ref().is_some_and(Link::live)
                    && self.state.resume(generation, now)
                {
                    self.announce();
                    return;
                }
                if !focused && self.state.active {
                    let old = self.state.stamp;
                    self.state.leave(generation, now);
                    if self.state.stamp != old {
                        self.gate.revision.fetch_add(1, Ordering::AcqRel);
                    }
                    self.announce();
                } else {
                    self.restart();
                }
            }
            Event::Observed(stamp, _) if stamp != self.state.stamp => {}
            Event::Changed(generation) | Event::Observed(_, generation) => {
                if self.state.publishing {
                    // A notification may beat the result of our own write.
                    self.state.observe_after_publish = true;
                } else if self.retry_active.is_none()
                    && self.can_send()
                    && self.state.change(generation)
                {
                    self.gate.revision.fetch_add(1, Ordering::AcqRel);
                    // Linux selection I/O enforces its own idle timer and a
                    // 30-second ceiling. Start the ACK timer only at SET.
                    let wait = if cfg!(target_os = "linux") {
                        Duration::from_secs(31)
                    } else {
                        TIMEOUT
                    };
                    self.state.deadline = Some(now.saturating_add(wait));
                    self.read();
                }
            }
            Event::Read(stamp, item) if stamp == self.state.stamp && self.state.reading => {
                if !self.can_send() {
                    return;
                }
                if item.is_err() && self.state.read_retries < 3 {
                    self.state.read_retries += 1;
                    self.state.retry = Some((now.saturating_add(RETRY), Retry::Read));
                    return;
                }
                self.state.reading = false;
                if let Ok(Some(item)) = item {
                    self.state.deadline = Some(now.saturating_add(TIMEOUT));
                    self.state.sending = Some(Sending {
                        bytes: encode(&item),
                        end: 0,
                    });
                    self.send_chunk(now);
                } else {
                    self.state.deadline = None;
                    self.announce();
                }
            }
            Event::Published(stamp, generation)
                if stamp == self.state.stamp && self.state.publishing =>
            {
                let saved = self.state.publishing_item.take();
                if generation.is_none()
                    && self.state.confirm_generation.is_none()
                    && self.state.next.is_none()
                    && self.permitted()
                    && let Some(item) = saved
                {
                    self.state.retry = Some((now.saturating_add(RETRY), Retry::Publish(item)));
                    return;
                }
                self.state.published(generation);
                if self.state.stamp != stamp && self.state.focused {
                    self.restart();
                    return;
                }
                if let Some(item) = self.state.next.take() {
                    self.publish(Arc::new(item), true);
                } else if self.state.active {
                    if !self.state.receiving.pending() {
                        self.state.deadline = None;
                    }
                    if std::mem::take(&mut self.state.observe_after_publish) || generation.is_none()
                    {
                        self.observe();
                    }
                }
            }
            Event::Guest(command, link) => {
                self.gate.slots(&command).fetch_sub(1, Ordering::AcqRel);
                if !link.live() {
                    return;
                }
                match command {
                    Guest::Ready | Guest::Closed => {
                        self.link = matches!(command, Guest::Ready).then_some(link);
                        self.focus = self.gate.focus.load(Ordering::Acquire);
                        self.state.focused = self.focus & 1 != 0;
                        self.state.synced = None;
                        self.restart();
                    }
                    Guest::Ack {
                        stamp,
                        transfer,
                        end,
                    } => {
                        if self.state.stamp != stamp
                            || stamp.set_epoch != transfer
                            || !self.permitted()
                        {
                            return;
                        }
                        let Some(pending) = &self.state.sending else {
                            return;
                        };
                        if pending.end != end || end == 0 {
                            return;
                        }
                        if end as usize == pending.bytes.len() {
                            self.state.synced = self.state.generation;
                            self.state.sending = None;
                            self.state.deadline = None;
                        } else {
                            self.state.deadline = Some(now.saturating_add(TIMEOUT));
                            self.send_chunk(now);
                        }
                    }
                    Guest::Push {
                        stamp, transfer, ..
                    } => {
                        if !self.state.accepts(stamp, transfer) || !self.permitted() {
                            return;
                        }
                        if let Some(item) = self.state.receive(command, transfer, now) {
                            self.publish(Arc::new(item), true);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn publish(&mut self, item: Arc<Item>, first: bool) {
        let Some(expected) = self.state.generation else {
            return;
        };
        let Some(link) = self.link.clone() else {
            return;
        };
        self.state.publishing = true;
        self.state.publishing_item = first.then(|| item.clone());
        let stamp = self.state.stamp;
        let tx = self.tx.clone();
        let gate = self.gate.clone();
        let policy = self.policy;
        let revision = gate.revision.load(Ordering::Acquire);
        let deadline = self.state.deadline;
        clipboard::publish(
            expected,
            item,
            move || {
                link.live()
                    && gate.policy.load(Ordering::Acquire) == policy
                    && gate.revision.load(Ordering::Acquire) == revision
                    && deadline.is_some_and(|d| OsClock::new().now_mono() < d)
            },
            move |result| {
                let _ = tx.send(Event::Published(stamp, result));
            },
        );
    }

    fn send_chunk(&mut self, now: MonoTime) {
        // Encoding a large item can outlast the focus or policy it was read under.
        if !self.can_send() {
            return;
        }
        if let (Some(link), Some(pending)) = (&self.link, &self.state.sending) {
            let stamp = self.state.stamp;
            if let Some(end) =
                link.set_if(stamp, stamp.set_epoch, pending.end, &pending.bytes, || {
                    self.can_send()
                })
            {
                if let Some(pending) = &mut self.state.sending {
                    pending.end = end;
                }
            } else if self.can_send() && link.live() {
                self.state.retry = Some((now.saturating_add(RETRY), Retry::Send));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reims_vgpu_window::clipboard::Format;

    #[test]
    fn complete_items_only() {
        let mut item = Item::default();
        assert!(item.add(Format::Text, "é\n".as_bytes().to_vec()));
        assert!(item.add(Format::Html, b"<p>hi</p>".to_vec()));
        let bytes = encode(&item);
        for end in 0..bytes.len() {
            assert!(decode(&bytes[..end]).is_none());
        }
        assert_eq!(encode(&decode(&bytes).unwrap()), bytes);
        assert!(decode(&[0; 4]).unwrap().parts().is_empty());
    }

    #[test]
    fn host_copy_supersedes_guest_and_final_push() {
        let mut state = State::default();
        state.start(true);
        assert!(state.change(12));
        let old = state.stamp;
        assert!(!state.accepts(old, 1));
        state.reading = false;
        assert!(state.accepts(old, 1));
        assert!(state.change(13));
        state.reading = false;
        assert!(!state.accepts(old, 1));
        state.leave(14, MonoTime::from_nanos(0));
        assert!(!state.accepts(state.stamp, 1));
    }

    #[test]
    fn same_generation_after_refocus_does_not_echo() {
        let mut state = State::default();
        state.start(true);
        state.synced = Some(17);
        let active = state.stamp;
        assert!(!state.change(17));
        state.leave(17, MonoTime::from_nanos(0));
        assert!(state.accepts(active, 1));
        state.start(false);
        assert!(!state.accepts(active, 1));
    }

    #[test]
    fn final_copy_can_follow_an_earlier_publication() {
        let mut state = State::default();
        state.start(true);
        state.synced = Some(42);
        assert!(!state.change(42));
        let stamp = state.stamp;
        let push = |transfer, value| {
            let mut item = Item::default();
            assert!(item.add(Format::Text, vec![value]));
            let bytes = encode(&item);
            Guest::Push {
                stamp,
                transfer,
                offset: 0,
                total: bytes.len() as u32,
                bytes,
            }
        };
        let now = MonoTime::from_nanos(1);
        assert!(state.receive(push(1, b'a'), 1, now).is_some());
        state.publishing = true;
        state.leave(42, now);
        for id in [2, 3] {
            assert!(state.accepts(stamp, id));
            assert!(
                state
                    .receive(push(id, b'a' + id as u8), id, MonoTime::from_nanos(2))
                    .is_none()
            );
            assert!(!state.accepts(stamp, id));
        }
        assert_eq!(state.deadline, Some(now.saturating_add(TIMEOUT)));
        assert_eq!(state.next.as_ref().unwrap().parts()[0].1, b"d");
        state.start(true);
        assert!(state.next.is_none());
        assert!(!state.accepts(stamp, 4));
    }

    #[test]
    fn focus_loss_can_precede_the_native_write_callback() {
        for result in [Some(43), Some(44), None] {
            let mut state = State::default();
            state.start(true);
            state.synced = Some(42);
            assert!(!state.change(42));
            state.publishing = true;
            let stamp = state.stamp;
            state.leave(43, MonoTime::from_nanos(1));
            state.next = Some(Item::default());
            state.published(result);
            let ours = result == Some(43);
            assert_eq!(state.next.is_some(), ours);
            assert_eq!(state.accepts(stamp, 2), ours);
            assert_eq!(state.generation, ours.then_some(43));
        }
    }

    #[test]
    fn a_queued_read_cannot_pass_a_focus_loss() {
        let sync = Sync::new(true);
        sync.focus(true, 7);
        let (tx, _) = mpsc::channel();
        let mut worker = Worker::new(sync.gate.clone(), tx);
        worker.restart();
        worker.state.focused = true;
        worker.state.start(true);
        assert!(worker.state.change(7));
        let stamp = worker.state.stamp;
        // The UI has already relinquished focus, but its notification is
        // behind the read completion in the worker's queue.
        sync.focus(false, 7);
        let now = MonoTime::from_nanos(0);
        worker.handle(Event::Read(stamp, Ok(Some(Item::default()))), now);
        assert!(worker.state.sending.is_none());
        sync.focus(true, 7);
        assert!(!worker.can_send());
        worker.handle(Event::Focus(2, 7), now);
        assert!(!worker.state.accepts(stamp, 1));
    }

    #[test]
    fn policy_cycle_and_reset_cancel_old_callbacks() {
        let sync = Sync::new(true);
        sync.focus(true, 1);
        let (tx, _) = mpsc::channel();
        let mut worker = Worker::new(sync.gate.clone(), tx);
        worker.restart();
        worker.state.start(true);
        assert!(worker.state.change(1));
        let old = worker.state.stamp;
        sync.enable(false);
        sync.enable(true);
        assert!(!worker.permitted());
        let now = MonoTime::from_nanos(0);
        worker.handle(Event::Read(old, Ok(Some(Item::default()))), now);
        assert!(worker.state.sending.is_none());
        worker.handle(Event::Policy, now);
        assert!(worker.permitted());
        assert_ne!(worker.state.stamp, old);
        worker.handle(Event::Reset, now);
        worker.handle(Event::Published(old, Some(2)), now);
        worker.handle(Event::Observed(old, 3), now);
        assert_eq!(worker.state.synced, None);
        assert_eq!(worker.state.generation, None);
        assert!(!worker.state.active);
    }

    #[test]
    fn focus_bounces_preserve_chunks_without_extending_the_deadline() {
        let mut state = State::default();
        state.start(true);
        state.synced = Some(42);
        assert!(!state.change(42));
        let stamp = state.stamp;
        let push = |offset| Guest::Push {
            stamp,
            transfer: 1,
            offset,
            total: 4,
            bytes: vec![0; 2],
        };
        let now = MonoTime::from_nanos(1);
        assert!(state.receive(push(0), 1, now).is_none());
        let expires = now.saturating_add(TIMEOUT);
        for n in 1..5 {
            let at = now.saturating_add(Duration::from_secs(n));
            state.leave(42, at);
            assert!(state.resume(42, at));
            assert_eq!(state.deadline, Some(expires));
            assert_eq!(state.stamp, stamp);
        }
        state.leave(42, now);
        assert!(!state.resume(43, now));
        assert!(!state.resume(42, expires));
        assert!(state.resume(42, now));
        assert!(state.receive(push(2), 1, now).is_some());
        state.start(true);
        assert!(!state.accepts(stamp, 2));
    }

    #[test]
    fn failed_receive_clears_idle_deadline_and_idle_refocus_stops_grace() {
        let mut state = State::default();
        state.start(true);
        state.synced = Some(1);
        assert!(!state.change(1));
        let now = MonoTime::from_nanos(0);
        state.leave(1, now);
        assert!(state.resume(1, now));
        assert_eq!(state.deadline, None);
        for offset in [0, 3] {
            let chunk = Guest::Push {
                stamp: state.stamp,
                transfer: 1,
                offset,
                total: 4,
                bytes: vec![0],
            };
            assert!(state.receive(chunk, 1, now).is_none());
            assert_eq!(state.deadline.is_some(), offset == 0);
        }
    }

    #[test]
    fn transient_reads_retry_but_policy_cycles_cancel_the_retry() {
        let sync = Sync::new(true);
        sync.focus(true, 17);
        let (tx, _) = mpsc::channel();
        let mut worker = Worker::new(sync.gate.clone(), tx);
        worker.restart();
        worker.state.start(true);
        assert!(worker.state.change(17));
        let stamp = worker.state.stamp;
        let now = MonoTime::from_nanos(1);
        worker.handle(Event::Read(stamp, Err(clipboard::Busy)), now);
        assert!(matches!(worker.state.retry, Some((_, Retry::Read))));
        assert!(worker.state.reading);
        sync.enable(false);
        sync.enable(true);
        worker.handle(Event::Policy, now);
        assert!(worker.state.retry.is_none());
        assert!(!worker.state.reading);
    }

    #[test]
    fn only_one_publication_retry_and_no_retry_after_a_conflicting_copy() {
        for conflict in [true, false] {
            let sync = Sync::new(true);
            let (tx, _) = mpsc::channel();
            let mut worker = Worker::new(sync.gate.clone(), tx);
            worker.restart();
            worker.state.start(true);
            worker.state.generation = Some(3);
            worker.state.publishing = true;
            worker.state.publishing_item = Some(Arc::new(Item::default()));
            let stamp = worker.state.stamp;
            let now = MonoTime::from_nanos(1);
            worker.state.leave(if conflict { 4 } else { 3 }, now);
            worker.handle(Event::Published(stamp, None), now);
            assert_eq!(worker.state.retry.is_some(), !conflict);
            assert!(worker.state.publishing_item.is_none());
            if !conflict {
                worker.state.retry.take();
                worker.handle(Event::Published(stamp, None), now);
                assert!(worker.state.retry.is_none());
            }
        }
    }

    #[test]
    fn leave_during_set_cancels_both_directions() {
        let mut state = State::default();
        state.start(true);
        assert!(state.change(8));
        state.reading = false;
        state.sending = Some(Sending {
            bytes: vec![0; 4],
            end: 4,
        });
        let old = state.stamp;
        state.leave(8, MonoTime::from_nanos(0));
        assert!(!state.accepts(old, 1));
        assert!(state.sending.is_none());
        assert_ne!(state.stamp.session, old.session);
        assert!(!state.change(9));
    }
}
