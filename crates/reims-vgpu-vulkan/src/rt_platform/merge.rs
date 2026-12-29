//! One import in place of many: the dma-bufs of the host's pages the device holds imported
//! ([`super::buffer`], "Dma-bufs of the pages") merged into few.
//!
//! amdgpu takes each live import in every submission it is asked for, whichever the command buffer
//! uses (**measured** on a Radeon 780M: 0.58 to 0.70 us an import a submission; an OpenGL game made
//! its no-copy buffers of 150 of them, 0.38 ms of each of its frames). A buffer's address, its
//! block and its pages are the guest's, but not the import they are bound from: so the device makes
//! one dma-buf of the pages of several, each at a multiple of rt's granule in it
//! ([`crate::os`]'s `dma_buf_of_members`), imports that once, and moves the blocks onto it (rt's
//! `move_blocks`). Every address, length and byte stays; rt frees the import a block came with as
//! it moved. A block's release runs when the block goes, as before, and the merged import's once
//! none of its blocks is left on it.
//!
//! - **Which.** Those bound behind a sparse buffer, of one dma-buf, that lived [`SETTLED`]: most of
//!   an app's short-lived ones never move. Once [`FEW`] of them have an import apart they are
//!   merged ([`choose`]), and with them the blocks of each merged import that holds no more than
//!   the new one would by then, so that the merged ones stay few, as each that is not full holds
//!   more blocks than were merged after it. One dma-buf takes [`MOST_BYTES`] and as many runs of
//!   file pages as udmabuf's limit says.
//! - **When.** Vulkan orders a sparse bind against no submission in flight, and the driver changes
//!   the page tables at the call, so rt moves blocks only while nothing it was given to run is
//!   incomplete. The device asks in the completed handler of a command buffer ([`Merges::due`]),
//!   which finds that so where it was the last, and moves [`AT_ONCE`] at most, as a commit
//!   meanwhile waits for the call; it goes on at the next such one. The dma-buf is made and
//!   imported ahead, on a thread of its own ([`Merges::prepare`]), which nothing waits for.
//! - **What goes on holding pages.** A merged import pins the pages of its blocks gone until its
//!   last goes. They are the guest's memory, which its VM keeps all the same. The blocks of one of
//!   which half the bytes or half the runs are such go with the next ones merged.
//! - **Refusals.** A block that rt says it cannot move keeps the import it has for good, and one
//!   that went meanwhile is passed over. One a texture lies over in place moves, but the import it
//!   came with lives until the texture goes. Where no dma-buf is made, rt takes none, or it moves
//!   none on the device, nothing changed, and the next try is [`AGAIN`] later, or none.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::core::long_waits;
use crate::core::sync::{Condvar, Mutex, MutexGuard};
use {
    super::{RtDevice, RtObj},
    crate::core::platform::Handle as _,
    metal2vulkan_runtime as rt,
};

/// How long a block has had its import before it is merged, in nanoseconds.
const SETTLED: u64 = 1_000_000_000;

/// How long after a merge that was not made the next is tried, in nanoseconds.
const AGAIN: u64 = 10_000_000_000;

/// The blocks merged at once, at least.
const FEW: usize = 8;

/// The blocks moved in one call, at most: with nothing in flight, one took 12 us and four 42 us at
/// the median, and 49 and 334 us at the most (**measured**, Radeon 780M).
const AT_ONCE: usize = 4;

/// The bytes of a merged import, at most: udmabuf's limit on Linux 7.2.
const MOST_BYTES: u64 = 64 << 20;

/// The runs of file pages of a merged import, at most: udmabuf's limit as it ships.
const MOST_RUNS: u64 = 1024;

/// What a call that moves blocks answers.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Moved<B> {
    /// Each is on the import now.
    All,
    /// A submission has not completed: none moved.
    InFlight,
    /// This one is not moved now or later, as it cannot be or is gone: none moved.
    Fixed(B),
    /// The device moves none.
    Never,
}

/// The device's half: rt's imports of one dma-buf of several blocks' pages, and its moves.
pub(super) trait Mover {
    /// A block's number.
    type Block: Copy + Ord + std::fmt::Debug;
    /// The import of a dma-buf, which lives while this or a block on it does.
    type Onto: Send;

    /// A dma-buf of several blocks' pages.
    type DmaBuf;

    /// What `pages`, a first byte and a length, take of a merged import; `None` where no dma-buf
    /// is made of them.
    fn shape(&self, pages: (u64, u64)) -> Option<Shape>;
    /// One dma-buf of the pages of `members`, each a first byte and a length, in their order, each
    /// padded as [`Mover::shape`] says; `None` where the host makes none. It calls nothing of rt's.
    fn dma_buf(&self, members: &[(u64, u64)]) -> Option<Self::DmaBuf>;
    /// rt's import of `dma_buf`, `None` where it refuses it.
    fn import(&self, dma_buf: Self::DmaBuf) -> Option<Self::Onto>;
    /// Moves each of `blocks` onto `onto`, at its offset there: all or none.
    fn move_blocks(&self, onto: &Self::Onto, blocks: &[(Self::Block, u64)]) -> Moved<Self::Block>;
}

/// What a block takes of a merged import.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Shape {
    /// Its bytes, padded to a multiple of the granule.
    padded: u64,
    /// Its runs of file pages, its pad's among them.
    runs: u64,
}

impl std::ops::AddAssign for Shape {
    fn add_assign(&mut self, other: Shape) {
        self.padded += other.padded;
        self.runs += other.runs;
    }
}

/// A block whose import may be merged.
#[derive(Clone, Copy, Debug)]
struct Member {
    /// Its pages, a first byte and a length, mapped until it goes.
    pages: (u64, u64),
    /// When it was made, on the device's clock.
    made: u64,
    /// What it takes, once that was asked.
    shape: Option<Shape>,
    /// The merged import it lies on, `None` for one of its own.
    on: Option<u64>,
    /// It keeps the import it has.
    fixed: bool,
}

/// The blocks and the merged imports of a device.
struct State<B, O> {
    /// The blocks, by their numbers.
    members: BTreeMap<B, Member>,
    /// What each merged import was made of, by its number: those a block lies on.
    merged: BTreeMap<u64, Shape>,
    /// The number of the last merged import.
    last: u64,
    /// The one blocks are being moved onto.
    moving: Option<Moving<B, O>>,
    /// Those whose pages are being read, which stay mapped until they were ([`Merges::reads`]).
    reading: BTreeSet<B>,
}

/// A merged import and the blocks still to be moved onto it, each with its offset there.
struct Moving<B, O> {
    onto: O,
    number: u64,
    left: Vec<(B, u64)>,
}

/// The merges of a device ([the module's docs](self)). Its clones are the same.
pub(super) struct Merges<B, O> {
    state: Arc<Mutex<State<B, O>>>,
    /// The pages of [`State::reading`] were read.
    read: Arc<Condvar>,
    /// When there is something to do next, on the device's clock: 0 for now, `u64::MAX` for never.
    due: Arc<AtomicU64>,
    /// A thread is doing it.
    busy: Arc<AtomicBool>,
    /// The device moves no block: nothing is merged.
    never: Arc<AtomicBool>,
}

impl<B, O> Clone for Merges<B, O> {
    fn clone(&self) -> Self {
        Merges {
            state: Arc::clone(&self.state),
            read: Arc::clone(&self.read),
            due: Arc::clone(&self.due),
            busy: Arc::clone(&self.busy),
            never: Arc::clone(&self.never),
        }
    }
}

impl<B: Ord, O> Default for Merges<B, O> {
    fn default() -> Self {
        let state = State {
            members: BTreeMap::new(),
            merged: BTreeMap::new(),
            last: 0,
            moving: None,
            reading: BTreeSet::new(),
        };
        Merges {
            state: Arc::new(Mutex::new(state)),
            read: Arc::default(),
            due: Arc::new(AtomicU64::new(u64::MAX)),
            busy: Arc::default(),
            never: Arc::default(),
        }
    }
}

/// What the one who asked is to do ([`Merges::due`]).
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Due {
    /// Nothing.
    Nothing,
    /// [`Merges::prepare`], on a thread nothing waits for.
    Prepare,
}

/// The numbers of the blocks to put on one import, in their order, of `members` at `now`, `merged`
/// being what each merged import was made of: those with an import apart and those of a merged one
/// half gone, [`FEW`] of them or more, then those of each merged one that holds no more blocks than
/// are chosen by then, the one of the fewest first. None where that leaves no fewer imports.
fn choose<B: Copy + Ord>(
    members: &BTreeMap<B, Member>,
    merged: &BTreeMap<u64, Shape>,
    now: u64,
) -> Vec<B> {
    let movable = |member: &&Member| !member.fixed && member.shape.is_some();
    let mut on: BTreeMap<u64, (Shape, Vec<B>, bool)> = BTreeMap::new();
    let mut apart = Vec::new();
    for (&block, member) in members {
        let Some(number) = member.on else {
            if movable(&member) && now.saturating_sub(member.made) >= SETTLED {
                apart.push(block);
            }
            continue;
        };
        let (live, blocks, whole) = on.entry(number).or_insert((Shape::default(), vec![], true));
        *live += member.shape.unwrap_or_default();
        *whole &= movable(&member);
        blocks.push(block);
    }
    let half_gone = |number: &u64, live: &Shape| {
        merged
            .get(number)
            .is_some_and(|made| live.padded * 2 <= made.padded || live.runs * 2 <= made.runs)
    };
    let mut groups: Vec<(bool, Vec<B>)> = (on.into_iter())
        .filter(|(_, (_, _, whole))| *whole)
        .map(|(number, (live, blocks, _))| (half_gone(&number, &live), blocks))
        .collect();
    groups.sort_by_key(|(half_gone, blocks)| (!half_gone, blocks.len()));

    let mut held = Shape::default();
    let mut chosen: Vec<B> = Vec::new();
    // Takes all of `blocks`, or none where they do not fit.
    let mut take = |blocks: &[B], chosen: &mut Vec<B>| {
        let mut with = held;
        for block in blocks {
            with += members[block].shape.unwrap_or_default();
        }
        let fits = with.padded <= MOST_BYTES && with.runs <= MOST_RUNS;
        if fits {
            held = with;
            chosen.extend(blocks);
        }
        fits
    };
    let mut fewer = 0;
    for &block in &apart {
        fewer += usize::from(take(&[block], &mut chosen));
    }
    for (_, blocks) in groups.iter().filter(|(half_gone, _)| *half_gone) {
        fewer += usize::from(take(blocks, &mut chosen));
    }
    if chosen.len() < FEW || fewer < 2 {
        return Vec::new();
    }
    for (_, blocks) in groups.iter().filter(|(half_gone, _)| !half_gone) {
        if blocks.len() <= chosen.len() {
            take(blocks, &mut chosen);
        }
    }
    chosen
}

impl<B: Copy + Ord + std::fmt::Debug, O: Send> Merges<B, O> {
    /// The block `block` over `pages`, a first byte and a length, whose import may be merged, was
    /// made at `now`; [`Self::gone`] is to be called before they are unmapped.
    pub(super) fn made(&self, block: B, pages: (u64, u64), now: u64) {
        if self.never.load(Ordering::Relaxed) {
            return;
        }
        let member = Member {
            pages,
            made: now,
            shape: None,
            on: None,
            fixed: false,
        };
        let waited = long_waits::begin();
        let mut state = self.state.lock();
        waited.end("import-made");
        state.members.insert(block, member);
        drop(state);
        self.due
            .fetch_min(now.saturating_add(SETTLED), Ordering::Relaxed);
    }

    /// The block `block` is gone, its pages mapped until this returns: no dma-buf is made of them
    /// from here on. One that is being made of them is waited for.
    pub(super) fn gone(&self, block: B) {
        let waited = long_waits::begin();
        let mut state = self.state.lock();
        while state.reading.contains(&block) {
            self.read.wait(&mut state);
        }
        waited.end("import-gone");
        let on = state.members.remove(&block).and_then(|member| member.on);
        if let Some(number) = on
            && !state.members.values().any(|member| member.on == on)
        {
            state.merged.remove(&number);
        }
    }

    /// How many live blocks lie on a merged import, and on how many of them.
    #[cfg(test)]
    pub(super) fn on_merged(&self) -> (usize, usize) {
        let state = self.state.lock();
        let on = state.members.values().filter_map(|member| member.on);
        (on.count(), state.merged.len())
    }

    /// Every live block has lived [`SETTLED`]: the next merge takes all of them that fit, where one
    /// made as some had and some had not leaves up to [`FEW`] less one apart.
    #[cfg(test)]
    pub(super) fn all_settled(&self) {
        let mut state = self.state.lock();
        for member in state.members.values_mut() {
            member.made = 0;
        }
        self.due.fetch_min(0, Ordering::Relaxed);
    }

    /// Whether anything is to be done, now or later: a command buffer committed while nothing is
    /// need not ask as it completes.
    pub(super) fn idle(&self) -> bool {
        self.due.load(Ordering::Relaxed) == u64::MAX
    }

    /// Does what is due at `now`, asked as a command buffer completed: moves a few blocks where
    /// some are to be. Little where nothing is.
    pub(super) fn due<M>(&self, mover: &M, now: u64) -> Due
    where
        M: Mover<Block = B, Onto = O>,
    {
        if now < self.due.load(Ordering::Relaxed) || self.busy.swap(true, Ordering::Acquire) {
            return Due::Nothing;
        }
        // What is due from here on is said by a block made, and as this is done.
        self.due.store(u64::MAX, Ordering::Relaxed);
        let Some(mut moving) = self.state.lock().moving.take() else {
            // Whoever prepares it leaves the next.
            return Due::Prepare;
        };
        let at = moving.left.len().saturating_sub(AT_ONCE);
        let moved = mover.move_blocks(&moving.onto, &moving.left[at..]);
        let mut state = self.state.lock();
        let next = match moved {
            Moved::All => {
                for (block, _) in moving.left.drain(at..) {
                    if let Some(member) = state.members.get_mut(&block) {
                        member.on = Some(moving.number);
                    }
                }
                0
            }
            Moved::InFlight => 0,
            Moved::Fixed(block) => {
                moving.left.retain(|&(left, _)| left != block);
                if let Some(member) = state.members.get_mut(&block) {
                    member.fixed = true;
                }
                0
            }
            Moved::Never => {
                moving.left.clear();
                state.members.clear();
                self.never.store(true, Ordering::Relaxed);
                u64::MAX
            }
        };
        let over = moving.left.is_empty();
        let onto = match over {
            true => {
                let State {
                    members, merged, ..
                } = &mut *state;
                merged.retain(|number, _| members.values().any(|m| m.on == Some(*number)));
                Some(moving.onto)
            }
            false => {
                state.moving = Some(moving);
                None
            }
        };
        drop(state);
        // Its last block may be gone, so rt may free it here, with no lock of the device's held.
        drop(onto);
        let next = match over && next == 0 {
            true => now.saturating_add(SETTLED),
            false => next,
        };
        self.leave(next);
        Due::Nothing
    }

    /// Makes the next merged import at `now`, where enough blocks have one apart, for
    /// [`Self::due`], which asked for it, to move them onto.
    pub(super) fn prepare<M>(&self, mover: &M, now: u64)
    where
        M: Mover<Block = B, Onto = O>,
    {
        let mut state = self.state.lock();
        let fresh: BTreeMap<B, (u64, u64)> = (state.members.iter())
            .filter(|(_, m)| m.shape.is_none() && now.saturating_sub(m.made) >= SETTLED)
            .map(|(&block, member)| (block, member.pages))
            .collect();
        let shapes: Vec<_> = self.reads(&mut state, fresh.keys().copied().collect(), || {
            fresh.values().map(|&pages| mover.shape(pages)).collect()
        });
        for (block, shape) in fresh.keys().zip(shapes) {
            if let Some(member) = state.members.get_mut(block) {
                member.fixed |= shape.is_none();
                member.shape = shape;
            }
        }
        let chosen = choose(&state.members, &state.merged, now);
        if chosen.is_empty() {
            let apart = (state.members.values()).filter(|m| m.on.is_none() && !m.fixed);
            // Those made since are looked at as they have settled; the others once more are made.
            let next = (apart.map(|m| m.made.saturating_add(SETTLED)))
                .filter(|&at| at > now)
                .min();
            drop(state);
            self.leave(next.unwrap_or(u64::MAX));
            return;
        }
        let mut shape = Shape::default();
        let mut left = Vec::with_capacity(chosen.len());
        let mut pages = Vec::with_capacity(chosen.len());
        for &block in &chosen {
            let member = &state.members[&block];
            left.push((block, shape.padded));
            pages.push(member.pages);
            shape += member.shape.unwrap_or_default();
        }
        let chosen = chosen.into_iter().collect();
        let dma_buf = self.reads(&mut state, chosen, || mover.dma_buf(&pages));
        drop(state);
        let Some(onto) = dma_buf.and_then(|dma_buf| mover.import(dma_buf)) else {
            self.leave(now.saturating_add(AGAIN));
            return;
        };
        let mut state = self.state.lock();
        state.last += 1;
        let number = state.last;
        state.merged.insert(number, shape);
        state.moving = Some(Moving { onto, number, left });
        drop(state);
        self.leave(0);
    }

    /// What `read` answers, which reads the pages of `blocks`, with the state let go of for it: they
    /// stay mapped, as [`Self::gone`] waits for one of them, and no other block does. The kernel
    /// takes up to 9 ms to make a dma-buf of 64 MiB (`crate::os::linux::dma_buf`), more than a
    /// frame of the guest's, in which it makes buffers and lets go of them.
    fn reads<T>(
        &self,
        state: &mut MutexGuard<'_, State<B, O>>,
        blocks: BTreeSet<B>,
        read: impl FnOnce() -> T,
    ) -> T {
        state.reading = blocks;
        let answer = MutexGuard::unlocked(state, read);
        state.reading.clear();
        self.read.notify_all();
        answer
    }

    /// The work of [`Self::due`] is done, the next to be at `next`, or before for a block made
    /// since.
    fn leave(&self, next: u64) {
        self.due.fetch_min(next, Ordering::Relaxed);
        self.busy.store(false, Ordering::Release);
    }
}

/// The merged imports made, and the most live at once.
const MERGED: crate::answer::MadeCodes = crate::answer::MadeCodes {
    made: "rt-imports-merged",
    live_most: "rt-imports-merged-live-most",
    addressed: false,
};

/// rt's half of the merges of `device`, whose dma-bufs are bound in granules of `granule`.
struct RtMover<'a> {
    device: &'a rt::Device,
    granule: u64,
}

impl Mover for RtMover<'_> {
    type Block = rt::BlockId;
    type Onto = rt::Block;
    type DmaBuf = (std::os::fd::OwnedFd, u64);

    fn shape(&self, (first, length): (u64, u64)) -> Option<Shape> {
        let padded = length.checked_next_multiple_of(self.granule)?;
        let runs = crate::os::runs_behind(first, length)? + u64::from(padded != length);
        Some(Shape { padded, runs })
    }

    fn dma_buf(&self, members: &[(u64, u64)]) -> Option<Self::DmaBuf> {
        let made = crate::os::dma_buf_of_members(members, self.granule);
        made.inspect_err(|refusal| {
            log::debug!(target: super::TARGET, "no dma-buf of several imports' pages: {refusal:?}");
        })
        .ok()
    }

    fn import(&self, (fd, length): Self::DmaBuf) -> Option<rt::Block> {
        let release = Box::new(|| crate::answer::count_gone(MERGED));
        match (self.device).import_dma_buf((fd, length), length, Some(release)) {
            Ok((block, _)) => {
                crate::answer::count_made(MERGED);
                Some(block)
            }
            Err(error) => {
                log::debug!(target: super::TARGET, "no import of several imports' pages: {error}");
                None
            }
        }
    }

    fn move_blocks(&self, onto: &rt::Block, blocks: &[(rt::BlockId, u64)]) -> Moved<rt::BlockId> {
        moved(self.device.move_blocks(onto, blocks))
    }
}

/// What rt's `answer` to a move says. After a bind the driver failed, each of the blocks lies on
/// the import it had or on the one it was to move to, over the same pages, and rt holds both for
/// it: no byte is lost, and none is moved on the device again.
fn moved(answer: Result<(), rt::Error>) -> Moved<rt::BlockId> {
    use rt::{BlockMoveRefused as Refused, Error, Refusal};
    let error = match answer {
        Ok(()) => return Moved::All,
        Err(error) => error,
    };
    match error {
        Error::Refused(Refusal::BlockMove { block, cause }) => match cause {
            Refused::InFlight => return Moved::InFlight,
            Refused::Gone => return Moved::Fixed(block),
            Refused::Onto => {}
            Refused::NotSparse
            | Refused::Repeated
            | Refused::Offset { .. }
            | Refused::Range { .. }
            | Refused::MemoryType => {
                log::debug!(target: super::TARGET, "an import stays by itself: {error}");
                return Moved::Fixed(block);
            }
        },
        // The device is going.
        Error::Quiesced => return Moved::Never,
        _ => {}
    }
    log::warn!(target: super::TARGET, "no more imports are merged into one: {error}");
    Moved::Never
}

/// A command buffer of `device`'s completed: the merges do what is due ([`Merges::due`]).
pub(super) fn completed(device: &RtObj<RtDevice>) {
    use crate::core::platform::os::{Clock as _, Threads as _};
    let Some(granule) = device.rt().dma_buf_replay_granule() else {
        return;
    };
    let now = || crate::os::OsClock::new().now_mono().as_nanos();
    let merges = device.known_blocks().merges();
    let mover = RtMover {
        device: device.rt(),
        granule,
    };
    if merges.due(&mover, now()) == Due::Prepare {
        let (merges, device) = (merges.clone(), device.clone_ref());
        let prepare = Box::new(move || {
            // The dma-buf's import, and the drop of what may be the device's last handle, call the
            // driver.
            let Some(_step) = crate::exit_gate::step() else {
                crate::exit_gate::stay()
            };
            let (merges, device) = (merges, device);
            let mover = RtMover {
                device: device.rt(),
                granule,
            };
            merges.prepare(&mover, now());
        });
        crate::os::OsThreads::new().spawn("reims-vgpu.rt-merge", 256 << 10, prepare);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    /// A device whose blocks are numbers, each of one granule and as many runs as its pages'
    /// length says, that keeps where each lies.
    #[derive(Default)]
    struct Fake {
        /// The next imports' numbers.
        imports: Cell<u32>,
        /// The import each block was moved onto, and its offset there.
        lies: RefCell<BTreeMap<u32, (u32, u64)>>,
        /// The most blocks of a call.
        most: Cell<usize>,
        /// What the next calls answer, before all move.
        answers: RefCell<Vec<Moved<u32>>>,
        /// The members of the dma-bufs made.
        made: RefCell<Vec<Vec<(u64, u64)>>>,
        /// The host makes no dma-buf.
        none: Cell<bool>,
    }

    impl Mover for Fake {
        type Block = u32;
        type Onto = u32;
        type DmaBuf = ();

        fn shape(&self, (_, runs): (u64, u64)) -> Option<Shape> {
            let padded = GRANULE;
            (runs > 0).then_some(Shape { padded, runs })
        }

        fn dma_buf(&self, members: &[(u64, u64)]) -> Option<()> {
            self.made.borrow_mut().push(members.to_vec());
            (!self.none.get()).then_some(())
        }

        fn import(&self, (): ()) -> Option<u32> {
            self.imports.set(self.imports.get() + 1);
            Some(self.imports.get())
        }

        fn move_blocks(&self, &onto: &u32, blocks: &[(u32, u64)]) -> Moved<u32> {
            if let Some(answer) = self.answers.borrow_mut().pop() {
                return answer;
            }
            self.most.set(self.most.get().max(blocks.len()));
            for &(block, at) in blocks {
                self.lies.borrow_mut().insert(block, (onto, at));
            }
            Moved::All
        }
    }

    const GRANULE: u64 = 0x1_0000;

    /// Completes command buffers at `now` until nothing is due there: how many.
    fn settle(merges: &Merges<u32, u32>, fake: &Fake, now: u64) -> u32 {
        let mut completed = 0;
        while merges.due.load(Ordering::Relaxed) <= now {
            if merges.due(fake, now) == Due::Prepare {
                merges.prepare(fake, now);
            }
            completed += 1;
            assert!(completed < 1000, "it ends");
        }
        completed
    }

    /// Blocks `blocks`, each of one run, made at `now`.
    fn made(merges: &Merges<u32, u32>, blocks: std::ops::Range<u32>, now: u64) {
        for block in blocks {
            merges.made(block, (u64::from(block) << 20, 1), now);
        }
    }

    /// The imports `fake` holds the blocks `merges` knows on, each with how many.
    fn held(merges: &Merges<u32, u32>, fake: &Fake) -> Vec<usize> {
        let mut on: BTreeMap<u32, usize> = BTreeMap::new();
        for block in merges.state.lock().members.keys() {
            if let Some((onto, _)) = fake.lies.borrow().get(block) {
                *on.entry(*onto).or_default() += 1;
            }
        }
        on.into_values().collect()
    }

    /// Settled blocks move onto one import, a few at a time, each at its place there; those not
    /// settled and too few do not
    #[test]
    fn settled_blocks_move_onto_one_import_a_few_at_a_time() {
        let (merges, fake) = (Merges::default(), Fake::default());
        assert!(merges.idle());
        made(&merges, 0..7, 0);
        assert_eq!(settle(&merges, &fake, SETTLED - 1), 0);
        settle(&merges, &fake, SETTLED);
        assert!(fake.made.borrow().is_empty(), "too few");
        made(&merges, 7..10, SETTLED);
        settle(&merges, &fake, 2 * SETTLED - 1);
        assert!(fake.made.borrow().is_empty(), "three are not settled");
        settle(&merges, &fake, 2 * SETTLED);
        assert_eq!(held(&merges, &fake), [10]);
        assert_eq!(fake.most.get(), AT_ONCE);
        let made = fake.made.borrow();
        let [members] = &made[..] else {
            panic!("{made:?}");
        };
        for (block, &(onto, at)) in &*fake.lies.borrow() {
            let nth = usize::try_from(at / GRANULE).unwrap();
            assert_eq!((onto, members[nth].0), (1, u64::from(*block) << 20));
        }
        assert!(merges.state.lock().moving.is_none());
    }

    /// Where blocks are made a few at a time, the merged imports stay few
    #[test]
    fn merged_imports_stay_few() {
        let (merges, fake) = (Merges::default(), Fake::default());
        for round in 0..20 {
            made(
                &merges,
                round * 8..(round + 1) * 8,
                u64::from(round) * 3 * SETTLED,
            );
            settle(&merges, &fake, u64::from(round) * 3 * SETTLED + 2 * SETTLED);
            let held = held(&merges, &fake);
            assert_eq!(held.iter().sum::<usize>(), 8 * (round as usize + 1));
            assert!(held.len() <= 5, "{held:?}");
        }
        let moves = fake.made.borrow().iter().map(Vec::len).sum::<usize>();
        assert!(moves <= 160 * 5, "{moves} moves of 160 blocks");
    }

    /// A merged import takes no more runs than a dma-buf does, and one block of more stays apart
    #[test]
    fn a_merged_import_is_within_a_dma_buf_s_limits() {
        let (merges, fake) = (Merges::default(), Fake::default());
        for block in 0..30 {
            merges.made(block, (u64::from(block) << 20, 100), 0);
        }
        merges.made(30, (30 << 20, MOST_RUNS + 1), 0);
        for at in 1..5 {
            settle(&merges, &fake, at * SETTLED);
        }
        assert!(held(&merges, &fake).iter().all(|&blocks| blocks <= 10));
        assert_eq!(held(&merges, &fake), [10, 10, 10]);
    }

    /// While a submission is in flight nothing moves, and the next completion tries again; blocks
    /// that cannot move are left out, as is one gone, and the others move
    #[test]
    fn a_refused_move_is_tried_again_without_what_refused_it() {
        let (merges, fake) = (Merges::default(), Fake::default());
        made(&merges, 0..10, 0);
        *fake.answers.borrow_mut() = vec![Moved::Fixed(9), Moved::Fixed(7), Moved::InFlight];
        merges.gone(3);
        settle(&merges, &fake, SETTLED);
        let on: Vec<u32> = fake.lies.borrow().keys().copied().collect();
        assert_eq!(on, [0, 1, 2, 4, 5, 6, 8]);
        // The one that cannot move is not asked again, however many come.
        made(&merges, 20..40, 2 * SETTLED);
        settle(&merges, &fake, 4 * SETTLED);
        assert!(!fake.lies.borrow().contains_key(&7));
    }

    /// The blocks left of a merged import half gone go with the next ones
    #[test]
    fn a_merged_import_half_gone_is_let_go_of() {
        let (merges, fake) = (Merges::default(), Fake::default());
        made(&merges, 0..40, 0);
        settle(&merges, &fake, SETTLED);
        for block in 0..20 {
            merges.gone(block);
        }
        assert_eq!(held(&merges, &fake), [20]);
        made(&merges, 40..42, 2 * SETTLED);
        settle(&merges, &fake, 3 * SETTLED);
        assert_eq!(held(&merges, &fake), [22]);
        assert_eq!(merges.state.lock().merged.len(), 1);
    }

    /// A bind the driver fails ends the merges of the device, in the middle of one too: the blocks
    /// moved before stay where they are, the others are asked for no more, and each goes as it did
    #[test]
    fn a_bind_that_fails_ends_the_merges_for_good() {
        let failed = rt::Error::Vulkan {
            call: "vkQueueBindSparse",
            result: ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        };
        assert_eq!(moved(Err(failed)), Moved::Never);

        let (merges, fake) = (Merges::default(), Fake::default());
        made(&merges, 0..10, 0);
        assert_eq!(merges.due(&fake, SETTLED), Due::Prepare);
        merges.prepare(&fake, SETTLED);
        assert_eq!(merges.due(&fake, SETTLED), Due::Nothing);
        assert_eq!(fake.lies.borrow().len(), AT_ONCE);
        *fake.answers.borrow_mut() = vec![Moved::Never];
        assert_eq!(merges.due(&fake, SETTLED), Due::Nothing);
        assert!(merges.idle());
        assert!(
            merges.state.lock().moving.is_none(),
            "its import is let go of"
        );
        for block in 0..10 {
            merges.gone(block);
        }
        made(&merges, 10..30, 2 * SETTLED);
        assert_eq!(settle(&merges, &fake, 10 * SETTLED), 0);
        assert_eq!(fake.lies.borrow().len(), AT_ONCE);
        assert_eq!(fake.made.borrow().len(), 1);
    }

    /// While the pages of some blocks are read for a dma-buf, others are made and go without a wait;
    /// one of them goes once they were read, as they are unmapped then
    #[test]
    fn a_block_waits_to_go_only_while_its_own_pages_are_read() {
        use std::sync::mpsc::{Receiver, Sender, channel};
        use std::time::Duration;

        /// A device that says it reads the pages of a dma-buf and does so until it is told.
        struct Slow {
            reads: Sender<()>,
            told: Mutex<Receiver<()>>,
        }
        impl Mover for Slow {
            type Block = u32;
            type Onto = u32;
            type DmaBuf = ();

            fn shape(&self, _: (u64, u64)) -> Option<Shape> {
                let padded = GRANULE;
                Some(Shape { padded, runs: 1 })
            }

            fn dma_buf(&self, _: &[(u64, u64)]) -> Option<()> {
                let _ = self.reads.send(());
                self.told.lock().recv().ok()
            }

            fn import(&self, (): ()) -> Option<u32> {
                Some(1)
            }

            fn move_blocks(&self, _: &u32, _: &[(u32, u64)]) -> Moved<u32> {
                Moved::All
            }
        }

        let merges = Merges::default();
        made(&merges, 0..8, 0);
        made(&merges, 8..9, SETTLED);
        let ((reads, reading), (tell, told)) = (channel(), channel());
        let told = Mutex::new(told);
        let slow = Slow { reads, told };
        let (ended, ends) = channel();
        let long = Duration::from_secs(5);
        std::thread::scope(|scope| {
            scope.spawn(|| merges.prepare(&slow, SETTLED));
            reading.recv_timeout(long).expect("the pages are read");
            let others = ended.clone();
            scope.spawn(|| {
                let others = others;
                made(&merges, 9..10, SETTLED);
                merges.gone(8);
                let _ = others.send("others");
            });
            let first = ends.recv_timeout(long);
            scope.spawn(|| {
                merges.gone(3);
                let _ = ended.send("one of them");
            });
            let early = ends.recv_timeout(Duration::from_millis(100));
            // Told before anything is asserted, so a failure ends the threads too.
            tell.send(()).expect("it reads");
            assert_eq!(first, Ok("others"));
            assert!(early.is_err(), "{early:?} before its pages were read");
            assert_eq!(ends.recv_timeout(long), Ok("one of them"));
        });
        assert!(!merges.state.lock().members.contains_key(&3));
    }

    /// Where no dma-buf is made the next try comes later, and where the device moves nothing none
    /// does
    #[test]
    fn a_merge_not_made_changes_nothing() {
        let (merges, fake) = (Merges::default(), Fake::default());
        made(&merges, 0..8, 0);
        fake.none.set(true);
        settle(&merges, &fake, SETTLED);
        assert_eq!(merges.due.load(Ordering::Relaxed), SETTLED + AGAIN);
        fake.none.set(false);
        *fake.answers.borrow_mut() = vec![Moved::Never];
        settle(&merges, &fake, SETTLED + AGAIN);
        assert!(merges.idle());
        made(&merges, 8..20, SETTLED + AGAIN);
        assert!(merges.idle());
        assert!(fake.lies.borrow().is_empty());
    }
}
