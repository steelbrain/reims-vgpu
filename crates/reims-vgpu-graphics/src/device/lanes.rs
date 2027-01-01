//! Ring 0's lanes: what of ring 0 is carried out off the control thread, each context's messages
//! in their ring order on a thread of the context's own, so one context's slow message holds up
//! only that context's later messages (docs/graphics-kext/design.md, "Ring 0's lanes").
//!
//! **Lanes.** The control thread takes ring 0 in ring order, as before, and hands each
//! `SURFACE_PAGES` and `SURFACE_DOWNLOAD` to the lane of the block it names, each other
//! object-lifecycle message of a context's ([`backlog`](super::backlog)'s `Whose::Context`) to
//! the context's lane, and each `PRESENT_SURFACE`, with the `DISPLAY_COLOR`s that stage its
//! colour, to the lane of its display's presents: one display's present that waits, for a context
//! behind a pipeline's compile say, holds up that display's later presents and no other's. A lane
//! carries its jobs out one at a time, in the order they were handed, on one of ring 0's threads
//! (below). The control thread carries the rest out itself: the display commands, and a message no
//! lane is for, which the host refuses. It first offers the host a `SURFACE_DOWNLOAD` of a block
//! whose lane has nothing left to carry out, which the host carries out there where it need wait
//! for nothing (`Host::try_surface_download`): the download keeps its place behind the block's
//! earlier messages, all carried out, and no thread is woken for it. One the host leaves goes to
//! the block's lane.
//!
//! A small private block without unfinished predecessors may go straight to a waiting
//! surface worker from the control thread. The same edges and cached-block bookkeeping run
//! first. Until the handoff returns, ring 0 has not advanced its count and cannot hand out
//! another job. The host publishes its normal unsettled key before accepting the handoff.
//!
//! A block's lane keeps the messages that make and copy what the host holds of the block's pages
//! (its view and device cache) in ring order, whichever process posted them and for whichever
//! context, and holds them up behind no context's lane: a `SURFACE_PAGES` the kext posts for a
//! surface's maker from another process's CPU lock, or once the maker has closed, and the
//! `SURFACE_DOWNLOAD` or `BLOCK_RELEASE` it posts next without waiting for the answer, are
//! carried out in that order while the maker's lane is behind a slow message.
//!
//! **What waits for a lane.** A command buffer of context `c` waits for every message of `c`'s
//! published before its queue took it ([`Lanes::through`]), on `c`'s lane and on the blocks'
//! lanes, as it waited for the control thread before. A job waits only for jobs handed before it:
//! its own lane's, by the lane's order, and another lane's where its message reads what that
//! lane's messages change, by the edges it is handed with ([`Lanes::hand`]):
//! - a `PRESENT_SURFACE` of surface `id`, for each lane's `TEXTURE_FROM_IOSURFACE` of `id`'s
//!   plane 0, its destroys of a texture the host names `id` by, or one such made there, and its
//!   `CONTEXT_CLOSE` where its context holds one: the host shows the newest live texture over
//!   the surface's plane 0, or refuses the present where it holds none;
//! - a `BLOCK_RELEASE` of a block shared with other contexts, for the lanes of each context that
//!   held it: the host refuses the release while an object of any context lies in the block,
//!   and an earlier holder's destroys and `BLOCK_UNSHARE` are answered by no one. Where one of
//!   those lanes has a job, the release goes to the block's lane, behind its own context's
//!   messages before it, and its context's later messages wait for none of it, but its
//!   `CONTEXT_CLOSE` ([`State::lane_for`]): an earlier holder's lane may wait for a pipeline's
//!   compile, and the last holder of an app's surface is often WindowServer, whose every later
//!   message, and with it the display, would wait for that compile;
//! - a `BLOCK_GRANT` in the scanout's span, for the lane of each context granted what it takes: a
//!   grant takes the span from whoever held it, and WindowServer's contexts are granted it in
//!   turn. It waits for no other context's lane, which may wait for a pipeline's compile;
//! - a `RESOURCE_ID_SMALL_CHUNK` of ids another context held, for that context's
//!   `CONTEXT_CLOSE`: until it is carried out, the host may still hold textures at the chunk's
//!   ids. The kext grants a closed context's chunk again only once the close is answered;
//! - a message of context `c`'s on `c`'s lane, for each block's lane through its last
//!   `SURFACE_PAGES` for `c` handed before it: `c`'s later messages see the block as its pages
//!   left it, as when they shared one lane;
//! - a `BUFFER_OVER_PAGES`, `BUFFER_OVER_SURFACE_PAGES` or `BLOCK_RELEASE` of a block, for the
//!   block's lane: each reads the block's view or device cache, which the block's lane makes and
//!   copies (below);
//! - a `SURFACE_PAGES` of a block for context `c`, for `c`'s lane through its last message of
//!   those three kinds that names the block: a block described again is described after what was
//!   made over it before;
//! - a `SURFACE_PAGES` that lists runs, for each lane through its last `BLOCK_RELEASE` not yet
//!   carried out of a block described cached ([`RGFX_SURFACE_PAGES_CACHED`]) whose runs share a
//!   page with its own: the release copies that block's device cache into the pages, and the
//!   host's `SURFACE_PAGES` waits for that copy only once the release has asked for it. The kext
//!   makes a surface's new block over the same pages once the release is answered, however long
//!   that takes; but where the thread that asks for it is killed meanwhile, at once, and a release
//!   behind a slow message on its context's lane may still come after it. The lanes keep each
//!   block's last `SURFACE_PAGES` marked cached, where its runs lie, until a `SURFACE_PAGES` of a
//!   block over its span (the kext gives a block's span out again only once its release is answered
//!   OK), and read both blocks' runs out of the region as the new one is handed: a block's runs
//!   stay in the block until then.
//!
//! **What names a block.** Every message that names a region block, or the pages it describes, by
//! its offset, and what orders it against the block's lane:
//! - `SURFACE_PAGES` (every flavour: the lanes read no flag) and `SURFACE_DOWNLOAD`: the block's
//!   lane, in ring order. A download waits for no other lane, as on the control thread before: it
//!   reads the device cache and writes the pages, which no lane's message writes (command buffers
//!   write the cache, and the host orders the copy after those that used it).
//! - `BUFFER_OVER_PAGES`, `BUFFER_OVER_SURFACE_PAGES` and `BLOCK_RELEASE`: the block's lane through
//!   their position (above).
//! - `BLOCK_GRANT`, `BLOCK_SHARE` and `BLOCK_UNSHARE`: no edge. They change only the region's
//!   grants and holds, the holders the lanes keep at the hand-over, and, at an unshare, the host's
//!   count of the holder's command buffers the block's release waits for, which the release reads
//!   after the holder's lane; no block lane's job reads any of them. The kext posts a block's
//!   grant or share only once the block's first `SURFACE_PAGES` is answered, and gives a block
//!   out again only once its `BLOCK_RELEASE`, which waited for the block's lane, is answered OK.
//! - `TEXTURE_FROM_IOSURFACE`: names the block only through its buffer, which a
//!   `BUFFER_OVER_SURFACE_PAGES` of the context's made before it on the same lane, after the
//!   block's lane; a `SURFACE_PAGES` its own context posted before it comes first by the edge
//!   above. What it reads of the block (whether it has a device cache) the block's first
//!   `SURFACE_PAGES` decides, which is answered before any process learns of the block.
//! - `QUEUE_CREATE` (its rings), `COMMAND_BUFFER_IN_REGION` (its bytes),
//!   `BUFFER_AT_OFFSET`, `BUFFER_OVER_HOST_MEMORY`, `HEAP_OVER_HOST_MEMORY`,
//!   `LIBRARY_FROM_REGION`, `ARGUMENT_LAYOUT` and `ICB_SLOTS` (their spans), and
//!   `MESSAGE_IN_BLOCK` (its message, read as the context's lane carries it out): spans of the
//!   process's own blocks, checked against the region's grants and holds, which no block lane's
//!   job changes; the host waits for no block's pages for them.
//! - `ICB_SLOTS_IN_PAGES`: names pages blocks of its context's own, each described by a
//!   `SURFACE_PAGES` for the context the kext posted before it, which the context's lane waits
//!   for (above); it reads the block's pages, or the view the host makes of them where it has none
//!   yet, which no other lane's job changes before the block's `BLOCK_RELEASE`, a message of the
//!   same lane after it.
//! - A command buffer's `RGFX_OP_SURFACE_USE`s: the buffer waits for its own context's messages on
//!   every lane (above), and the host waits for a block's `SURFACE_PAGES` being carried out
//!   before it uses the block. `RGFX_OP_SURFACE_ORDER` names queues and seqnos, no block.
//! - A CPU lock posts a `SURFACE_DOWNLOAD` after a GPU write, and, where the block's pages were
//!   put off, the `SURFACE_PAGES` that hands them over before it, on the block's lane; an unlock
//!   posts nothing (its CPU generation reaches the host in the next command buffer's
//!   `RGFX_OP_SURFACE_USE`). A synchronize (`BUFFER_DID_MODIFY_RANGE`, a blit's) names objects.
//! - `PRESENT_SURFACE` names a surface, not a block: it waits for the textures over the surface
//!   (above) and, in the host, for the block's `SURFACE_PAGES` being carried out; a present that
//!   races a CPU lock's download in the guest races it here too, as before.
//! - `SET_SCANOUT` and `SET_CURSOR` name the scanout's and the cursor's spans, which hold no
//!   process's block.
//!
//! **What waits for no lane.** A context's first message waits for no `CONTEXT_CLOSE`. The kext
//! gives a closed context's number, GPU addresses, blocks and resource ids to no one before the
//! close is answered (`guest/kext/src/RgfxCloseTable.hpp`), and the host answers it after it has
//! carried it out, so a close not yet carried out holds nothing a new context names. A close waits
//! behind its own context's messages, one that waits for a pipeline's compile among them, and
//! would hold up every process started meanwhile.
//!
//! Each wait is for a job handed before the waiter, and each lane with a job has a thread, so the
//! oldest job not yet carried out is never waiting: the waits end, by induction on the ring
//! order.
//!
//! **Threads.** Ring 0's threads (`reims-vgpu.graphics-ring0-<i>`) serve the lanes: a lane that is
//! handed a job and has no thread is given the thread that went idle last ([`Lanes::hand`]), or
//! one made for it where none waits, and keeps it until it has no job left; the thread then waits
//! for the next lane, and goes once it has waited [`KEEP`] (the [`keep`](crate::keep) module). A
//! lane with nothing to do holds no thread, and a thread is woken only for a lane it is given. So
//! the device holds as many threads as it had lanes busy at once in the last [`KEEP`], whichever
//! contexts and blocks they were: with a thread of each lane's own, made as a job came to a lane
//! with none and gone once the lane had had none for 1 s, every block's first `SURFACE_PAGES` made
//! a thread, and so did every lane's job after a pause of a second, 345 threads in 30 s of a
//! WindowServer probe (car 12's B1, an RTX 5080 Laptop host; measured). A thread is never refused
//! to a lane with a job, so the waits still end.
//!
//! **A command buffer's thread.** A queue's thread that waits at the gate for its context's lane
//! carries out the lane's front job itself where the lane carries none out ([`Lanes::help`]): one
//! the buffer waits for, ready, and of a kind the device lets it take (a `BUFFER_AT_OFFSET`, or an
//! `OBJECT_DESTROY` of no queue). The job is the lane's running one meanwhile, so the lane's
//! thread waits for it before its next, as for its own: the lane still carries its jobs out one
//! at a time in the order they were handed, and every wait for the lane sees it as before. A
//! thread was woken for the lane all the same; it finds the job begun or gone, and goes on or
//! leaves the lane. So the buffer's wait ends on the thread that waits, with neither the wake of a
//! ring-0 thread before the job nor its own wake after it.
//!
//! **A reset** drops every job not yet begun ([`Lanes::reset`]); one begun carries on, and the
//! control thread tells the host of the reset only once it has ended ([`Lanes::wait_begun`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use zerocopy::FromBytes;

use super::backlog::{Whose, whose};
use crate::clock::now_ns;
#[cfg(doc)]
use crate::keep::KEEP;
use crate::keep::Keep;
use crate::open_wait::OpenWait;
use crate::region::{Region, RegionBlockSnapshot};
use crate::ring::Message;
use crate::wire::*;

/// The name of ring 0's thread `index` (the module doc, "Threads").
pub(super) fn thread_name(index: usize) -> String {
    format!("reims-vgpu.graphics-ring0-{index}")
}

/// Which lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Key {
    /// A context's: its object-lifecycle messages but those of a block's lane.
    Context(u32),
    /// The presents' of this display ([`display_of`]): each of its `PRESENT_SURFACE`s, and of its
    /// `DISPLAY_COLOR`s, which stage the colour of its present after them, in ring order.
    Presents(u32),
    /// The block's at this region offset: every `SURFACE_PAGES` and `SURFACE_DOWNLOAD` of it, in
    /// ring order, and its `BLOCK_RELEASE` where that waits for another context's lane
    /// ([`State::lane_for`]).
    Block(u64),
}

impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Key::Context(context) => write!(f, "context {context}'s lane"),
            Key::Presents(display) => write!(f, "display {display}'s presents' lane"),
            Key::Block(block) => write!(f, "block {block:#x}'s lane"),
        }
    }
}

impl Key {
    /// The lane `message` is handed to, where one is: a block's for a `SURFACE_PAGES` or a
    /// `SURFACE_DOWNLOAD` long enough to name it, a context's for its other object-lifecycle
    /// messages, its display's presents' for a `PRESENT_SURFACE` or a `DISPLAY_COLOR`; `None` for
    /// what the control thread carries out itself.
    pub(super) fn of(message: &Message) -> Option<Key> {
        match message.header.r#type {
            RGFX_CMD_PRESENT_SURFACE | RGFX_CMD_DISPLAY_COLOR => {
                return Some(Key::Presents(display_of(message)));
            }
            RGFX_CMD_SURFACE_PAGES | RGFX_CMD_SURFACE_DOWNLOAD => {
                if let Some(block) = block_of(message) {
                    return Some(Key::Block(block));
                }
            }
            _ => {}
        }
        match whose(message.header.r#type, field(message)) {
            Whose::Context(context) => Some(Key::Context(context)),
            Whose::Every | Whose::NoOne => None,
        }
    }
}

/// A message handed to a lane.
#[derive(Debug)]
pub(super) struct Job {
    /// The message.
    pub(super) message: Message,
    /// Ring 0's count through it.
    pub(super) through: u64,
    /// The reset count it was taken at.
    pub(super) epoch: u64,
    /// The lanes it waits for first, each through a count.
    after: Vec<(Key, u64)>,
}

/// What a lane's edges read of a job.
#[derive(Clone, Copy, Debug)]
struct Note {
    through: u64,
    epoch: u64,
    r#type: u32,
    /// The 8 bytes at offset 16: an object's id, or a context.
    field: u64,
    /// A `TEXTURE_FROM_IOSURFACE`'s surface and plane.
    surface: Option<(u32, u32)>,
    /// The block it names by offset, for the kinds a block's lane orders ([`block_of`]).
    block: Option<u64>,
    /// The context whose command buffers wait for it (`Whose::Context`).
    context: Option<u32>,
}

impl Note {
    fn of(job: &Job) -> Note {
        let message = &job.message;
        let surface = (message.header.r#type == RGFX_CMD_TEXTURE_FROM_IOSURFACE)
            .then(|| RgfxTextureFromIOSurface::read_from_prefix(&message.bytes).ok())
            .flatten()
            .map(|(m, _)| (m.iosurface_id, m.plane));
        let field = field(message);
        let context = match whose(message.header.r#type, field) {
            Whose::Context(context) => Some(context),
            Whose::Every | Whose::NoOne => None,
        };
        Note {
            through: job.through,
            epoch: job.epoch,
            r#type: message.header.r#type,
            field: field.unwrap_or(0),
            surface,
            block: block_of(message),
            context,
        }
    }
}

/// A lane's jobs.
#[derive(Debug, Default)]
struct Lane {
    /// Handed and not yet begun, in the order they came.
    jobs: VecDeque<(Job, Note)>,
    /// The job its thread carries out now.
    running: Option<Note>,
    /// Ring 0's count through the last job handed to it.
    handed: u64,
    /// A thread serves it, or was given it.
    served: bool,
    /// Its thread waits here for the lanes its first job waits for: a lane is woken only for what
    /// it waits for, as a device of many processes holds many lanes.
    wake: Arc<Condvar>,
}

/// One of ring 0's threads (the module doc, "Threads").
#[derive(Debug, Default)]
struct Ring0Thread {
    /// The lane it was given to serve next, while it waited for one.
    given: Option<Key>,
    /// It waits here for a lane.
    wake: Arc<Condvar>,
    /// When it last began to wait for a lane, on [`Lanes::keep`]'s clock: read as it joins the
    /// spares, under their lock, so a test that sees it there and moves the clock moves it past
    /// its wait's start.
    since: u64,
}

impl Lane {
    /// Its jobs not yet carried out, of reset count `epoch`, oldest first.
    fn unfinished(&self, epoch: u64) -> impl Iterator<Item = &Note> {
        (self.running.iter())
            .chain(self.jobs.iter().map(|(_, note)| note))
            .filter(move |note| note.epoch == epoch)
    }

    /// Whether every job of reset count `epoch` it was handed through count `through` is carried
    /// out.
    fn through(&self, epoch: u64, through: u64) -> bool {
        self.unfinished(epoch)
            .next()
            .is_none_or(|n| n.through > through)
    }
}

/// What the lanes' lock guards.
#[derive(Debug, Default)]
struct State {
    lanes: HashMap<Key, Lane>,
    /// The reset count the lanes' jobs are of.
    epoch: u64,
    /// Each shared block's holders since it was granted or released, by its offset. A
    /// `SURFACE_PAGES` leaves them: one the kext posts for a block it has handed out, from a CPU
    /// lock or before the block's release, finds the block held.
    holders: HashMap<u64, HashSet<u32>>,
    /// The contexts granted the scanout's span and what of it each was, until another grant takes
    /// it.
    scanout: Vec<(u32, Range<u64>)>,
    /// The context each chunk of the texture resource ids was last granted to, by a
    /// `RESOURCE_ID_SMALL_CHUNK`.
    chunks: HashMap<u32, u32>,
    /// The jobs on the blocks' lanes not yet carried out that a context's command buffers wait
    /// for (its `SURFACE_PAGES`), by context, then ring 0's count through each, then block.
    pending: BTreeSet<(u32, u64, u64)>,
    /// Each block's last `SURFACE_PAGES` marked cached that listed runs, by the block's offset,
    /// until a `SURFACE_PAGES` of a block over its span (the module doc): what a `SURFACE_PAGES`
    /// over the same pages waits for the block's `BLOCK_RELEASE` by. Their blocks' spans never
    /// meet.
    cached: BTreeMap<u64, RgfxSurfacePages>,
    /// The lanes whose thread waits for other lanes to carry out the jobs its first job waits
    /// for: each is woken once they have ([`Lanes::finished`]).
    blocked: HashSet<Key>,
    /// Ring 0's threads, by the index in their names; `None` where none has it.
    threads: Vec<Option<Ring0Thread>>,
    /// The threads that wait for a lane, by index, the one that went idle last at the end.
    spares: Vec<usize>,
    /// The device ended.
    ended: bool,
    /// How many of ring 0's threads were made, and how many went (the tests).
    #[cfg(test)]
    made: u64,
    #[cfg(test)]
    gone: u64,
    /// How many times a blocked lane was woken (the tests).
    #[cfg(test)]
    woken: u64,
    /// Ring 0's threads take no job while set ([`Lanes::hold_threads`], the tests).
    #[cfg(test)]
    held: bool,
    /// How many of ring 0's threads wait for a lane inside [`Lanes::park`]'s wait, the lanes'
    /// lock let go ([`Lanes::parked`], the tests).
    #[cfg(test)]
    parked: usize,
}

impl State {
    /// Whether `job` can begin: every lane it waits for is through its edge, or it was taken
    /// before the last reset, which drops it.
    fn ready(&self, job: &Job) -> bool {
        job.epoch != self.epoch || job.after.iter().all(|&(k, t)| self.through(k, t))
    }

    /// Whether context `context`'s lane's front job is one a command buffer's thread that waits for
    /// the lane through count `through` may carry out ([`Lanes::help`]).
    fn helpable(&self, context: u32, through: u64, helps: impl Fn(&Message) -> bool) -> bool {
        if self.ended {
            return false;
        }
        let Some(lane) = self.lanes.get(&Key::Context(context)) else {
            return false;
        };
        let Some((job, _)) = lane.jobs.front() else {
            return false;
        };
        lane.running.is_none()
            && job.epoch == self.epoch
            && job.through <= through
            && self.ready(job)
            && helps(&job.message)
    }

    /// The lane `key` and the command it carries out now, for the log.
    fn carries_out(&self, key: Key) -> String {
        match self.lanes.get(&key).and_then(|lane| lane.running.as_ref()) {
            Some(runs) => format!(
                "{key}, which carries out a command of type {:#x}",
                runs.r#type
            ),
            None => format!("{key}, which carries out none now"),
        }
    }

    /// What the lane `key`'s front job waits for, for the log ([`OpenWait`]): the lanes not yet
    /// through its edges, each with the command it carries out now.
    fn standing(&self, key: Key) -> String {
        let front = self.lanes.get(&key).and_then(|lane| lane.jobs.front());
        let Some((job, note)) = front else {
            return format!("{key}'s next command");
        };
        let waits_for: Vec<String> = (job.after.iter())
            .filter(|&&(k, t)| !self.through(k, t))
            .map(|&(k, _)| self.carries_out(k))
            .collect();
        let waits_for = match waits_for.as_slice() {
            [] => "the command a queue's thread carries out for it".to_owned(),
            _ => waits_for.join("; "),
        };
        format!(
            "{key}, at a command of type {:#x}, waits for {waits_for}",
            note.r#type
        )
    }

    /// Every lane's wake.
    fn wakes(&self) -> Vec<Arc<Condvar>> {
        (self.lanes.values())
            .map(|lane| Arc::clone(&lane.wake))
            .collect()
    }

    /// Whether every job of the lane `key` handed through `through` is carried out.
    fn through(&self, key: Key, through: u64) -> bool {
        self.lanes
            .get(&key)
            .is_none_or(|lane| lane.through(self.epoch, through))
    }

    /// Ring 0's count through which every message of context `context`'s handed is carried out,
    /// on its lane and on the blocks' (`u64::MAX` where none is left): one below the first not
    /// yet carried out.
    fn context_done(&self, context: u32) -> u64 {
        let epoch = self.epoch;
        let lane = (self.lanes.get(&Key::Context(context)))
            .and_then(|lane| lane.unfinished(epoch).next())
            .map(|note| note.through);
        let block = (self.pending)
            .range((context, 0, 0)..=(context, u64::MAX, u64::MAX))
            .next()
            .map(|&(_, through, _)| through);
        lane.into_iter()
            .chain(block)
            .min()
            .map_or(u64::MAX, |through| through.saturating_sub(1))
    }

    /// The lane `key`'s count through its last job handed, where it has a job not yet carried
    /// out.
    fn busy_through(&self, key: Key) -> Option<u64> {
        (self.lanes.get(&key))
            .filter(|lane| lane.unfinished(self.epoch).next().is_some())
            .map(|lane| lane.handed)
    }

    /// Each context lane's count through its last job not yet carried out that `matches`.
    fn last_matching(&self, matches: impl Fn(&Note) -> bool) -> Vec<(Key, u64)> {
        let epoch = self.epoch;
        self.lanes
            .iter()
            .filter(|(key, _)| matches!(key, Key::Context(_)))
            .filter_map(|(key, lane)| {
                (lane.unfinished(epoch).filter(|note| matches(note)))
                    .map(|note| note.through)
                    .max()
                    .map(|through| (*key, through))
            })
            .collect()
    }

    /// Context `context` is granted `span` of the scanout's: the lanes of the contexts it takes
    /// some of it from with a job not yet carried out, each through its last job handed.
    fn take_scanout(&mut self, context: u32, span: Range<u64>) -> Vec<(Key, u64)> {
        let lanes: Vec<Key> = (self.scanout)
            .extract_if(.., |(_, held)| {
                held.start < span.end && span.start < held.end
            })
            .map(|(holder, _)| Key::Context(holder))
            .collect();
        self.scanout.push((context, span));
        (lanes.into_iter())
            .filter_map(|lane| Some((lane, self.busy_through(lane)?)))
            .collect()
    }

    /// The lane the job `note` for the lane `key` goes to: `key`, but the block's for a
    /// `BLOCK_RELEASE` that waits for the lane of another context that held the block (the module
    /// doc). The block's lane has no job after it: the kext gives the block's span out again only
    /// once the release is answered.
    fn lane_for(&self, key: Key, note: &Note) -> Key {
        match (key, note.r#type, note.block) {
            (Key::Context(context), RGFX_CMD_BLOCK_RELEASE, Some(block))
                if !self.other_holders(block, context).is_empty() =>
            {
                Key::Block(block)
            }
            _ => key,
        }
    }

    /// The lanes of the contexts but `context` that held the shared block at `block` with a job
    /// not yet carried out, each through its last job handed.
    fn other_holders(&self, block: u64, context: u32) -> Vec<(Key, u64)> {
        (self.holders.get(&block).into_iter().flatten())
            .filter(|&&holder| holder != context)
            .map(|&holder| Key::Context(holder))
            .filter_map(|lane| Some((lane, self.busy_through(lane)?)))
            .collect()
    }

    /// The edges a job `note` of the lane `key` is handed with (the module doc), and what the
    /// lanes keep of it. `surface_textures` answers the objects the host names a surface by; a
    /// `SURFACE_PAGES`'s runs are read out of `region`.
    fn edges(
        &mut self,
        key: Key,
        message: &Message,
        note: &Note,
        region: &Region,
        surface_textures: impl FnOnce(u32) -> Vec<u64>,
    ) -> Vec<(Key, u64)> {
        let context = match key {
            Key::Context(context) => context,
            Key::Presents(_) => return self.present_edges(message, surface_textures),
            Key::Block(block) => return self.block_edges(block, message, note, region),
        };
        let mut edges = Vec::new();
        match note.r#type {
            RGFX_CMD_BLOCK_SHARE => {
                if let Some(share) = read::<RgfxBlockGrant>(message) {
                    self.holders
                        .entry(share.offset)
                        .or_default()
                        .insert(context);
                }
            }
            RGFX_CMD_BLOCK_GRANT => {
                if let Some(grant) = read::<RgfxBlockGrant>(message) {
                    self.holders.remove(&grant.offset);
                    if grant.offset < RGFX_CONTEXT_ALLOCATIONS_OFFSET {
                        let end = grant.offset.saturating_add(grant.size);
                        edges.extend(self.take_scanout(context, grant.offset..end));
                    }
                }
            }
            // One no other holder's lane holds up (`lane_for`).
            RGFX_CMD_BLOCK_RELEASE => {
                if let Some(release) = read::<RgfxBlockRelease>(message) {
                    self.holders.remove(&release.offset);
                }
            }
            // After the releases it posted that went to their blocks' lanes.
            RGFX_CMD_CONTEXT_CLOSE => {
                let epoch = self.epoch;
                let releases =
                    |n: &&Note| n.r#type == RGFX_CMD_BLOCK_RELEASE && n.context == Some(context);
                edges.extend(self.lanes.iter().filter_map(|(lane, jobs)| {
                    let last = jobs.unfinished(epoch).filter(releases).last()?;
                    matches!(lane, Key::Block(_)).then_some((*lane, last.through))
                }));
            }
            RGFX_CMD_RESOURCE_ID_SMALL_CHUNK => {
                if let Some(chunk) = read::<RgfxResourceIdChunk>(message) {
                    let last = self.chunks.insert(chunk.chunk, context);
                    if let Some(holder) = last.filter(|&h| h != context) {
                        edges.extend(self.last_matching(|n| {
                            n.r#type == RGFX_CMD_CONTEXT_CLOSE && n.field as u32 == holder
                        }));
                    }
                }
            }
            _ => {}
        }
        // The block's lane, for a message that reads what it makes of the block.
        if let Some(block) = note.block
            && let Some(handed) = self.busy_through(Key::Block(block))
        {
            edges.push((Key::Block(block), handed));
        }
        edges.extend(self.pages_of(context));
        edges.retain(|(lane, _)| *lane != key);
        edges
    }

    /// The blocks' lanes, each through context `context`'s last `SURFACE_PAGES` on it not yet
    /// carried out.
    fn pages_of(&self, context: u32) -> Vec<(Key, u64)> {
        let mut last: HashMap<u64, u64> = HashMap::new();
        for &(_, through, block) in
            (self.pending).range((context, 0, 0)..=(context, u64::MAX, u64::MAX))
        {
            let at = last.entry(block).or_default();
            *at = (*at).max(through);
        }
        (last.into_iter())
            .map(|(block, t)| (Key::Block(block), t))
            .collect()
    }

    /// The edges of a job `note`, `message`, of block `block`'s lane (the module doc): its
    /// `BLOCK_RELEASE` waits for what its context posted before it, as on its context's lane, and
    /// for the block's other holders' lanes ([`Self::lane_for`]); a `SURFACE_PAGES` for context
    /// `c` waits for `c`'s lane through its last message not yet carried out that names the block,
    /// and for each lane through its last release not yet carried out of a cached block over the
    /// same pages ([`Self::releases_over`]); a `SURFACE_DOWNLOAD` waits for no other lane.
    fn block_edges(
        &mut self,
        block: u64,
        message: &Message,
        note: &Note,
        region: &Region,
    ) -> Vec<(Key, u64)> {
        if let (RGFX_CMD_BLOCK_RELEASE, Some(context)) = (note.r#type, note.context) {
            let own = Key::Context(context);
            let mut edges = self.other_holders(block, context);
            edges.extend(self.busy_through(own).map(|handed| (own, handed)));
            edges.extend(self.pages_of(context));
            edges.retain(|(lane, _)| *lane != Key::Block(block));
            self.holders.remove(&block);
            return edges;
        }
        let (RGFX_CMD_SURFACE_PAGES, Some(context)) = (note.r#type, note.context) else {
            return Vec::new();
        };
        let lane = Key::Context(context);
        let epoch = self.epoch;
        let mut edges: Vec<(Key, u64)> = (self.lanes.get(&lane))
            .and_then(|l| {
                (l.unfinished(epoch))
                    .filter(|n| n.block == Some(block))
                    .map(|n| n.through)
                    .max()
            })
            .map(|through| (lane, through))
            .into_iter()
            .collect();
        if let Some(pages) = read::<RgfxSurfacePages>(message) {
            edges.extend(self.releases_over(&pages, region));
            self.keep_cached(pages, message);
        }
        edges
    }

    /// Each lane through its last `BLOCK_RELEASE` not yet carried out of a block described cached
    /// whose runs share a page with those `pages` lists, read out of `region` (the module doc).
    fn releases_over(&self, pages: &RgfxSurfacePages, region: &Region) -> Vec<(Key, u64)> {
        let epoch = self.epoch;
        let releases: Vec<(Key, u64, RgfxSurfacePages)> = (self.lanes.iter())
            .flat_map(|(key, lane)| {
                (lane.unfinished(epoch))
                    .filter(|n| n.r#type == RGFX_CMD_BLOCK_RELEASE)
                    .filter_map(|n| Some((*key, n.through, *self.cached.get(&n.block?)?)))
            })
            .collect();
        if releases.is_empty() {
            return Vec::new();
        }
        let Some(runs) = super::page_runs(region, pages).filter(|runs| !runs.is_empty()) else {
            return Vec::new();
        };
        let runs = spans(&runs);
        let mut edges: HashMap<Key, u64> = HashMap::new();
        for (key, through, released) in releases {
            let meets = super::page_runs(region, &released)
                .is_some_and(|theirs| spans_meet(&spans(&theirs), &runs));
            if meets {
                let at = edges.entry(key).or_default();
                *at = (*at).max(through);
            }
        }
        edges.into_iter().collect()
    }

    /// Keeps `pages`, the `SURFACE_PAGES` `message`, where it is marked cached and lists runs, in
    /// place of what the lanes kept of the blocks over its block's span, which went.
    fn keep_cached(&mut self, pages: RgfxSurfacePages, message: &Message) {
        let start = pages.block_offset;
        let end = start.saturating_add(pages.block_size);
        let gone: Vec<u64> = (self.cached.range(..end))
            .rev()
            .take_while(|(_, kept)| kept.block_offset.saturating_add(kept.block_size) > start)
            .map(|(&offset, _)| offset)
            .collect();
        for offset in gone {
            self.cached.remove(&offset);
        }
        let flags = (message
            .bytes
            .get(RGFX_SURFACE_PAGES_CACHE_OFFSET as usize..))
        .and_then(|bytes| RgfxSurfacePagesCache::read_from_prefix(bytes).ok())
        .map_or(0, |(cache, _)| cache.flags);
        if flags & RGFX_SURFACE_PAGES_CACHED != 0 && pages.run_count > 0 {
            self.cached.insert(start, pages);
        }
    }

    /// A `PRESENT_SURFACE`'s edges (the module doc).
    fn present_edges(
        &self,
        message: &Message,
        surface_textures: impl FnOnce(u32) -> Vec<u64>,
    ) -> Vec<(Key, u64)> {
        // A `DISPLAY_COLOR` waits for nothing but its display's presents' order.
        if message.header.r#type != RGFX_CMD_PRESENT_SURFACE {
            return Vec::new();
        }
        let Some(present) = read::<RgfxPresentSurface>(message) else {
            return Vec::new();
        };
        let id = present.iosurface_id;
        if id == 0 {
            return Vec::new();
        }
        let epoch = self.epoch;
        // What names the surface: the host's textures over it, and those still to be made over it,
        // or made again under one of those ids.
        let mut named: HashSet<u64> = surface_textures(id).into_iter().collect();
        let makes = |note: &Note, named: &HashSet<u64>| {
            note.r#type == RGFX_CMD_TEXTURE_FROM_IOSURFACE
                && (note.surface == Some((id, 0)) || named.contains(&note.field))
        };
        for lane in self.lanes.values() {
            for note in lane.unfinished(epoch) {
                if makes(note, &named) {
                    named.insert(note.field);
                }
            }
        }
        let contexts: HashSet<u32> = named
            .iter()
            .map(|obj| (obj >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32)
            .collect();
        self.last_matching(|note| match note.r#type {
            RGFX_CMD_TEXTURE_FROM_IOSURFACE => makes(note, &named),
            RGFX_CMD_OBJECT_DESTROY => named.contains(&note.field),
            RGFX_CMD_CONTEXT_CLOSE => contexts.contains(&(note.field as u32)),
            _ => false,
        })
    }
}

/// Ring 0's lanes (the module doc).
#[derive(Debug, Default)]
pub(super) struct Lanes {
    state: Mutex<State>,
    /// A job was carried out, a reset came, or the device ended ([`Self::wait_begun`]).
    moved: Condvar,
    /// How long a thread with no lane waits for one before it goes: [`KEEP`], but in the tests.
    keep: Keep,
}

/// What [`Lanes::hand`] asks of its caller.
#[derive(Debug, PartialEq, Eq)]
#[must_use]
pub(super) enum Hand {
    /// Nothing: the lane has a thread, or was given one that waited for a lane.
    Served,
    /// To start ring 0's thread of this index ([`thread_name`]), to serve this lane first
    /// ([`Lanes::unstarted`] where it cannot).
    Start(usize, Key),
}

impl Lanes {
    /// Lanes whose threads wait `keep` for a lane before they go (the tests; else [`KEEP`]).
    #[cfg(test)]
    pub(super) fn with_keep(keep: Keep) -> Lanes {
        Lanes {
            keep,
            ..Lanes::default()
        }
    }

    /// Hands `message`, ring 0's count through it `through`, taken at reset count `epoch`, to the
    /// lane `key`, or the one [`State::lane_for`] answers, with the edges it waits for;
    /// the host supplies the textures named by a present and the region a block's runs lie in.
    /// Where the lane has no thread, it is given
    /// the thread that went idle last, or the caller starts one for it.
    pub(super) fn hand(
        &self,
        key: Key,
        message: Message,
        through: u64,
        epoch: u64,
        shared: &super::Shared,
    ) -> Hand {
        let mut state = self.state.lock();
        if state.ended || state.epoch != epoch {
            // The device ended or reset after the take. As in next(), start no job.
            return Hand::Served;
        }
        let mut job = Job {
            message,
            through,
            epoch,
            after: Vec::new(),
        };
        let note = Note::of(&job);
        let key = state.lane_for(key, &note);
        job.after = state.edges(key, &job.message, &note, &shared.region, |surface| {
            shared.host.surface_textures(surface)
        });
        // Check only after block_edges accounts for overlapping releases and all
        // preceding users. An offer may only enqueue work. The caller still holds
        // ring 0's single-consumer turn while the lanes' lock is dropped.
        if note.r#type == RGFX_CMD_SURFACE_PAGES
            && matches!(key, Key::Block(_))
            && note.context.is_some()
            && job.after.is_empty()
            && state.busy_through(key).is_none()
            && let Some(pages) = super::small_private_pages(&job.message)
        {
            drop(state);
            if shared.offer_pages(pages, epoch) {
                return Hand::Served;
            }
            // Keep the edges and the cache update, both already made exactly once.
            state = self.state.lock();
            if state.epoch != epoch || state.ended {
                return Hand::Served;
            }
        }
        // Its context's command buffers and later messages wait for its `SURFACE_PAGES` there, and
        // for no release.
        if let (Key::Block(block), Some(context), RGFX_CMD_SURFACE_PAGES) =
            (key, note.context, note.r#type)
        {
            state.pending.insert((context, through, block));
        }
        let lane = state.lanes.entry(key).or_default();
        lane.handed = through;
        lane.jobs.push_back((job, note));
        // A job handed makes no lane's job ready, its own lane's first among them: each waits only
        // for jobs handed before. So a lane with a thread has nothing to be woken for.
        if lane.served {
            return Hand::Served;
        }
        lane.served = true;
        if let Some(index) = state.spares.pop()
            && let Some(thread) = state.threads.get_mut(index).and_then(Option::as_mut)
        {
            thread.given = Some(key);
            let wake = Arc::clone(&thread.wake);
            drop(state);
            wake.notify_one();
            return Hand::Served;
        }
        let threads = &mut state.threads;
        let index = threads
            .iter()
            .position(Option::is_none)
            .unwrap_or(threads.len());
        if index == threads.len() {
            threads.push(None);
        }
        if let Some(slot) = threads.get_mut(index) {
            *slot = Some(Ring0Thread::default());
        }
        #[cfg(test)]
        {
            state.made += 1;
        }
        Hand::Start(index, key)
    }

    /// Whether the lane `key` has no job of the current reset count not yet carried out: none
    /// handed and not begun, and none running.
    pub(super) fn lane_idle(&self, key: Key) -> bool {
        self.state.lock().busy_through(key).is_none()
    }

    /// [`Self::lane_idle`], the lanes' lock tried: `None` where it is held.
    pub(super) fn try_lane_idle(&self, key: Key) -> Option<bool> {
        Some(self.state.try_lock()?.busy_through(key).is_none())
    }

    /// Ring 0's thread `index`, which [`Self::hand`] asked for to serve the lane `key`, could not
    /// be started: the lane has no thread after all, and its jobs are carried out by whoever calls
    /// [`Self::next`] with no thread's index.
    pub(super) fn unstarted(&self, index: usize, key: Key) {
        let mut state = self.state.lock();
        if let Some(slot) = state.threads.get_mut(index) {
            *slot = None;
        }
        #[cfg(test)]
        {
            state.made -= 1;
        }
        if let Some(lane) = state.lanes.get_mut(&key) {
            lane.served = false;
        }
    }

    /// The next job of the lane `key`, once each lane it waits for is through its edge, for the
    /// thread that serves it, ring 0's thread `spare` where it is one: carried out, it is
    /// [`Self::finished`]. `None` once the device ends, or where the lane has no job left: the lane
    /// then has no thread, and ring 0's thread `spare` waits for another lane
    /// ([`Self::park`]), from here, so a job handed to the lane meanwhile is given to it. A job
    /// taken before a reset is dropped.
    pub(super) fn next(&self, key: Key, spare: Option<usize>) -> Option<Job> {
        let mut open = OpenWait::new("ring-0 lane");
        let mut state = self.state.lock();
        loop {
            if state.ended {
                return None;
            }
            #[cfg(test)]
            if state.held && spare.is_some() {
                self.moved.wait(&mut state);
                continue;
            }
            let epoch = state.epoch;
            let lane = state.lanes.get(&key)?;
            let wake = Arc::clone(&lane.wake);
            // A job a command buffer's thread carries out ([`Self::help`]) is the lane's running
            // one: the next waits for it, as one job of a lane at a time.
            let ready = match lane.jobs.front() {
                Some((job, _)) => lane.running.is_none() && state.ready(job),
                None => {
                    if let Some(lane) = state.lanes.get_mut(&key) {
                        lane.served = false;
                        if lane.running.is_none() {
                            state.lanes.remove(&key);
                        }
                    }
                    if let Some(index) = spare {
                        self.spare(&mut state, index);
                    }
                    return None;
                }
            };
            if !ready {
                state.blocked.insert(key);
                open.wait(&wake, &mut state, |state| state.standing(key));
                state.blocked.remove(&key);
                continue;
            }
            let lane = state.lanes.get_mut(&key)?;
            let (job, note) = lane.jobs.pop_front()?;
            if job.epoch != epoch {
                continue;
            }
            lane.running = Some(note);
            return Some(job);
        }
    }

    /// The lane `key`'s thread carried out the job [`Self::next`] gave it. Where the job was a
    /// context's, one whose command buffers wait for it, that context, and ring 0's count through
    /// which every message of the context's handed is carried out ([`Self::through`] holds for
    /// each count up to it; `u64::MAX` where none is left).
    pub(super) fn finished(&self, key: Key) -> Option<(u32, u64)> {
        let (blocked, done): (Vec<Arc<Condvar>>, Option<(u32, u64)>) = {
            let mut state = self.state.lock();
            let epoch = state.epoch;
            let ran = (state.lanes.get_mut(&key)).and_then(|lane| lane.running.take());
            let context = match key {
                Key::Context(context) => Some(context),
                Key::Presents(_) => None,
                Key::Block(block) => ran
                    .filter(|note| note.epoch == epoch)
                    .and_then(|note| note.context.map(|c| (c, note.through)))
                    .map(|(context, through)| {
                        state.pending.remove(&(context, through, block));
                        context
                    }),
            };
            let done = context.map(|context| (context, state.context_done(context)));
            // A lane a command buffer's thread emptied ([`Self::help`]) whose thread left it holds
            // nothing: let go of it, as its thread does of a lane it empties.
            if (state.lanes.get(&key))
                .is_some_and(|lane| !lane.served && lane.jobs.is_empty() && lane.running.is_none())
            {
                state.lanes.remove(&key);
            }
            // Only the blocked lanes this job let go: a lane waits for other lanes' jobs handed
            // before its own, and for its own job a command buffer's thread carries out, and only
            // their carrying out moves what it waits for. A device of many processes may hold many
            // blocked lanes while other lanes finish jobs.
            let blocked: Vec<Arc<Condvar>> = (state.blocked.iter())
                .filter_map(|k| state.lanes.get(k))
                .filter(|lane| {
                    lane.running.is_none()
                        && lane.jobs.front().is_none_or(|(job, _)| state.ready(job))
                })
                .map(|lane| Arc::clone(&lane.wake))
                .collect();
            #[cfg(test)]
            {
                state.woken += blocked.len() as u64;
            }
            (blocked, done)
        };
        for wake in blocked {
            wake.notify_one();
        }
        self.moved.notify_all();
        done
    }

    /// The front job of context `context`'s lane, for the thread of a command buffer of the
    /// context that waits for the lane through ring 0's count `through` to carry out itself, in
    /// place of the lane's thread (the module doc, "Threads"), and then [`Self::finished`]:
    /// where the lane carries no job out now, the job was handed through `through` at most, at the
    /// current reset count, is ready ([`State::ready`]) and is one `helps` takes. `None` otherwise,
    /// and once the device ended. The lane's thread waits for it as for its own job.
    pub(super) fn help(
        &self,
        context: u32,
        through: u64,
        helps: impl Fn(&Message) -> bool,
    ) -> Option<Job> {
        let mut state = self.state.lock();
        if !state.helpable(context, through, helps) {
            return None;
        }
        let lane = state.lanes.get_mut(&Key::Context(context))?;
        let (job, note) = lane.jobs.pop_front()?;
        lane.running = Some(note);
        Some(job)
    }

    /// Whether [`Self::help`] would give the thread a job now.
    pub(super) fn has_help(
        &self,
        context: u32,
        through: u64,
        helps: impl Fn(&Message) -> bool,
    ) -> bool {
        self.state.lock().helpable(context, through, helps)
    }

    /// Ring 0's thread `index`, with no lane to serve, waits for one, the threads that went idle
    /// after it given one first ([`Self::hand`]): the lane it is given, or `None` once it has
    /// waited [`KEEP`] for one, or the device ended; it then goes.
    pub(super) fn park(&self, index: usize) -> Option<Key> {
        let mut state = self.state.lock();
        let wake = (state.threads.get(index))
            .and_then(Option::as_ref)
            .map(|thread| Arc::clone(&thread.wake))?;
        let given = |state: &mut State| {
            (state.threads.get_mut(index))
                .and_then(Option::as_mut)
                .and_then(|thread| thread.given.take())
        };
        // A thread that left its lane without a look at it ([`Self::next`]) waits from here.
        let has_given = (state.threads.get(index))
            .and_then(Option::as_ref)
            .is_some_and(|thread| thread.given.is_some());
        if !has_given && !state.spares.contains(&index) {
            self.spare(&mut state, index);
        }
        let since = (state.threads.get(index))
            .and_then(Option::as_ref)
            .map_or(0, |thread| thread.since);
        let mut kept = false;
        loop {
            if let Some(key) = given(&mut state) {
                return Some(key);
            }
            if state.ended || kept {
                if let Some(at) = state.spares.iter().rposition(|&i| i == index) {
                    state.spares.remove(at);
                }
                if let Some(slot) = state.threads.get_mut(index) {
                    *slot = None;
                }
                #[cfg(test)]
                {
                    state.gone += 1;
                }
                return None;
            }
            #[cfg(test)]
            {
                state.parked += 1;
            }
            kept = self.keep.wait(&wake, &mut state, since);
            #[cfg(test)]
            {
                state.parked -= 1;
            }
        }
    }

    /// Ring 0's thread `index` joins the spares, the last to go idle, from now.
    fn spare(&self, state: &mut State, index: usize) {
        if let Some(thread) = state.threads.get_mut(index).and_then(Option::as_mut) {
            thread.since = self.keep.now();
            state.spares.push(index);
        }
    }

    /// Context `context`'s lane and the command it carries out now, for the log ([`OpenWait`]).
    pub(super) fn carries_out(&self, context: u32) -> String {
        self.state.lock().carries_out(Key::Context(context))
    }

    /// Whether every message of context `context`'s handed through ring 0's count `through` is
    /// carried out: a command buffer of the context waits for it, once the control thread has
    /// handed out every message it waits for.
    pub(super) fn through(&self, context: u32, through: u64) -> bool {
        through <= self.state.lock().context_done(context)
    }

    /// [`Self::through`], waiting for nothing: `None` where the lanes' lock is held elsewhere.
    pub(super) fn try_through(&self, context: u32, through: u64) -> Option<bool> {
        let state = self.state.try_lock()?;
        Some(through <= state.context_done(context))
    }

    /// The device's reset, to reset count `epoch`: every job not yet begun is dropped, and what
    /// the lanes keep of the guest's contexts, blocks, their pages and chunks is forgotten. A job
    /// begun goes on ([`Self::wait_begun`]).
    pub(super) fn reset(&self, epoch: u64) {
        let mut state = self.state.lock();
        state.epoch = epoch;
        for lane in state.lanes.values_mut() {
            lane.jobs.clear();
            lane.handed = 0;
        }
        state.holders.clear();
        state.scanout.clear();
        state.chunks.clear();
        state.pending.clear();
        state.cached.clear();
        let wakes = state.wakes();
        drop(state);
        for wake in wakes {
            wake.notify_one();
        }
        self.moved.notify_all();
    }

    /// A load's: the shared blocks among `blocks` have their holders again, as their
    /// `BLOCK_SHARE`s before the save left them, and the scanout's span its holder, so a block's
    /// release and the span's next grant wait for the messages those post from here on.
    pub(super) fn loaded(&self, blocks: &[RegionBlockSnapshot]) {
        let mut state = self.state.lock();
        state.holders = (blocks.iter().filter(|block| block.shared))
            .map(|block| (block.offset, block.holders.iter().copied().collect()))
            .collect();
        state.scanout = (blocks.iter())
            .filter(|block| block.offset < RGFX_CONTEXT_ALLOCATIONS_OFFSET)
            .flat_map(|block| {
                let span = block.offset..block.offset.saturating_add(block.size);
                block
                    .holders
                    .iter()
                    .map(move |&holder| (holder, span.clone()))
            })
            .collect();
    }

    /// Waits until no lane carries out a job taken before reset count `epoch`, or the device ends,
    /// or, where given, until `by` on [`now_ns`]'s clock: false where `by` came first.
    pub(super) fn wait_begun(&self, epoch: u64, by: Option<u64>) -> bool {
        self.wait_until(by, |state| {
            !(state.lanes.values()).any(|lane| lane.running.is_some_and(|note| note.epoch != epoch))
        })
    }

    /// Waits until no lane is running or has queued jobs, or the device ends, or, where given,
    /// until `by` on [`now_ns`]'s clock: false where `by` came first.
    pub(super) fn wait_idle(&self, by: Option<u64>) -> bool {
        self.wait_until(by, |state| {
            !(state.lanes.values()).any(|lane| lane.running.is_some() || !lane.jobs.is_empty())
        })
    }

    /// Waits on [`Self::moved`] until `done` or the device's end, or, where given, until `by` on
    /// [`now_ns`]'s clock: false where `by` came first with neither.
    fn wait_until(&self, by: Option<u64>, done: impl Fn(&State) -> bool) -> bool {
        let mut state = self.state.lock();
        while !state.ended && !done(&state) {
            match by {
                None => self.moved.wait(&mut state),
                Some(by) => {
                    let left = by.saturating_sub(now_ns());
                    if left == 0 {
                        return false;
                    }
                    self.moved.wait_for(&mut state, Duration::from_nanos(left));
                }
            }
        }
        true
    }

    /// The device ended: the lanes' threads go at their next look, and so do those that wait for
    /// a lane.
    pub(super) fn end(&self) {
        let wakes = {
            let mut state = self.state.lock();
            state.ended = true;
            let mut wakes = state.wakes();
            wakes.extend((state.threads.iter().flatten()).map(|thread| Arc::clone(&thread.wake)));
            wakes
        };
        for wake in wakes {
            wake.notify_one();
        }
        self.moved.notify_all();
    }

    /// Ring 0's threads take no job while `held`, as threads not yet woken (the tests); the jobs
    /// stay for a command buffer's thread to take ([`Self::help`]).
    #[cfg(test)]
    pub(super) fn hold_threads(&self, held: bool) {
        self.state.lock().held = held;
        self.moved.notify_all();
    }

    /// Whether the lane `key` has a thread (the tests).
    #[cfg(test)]
    pub(super) fn served(&self, key: Key) -> bool {
        self.state
            .lock()
            .lanes
            .get(&key)
            .is_some_and(|lane| lane.served)
    }

    /// Whether the lane `key`'s thread waits for other lanes' jobs, and how many times a blocked
    /// lane has been woken (the tests).
    #[cfg(test)]
    pub(super) fn blocked(&self, key: Key) -> (bool, u64) {
        let state = self.state.lock();
        (state.blocked.contains(&key), state.woken)
    }

    /// How many of ring 0's threads there are, how many of them wait for a lane, and how many
    /// were made and went (the tests).
    #[cfg(test)]
    pub(super) fn threads(&self) -> Ring0Threads {
        let state = self.state.lock();
        Ring0Threads {
            live: state.threads.iter().flatten().count(),
            spares: state.spares.len(),
            made: state.made,
            gone: state.gone,
        }
    }

    /// Whether no lane has a job not yet carried out (the tests).
    #[cfg(test)]
    pub(super) fn idle(&self) -> bool {
        let state = self.state.lock();
        let epoch = state.epoch;
        state
            .lanes
            .values()
            .all(|lane| lane.unfinished(epoch).next().is_none())
    }

    /// Whether no lane has a job not yet carried out and each of ring 0's threads waits for a
    /// lane inside [`Self::park`]'s wait, the lanes' lock let go: none takes the lock again until
    /// a lane is given to it or it has waited [`KEEP`] (the tests). [`Self::idle`] holds from a
    /// thread's [`Self::finished`] of its lane's last job, before the thread posts the job's
    /// answer, and the thread takes the lock twice more before it waits ([`Self::next`], then
    /// [`Self::park`]).
    #[cfg(test)]
    pub(super) fn parked(&self) -> bool {
        let state = self.state.lock();
        let epoch = state.epoch;
        state.parked == state.threads.iter().flatten().count()
            && (state.lanes.values()).all(|lane| lane.unfinished(epoch).next().is_none())
    }
}

/// Ring 0's threads, as [`Lanes::threads`] counts them (the tests).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ring0Threads {
    /// Those running.
    pub(super) live: usize,
    /// Those that wait for a lane.
    pub(super) spares: usize,
    /// Those made and gone, since the device was made.
    pub(super) made: u64,
    pub(super) gone: u64,
}

/// The 8 bytes at offset 16 of `message`, where it holds them.
fn field(message: &Message) -> Option<u64> {
    (message.bytes.get(16..24))
        .and_then(|bytes| bytes.try_into().ok())
        .map(u64::from_le_bytes)
}

/// The display a `PRESENT_SURFACE` or a `DISPLAY_COLOR` names, which both hold first after their
/// header; [`RGFX_DISPLAYS_MAX`] for one past every device's, or too short to name one, each of
/// which is refused, so the guest makes no more presents' lanes than that and one.
fn display_of(message: &Message) -> u32 {
    (message.bytes.get(size_of::<RgfxMsgHeader>()..))
        .and_then(|bytes| u32::read_from_prefix(bytes).ok())
        .map_or(RGFX_DISPLAYS_MAX, |(display, _)| {
            display.min(RGFX_DISPLAYS_MAX)
        })
}

/// The block `message` names by offset, for the kinds a block's lane orders (the module doc):
/// `SURFACE_PAGES`, `SURFACE_DOWNLOAD`, `BUFFER_OVER_PAGES`, `BUFFER_OVER_SURFACE_PAGES` and
/// `BLOCK_RELEASE`, where it is long enough to.
fn block_of(message: &Message) -> Option<u64> {
    match message.header.r#type {
        RGFX_CMD_SURFACE_PAGES => read::<RgfxSurfacePages>(message).map(|m| m.block_offset),
        RGFX_CMD_SURFACE_DOWNLOAD => read::<RgfxSurfaceDownload>(message).map(|m| m.block_offset),
        RGFX_CMD_BUFFER_OVER_PAGES => read::<RgfxBufferOverPages>(message).map(|m| m.block_offset),
        RGFX_CMD_BUFFER_OVER_SURFACE_PAGES => {
            read::<RgfxBufferOverSurfacePages>(message).map(|m| m.block_offset)
        }
        RGFX_CMD_BLOCK_RELEASE => read::<RgfxBlockRelease>(message).map(|m| m.offset),
        _ => None,
    }
}

/// `message`'s bytes as `T`, where they are as many.
fn read<T: FromBytes>(message: &Message) -> Option<T> {
    T::read_from_prefix(&message.bytes).ok().map(|(t, _)| t)
}

/// The guest physical spans `runs` cover, each `[start, end)`, in order, those that meet or touch
/// joined.
fn spans(runs: &[RgfxPageRun]) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = (runs.iter())
        .filter(|run| run.length > 0)
        .map(|run| (run.address, run.address.saturating_add(run.length)))
        .collect();
    spans.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match joined.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => joined.push((start, end)),
        }
    }
    joined
}

/// Whether two lists of [`spans`] share a byte.
fn spans_meet(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while let (Some(&(a0, a1)), Some(&(b0, b1))) = (a.get(i), b.get(j)) {
        if a0 < b1 && b0 < a1 {
            return true;
        }
        if a1 <= b1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}
