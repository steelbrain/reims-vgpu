//! A no-copy buffer's escaped identity (docs/graphics-kext/design.md, "A buffer's escaped
//! identity"). The host reads a no-copy buffer's bytes in place (`BUFFER_OVER_PAGES`,
//! `BUFFER_OVER_HOST_MEMORY`, `Managed` neither), and the guest's Metal hands the buffer's
//! identity out with no message naming the buffer at four acts: the app's read of its
//! `gpuAddress`, an argument encoder's write of it or of a texture over it, the app's read of such
//! a texture's or view's `gpuResourceID`, and the buffer, or such a texture, joining a residency
//! set. From then on the GPU may reach the buffer through memory alone. The guest notes the first
//! such act of each buffer with `BUFFER_ESCAPED`, which ring 0 carries out before any command
//! buffer of the process that could use the identity: the guest posts it, or holds it to go
//! before its next commit's messages, before the identity leaves its Metal, and a command buffer
//! is carried out only after every ring-0 message its process posted before it.
//!
//! The decoder marks the buffer's entry escaped ([`Escape`]), once for its life: a later note for
//! it changes nothing. The mark changes nothing the guest observes. It is counted, by the act
//! that noted it ([`ESCAPED_BY`]), with the escaped buffers made over a copy of their pages
//! ([`ESCAPED_COPIES`]) and the no-copy buffers made, which the escapes are a share of
//! ([`NO_COPY_BUFFERS`]), on the counts line (docs/conventions.md), and each act's
//! first escape is logged at info. A note for an object that is no such buffer is a bad
//! reference, and one for an object whose create the host refused is dropped, as any naming of
//! one is ([`super::refused`]).
//!
//! A note writes nothing into a recording (`REIMS_VGPU_RECORD`). rt answers each buffer's
//! `gpuAddress` at its make, so the recorder puts the buffer's one escape record there,
//! `m2v.bufferEscaped` `[0]`, a read of the address (its `MADE_ESCAPE_KIND`): a replay player
//! stops, typed, where a later write holds an address in the buffer.
//!
//! An escaped buffer over a copy of its pages is one the GPU may read through memory, with no
//! binding naming it, after the guest's CPU changed its pages. Metal requires a function's reach of
//! a buffer through memory to be made resident by its encoder (`useResource:usage:`), which names
//! it as a use. A platform that keeps copies of its own and syncs a copy only for the command
//! buffers that use it (the rt platform's `copied`) answers each buffer's copy
//! (`Buffer::escaped_copy`): the first note puts the buffer's copy on its context's escaped copies
//! ([`Context::escapes`]), and the buffer's drop takes it off ([`Listed`]). Each command buffer of
//! the context is handed them at its begin, before any encoder (`CommandBuffer::reaches_escaped`),
//! and each of its commits, and of its parts, brings up to date every copy they hold then, as for a
//! use: so a command buffer that reaches an escaped copy through its address alone reads the CPU's
//! writes made before its commit, and its writes there reach the pages at its completion. The
//! decoder also keeps each process's count of its live escaped buffers over a copy of their
//! read-only pages ([`Context::escaped_copies`]), and counts each command buffer begun of a process
//! that holds one ([`ESCAPED_COPY_COMMITS`]), the first logged at info. The tests pin the copy in
//! of such a copy.
//!
//! [`Context::escaped_copies`]: super::tables::Context::escaped_copies
//! [`Context::escapes`]: super::tables::Context::escapes

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use reims_vgpu_graphics::wire::RgfxBufferEscaped;
use reims_vgpu_vulkan::answer::{Counter, count_measure};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::{EscapedCopies, EscapedCopy};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::first_time;

use super::refused::Stage;
use super::tables::Entry;
use super::{DecodeError, GraphicsDecoder, ObjHandle, context_of, read};

/// The kinds a buffer's escape is counted as, by the act that noted it, at its
/// `RGFX_BUFFER_ESCAPED_*` value: the app's read of its `gpuAddress`, an argument encoder's write,
/// the app's read of a texture's `gpuResourceID`, a residency set's add. No degradation
/// (docs/graphics-kext/design.md, "A buffer's escaped identity").
pub(crate) const ESCAPED_BY: [&str; 4] = [
    "buffer-escaped-gpu-address",
    "buffer-escaped-argument-encoder",
    "buffer-escaped-resource-id",
    "buffer-escaped-residency-set",
];

/// The kind an escaped buffer made over a copy of its pages ([`NoCopy::ReadOnlyPages`]) is
/// counted as too, beside its act's. No degradation (docs/graphics-kext/design.md, "A buffer's
/// escaped identity").
pub(crate) const ESCAPED_COPIES: &str = "buffer-escaped-read-only-pages";

/// The kind each no-copy buffer made ([`Escape::made`]) is counted as: those the escapes are a
/// share of. No degradation (docs/graphics-kext/design.md, "A buffer's escaped identity").
pub(crate) const NO_COPY_BUFFERS: &str = "no-copy-buffers";

/// The kind each command buffer begun of a process that holds an escaped buffer over a copy of
/// its pages is counted as ([`GraphicsDecoder::escaped_copy_commit`]). No degradation
/// (docs/graphics-kext/design.md, "A buffer's escaped identity").
pub(crate) const ESCAPED_COPY_COMMITS: &str = "escaped-copy-commits";

/// The counter of [`ESCAPED_COPY_COMMITS`], counted at each command buffer begun with no lock
/// (`reims_vgpu_vulkan::answer::Counter`).
static ESCAPED_COPY_COMMITS_COUNTER: Counter = Counter::new(ESCAPED_COPY_COMMITS);

/// Whether this process logged an escape by each act of [`ESCAPED_BY`], at its index: the first
/// is logged, the rest counted.
static LOGGED: [AtomicBool; ESCAPED_BY.len()] =
    [const { AtomicBool::new(false) }; ESCAPED_BY.len()];

/// What a no-copy buffer lies over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoCopy {
    /// A block of the region's (`BUFFER_OVER_HOST_MEMORY`), in place.
    HostMemory,
    /// A pages block its process maps writable (`BUFFER_OVER_PAGES`), in place.
    Pages,
    /// A pages block its process maps read-only (`BUFFER_OVER_PAGES`): a copy of its pages on
    /// Linux and Windows, which read the block's view ([`super::surface_pages`]).
    ReadOnlyPages,
}

/// What a no-copy buffer's address was handed to with no note of the guest's ([`Escape::hand`]):
/// each a bit of [`Escape::handed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum HandedTo {
    /// A kernel that may keep the address of what it is bound.
    Kernel = 1,
    /// A draw whose functions may keep the address of what they are bound.
    Draw = 2,
    /// A command of an indirect command buffer, whose memory holds the address.
    Icb = 4,
    /// The guest itself: it placed the buffer at the address, or asked for a pages buffer's, which it
    /// keeps.
    Guest = 8,
}

/// The most pipelines whose answers a buffer waits to ask for ([`Handed::bound`]): one past them
/// asks the oldest's.
const MOST_ASKED: usize = 256;

/// What a no-copy buffer's address was ever handed to. A handle: its clones are the same buffer's.
///
/// A shader handed the address of a buffer it is bound holds it past its run only where it keeps
/// it, which its code tells (`kept_addresses`, the platform's pipelines'). The answer takes a look
/// at the code, and only a save needs it: a bind notes the pipeline and the slot, and the pipelines
/// are asked as a save looks at the buffer ([`Handed::ask`]). The buffer holds each such pipeline
/// until then, as the guest may let go of it.
#[derive(Clone, Default)]
pub(crate) struct Handed(Arc<Kept>);

#[derive(Default)]
struct Kept {
    /// What the address was handed to for good, as [`HandedTo`]'s bits.
    to: AtomicU8,
    /// The first slot whose function may have kept it.
    at: OnceLock<KeptAt>,
    /// The pipelines the buffer was bound with and that are not asked yet, by their numbers, which
    /// no two of the VM's have, and the function's stage.
    bound: Mutex<BTreeMap<(u64, Stage), Bound>>,
}

/// The slots of a pipeline's function a buffer was bound at: a bit each below 32, and the first of
/// 32 or more, which has no bit.
struct Bound {
    pipeline: u64,
    slots: u32,
    past: Option<u64>,
    keeper: Arc<dyn Keeper>,
}

/// A pipeline whose functions a buffer's address was handed to.
pub(crate) trait Keeper: Send + Sync {
    /// The buffer slots, a bit each, whose buffer's address the function of `stage` may keep. It
    /// may keep one of slot 32 or more only where every bit is set.
    fn kept_addresses(&self, stage: Stage) -> u32;
    /// Its functions' names, for a refused save's line.
    fn functions(&self) -> Vec<String>;
}

/// The slot whose function may have kept a buffer's address: of `stage`, at `index`, in the
/// pipeline `pipeline` of the functions `functions`; 0 where a command of an indirect command
/// buffer may have had it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KeptAt {
    pub(crate) stage: Stage,
    pub(crate) index: u64,
    pub(crate) pipeline: u64,
    pub(crate) functions: Vec<String>,
}

impl Handed {
    /// The buffer's address was handed to `to`, which holds it.
    fn hand(&self, to: HandedTo) {
        let bit = to as u8;
        if self.0.to.load(Ordering::Relaxed) & bit == 0 {
            self.0.to.fetch_or(bit, Ordering::Relaxed);
        }
    }

    /// The function at `at` may have kept the buffer's address: handed to a kernel or a draw, by
    /// the stage, whose other pipelines need no asking then, and the first such slot kept, for a
    /// refused save's line.
    pub(crate) fn kept(&self, at: KeptAt) {
        let to = handed_to(at.stage);
        self.hand(to);
        let _ = self.0.at.set(at);
        let asked = {
            let mut bound = self.0.bound.lock();
            let all = std::mem::take(&mut *bound);
            let (asked, rest): (BTreeMap<_, _>, BTreeMap<_, _>) =
                (all.into_iter()).partition(|((_, stage), _)| handed_to(*stage) == to);
            *bound = rest;
            asked
        };
        drop(asked);
    }

    /// The buffer is bound at slot `index` of `stage` with the pipeline `pipeline`, of the VM's
    /// number `number` for it: noted, for [`Self::ask`], with what `keeper` makes where it is the
    /// first such bind.
    pub(crate) fn bound(
        &self,
        (stage, index): (Stage, u64),
        (pipeline, number): (u64, u64),
        keeper: impl FnOnce() -> Arc<dyn Keeper>,
    ) {
        let slot = u32::try_from(index).ok().and_then(|i| 1u32.checked_shl(i));
        let past = slot.is_none().then_some(index);
        let slots = slot.unwrap_or(0);
        let oldest = {
            let mut bound = self.0.bound.lock();
            if let Some(noted) = bound.get_mut(&(number, stage)) {
                noted.slots |= slots;
                noted.past = noted.past.or(past);
                return;
            }
            let oldest = (bound.len() >= MOST_ASKED)
                .then(|| bound.pop_first())
                .flatten();
            let noted = Bound {
                pipeline,
                slots,
                past,
                keeper: keeper(),
            };
            bound.insert((number, stage), noted);
            oldest
        };
        if let Some(((_, stage), bound)) = oldest {
            self.ask_one(stage, &bound);
        }
    }

    /// Asks each pipeline the buffer was bound with, and not asked since, whether its function may
    /// have kept the buffer's address ([`Self::kept`]), and lets go of it.
    fn ask(&self) {
        let all = std::mem::take(&mut *self.0.bound.lock());
        for ((_, stage), bound) in &all {
            self.ask_one(*stage, bound);
        }
    }

    /// [`Self::ask`] of the pipeline of `bound`, bound for its function of `stage`.
    fn ask_one(&self, stage: Stage, bound: &Bound) {
        if self.to(handed_to(stage)) {
            return;
        }
        let may_keep = bound.keeper.kept_addresses(stage);
        let kept = bound.slots & may_keep;
        let index = if kept != 0 {
            Some(kept.trailing_zeros().into())
        } else {
            bound.past.filter(|_| may_keep == u32::MAX)
        };
        if let Some(index) = index {
            self.kept(KeptAt {
                stage,
                index,
                pipeline: bound.pipeline,
                functions: bound.keeper.functions(),
            });
        }
    }

    /// Whether the buffer's address was ever handed to `to` for good, the pipelines not asked yet
    /// aside.
    fn to(&self, to: HandedTo) -> bool {
        self.0.to.load(Ordering::Relaxed) & to as u8 != 0
    }
}

/// What a buffer slot of `stage` hands an address to.
pub(crate) fn handed_to(stage: Stage) -> HandedTo {
    if stage == Stage::Kernel {
        HandedTo::Kernel
    } else {
        HandedTo::Draw
    }
}

/// A no-copy buffer's escape: what it lies over, and whether the guest noted that its identity
/// escaped. Set once, never cleared.
pub(crate) struct Escape {
    over: NoCopy,
    escaped: AtomicBool,
    /// What it was ever handed to ([`Escape::hand`]): a shader may have stored the address it was
    /// given, and an indirect command buffer holds it, which no note tells.
    handed: Handed,
    /// Where it lies over a copy of its pages and escaped, its context's count of such buffers
    /// ([`super::tables::Context::escaped_copies`]), which it added itself to at its first note
    /// and leaves at its drop.
    copies: OnceLock<Arc<AtomicUsize>>,
    /// Where it lies over a copy the platform keeps (`Buffer::escaped_copy`) and escaped, that
    /// copy on its context's escaped copies, put on at its first note and taken off at its drop.
    listed: OnceLock<Listed>,
}

/// A copy the platform keeps on its process's escaped copies ([`EscapedCopies`]) for the life of
/// a buffer over it that escaped: put on at the escape, taken off at the drop.
struct Listed {
    escapes: EscapedCopies,
    copy: EscapedCopy,
}

impl Listed {
    /// `copy` put on `escapes` for a buffer over it that escaped.
    fn new(escapes: &EscapedCopies, copy: EscapedCopy) -> Self {
        escapes.add(&copy);
        Listed {
            escapes: escapes.clone(),
            copy,
        }
    }
}

impl Drop for Listed {
    /// The buffer gone: its copy off its process's escaped copies.
    fn drop(&mut self) {
        self.escapes.remove(&self.copy);
    }
}

impl Escape {
    /// A no-copy buffer made over `over`, whose identity has not escaped, counted among those
    /// made ([`NO_COPY_BUFFERS`]).
    pub(crate) fn made(over: NoCopy) -> Self {
        count_measure(NO_COPY_BUFFERS);
        Escape::of_managed(over)
    }

    /// That of a `Managed` buffer whose CPU copy is a no-copy buffer over `over`, which was counted
    /// itself. The guest posts no note of it (`BUFFER_ESCAPED`): it is told the buffer's address
    /// only where it asks ([`HandedTo::Guest`]).
    pub(crate) fn of_managed(over: NoCopy) -> Self {
        Escape {
            over,
            escaped: AtomicBool::new(false),
            handed: Handed::default(),
            copies: OnceLock::new(),
            listed: OnceLock::new(),
        }
    }

    /// What the buffer lies over.
    pub(crate) fn over(&self) -> NoCopy {
        self.over
    }

    /// The buffer's address was handed to `to`.
    pub(crate) fn hand(&self, to: HandedTo) {
        self.handed.hand(to);
    }

    /// The buffer's record of what its address was handed to, for a slot of `stage` it is bound
    /// at; `None` where such a slot's function kept the address for good before, as another adds
    /// nothing.
    pub(crate) fn handed_at(&self, stage: Stage) -> Option<Handed> {
        (!self.handed.to(handed_to(stage))).then(|| self.handed.clone())
    }

    /// The first slot whose function may have kept the buffer's address, of those the pipelines it
    /// was bound with answered.
    pub(crate) fn kept_at(&self) -> Option<&KeptAt> {
        self.handed.ask();
        self.handed.0.at.get()
    }

    /// Whether nothing holds the buffer's address: no note of the guest's says that it escaped, and
    /// it was handed to nothing that may have kept it, as the pipelines it was bound with answer
    /// now. A resumed VM's buffer may lie at another then.
    pub(crate) fn unheld(&self) -> bool {
        if self.escaped() {
            return false;
        }
        self.handed.ask();
        self.handed.0.to.load(Ordering::Relaxed) == 0
    }

    /// Whether the buffer's address was ever handed to `to`, where it may have been kept.
    pub(crate) fn handed(&self, to: HandedTo) -> bool {
        self.handed.ask();
        self.handed.to(to)
    }

    /// Whether the guest noted that the buffer's identity escaped.
    pub(crate) fn escaped(&self) -> bool {
        self.escaped.load(Ordering::Relaxed)
    }

    /// The guest's note that buffer `obj_id`'s identity escaped by the act at `act` of
    /// [`ESCAPED_BY`]: the first marks it, puts the platform's copy under it on its context's
    /// escaped copies where `listed` names both ([`Listed`]), and counts it, a buffer over a copy
    /// of its read-only pages added to `copies`, its context's count of those, and the first of its
    /// act in this process is logged; a later one changes nothing.
    fn note(
        &self,
        act: usize,
        obj_id: u64,
        copies: Option<Arc<AtomicUsize>>,
        listed: Option<(EscapedCopies, EscapedCopy)>,
    ) {
        if self.escaped.swap(true, Ordering::Relaxed) {
            return;
        }
        if let Some((escapes, copy)) = listed {
            let _ = self.listed.set(Listed::new(&escapes, copy));
        }
        count_measure(ESCAPED_BY[act]);
        if self.over == NoCopy::ReadOnlyPages {
            count_measure(ESCAPED_COPIES);
            if let Some(copies) = copies {
                copies.fetch_add(1, Ordering::Relaxed);
                let _ = self.copies.set(copies);
            }
        }
        if !LOGGED[act].swap(true, Ordering::Relaxed) {
            log::info!(
                "the identity of no-copy buffer {obj_id:#x}, over {:?}, left the guest's Metal \
                 with no message naming the buffer ({}): the host takes it as reachable through \
                 memory for its life (logged once per act, counted as {})",
                self.over,
                ESCAPED_BY[act],
                ESCAPED_BY[act]
            );
        }
    }
}

impl Drop for Escape {
    /// An escaped buffer over a copy of its pages leaves its context's count of them.
    fn drop(&mut self) {
        if let Some(copies) = self.copies.get() {
            copies.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl<P: Platform> GraphicsDecoder<P> {
    /// `BUFFER_ESCAPED`: the buffer it names marked escaped ([`Escape`]), once for its life. A
    /// message too short or of an act it does not know is malformed; an object the sender does
    /// not hold, or one that is no no-copy buffer, is a bad reference; and one whose create the
    /// host refused is named as such ([`super::refused`]) and nothing more.
    pub(super) fn buffer_escaped(&self, message: &[u8]) -> Result<(), DecodeError> {
        let Some(m) = read::<RgfxBufferEscaped>(message) else {
            return Err(DecodeError::Malformed);
        };
        let Some(act) = usize::try_from(m.kind)
            .ok()
            .filter(|&a| a < ESCAPED_BY.len())
        else {
            return Err(DecodeError::Malformed);
        };
        if let Some(Entry {
            handle: ObjHandle::Late(late),
            record,
            ..
        }) = self.entry_unforced(m.obj_id)
            && late.escaped(act)
        {
            // The object made again after a load is as escaped as this one (`super::record`).
            if let Some(record) = record {
                record.change(message);
            }
            return Ok(());
        }
        match self.entry(m.obj_id) {
            Some(Entry {
                handle: ObjHandle::Refused(refused),
                ..
            }) => {
                refused.used(m.obj_id);
                Ok(())
            }
            Some(
                entry @ Entry {
                    handle: ObjHandle::Buffer(_),
                    escape: Some(escape),
                    managed: None,
                    record,
                    ..
                },
            ) => {
                // The object made again after a load is as escaped as this one (`super::record`).
                if let Some(record) = record
                    && !escape.escaped()
                {
                    record.change(message);
                }
                self.note_escaped(act, m.obj_id, entry);
                Ok(())
            }
            _ => Err(DecodeError::BadReference),
        }
    }

    /// Notes that the identity of the no-copy buffer of `entry`, which `obj_id` names, escaped by
    /// the act at `act` of [`ESCAPED_BY`] ([`Escape::note`]); nothing for any other entry.
    pub(super) fn note_escaped(&self, act: usize, obj_id: u64, entry: &Entry<P>) {
        let (ObjHandle::Buffer(buffer), Some(escape)) = (&entry.handle, &entry.escape) else {
            return;
        };
        let copies = self.escaped_copies(context_of(obj_id), Arc::clone);
        let listed = buffer.escaped_copy().and_then(|copy| {
            let context = self.context_state(context_of(obj_id))?;
            Some((context.escapes.clone(), copy))
        });
        escape.note(act, obj_id, copies, listed);
    }

    /// What `f` answers of context `context`'s count of its live escaped copies ([`Escape`]),
    /// where the message holds a view of its table: it does once it named an object of it.
    fn escaped_copies<T>(&self, context: u32, f: impl FnOnce(&Arc<AtomicUsize>) -> T) -> Option<T> {
        let views = self.views.borrow();
        let view = views.iter().find(|v| v.context().id == context)?;
        Some(f(&view.context().escaped_copies))
    }

    /// The escaped copies of context `context` ([`super::tables::Context::escapes`]), where it
    /// has a state, for a command buffer of it begun to sync at its commits
    /// (`CommandBuffer::reaches_escaped`).
    pub(super) fn escapes(&self, context: u32) -> Option<EscapedCopies> {
        Some(self.context_state(context)?.escapes.clone())
    }

    /// A command buffer of context `context` begun, once it named the buffer's queue: counted
    /// ([`ESCAPED_COPY_COMMITS`]) where the context holds an escaped buffer over a copy of its
    /// read-only pages, the first logged.
    pub(super) fn escaped_copy_commit(&self, context: u32) {
        let held = self.escaped_copies(context, |copies| copies.load(Ordering::Relaxed));
        let Some(held @ 1..) = held else {
            return;
        };
        ESCAPED_COPY_COMMITS_COUNTER.count();
        if first_time!() {
            log::info!(
                "a command buffer of context {context}, which holds {held} escaped no-copy \
                 buffers over a copy of their pages, begun: its commits bring the copies up to \
                 date (logged once, counted as {})",
                ESCAPED_COPY_COMMITS
            );
        }
    }

    /// The escape of the no-copy buffer `obj_id` names, where the sender holds one (for the
    /// tests).
    #[cfg(test)]
    pub(super) fn escape_of(&self, obj_id: u64) -> Option<&Escape> {
        self.entry(obj_id).and_then(|e| e.escape.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_graphics::ops::{RGFX_COMMAND_BUFFER_OPS_OFFSET, RgfxCommandBuffer};
    use reims_vgpu_graphics::wire::{
        RGFX_BUFFER_ESCAPED_ARGUMENT_ENCODER, RGFX_BUFFER_ESCAPED_GPU_ADDRESS,
        RGFX_BUFFER_ESCAPED_RESIDENCY_SET, RGFX_BUFFER_ESCAPED_RESOURCE_ID, RGFX_CMD_BUFFER_CREATE,
        RGFX_CMD_BUFFER_ESCAPED, RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CMD_BUFFER_OVER_PAGES,
        RGFX_CMD_COMMAND_BUFFER, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_QUEUE_CREATE, RGFX_STATUS_OK,
        RGFX_SURFACE_PAGES_PRIVATE, RGFX_SURFACE_PAGES_READ_ONLY, RgfxBufferCreate,
        RgfxBufferOverHostMemory, RgfxBufferOverPages, RgfxMsgHeader, RgfxObjectDestroy,
        RgfxQueueCreate,
    };
    use zerocopy::IntoBytes;

    use super::super::surface_pages::READ_ONLY_OPTION;
    use super::super::surface_pages::tests::{BLOCK, Rig, rig};
    use super::*;
    use crate::platform::{ApiPlatform, counted};

    fn header(r#type: u32) -> RgfxMsgHeader {
        RgfxMsgHeader::of(r#type, 0, 0)
    }

    /// A `BUFFER_ESCAPED` of `obj_id` by the act `kind`, carried out.
    fn note(r: &mut Rig, obj_id: u64, kind: u32) -> Result<(), DecodeError> {
        let m = RgfxBufferEscaped {
            header: header(RGFX_CMD_BUFFER_ESCAPED),
            obj_id,
            kind,
            reserved_1c: 0,
        };
        r.dec.decode(&r.device, m.as_bytes()).unwrap()
    }

    /// A `BUFFER_OVER_HOST_MEMORY` of `obj_id`, a page at region offset `at`, of `options`.
    fn host_memory(r: &mut Rig, obj_id: u64, at: u64, options: u32) -> Result<(), DecodeError> {
        let m = RgfxBufferOverHostMemory {
            header: header(RGFX_CMD_BUFFER_OVER_HOST_MEMORY),
            obj_id,
            region_offset: at,
            length: r.page,
            options,
            ..RgfxBufferOverHostMemory::default()
        };
        r.dec.decode(&r.device, m.as_bytes()).unwrap()
    }

    /// The counts of every kind this module counts: [`ESCAPED_BY`]'s, then [`ESCAPED_COPIES`]'s
    /// and [`NO_COPY_BUFFERS`]'.
    fn counts() -> [u64; 6] {
        let mut all = [0; 6];
        for (n, code) in all.iter_mut().zip(
            ESCAPED_BY
                .iter()
                .copied()
                .chain([ESCAPED_COPIES, NO_COPY_BUFFERS]),
        ) {
            *n = counted(code);
        }
        all
    }

    /// The three kinds of no-copy buffer, each made and counted, and each act's note: the first
    /// for a buffer marks it escaped and counts its act (an escaped one over a copy of its pages
    /// counted as one too), and a later note for it, by any act, changes nothing
    #[test]
    fn a_note_marks_a_no_copy_buffer_escaped_once_by_its_act() {
        let mut r = rig(16);
        let page = r.page;
        let writable = BLOCK + 0x8000;
        let in_region = BLOCK + 0x20000;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 4)], 4 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        assert_eq!(
            r.pages_flagged(writable, 0, &[(8, 4)], 4 * page, read_only),
            RGFX_STATUS_OK
        );
        let before = counts();
        assert_eq!(r.pages_buffer_of(10, 0, BLOCK, 0, page, 0), Ok(()));
        assert_eq!(
            r.pages_buffer_of(11, 0, writable, 0, page, READ_ONLY_OPTION),
            Ok(())
        );
        assert_eq!(host_memory(&mut r, 12, in_region, 0), Ok(()));
        assert_eq!(r.pages_buffer_of(13, 0, BLOCK, page, page, 0), Ok(()));
        let made = counts();
        assert_eq!(made[5], before[5] + 4, "four no-copy buffers made");
        assert_eq!(made[..5], before[..5], "none escaped");
        let over = |r: &Rig, obj_id| r.dec.escape_of(obj_id).map(Escape::over);
        assert_eq!(over(&r, 10), Some(NoCopy::Pages));
        assert_eq!(over(&r, 11), Some(NoCopy::ReadOnlyPages));
        assert_eq!(over(&r, 12), Some(NoCopy::HostMemory));
        let escaped = |r: &Rig, obj_id| r.dec.escape_of(obj_id).is_some_and(Escape::escaped);
        assert!(!(10..14).any(|id| escaped(&r, id)));

        let acts = [
            (10, RGFX_BUFFER_ESCAPED_GPU_ADDRESS),
            (11, RGFX_BUFFER_ESCAPED_RESIDENCY_SET),
            (12, RGFX_BUFFER_ESCAPED_RESOURCE_ID),
            (13, RGFX_BUFFER_ESCAPED_ARGUMENT_ENCODER),
        ];
        for (obj_id, kind) in acts {
            assert_eq!(note(&mut r, obj_id, kind), Ok(()));
            assert!(escaped(&r, obj_id));
        }
        let noted = counts();
        let one_each: Vec<u64> = (0..4).map(|i| noted[i] - made[i]).collect();
        assert_eq!(one_each, [1, 1, 1, 1], "one of each act");
        assert_eq!(noted[4], made[4] + 1, "the copy's escape");
        assert_eq!(noted[5], made[5]);

        // A repeat, by its act or another, changes nothing.
        for (obj_id, _) in acts {
            for kind in 0..4 {
                assert_eq!(note(&mut r, obj_id, kind), Ok(()));
            }
        }
        assert_eq!(counts(), noted);
    }

    /// A refused snapshot's census counts the no-copy buffers, those that escaped, those bound at
    /// a buffer slot by the encoders that bound them, and those an indirect command buffer's
    /// commands name, each once however often it was; one handed to nothing is counted as a
    /// no-copy buffer alone
    #[test]
    fn the_census_counts_no_copy_buffers_by_what_was_handed_them() {
        use super::super::refused::Stage;

        let mut r = rig(16);
        let page = r.page;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 4)], 4 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        for (obj_id, at) in [(10, 0), (11, page), (12, 2 * page), (13, 3 * page)] {
            assert_eq!(r.pages_buffer_of(obj_id, 0, BLOCK, at, page, 0), Ok(()));
        }
        assert_eq!(note(&mut r, 10, RGFX_BUFFER_ESCAPED_GPU_ADDRESS), Ok(()));
        for (stage, obj_id) in [
            (Stage::Kernel, 10),
            (Stage::Kernel, 10),
            (Stage::Vertex, 11),
            (Stage::Kernel, 12),
            (Stage::Fragment, 12),
        ] {
            assert!(r.dec.slot_buffer((stage, 0), obj_id).unwrap().is_some());
        }
        for obj_id in [12, 13, 13] {
            assert!(r.dec.icb_buffer(obj_id).unwrap().is_some());
        }
        let (census, _) = r.dec.held_for_snapshot();
        assert_eq!(census.objects(), 4);
        let said = census.to_string();
        assert!(
            said.ends_with(
                "1 escaped no-copy buffer, 4 no-copy buffer, \
                 1 no-copy buffer a draw alone was bound, \
                 1 no-copy buffer a kernel alone was bound, \
                 1 no-copy buffer a kernel and a draw were bound, \
                 2 no-copy buffer an indirect command buffer names"
            ),
            "{said}"
        );
    }

    /// A pipeline that answers `.0`, and counts how often it was asked at `.1`.
    struct Answers(u32, Arc<AtomicUsize>);

    impl Keeper for Answers {
        fn kept_addresses(&self, _stage: Stage) -> u32 {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0
        }

        fn functions(&self) -> Vec<String> {
            vec!["f".to_owned()]
        }
    }

    /// An address a function of one stage may have kept is held for its kind of encoder, whose
    /// other pipelines are not asked; the first slot kept is told of. A slot past the answer's
    /// bits is held where the answer has every bit set, and by no other answer
    #[test]
    fn an_address_is_held_by_the_first_function_that_may_keep_it() {
        let asked = Arc::new(AtomicUsize::new(0));
        let keeper = |kept| {
            let answers = Answers(kept, Arc::clone(&asked));
            move || Arc::new(answers) as Arc<dyn Keeper>
        };
        let escape = Escape::made(NoCopy::Pages);
        let handed = escape.handed_at(Stage::Vertex).unwrap();
        handed.bound((Stage::Vertex, 3), (7, 1), keeper(1 << 4));
        handed.bound((Stage::Fragment, 1), (8, 2), keeper(0b110));
        handed.bound((Stage::Fragment, 2), (8, 2), || {
            unreachable!("noted before")
        });
        handed.bound((Stage::Vertex, 0), (9, 3), keeper(1));
        handed.bound((Stage::Kernel, 0), (10, 4), keeper(0));
        assert_eq!(asked.load(Ordering::Relaxed), 0);
        assert!(!escape.unheld());
        assert_eq!(asked.load(Ordering::Relaxed), 3, "not the third draw's");
        let at = KeptAt {
            stage: Stage::Fragment,
            index: 1,
            pipeline: 8,
            functions: vec!["f".to_owned()],
        };
        assert_eq!(escape.kept_at(), Some(&at));
        assert!(escape.handed(HandedTo::Draw) && !escape.handed(HandedTo::Kernel));
        assert!(escape.handed_at(Stage::Vertex).is_none());
        assert!(escape.handed_at(Stage::Kernel).is_some());

        for (kept, at) in [(u32::MAX, Some(40)), (u32::MAX - 1, None)] {
            let escape = Escape::made(NoCopy::Pages);
            let handed = escape.handed_at(Stage::Kernel).unwrap();
            handed.bound((Stage::Kernel, 40), (7, 1), keeper(kept));
            handed.bound((Stage::Kernel, 32), (7, 1), || unreachable!("noted before"));
            assert_eq!(escape.unheld(), at.is_none());
            assert_eq!(escape.kept_at().map(|at| at.index), at);
        }
    }

    /// A buffer bound with more pipelines than it waits to ask asks the oldest made as each comes,
    /// and holds no more of them
    #[test]
    fn a_buffer_bound_with_many_pipelines_asks_the_oldest() {
        let asked = Arc::new(AtomicUsize::new(0));
        let escape = Escape::made(NoCopy::Pages);
        let handed = escape.handed_at(Stage::Vertex).unwrap();
        let most = MOST_ASKED as u64;
        for number in 0..most + 3 {
            handed.bound((Stage::Vertex, 0), (number, number), || {
                Arc::new(Answers(0, Arc::clone(&asked)))
            });
        }
        assert_eq!(asked.load(Ordering::Relaxed), 3);
        assert_eq!(Arc::strong_count(&asked), MOST_ASKED + 1);
        assert!(escape.unheld());
        assert_eq!(asked.load(Ordering::Relaxed), MOST_ASKED + 3);
        assert_eq!(Arc::strong_count(&asked), 1, "each let go of");
    }

    /// A draw the walk sends together with those beside it hands its vertex buffer to a draw, as
    /// the draw's `SET_VERTEX_BUFFER` alone does
    #[test]
    fn a_draw_sent_together_hands_its_buffer_to_a_draw() {
        use reims_vgpu_graphics::ops::RgfxOpHeader;
        use reims_vgpu_graphics::ops::render::{
            RGFX_OP_RENDER_DRAW_PRIMITIVES, RGFX_OP_RENDER_SET_VERTEX_BUFFER, RgfxOpDrawPrimitives,
            RgfxOpSetBuffer,
        };

        let mut r = rig(16);
        let page = r.page;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 4)], 4 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        assert_eq!(r.pages_buffer_of(10, 0, BLOCK, 0, page, 0), Ok(()));
        let op = |tag, body: &[u8]| {
            let header = RgfxOpHeader {
                tag,
                flags: 0,
                len: 8 + body.len() as u32,
            };
            [header.as_bytes(), body].concat()
        };
        let bind = RgfxOpSetBuffer {
            buffer_obj_id: 10,
            offset: 0,
            index: 0,
        };
        let draw = RgfxOpDrawPrimitives {
            primitive_type: 3,
            vertex_start: 0,
            vertex_count: 3,
        };
        let ops = [
            op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, bind.as_bytes()),
            op(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes()),
        ]
        .concat();
        assert!(r.dec.vertex_draw(&ops).is_some());
        let handed = |to| r.dec.escape_of(10).is_some_and(|e| e.handed(to));
        assert!(handed(HandedTo::Draw));
        assert!(!handed(HandedTo::Kernel));
    }

    /// A note for an id the sender holds no object under, or for an object that is no no-copy
    /// buffer (a device buffer, a `Managed` one over host memory), is a bad reference; one too
    /// short, or of an act the host does not know, is malformed; none marks or counts anything,
    /// and none kills the decoder
    #[test]
    fn a_note_for_no_no_copy_buffer_is_a_bad_reference() {
        let mut r = rig(16);
        let device_buffer = RgfxBufferCreate {
            header: header(RGFX_CMD_BUFFER_CREATE),
            obj_id: 20,
            length: 0x1000,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(
            r.dec.decode(&r.device, device_buffer.as_bytes()).unwrap(),
            Ok(())
        );
        // Bits 4 and 5 of the options: Managed.
        let managed = 1 << 4;
        assert_eq!(host_memory(&mut r, 21, BLOCK + 0x20000, managed), Ok(()));
        assert_eq!(host_memory(&mut r, 22, BLOCK + 0x30000, 0), Ok(()));
        let before = counts();
        for obj_id in [20, 21, 0x99] {
            assert_eq!(
                note(&mut r, obj_id, RGFX_BUFFER_ESCAPED_GPU_ADDRESS),
                Err(DecodeError::BadReference),
                "object {obj_id:#x}"
            );
        }
        assert_eq!(note(&mut r, 22, 4), Err(DecodeError::Malformed));
        let whole = RgfxBufferEscaped {
            header: header(RGFX_CMD_BUFFER_ESCAPED),
            obj_id: 22,
            ..RgfxBufferEscaped::default()
        };
        let short = &whole.as_bytes()[..size_of::<RgfxBufferEscaped>() - 4];
        assert_eq!(
            r.dec.decode(&r.device, short).unwrap(),
            Err(DecodeError::Malformed)
        );
        assert_eq!(counts(), before);
        assert!(!r.dec.escape_of(22).is_some_and(Escape::escaped));
        assert_eq!(note(&mut r, 22, RGFX_BUFFER_ESCAPED_GPU_ADDRESS), Ok(()));
        assert!(r.dec.escape_of(22).is_some_and(Escape::escaped));
    }

    /// A note for a no-copy buffer whose create the host refused names the refused object, as
    /// any naming of one does, and is carried out: nothing is marked or counted
    #[test]
    fn a_note_for_a_refused_no_copy_buffer_is_dropped() {
        let mut r = rig(16);
        let page = r.page;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 4)], 4 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        // Past the block's view: refused, and its id stands for the refused buffer.
        let past = RgfxBufferOverPages {
            header: header(RGFX_CMD_BUFFER_OVER_PAGES),
            obj_id: 30,
            block_offset: BLOCK,
            block_size: 0x2000,
            length: 8 * page,
            ..RgfxBufferOverPages::default()
        };
        assert_eq!(
            r.dec.decode_refusing(&r.device, past.as_bytes()).unwrap(),
            Err(DecodeError::Refused)
        );
        let before = counts();
        assert_eq!(note(&mut r, 30, RGFX_BUFFER_ESCAPED_GPU_ADDRESS), Ok(()));
        assert_eq!(counts(), before);
        assert!(r.dec.escape_of(30).is_none());
    }

    /// A `QUEUE_CREATE` of queue 1, carried out.
    fn queue(r: &mut Rig) {
        let m = RgfxQueueCreate {
            header: header(RGFX_CMD_QUEUE_CREATE),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
    }

    /// An empty `COMMAND_BUFFER` `cb_obj_id` of queue 1, carried out.
    fn commit(r: &mut Rig, cb_obj_id: u64) {
        let m = RgfxCommandBuffer {
            header: RgfxMsgHeader::of(
                RGFX_CMD_COMMAND_BUFFER,
                RGFX_COMMAND_BUFFER_OPS_OFFSET as usize,
                cb_obj_id,
            ),
            queue_obj_id: 1,
            cb_obj_id,
            op_bytes: 0,
        };
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
    }

    /// Each command buffer begun of a process that holds an escaped buffer over a copy of its
    /// pages is counted, and only while it holds one: none before the copy's note, none for an
    /// escaped buffer over pages in place, and none once the copy is destroyed
    #[test]
    fn a_command_buffer_of_a_process_holding_an_escaped_copy_is_counted() {
        let mut r = rig(16);
        let page = r.page;
        let copied = BLOCK + 0x8000;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 4)], 4 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        assert_eq!(
            r.pages_flagged(copied, 0, &[(8, 4)], 4 * page, read_only),
            RGFX_STATUS_OK
        );
        queue(&mut r);
        assert_eq!(r.pages_buffer_of(10, 0, BLOCK, 0, page, 0), Ok(()));
        assert_eq!(
            r.pages_buffer_of(11, 0, copied, 0, page, READ_ONLY_OPTION),
            Ok(())
        );
        // Two command buffers from `first`: the count after.
        let two = |r: &mut Rig, first: u64| {
            commit(r, first);
            commit(r, first + 1);
            counted(ESCAPED_COPY_COMMITS)
        };
        let before = counted(ESCAPED_COPY_COMMITS);
        assert_eq!(two(&mut r, 20), before, "nothing escaped");
        assert_eq!(note(&mut r, 10, RGFX_BUFFER_ESCAPED_GPU_ADDRESS), Ok(()));
        assert_eq!(two(&mut r, 22), before, "escaped in place");
        assert_eq!(
            note(&mut r, 11, RGFX_BUFFER_ESCAPED_ARGUMENT_ENCODER),
            Ok(())
        );
        assert_eq!(two(&mut r, 24), before + 2, "the copy escaped");
        let destroy = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id: 11,
        };
        assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        assert_eq!(two(&mut r, 26), before + 2, "the copy destroyed");
    }

    /// On `P`, whose platform keeps copies of its own (the rt platform's), a buffer over a copy of
    /// its read-only pages whose identity escaped (an argument encoder's write of its address): the
    /// note puts the copy on its context's escaped copies, which the decoder's begin hands each
    /// command buffer of the context (`CommandBuffer::reaches_escaped`), and the copy comes off at
    /// the buffer's destroy. No kernel reads the copy here: rt reaches no copy a command buffer
    /// leaves undeclared (its translator lowers no address a function loads, and a texture over the
    /// copy is an image of its own that rt fills only before the submissions that use it), and the
    /// rt platform's
    /// `an_escaped_copy_no_encoder_names_is_synced_at_its_process_s_commits_on_vulkan` holds the
    /// sync.
    fn an_escaped_copy_over_read_only_pages<P: ApiPlatform>() {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_SURFACE_PAGES, RGFX_CURSOR_SPAN, RgfxPageRun, RgfxSurfacePages,
        };
        use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;

        use super::super::surface_pages::guest_ram::{RAM, guest_ram};

        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let page = platform.vm().page_size().max(4096);
        // The guest's RAM, mapped until it and the last lease on it, which the decoder, its
        // views and the platform's imports hold, have gone.
        let ram = guest_ram(16 * page, true);
        let lease = ram.lease(platform.guest_memory(&ram.map));
        let core =
            CoreMemoryMap::new(Arc::clone(&platform), &ram.map.to_core()).expect("a memory map");
        let size = BLOCK + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(crate::platform::test_region(&*platform, size as usize));
        let mut dec = GraphicsDecoder::<P>::new(Arc::clone(&platform), region);
        dec.set_guest_memory(core, lease);
        assert!(
            dec.surface_pages_available(),
            "no views of guest RAM on a host page of {page:#x}"
        );

        let blocks = RgfxSurfacePages {
            header: header(RGFX_CMD_SURFACE_PAGES),
            context: 0,
            run_count: 1,
            block_offset: BLOCK,
            block_size: 0x2000,
            runs_offset: BLOCK + 0x1000,
            length: page,
        };
        let runs = [RgfxPageRun {
            address: RAM + 3 * page,
            length: page,
        }];
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        assert_eq!(
            dec.surface_pages(&device, &blocks, &runs, read_only),
            RGFX_STATUS_OK
        );
        let over = RgfxBufferOverPages {
            header: header(RGFX_CMD_BUFFER_OVER_PAGES),
            obj_id: 10,
            block_offset: BLOCK,
            block_size: 0x2000,
            length: page,
            options: READ_ONLY_OPTION,
            ..RgfxBufferOverPages::default()
        };
        assert_eq!(dec.decode(&device, over.as_bytes()).unwrap(), Ok(()));
        let note = RgfxBufferEscaped {
            header: header(RGFX_CMD_BUFFER_ESCAPED),
            obj_id: 10,
            kind: RGFX_BUFFER_ESCAPED_ARGUMENT_ENCODER,
            reserved_1c: 0,
        };
        assert_eq!(dec.decode(&device, note.as_bytes()).unwrap(), Ok(()));
        assert_eq!(
            dec.escape_of(10).map(|e| (e.over(), e.escaped())),
            Some((NoCopy::ReadOnlyPages, true))
        );
        let listed = |dec: &GraphicsDecoder<P>| dec.escapes(0).map(|escapes| escapes.len());
        assert_eq!(listed(&dec), Some(1), "the copy listed");
        let destroy = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id: 10,
        };
        assert_eq!(dec.decode(&device, destroy.as_bytes()).unwrap(), Ok(()));
        assert_eq!(listed(&dec), Some(0), "the copy off at the destroy");
    }

    /// [`an_escaped_copy_over_read_only_pages`] on the rt platform, which keeps copies of its own
    /// and syncs an escaped one at each commit of its process: the decoder lists the copy until
    /// the buffer's destroy.
    #[test]
    fn on_vulkan_rt_lists_an_escaped_copy_until_its_destroy() {
        use reims_vgpu_vulkan::RtPlatform;
        an_escaped_copy_over_read_only_pages::<RtPlatform>();
    }

    /// The pages blocks [`no_copy_memory_over_pages_lies_over_the_guests_bytes`] makes its no-copy
    /// memory over.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Runs {
        /// A buffer's (`BUFFER_OVER_PAGES`, an app's `newBufferWithBytesNoCopy`), of one run.
        One,
        /// Blocks of two runs, in their views: a buffer's, and an indirect command buffer's slots
        /// (`ICB_SLOTS_IN_PAGES`).
        Two,
    }

    /// On `P`, under the lease of the guest's RAM the platform gives a graphics device
    /// (`ApiPlatform::guest_memory`), the no-copy memory an app makes over its own pages, which its
    /// process maps writable, in pages blocks of `runs` ([`Runs`]), is made and lies over the
    /// guest's pages in place, as on a Mac, where it is the app's own memory. A blit out of the
    /// buffer over a block reads what the guest's CPU wrote there, before and after a later CPU
    /// write, and the guest's CPU reads what a blit wrote into it. An indirect command buffer's
    /// slots lie in their block's view, over the guest's pages, both ways.
    fn no_copy_memory_over_pages_lies_over_the_guests_bytes<P: ApiPlatform>(runs: Runs) {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_SURFACE_PAGES, RGFX_CURSOR_SPAN, RgfxPageRun, RgfxSurfacePages,
        };
        use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;
        use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

        use super::super::surface_pages::guest_ram::{RAM, guest_ram};

        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let page = platform.vm().page_size().max(4096);
        // The guest's RAM, mapped until it and the last lease on it, which the decoder, its
        // views and the platform's imports hold, have gone.
        let ram = guest_ram(64 * page, true);
        let lease = ram.lease(platform.guest_memory(&ram.map));
        let core =
            CoreMemoryMap::new(Arc::clone(&platform), &ram.map.to_core()).expect("a memory map");
        let size = BLOCK + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(crate::platform::test_region(&*platform, size as usize));
        let mut dec = GraphicsDecoder::<P>::new(Arc::clone(&platform), region);
        dec.set_guest_memory(core, lease);
        assert!(
            dec.surface_pages_available(),
            "no views of guest RAM on a host page of {page:#x}"
        );
        // The pages block at `block` of `runs`, given as (page, pages) of the RAM.
        let pages = |dec: &GraphicsDecoder<P>, block: u64, runs: &[(u64, u64)]| {
            let runs: Vec<RgfxPageRun> = (runs.iter())
                .map(|&(first, count)| RgfxPageRun {
                    address: RAM + first * page,
                    length: count * page,
                })
                .collect();
            let blocks = RgfxSurfacePages {
                header: header(RGFX_CMD_SURFACE_PAGES),
                context: 0,
                run_count: runs.len() as u32,
                block_offset: block,
                block_size: 0x2000,
                runs_offset: block + 0x1000,
                length: runs.iter().map(|r| r.length).sum(),
            };
            let flags = RGFX_SURFACE_PAGES_PRIVATE;
            assert_eq!(
                dec.surface_pages(&device, &blocks, &runs, flags),
                RGFX_STATUS_OK
            );
        };
        // The buffer's block, and an indirect command buffer's slots'.
        let (over, slots) = (BLOCK, BLOCK + 0x2000);
        // The page of the RAM the buffer's bytes begin at, and its runs.
        let (first, runs_of) = match runs {
            Runs::One => (3, vec![(3, 1)]),
            Runs::Two => (16, vec![(16, 1), (24, 1)]),
        };
        pages(&dec, over, &runs_of);
        let buffer_over = RgfxBufferOverPages {
            header: header(RGFX_CMD_BUFFER_OVER_PAGES),
            obj_id: 10,
            block_offset: over,
            block_size: 0x2000,
            length: runs_of.len() as u64 * page,
            ..RgfxBufferOverPages::default()
        };
        assert_eq!(
            dec.decode(&device, buffer_over.as_bytes()).unwrap(),
            Ok(()),
            "the no-copy buffer over the guest's pages is made"
        );
        assert_eq!(
            dec.escape_of(10).map(|e| e.over()),
            Some(NoCopy::Pages),
            "in place"
        );
        if runs == Runs::Two {
            pages(&dec, slots, &[(32, 1), (40, 1)]);
            // The indirect command buffer's slots in their pages block of two runs, which the
            // host reads and writes in place (`ICB_SLOTS_IN_PAGES`), in the block's view.
            let own = (dec.own_pages(&device, slots, 0x2000)).expect("the slots' pages");
            let view = own.at().as_ptr::<u32>();
            // SAFETY: the first words of pages 32 and 40 of the RAM's 64, which `ram` keeps
            // mapped, and of the view's two pages, which `own` keeps mapped, used while no command
            // runs.
            unsafe {
                let (first, second) = (
                    ram.at.add((32 * page) as usize),
                    ram.at.add((40 * page) as usize),
                );
                first.cast::<u32>().write_volatile(0x4444_4444);
                assert_eq!(
                    view.read_volatile(),
                    0x4444_4444,
                    "the guest's write, in the slots"
                );
                view.add((page / 4) as usize).write_volatile(0x5555_5555);
                assert_eq!(
                    second.cast::<u32>().read_volatile(),
                    0x5555_5555,
                    "the host's write, in the guest's second run"
                );
            }
        }

        let shared = |length: u64| device.new_buffer_of_length(length, 0).unwrap();
        let queue = device.new_command_queue().unwrap();
        // A blit of `size` bytes from `from` at `from_at` into `to` at `to_at`, waited for.
        let copy = |from: &P::Buffer, from_at: u64, to: &P::Buffer, to_at: u64, size: u64| {
            let cb = queue.command_buffer().unwrap();
            let blit = cb.blit_encoder().unwrap();
            let cmd = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: from_at,
                destination_buffer: Some(to),
                destination_offset: to_at,
                size,
            };
            blit.encode(cmd).go_on();
            blit.encode(BlitCmd::EndEncoding).go_on();
            cb.commit().unwrap();
            cb.wait_until_completed();
            assert!(cb.error().is_none(), "{:?}", cb.error());
        };
        let (out, input) = (shared(4), shared(4));
        const OLD: u32 = 0x1111_1111;
        const NEW: u32 = 0x2222_2222;
        const GPU: u32 = 0x3333_3333;
        // SAFETY: a Shared buffer of 4 bytes, which no command uses yet.
        unsafe { input.contents().as_ptr::<u32>().write(GPU) };
        let Some(ObjHandle::Buffer(buffer)) = dec.object(10) else {
            panic!("no buffer 10");
        };
        // SAFETY: `first` pages into the RAM's `64 * page` bytes, which `ram` keeps mapped.
        let words = unsafe { ram.at.add((first * page) as usize).cast::<u32>() };
        let write = |at: usize, value: u32| {
            // SAFETY: a word of the buffer's pages, written while no command runs.
            unsafe { words.add(at).write_volatile(value) }
        };
        // SAFETY: a word of the buffer's pages, read while no command runs.
        let read = |at: usize| unsafe { words.add(at).read_volatile() };
        write(0, OLD);
        write(2, 0);
        // The buffer's first word, as a blit out of it reads it.
        let gpu_read = || {
            copy(buffer, 0, &out, 0, 4);
            // SAFETY: a Shared buffer's first word, read after the blit completed.
            unsafe { out.contents().as_ptr::<u32>().read() }
        };
        assert_eq!(gpu_read(), OLD, "before the CPU's write");
        write(0, NEW);
        assert_eq!(gpu_read(), NEW, "after the CPU's write");
        copy(&input, 0, buffer, 8, 4);
        assert_eq!(read(2), GPU, "the GPU's write, in the guest's pages");
    }

    /// [`no_copy_memory_over_pages_lies_over_the_guests_bytes`] on the rt platform, in blocks of
    /// one run. Its views of the guest's pages, and its imports of them where the GPU takes no
    /// pointer to them, need the lease of its RAM: without it the buffer is refused, and an app's
    /// CPU-drawn content in its own memory (images, glyphs) never reaches the GPU.
    #[test]
    fn on_vulkan_rt_s_no_copy_memory_over_one_run_lies_over_the_guests_bytes() {
        use reims_vgpu_vulkan::RtPlatform;
        no_copy_memory_over_pages_lies_over_the_guests_bytes::<RtPlatform>(Runs::One);
    }

    /// [`no_copy_memory_over_pages_lies_over_the_guests_bytes`] on the rt platform, in blocks of
    /// two runs, whose views are not the guest's RAM itself.
    #[test]
    fn on_vulkan_rt_s_no_copy_memory_over_two_runs_lies_over_the_guests_bytes() {
        use reims_vgpu_vulkan::RtPlatform;
        no_copy_memory_over_pages_lies_over_the_guests_bytes::<RtPlatform>(Runs::Two);
    }

    /// The marker that makes a run of [`on_vulkan_a_recording_holds_each_rt_buffers_escape_from_its_make`]
    /// the child, which records.
    const RECORD_CHILD: &str = "REIMS_VGPU_ESCAPE_RECORD_CHILD";

    /// With the process recording on the rt platform, each buffer rt makes, no-copy or the
    /// device's, holds one `m2v.bufferEscaped` record, `[0]`, from its make, where rt answers its
    /// `gpuAddress`; the guest's notes for it, by any act, a note for a buffer whose create the
    /// host refused (of 0 bytes, which Metal answers nil for), and a bad reference (a device
    /// buffer, an id the sender holds no object under) write none. The recorder is the process's,
    /// so the test runs in a child of its own, recording into a scratch directory.
    #[test]
    fn on_vulkan_a_recording_holds_each_rt_buffers_escape_from_its_make() {
        use reims_vgpu_vulkan::recorder::ENV_VAR;
        if std::env::var_os(RECORD_CHILD).is_some() {
            let streams = std::env::var_os(ENV_VAR).expect("the child records");
            recorded_escapes(std::path::Path::new(&streams));
            return;
        }
        let dir = std::env::temp_dir().join(format!("rvg-recorder-escape-{}", std::process::id()));
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "graphics::decode::escape::tests::on_vulkan_a_recording_holds_each_rt_buffers_escape_from_its_make",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(RECORD_CHILD, "1")
            .env(ENV_VAR, dir.join("streams"))
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(out.status.success(), "{out:?}");
        let ran = String::from_utf8_lossy(&out.stdout).contains("1 passed");
        assert!(ran, "the child ran no test: {out:?}");
    }

    /// [`on_vulkan_a_recording_holds_each_rt_buffers_escape_from_its_make`]'s child, recording into
    /// `streams`.
    fn recorded_escapes(streams: &std::path::Path) {
        use reims_vgpu_graphics::wire::RGFX_CURSOR_SPAN;
        use reims_vgpu_vulkan::RtPlatform as V;
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::recorder::BUFFER_ESCAPED;
        use reims_vgpu_vulkan::recorder::format::{self, Call, Value};

        use crate::platform::ApiPlatform as _;

        let platform = V::process();
        assert!(
            reims_vgpu_vulkan::recorder::on(),
            "the child does not record"
        );
        let device = platform.metal_device(None).unwrap();
        let page = platform.vm().page_size().max(4096);
        let size = BLOCK + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(crate::platform::test_region(&*platform, size as usize));
        let mut dec = GraphicsDecoder::<V>::new(Arc::clone(&platform), region);
        let over = |obj_id, region_offset, length| RgfxBufferOverHostMemory {
            header: header(RGFX_CMD_BUFFER_OVER_HOST_MEMORY),
            obj_id,
            region_offset,
            length,
            ..RgfxBufferOverHostMemory::default()
        };
        // Two no-copy buffers, of three pages and of five: their creates' records tell them
        // apart.
        for (obj_id, at, pages) in [(10, BLOCK + 0x20000, 3), (11, BLOCK + 0x40000, 5)] {
            let m = over(obj_id, at, pages * page);
            assert_eq!(dec.decode(&device, m.as_bytes()).unwrap(), Ok(()));
        }
        let device_buffer = RgfxBufferCreate {
            header: header(RGFX_CMD_BUFFER_CREATE),
            obj_id: 20,
            length: 0x1000,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(
            dec.decode(&device, device_buffer.as_bytes()).unwrap(),
            Ok(())
        );
        // Of no bytes: refused, as Metal answers nil for a buffer of length 0, counted as
        // Metal's refusal (`rt-refused-metal`); its id stands for the refused buffer.
        let metal = counted("rt-refused-metal");
        let refused = over(30, BLOCK + 0x60000, 0);
        assert_eq!(
            dec.decode_refusing(&device, refused.as_bytes()).unwrap(),
            Err(DecodeError::Refused)
        );
        assert_eq!(counted("rt-refused-metal") - metal, 1);
        let mut note = |obj_id, kind| {
            let m = RgfxBufferEscaped {
                header: header(RGFX_CMD_BUFFER_ESCAPED),
                obj_id,
                kind,
                reserved_1c: 0,
            };
            dec.decode(&device, m.as_bytes()).unwrap()
        };
        assert_eq!(note(10, RGFX_BUFFER_ESCAPED_RESOURCE_ID), Ok(()));
        for kind in 0..4 {
            assert_eq!(note(10, kind), Ok(()));
        }
        assert_eq!(note(11, RGFX_BUFFER_ESCAPED_RESIDENCY_SET), Ok(()));
        assert_eq!(note(11, RGFX_BUFFER_ESCAPED_GPU_ADDRESS), Ok(()));
        assert_eq!(note(30, RGFX_BUFFER_ESCAPED_GPU_ADDRESS), Ok(()));
        for obj_id in [20, 0x99] {
            assert_eq!(
                note(obj_id, RGFX_BUFFER_ESCAPED_ARGUMENT_ENCODER),
                Err(DecodeError::BadReference)
            );
        }
        // A call after the notes: the stream holds their records once it holds its.
        let _queue = device.new_command_queue().unwrap();

        let segment = streams.join(format!("{}.0000.m2vr", std::process::id()));
        let mut calls = Vec::new();
        for _ in 0..200 {
            let read = std::fs::read(&segment)
                .ok()
                .and_then(|b| format::read(&b, &mut Vec::new()).ok());
            calls = (read.into_iter().flat_map(|r| r.records))
                .filter_map(|r| match r {
                    format::Record::Call(c) => Some(c),
                    _ => None,
                })
                .collect::<Vec<Call>>();
            if calls.iter().any(|c| c.selector == "newCommandQueue") {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        // Each buffer's stream id, by its create's length: the descriptor's `length`, or the
        // first argument of a create by length.
        let made = |length: u64| {
            let length_of = |c: &Call| match c.args.first() {
                Some(Value::Map(fields)) => (fields.iter())
                    .find(|(k, _)| k == "length")
                    .map(|(_, v)| v.clone()),
                first => first.cloned(),
            };
            let create = calls.iter().find(|c| {
                c.selector.starts_with("newBuffer")
                    && c.result != 0
                    && length_of(c) == Some(Value::Uint(length))
            });
            create
                .unwrap_or_else(|| panic!("no create of {length:#x} bytes: {calls:?}"))
                .result
        };
        let (ten, eleven, twenty) = (made(3 * page), made(5 * page), made(0x1000));
        let escape = |receiver| Call {
            selector: BUFFER_ESCAPED.to_owned(),
            receiver,
            args: vec![Value::Uint(0)],
            ..Call::default()
        };
        let escapes: Vec<&Call> = (calls.iter())
            .filter(|c| c.selector == BUFFER_ESCAPED)
            .collect();
        assert_eq!(escapes, [&escape(ten), &escape(eleven), &escape(twenty)]);
    }
}
