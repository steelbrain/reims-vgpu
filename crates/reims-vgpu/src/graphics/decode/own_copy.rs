//! A `Managed` texture in place that passes draw into gets a texture of the platform's own
//! (docs/graphics-kext/design.md, "Managed storage").
//!
//! On a GPU that shares the CPU's memory a `Managed` texture lies over its CPU copy
//! ([`super::managed`]), a linear image in the guest's pages, which a GPU draws into more slowly
//! than into its own: on a Radeon 780M the passes into a game's two such targets took 0.79 ms a
//! frame in place and 0.68 ms in the GPU's own, and all its work 0.13 to 0.21 ms less of 3.6 ms,
//! the frames as long as before, as the CPU set their length there (measured). So one a pass draws
//! into, or a blit writes, becomes two copies, as on a GPU of its own memory: the platform's own
//! `Managed` texture, tiled as the GPU likes it, beside the CPU copy.
//!
//! - **Which.** One in place whose usage lets a pass draw into it, tracked for hazards (an
//!   untracked one's writes are ordered by the app's fences alone, which the host's copy would
//!   meet), until something keeps it in place ([`Pick`]): a CPU write (`TEXTURE_REPLACE_REGION`),
//!   a view of it, and the guest's ask of its place, which comes before its first `getBytes:` and
//!   `virtualAddress`. The guest answers `gpuResourceID` with a view's
//!   (`-[RgfxTexture rgfxShaderIndex]`), so no shader reaches the texture itself through an argument
//!   buffer, and one whose ID the app read has a view.
//!   A guest that did not take `MANAGED_OWN_COPY` answers the texture's own ID, so none of its
//!   textures is changed.
//! - **When.** The walk that finds it drawn into only asks ([`Places::ask`]). Walks run several at
//!   once, and each names objects as its command buffer's view of the table has them, so a change
//!   made inside a walk would be missed by a later buffer already begun. The texture is changed
//!   where a command buffer begins, in the order of their places.
//! - **Places.** Each command buffer of a process takes a number where it takes its place in the
//!   commit order: as it begins, or at an answer on a doorbell's thread ([`Places::take`]), before
//!   its queue's begun mark rises to it. A buffer that names another in its `COMMIT_ORDER` takes
//!   its place after that mark, so the numbers are in the order of the commits. At its begin a
//!   buffer decides ([`GraphicsDecoder::decide_own_copies`]), one of its process at a time: it
//!   names what the buffers placed before it changed, though its view is older, and it changes the
//!   textures asked for only where every buffer placed before it has decided and none after it has.
//!   So each buffer placed before the change names the texture in place, and each placed from it on
//!   the texture's own copy. A buffer that finds itself out of order leaves the ask for a later
//!   one.
//!   What was recorded of a buffer's pieces before its begin ([`super::early`]) names what stood
//!   then: where a texture was changed since, by a buffer before it or by itself, the recording is
//!   let go of, and its walk records those ops again ([`Places::changes`]).
//! - **The contents.** The buffer that changes a texture copies its bytes into the new one at its
//!   head, before anything of its own ([`GraphicsDecoder::seed_own_copies`]). It is committed after
//!   every buffer of its process placed before it, each of which may still write the bytes, and
//!   those placed after it are committed after it. Where it fails before its commit, its stand-in
//!   copies them.
//! - **Not behind an event.** The copy waits on the GPU for what the buffers placed before it write
//!   to the texture. One of them that waits for an event may wait for this very buffer to signal
//!   it, so nothing is changed while any of the process's waits for one.
//! - **What the guest sees.** Its ask of the texture's place is answered as for two copies from
//!   then on, so its `getBytes:` reads the GPU's copy, copied on the device, with what the GPU
//!   wrote and no synchronize, as Metal's CPU reads of a `Managed` texture on such a GPU see it
//!   (dgpu-oracle.md Q2): macOS's OpenGL makes no synchronize there. A synchronize copies the GPU's
//!   copy to the CPU's. The texture's own copy is at an index of the platform's own, as buffers in
//!   flight read the other through the guest's. Its record notes the change
//!   ([`super::record::Record::made_two_copies`]), so one made again after a suspend is two copies.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use reims_vgpu_graphics::wire::RgfxManagedTextureCreate;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};
use reims_vgpu_vulkan::core::sync::Mutex;

use super::commit_order::Until;
use super::managed::ManagedCopy;
use super::surface_order::Marks;
use super::tables::{Context, Entry};
use super::{
    Failure, GraphicsDecoder, ObjHandle, context_of, drop_refused, refusing, texture_desc,
};

/// The measure of the textures given an own copy.
const OWN_COPIES: &str = "managed-texture-own-copies";

/// The degradation of a texture given an own copy that the CPU reads back after its passes again
/// and again ([`READ_BACKS`]): in place, no read would copy it.
const OWN_COPY_READ_BACK: &str = "managed-own-copy-read-back";

/// How many times a texture is drawn into and then read back before it is
/// [`OWN_COPY_READ_BACK`]: a second of frames.
const READ_BACKS: u32 = 60;

/// `MTLTextureUsageRenderTarget`.
const USAGE_RENDER_TARGET: u32 = 4;
/// `MTLResourceHazardTrackingModeUntracked`, in `MTLResourceOptions`, and the mode's mask.
const UNTRACKED: u32 = 1 << 8;
const TRACKING_MASK: u32 = 3 << 8;

/// Whether the texture `create` makes in place may be given a texture of the platform's own: a
/// pass can draw into it (its usage says so, or is `Unknown`), and its hazards are tracked.
pub(super) fn may_change(create: &RgfxManagedTextureCreate) -> bool {
    let d = &create.desc;
    (d.usage & USAGE_RENDER_TARGET != 0 || d.usage == 0) && d.options & TRACKING_MASK != UNTRACKED
}

/// What became of a texture made in place that may be given a texture of the platform's own.
enum State<P: Platform> {
    /// Nothing drew into it, and nothing keeps it in place.
    Free,
    /// A walk found it drawn into: the next command buffer that may changes it.
    Asked,
    /// Something keeps it in place, for its life.
    InPlace,
    /// It was given this texture. Only messages and command buffers begun before the change find
    /// the entry that says so.
    Own(P::Texture),
}

/// A `Managed` texture in place that may be given a texture of the platform's own: what makes that
/// one, and what became of it.
pub(super) struct Pick<P: Platform> {
    state: Mutex<State<P>>,
    /// The create, and the `Shared` buffer over its CPU copy.
    create: RgfxManagedTextureCreate,
    cpu: P::Buffer,
}

impl<P: Platform> Pick<P> {
    pub(super) fn new(create: RgfxManagedTextureCreate, cpu: P::Buffer) -> Box<Self> {
        Box::new(Pick {
            state: Mutex::new(State::Free),
            create,
            cpu,
        })
    }

    /// Something of the guest's keeps the texture in place from now on: `None`, or its own texture
    /// and the buffer over its CPU copy where it was given one already.
    pub(super) fn keep_in_place(&self) -> Option<(P::Texture, &P::Buffer)> {
        let mut state = self.state.lock();
        if let State::Own(own) = &*state {
            return Some((own.clone_ref(), &self.cpu));
        }
        *state = State::InPlace;
        None
    }

    /// Whether the texture has an own texture.
    pub(super) fn is_own(&self) -> bool {
        matches!(*self.state.lock(), State::Own(_))
    }

    /// A pass draws into the texture, or a blit writes it: whether to ask for its change now.
    fn drawn(&self) -> bool {
        let mut state = self.state.lock();
        let asks = matches!(*state, State::Free);
        if asks {
            *state = State::Asked;
        }
        asks
    }
}

/// A texture that was given a copy of its own: whether a pass drew into it since its last read
/// back, and how often it was read back so.
#[derive(Default)]
pub(super) struct ReadBacks {
    drawn: AtomicBool,
    reads: AtomicU32,
}

impl ReadBacks {
    /// The texture `obj_id` is copied where the CPU reads it.
    pub(super) fn read(&self, obj_id: u64) {
        if self.drawn.swap(false, Ordering::Relaxed)
            && self.reads.fetch_add(1, Ordering::Relaxed) + 1 == READ_BACKS
        {
            reims_vgpu_vulkan::counted_warn!(
                OWN_COPY_READ_BACK,
                "Managed texture {obj_id:#x} was given a texture of the GPU's own as a pass drew \
                 into it, and was read back after its passes {READ_BACKS} times, each a copy"
            );
        }
    }
}

/// A process's command buffers in the order of their places (the module doc).
#[derive(Default)]
pub(crate) struct Places {
    /// The number of the last place taken; the first is 1.
    taken: AtomicU64,
    /// How many command buffers that wait for an event have decided and are not yet among their
    /// queue's held ([`super::tables::QueueCounts::held`]).
    waiting: Arc<AtomicUsize>,
    /// The textures walks found drawn into, to be changed.
    asked: Mutex<Vec<u64>>,
    /// What the begins decided.
    decided: Mutex<Decided>,
    /// How many textures were changed, raised under `decided`'s lock.
    changes: AtomicU64,
}

/// What a process's command buffers decided at their begins.
#[derive(Default)]
struct Decided {
    /// How many decided, those never begun among them.
    count: u64,
    /// The highest place that decided.
    highest: u64,
    /// The textures changed, each by its id with the table's clock at the change, while a view
    /// taken before it may be open.
    changed: Vec<(u64, u64)>,
    /// The command buffers that changed one, by their queue's marks and their seqno, until they are
    /// committed: every buffer placed after one is committed after it.
    changers: Vec<(Arc<Marks>, u64)>,
    /// Each queue that had a command buffer decide.
    queues: Vec<DecidedQueue>,
}

/// A queue that had a command buffer decide.
struct DecidedQueue {
    obj_id: u64,
    /// Its count of the buffers that wait for an event or a compile.
    held: Arc<AtomicUsize>,
    /// Its marks, and the seqno of the last of its buffers that decided.
    last: Option<(Arc<Marks>, u64)>,
}

impl DecidedQueue {
    /// Whether the last of its buffers that decided is committed.
    fn is_committed(&self) -> bool {
        (self.last.as_ref())
            .is_none_or(|(marks, seqno)| marks.commit.reached(*seqno, Until::Committed))
    }
}

impl Decided {
    /// Whether every place before `place` decided, and none after it.
    fn is_turn_of(&self, place: u64) -> bool {
        self.count + 1 == place && self.highest < place
    }

    fn decide(&mut self, place: u64) {
        self.count += 1;
        self.highest = self.highest.max(place);
    }
}

impl Places {
    /// The next place, for a command buffer that takes its place in the commit order now, before
    /// its queue's begun mark rises to it. Allocates nothing and takes no lock (a doorbell's
    /// thread).
    pub(crate) fn take(self: &Arc<Self>) -> Place {
        Place {
            number: self.taken.fetch_add(1, Ordering::SeqCst) + 1,
            places: Some(Arc::clone(self)),
        }
    }

    /// How many of the process's textures were changed. One that reads it before it takes a view of
    /// the table misses no change its view lacks.
    pub(super) fn changes(&self) -> u64 {
        self.changes.load(Ordering::Acquire)
    }

    /// A walk found the texture `obj_id` drawn into: a command buffer begun after it changes it.
    fn ask(&self, obj_id: u64) {
        self.asked.lock().push(obj_id);
    }
}

/// A command buffer's place, from its taking to its decision. One dropped before it (a buffer never
/// begun, or whose begin fails first) decides nothing, and holds up no other's.
pub(crate) struct Place {
    number: u64,
    /// `None` once decided.
    places: Option<Arc<Places>>,
}

impl Drop for Place {
    fn drop(&mut self) {
        if let Some(places) = self.places.take() {
            places.decided.lock().decide(self.number);
        }
    }
}

/// A command buffer that waits for an event, from its decision until it is among its queue's held.
pub(super) struct Waiting(Arc<AtomicUsize>);

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A copy of a texture's bytes in place into the texture it was given, which the command buffer
/// that changed it holds at its head.
struct Seed<P: Platform> {
    obj_id: u64,
    from: P::Texture,
    to: P::Texture,
    size: MtlSize,
}

/// The copies a command buffer owes the textures it changed, until it is committed.
pub(super) struct Seeds<P: Platform>(RefCell<Vec<Seed<P>>>);

impl<P: Platform> Default for Seeds<P> {
    fn default() -> Self {
        Seeds(RefCell::new(Vec::new()))
    }
}

impl<P: Platform> Seeds<P> {
    /// Whether the command buffer owes none.
    pub(super) fn is_empty(&self) -> bool {
        self.0.borrow().is_empty()
    }

    /// The command buffer that holds them, or its first part, is committed.
    pub(super) fn committed(&self) {
        self.0.borrow_mut().clear();
    }

    /// The message ends: what no command buffer carried is lost, the textures reading zero until
    /// something writes them.
    pub(super) fn end(&mut self) {
        for seed in self.0.get_mut().drain(..) {
            reims_vgpu_vulkan::counted_warn!(
                "managed-own-copy-unseeded",
                "Managed texture {:#x} was given a texture of the GPU's own, and neither the \
                 command buffer that was to copy its bytes there nor its stand-in was committed: \
                 it lost them",
                seed.obj_id
            );
        }
    }
}

/// What makes a texture's own copy, taken from its entry as it is asked for.
struct Change<P: Platform> {
    texture: P::Texture,
    cpu: P::Buffer,
    create: RgfxManagedTextureCreate,
}

impl<P: Platform> GraphicsDecoder<P> {
    /// Tells the decoder whether the guest's driver took `MANAGED_OWN_COPY`
    /// (`RGFX_FEATURE_EXT_MANAGED_OWN_COPY`) beside `MANAGED_PLACE`, as it starts
    /// (`device::Host::driver_ready`): where it did not, its shaders may read a texture through the
    /// index its create gave, and its CPU the copy, so every texture in place stays there.
    pub(crate) fn set_own_copies(&self, taken: bool) {
        self.shared.own_copies.store(taken, Ordering::Release);
    }

    /// The texture `id` names is a pass's attachment, or a blit's destination. Asks for its change
    /// where it lies in place and nothing keeps it there; nothing for any other object.
    pub(super) fn drawn_into(&self, id: u64) {
        let Some(copy) = self.managed_copy(id) else {
            return;
        };
        if let Some(read_backs) = &copy.own {
            read_backs.drawn.store(true, Ordering::Relaxed);
        }
        if let Some(pick) = &copy.pick
            && self.shared.own_copies.load(Ordering::Acquire)
            && pick.drawn()
            && let Some(context) = self.context_state(context_of(id))
        {
            context.places.ask(id);
        }
    }

    /// The command buffer of queue `queue_obj_id` decides, where it has a place still to: its view
    /// of its process's table, taken now where it was not, names the textures the buffers placed
    /// before it changed; it is committed after those buffers; and, where it is the first of those
    /// left to decide and none of the process waits for an event, it gives each texture asked for
    /// one of the platform's own, whose bytes [`Self::seed_own_copies`] then copies. `waits` where
    /// it waits for an event itself: what it returns is kept until it is among its queue's held.
    pub(super) fn decide_own_copies(
        &self,
        device: &P::Device,
        queue_obj_id: u64,
        waits: bool,
    ) -> Option<Waiting> {
        let mut place = self.place.borrow_mut().take()?;
        let context = self.context_state(context_of(queue_obj_id))?;
        let held = Arc::clone(&self.queue_counts(queue_obj_id)?.held);
        let at = self.view_at(&context)?;
        let places = place.places.as_ref().map(Arc::clone)?;
        let mut replaced = Vec::new();
        let mut decided = places.decided.lock();
        let changed: Vec<u64> = (decided.changed.iter())
            .filter_map(|&(id, clock)| (clock > at).then_some(id))
            .collect();
        if !changed.is_empty() {
            self.see_stored(&changed);
        }
        let last = (self.committed.borrow().as_ref()).map(|(m, seqno)| (Arc::clone(m), *seqno));
        let own = last.as_ref().map(|(marks, _)| Arc::clone(marks));
        decided
            .changers
            .retain(|(marks, seqno)| !marks.commit.reached(*seqno, Until::Committed));
        for (marks, seqno) in &decided.changers {
            self.commit_behind(own.as_ref(), marks, *seqno);
        }
        let waiting = waits.then(|| {
            places.waiting.fetch_add(1, Ordering::SeqCst);
            Waiting(Arc::clone(&places.waiting))
        });
        if decided.is_turn_of(place.number)
            && places.waiting.load(Ordering::SeqCst) == 0
            && held.load(Ordering::Acquire) == 0
            && (decided.queues.iter()).all(|queue| queue.held.load(Ordering::Acquire) == 0)
        {
            let asked = std::mem::take(&mut *places.asked.lock());
            for id in asked {
                if let Some((clock, old)) = self.give_own_copy(device, &context, id) {
                    places.changes.fetch_add(1, Ordering::AcqRel);
                    decided.changed.push((id, clock));
                    replaced.push(old);
                }
            }
        }
        if !replaced.is_empty() {
            let oldest = context.oldest_view();
            decided.changed.retain(|&(_, clock)| clock > oldest);
            // Committed after every buffer placed before it, whether it names them or not: each may
            // still write the bytes it copies.
            for queue in &decided.queues {
                if let Some((marks, seqno)) = queue.last.as_ref().filter(|_| !queue.is_committed())
                {
                    self.commit_behind(own.as_ref(), marks, *seqno);
                }
            }
            decided
                .changers
                .extend(last.as_ref().map(|(m, seqno)| (Arc::clone(m), *seqno)));
        }
        match (decided.queues.iter_mut()).find(|queue| queue.obj_id == queue_obj_id) {
            Some(queue) => queue.last = last,
            None => {
                // A queue that went is counted by its entry no more.
                (decided.queues)
                    .retain(|queue| Arc::strong_count(&queue.held) > 1 || !queue.is_committed());
                decided.queues.push(DecidedQueue {
                    obj_id: queue_obj_id,
                    held,
                    last,
                });
            }
        }
        decided.decide(place.number);
        self.own_changes.set(places.changes());
        place.places = None;
        drop(decided);
        drop(replaced);
        waiting
    }

    /// The command buffer is committed after the buffer at `seqno` of the queue whose marks are
    /// `marks`, unless that is its own queue, `own`, whose order is its ring's.
    fn commit_behind(&self, own: Option<&Arc<Marks>>, marks: &Arc<Marks>, seqno: u64) {
        if own.is_some_and(|own| Arc::ptr_eq(own, marks)) {
            return;
        }
        let mut after = self.commit_after.borrow_mut();
        match after.iter_mut().find(|(m, _)| Arc::ptr_eq(m, marks)) {
            Some((_, last)) => *last = (*last).max(seqno),
            None => after.push((Arc::clone(marks), seqno)),
        }
    }

    /// Gives the texture `id` of `context` a texture of the platform's own, in its entry's place,
    /// and the message the copy of its bytes to make: the table's clock at the change, and what the
    /// entry before it left to let go of. `None`, the texture as it was, where it is gone, where
    /// something keeps it in place, and where the platform refuses the texture, which then stays
    /// in place for its life.
    fn give_own_copy(
        &self,
        device: &P::Device,
        context: &Arc<Context<P>>,
        id: u64,
    ) -> Option<(u64, OldEntry<P>)> {
        let change = context.with_live(id, |entry| {
            let (ObjHandle::Texture(texture), Some(copy)) = (&entry.handle, &entry.managed) else {
                return None;
            };
            let pick = copy.pick.as_ref()?;
            matches!(*pick.state.lock(), State::Asked).then(|| Change::<P> {
                texture: texture.clone_ref(),
                cpu: pick.cpu.clone_ref(),
                create: pick.create,
            })
        })??;
        let made_at = device.recoveries();
        let mut desc = texture_desc(&change.create.desc, 0);
        // At an index of the platform's own: buffers in flight read the texture in place through
        // the guest's.
        desc.resource_index = None;
        let own = refusing(|| {
            let descriptor = self.platform.texture_descriptor(&desc);
            Ok(device
                .new_texture_or_cause_for(context.program.on(device), &descriptor)
                .ok())
        });
        let Ok(Some(own)) = own else {
            context.with_live(id, |entry| {
                if let Some(pick) = entry.managed.as_ref().and_then(|c| c.pick.as_ref()) {
                    let _ = pick.keep_in_place();
                }
            });
            return None;
        };
        let pending = self.uncommitted_over(context, id);
        let changed = context.change(id, pending, |entry| {
            let copy = entry.managed.as_ref()?;
            let mut state = copy.pick.as_ref()?.state.lock();
            if !matches!(*state, State::Asked) {
                return None;
            }
            *state = State::Own(own.clone_ref());
            if let Some(record) = &entry.record {
                record.made_two_copies();
            }
            let mut new = Entry::of(ObjHandle::Texture(own.clone_ref())).over(entry.span);
            new.record = entry.record.clone();
            new.managed = Some(ManagedCopy::of_own(copy, change.cpu.clone_ref(), made_at));
            Some(new)
        });
        let Some((at, clock, old)) = changed else {
            drop_refused(id, own);
            return None;
        };
        self.saw(context, id, Some(at));
        reims_vgpu_vulkan::answer::count_measure(OWN_COPIES);
        let d = &change.create.desc;
        self.seeds.0.borrow_mut().push(Seed {
            obj_id: id,
            from: change.texture,
            to: own,
            size: MtlSize::new(d.width.into(), d.height.into(), 1),
        });
        Some((clock, old))
    }

    /// Copies the bytes of each texture the message's command buffer changed into its new one, in
    /// `cb`, the buffer or its stand-in, before anything else of it. A copy the platform refuses
    /// fails the buffer, as a refused command of the guest's does ([`Self::sent`]).
    pub(super) fn seed_own_copies(&self, cb: &P::CommandBuffer) {
        let seeds = self.seeds.0.borrow();
        if seeds.is_empty() {
            return;
        }
        let Some(enc) = cb.blit_encoder() else {
            self.fail(Failure::Internal);
            return;
        };
        let origin = MtlOrigin { x: 0, y: 0, z: 0 };
        for seed in seeds.iter() {
            self.sent(enc.encode(BlitCmd::CopyTextureRegion {
                source_texture: &seed.from,
                source_slice: 0,
                source_level: 0,
                source_origin: origin,
                source_size: seed.size,
                destination_texture: &seed.to,
                destination_slice: 0,
                destination_level: 0,
                destination_origin: origin,
            }));
        }
        self.sent(enc.encode(BlitCmd::EndEncoding));
    }
}

/// What an entry changed left to let go of, once no lock is held: nothing where a view or a command
/// buffer still names it.
type OldEntry<P> = Option<super::tables::Removed<P>>;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use reims_vgpu_graphics::ops::blit::{
        RGFX_BLIT_RESOURCE_TEXTURE, RGFX_OP_BLIT_COPY_TEXTURE_REGION,
        RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE,
        RgfxBlitOpCopyTextureRegion, RgfxBlitOpCopyTextureToBuffer, RgfxBlitOpSynchronizeResource,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_COMMIT_ORDER, RGFX_OP_ENCODER_BEGIN_BLIT,
        RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END, RGFX_OP_SUBMITTED, RGFX_OP_WAIT_EVENT,
        RgfxCommandBuffer, RgfxOpEvent, RgfxOpHeader, RgfxRenderPassColorAttachment,
        RgfxRenderPassDesc, RgfxSurfaceOrderWait,
    };
    use reims_vgpu_graphics::region::Region;
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CMD_COMMAND_BUFFER, RGFX_CMD_MANAGED_TEXTURE_CREATE,
        RGFX_CMD_MANAGED_TEXTURE_PLACE, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_QUEUE_CREATE,
        RGFX_CMD_SHARED_EVENT_CREATE, RGFX_CMD_TEXTURE_CREATE, RGFX_CMD_TEXTURE_REPLACE_REGION,
        RGFX_CMD_TEXTURE_VIEW, RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CONTEXT_OBJ_ID_SHIFT,
        RGFX_CURSOR_SPAN, RGFX_MANAGED_TEXTURE_LINEAR, RGFX_STATUS_NOT_FOUND, RGFX_STATUS_OK,
        RgfxBufferOverHostMemory, RgfxManagedTexturePlace, RgfxMsgHeader, RgfxObjectDestroy,
        RgfxQueueCreate, RgfxSharedEventCreate, RgfxTextureCreate, RgfxTextureDescriptor,
        RgfxTextureReplaceRegion, RgfxTextureView,
    };
    use reims_vgpu_vulkan::core::platform::ObjId;
    use reims_vgpu_vulkan::core::platform::command::CommandQueue as _;
    use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;
    use reims_vgpu_vulkan::core::testkit::calllog::{Arg, Call};
    use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;
    use reims_vgpu_vulkan::core::testkit::{FakePlatform, Step};
    use zerocopy::IntoBytes;

    use super::super::DecodeError;
    use super::*;

    /// Process 1's objects: two queues, the CPU copy's buffer, the texture over it, another
    /// texture, a buffer copies go to, a shared event and a view.
    const CONTEXT: u64 = 1 << RGFX_CONTEXT_OBJ_ID_SHIFT;
    const QUEUES: [u64; 2] = [CONTEXT | 1, CONTEXT | 2];
    const CPU: u64 = CONTEXT | 3;
    const TARGET: u64 = CONTEXT | 4;
    const OTHER: u64 = CONTEXT | 5;
    const OUT: u64 = CONTEXT | 6;
    const EVENT: u64 = CONTEXT | 7;
    const VIEW: u64 = CONTEXT | 8;
    /// The context's blocks, from here.
    const BLOCKS: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const SIDE: u32 = 64;
    const ROW: u64 = 256;
    /// `MTLStorageModeManaged`, in `MTLResourceOptions`.
    const MANAGED: u32 = 1 << 4;

    struct Rig<P: Platform> {
        p: Arc<P>,
        device: P::Device,
        dec: GraphicsDecoder<P>,
        region: Arc<Region>,
        seqnos: [u64; 2],
    }

    fn header<T>(r#type: u32) -> RgfxMsgHeader {
        RgfxMsgHeader::of(r#type, size_of::<T>(), 0)
    }

    fn desc(usage: u32, options: u32) -> RgfxTextureDescriptor {
        RgfxTextureDescriptor {
            pixel_format: 70, // RGBA8Unorm
            texture_type: 2,
            width: SIDE,
            height: SIDE,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            usage,
            options,
            ..RgfxTextureDescriptor::default()
        }
    }

    /// Process 1's objects on `device`, whose GPU shares the CPU's memory, the target of `usage`
    /// and `options` over the first of the process's blocks.
    fn rig_on<P: Platform>(
        p: Arc<P>,
        device: P::Device,
        region: Region,
        (usage, options): (u32, u32),
    ) -> Rig<P> {
        let region = Arc::new(region);
        let mut dec = GraphicsDecoder::<P>::new(Arc::clone(&p), Arc::clone(&region));
        dec.set_unified_memory(true);
        dec.set_own_copies(true);
        dec.hold_resource_ids(1, 0);
        region.grant(1, BLOCKS, 0x4_0000);
        let mut r = Rig {
            p,
            device,
            dec,
            region,
            seqnos: [0; 2],
        };
        for queue in QUEUES {
            r.send(&RgfxQueueCreate {
                header: header::<RgfxQueueCreate>(RGFX_CMD_QUEUE_CREATE),
                obj_id: queue,
                ..RgfxQueueCreate::default()
            });
        }
        let length = ROW * u64::from(SIDE);
        for (obj_id, at) in [(CPU, BLOCKS), (OUT, BLOCKS + 0x1_0000)] {
            r.send(&RgfxBufferOverHostMemory {
                header: header::<RgfxBufferOverHostMemory>(RGFX_CMD_BUFFER_OVER_HOST_MEMORY),
                obj_id,
                region_offset: at,
                length,
                ..RgfxBufferOverHostMemory::default()
            });
        }
        r.send(&RgfxManagedTextureCreate {
            header: header::<RgfxManagedTextureCreate>(RGFX_CMD_MANAGED_TEXTURE_CREATE),
            obj_id: TARGET,
            gpu_address: 0,
            resource_id: 10,
            cpu_buffer_obj_id: CPU,
            bytes_per_block: 4,
            block_width: 1,
            block_height: 1,
            flags: RGFX_MANAGED_TEXTURE_LINEAR,
            desc: desc(usage, options),
        });
        r.send(&RgfxTextureCreate {
            header: header::<RgfxTextureCreate>(RGFX_CMD_TEXTURE_CREATE),
            obj_id: OTHER,
            resource_id: 11,
            desc: desc(5, 2 << 4),
            ..RgfxTextureCreate::default()
        });
        r.send(&RgfxSharedEventCreate {
            header: header::<RgfxSharedEventCreate>(RGFX_CMD_SHARED_EVENT_CREATE),
            obj_id: EVENT,
            initial_value: 0,
        });
        r
    }

    fn rig_of(usage: u32, options: u32) -> Rig<FakePlatform> {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let region = Region::new((BLOCKS + 0x10_0000 + RGFX_CURSOR_SPAN) as usize).unwrap();
        rig_on(p, device, region, (usage, options))
    }

    /// [`rig_of`] a texture shaders read and passes draw into.
    fn rig() -> Rig<FakePlatform> {
        rig_of(5, MANAGED)
    }

    fn op(tag: u16, body: &[u8]) -> Vec<u8> {
        let header = RgfxOpHeader {
            tag,
            flags: 0,
            len: (size_of::<RgfxOpHeader>() + body.len()) as u32,
        };
        [header.as_bytes(), body].concat()
    }

    /// A pass that loads the texture `obj_id`, or clears it to `clear`, and stores it.
    fn pass(obj_id: u64, clear: Option<[f64; 4]>) -> Vec<u8> {
        let color = RgfxRenderPassColorAttachment {
            texture_obj_id: obj_id,
            load_action: if clear.is_some() { 2 } else { 1 },
            store_action: 1,
            clear_color_bits: clear.unwrap_or_default().map(f64::to_bits),
            ..RgfxRenderPassColorAttachment::default()
        };
        let pass = RgfxRenderPassDesc {
            color_count: 1,
            ..RgfxRenderPassDesc::default()
        };
        let body = [pass.as_bytes(), color.as_bytes()].concat();
        [
            op(RGFX_OP_ENCODER_BEGIN_RENDER, &body),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat()
    }

    fn blit(tag: u16, body: &[u8]) -> Vec<u8> {
        [
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op(tag, body),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat()
    }

    /// A blit of the texture `from` onto `to`, whole.
    fn copy(from: u64, to: u64) -> Vec<u8> {
        let m = RgfxBlitOpCopyTextureRegion {
            source_texture_obj_id: from,
            destination_texture_obj_id: to,
            source_size_width: SIDE.into(),
            source_size_height: SIDE.into(),
            source_size_depth: 1,
            ..RgfxBlitOpCopyTextureRegion::default()
        };
        blit(RGFX_OP_BLIT_COPY_TEXTURE_REGION, m.as_bytes())
    }

    /// A blit of the texture `obj_id` to the buffer [`OUT`], as a `getBytes:` of one of two copies
    /// is.
    fn read_back(obj_id: u64) -> Vec<u8> {
        let m = RgfxBlitOpCopyTextureToBuffer {
            source_texture_obj_id: obj_id,
            destination_buffer_obj_id: OUT,
            source_size_width: SIDE.into(),
            source_size_height: SIDE.into(),
            source_size_depth: 1,
            destination_bytes_per_row: ROW,
            destination_bytes_per_image: ROW * u64::from(SIDE),
            ..RgfxBlitOpCopyTextureToBuffer::default()
        };
        blit(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, m.as_bytes())
    }

    /// The synchronize of the texture `obj_id`.
    fn synchronize(obj_id: u64) -> Vec<u8> {
        let m = RgfxBlitOpSynchronizeResource {
            resource_obj_id: obj_id,
            resource_kind: RGFX_BLIT_RESOURCE_TEXTURE,
            reserved_0c: 0,
        };
        blit(RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE, m.as_bytes())
    }

    /// The `COMMAND_BUFFER` at `seqno` of queue `queue`, of `ops`.
    fn message(queue: u64, seqno: u64, ops: &[u8]) -> Vec<u8> {
        let m = RgfxCommandBuffer {
            header: RgfxMsgHeader::of(
                RGFX_CMD_COMMAND_BUFFER,
                RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len(),
                seqno,
            ),
            queue_obj_id: queue,
            cb_obj_id: queue + 0x100 * seqno,
            op_bytes: ops.len() as u64,
        };
        [m.as_bytes(), ops].concat()
    }

    impl<P: Platform> Rig<P> {
        /// Carries out the ring-0 message `m` of process 1's.
        fn send<T: IntoBytes + zerocopy::Immutable>(&mut self, m: &T) {
            assert_eq!(self.try_send(m), Ok(()));
        }

        fn try_send<T: IntoBytes + zerocopy::Immutable>(
            &mut self,
            m: &T,
        ) -> Result<(), DecodeError> {
            self.dec.set_context(Some(1));
            let sent = self.dec.decode(&self.device, m.as_bytes()).unwrap();
            self.dec.set_context(None);
            sent
        }

        fn sender(&self) -> GraphicsDecoder<P> {
            (self.dec.decoders()).sender(Some(1), self.dec.sinks.clone())
        }

        /// The next message of queue `queue` (of [`QUEUES`]), of `ops`.
        fn next(&mut self, queue: usize, ops: &[u8]) -> Vec<u8> {
            self.seqnos[queue] += 1;
            message(QUEUES[queue], self.seqnos[queue], ops)
        }

        /// Carries out a command buffer of `ops` on the first queue, as its threads do.
        fn run(&mut self, ops: &[u8]) {
            let message = self.next(0, ops);
            let mut dec = self.sender();
            let begun = (dec.begin_taken(&self.device, &message, Some(QUEUES[0]), false))
                .unwrap()
                .unwrap();
            let done = dec.finish_command_buffer(&self.device, &message, begun);
            assert_eq!(done.unwrap(), Ok(()));
        }

        /// Whether the target has a texture of the platform's own.
        fn is_own(&self) -> bool {
            self.sender().managed_copy(TARGET).unwrap().cpu.is_some()
        }

        /// What the guest's ask of the target's place is answered.
        fn place(&self) -> u32 {
            let ask = RgfxManagedTexturePlace {
                header: header::<RgfxManagedTexturePlace>(RGFX_CMD_MANAGED_TEXTURE_PLACE),
                obj_id: TARGET,
            };
            (self.sender().managed_texture_place(ask.as_bytes()).unwrap()).1
        }
    }

    impl<P: Platform> Rig<P> {
        /// The `ROW` bytes a row of the region from `at` on, once the first queue's command
        /// buffers completed.
        fn bytes(&self, at: u64) -> Vec<u8> {
            let dec = self.sender();
            let Some(ObjHandle::CommandQueue(queue)) = dec.named(QUEUES[0]) else {
                panic!("no queue");
            };
            let last = queue.command_buffer().unwrap();
            last.commit().unwrap();
            last.wait_until_completed();
            (self.region.read(at, (ROW * u64::from(SIDE)) as usize)).unwrap()
        }
    }

    impl Rig<FakePlatform> {
        fn id(&self) -> ObjId {
            match self.sender().named(TARGET) {
                Some(ObjHandle::Texture(texture)) => texture.id(),
                _ => panic!("no target"),
            }
        }
    }

    fn replace() -> RgfxTextureReplaceRegion {
        RgfxTextureReplaceRegion {
            header: header::<RgfxTextureReplaceRegion>(RGFX_CMD_TEXTURE_REPLACE_REGION),
            obj_id: TARGET,
            level: 0,
            slice: 0,
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        }
    }

    fn view() -> RgfxTextureView {
        RgfxTextureView {
            header: header::<RgfxTextureView>(RGFX_CMD_TEXTURE_VIEW),
            obj_id: VIEW,
            parent_obj_id: TARGET,
            resource_id: 12,
            pixel_format: 70,
            ..RgfxTextureView::default()
        }
    }

    /// What a command buffer does to textures.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Work {
        Pass(ObjId),
        Copy(ObjId, ObjId),
    }

    /// Each committed command buffer's work, in the order committed: from the calls of one thread,
    /// which encodes one encoder at a time.
    fn committed(calls: &[Call]) -> Vec<Vec<Work>> {
        let mut work: HashMap<ObjId, Vec<Work>> = HashMap::new();
        let mut cb = ObjId(0);
        let mut out = Vec::new();
        for call in calls {
            match call.sel {
                "blitCommandEncoder" => cb = call.obj,
                "renderCommandEncoderWithDescriptor:" => {
                    cb = call.obj;
                    let Arg::Val(pass) = &call.args[0] else {
                        panic!("{call:?}");
                    };
                    let id = pass.split("texture: ObjId(").nth(1).unwrap();
                    let id = id.split(')').next().unwrap().parse().unwrap();
                    work.entry(cb).or_default().push(Work::Pass(ObjId(id)));
                }
                sel if sel.starts_with("copyFromTexture:") && sel.contains("toTexture:") => {
                    let ids: Vec<_> = call.args.iter().filter_map(Arg::as_obj).collect();
                    let copied = Work::Copy(ids[0], ids[1]);
                    work.entry(cb).or_default().push(copied);
                }
                "commit" => out.push(work.remove(&call.obj).unwrap_or_default()),
                _ => {}
            }
        }
        out
    }

    /// The first pass into the target asks, and the next command buffer changes it: a texture as
    /// its descriptor says, at no index of the guest's, filled at the buffer's head from the
    /// texture in place, which goes once nothing names it. The guest is told two copies from then
    /// on, a synchronize copies the GPU's copy out, and the CPU's writes go to it.
    #[test]
    fn a_target_gets_its_own_texture_at_the_next_buffer_with_its_bytes() {
        use reims_vgpu_vulkan::core::testkit::objects::TextureModel;

        let mut r = rig();
        let in_place = r.id();
        r.run(&pass(TARGET, None));
        assert!(!r.is_own(), "changed inside a walk");
        let mark = r.p.call_log().mark();
        r.run(&pass(TARGET, None));
        assert!(r.is_own());
        let own = r.id();
        assert_ne!(own, in_place);
        let done = committed(&r.p.call_log().since(mark));
        assert_eq!(done, [[Work::Copy(in_place, own), Work::Pass(own)]]);
        let dec = r.sender();
        let Some(ObjHandle::Texture(texture)) = dec.named(TARGET) else {
            panic!("no target");
        };
        texture.with_model(|m: &TextureModel| {
            assert_eq!((m.desc.width, m.desc.height, m.desc.usage), (64, 64, 5));
            assert_eq!(m.desc.storage_mode(), 1, "Managed");
        });
        drop(dec);
        let state = r.dec.context_state(1).unwrap();
        assert_eq!(state.gone_len(), 0, "the entry in place is kept");
        let counts = state.counts(std::time::Duration::from_secs(1)).unwrap();
        assert_eq!((counts.textures, counts.managed_copies), (2, 1));

        assert_eq!(r.place(), RGFX_STATUS_NOT_FOUND);
        let mark = r.p.call_log().mark();
        r.run(&synchronize(TARGET));
        r.send(&replace());
        let calls = r.p.call_log().since(mark);
        let own = Arg::Obj(Some(own));
        let copied = |c: &&Call| c.sel.contains("toBuffer:") && c.args.contains(&own);
        assert_eq!(calls.iter().filter(copied).count(), 1);
        let replaced =
            |c: &&Call| c.sel.starts_with("replaceRegion:") && Arg::Obj(Some(c.obj)) == own;
        assert_eq!(calls.iter().filter(replaced).count(), 1);
        let mark = r.p.call_log().mark();
        r.run(&pass(TARGET, None));
        assert_eq!(committed(&r.p.call_log().since(mark))[0].len(), 1);
    }

    /// A blit into the target asks as a pass does; a blit out of it does not.
    #[test]
    fn a_blit_into_a_target_gives_it_its_own_texture() {
        let mut r = rig();
        r.run(&[copy(TARGET, OTHER), read_back(TARGET)].concat());
        r.run(&copy(OTHER, TARGET));
        assert!(!r.is_own());
        r.run(&[]);
        assert!(r.is_own());
    }

    /// A CPU write, a view and the ask of its place each keep the target in place for its life,
    /// before a pass draws into it and after, until it is changed. So does the platform's refusal
    /// of the texture of its own. One no pass can draw into, or whose hazards are not tracked, is
    /// never changed, and neither is one of a guest that did not take `MANAGED_OWN_COPY`.
    #[test]
    fn what_reaches_a_target_otherwise_keeps_it_in_place() {
        type Reach = fn(&mut Rig<FakePlatform>);
        let reaches: [(&str, Reach); 4] = [
            ("a CPU write", |r| r.send(&replace())),
            ("a view", |r| r.send(&view())),
            ("the ask of its place", |r| {
                assert_eq!(r.place(), RGFX_STATUS_OK);
            }),
            ("a refusal", |r| {
                r.p.script().push("newTextureWithDescriptor:", Step::Nil);
            }),
        ];
        for (what, reach) in reaches {
            for asked in [false, true] {
                let mut r = rig();
                if asked {
                    r.run(&pass(TARGET, None));
                }
                reach(&mut r);
                for _ in 0..3 {
                    r.run(&pass(TARGET, None));
                }
                assert!(!r.is_own(), "{what}, asked {asked}");
                assert_eq!(r.place(), RGFX_STATUS_OK, "{what}, asked {asked}");
            }
        }
        for (usage, options) in [(1, MANAGED), (3, MANAGED), (5, MANAGED | UNTRACKED)] {
            let mut r = rig_of(usage, options);
            for _ in 0..3 {
                r.run(&copy(OTHER, TARGET));
            }
            assert!(!r.is_own(), "usage {usage}, options {options:#x}");
        }
        let mut r = rig();
        r.dec.set_own_copies(false);
        for _ in 0..3 {
            r.run(&pass(TARGET, None));
        }
        assert!(!r.is_own(), "the bit untaken");
    }

    /// A message of ring 0's that took its view of the table before the change reaches the
    /// target's own texture all the same: a CPU write goes to it, a view is of it, with the
    /// synchronizes of its CPU copy, and the ask of its place is answered as for two copies.
    #[test]
    fn a_message_begun_before_the_change_reaches_the_own_texture() {
        let mut r = rig();
        r.run(&pass(TARGET, None));
        let olds = [(); 3].map(|()| {
            let dec = r.sender();
            assert!(dec.managed_copy(TARGET).unwrap().cpu.is_none());
            dec
        });
        r.run(&pass(TARGET, None));
        let own = r.id();
        let [write, viewing, asking] = olds;
        let mark = r.p.call_log().mark();
        write.replace_region(replace().as_bytes(), None).unwrap();
        viewing.texture_view(&r.device, view().as_bytes()).unwrap();
        let calls = r.p.call_log().since(mark);
        let on_own: Vec<_> = (calls.iter().filter(|c| c.obj == own))
            .map(|c| c.sel)
            .filter(|sel| sel.starts_with("replaceRegion:") || sel.starts_with("newTextureView"))
            .collect();
        assert_eq!(on_own.len(), 2, "{calls:#?}");
        let ask = RgfxManagedTexturePlace {
            header: header::<RgfxManagedTexturePlace>(RGFX_CMD_MANAGED_TEXTURE_PLACE),
            obj_id: TARGET,
        };
        let told = asking.managed_texture_place(ask.as_bytes()).unwrap().1;
        assert_eq!(told, RGFX_STATUS_NOT_FOUND);
        drop((write, viewing, asking));
        let mark = r.p.call_log().mark();
        r.run(&synchronize(VIEW));
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().any(|c| c.sel.contains("toBuffer:")));
        assert_eq!(r.dec.context_state(1).unwrap().gone_len(), 0);
    }

    /// A buffer whose pass into the target came ahead of its commit ([`super::super::early`]) draws
    /// where every buffer from the change on does: a change by itself, as its pieces asked for it,
    /// or by another queue's buffer placed before it, has its walk record the pass again. One whose
    /// pieces came after the change keeps what is recorded.
    #[test]
    fn a_pass_recorded_before_the_change_is_recorded_again() {
        use reims_vgpu_graphics::ops::{RGFX_OP_PIECES_BEFORE, RgfxOpPiecesBefore};
        use reims_vgpu_graphics::wire::RgfxCommandBufferPiece;

        use super::super::early::EarlyBuffers;

        fn carry_out(r: &Rig<FakePlatform>, queue: usize, message: &[u8]) {
            let mut dec = r.sender();
            let begun = (dec.begin_taken(&r.device, message, Some(QUEUES[queue]), false))
                .unwrap()
                .unwrap();
            let done = dec.finish_command_buffer(&r.device, message, begun);
            assert_eq!(done.unwrap(), Ok(()));
        }
        /// Records a pass into the target as the piece of the first queue's next buffer, carries
        /// out a buffer of `between` on the second, and commits the first: the work committed, and
        /// how many passes were recorded for it.
        fn pieced(r: &mut Rig<FakePlatform>, between: Option<&[u8]>) -> (Vec<Vec<Work>>, usize) {
            let mark = r.p.call_log().mark();
            let ops = pass(TARGET, None);
            let before = ops.len() as u64;
            let pieces = RgfxOpPiecesBefore { op_bytes: before };
            let message = r.next(0, &op(RGFX_OP_PIECES_BEFORE, pieces.as_bytes()));
            let piece = RgfxCommandBufferPiece {
                cb_obj_id: QUEUES[0] + 0x100 * r.seqnos[0],
                op_bytes: ops.len() as u32,
                ..RgfxCommandBufferPiece::default()
            };
            let early = EarlyBuffers::default();
            let taken = early.take(&r.sender(), QUEUES[0], &piece, ops, false);
            taken.expect("the piece is recorded").0.record();
            if let Some(between) = between {
                let message = r.next(1, between);
                carry_out(r, 1, &message);
            }
            let (message, held) = early.commit(QUEUES[0], message);
            let mut dec = r.sender();
            let begun = dec.begin_taken(&r.device, &message, Some(QUEUES[0]), false);
            let mut begun = begun.unwrap().unwrap();
            begun.pieces(held.expect("the buffer's pieces"));
            let done = dec.finish_command_buffer(&r.device, &message, begun);
            assert_eq!(done.unwrap(), Ok(()));
            drop(dec);
            let calls = r.p.call_log().since(mark);
            let passes = |c: &&Call| c.sel == "renderCommandEncoderWithDescriptor:";
            (committed(&calls), calls.iter().filter(passes).count())
        }

        // By itself.
        let mut r = rig();
        let in_place = r.id();
        let (work, passes) = pieced(&mut r, None);
        let own = r.id();
        assert_ne!(own, in_place);
        assert_eq!(work, [[Work::Copy(in_place, own), Work::Pass(own)]]);
        assert_eq!(passes, 2);
        // Its next buffer's pieces came after the change.
        assert_eq!(pieced(&mut r, None), (vec![vec![Work::Pass(own)]], 1));

        // By the buffer of another queue.
        let mut r = rig();
        let in_place = r.id();
        let (work, passes) = pieced(&mut r, Some(&[]));
        let own = r.id();
        assert_ne!(own, in_place);
        assert_eq!(
            work,
            [vec![Work::Copy(in_place, own)], vec![Work::Pass(own)]]
        );
        assert_eq!(passes, 2);
    }

    /// The buffer that changed the target fails in its walk: its stand-in holds the copy of the
    /// bytes, ahead of its commit, and the buffers after it find them. A target destroyed as it
    /// was asked for is changed by none.
    #[test]
    fn a_failed_buffer_s_stand_in_copies_the_bytes() {
        let mut r = rig();
        let in_place = r.id();
        r.run(&pass(TARGET, None));
        // An op of a blit encoder with none open.
        let faulty = op(RGFX_OP_BLIT_COPY_TEXTURE_REGION, &[0; 200]);
        let message = r.next(0, &faulty);
        let mark = r.p.call_log().mark();
        let mut dec = r.sender();
        let begun = (dec.begin_taken(&r.device, &message, Some(QUEUES[0]), false))
            .unwrap()
            .unwrap();
        assert!(refusing(|| dec.finish_command_buffer(&r.device, &message, begun)).is_err());
        assert!(dec.stand_in_for_failed(&r.device, &message).unwrap());
        drop(dec);
        let own = r.id();
        assert_ne!(own, in_place);
        let done = committed(&r.p.call_log().since(mark));
        assert_eq!(done, [[Work::Copy(in_place, own)]]);

        let mut r = rig();
        r.run(&pass(TARGET, None));
        r.send(&RgfxObjectDestroy {
            header: header::<RgfxObjectDestroy>(RGFX_CMD_OBJECT_DESTROY),
            obj_id: TARGET,
        });
        let mark = r.p.call_log().mark();
        r.run(&[]);
        assert_eq!(committed(&r.p.call_log().since(mark)), [[]]);
    }

    /// While a buffer of the process waits for an event no buffer changes the target, as the event
    /// may wait for it; once it is signalled, the next one does.
    #[test]
    fn nothing_is_changed_while_a_buffer_waits_for_an_event() {
        let mut r = rig();
        r.run(&pass(TARGET, None));
        let wait = RgfxOpEvent {
            event_obj_id: EVENT,
            value: 1,
        };
        let waits = [op(RGFX_OP_WAIT_EVENT, wait.as_bytes()), pass(TARGET, None)].concat();
        let message = r.next(1, &waits);
        let mut dec = r.sender();
        let begun = (dec.begin_taken(&r.device, &message, Some(QUEUES[1]), false))
            .unwrap()
            .unwrap();
        r.run(&pass(TARGET, None));
        assert!(!r.is_own(), "changed by the one that waits, or ahead of it");
        let done = dec.finish_command_buffer(&r.device, &message, begun);
        assert_eq!(done.unwrap(), Ok(()));
        drop(dec);
        let held = Arc::clone(&r.sender().queue_counts(QUEUES[1]).unwrap().held);
        if held.load(Ordering::Acquire) != 0 {
            r.run(&pass(TARGET, None));
            assert!(!r.is_own(), "changed while it is held");
        }
        if let Some(ObjHandle::SharedEvent(event)) = r.sender().named(EVENT) {
            event.set_signaled_value(1);
        }
        while held.load(Ordering::Acquire) != 0 {
            held.fetch_sub(1, Ordering::AcqRel);
        }
        r.run(&pass(TARGET, None));
        assert!(r.is_own());
    }

    /// A target the CPU reads back after its passes again and again is named in the log, once.
    #[test]
    fn a_target_read_back_after_every_pass_is_said_once() {
        let mut r = rig();
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        for _ in 0..READ_BACKS * 2 + 2 {
            r.run(&[pass(TARGET, None), read_back(TARGET), read_back(TARGET)].concat());
            r.p.world().complete_all(CompleteOn::Caller);
        }
        let lines = logs.take();
        let said = lines
            .iter()
            .filter(|l| l.2.contains("was read back after its passes"));
        assert_eq!(said.count(), 1);
    }

    /// On the GPU: the texture's own copy starts with the bytes the CPU wrote, a read of the GPU's
    /// copy has what a pass or a blit drew with no synchronize, and the CPU copy has it after one.
    #[test]
    fn on_vulkan_a_target_s_own_texture_holds_what_was_drawn() {
        use crate::platform::ApiPlatform as _;
        let p = reims_vgpu_vulkan::RtPlatform::process();
        let device = p.metal_device(None).unwrap();
        if device.identity_caps().flags.has_unified_memory != Some(true) {
            println!("the GPU has memory of its own; unchecked");
            return;
        }
        crate::graphics::reserve_guest_texture_ids(&*p, &device, false);
        let length = (BLOCKS + 0x10_0000 + RGFX_CURSOR_SPAN) as usize;
        let region = crate::platform::test_region(&*p, length);
        let texels: Vec<u8> = (0..ROW * u64::from(SIDE))
            .map(|i| (i * 7 + i / 251) as u8)
            .collect();
        let mut r = rig_on(p, device, region, (5, MANAGED));
        if r.is_own() {
            println!("the GPU takes no texture over the CPU's bytes; unchecked");
            return;
        }
        assert!(r.region.write(BLOCKS, &texels));
        let (cpu, out) = (BLOCKS, BLOCKS + 0x1_0000);
        r.run(&pass(TARGET, None));
        assert!(!r.is_own());
        r.run(&[pass(TARGET, None), read_back(TARGET)].concat());
        assert!(r.is_own());
        assert!(r.bytes(out) == texels, "the bytes it had");
        let green = [0, 255, 0, 255].repeat((SIDE * SIDE) as usize);
        let blue = [0, 0, 255, 255].repeat((SIDE * SIDE) as usize);
        r.run(&[pass(TARGET, Some([0.0, 1.0, 0.0, 1.0])), read_back(TARGET)].concat());
        assert!(r.bytes(out) == green, "what a pass drew");
        assert!(
            r.bytes(cpu) == texels,
            "the CPU's copy before a synchronize"
        );
        r.run(&synchronize(TARGET));
        assert!(r.bytes(cpu) == green, "the CPU's copy after a synchronize");
        r.run(&pass(OTHER, Some([0.0, 0.0, 1.0, 1.0])));
        r.run(&[copy(OTHER, TARGET), read_back(TARGET)].concat());
        assert!(r.bytes(out) == blue, "what a blit wrote");
        r.run(&synchronize(TARGET));
        assert!(
            r.bytes(cpu) == blue,
            "the CPU's copy after the blit's synchronize"
        );
    }

    /// A step of a schedule: buffer `i` answered on a doorbell's thread, with those ahead of it
    /// that ask for no answer, given its place as its queue's thread takes it, begun, or walked
    /// and committed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum At {
        Answer(usize),
        Take(usize),
        Begin(usize),
        Finish(usize),
    }

    /// Every order the host's threads can carry out buffers in that lie on `queues`' rings in the
    /// order posted, each naming those before it, those of `asks` asking for their `CB_SUBMITTED`:
    /// their places in the order posted, taken at an answer, a take or a begin, a queue's begins in
    /// its ring's order, and their commits in the order posted. An answer comes where no buffer of
    /// its queue is placed and not begun, or the one before it is, and is taken. Walks run at their
    /// commits: what a walk names is fixed at its begin.
    fn schedules(queues: &[usize], asks: &[bool]) -> Vec<Vec<At>> {
        fn go(queues: &[usize], asks: &[bool], done: &mut Vec<At>, out: &mut Vec<Vec<At>>) {
            let n = queues.len();
            let is = |at: At| done.contains(&at);
            let placed = (0..n)
                .rfind(|&i| is(At::Answer(i)) || is(At::Take(i)) || is(At::Begin(i)))
                .map_or(0, |i| i + 1);
            let finished = (0..n).take_while(|&i| is(At::Finish(i))).count();
            if finished == n {
                out.push(done.clone());
                return;
            }
            let ahead =
                |i: usize| (0..i).filter(move |&j| queues[j] == queues[i] && !is(At::Begin(j)));
            let mut steps = Vec::new();
            if let Some(last) = (placed..n).find(|&i| asks[i] || i + 1 == n)
                && asks[last]
                && (placed..last).all(|i| queues[i] == queues[last])
                && ahead(placed).count() < 2
                && ahead(placed).all(|j| is(At::Take(j)))
            {
                steps.push(At::Answer(last));
            }
            for i in 0..n.min(placed + 1) {
                if is(At::Begin(i)) || ahead(i).next().is_some() {
                    continue;
                }
                // One taken with its answer given is as one begun, until one behind it is answered.
                let behind = (i + 1..n).any(|j| queues[j] == queues[i] && is(At::Answer(j)));
                if !is(At::Take(i)) || !asks[i] || behind {
                    steps.push(At::Begin(i));
                }
                if !is(At::Take(i)) && (placed.max(i + 1)..n).any(|j| queues[j] == queues[i]) {
                    steps.push(At::Take(i));
                }
            }
            if is(At::Begin(finished)) {
                steps.push(At::Finish(finished));
            }
            for step in steps {
                done.push(step);
                go(queues, asks, done, out);
                done.pop();
            }
        }
        let mut out = Vec::new();
        go(queues, asks, &mut Vec::new(), &mut out);
        out
    }

    /// Runs four buffers in every order the host can carry them out in: the first on the first
    /// queue, the others on those the bits of `picks` say, each asking for its `CB_SUBMITTED` where
    /// `all`, and else only those a buffer of the other queue names. Each draws into a texture that
    /// holds what those before it drew. How many orders ran, and in how many the target changed.
    fn drawn_in_every_order(picks: usize, all: bool) -> (usize, usize) {
        let (mut ran, mut changed) = (0, 0);
        let queues: Vec<usize> = (0..4).map(|i| picks << 1 >> i & 1).collect();
        let asks: Vec<bool> = (0..4)
            .map(|i| all || i < 3 && queues[i + 1] != queues[i])
            .collect();
        for schedule in schedules(&queues, &asks) {
            let mut r = rig();
            let in_place = r.id();
            let messages: Vec<Vec<u8>> = (0..4)
                .map(|i| {
                    let names = (0..i).rev().find(|&j| queues[j] != queues[i]);
                    let seqno = |j: usize| (0..=j).filter(|&k| queues[k] == queues[j]).count();
                    let name = names.map(|j| RgfxSurfaceOrderWait {
                        queue_obj_id: QUEUES[queues[j]],
                        seqno: seqno(j) as u64,
                    });
                    let order = name.map(|n| op(RGFX_OP_COMMIT_ORDER, n.as_bytes()));
                    // The second writes by a blit.
                    let work = match i {
                        1 => copy(OTHER, TARGET),
                        _ => pass(TARGET, None),
                    };
                    let ask = asks[i].then(|| op(RGFX_OP_SUBMITTED, &[]));
                    let ops = [order.unwrap_or_default(), work, ask.unwrap_or_default()];
                    r.next(queues[i], &ops.concat())
                })
                .collect();
            let mut open: HashMap<usize, _> = HashMap::new();
            let mut placed = 0;
            for step in &schedule {
                match *step {
                    At::Answer(i) => {
                        let group: Vec<&[u8]> =
                            messages[placed..=i].iter().map(Vec::as_slice).collect();
                        let decoders = r.dec.decoders();
                        let answered = decoders.answer_at_doorbell(1, &group, |_| true, |_| {});
                        assert_eq!(answered.ok(), Some(group.len()), "{i} in {schedule:?}");
                        placed = i + 1;
                    }
                    At::Take(i) => {
                        let decoders = r.dec.decoders();
                        let taken = decoders.place_at_take(1, &messages[i], |_| true, |_| {});
                        assert!(taken, "{i} in {schedule:?}");
                        placed = placed.max(i + 1);
                    }
                    At::Begin(i) => {
                        let mut dec = r.sender();
                        let queue = Some(QUEUES[queues[i]]);
                        let begun = dec.begin_taken(&r.device, &messages[i], queue, false);
                        open.insert(i, (dec, begun.unwrap().unwrap()));
                        placed = placed.max(i + 1);
                    }
                    At::Finish(i) => {
                        let (dec, begun) = open.remove(&i).unwrap();
                        let done = dec.finish_command_buffer(&r.device, &messages[i], begun);
                        assert_eq!(done.unwrap(), Ok(()));
                    }
                }
            }
            let mut holds: HashMap<ObjId, Vec<usize>> = HashMap::from([(in_place, Vec::new())]);
            for (i, work) in committed(&r.p.call_log().calls()).into_iter().enumerate() {
                for w in work {
                    let target = match w {
                        Work::Copy(from, to) if holds.contains_key(&from) => {
                            assert!(!holds.contains_key(&to), "{queues:?} {schedule:?}");
                            let bytes = holds[&from].clone();
                            holds.insert(to, bytes);
                            continue;
                        }
                        Work::Copy(_, to) | Work::Pass(to) => to,
                    };
                    let held = holds.get_mut(&target);
                    let held = held.unwrap_or_else(|| panic!("{queues:?} {schedule:?}"));
                    let before: Vec<usize> = (0..i).collect();
                    assert_eq!(*held, before, "buffer {i} of {queues:?} in {schedule:?}");
                    held.push(i);
                }
            }
            assert_eq!(holds[&r.id()], [0, 1, 2, 3], "{queues:?} {schedule:?}");
            assert_eq!(r.dec.context_state(1).unwrap().gone_len(), 0);
            ran += 1;
            changed += usize::from(r.is_own());
        }
        (ran, changed)
    }

    /// In every order the host can carry out four buffers of two queues in, each draws into a
    /// texture that holds what those posted before it drew, and nothing else, whichever of them
    /// changed the target and however many were begun or answered before it did. The target is
    /// changed in most orders, and in none twice.
    #[test]
    fn each_buffer_finds_what_those_before_it_drew_in_every_order() {
        let (ran, changed) = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..16)
                .map(|n| scope.spawn(move || drawn_in_every_order(n >> 1, n & 1 == 0)))
                .collect();
            (runs.into_iter().map(|run| run.join().unwrap()))
                .fold((0, 0), |all, one| (all.0 + one.0, all.1 + one.1))
        });
        assert!(changed * 2 > ran, "changed in {changed} of {ran} orders");
    }
}
