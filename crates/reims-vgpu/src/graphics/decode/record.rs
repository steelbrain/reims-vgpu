//! What makes each of the guest's objects again in another process, kept with the object: the
//! create message that made it, and the records of the objects that message named. A save writes
//! the records of the objects the guest holds, and of what they were made of
//! ([`GraphicsDecoder::export_records`]); a load carries the messages out again in their order
//! ([`crate::graphics::snapshot::LogRecord`]).
//!
//! **With the object.** An object's entry holds its record ([`Entry::record`]) and drops it with
//! the object: no list of creates is kept, and a destroy looks for nothing. An object whose
//! parent the guest destroyed keeps the parent's record (a pipeline its library's, a buffer its
//! heap's), as the platform's object keeps the parent.
//!
//! **Only where it serves.** Records are kept where the platform's blocks can be taken again at
//! their addresses in another process ([`GraphicsDecoder::keep_records`]), and nowhere else: a
//! device that cannot suspend its guest pays nothing for them.
//!
//! **A library's record** holds the library, not its bytes, which the platform's library already
//! holds and gives back at the save ([`Library::bytes`]).
//!
//! [`Library::bytes`]: reims_vgpu_vulkan::core::platform::resource::Library::bytes
//!
//! **What each names** goes with it: the ids of the objects its create named, and the ranges of
//! Private blocks its memory was placed in, so that the finished save can be read as a load would
//! carry it out ([`crate::graphics::snapshot::VgpuSnapshot::whole`]). A process may give a block
//! back, or an id to another object, while something it made there lives.
//!
//! **What is refused.** A save goes on only where every object can be made again as the guest
//! holds it ([`again`]): one whose make no record holds, one whose GPU address is no captured
//! block's or import's (`super::imports`) and is held by something, and one whose contents no
//! save carries yet refuse it, by kind. And a load checks each object it made against what the
//! guest read of the first one ([`numbers`]).
//!
//! **A texture's contents** lie in no block's bytes: the save asks each texture for its own
//! ([`GraphicsDecoder::texture_contents`]), and the load gives them back once every object is made
//! and every block has its bytes. A texture whose contents are another object's, a view's or one
//! over a buffer, is saved only with that object live and made again itself ([`Again::With`]).
//!
//! **A `Managed` object's** CPU copy is another object's bytes, and what the GPU wrote of it since
//! lies in its GPU copy: a buffer's in the Private block at its address, whose bytes the save
//! writes, once what the guest said it changed and what the GPU wrote to a texture over it have
//! reached the copy ([`GpuDevice::settle_managed_copies`]), and a texture's in its own contents.
//! Whether the GPU may have written a buffer's copy goes with it, as a number ([`numbers`]): what
//! a `didModifyRange:` brings to the copy hangs on it.
//!
//! [`GpuDevice::settle_managed_copies`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::settle_managed_copies
//!
//! **An indirect command buffer or a visible function table** lies in a block of the host's own,
//! which the save writes and the load takes again ([`super::object_blocks`]); its bytes are the
//! object's commands or entries, whoever wrote them, but for what the CPU set of a command that no
//! byte of it holds, which goes with them ([`super::object_blocks::SavedKept`]).
//!
//! **A video session** is made again by its create, and then given what its next pictures predict
//! from, the part of its stream it kept ([`super::GraphicsVideoSession::saved`]): a decoder's. An
//! encoder's is made again by no load, nor is a decoder's whose stream runs too long between the
//! pictures it can start at.
//!
//! **An object over an IOSurface** lies over its block's device cache, which a load gives the
//! block again from the `SURFACE_PAGES` that named it (`super::surface_cache::saved`): the
//! surface's bytes are the pages', or the save's own of a block with none, so the object is made
//! again whether or not another is live. The guest reads no GPU address of a buffer over one.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use reims_vgpu_graphics::wire::{
    RGFX_CMD_BUFFER_AT_OFFSET, RGFX_CMD_BUFFER_CREATE, RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
    RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
    RGFX_CMD_COMPUTE_PIPELINE_CREATE, RGFX_CMD_DEPTH_STENCIL_CREATE, RGFX_CMD_EVENT_CREATE,
    RGFX_CMD_FENCE_CREATE, RGFX_CMD_HEAP_CREATE, RGFX_CMD_HEAP_OVER_HOST_MEMORY,
    RGFX_CMD_HEAP_OVER_POOL, RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, RGFX_CMD_MANAGED_BUFFER_CREATE,
    RGFX_CMD_MANAGED_TEXTURE_CREATE, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_QUEUE_CREATE,
    RGFX_CMD_RENDER_PIPELINE_CREATE, RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_SHARED_EVENT_CREATE,
    RGFX_CMD_SHARED_TEXTURE_CREATE, RGFX_CMD_SHARED_TEXTURE_IMPORT, RGFX_CMD_TEXTURE_CREATE,
    RGFX_CMD_TEXTURE_FROM_BUFFER, RGFX_CMD_TEXTURE_FROM_IOSURFACE, RGFX_CMD_TEXTURE_VIEW,
    RGFX_CMD_VIDEO_SESSION_CREATE, RGFX_MANAGED_TEXTURE_TWO_COPIES, RgfxBufferOverPages,
    RgfxBufferOverSurfacePages, RgfxComputePipelineCreate, RgfxHeapOverHostMemory,
    RgfxManagedTextureCreate, RgfxMsgHeader, RgfxObjectDestroy, RgfxPageRun,
    RgfxRenderPipelineCreate, RgfxSharedTextureCreate, RgfxSharedTextureImport, RgfxSurfacePages,
};
use reims_vgpu_vulkan::core::num::ToUsize as _;
use reims_vgpu_vulkan::core::platform::function_table::VisibleFunctionTable as _;
use reims_vgpu_vulkan::core::platform::icb::IndirectCommandBuffer as _;
use reims_vgpu_vulkan::core::platform::made_again::Number;
use reims_vgpu_vulkan::core::platform::resource::{
    Buffer as _, ComputePipeline as _, Heap as _, Library as _, RenderPipeline as _, SamplerState,
    Texture as _,
};
use reims_vgpu_vulkan::core::platform::texture_contents::{Contents, ContentsInfo};
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};
use zerocopy::IntoBytes as _;

use super::census::{Census, OVER_NO_CACHE};
use super::imports::Imports;
use super::library::LibraryKey;
use super::shared_textures::SavedStorage;
use super::shares::SavedShare;
use super::tables::Entry;
use super::unkept::Kind;
use super::{GraphicsDecoder, HEAP_PAGE, ObjHandle, context_of, read, refused};
use crate::graphics::create_waits::is_pipeline_create;
use crate::graphics::snapshot::{LogRecord, Replay, SavedLibrary};

/// How many makes deep a record may lie (a view of a view of a texture in a heap is four): one
/// past it holds no parents and is made again by no load, so a guest that chains views without
/// end neither grows a record without end nor deepens the drop of one.
const DEEPEST: u32 = 64;

/// Whether the decoder keeps records, and their order.
#[derive(Default)]
pub(super) struct Records {
    on: AtomicBool,
    /// The number of the next record: a create's place among all contexts' creates.
    next: AtomicU64,
}

impl Records {
    /// The next record's place in the order.
    fn number(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }
}

/// How an object is made.
enum Make<P: Platform> {
    /// By this message.
    Message {
        create: Box<[u8]>,
        /// The last message that changed the object as a whole after its create (a rate map's
        /// reset, the note of a no-copy buffer's escape), carried out after it.
        changed: reims_vgpu_vulkan::core::sync::Mutex<Option<Box<[u8]>>>,
    },
    /// A library, from its bytes: known once it is made, which may be after a pipeline create
    /// named it.
    Library(OnceLock<MadeOf<P>>),
}

/// A library a record holds, and the key the device keeps it under with its keyed bytes' length,
/// where it keeps it under one.
struct MadeOf<P: Platform> {
    library: P::Library,
    key: Option<(LibraryKey, u64)>,
}

/// What makes one object again (the module's docs).
pub(crate) struct Record<P: Platform> {
    /// Its create's place among all.
    number: u64,
    obj_id: u64,
    make: Make<P>,
    /// The records of the objects its create named.
    parents: Box<[Arc<Record<P>>]>,
    /// How many makes deep it lies.
    depth: u32,
    /// The kind of an object its create named that no record makes again.
    unmade: Option<&'static str>,
    /// The ids of the objects its create named whose own creates the host refused.
    refused: Box<[u64]>,
    /// The ranges of its process's Private blocks its create placed memory in, each its GPU
    /// address and length.
    pins: Box<[(u64, u64)]>,
    /// A `Managed` texture over its CPU copy that was given a texture of the platform's own since
    /// ([`super::own_copy`]): its create is written with the mark of two copies.
    two_copies: AtomicBool,
}

impl<P: Platform> Record<P> {
    /// The `Managed` texture it makes is two copies from now on.
    pub(super) fn made_two_copies(&self) {
        self.two_copies.store(true, Ordering::Relaxed);
    }

    /// Its create, `create`, as a load is to carry it out.
    fn create_again(&self, create: &[u8]) -> Vec<u8> {
        if self.two_copies.load(Ordering::Relaxed)
            && let Some(mut m) = read::<RgfxManagedTextureCreate>(create)
        {
            m.flags |= RGFX_MANAGED_TEXTURE_TWO_COPIES;
            return m.as_bytes().to_vec();
        }
        create.to_vec()
    }

    /// The ids of the objects its create named, each once, in their order.
    fn names(&self) -> Vec<u64> {
        let parents = self.parents.iter().map(|parent| parent.obj_id);
        let mut names: Vec<u64> = parents.chain(self.refused.iter().copied()).collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// The message `message` that changed the object as a whole, in place of the one before it.
    pub(super) fn change(&self, message: &[u8]) {
        if let Make::Message { changed, .. } = &self.make {
            *changed.lock() = Some(message.into());
        }
    }

    /// The library is made: `library`, kept under `key`.
    pub(super) fn library_made(&self, library: &P::Library, key: Option<(LibraryKey, u64)>) {
        if let Make::Library(made) = &self.make {
            let _ = made.set(MadeOf {
                library: library.clone_ref(),
                key,
            });
        }
    }

    /// Its create's place among all.
    pub(super) fn number(&self) -> u64 {
        self.number
    }

    /// The resource id of a texture processes share, which lies over a storage of the host's
    /// (`super::shared_textures`).
    fn shared_texture(&self) -> Option<u64> {
        let Make::Message { create, .. } = &self.make else {
            return None;
        };
        match type_of(create) {
            RGFX_CMD_SHARED_TEXTURE_CREATE => {
                read::<RgfxSharedTextureCreate>(create).map(|m| m.resource_id)
            }
            RGFX_CMD_SHARED_TEXTURE_IMPORT => {
                read::<RgfxSharedTextureImport>(create).map(|m| m.resource_id)
            }
            _ => None,
        }
    }

    /// The number of the record whose create may import host pages of its own for the object: the
    /// object's, or that of the heap it lies in.
    pub(super) fn imports_pages(&self) -> Option<u64> {
        if let Make::Message { create, .. } = &self.make
            && matches!(
                type_of(create),
                RGFX_CMD_BUFFER_OVER_HOST_MEMORY
                    | RGFX_CMD_HEAP_OVER_HOST_MEMORY
                    | RGFX_CMD_BUFFER_OVER_PAGES
            )
        {
            return Some(self.number);
        }
        self.parents
            .iter()
            .find_map(|parent| parent.imports_pages())
    }

    /// The names of a pipeline's vertex and fragment functions, or its kernel's, for a refused
    /// save's line; none for any other object, or a mesh pipeline.
    pub(super) fn functions(&self) -> Vec<String> {
        let Make::Message { create, .. } = &self.make else {
            return Vec::new();
        };
        let names = match type_of(create) {
            RGFX_CMD_RENDER_PIPELINE_CREATE => read::<RgfxRenderPipelineCreate>(create).map(|m| {
                vec![
                    (m.vertex_name_offset, m.vertex_name_len),
                    (m.fragment_name_offset, m.fragment_name_len),
                ]
            }),
            RGFX_CMD_COMPUTE_PIPELINE_CREATE => {
                read::<RgfxComputePipelineCreate>(create).map(|m| vec![(m.name_offset, m.name_len)])
            }
            _ => None,
        };
        (names.unwrap_or_default().into_iter())
            .filter(|&(_, len)| len != 0)
            .filter_map(|(at, len)| {
                let name = create.get(at.to_usize()..)?.get(..len.to_usize())?;
                Some(String::from_utf8_lossy(name).into_owned())
            })
            .collect()
    }

    /// The number of the record of the buffer over an IOSurface's block the object lies over, or
    /// is.
    fn over_surface(&self) -> Option<u64> {
        if let Make::Message { create, .. } = &self.make
            && type_of(create) == RGFX_CMD_BUFFER_OVER_SURFACE_PAGES
        {
            return Some(self.number);
        }
        self.parents.iter().find_map(|parent| parent.over_surface())
    }

    /// The kind of an object whose make it lacks, its own library's among them.
    fn lacks(&self) -> Option<&'static str> {
        let unmade = match &self.make {
            Make::Library(made) => made.get().is_none().then_some("library"),
            Make::Message { .. } => None,
        };
        self.unmade.or(unmade)
    }
}

/// What the message being carried out leaves for the record of what it makes: its bytes, taken as
/// it begins, the records of the libraries still being made that it named, which no table
/// holds, and the ranges of Private blocks it placed memory in.
pub(super) struct Recording<P: Platform> {
    create: RefCell<Option<Box<[u8]>>>,
    making: RefCell<Vec<Arc<Record<P>>>>,
    pins: RefCell<Vec<(u64, u64)>>,
}

impl<P: Platform> Default for Recording<P> {
    fn default() -> Self {
        Recording {
            create: RefCell::new(None),
            making: RefCell::new(Vec::new()),
            pins: RefCell::new(Vec::new()),
        }
    }
}

impl<P: Platform> Recording<P> {
    /// The message is over: nothing it left is another's.
    pub(super) fn end(&mut self) {
        self.create.get_mut().take();
        self.making.get_mut().clear();
        self.pins.get_mut().clear();
    }
}

/// Whether a message of type `kind`, carried out by [`GraphicsDecoder::decode`], makes an object
/// whose record is the message.
pub(super) fn is_create(kind: u32) -> bool {
    matches!(
        kind,
        RGFX_CMD_EVENT_CREATE
            | RGFX_CMD_FENCE_CREATE
            | RGFX_CMD_SHARED_EVENT_CREATE
            | RGFX_CMD_QUEUE_CREATE
            | RGFX_CMD_SAMPLER_CREATE
            | RGFX_CMD_DEPTH_STENCIL_CREATE
            | RGFX_CMD_BUFFER_CREATE
            | RGFX_CMD_BUFFER_OVER_HOST_MEMORY
            | RGFX_CMD_BUFFER_OVER_PAGES
            | RGFX_CMD_BUFFER_OVER_SURFACE_PAGES
            | RGFX_CMD_BUFFER_AT_OFFSET
            | RGFX_CMD_MANAGED_BUFFER_CREATE
            | RGFX_CMD_HEAP_CREATE
            | RGFX_CMD_HEAP_OVER_HOST_MEMORY
            | RGFX_CMD_HEAP_OVER_POOL
            | RGFX_CMD_TEXTURE_CREATE
            | RGFX_CMD_TEXTURE_VIEW
            | RGFX_CMD_TEXTURE_FROM_BUFFER
            | RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER
            | RGFX_CMD_TEXTURE_FROM_IOSURFACE
            | RGFX_CMD_MANAGED_TEXTURE_CREATE
            | RGFX_CMD_SHARED_TEXTURE_CREATE
            | RGFX_CMD_VIDEO_SESSION_CREATE
    )
}

/// The numbers the guest read of `entry`'s object that the platform picked, which an object made
/// again has to answer: a buffer's or heap's GPU address, a texture's, an indirect command
/// buffer's or a visible function table's `gpuResourceID`, a sampler state's `gpuResourceID` and
/// resource index, and a pipeline state's `uniqueIdentifier` and `gpuResourceID`. 0 where there is
/// none, and for a buffer over an IOSurface, whose address the guest is not told.
pub(super) fn numbers<P: Platform>(entry: &Entry<P>) -> [u64; 2] {
    match &entry.handle {
        ObjHandle::Buffer(_) if entry.over_view => [0, 0],
        ObjHandle::Buffer(buffer) if entry.managed.is_some() => {
            [buffer.gpu_address(), u64::from(buffer.gpu_wrote())]
        }
        ObjHandle::Buffer(buffer) => [buffer.gpu_address(), 0],
        ObjHandle::Heap(heap) => [heap.gpu_address(), 0],
        // One given a texture of the platform's own answers the index the platform picked, which
        // the guest never read ([`super::own_copy`]).
        ObjHandle::Texture(_) if entry.managed.as_ref().is_some_and(|c| c.own.is_some()) => [0, 0],
        ObjHandle::Texture(texture) => [texture.gpu_resource_id(), 0],
        ObjHandle::Sampler(sampler) => [sampler.gpu_resource_id(), sampler.resource_index()],
        ObjHandle::Icb(icb) => [icb.gpu_resource_id(), 0],
        ObjHandle::FunctionTable(table) => [table.gpu_resource_id(), 0],
        ObjHandle::RenderPipeline(pipeline) => {
            [pipeline.unique_identifier(), pipeline.gpu_resource_id()]
        }
        ObjHandle::ComputePipeline(pipeline) => {
            [pipeline.unique_identifier(), pipeline.gpu_resource_id()]
        }
        _ => [0, 0],
    }
}

/// The number the replay of a create of type `kind` gives the object it makes, of the `numbers`
/// the guest read of the first ([`numbers`]): those the platform picks and the message does not
/// carry. The platform knows a pipeline state's `gpuResourceID` by its `uniqueIdentifier`
/// (`GpuDevice::hold_pipeline_ids`).
pub(crate) fn number_of(kind: u32, numbers: [u64; 2]) -> Option<Number> {
    match kind {
        RGFX_CMD_SAMPLER_CREATE => u32::try_from(numbers[1]).ok().map(Number::SamplerIndex),
        _ if is_pipeline_create(kind) => Some(Number::UniqueIdentifier(numbers[0])),
        // The last of a `Managed` one too; the platform asks it of no other.
        RGFX_CMD_MANAGED_BUFFER_CREATE | RGFX_CMD_BUFFER_OVER_HOST_MEMORY => {
            Some(Number::GpuWrote(numbers[1] != 0))
        }
        _ => None,
    }
}

/// Whether a load makes an object again as the guest holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Again {
    /// It does.
    Yes,
    /// It does where each object its create named is live and made again itself: a texture, whose
    /// bytes lie in one of theirs.
    With,
    /// It does not.
    No,
}

/// Whether `entry`'s object, over a block's device cache, lies over the cache a load gives the
/// block again, of `imports`' surfaces: the one the block had as the buffer over it was made.
fn over_saved_cache<P: Platform>(entry: &Entry<P>, imports: &Imports) -> bool {
    let since = entry
        .span
        .and_then(|(block, _)| imports.surfaces.since.get(&block));
    let made = entry.record.as_ref().and_then(|r| r.over_surface());
    since.zip(made).is_some_and(|(&since, made)| since < made)
}

/// Whether nothing holds the address of `entry`'s object, a no-copy buffer
/// ([`super::escape::Escape::unheld`]): a load makes it again wherever the platform places it.
fn unheld<P: Platform>(entry: &Entry<P>) -> bool {
    entry.escape.as_ref().is_some_and(|escape| escape.unheld())
}

/// The rule by which no load makes `entry`'s object again ([`again`]), for a refused save's line.
fn why_not<P: Platform>(entry: &Entry<P>, imports: &Imports) -> &'static str {
    if entry.record.as_ref().is_none_or(|r| r.lacks().is_some()) {
        return "whose make, or that of what it is made of, no record holds";
    }
    let over_cache = (entry.over_view && entry.over_cache) || entry.texels_in_cache();
    if over_cache && !over_saved_cache(entry, imports) {
        let named =
            (entry.span).is_some_and(|(block, _)| imports.surfaces.since.contains_key(&block));
        return if named {
            "over an IOSurface's block that was given another surface since"
        } else {
            OVER_NO_CACHE
        };
    }
    match &entry.handle {
        ObjHandle::Buffer(_) if entry.over_view => "over an IOSurface's own pages",
        ObjHandle::Texture(_) if entry.place.is_some() => "over an IOSurface's own pages",
        ObjHandle::Texture(_) => "whose contents the platform does not give",
        ObjHandle::Buffer(_) | ObjHandle::Heap(_) => {
            "whose address something holds, in no memory a load takes again there"
        }
        _ => "in memory of the platform's own",
    }
}

/// The numbers a load holds `entry`'s object, made again, to: the guest's ([`numbers`]), but 0, for
/// any, for the address of a buffer nothing holds it of ([`unheld`]) and that lies in none of the
/// memory a load takes again at its addresses, `imports`'.
fn numbers_kept<P: Platform>(entry: &Entry<P>, imports: &Imports) -> [u64; 2] {
    let [first, second] = numbers(entry);
    match &entry.handle {
        ObjHandle::Buffer(buffer)
            if unheld(entry) && !imports.hold(buffer.gpu_address(), buffer.length()) =>
        {
            [0, second]
        }
        _ => [first, second],
    }
}

/// Whether a load makes `entry`'s object again as the guest holds it: its record and those under
/// it make it, its contents lie in a captured block's bytes, in the VM's own memory, in the save's
/// own values, in a device cache a load gives its block again or in the contents its texture
/// gives, and a buffer or heap whose address something holds lies in the memory a load takes
/// again at its addresses, `imports`'.
fn again<P: Platform>(entry: &Entry<P>, imports: &Imports) -> Again {
    let in_cache = entry.texels_in_cache();
    let kept = match &entry.handle {
        // Made again from the entry itself.
        ObjHandle::Refused(_) => return Again::Yes,
        ObjHandle::Event(_)
        | ObjHandle::Fence(_)
        | ObjHandle::SharedEvent(_)
        | ObjHandle::CommandQueue(_)
        | ObjHandle::Library(_)
        | ObjHandle::Sampler(_)
        | ObjHandle::DepthStencil(_)
        | ObjHandle::RenderPipeline(_)
        | ObjHandle::ComputePipeline(_)
        | ObjHandle::RateMap(_)
        | ObjHandle::FunctionHandle(_)
        | ObjHandle::DynamicLibrary(_)
        // Not made yet: its create's replay makes it, at an address nothing holds.
        | ObjHandle::Late(_) => true,
        ObjHandle::Buffer(_) if entry.over_view => {
            entry.over_cache && over_saved_cache(entry, imports)
        }
        ObjHandle::Buffer(buffer) => {
            let kinds = matches!(
                entry.made_as(),
                None | Some(
                    Kind::Private
                        | Kind::Buffer
                        | Kind::Region
                        | Kind::Import
                        | Kind::Pages
                        | Kind::Managed
                        | Kind::ManagedUnified
                )
            );
            kinds && (imports.hold(buffer.gpu_address(), buffer.length()) || unheld(entry))
        }
        ObjHandle::Heap(heap) => {
            let kinds = matches!(
                entry.made_as(),
                None | Some(Kind::Private | Kind::Pool | Kind::Region)
            );
            kinds && imports.hold(heap.gpu_address(), 1)
        }
        ObjHandle::Texture(_) if in_cache => over_saved_cache(entry, imports),
        ObjHandle::Texture(texture) => {
            // One over an IOSurface's pages themselves is made again by no load: every surface has
            // a device cache where a VM can be suspended.
            entry.place.is_none() && texture.contents().is_ok()
        }
        // One in the platform's own memory is made again nowhere the guest can find it.
        ObjHandle::Icb(_) | ObjHandle::FunctionTable(_) => {
            (entry.own_block.as_ref()).is_some_and(|block| block.capture().is_some())
        }
        ObjHandle::VideoSession(hold) => hold.session().is_savable(),
    };
    if !kept || entry.record.as_ref().is_none_or(|r| r.lacks().is_some()) {
        return Again::No;
    }
    match &entry.handle {
        ObjHandle::Texture(_) if !in_cache => Again::With,
        _ => Again::Yes,
    }
}

/// The live objects one walk of the guest's finds that no load makes again
/// ([`GraphicsDecoder::unmade_again`]), each by its id and its record's number, which tells it
/// from another object given the id since.
#[derive(Debug, Default)]
pub(crate) struct Unmade(BTreeMap<(u64, Option<u64>), Census>);

impl Unmade {
    /// Those `later`, a walk after this one, found too, as it counted them.
    pub(crate) fn still(&self, mut later: Unmade) -> Unmade {
        later.0.retain(|object, _| self.0.contains_key(object));
        later
    }

    /// How many there are.
    pub(crate) fn objects(&self) -> usize {
        self.0.len()
    }

    /// Them by kind, for a refused save's line.
    pub(crate) fn census(self) -> Census {
        let mut census = Census::default();
        self.0.into_values().for_each(|one| census.merge(one));
        census
    }
}

/// A live texture whose contents a save asks for: what it is, the object, and what its own take,
/// or `None` where it holds nothing.
pub(crate) type TextureHeld<P> = (Holds, <P as Platform>::Texture, Option<ContentsInfo>);

/// The guest's objects as a save writes them.
pub(crate) struct SavedObjects {
    /// The libraries the records make, each once.
    pub(crate) libraries: Vec<SavedLibrary>,
    /// The records, in the order a load carries them out.
    pub(crate) records: Vec<LogRecord>,
    /// The shared events with a name, which their records name by their places here.
    pub(crate) shares: Vec<SavedShare>,
    /// The storages of the textures processes share, which their views' records name alike.
    pub(crate) storages: Vec<SavedStorage>,
}

/// Whose contents a save writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Holds {
    /// The texture of this id.
    Texture(u64),
    /// The shared storage at this place ([`SavedObjects::storages`]).
    Storage(u32),
}

impl<P: Platform> GraphicsDecoder<P> {
    /// Keeps a record of each object made from now on (the module's docs), and gives each that the
    /// guest picks no place for a block of its own ([`super::object_blocks`]). After
    /// [`Self::set_private_blocks`], whose source the blocks are of.
    pub(crate) fn keep_records(&self) {
        if let Some(blocks) = self.shared.private.get().and_then(|p| p.object_blocks()) {
            let _ = self.shared.object_blocks.set(blocks);
        }
        self.shared.records.on.store(true, Ordering::Relaxed);
    }

    /// Whether records are kept.
    pub(super) fn records(&self) -> bool {
        self.shared.records.on.load(Ordering::Relaxed)
    }

    /// `message`, which makes an object if it is carried out, is the record of what is stored next
    /// ([`Self::take_record`]).
    pub(super) fn record_create(&self, message: &[u8]) {
        if self.records() {
            *self.recording.create.borrow_mut() = Some(message.into());
        }
    }

    /// The message, a create, made nothing.
    pub(super) fn record_nothing(&self) {
        self.recording.create.borrow_mut().take();
    }

    /// The message, a create, places `length` bytes at GPU address `at`, in a Private block of its
    /// process's.
    pub(super) fn record_pin(&self, at: u64, length: u64) {
        if self.records() {
            self.recording.pins.borrow_mut().push((at, length));
        }
    }

    /// The message named the library `record` makes, while it was still being made.
    pub(super) fn record_making(&self, record: Option<&Arc<Record<P>>>) {
        self.recording.making.borrow_mut().extend(record.cloned());
    }

    /// The record of `obj_id`, which the message made or is to make, with those of the objects it
    /// named: `None` where records are not kept, or for an object whose make no record holds.
    pub(super) fn take_record(&self, obj_id: u64) -> Option<Arc<Record<P>>> {
        let create = self.recording.create.borrow_mut().take()?;
        let mut unmade = None;
        let mut refused = Vec::new();
        let pins = std::mem::take(&mut *self.recording.pins.borrow_mut());
        let mut parents: Vec<Arc<Record<P>>> = self.recording.making.borrow_mut().split_off(0);
        for view in self.views.borrow().iter() {
            view.each_found(|id, entry| {
                // The id's own entry before this make is no part of it.
                if id == obj_id {
                    return;
                }
                if matches!(entry.handle, ObjHandle::Refused(_)) {
                    refused.push(id);
                    return;
                }
                match &entry.record {
                    Some(record) => parents.push(Arc::clone(record)),
                    None => unmade = Some(super::census::kind(entry)),
                }
            });
        }
        let depth = parents.iter().map(|p| p.depth).max().unwrap_or(0) + 1;
        if depth > DEEPEST {
            parents.clear();
            unmade = Some("object made of a long chain of others");
        }
        let unmade = unmade.or_else(|| parents.iter().find_map(|p| p.unmade));
        Some(Arc::new(Record {
            number: self.shared.records.number(),
            obj_id,
            make: Make::Message {
                create,
                changed: reims_vgpu_vulkan::core::sync::Mutex::new(None),
            },
            parents: parents.into(),
            depth,
            unmade,
            refused: refused.into(),
            pins: pins.into(),
            two_copies: AtomicBool::new(false),
        }))
    }

    /// The record of library `obj_id`, whose make begins, where records are kept
    /// ([`Record::library_made`] ends it).
    pub(super) fn library_record(&self, obj_id: u64) -> Option<Arc<Record<P>>> {
        self.records().then(|| {
            Arc::new(Record {
                number: self.shared.records.number(),
                obj_id,
                make: Make::Library(OnceLock::new()),
                parents: Box::default(),
                depth: 1,
                unmade: None,
                refused: Box::default(),
                pins: Box::default(),
                two_copies: AtomicBool::new(false),
            })
        })
    }

    /// The guest's live objects no load of this build makes again, with `imports` the memory it
    /// takes again at its addresses ([`again`]).
    pub(crate) fn unmade_again(&self, imports: &Imports) -> Unmade {
        let mut unmade = Unmade::default();
        // The live objects made again, by their records' numbers, and the textures whose own
        // answer waits for theirs.
        let mut made = HashSet::new();
        let mut with = BTreeMap::new();
        for context in self.contexts_in_order() {
            context.for_each_live(|id, entry| {
                let number = entry.record.as_ref().map(|r| r.number);
                let one = |why| {
                    let mut one = Census::default();
                    one.add(entry);
                    one.why(why);
                    one.held(entry);
                    ((id, number), one)
                };
                match (again(entry, imports), &entry.record) {
                    (Again::With, Some(record)) => {
                        let one = one("over an object that is not made again");
                        with.insert(record.number, (Arc::clone(record), one));
                    }
                    (Again::Yes, _) => made.extend(number),
                    _ => unmade.0.extend([one(why_not(entry, imports))]),
                }
            });
        }
        // What a record is made of has a lower number.
        for (number, (record, one)) in with {
            if record.parents.iter().all(|p| made.contains(&p.number)) {
                made.insert(number);
            } else {
                unmade.0.extend([one]);
            }
        }
        unmade
    }

    /// The cached IOSurface block `pages` names was answered `OK`, its runs `runs`: what a load
    /// gives the block its device cache again by, where records are kept.
    pub(super) fn record_surface(&self, pages: &RgfxSurfacePages, runs: &[RgfxPageRun]) {
        if self.records() {
            let number = self.shared.records.number();
            self.surface_caches.note_named(number, pages, runs);
        }
    }

    /// The `SURFACE_PAGES` of the pages block at region offset `block` was carried out: the
    /// block's place among the creates, where records are kept, which tells an object over the
    /// pages it had before ([`Export::finish`]).
    pub(super) fn record_pages(&self, block: u64) {
        if self.records() {
            let number = self.shared.records.number();
            self.shared.surface_views.lock().pages_since(block, number);
        }
    }

    /// The live textures with contents of their own, or that hold nothing, in the order of their
    /// ids, then the shared storages: the object, and what its contents take ([`Contents`]; `None`
    /// for one that holds nothing). For a save of a device whose GPU work is done. Err: why one's
    /// can't be taken.
    pub(crate) fn texture_contents(&self) -> Result<Vec<TextureHeld<P>>, String> {
        let mut held = Vec::new();
        let mut refused = None;
        let mut hold = |of, texture: &P::Texture| {
            let info = match texture.contents() {
                Ok(Contents::Own(info)) => Some(info),
                Ok(Contents::Nothing) => None,
                Ok(Contents::Anothers) => return,
                Err(why) => {
                    refused = Some(format!("a texture's contents can't be saved: {why}"));
                    return;
                }
            };
            held.push((of, texture.clone_ref(), info));
        };
        for context in self.contexts_in_order() {
            context.for_each_live(|id, entry| match &entry.handle {
                ObjHandle::Texture(texture) if !entry.texels_in_cache() => {
                    hold(Holds::Texture(id), texture);
                }
                _ => {}
            });
        }
        for (at, one) in (0..).zip(self.shared.shared_textures.saved()) {
            hold(Holds::Storage(at), &one.storage);
        }
        held.sort_unstable_by_key(|&(id, ..)| id);
        refused.map_or(Ok(held), Err)
    }

    /// The live texture `of` names, for a load that gives it its contents.
    pub(crate) fn holder_made_again(&self, of: Holds) -> Option<P::Texture> {
        match of {
            Holds::Texture(obj_id) => self.texture_made_again(obj_id),
            Holds::Storage(at) => self.storage_made_again(at),
        }
    }

    /// Every object the guest holds, by kind.
    pub(crate) fn census(&self) -> Census {
        let mut census = Census::default();
        for context in self.contexts_in_order() {
            context.for_each_live(|_, entry| census.add(entry));
        }
        census
    }

    /// The live buffer `obj_id`, for a test to look at.
    #[cfg(test)]
    #[cfg(not(windows))]
    pub(crate) fn buffer_made_again(&self, obj_id: u64) -> Option<P::Buffer> {
        let context = self.context_state(context_of(obj_id))?;
        context.with_live(obj_id, |entry| match &entry.handle {
            ObjHandle::Buffer(buffer) => Some(buffer.clone_ref()),
            _ => None,
        })?
    }

    /// The live texture `obj_id`.
    pub(crate) fn texture_made_again(&self, obj_id: u64) -> Option<P::Texture> {
        let context = self.context_state(context_of(obj_id))?;
        context.with_live(obj_id, |entry| match &entry.handle {
            ObjHandle::Texture(texture) => Some(texture.clone_ref()),
            _ => None,
        })?
    }

    /// The records of the guest's objects and of what they were made of, each with the import of
    /// `imports` its create makes, for a save of a quiesced device every object of which can be
    /// made again ([`Self::unmade_again`]). Err: what of them the platform no longer gives, or an
    /// import a load can't make ahead of the rest.
    pub(crate) fn export_records(&self, imports: &Imports) -> Result<SavedObjects, String> {
        let mut export = Export::default();
        let mut refused = Vec::new();
        let shares = self.shared.shares.export();
        let storages = self.shared.shared_textures.saved();
        // An object holds one of either at most: each is of its own kind.
        let mut holds: HashMap<u64, u32> = (0..)
            .zip(&shares)
            .flat_map(|(at, share)| share.holders.iter().map(move |h| (h.obj_id, at)))
            .collect();
        holds.extend(
            (0..)
                .zip(&storages)
                .flat_map(|(at, one)| one.holders.iter().map(move |&id| (id, at))),
        );
        for context in self.contexts_in_order() {
            context.for_each_live(|id, entry| {
                if let ObjHandle::Refused(r) = &entry.handle {
                    refused.push((id, r.kind, r.cause == refused::Cause::Memory));
                    return;
                }
                export.live.insert(id);
                if let Some(record) = &entry.record {
                    let share = holds.get(&id).copied();
                    export.take(record, Some((share, numbers_kept(entry, imports))));
                }
            });
        }
        let mut objects = export.finish(imports)?;
        for (obj_id, kind, memory) in refused {
            objects.records.push(LogRecord {
                context: context_of(obj_id),
                obj_id,
                replay: Replay::Refused { kind, memory },
                numbers: [0, 0],
                import: None,
                names: Vec::new(),
                pins: Vec::new(),
            });
        }
        objects.shares = shares;
        objects.storages = storages.into_iter().map(|one| one.saved).collect();
        Ok(objects)
    }

    /// The contexts' states, by id.
    pub(super) fn contexts_in_order(&self) -> Vec<Arc<super::Context<P>>> {
        let mut contexts: Vec<_> = self.shared.contexts.lock().values().cloned().collect();
        contexts.sort_by_key(|c| c.id);
        contexts
    }

    /// Whether the live object `obj_id` answers `saved`, what a load holds it to
    /// ([`numbers_kept`]).
    pub(crate) fn answers_numbers(&self, obj_id: u64, saved: [u64; 2]) -> bool {
        let answers =
            |[first, second]: [u64; 2]| (saved[0] == 0 || saved[0] == first) && saved[1] == second;
        self.context_state(context_of(obj_id))
            .and_then(|context| context.with_live(obj_id, |entry| answers(numbers(entry))))
            .unwrap_or(false)
    }

    /// The numbers the guest read of the live object `obj_id` ([`numbers`]), for the tests.
    #[cfg(test)]
    #[cfg(not(windows))]
    pub(crate) fn numbers_of(&self, obj_id: u64) -> [u64; 2] {
        self.context_state(context_of(obj_id))
            .and_then(|context| context.with_live(obj_id, numbers))
            .expect("a live object")
    }

    /// How many of the guest's live objects have a record, for the tests.
    #[cfg(test)]
    #[cfg(not(windows))]
    pub(crate) fn records_held(&self) -> usize {
        let mut held = 0;
        for context in self.contexts_in_order() {
            context.for_each_live(|_, entry| held += usize::from(entry.record.is_some()));
        }
        held
    }

    /// `obj_id` stands for an object whose create, of type `kind`, the host refused, for memory
    /// where `memory`, as it did where the guest was suspended.
    pub(crate) fn replay_refused(&self, obj_id: u64, kind: u32, memory: bool) {
        let cause = if memory {
            refused::Cause::Memory
        } else {
            refused::Cause::Other
        };
        self.refuse(obj_id, kind, cause);
    }
}

/// A save's records as they are gathered.
struct Export<P: Platform> {
    /// Each record by its number, once, with what a live object's needs: the share of a shared
    /// event ([`super::shares`]) or the storage of a shared texture ([`super::shared_textures`]),
    /// and the numbers the guest read.
    records: BTreeMap<u64, (Arc<Record<P>>, Option<Taken>)>,
    /// The ids of the live objects.
    live: HashSet<u64>,
}

/// What a live object's record is saved with.
type Taken = (Option<u32>, [u64; 2]);

impl<P: Platform> Default for Export<P> {
    fn default() -> Self {
        Export {
            records: BTreeMap::new(),
            live: HashSet::new(),
        }
    }
}

impl<P: Platform> Export<P> {
    /// Takes `record` and those under it: `live` is what a live object's is saved with.
    fn take(&mut self, record: &Arc<Record<P>>, live: Option<Taken>) {
        match self.records.get_mut(&record.number) {
            Some((_, taken)) => {
                *taken = taken.or(live);
                return;
            }
            None => {
                let held = (Arc::clone(record), live);
                self.records.insert(record.number, held);
            }
        }
        for parent in &record.parents {
            self.take(parent, None);
        }
    }

    /// The records in their order, each library's bytes once, then the destroys of the objects the
    /// guest destroyed that others are made of. A create that makes one of `imports` is carried out
    /// ahead of the others, so the id of its object may name no other object of the records.
    fn finish(self, imports: &Imports) -> Result<SavedObjects, String> {
        let mut makes: HashMap<u64, usize> = HashMap::new();
        for (record, _) in self.records.values() {
            *makes.entry(record.obj_id).or_default() += 1;
        }
        let twice = |(number, (record, _)): (&u64, &(Arc<Record<P>>, Option<Taken>))| {
            imports.own.contains_key(number) && makes[&record.obj_id] > 1
        };
        if self.records.iter().any(twice) {
            return Err("an app still uses memory it let go of".to_owned());
        }
        let mut libraries: Vec<SavedLibrary> = Vec::new();
        let mut by_hash: HashMap<[u8; 32], u32> = HashMap::new();
        let mut records = Vec::with_capacity(self.records.len());
        let mut gone = Vec::new();
        // In the order a load carries them out: those that make an import come first.
        let mut all: Vec<_> = self.records.into_values().collect();
        all.sort_by_key(|(record, _)| !imports.own.contains_key(&record.number));
        // The number of the record that made the object each id names so far.
        let mut named: HashMap<u64, u64> = HashMap::new();
        for (record, live) in all {
            let obj_id = record.obj_id;
            let made = |p: &Arc<Record<P>>| named.get(&p.obj_id) == Some(&p.number);
            if !record.parents.iter().all(made) {
                return Err(format!(
                    "object {obj_id:#x} was made of one whose id names another"
                ));
            }
            named.insert(obj_id, record.number);
            let mut push = |replay, numbers, import| {
                let message = matches!(replay, Replay::Message(_));
                let (names, pins) = if message {
                    (record.names(), record.pins.to_vec())
                } else {
                    Default::default()
                };
                records.push(LogRecord {
                    context: context_of(obj_id),
                    obj_id,
                    replay,
                    numbers,
                    import,
                    names,
                    pins,
                });
            };
            let (share, numbers) = live.unwrap_or((None, [0, 0]));
            if let Some(resource_id) = record.shared_texture() {
                let at = share.ok_or("a shared texture lies over no storage")?;
                push(Replay::SharedTexture { at, resource_id }, numbers, None);
                continue;
            }
            match &record.make {
                _ if share.is_some() => {
                    push(
                        Replay::SharedEvent(share.unwrap_or_default()),
                        numbers,
                        None,
                    );
                }
                Make::Library(made) => {
                    let Some(MadeOf { library, key }) = made.get() else {
                        return Err(format!("library {obj_id:#x} is still being made"));
                    };
                    let gives = || format!("the platform gives no bytes of library {obj_id:#x}");
                    let hash = library.content_hash().ok_or_else(gives)?;
                    let at = match by_hash.get(&hash) {
                        Some(&at) => at,
                        None => {
                            let bytes = library.bytes().ok_or_else(gives)?;
                            let at = u32::try_from(libraries.len()).unwrap_or(u32::MAX);
                            libraries.push(SavedLibrary(bytes));
                            by_hash.insert(hash, at);
                            at
                        }
                    };
                    push(Replay::Library { at, key: *key }, numbers, None);
                }
                Make::Message { create, changed } => {
                    // Made over the pages its block had before these: the create would make it
                    // over these.
                    if let Some((block, true)) = pages_named(create)
                        && (imports.pages.since.get(&block))
                            .is_none_or(|&since| since > record.number)
                    {
                        return Err("an app still uses memory it let go of".to_owned());
                    }
                    let import = imports.own.get(&record.number).copied();
                    let create = record.create_again(create);
                    push(Replay::Message(create), numbers, import);
                    if let Some(changed) = &*changed.lock() {
                        records.push(LogRecord {
                            context: context_of(obj_id),
                            obj_id,
                            replay: Replay::Message(changed.to_vec()),
                            numbers: [0, 0],
                            import: None,
                            names: vec![obj_id],
                            pins: Vec::new(),
                        });
                    }
                }
            }
            // A live object of the same id is made after it, and takes its place as it is stored.
            if live.is_none() && !self.live.contains(&obj_id) && !gone.contains(&obj_id) {
                gone.push(obj_id);
            }
        }
        for obj_id in gone {
            let destroy = RgfxObjectDestroy {
                header: RgfxMsgHeader::of(
                    RGFX_CMD_OBJECT_DESTROY,
                    size_of::<RgfxObjectDestroy>(),
                    0,
                ),
                obj_id,
            };
            records.push(LogRecord {
                context: context_of(obj_id),
                obj_id,
                replay: Replay::Message(destroy.as_bytes().to_vec()),
                numbers: [0, 0],
                import: None,
                names: vec![obj_id],
                pins: Vec::new(),
            });
        }
        Ok(SavedObjects {
            libraries,
            records,
            shares: Vec::new(),
            storages: Vec::new(),
        })
    }
}

/// The block of the region whose `SURFACE_PAGES` `message`, a create, lies over, and whether it is
/// a pages block, not an IOSurface's; `None` for a create over none.
pub(crate) fn pages_named(message: &[u8]) -> Option<(u64, bool)> {
    match type_of(message) {
        RGFX_CMD_BUFFER_OVER_PAGES => {
            read::<RgfxBufferOverPages>(message).map(|m| (m.block_offset, true))
        }
        RGFX_CMD_BUFFER_OVER_SURFACE_PAGES => {
            read::<RgfxBufferOverSurfacePages>(message).map(|m| (m.block_offset, false))
        }
        _ => None,
    }
}

/// The bytes of the Shared pool `message`, a create, lies over: their offset and length.
pub(crate) fn pool_named(message: &[u8]) -> Option<(u64, u64)> {
    if type_of(message) != RGFX_CMD_HEAP_OVER_POOL {
        return None;
    }
    let heap = read::<RgfxHeapOverHostMemory>(message)?;
    let length = heap.size_bytes.checked_next_multiple_of(HEAP_PAGE)?;
    Some((heap.region_offset, length))
}

/// The message type of `message`; 0 for one too short to carry a header.
pub(crate) fn type_of(message: &[u8]) -> u32 {
    read::<RgfxMsgHeader>(message).map_or(0, |h| h.r#type)
}
