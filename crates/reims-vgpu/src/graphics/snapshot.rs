//! The `RVGSNAP1` codec of a graphics device's snapshot ([`VgpuSnapshot`]), which
//! [`super::GraphicsDevice::snapshot_save`] writes and [`super::GraphicsDevice::snapshot_load`]
//! reads.
//!
//! It is the snapshot's header ([`crate::snapshot_bytes`]). The bytes of the pool's pieces and of
//! the Private blocks a source gave follow it, each in the header's order, then the contents of
//! the textures the header names with some, piece by piece ([`write_contents`]), and
//! [`SNAPSHOT_END`] ends the snapshot.
//!
//! The guest's objects are the records that make them again, in the order a load carries them out
//! ([`LogRecord`], which the `decode::record` module keeps with each object), but for those whose
//! create imports host pages ([`LogRecord::import`]), which a load makes ahead of the others, after
//! the pages blocks ([`SurfacePagesRecord`]) and before anything else takes GPU memory. The
//! IOSurfaces' blocks get their device caches again ahead of the objects over them, their bytes
//! those of the surfaces' pages (`decode::surface_cache::saved`). A save is refused while the
//! guest holds an object no record makes again ([`super::GraphicsDevice::snapshot_save`]).

use std::collections::HashSet;

use reims_vgpu_graphics::snapshot::DeviceSnapshot;
use reims_vgpu_graphics::wire::{
    RGFX_CMD_OBJECT_DESTROY, RGFX_SURFACE_PAGES_PRIVATE, RgfxPageRun, RgfxSurfacePages,
    RgfxSurfacePagesLayout, RgfxTextureDescriptor,
};
use reims_vgpu_video::paravirt::SavedSession;
use reims_vgpu_video::paravirt::message::GuestUuid;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::icb::{KeptCommands, KeptCompute, KeptDispatch, KeptDraw};
use reims_vgpu_vulkan::core::platform::made_again::{ImportCapture, Number};
use reims_vgpu_vulkan::core::platform::resource::Texture as _;
use reims_vgpu_vulkan::core::platform::texture_contents::ContentsInfo;
use zerocopy::{FromBytes, IntoBytes};

use crate::error::Error;
use crate::pool::{
    BlockCapture, BlockHolds, MemoryClass, PoolCarveSnapshot, PoolPieceSnapshot, PoolSnapshot,
    PrivateBlockSnapshot, PrivateBlocksSnapshot, ReplayIdentity, SavedObjectBlock,
};
use crate::refused::Refused;
use crate::snapshot_bytes::{Reader, Writer, damaged};

use super::color::{self, ColorStaging, DisplayColor, Table};
use super::decode::early::SavedEarly;
use super::decode::object_blocks::{SavedDropped, SavedKept};
use super::decode::record::{Holds, TextureHeld};
use super::decode::shared_textures::SavedStorage;
use super::decode::shares::{SavedHolder, SavedShare};
use super::decode::{LibraryKey, LiveValues, record};

pub(crate) const SNAPSHOT_MAGIC: &[u8; 8] = b"RVGSNAP1";
/// Moves with every change of the header's layout and of what a record of it means. metal2vulkan's
/// replay identity tells only whether a captured block or import means the same to it, not whether
/// another build of this library wrote the save.
pub(crate) const SNAPSHOT_VERSION: u32 = 24;

/// The snapshot's last bytes, behind its blocks'.
pub(crate) const SNAPSHOT_END: [u8; 8] = *b"RVGSNEND";

/// The longest piece of a texture's contents a load reads: 16 MiB, four times
/// metal2vulkan-runtime's.
const PIECE_MAX: u64 = 16 << 20;

/// One step of making the guest's objects again: an object's create, a later change of it, or the
/// destroy of one that others were made of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LogRecord {
    pub(crate) context: u32,
    pub(crate) obj_id: u64,
    pub(crate) replay: Replay,
    /// The numbers the guest read of the object that the platform picked
    /// (`decode::record::numbers`), which the object made again has to answer; 0 where there is
    /// none.
    pub(crate) numbers: [u64; 2],
    /// The import of host pages the create makes, for the object alone or of the stretch of the
    /// region it lies in, which lies at its GPU address again.
    pub(crate) import: Option<ImportCapture>,
    /// The ids of the objects it names, which are made before it.
    pub(crate) names: Vec<u64>,
    /// The ranges of Private blocks the create places memory in, each its GPU address and length.
    pub(crate) pins: Vec<(u64, u64)>,
}

impl LogRecord {
    /// The number the platform is to give the object as it is made: its import's address, or of
    /// those the guest read (`decode::record::number_of`).
    pub(crate) fn number(&self) -> Option<Number> {
        if let Some(import) = self.import {
            return Some(Number::Import(import));
        }
        match &self.replay {
            Replay::Message(message) if self.numbers != [0, 0] => {
                record::number_of(record::type_of(message), self.numbers)
            }
            _ => None,
        }
    }

    /// What it makes, for a refused load's line.
    pub(crate) fn kind(&self) -> String {
        match &self.replay {
            Replay::Message(message) => format!("message {:#x}", record::type_of(message)),
            Replay::Library { .. } => "a library".to_owned(),
            Replay::SharedEvent(_) => "a shared event".to_owned(),
            Replay::SharedTexture { .. } => "a shared texture".to_owned(),
            Replay::Refused { .. } => "a refused object".to_owned(),
        }
    }
}

/// How a [`LogRecord`] is carried out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Replay {
    /// The wire message is decoded again.
    Message(Vec<u8>),
    /// The object is the library at this place of [`VgpuSnapshot::libraries`], kept under a key of
    /// its bytes, with their length, where it was.
    Library {
        at: u32,
        key: Option<(LibraryKey, u64)>,
    },
    /// The object holds the shared event at this place of [`VgpuSnapshot::shares`].
    SharedEvent(u32),
    /// The object is a view, at the guest's resource id, over the shared storage at this place of
    /// [`VgpuSnapshot::storages`].
    SharedTexture { at: u32, resource_id: u64 },
    /// The object stands for one whose create, of this message type, the host refused, for memory
    /// where `memory`.
    Refused { kind: u32, memory: bool },
}

/// A library's `.metallib` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SavedLibrary(pub(crate) Vec<u8>);

/// A pages block's view as a load makes it again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SavedView {
    /// What takes its pages' import at its GPU address again.
    pub(crate) import: ImportCapture,
    /// The GPU address of the view's first byte.
    pub(crate) gpu_address: u64,
    /// Whether the guest was told it.
    pub(crate) told: bool,
}

/// A pages block: its `SURFACE_PAGES`, and its view where it was made; or an IOSurface's block: the
/// `SURFACE_PAGES` that gives it its device cache again, or the ask it was answered `CACHE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SurfacePagesRecord {
    pub(crate) pages: RgfxSurfacePages,
    pub(crate) runs: Vec<RgfxPageRun>,
    pub(crate) flags: u32,
    pub(crate) layout: Option<RgfxSurfacePagesLayout>,
    pub(crate) view: Option<SavedView>,
    /// Whether it has a view that a load makes again wherever the platform places it: one whose
    /// import the platform gives at no address again, and whose address the guest was not told.
    pub(crate) view_elsewhere: bool,
}

impl SurfacePagesRecord {
    /// Whether it is a pages block, not an IOSurface's.
    pub(crate) fn is_pages_block(&self) -> bool {
        self.flags & RGFX_SURFACE_PAGES_PRIVATE != 0
    }
}

/// What a display shows.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SavedDisplay {
    /// The IOSurface it shows, 0 for its scanout.
    pub(crate) surface: u32,
    /// Its colour, as it shows it.
    pub(crate) color: DisplayColor,
    /// The colour stages its next present takes, and those whose parts are not all in.
    pub(crate) staging: ColorStaging,
}

/// A [`super::GraphicsDevice`]'s snapshot, as `RVGSNAP1` carries it.
pub(crate) struct VgpuSnapshot {
    pub(crate) device_snapshot: Vec<u8>,
    /// The identity of the source of the pool's pieces and the Private blocks
    /// ([`crate::pool::BlockSource::replay_identity`]), whose captures mean something to a source
    /// of the same bytes alone; empty where the platform gives no blocks.
    pub(crate) replay_identity: ReplayIdentity,
    pub(crate) shared_pool: Option<PoolSnapshot>,
    pub(crate) private_blocks: PrivateBlocksSnapshot,
    pub(crate) id_chunks: Vec<u32>,
    pub(crate) surface_pages: Vec<SurfacePagesRecord>,
    /// The libraries the records name, each once.
    pub(crate) libraries: Vec<SavedLibrary>,
    /// The shared events processes named for one another, which the records name.
    pub(crate) shares: Vec<SavedShare>,
    pub(crate) live_records: Vec<LogRecord>,
    /// The storages of the textures processes share, which the records name.
    pub(crate) storages: Vec<SavedStorage>,
    /// The textures whose contents are their own: what they take, or `None` for one that held
    /// nothing.
    pub(crate) texture_contents: Vec<(Holds, Option<ContentsInfo>)>,
    /// The blocks the guest's indirect command buffers and visible function tables lie in.
    pub(crate) object_blocks: Vec<SavedObjectBlock>,
    /// The platform's own zeros the commands of its indirect command buffers name.
    pub(crate) command_zeros: Option<BlockCapture>,
    /// The commands the decoder drops of the indirect command buffers.
    pub(crate) dropped_commands: Vec<SavedDropped>,
    /// What the CPU set of the indirect command buffers' commands that their bytes don't hold.
    pub(crate) kept_commands: Vec<SavedKept>,
    /// The `uniqueIdentifier` the next pipeline state takes: those below are the guest's.
    pub(crate) next_identifier: u64,
    /// What each display shows, display `i`'s at index `i`.
    pub(crate) displays: Vec<SavedDisplay>,
    /// The command buffers the guest's processes were still encoding whose first ops had come.
    pub(crate) early: Vec<SavedEarly>,
    pub(crate) live_values: LiveValues,
    /// The sessions the guest has open of VideoToolbox's paravirtual path.
    pub(crate) paravirtual_videos: Vec<SavedSession>,
}

struct Enc(Vec<u8>);

impl Enc {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    /// `items` behind their count, each as `each` writes it ([`Dec::read_vec`]).
    fn list<T>(&mut self, items: &[T], mut each: impl FnMut(&mut Self, &T)) {
        self.u32(items.len() as u32);
        for item in items {
            each(self, item);
        }
    }
    fn capture(&mut self, c: Option<BlockCapture>) {
        match c {
            None => self.u8(0),
            Some(c) => {
                self.u8(1);
                self.u8(match c.class {
                    MemoryClass::Shared => 0,
                    MemoryClass::Private => 1,
                });
                self.u64(c.alloc_len);
                self.u64(c.offset);
                self.u64(c.len);
                self.u64(c.gpu_address);
                self.u64(c.opaque_buffer_address);
                self.u64(c.opaque_memory_address);
                self.u8(u8::from(c.buffers_only));
                self.u8(u8::from(c.host_mapped));
            }
        }
    }
    /// The entries of a colour stage's table.
    fn entries(&mut self, entries: &[[f32; 4]]) {
        self.u32(entries.len() as u32);
        for v in entries.iter().flatten() {
            self.u32(v.to_bits());
        }
    }
    /// A colour stage's table, or that it is off.
    fn table(&mut self, table: Option<&Table>) {
        self.u8(u8::from(table.is_some()));
        if let Some(table) = table {
            self.entries(table);
        }
    }
    fn display(&mut self, display: &SavedDisplay) {
        self.u32(display.surface);
        for table in &display.color.stages {
            self.table(table.as_ref());
        }
        for set in &display.staging.staged.stages {
            self.u8(u8::from(set.is_some()));
            if let Some(table) = set {
                self.table(table.as_ref());
            }
        }
        for building in &display.staging.building {
            self.u8(u8::from(building.is_some()));
            if let Some((count, so_far)) = building {
                self.u32(*count);
                self.entries(so_far);
            }
        }
    }
    fn import(&mut self, c: Option<ImportCapture>) {
        self.u8(u8::from(c.is_some()));
        if let Some(c) = c {
            self.u8(u8::from(c.imported));
            for v in [
                c.alloc_len,
                c.offset,
                c.len,
                c.gpu_address,
                c.opaque_buffer_address,
                c.opaque_memory_address,
            ] {
                self.u64(v);
            }
        }
    }
}

struct Dec<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }
    fn checked_count(&mut self, min_item_bytes: usize) -> Option<usize> {
        let count = usize::try_from(self.u32()?).ok()?;
        let min_bytes = min_item_bytes.max(1);
        if count > self.remaining() / min_bytes {
            return None;
        }
        Some(count)
    }
    fn read_vec<T>(
        &mut self,
        min_item_bytes: usize,
        mut f: impl FnMut(&mut Self) -> Option<T>,
    ) -> Option<Vec<T>> {
        let count = self.checked_count(min_item_bytes)?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(f(self)?);
        }
        Some(out)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn bytes(&mut self) -> Option<Vec<u8>> {
        let n = usize::try_from(self.u64()?).ok()?;
        Some(self.take(n)?.to_vec())
    }
    fn text(&mut self) -> Option<String> {
        String::from_utf8(self.bytes()?).ok()
    }
    fn capture(&mut self) -> Option<Option<BlockCapture>> {
        match self.u8()? {
            0 => Some(None),
            1 => {
                let class = match self.u8()? {
                    0 => MemoryClass::Shared,
                    1 => MemoryClass::Private,
                    _ => return None,
                };
                Some(Some(BlockCapture {
                    class,
                    alloc_len: self.u64()?,
                    offset: self.u64()?,
                    len: self.u64()?,
                    gpu_address: self.u64()?,
                    opaque_buffer_address: self.u64()?,
                    opaque_memory_address: self.u64()?,
                    imported: false,
                    buffers_only: self.flag()?,
                    host_mapped: self.flag()?,
                }))
            }
            _ => None,
        }
    }
    fn kept(&mut self) -> Option<KeptCommands> {
        Some(KeptCommands {
            first: self.u32()?,
            count: self.u32()?,
            pipeline: self.u64()?,
            draw: match self.flag()? {
                false => None,
                true => {
                    let primitive_type = self.u32()?;
                    let (indexed, index_type) = (self.flag()?, self.u32()?);
                    Some(KeptDraw {
                        primitive_type,
                        index_type: indexed.then_some(index_type),
                    })
                }
            },
            strides: self.read_vec(4, Dec::u32)?,
            barrier: self.flag()?,
            compute: match self.flag()? {
                false => None,
                true => Some(KeptCompute {
                    dispatch: match self.flag()? {
                        false => None,
                        true => Some(KeptDispatch {
                            threads: self.flag()?,
                            grid: [self.u32()?, self.u32()?, self.u32()?],
                            threadgroup: [self.u32()?, self.u32()?, self.u32()?],
                        }),
                    },
                    threadgroup_memory: self.read_vec(4, Dec::u32)?,
                    imageblock: [self.u32()?, self.u32()?],
                }),
            },
        })
    }
    fn entries(&mut self) -> Option<Vec<[f32; 4]>> {
        self.read_vec(16, |d| {
            let [x, y, z, w] = [d.u32()?, d.u32()?, d.u32()?, d.u32()?];
            Some([x, y, z, w].map(f32::from_bits))
        })
    }
    /// The table of colour stage `stage`, `None` inside where it is off.
    fn table(&mut self, stage: usize) -> Option<Option<Table>> {
        if !self.flag()? {
            return Some(None);
        }
        let entries = self.entries()?;
        let fits = u32::try_from(entries.len()).is_ok_and(|n| color::holds(stage, n));
        fits.then(|| Some(Table::from(entries)))
    }
    fn display(&mut self) -> Option<SavedDisplay> {
        let mut display = SavedDisplay {
            surface: self.u32()?,
            ..SavedDisplay::default()
        };
        for (stage, table) in display.color.stages.iter_mut().enumerate() {
            *table = self.table(stage)?;
        }
        for (stage, set) in display.staging.staged.stages.iter_mut().enumerate() {
            if self.flag()? {
                *set = Some(self.table(stage)?);
            }
        }
        for (stage, building) in display.staging.building.iter_mut().enumerate() {
            if self.flag()? {
                let count = self.u32().filter(|&count| color::holds(stage, count))?;
                let so_far = self.entries()?;
                if so_far.len() >= usize::try_from(count).ok()? {
                    return None;
                }
                *building = Some((count, so_far));
            }
        }
        Some(display)
    }
    fn import(&mut self) -> Option<Option<ImportCapture>> {
        if !self.flag()? {
            return Some(None);
        }
        Some(Some(ImportCapture {
            imported: self.flag()?,
            alloc_len: self.u64()?,
            offset: self.u64()?,
            len: self.u64()?,
            gpu_address: self.u64()?,
            opaque_buffer_address: self.u64()?,
            opaque_memory_address: self.u64()?,
        }))
    }
}

/// Whether `at` is a place in `list`.
fn index<T>(at: u32, list: &[T]) -> bool {
    usize::try_from(at).is_ok_and(|at| at < list.len())
}

impl VgpuSnapshot {
    /// Reads `header`, a save's own, as a load does, before a byte of it goes to the host: what a
    /// load would refuse refuses the save, while its guest can still run on. `pool` is where the
    /// guest's Shared pool starts. Err: what a load would not find.
    pub(crate) fn read_back(header: &[u8], pool: Option<u64>) -> Result<(), String> {
        let read = VgpuSnapshot::decode(header).ok_or("a load does not read it")?;
        if read.encode() != header {
            return Err("a load reads something else in it".to_owned());
        }
        read.whole(pool)
    }

    /// Whether what each step of a load names is there as the load carries it out: the object it
    /// is made of, made before it and not destroyed yet; the Private block, the block of the
    /// Shared pool, which starts at `pool`, or the `SURFACE_PAGES` its memory lies in; and the
    /// object whose contents or values the snapshot holds. Err: what is not.
    pub(crate) fn whole(&self, pool: Option<u64>) -> Result<(), String> {
        let mut device = self.device_snapshot.as_slice();
        if DeviceSnapshot::decode(&mut device).is_none() || !device.is_empty() {
            return Err("the device's own state does not read back".to_owned());
        }
        let mut made: HashSet<u64> = HashSet::new();
        // Those that import host pages come first ([`super::GraphicsControl::replay_imports`]).
        let imports = self.live_records.iter().filter(|r| r.import.is_some());
        let rest = self.live_records.iter().filter(|r| r.import.is_none());
        for record in imports.chain(rest) {
            let id = record.obj_id;
            self.finds(record, &made, pool)
                .map_err(|what| format!("object {id:#x}, {}: no {what}", record.kind()))?;
            match &record.replay {
                Replay::Message(message) if record::type_of(message) == RGFX_CMD_OBJECT_DESTROY => {
                    made.remove(&id);
                }
                _ => {
                    made.insert(id);
                }
            }
        }
        let contents = self.texture_contents.iter().filter_map(|(of, _)| match of {
            Holds::Texture(id) => Some(*id),
            Holds::Storage(_) => None,
        });
        let values = &self.live_values;
        let mut held = (contents)
            .chain(self.object_blocks.iter().map(|one| one.obj_id))
            .chain(self.dropped_commands.iter().map(|one| one.obj_id))
            .chain(self.kept_commands.iter().map(|one| one.obj_id))
            .chain(
                (self.kept_commands.iter())
                    .flat_map(|one| &one.kept)
                    .map(|kept| kept.pipeline)
                    .filter(|&pipeline| pipeline != 0),
            )
            .chain(
                self.shares
                    .iter()
                    .flat_map(|s| &s.holders)
                    .map(|h| h.obj_id),
            )
            .chain(values.events.iter().map(|&(id, _)| id))
            .chain(values.shared_events.iter().map(|&(id, _)| id))
            .chain(values.buffers.iter().map(|&(id, _)| id))
            .chain(values.video_sessions.iter().map(|&(id, _)| id));
        match held.find(|id| !made.contains(id)) {
            Some(id) => Err(format!(
                "no object {id:#x}, whose contents or value it holds"
            )),
            None => Ok(()),
        }
    }

    /// Whether `record` finds what it names, the objects `made` so far among it ([`Self::whole`]).
    /// Err: what it does not.
    fn finds(
        &self,
        record: &LogRecord,
        made: &HashSet<u64>,
        pool: Option<u64>,
    ) -> Result<(), String> {
        if let Some(id) = record.names.iter().find(|id| !made.contains(id)) {
            return Err(format!("object {id:#x}"));
        }
        let holds = |first: u64, whole: u64, at: u64, length: u64| {
            (at.checked_sub(first))
                .and_then(|offset| offset.checked_add(length))
                .is_some_and(|end| end <= whole)
        };
        for &(at, length) in &record.pins {
            let blocks = &self.private_blocks.blocks;
            if !(blocks.iter()).any(|b| holds(b.gpu_address, b.len, at, length)) {
                return Err(format!("Private block at {at:#x}"));
            }
        }
        let Replay::Message(message) = &record.replay else {
            return Ok(());
        };
        if let Some((block, private)) = record::pages_named(message) {
            let named = |pages: &SurfacePagesRecord| {
                pages.pages.block_offset == block && pages.is_pages_block() == private
            };
            if !self.surface_pages.iter().any(named) {
                return Err(format!("pages of the block at {block:#x}"));
            }
        }
        if let Some((offset, length)) = record::pool_named(message) {
            let at = pool.and_then(|pool| pool.checked_add(offset));
            let mut carves = self.shared_pool.iter().flat_map(|pool| &pool.carves);
            let held = at.is_some_and(|at| {
                carves.any(|c| c.context == record.context && holds(c.gpa, c.len, at, length))
            });
            if !held {
                return Err(format!("block of the Shared pool at {offset:#x}"));
            }
        }
        Ok(())
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut e = Enc(Vec::with_capacity(64 * 1024));
        e.0.extend_from_slice(SNAPSHOT_MAGIC);
        e.u32(SNAPSHOT_VERSION);
        e.bytes(&self.device_snapshot);
        let identity = &self.replay_identity;
        e.bytes(&identity.bytes);
        e.bytes(identity.build.as_bytes());
        e.bytes(identity.card.as_bytes());
        e.u64(identity.registry_id);
        e.bytes(identity.driver.as_bytes());

        match &self.shared_pool {
            None => e.u8(0),
            Some(pool) => {
                e.u8(1);
                e.u64(pool.serial);
                e.list(&pool.pieces, |e, p| {
                    e.u64(p.gpa);
                    e.u64(p.len);
                    e.u64(p.gpu_address);
                    e.capture(p.capture);
                });
                e.list(&pool.carves, |e, c| {
                    e.u64(c.gpa);
                    e.u32(c.context);
                    e.u64(c.len);
                    e.u64(c.serial);
                    e.u64(c.gpu_address);
                    // 1 for an address the host picked for a block with none, which no GPU's
                    // source gives.
                    e.u8(0);
                });
            }
        }

        e.u64(self.private_blocks.serial);
        e.list(&self.private_blocks.blocks, |e, b| {
            e.u64(b.gpu_address);
            e.u32(b.context);
            e.u64(b.len);
            e.u64(b.serial);
            e.u8(match b.holds {
                BlockHolds::Anything => 0,
                BlockHolds::Buffers => 1,
            });
            e.capture(b.capture);
        });

        e.list(&self.id_chunks, |e, &c| e.u32(c));

        e.list(&self.surface_pages, |e, sp| {
            e.bytes(sp.pages.as_bytes());
            e.list(&sp.runs, |e, r| e.bytes(r.as_bytes()));
            e.u32(sp.flags);
            match &sp.layout {
                None => e.u8(0),
                Some(l) => {
                    e.u8(1);
                    e.bytes(l.as_bytes());
                }
            }
            e.import(sp.view.map(|view| view.import));
            if let Some(view) = sp.view {
                e.u64(view.gpu_address);
                e.u8(u8::from(view.told));
            }
            e.u8(u8::from(sp.view_elsewhere));
        });

        e.list(&self.libraries, |e, library| e.bytes(&library.0));
        e.list(&self.shares, |e, share| {
            e.u64(share.value);
            e.list(&share.holders, |e, h| {
                e.u64(h.obj_id);
                e.u64(h.listen_queue);
                e.u8(u8::from(h.owed));
            });
            e.list(&share.names, |e, &name| e.u64(name));
            e.u8(u8::from(share.released_late));
        });
        e.list(&self.storages, |e, storage| {
            e.bytes(storage.desc.as_bytes());
            e.list(&storage.names, |e, &name| e.u64(name));
        });
        e.list(&self.live_records, |e, r| {
            e.u32(r.context);
            e.u64(r.obj_id);
            e.u64(r.numbers[0]);
            e.u64(r.numbers[1]);
            e.import(r.import);
            e.list(&r.names, |e, &name| e.u64(name));
            e.list(&r.pins, |e, &(at, length)| {
                e.u64(at);
                e.u64(length);
            });
            match &r.replay {
                Replay::Message(message) => {
                    e.u8(0);
                    e.bytes(message);
                }
                Replay::Library { at, key } => {
                    e.u8(1);
                    e.u32(*at);
                    match key {
                        None => e.u8(0),
                        Some((key, size)) => {
                            e.u8(1);
                            e.0.extend_from_slice(key);
                            e.u64(*size);
                        }
                    }
                }
                Replay::SharedEvent(at) => {
                    e.u8(2);
                    e.u32(*at);
                }
                Replay::Refused { kind, memory } => {
                    e.u8(3);
                    e.u32(*kind);
                    e.u8(u8::from(*memory));
                }
                Replay::SharedTexture { at, resource_id } => {
                    e.u8(4);
                    e.u32(*at);
                    e.u64(*resource_id);
                }
            }
        });
        e.list(&self.texture_contents, |e, (of, info)| {
            match *of {
                Holds::Texture(id) => {
                    e.u8(0);
                    e.u64(id);
                }
                Holds::Storage(at) => {
                    e.u8(1);
                    e.u32(at);
                }
            }
            match info {
                None => e.u8(0),
                Some(info) => {
                    e.u8(1);
                    e.0.extend_from_slice(&info.form);
                    e.u64(info.len);
                    e.u32(info.pieces);
                    e.u64(info.largest_piece);
                }
            }
        });
        e.list(&self.object_blocks, |e, one| {
            e.u64(one.obj_id);
            e.capture(Some(one.capture));
        });
        e.capture(self.command_zeros);
        e.list(&self.dropped_commands, |e, one| {
            e.u64(one.obj_id);
            e.u64(one.index);
            e.u8(u8::from(one.memory));
        });
        e.list(&self.kept_commands, |e, one| {
            e.u64(one.obj_id);
            e.list(&one.kept, |e, kept| {
                e.u32(kept.first);
                e.u32(kept.count);
                e.u64(kept.pipeline);
                e.u8(u8::from(kept.draw.is_some()));
                if let Some(draw) = kept.draw {
                    e.u32(draw.primitive_type);
                    e.u8(u8::from(draw.index_type.is_some()));
                    e.u32(draw.index_type.unwrap_or(0));
                }
                e.list(&kept.strides, |e, &stride| e.u32(stride));
                e.u8(u8::from(kept.barrier));
                e.u8(u8::from(kept.compute.is_some()));
                if let Some(compute) = &kept.compute {
                    e.u8(u8::from(compute.dispatch.is_some()));
                    if let Some(dispatch) = compute.dispatch {
                        e.u8(u8::from(dispatch.threads));
                        let sizes = [dispatch.grid, dispatch.threadgroup];
                        sizes.as_flattened().iter().for_each(|&axis| e.u32(axis));
                    }
                    e.list(&compute.threadgroup_memory, |e, &length| e.u32(length));
                    compute.imageblock.iter().for_each(|&side| e.u32(side));
                }
            });
        });
        e.u64(self.next_identifier);

        e.list(&self.displays, Enc::display);
        e.list(&self.early, |e, early| {
            e.u64(early.queue_obj_id);
            e.u64(early.cb_obj_id);
            e.bytes(&early.ops);
        });

        let live = &self.live_values;
        for events in [&live.events, &live.shared_events] {
            e.list(events, |e, &(id, val)| {
                e.u64(id);
                e.u64(val);
            });
        }
        for values in [&live.buffers, &live.surface_caches, &live.video_sessions] {
            e.list(values, |e, (id, bytes)| {
                e.u64(*id);
                e.bytes(bytes);
            });
        }
        e.u8(u8::from(live.copy_pieces));
        e.list(&self.paravirtual_videos, |e, video| {
            e.0.extend_from_slice(&video.uuid.0);
            e.bytes(&video.bytes);
        });
        e.0
    }

    /// Refuses the header `data` of a snapshot in another version's layout, which
    /// [`Self::decode`] cannot tell from a damaged one.
    pub(crate) fn of_this_version(data: &[u8]) -> Result<(), Refused> {
        let mut d = Dec { buf: data, pos: 0 };
        let named = d.take(8).is_some_and(|magic| magic == SNAPSHOT_MAGIC);
        match d.u32() {
            Some(SNAPSHOT_VERSION) if named => Ok(()),
            Some(_) if named => Err(Refused::load(
                Error::InvalidArgument,
                "the VM was suspended by another version of reims-vgpu".to_owned(),
            )),
            _ => Err(damaged()),
        }
    }

    pub(crate) fn decode(data: &[u8]) -> Option<Self> {
        let mut d = Dec { buf: data, pos: 0 };
        if d.take(8)? != SNAPSHOT_MAGIC {
            return None;
        }
        if d.u32()? != SNAPSHOT_VERSION {
            return None;
        }
        let device_snapshot = d.bytes()?;
        let replay_identity = ReplayIdentity {
            bytes: d.bytes()?,
            build: d.text()?,
            card: d.text()?,
            registry_id: d.u64()?,
            driver: d.text()?,
        };

        let shared_pool = match d.u8()? {
            0 => None,
            1 => {
                let serial = d.u64()?;
                let pieces = d.read_vec(25, |d| {
                    Some(PoolPieceSnapshot {
                        gpa: d.u64()?,
                        len: d.u64()?,
                        gpu_address: d.u64()?,
                        capture: d.capture()?,
                    })
                })?;
                let carves = d.read_vec(37, |d| {
                    let carve = PoolCarveSnapshot {
                        gpa: d.u64()?,
                        context: d.u32()?,
                        len: d.u64()?,
                        serial: d.u64()?,
                        gpu_address: d.u64()?,
                    };
                    (d.u8()? == 0).then_some(carve)
                })?;
                Some(PoolSnapshot {
                    serial,
                    pieces,
                    carves,
                })
            }
            _ => return None,
        };

        let pb_serial = d.u64()?;
        let blocks = d.read_vec(30, |d| {
            Some(PrivateBlockSnapshot {
                gpu_address: d.u64()?,
                context: d.u32()?,
                len: d.u64()?,
                serial: d.u64()?,
                holds: match d.u8()? {
                    0 => BlockHolds::Anything,
                    1 => BlockHolds::Buffers,
                    _ => return None,
                },
                capture: d.capture()?,
            })
        })?;
        let private_blocks = PrivateBlocksSnapshot {
            serial: pb_serial,
            blocks,
        };

        let id_chunks = d.read_vec(4, Dec::u32)?;

        let surface_pages = d.read_vec(19, |d| {
            let pages_b = d.bytes()?;
            let (pages, _) = RgfxSurfacePages::read_from_prefix(&pages_b).ok()?;
            let runs = d.read_vec(8 + std::mem::size_of::<RgfxPageRun>(), |d| {
                let rb = d.bytes()?;
                let (r, _) = RgfxPageRun::read_from_prefix(&rb).ok()?;
                Some(r)
            })?;
            let flags = d.u32()?;
            let layout = match d.u8()? {
                0 => None,
                1 => {
                    let lb = d.bytes()?;
                    let (l, _) = RgfxSurfacePagesLayout::read_from_prefix(&lb).ok()?;
                    Some(l)
                }
                _ => return None,
            };
            let view = match d.import()? {
                None => None,
                Some(import) => Some(SavedView {
                    import,
                    gpu_address: d.u64()?,
                    told: d.flag()?,
                }),
            };
            Some(SurfacePagesRecord {
                pages,
                runs,
                flags,
                layout,
                view,
                view_elsewhere: d.flag()?,
            })
        })?;

        let libraries = d.read_vec(8, |d| Some(SavedLibrary(d.bytes()?)))?;
        let shares = d.read_vec(17, |d| {
            Some(SavedShare {
                value: d.u64()?,
                holders: d.read_vec(17, |d| {
                    Some(SavedHolder {
                        obj_id: d.u64()?,
                        listen_queue: d.u64()?,
                        owed: d.flag()?,
                    })
                })?,
                names: d.read_vec(8, Dec::u64)?,
                released_late: d.flag()?,
            })
        })?;
        let storages = d.read_vec(12, |d| {
            let desc = RgfxTextureDescriptor::read_from_bytes(&d.bytes()?).ok()?;
            let names = d.read_vec(8, Dec::u64)?;
            Some(SavedStorage { desc, names })
        })?;
        let live_records = d.read_vec(42, |d| {
            let (context, obj_id) = (d.u32()?, d.u64()?);
            let numbers = [d.u64()?, d.u64()?];
            let import = d.import()?;
            let names = d.read_vec(8, Dec::u64)?;
            let pins = d.read_vec(16, |d| Some((d.u64()?, d.u64()?)))?;
            let replay = match d.u8()? {
                0 => Replay::Message(d.bytes()?),
                1 => Replay::Library {
                    at: d.u32().filter(|&at| index(at, &libraries))?,
                    key: match d.flag()? {
                        false => None,
                        true => Some((d.take(32)?.try_into().ok()?, d.u64()?)),
                    },
                },
                2 => Replay::SharedEvent(d.u32().filter(|&at| index(at, &shares))?),
                4 => Replay::SharedTexture {
                    at: d.u32().filter(|&at| index(at, &storages))?,
                    resource_id: d.u64()?,
                },
                3 => Replay::Refused {
                    kind: d.u32()?,
                    memory: d.flag()?,
                },
                _ => return None,
            };
            Some(LogRecord {
                context,
                obj_id,
                replay,
                numbers,
                import,
                names,
                pins,
            })
        })?;
        let texture_contents = d.read_vec(6, |d| {
            let of = match d.u8()? {
                0 => Holds::Texture(d.u64()?),
                1 => Holds::Storage(d.u32().filter(|&at| index(at, &storages))?),
                _ => return None,
            };
            let info = match d.flag()? {
                false => None,
                true => Some(ContentsInfo {
                    form: d.take(64)?.try_into().ok()?,
                    len: d.u64()?,
                    pieces: d.u32()?,
                    largest_piece: d.u64().filter(|&most| most <= PIECE_MAX)?,
                }),
            };
            Some((of, info))
        })?;
        let object_blocks = d.read_vec(60, |d| {
            Some(SavedObjectBlock {
                obj_id: d.u64()?,
                capture: d.capture()??,
            })
        })?;
        let command_zeros = d.capture()?;
        let dropped_commands = d.read_vec(17, |d| {
            Some(SavedDropped {
                obj_id: d.u64()?,
                index: d.u64()?,
                memory: d.flag()?,
            })
        })?;
        let kept_commands = d.read_vec(12, |d| {
            Some(SavedKept {
                obj_id: d.u64()?,
                kept: d.read_vec(23, Dec::kept)?,
            })
        })?;
        let next_identifier = d.u64()?;

        let displays = d.read_vec(16, Dec::display)?;
        let early = d.read_vec(24, |d| {
            Some(SavedEarly {
                queue_obj_id: d.u64()?,
                cb_obj_id: d.u64()?,
                ops: d.bytes()?,
            })
        })?;

        let live_values = LiveValues {
            events: d.read_vec(16, |d| Some((d.u64()?, d.u64()?)))?,
            shared_events: d.read_vec(16, |d| Some((d.u64()?, d.u64()?)))?,
            buffers: d.read_vec(16, |d| Some((d.u64()?, d.bytes()?)))?,
            surface_caches: d.read_vec(16, |d| Some((d.u64()?, d.bytes()?)))?,
            video_sessions: d.read_vec(16, |d| Some((d.u64()?, d.bytes()?)))?,
            copy_pieces: d.u8()? != 0,
        };
        let paravirtual_videos = d.read_vec(24, |d| {
            Some(SavedSession {
                uuid: GuestUuid(d.take(16)?.try_into().ok()?),
                bytes: d.bytes()?,
            })
        })?;
        if d.remaining() != 0 {
            return None;
        }

        Some(VgpuSnapshot {
            device_snapshot,
            replay_identity,
            shared_pool,
            private_blocks,
            id_chunks,
            surface_pages,
            libraries,
            shares,
            storages,
            live_records,
            texture_contents,
            object_blocks,
            command_zeros,
            dropped_commands,
            kept_commands,
            next_identifier,
            displays,
            early,
            live_values,
            paravirtual_videos,
        })
    }
}

/// Writes the contents of the `textures` that have some of their own, each piece behind its
/// length, holding one piece at a time.
pub(crate) fn write_contents<P: Platform>(
    textures: &[TextureHeld<P>],
    to: &mut Writer<'_>,
) -> Result<(), Refused> {
    let refused = |why| {
        let why = format!("a texture's contents can't be saved: {why}");
        Refused::save(Error::HostResources, why)
    };
    let mut piece_bytes = Vec::new();
    for (_, texture, info) in textures {
        let Some(info) = info else {
            continue;
        };
        if info.largest_piece > PIECE_MAX {
            return Err(refused("a piece of them is too long".to_owned()));
        }
        // No longer than `PIECE_MAX`.
        piece_bytes.resize(piece_bytes.len().max(info.largest_piece as usize), 0);
        for piece in 0..info.pieces {
            let length = texture
                .export_contents(piece, &mut piece_bytes)
                .map_err(refused)?;
            let bytes = (usize::try_from(length).ok())
                .and_then(|length| piece_bytes.get(..length))
                .ok_or_else(|| refused("a piece of them is too long".to_owned()))?;
            to.raw(&length.to_le_bytes())?;
            to.memory(bytes)?;
        }
    }
    Ok(())
}

/// Gives the textures of `saved` the contents [`write_contents`] wrote, and has those that held
/// nothing hold nothing: `made` answers a texture by what it is. Once every object of the guest's
/// is made and every block has its bytes, with none of the GPU's work under way: a texture's
/// making may write over the bytes of a buffer that shares its heap's, and its contents are the
/// last write of them. The platform draws the samples of a multisample texture, and its driver may
/// compile that draw at the first: that is done on a driver's stack ([`super::on_driver_stack`]).
pub(crate) fn read_contents<P: Platform>(
    saved: &[(Holds, Option<ContentsInfo>)],
    made: impl Fn(Holds) -> Option<P::Texture>,
    from: &mut Reader<'_>,
) -> Result<(), Refused> {
    let mut piece_bytes = Vec::new();
    for (of, info) in saved {
        let refused = |why: String| {
            let why = format!("a texture was not given its contents back: {why}");
            Refused::load(Error::HostResources, why)
        };
        let texture = made(*of).ok_or_else(|| refused("it is not there".to_owned()))?;
        let Some(info) = info else {
            texture.import_nothing().map_err(refused)?;
            continue;
        };
        for piece in 0..info.pieces {
            let mut length = [0; 8];
            from.raw(&mut length)?;
            let length = (usize::try_from(u64::from_le_bytes(length)).ok())
                .filter(|&length| length as u64 <= info.largest_piece)
                .ok_or_else(damaged)?;
            piece_bytes.resize(piece_bytes.len().max(length), 0);
            let bytes = &mut piece_bytes[..length];
            from.memory(bytes)?;
            let import = || texture.import_contents(info, piece, bytes);
            let given = match texture.sample_count() {
                0 | 1 => import(),
                _ => super::on_driver_stack(import)?,
            };
            given.map_err(refused)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_graphics::wire::{
        RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_HEAP_OVER_POOL, RgfxBufferOverPages,
        RgfxHeapOverHostMemory, RgfxObjectDestroy,
    };

    use super::*;

    fn empty_snapshot() -> VgpuSnapshot {
        VgpuSnapshot {
            device_snapshot: Vec::new(),
            replay_identity: ReplayIdentity::default(),
            shared_pool: Some(PoolSnapshot {
                serial: 1,
                pieces: Vec::new(),
                carves: Vec::new(),
            }),
            private_blocks: PrivateBlocksSnapshot {
                serial: 2,
                blocks: Vec::new(),
            },
            id_chunks: Vec::new(),
            surface_pages: Vec::new(),
            libraries: Vec::new(),
            shares: Vec::new(),
            storages: Vec::new(),
            live_records: Vec::new(),
            texture_contents: Vec::new(),
            object_blocks: Vec::new(),
            command_zeros: None,
            dropped_commands: Vec::new(),
            kept_commands: Vec::new(),
            next_identifier: 0,
            displays: Vec::new(),
            early: Vec::new(),
            live_values: LiveValues::default(),
            paravirtual_videos: Vec::new(),
        }
    }

    #[test]
    fn decode_rejects_oversized_counts_and_trailing_bytes() {
        let encoded = empty_snapshot().encode();
        assert!(VgpuSnapshot::decode(&encoded).is_some());

        let mut with_tail = encoded.clone();
        with_tail.push(0xAA);
        assert!(VgpuSnapshot::decode(&with_tail).is_none());

        assert_eq!(encoded.len(), 171);
        for offset in [
            12usize, 20, 28, 36, 52, 69, 73, 85, 89, 93, 97, 101, 105, 109, 113, 117, 122, 126,
            138, 142, 146, 150, 154, 158, 162, 167,
        ] {
            let mut bad = encoded.clone();
            bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(
                VgpuSnapshot::decode(&bad).is_none(),
                "oversized count at offset {offset} must fail cleanly"
            );
        }
    }

    /// The command buffers still encoded come back with their pieces' ops
    #[test]
    fn buffers_still_encoded_come_back_with_their_ops() {
        let early = |cb_obj_id, ops: &[u8]| SavedEarly {
            queue_obj_id: 1 << 40 | 9,
            cb_obj_id,
            ops: ops.to_vec(),
        };
        let mut snap = empty_snapshot();
        snap.early = vec![early(100, &[7; 24]), early(101, &[])];
        let back = VgpuSnapshot::decode(&snap.encode()).unwrap().early;
        assert_eq!(back, snap.early);
    }

    /// Each display's colour comes back with what is staged of the next, every float's bits kept;
    /// a table a stage can't hold, or more parts than their stage has entries, is refused
    #[test]
    fn displays_come_back_with_their_colour() {
        let mut display = SavedDisplay {
            surface: 0x77,
            ..SavedDisplay::default()
        };
        let ramp: Table = Arc::from(vec![[0.0, -0.0, 0.25, 1.0], [1.0, 1.5, f32::MAX, 0.0]]);
        let matrix: Table = Arc::from(vec![[0.0, 0.0, 1.0, 0.0]; 3]);
        display.color.stages = [None, Some(Arc::clone(&ramp)), Some(matrix), None];
        display.staging.staged.stages = [Some(None), None, None, Some(Some(ramp))];
        display.staging.building[1] = Some((3, vec![[0.5; 4]; 2]));
        let read = |display: &SavedDisplay| {
            let mut snap = empty_snapshot();
            snap.displays = vec![SavedDisplay::default(), display.clone()];
            Some(VgpuSnapshot::decode(&snap.encode())?.displays)
        };
        let back = read(&display).unwrap();
        assert_eq!(back, [SavedDisplay::default(), display.clone()]);
        let zero = back[1].color.stages[1].as_ref().unwrap()[0][1];
        assert!(zero.is_sign_negative());

        let mut full = display.clone();
        full.staging.building[1] = Some((2, vec![[0.5; 4]; 2]));
        assert_eq!(read(&full), None);
        display.color.stages[2] = Some(Arc::from(vec![[0.5; 4]; 2]));
        assert_eq!(read(&display), None);
    }

    /// A finished snapshot a load would not carry out whole is refused, naming what the load would
    /// not find: an object made of one no record makes, or makes after it, or destroys before it;
    /// memory in a Private block, a block of the Shared pool or pages the snapshot lacks; and
    /// contents of no object
    #[test]
    fn a_snapshot_that_lacks_what_it_names_is_not_whole() {
        let mut encoded = Vec::new();
        DeviceSnapshot::default().encode(&mut encoded);
        let snap = |live_records: Vec<LogRecord>| VgpuSnapshot {
            device_snapshot: encoded.clone(),
            live_records,
            ..empty_snapshot()
        };
        let made = |obj_id: u64, names: &[u64]| LogRecord {
            context: 1,
            obj_id,
            replay: Replay::Refused {
                kind: 1,
                memory: false,
            },
            numbers: [0, 0],
            import: None,
            names: names.to_vec(),
            pins: Vec::new(),
        };
        let message = |bytes: &[u8]| LogRecord {
            replay: Replay::Message(bytes.to_vec()),
            ..made(5, &[])
        };
        let gone = |obj_id| {
            let mut destroy = RgfxObjectDestroy::default();
            destroy.header.r#type = RGFX_CMD_OBJECT_DESTROY;
            destroy.obj_id = obj_id;
            LogRecord {
                obj_id,
                names: vec![obj_id],
                ..message(destroy.as_bytes())
            }
        };
        let whole = |snap: &VgpuSnapshot| {
            let read = VgpuSnapshot::read_back(&snap.encode(), Some(1 << 30));
            assert_eq!(read, snap.whole(Some(1 << 30)));
            read
        };
        let good = [made(1, &[]), made(2, &[1]), gone(1), made(1, &[2])];
        assert_eq!(whole(&snap(good.to_vec())), Ok(()));
        for bad in [
            vec![made(2, &[1])],
            vec![made(2, &[1]), made(1, &[])],
            vec![made(1, &[]), gone(1), made(2, &[1])],
            vec![gone(1)],
        ] {
            assert!(whole(&snap(bad)).unwrap_err().contains("no object 0x1"));
        }

        let mut pinned = made(1, &[]);
        pinned.pins = vec![(0x1_1000, 0x1000)];
        let mut held = snap(vec![pinned]);
        assert!(whole(&held).unwrap_err().contains("no Private block"));
        let block = PrivateBlockSnapshot {
            gpu_address: 0x1_0000,
            context: 1,
            len: 0x2000,
            serial: 1,
            holds: BlockHolds::Anything,
            capture: None,
        };
        held.private_blocks.blocks = vec![block.clone()];
        assert_eq!(whole(&held), Ok(()));
        for holds in [BlockHolds::Buffers, BlockHolds::Anything] {
            held.private_blocks.blocks[0].holds = holds;
            let read = VgpuSnapshot::decode(&held.encode()).unwrap();
            assert_eq!(read.private_blocks.blocks[0].holds, holds);
        }
        held.private_blocks.blocks[0].len = 0x1fff;
        assert!(whole(&held).is_err());

        let mut heap = RgfxHeapOverHostMemory::default();
        heap.header.r#type = RGFX_CMD_HEAP_OVER_POOL;
        (heap.region_offset, heap.size_bytes) = (0x4000, 0x4000);
        let mut held = snap(vec![message(heap.as_bytes())]);
        assert!(whole(&held).unwrap_err().contains("the Shared pool"));
        let carve = PoolCarveSnapshot {
            gpa: (1 << 30) + 0x4000,
            context: 1,
            len: 0x4000,
            serial: 1,
            gpu_address: 0,
        };
        let pool = held.shared_pool.as_mut().unwrap();
        pool.carves = vec![carve];
        assert_eq!(whole(&held), Ok(()));

        let mut over = RgfxBufferOverPages::default();
        over.header.r#type = RGFX_CMD_BUFFER_OVER_PAGES;
        over.block_offset = 0x5000;
        let mut held = snap(vec![message(over.as_bytes())]);
        assert!(whole(&held).unwrap_err().contains("no pages of the block"));
        let mut pages = SurfacePagesRecord {
            pages: RgfxSurfacePages::default(),
            runs: Vec::new(),
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            layout: None,
            view: None,
            view_elsewhere: false,
        };
        pages.pages.block_offset = 0x5000;
        held.surface_pages = vec![pages];
        assert_eq!(whole(&held), Ok(()));

        let mut held = snap(vec![made(1, &[])]);
        held.texture_contents = vec![(Holds::Texture(1), None)];
        assert_eq!(whole(&held), Ok(()));
        held.texture_contents = vec![(Holds::Texture(4), None)];
        assert!(whole(&held).unwrap_err().contains("no object 0x4"));

        let mut held = snap(vec![made(1, &[]), made(2, &[])]);
        let kept = |obj_id, pipeline| {
            let run = KeptCommands {
                first: 0,
                count: 1,
                pipeline,
                draw: None,
                strides: Vec::new(),
                barrier: true,
                compute: None,
            };
            SavedKept {
                obj_id,
                kept: vec![run],
            }
        };
        held.kept_commands = vec![kept(1, 0), kept(1, 2)];
        assert_eq!(whole(&held), Ok(()));
        for bad in [kept(4, 0), kept(1, 4)] {
            held.kept_commands = vec![bad];
            assert!(whole(&held).unwrap_err().contains("no object 0x4"));
        }

        let mut damaged = snap(Vec::new());
        damaged.device_snapshot.push(0);
        assert!(whole(&damaged).is_err());
    }

    /// Each kind of record comes back as it was written, with the libraries and shared events the
    /// records name; one that names a library or an event the snapshot does not hold is refused
    #[test]
    fn records_come_back_and_name_only_what_the_snapshot_holds() {
        let record = |replay| LogRecord {
            context: 3,
            obj_id: (3 << 40) | 9,
            replay,
            numbers: [11, 12],
            import: None,
            names: vec![(3 << 40) | 7, (3 << 40) | 8],
            pins: vec![(1 << 41, 0x1000)],
        };
        let mut snap = empty_snapshot();
        let import = ImportCapture {
            imported: true,
            alloc_len: 0x1_0000,
            offset: 0,
            len: 0x3000,
            gpu_address: 1 << 40,
            opaque_buffer_address: 8,
            opaque_memory_address: 9,
        };
        let pages = |view| SurfacePagesRecord {
            pages: RgfxSurfacePages::default(),
            runs: vec![RgfxPageRun::default(); 2],
            flags: 1,
            layout: None,
            view,
            view_elsewhere: view.is_none(),
        };
        let view = SavedView {
            import,
            gpu_address: (1 << 40) | 0x1000,
            told: true,
        };
        snap.surface_pages = vec![pages(None), pages(Some(view))];
        let capture = BlockCapture {
            class: MemoryClass::Private,
            alloc_len: 1 << 24,
            offset: 0x1_0000,
            len: 0x2_0000,
            gpu_address: 1 << 41,
            opaque_buffer_address: 5,
            opaque_memory_address: 6,
            imported: false,
            buffers_only: false,
            host_mapped: false,
        };
        let class = MemoryClass::Shared;
        let buffers = BlockCapture {
            buffers_only: true,
            ..capture
        };
        let mapped = BlockCapture {
            host_mapped: true,
            ..capture
        };
        let shared = BlockCapture { class, ..capture };
        snap.object_blocks = [capture, buffers, mapped, shared]
            .map(|capture| SavedObjectBlock { obj_id: 9, capture })
            .to_vec();
        snap.command_zeros = Some(capture);
        snap.dropped_commands = vec![SavedDropped {
            obj_id: 9,
            index: 3,
            memory: true,
        }];
        let plain = KeptCommands {
            first: 2,
            count: 5,
            pipeline: 0,
            draw: None,
            strides: Vec::new(),
            barrier: true,
            compute: None,
        };
        let dispatched = |dispatch| KeptCommands {
            compute: Some(KeptCompute {
                dispatch,
                threadgroup_memory: vec![0, 48],
                imageblock: [32, 16],
            }),
            ..plain.clone()
        };
        let threads = |threads| KeptDispatch {
            threads,
            grid: [7, 6, 5],
            threadgroup: [4, 3, 2],
        };
        let lines = |index_type| KeptCommands {
            pipeline: 8,
            draw: Some(KeptDraw {
                primitive_type: 2,
                index_type,
            }),
            strides: vec![0, 12],
            barrier: false,
            ..plain.clone()
        };
        snap.kept_commands = vec![SavedKept {
            obj_id: 9,
            kept: vec![
                plain.clone(),
                lines(None),
                lines(Some(0)),
                lines(Some(1)),
                dispatched(None),
                dispatched(Some(threads(false))),
                dispatched(Some(threads(true))),
            ],
        }];
        snap.next_identifier = 77;
        snap.live_values.copy_pieces = true;
        snap.libraries = vec![SavedLibrary(vec![1, 2, 3])];
        snap.shares = vec![SavedShare {
            value: 5,
            holders: vec![SavedHolder {
                obj_id: 1,
                listen_queue: 2,
                owed: true,
            }],
            names: vec![4, 6],
            released_late: true,
        }];
        snap.storages = vec![SavedStorage {
            desc: RgfxTextureDescriptor {
                width: 64,
                ..RgfxTextureDescriptor::default()
            },
            names: vec![3, 8],
        }];
        snap.live_records = vec![
            record(Replay::Message(vec![7; 16])),
            LogRecord {
                import: Some(import),
                ..record(Replay::Message(vec![8; 16]))
            },
            record(Replay::Library { at: 0, key: None }),
            record(Replay::Library {
                at: 0,
                key: Some(([9; 32], 3)),
            }),
            record(Replay::SharedEvent(0)),
            record(Replay::SharedTexture {
                at: 0,
                resource_id: 5,
            }),
            record(Replay::Refused {
                kind: 21,
                memory: true,
            }),
        ];
        let info = ContentsInfo {
            form: [8; 64],
            len: 9 << 20,
            pieces: 3,
            largest_piece: 4 << 20,
        };
        snap.texture_contents = vec![
            (Holds::Texture(21), Some(info)),
            (Holds::Texture(22), None),
            (Holds::Storage(0), Some(info)),
        ];
        let read = VgpuSnapshot::decode(&snap.encode()).unwrap();
        assert_eq!(read.surface_pages, snap.surface_pages);
        assert_eq!(read.texture_contents, snap.texture_contents);
        assert_eq!(read.libraries, snap.libraries);
        assert_eq!(read.shares, snap.shares);
        assert_eq!(read.storages, snap.storages);
        assert_eq!(read.live_records, snap.live_records);
        assert_eq!(read.object_blocks, snap.object_blocks);
        assert_eq!(read.command_zeros, Some(capture));
        assert_eq!(read.dropped_commands, snap.dropped_commands);
        assert_eq!(read.kept_commands, snap.kept_commands);
        assert_eq!(read.next_identifier, 77);
        assert!(read.live_values.copy_pieces);

        let library = Replay::Library { at: 1, key: None };
        let texture = Replay::SharedTexture {
            at: 1,
            resource_id: 5,
        };
        for replay in [library, Replay::SharedEvent(1), texture] {
            snap.live_records = vec![record(replay)];
            assert!(VgpuSnapshot::decode(&snap.encode()).is_none());
        }
    }
}
