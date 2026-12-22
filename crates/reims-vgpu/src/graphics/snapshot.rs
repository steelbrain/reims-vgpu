//! The `RVGSNAP1` codec of a graphics device's snapshot ([`VgpuSnapshot`]), which
//! [`super::GraphicsDevice::snapshot_save`] writes and [`super::GraphicsDevice::snapshot_load`]
//! reads.
//!
//! It is the snapshot's header ([`crate::snapshot_bytes`]). The bytes of the pool's pieces and of
//! the Private blocks a source gave follow it, each in the header's order, and
//! [`SNAPSHOT_END`] ends the snapshot.
//!
//! Nothing records the guest's objects at this build: a save is refused while the guest holds
//! any ([`super::GraphicsDevice::snapshot_save`]), so a snapshot this build writes carries no
//! [`LogRecord`] and no [`SurfacePagesRecord`], and its load replays what an older one carries.
//! Recording them needs a library made again from its key rather than its bytes kept for the
//! VM's life.

use reims_vgpu_graphics::wire::{RgfxPageRun, RgfxSurfacePages, RgfxSurfacePagesLayout};
use zerocopy::{FromBytes, IntoBytes};

use crate::pool::{
    BlockCapture, MemoryClass, PoolCarveSnapshot, PoolPieceSnapshot, PoolSnapshot,
    PrivateBlockSnapshot, PrivateBlocksSnapshot, ReplayIdentity,
};

use super::decode::LiveValues;

pub(crate) const SNAPSHOT_MAGIC: &[u8; 8] = b"RVGSNAP1";
pub(crate) const SNAPSHOT_VERSION: u32 = 3;

/// The snapshot's last bytes, behind its blocks'.
pub(crate) const SNAPSHOT_END: [u8; 8] = *b"RVGSNEND";

/// Synthetic tag stored in [`LogRecord::msg_type`] for assembled libraries (covers both inline
/// `LIBRARY_CREATE` and chunked `LIBRARY_FROM_REGION`).
pub(crate) const LOG_TAG_ASSEMBLED_LIBRARY: u32 = 0xFFFF_0001;

/// A recorded live object creation or persistent state mutation.
#[derive(Clone, Debug)]
pub(crate) struct LogRecord {
    pub(crate) seq: u64,
    pub(crate) context: u32,
    pub(crate) obj_id: u64,
    pub(crate) msg_type: u32,
    /// Raw wire message bytes (or for `LOG_TAG_ASSEMBLED_LIBRARY`, optional 32-byte key if present).
    pub(crate) bytes: Vec<u8>,
    /// Assembled library bytes (for `LOG_TAG_ASSEMBLED_LIBRARY`), empty otherwise.
    pub(crate) inline_bytes: Vec<u8>,
}

/// Recorded `SURFACE_PAGES` registration for an active shared guest-RAM block.
#[derive(Clone, Debug)]
pub(crate) struct SurfacePagesRecord {
    pub(crate) pages: RgfxSurfacePages,
    pub(crate) runs: Vec<RgfxPageRun>,
    pub(crate) flags: u32,
    pub(crate) layout: Option<RgfxSurfacePagesLayout>,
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
    pub(crate) live_records: Vec<LogRecord>,
    pub(crate) standalone_textures: Vec<u64>,
    pub(crate) presented_surfaces: Vec<u32>,
    pub(crate) live_values: LiveValues,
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
                }))
            }
            _ => None,
        }
    }
}

impl VgpuSnapshot {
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
                e.u32(pool.pieces.len() as u32);
                for p in &pool.pieces {
                    e.u64(p.gpa);
                    e.u64(p.len);
                    e.u64(p.gpu_address);
                    e.capture(p.capture);
                }
                e.u32(pool.carves.len() as u32);
                for c in &pool.carves {
                    e.u64(c.gpa);
                    e.u32(c.context);
                    e.u64(c.len);
                    e.u64(c.serial);
                    e.u64(c.gpu_address);
                    e.u8(u8::from(c.picked_address));
                }
            }
        }

        e.u64(self.private_blocks.serial);
        e.u32(self.private_blocks.blocks.len() as u32);
        for b in &self.private_blocks.blocks {
            e.u64(b.gpu_address);
            e.u32(b.context);
            e.u64(b.len);
            e.u64(b.serial);
            e.capture(b.capture);
        }

        e.u32(self.id_chunks.len() as u32);
        for &c in &self.id_chunks {
            e.u32(c);
        }

        e.u32(self.surface_pages.len() as u32);
        for sp in &self.surface_pages {
            e.bytes(sp.pages.as_bytes());
            e.u32(sp.runs.len() as u32);
            for r in &sp.runs {
                e.bytes(r.as_bytes());
            }
            e.u32(sp.flags);
            match &sp.layout {
                None => e.u8(0),
                Some(l) => {
                    e.u8(1);
                    e.bytes(l.as_bytes());
                }
            }
        }

        e.u32(self.live_records.len() as u32);
        for r in &self.live_records {
            e.u64(r.seq);
            e.u32(r.context);
            e.u64(r.obj_id);
            e.u32(r.msg_type);
            e.bytes(&r.bytes);
            e.bytes(&r.inline_bytes);
        }

        e.u32(self.standalone_textures.len() as u32);
        for &id in &self.standalone_textures {
            e.u64(id);
        }

        e.u32(self.presented_surfaces.len() as u32);
        for &id in &self.presented_surfaces {
            e.u32(id);
        }

        e.u32(self.live_values.events.len() as u32);
        for &(id, val) in &self.live_values.events {
            e.u64(id);
            e.u64(val);
        }
        e.u32(self.live_values.shared_events.len() as u32);
        for &(id, val) in &self.live_values.shared_events {
            e.u64(id);
            e.u64(val);
        }
        e.u32(self.live_values.buffers.len() as u32);
        for (id, bytes) in &self.live_values.buffers {
            e.u64(*id);
            e.bytes(bytes);
        }
        e.u32(self.live_values.textures.len() as u32);
        for (id, bytes) in &self.live_values.textures {
            e.u64(*id);
            e.bytes(bytes);
        }
        e.u32(self.live_values.surface_caches.len() as u32);
        for (block, bytes) in &self.live_values.surface_caches {
            e.u64(*block);
            e.bytes(bytes);
        }
        e.0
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
                    Some(PoolCarveSnapshot {
                        gpa: d.u64()?,
                        context: d.u32()?,
                        len: d.u64()?,
                        serial: d.u64()?,
                        gpu_address: d.u64()?,
                        picked_address: d.u8()? != 0,
                    })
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
        let blocks = d.read_vec(29, |d| {
            Some(PrivateBlockSnapshot {
                gpu_address: d.u64()?,
                context: d.u32()?,
                len: d.u64()?,
                serial: d.u64()?,
                capture: d.capture()?,
            })
        })?;
        let private_blocks = PrivateBlocksSnapshot {
            serial: pb_serial,
            blocks,
        };

        let id_chunks = d.read_vec(4, Dec::u32)?;

        let surface_pages = d.read_vec(17, |d| {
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
            Some(SurfacePagesRecord {
                pages,
                runs,
                flags,
                layout,
            })
        })?;

        let live_records = d.read_vec(40, |d| {
            Some(LogRecord {
                seq: d.u64()?,
                context: d.u32()?,
                obj_id: d.u64()?,
                msg_type: d.u32()?,
                bytes: d.bytes()?,
                inline_bytes: d.bytes()?,
            })
        })?;

        let standalone_textures = d.read_vec(8, Dec::u64)?;
        let presented_surfaces = d.read_vec(4, Dec::u32)?;

        let live_values = LiveValues {
            events: d.read_vec(16, |d| Some((d.u64()?, d.u64()?)))?,
            shared_events: d.read_vec(16, |d| Some((d.u64()?, d.u64()?)))?,
            buffers: d.read_vec(16, |d| Some((d.u64()?, d.bytes()?)))?,
            textures: d.read_vec(16, |d| Some((d.u64()?, d.bytes()?)))?,
            surface_caches: d.read_vec(16, |d| Some((d.u64()?, d.bytes()?)))?,
        };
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
            live_records,
            standalone_textures,
            presented_surfaces,
            live_values,
        })
    }
}

#[cfg(test)]
mod tests {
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
            live_records: Vec::new(),
            standalone_textures: Vec::new(),
            presented_surfaces: Vec::new(),
            live_values: LiveValues::default(),
        }
    }

    #[test]
    fn decode_rejects_oversized_counts_and_trailing_bytes() {
        let encoded = empty_snapshot().encode();
        assert!(VgpuSnapshot::decode(&encoded).is_some());

        let mut with_tail = encoded.clone();
        with_tail.push(0xAA);
        assert!(VgpuSnapshot::decode(&with_tail).is_none());

        assert_eq!(encoded.len(), 129);
        for offset in [
            12usize, 20, 28, 36, 52, 69, 73, 85, 89, 93, 97, 101, 105, 109, 113, 117, 121, 125,
        ] {
            let mut bad = encoded.clone();
            bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(
                VgpuSnapshot::decode(&bad).is_none(),
                "oversized count at offset {offset} must fail cleanly"
            );
        }
    }
}
