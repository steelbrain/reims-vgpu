//! Full GPU device snapshot (`LiveLog` + `RVGSNAP1` binary codec) for suspend-to-disk & resume.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use reims_vgpu_graphics::wire::{
    RGFX_CMD_BUFFER_AT_OFFSET, RGFX_CMD_BUFFER_CREATE, RGFX_CMD_BUFFER_ESCAPED,
    RGFX_CMD_BUFFER_MANAGED_AT_OFFSET, RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
    RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
    RGFX_CMD_COMPUTE_PIPELINE_CREATE, RGFX_CMD_DEPTH_STENCIL_CREATE,
    RGFX_CMD_DYNAMIC_LIBRARY_CREATE, RGFX_CMD_EVENT_CREATE, RGFX_CMD_FENCE_CREATE,
    RGFX_CMD_FUNCTION_HANDLE_CREATE, RGFX_CMD_FUNCTION_TABLE_CREATE, RGFX_CMD_FUNCTION_TABLE_SET,
    RGFX_CMD_HEAP_CREATE, RGFX_CMD_HEAP_OVER_HOST_MEMORY, RGFX_CMD_HEAP_OVER_PAGES,
    RGFX_CMD_HEAP_OVER_POOL, RGFX_CMD_ICB_CREATE, RGFX_CMD_ICB_SLOTS, RGFX_CMD_ICB_SLOTS_IN_PAGES,
    RGFX_CMD_ICB_WRITE, RGFX_CMD_LIBRARY_LOOKUP, RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER,
    RGFX_CMD_MANAGED_BUFFER_CREATE, RGFX_CMD_MANAGED_TEXTURE_CREATE,
    RGFX_CMD_MESH_RENDER_PIPELINE_CREATE, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_QUEUE_CREATE,
    RGFX_CMD_RATE_MAP_CREATE, RGFX_CMD_RATE_MAP_RESET, RGFX_CMD_RENDER_PIPELINE_CREATE,
    RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_SHARED_EVENT_CREATE, RGFX_CMD_SHARED_EVENT_IMPORT,
    RGFX_CMD_SHARED_EVENT_NAME, RGFX_CMD_SHARED_EVENT_UNNAME, RGFX_CMD_TEXTURE_CREATE,
    RGFX_CMD_TEXTURE_FROM_BUFFER, RGFX_CMD_TEXTURE_FROM_IOSURFACE, RGFX_CMD_TEXTURE_VIEW,
    RGFX_CMD_VIDEO_SESSION_CREATE, RGFX_SURFACE_PAGES_ATTACH, RgfxComputePipelineCreate,
    RgfxDynamicLibraryCreate, RgfxFunctionHandleCreate, RgfxFunctionTableSet, RgfxLibraryLookup,
    RgfxLinearTextureFromBuffer, RgfxLinkedFunction, RgfxMeshRenderPipelineCreate, RgfxMsgHeader,
    RgfxObjectDestroy, RgfxPageRun, RgfxPipelineLibrary, RgfxRenderPipelineCreate,
    RgfxSharedEventImport, RgfxSharedEventName, RgfxSharedEventUnname, RgfxSurfacePages,
    RgfxSurfacePagesLayout, RgfxTextureCreate, RgfxTextureFromBuffer, RgfxTextureView,
};
use reims_vgpu_vulkan::core::sync::Mutex;
use zerocopy::{FromBytes, IntoBytes};

use crate::pool::{
    BlockCapture, MemoryClass, PoolCarveSnapshot, PoolPieceSnapshot, PoolSnapshot,
    PrivateBlockSnapshot, PrivateBlocksSnapshot,
};

use super::decode::{LibraryKey, LiveValues};

pub(crate) const SNAPSHOT_MAGIC: &[u8; 8] = b"RVGSNAP1";
pub(crate) const SNAPSHOT_VERSION: u32 = 1;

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
    /// Assembled library bytes (for `LOG_TAG_ASSEMBLED_LIBRARY`), empty otherwise. Shared with
    /// the key map below and with every lookup record of the same library: one allocation per
    /// distinct library, however many records or keys name it.
    pub(crate) inline_bytes: Arc<[u8]>,
}

/// Recorded `SURFACE_PAGES` registration for an active shared guest-RAM block.
#[derive(Clone, Debug)]
pub(crate) struct SurfacePagesRecord {
    pub(crate) pages: RgfxSurfacePages,
    pub(crate) runs: Vec<RgfxPageRun>,
    pub(crate) flags: u32,
    pub(crate) layout: Option<RgfxSurfacePagesLayout>,
}

#[derive(Default)]
struct LiveLogState {
    next_seq: u64,
    records: Vec<LogRecord>,
    surface_pages: BTreeMap<u64, Vec<SurfacePagesRecord>>,
    standalone_textures: HashSet<u64>,
    presented_surfaces: Vec<u32>,
    library_bytes_by_key: HashMap<LibraryKey, Arc<[u8]>>,
}

/// Records live guest GPU object creations & persistent mutations so a fresh host process can
/// reconstruct the exact Metal/Vulkan object table without re-executing past draws or dispatches.
pub(crate) struct LiveLog {
    state: Mutex<LiveLogState>,
}

impl LiveLog {
    pub(crate) fn new(displays: usize) -> Self {
        Self {
            state: Mutex::new(LiveLogState {
                presented_surfaces: vec![0; displays],
                ..LiveLogState::default()
            }),
        }
    }

    pub(crate) fn record_stage3(&self, context: u32, message: &[u8]) {
        let Ok((hdr, _)) = RgfxMsgHeader::read_from_prefix(message) else {
            return;
        };
        match hdr.r#type {
            RGFX_CMD_OBJECT_DESTROY => {
                if let Ok((m, _)) = RgfxObjectDestroy::read_from_prefix(message) {
                    let mut st = self.state.lock();
                    st.standalone_textures.remove(&m.obj_id);
                    let prev_destroy = st.records.iter().rposition(|r| {
                        r.obj_id == m.obj_id && r.msg_type == RGFX_CMD_OBJECT_DESTROY
                    });
                    let search_from = prev_destroy.map_or(0, |i| i + 1);
                    let Some(inc_rel) = st.records[search_from..]
                        .iter()
                        .position(|r| r.obj_id == m.obj_id)
                    else {
                        return;
                    };
                    let inc_start = search_from + inc_rel;
                    let inc_seq = st.records[inc_start].seq;
                    let mut named_events: Vec<u64> = Vec::new();
                    for r in &st.records[inc_start..] {
                        if r.obj_id == m.obj_id
                            && r.msg_type == RGFX_CMD_SHARED_EVENT_NAME
                            && let Ok((n, _)) = RgfxSharedEventName::read_from_prefix(&r.bytes)
                        {
                            named_events.push(n.name);
                        }
                    }
                    let referenced = st.records[inc_start + 1..].iter().any(|r| {
                        if r.obj_id == m.obj_id {
                            return false;
                        }
                        if record_parent_ids(r).contains(&m.obj_id) {
                            return true;
                        }
                        if !named_events.is_empty()
                            && r.msg_type == RGFX_CMD_SHARED_EVENT_IMPORT
                            && let Ok((imp, _)) = RgfxSharedEventImport::read_from_prefix(&r.bytes)
                        {
                            return named_events.contains(&imp.name);
                        }
                        false
                    });
                    if referenced {
                        let seq = st.next_seq;
                        st.next_seq = st.next_seq.wrapping_add(1);
                        st.records.push(LogRecord {
                            seq,
                            context,
                            obj_id: m.obj_id,
                            msg_type: RGFX_CMD_OBJECT_DESTROY,
                            bytes: message.to_vec(),
                            inline_bytes: Arc::default(),
                        });
                    } else {
                        st.records
                            .retain(|r| !(r.obj_id == m.obj_id && r.seq >= inc_seq));
                    }
                }
            }
            RGFX_CMD_SHARED_EVENT_UNNAME => {
                if let Ok((m, _)) = RgfxSharedEventUnname::read_from_prefix(message) {
                    let mut st = self.state.lock();
                    let name_pos = st.records.iter().rposition(|r| {
                        r.msg_type == RGFX_CMD_SHARED_EVENT_NAME
                            && RgfxSharedEventName::read_from_prefix(&r.bytes)
                                .is_ok_and(|(n, _)| n.name == m.name)
                    });
                    let Some(pos) = name_pos else {
                        return;
                    };
                    let imported = st.records[pos + 1..].iter().any(|r| {
                        r.msg_type == RGFX_CMD_SHARED_EVENT_IMPORT
                            && RgfxSharedEventImport::read_from_prefix(&r.bytes)
                                .is_ok_and(|(imp, _)| imp.name == m.name)
                    });
                    if imported {
                        let seq = st.next_seq;
                        st.next_seq = st.next_seq.wrapping_add(1);
                        st.records.push(LogRecord {
                            seq,
                            context,
                            obj_id: 0,
                            msg_type: RGFX_CMD_SHARED_EVENT_UNNAME,
                            bytes: message.to_vec(),
                            inline_bytes: Arc::default(),
                        });
                    } else {
                        st.records.remove(pos);
                    }
                }
            }
            ty if is_persistent_stage3(ty) => {
                let obj_id = message
                    .get(16..24)
                    .and_then(|b| b.try_into().ok())
                    .map(u64::from_le_bytes)
                    .unwrap_or(0);
                let mut st = self.state.lock();
                if matches!(
                    ty,
                    RGFX_CMD_TEXTURE_CREATE
                        | RGFX_CMD_MANAGED_TEXTURE_CREATE
                        | RGFX_CMD_TEXTURE_FROM_BUFFER
                        | RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER
                ) && obj_id != 0
                {
                    st.standalone_textures.insert(obj_id);
                }
                let seq = st.next_seq;
                st.next_seq = st.next_seq.wrapping_add(1);
                st.records.push(LogRecord {
                    seq,
                    context,
                    obj_id,
                    msg_type: ty,
                    bytes: message.to_vec(),
                    inline_bytes: Arc::default(),
                });
            }
            _ => {}
        }
    }

    pub(crate) fn record_library(
        &self,
        context: u32,
        obj_id: u64,
        bytes: Arc<[u8]>,
        guest_key: Option<LibraryKey>,
    ) {
        let mut st = self.state.lock();
        if let Some(k) = guest_key {
            st.library_bytes_by_key.insert(k, bytes.clone());
            if let Some(wk) = super::decode::whole_library_key(&bytes)
                && wk != k
            {
                st.library_bytes_by_key.insert(wk, bytes.clone());
            }
        }
        let seq = st.next_seq;
        st.next_seq = st.next_seq.wrapping_add(1);
        st.records.push(LogRecord {
            seq,
            context,
            obj_id,
            msg_type: LOG_TAG_ASSEMBLED_LIBRARY,
            bytes: guest_key.map(|k| k.to_vec()).unwrap_or_default(),
            inline_bytes: bytes,
        });
    }

    pub(crate) fn record_library_lookup(&self, context: u32, message: &[u8]) {
        let Ok((m, _)) = RgfxLibraryLookup::read_from_prefix(message) else {
            return;
        };
        let mut st = self.state.lock();
        let seq = st.next_seq;
        st.next_seq = st.next_seq.wrapping_add(1);
        if let Some(inline_bytes) = st.library_bytes_by_key.get(&m.key).cloned() {
            st.records.push(LogRecord {
                seq,
                context,
                obj_id: m.obj_id,
                msg_type: LOG_TAG_ASSEMBLED_LIBRARY,
                bytes: m.key.to_vec(),
                inline_bytes,
            });
        } else {
            st.records.push(LogRecord {
                seq,
                context,
                obj_id: m.obj_id,
                msg_type: RGFX_CMD_LIBRARY_LOOKUP,
                bytes: message.to_vec(),
                inline_bytes: Arc::default(),
            });
        }
    }

    pub(crate) fn record_surface_pages(
        &self,
        pages: RgfxSurfacePages,
        runs: Vec<RgfxPageRun>,
        flags: u32,
        layout: Option<RgfxSurfacePagesLayout>,
    ) {
        let rec = SurfacePagesRecord {
            pages,
            runs,
            flags,
            layout,
        };
        let mut st = self.state.lock();
        if flags & RGFX_SURFACE_PAGES_ATTACH != 0 {
            st.surface_pages
                .entry(pages.block_offset)
                .or_default()
                .push(rec);
        } else {
            st.surface_pages.insert(pages.block_offset, vec![rec]);
        }
    }

    pub(crate) fn forget_surface_pages(&self, block_offset: u64) {
        self.state.lock().surface_pages.remove(&block_offset);
    }

    pub(crate) fn record_present(&self, display: usize, iosurface_id: u32) {
        let mut st = self.state.lock();
        if let Some(slot) = st.presented_surfaces.get_mut(display) {
            *slot = iosurface_id;
        }
    }

    pub(crate) fn close_context(&self, context: u32) {
        let mut st = self.state.lock();
        let removed: HashSet<u64> = st
            .records
            .iter()
            .filter(|r| r.context == context)
            .map(|r| r.obj_id)
            .collect();
        st.records.retain(|r| r.context != context);
        st.standalone_textures.retain(|id| !removed.contains(id));
        st.surface_pages.retain(|_, v| {
            v.retain(|sp| sp.pages.context != context);
            !v.is_empty()
        });
    }

    pub(crate) fn reset(&self) {
        let mut st = self.state.lock();
        st.records.clear();
        st.surface_pages.clear();
        st.library_bytes_by_key.clear();
        st.standalone_textures.clear();
        st.presented_surfaces.fill(0);
    }

    pub(crate) fn export(
        &self,
    ) -> (
        Vec<LogRecord>,
        Vec<SurfacePagesRecord>,
        HashSet<u64>,
        Vec<u32>,
    ) {
        let st = self.state.lock();
        (
            compact_records(&st.records),
            st.surface_pages.values().flatten().cloned().collect(),
            st.standalone_textures.clone(),
            st.presented_surfaces.clone(),
        )
    }

    pub(crate) fn restore(
        &self,
        records: Vec<LogRecord>,
        surface_pages: Vec<SurfacePagesRecord>,
        standalone_textures: HashSet<u64>,
        presented_surfaces: Vec<u32>,
    ) {
        let mut st = self.state.lock();
        let max_seq = records.iter().map(|r| r.seq).max().unwrap_or(0);
        st.next_seq = max_seq.wrapping_add(1);
        st.library_bytes_by_key.clear();
        for r in &records {
            if r.msg_type == LOG_TAG_ASSEMBLED_LIBRARY
                && r.bytes.len() == 32
                && !r.inline_bytes.is_empty()
                && let Ok(k) = <[u8; 32]>::try_from(r.bytes.as_slice())
            {
                st.library_bytes_by_key.insert(k, r.inline_bytes.clone());
                if let Some(wk) = super::decode::whole_library_key(&r.inline_bytes)
                    && wk != k
                {
                    st.library_bytes_by_key.insert(wk, r.inline_bytes.clone());
                }
            }
        }
        st.records = records;
        st.surface_pages.clear();
        for sp in surface_pages {
            st.surface_pages
                .entry(sp.pages.block_offset)
                .or_default()
                .push(sp);
        }
        st.standalone_textures = standalone_textures;
        let n = st.presented_surfaces.len().min(presented_surfaces.len());
        st.presented_surfaces[..n].copy_from_slice(&presented_surfaces[..n]);
    }
}

fn is_persistent_stage3(ty: u32) -> bool {
    matches!(
        ty,
        RGFX_CMD_EVENT_CREATE
            | RGFX_CMD_FENCE_CREATE
            | RGFX_CMD_SHARED_EVENT_CREATE
            | RGFX_CMD_SHARED_EVENT_IMPORT
            | RGFX_CMD_SHARED_EVENT_NAME
            | RGFX_CMD_QUEUE_CREATE
            | RGFX_CMD_DYNAMIC_LIBRARY_CREATE
            | RGFX_CMD_SAMPLER_CREATE
            | RGFX_CMD_DEPTH_STENCIL_CREATE
            | RGFX_CMD_BUFFER_CREATE
            | RGFX_CMD_BUFFER_OVER_HOST_MEMORY
            | RGFX_CMD_BUFFER_OVER_SURFACE_PAGES
            | RGFX_CMD_BUFFER_OVER_PAGES
            | RGFX_CMD_BUFFER_MANAGED_AT_OFFSET
            | RGFX_CMD_MANAGED_BUFFER_CREATE
            | RGFX_CMD_BUFFER_AT_OFFSET
            | RGFX_CMD_BUFFER_ESCAPED
            | RGFX_CMD_HEAP_CREATE
            | RGFX_CMD_HEAP_OVER_HOST_MEMORY
            | RGFX_CMD_HEAP_OVER_POOL
            | RGFX_CMD_HEAP_OVER_PAGES
            | RGFX_CMD_TEXTURE_CREATE
            | RGFX_CMD_MANAGED_TEXTURE_CREATE
            | RGFX_CMD_TEXTURE_VIEW
            | RGFX_CMD_TEXTURE_FROM_BUFFER
            | RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER
            | RGFX_CMD_TEXTURE_FROM_IOSURFACE
            | RGFX_CMD_RENDER_PIPELINE_CREATE
            | RGFX_CMD_MESH_RENDER_PIPELINE_CREATE
            | RGFX_CMD_COMPUTE_PIPELINE_CREATE
            | RGFX_CMD_ICB_CREATE
            | RGFX_CMD_ICB_WRITE
            | RGFX_CMD_ICB_SLOTS
            | RGFX_CMD_ICB_SLOTS_IN_PAGES
            | RGFX_CMD_RATE_MAP_CREATE
            | RGFX_CMD_RATE_MAP_RESET
            | RGFX_CMD_FUNCTION_HANDLE_CREATE
            | RGFX_CMD_FUNCTION_TABLE_CREATE
            | RGFX_CMD_FUNCTION_TABLE_SET
            | RGFX_CMD_VIDEO_SESSION_CREATE
    )
}

fn push_linked_libraries(out: &mut Vec<u64>, bytes: &[u8], offset: u32, count: u32) {
    let Ok(start) = usize::try_from(offset) else {
        return;
    };
    let Ok(n) = usize::try_from(count) else {
        return;
    };
    let elem = std::mem::size_of::<RgfxLinkedFunction>();
    for i in 0..n {
        let Some(at) = i.checked_mul(elem).and_then(|d| start.checked_add(d)) else {
            break;
        };
        let Some(slice) = bytes.get(at..) else {
            break;
        };
        let Ok((lf, _)) = RgfxLinkedFunction::read_from_prefix(slice) else {
            break;
        };
        if lf.library_obj_id != 0 {
            out.push(lf.library_obj_id);
        }
    }
}

fn push_pipeline_libraries(out: &mut Vec<u64>, bytes: &[u8], end_of_fixed: usize, count: u32) {
    let Ok(n) = usize::try_from(count) else {
        return;
    };
    let elem = std::mem::size_of::<RgfxPipelineLibrary>();
    let Some(total) = n.checked_mul(elem) else {
        return;
    };
    let Some(start) = bytes.len().checked_sub(total) else {
        return;
    };
    if start < end_of_fixed {
        return;
    }
    for i in 0..n {
        let Some(slice) = bytes.get(start + i * elem..) else {
            break;
        };
        let Ok((pl, _)) = RgfxPipelineLibrary::read_from_prefix(slice) else {
            break;
        };
        if pl.obj_id != 0 {
            out.push(pl.obj_id);
        }
    }
}

/// Returns all parent object IDs referenced when replaying `rec`.
fn record_parent_ids(rec: &LogRecord) -> Vec<u64> {
    let mut out = Vec::new();
    let b = &rec.bytes;
    match rec.msg_type {
        RGFX_CMD_RENDER_PIPELINE_CREATE => {
            if let Ok((m, _)) = RgfxRenderPipelineCreate::read_from_prefix(b) {
                if m.vertex_library_obj_id != 0 {
                    out.push(m.vertex_library_obj_id);
                }
                if m.fragment_library_obj_id != 0 {
                    out.push(m.fragment_library_obj_id);
                }
                push_linked_libraries(&mut out, b, m.vertex_linked_offset, m.vertex_linked_count);
                push_linked_libraries(
                    &mut out,
                    b,
                    m.fragment_linked_offset,
                    m.fragment_linked_count,
                );
            }
        }
        RGFX_CMD_MESH_RENDER_PIPELINE_CREATE => {
            if let Ok((m, _)) = RgfxMeshRenderPipelineCreate::read_from_prefix(b) {
                if m.object_library_obj_id != 0 {
                    out.push(m.object_library_obj_id);
                }
                if m.mesh_library_obj_id != 0 {
                    out.push(m.mesh_library_obj_id);
                }
                if m.fragment_library_obj_id != 0 {
                    out.push(m.fragment_library_obj_id);
                }
                push_linked_libraries(&mut out, b, m.object_linked_offset, m.object_linked_count);
                push_linked_libraries(&mut out, b, m.mesh_linked_offset, m.mesh_linked_count);
                push_linked_libraries(
                    &mut out,
                    b,
                    m.fragment_linked_offset,
                    m.fragment_linked_count,
                );
            }
        }
        RGFX_CMD_COMPUTE_PIPELINE_CREATE => {
            if let Ok((m, _)) = RgfxComputePipelineCreate::read_from_prefix(b) {
                if m.function_library_obj_id != 0 {
                    out.push(m.function_library_obj_id);
                }
                push_linked_libraries(&mut out, b, m.linked_offset, m.linked_count);
                push_pipeline_libraries(
                    &mut out,
                    b,
                    std::mem::size_of::<RgfxComputePipelineCreate>(),
                    m.library_count,
                );
            }
        }
        RGFX_CMD_DYNAMIC_LIBRARY_CREATE => {
            if let Ok((m, _)) = RgfxDynamicLibraryCreate::read_from_prefix(b)
                && m.library_obj_id != 0
            {
                out.push(m.library_obj_id);
            }
        }
        RGFX_CMD_FUNCTION_HANDLE_CREATE => {
            if let Ok((m, _)) = RgfxFunctionHandleCreate::read_from_prefix(b) {
                if m.pipeline_obj_id != 0 {
                    out.push(m.pipeline_obj_id);
                }
                if m.function.library_obj_id != 0 {
                    out.push(m.function.library_obj_id);
                }
            }
        }
        RGFX_CMD_FUNCTION_TABLE_SET => {
            if let Ok((m, rest)) = RgfxFunctionTableSet::read_from_prefix(b) {
                let count = m.count as usize;
                for chunk in rest.as_chunks::<8>().0.iter().take(count) {
                    let id = u64::from_le_bytes(*chunk);
                    if id != 0 {
                        out.push(id);
                    }
                }
            }
        }
        RGFX_CMD_TEXTURE_VIEW => {
            if let Ok((m, _)) = RgfxTextureView::read_from_prefix(b)
                && m.parent_obj_id != 0
            {
                out.push(m.parent_obj_id);
            }
        }
        RGFX_CMD_TEXTURE_CREATE => {
            if let Ok((m, _)) = RgfxTextureCreate::read_from_prefix(b)
                && m.heap_obj_id != 0
            {
                out.push(m.heap_obj_id);
            }
        }
        RGFX_CMD_TEXTURE_FROM_BUFFER => {
            if let Ok((m, _)) = RgfxTextureFromBuffer::read_from_prefix(b)
                && m.buffer_obj_id != 0
            {
                out.push(m.buffer_obj_id);
            }
        }
        RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER => {
            if let Ok((m, _)) = RgfxLinearTextureFromBuffer::read_from_prefix(b)
                && m.buffer_obj_id != 0
            {
                out.push(m.buffer_obj_id);
            }
        }
        RGFX_CMD_SHARED_EVENT_NAME => {
            if let Ok((m, _)) = RgfxSharedEventName::read_from_prefix(b)
                && m.listen_queue_obj_id != 0
            {
                out.push(m.listen_queue_obj_id);
            }
        }
        RGFX_CMD_SHARED_EVENT_IMPORT => {
            if let Ok((m, _)) = RgfxSharedEventImport::read_from_prefix(b)
                && m.listen_queue_obj_id != 0
            {
                out.push(m.listen_queue_obj_id);
            }
        }
        _ => {}
    }
    out
}

/// Drops destroyed incarnations that are no longer transitively referenced by any live object.
fn compact_records(records: &[LogRecord]) -> Vec<LogRecord> {
    let mut active_inc: HashMap<u64, usize> = HashMap::new();
    let mut active_name_inc: HashMap<u64, usize> = HashMap::new();
    let mut destroyed: Vec<bool> = Vec::new();
    let mut deps: Vec<Vec<usize>> = Vec::new();
    let mut rec_inc: Vec<Option<usize>> = Vec::with_capacity(records.len());

    for r in records {
        match r.msg_type {
            RGFX_CMD_OBJECT_DESTROY => {
                if let Some(inc) = active_inc.remove(&r.obj_id) {
                    destroyed[inc] = true;
                    rec_inc.push(Some(inc));
                } else {
                    rec_inc.push(None);
                }
            }
            RGFX_CMD_SHARED_EVENT_UNNAME => {
                let inc = RgfxSharedEventUnname::read_from_prefix(&r.bytes)
                    .ok()
                    .and_then(|(m, _)| active_name_inc.remove(&m.name));
                rec_inc.push(inc);
            }
            _ => {
                let inc = if r.obj_id != 0 {
                    *active_inc.entry(r.obj_id).or_insert_with(|| {
                        let id = destroyed.len();
                        destroyed.push(false);
                        deps.push(Vec::new());
                        id
                    })
                } else {
                    let id = destroyed.len();
                    destroyed.push(false);
                    deps.push(Vec::new());
                    id
                };
                for pid in record_parent_ids(r) {
                    if let Some(&pinc) = active_inc.get(&pid)
                        && pinc != inc
                    {
                        deps[inc].push(pinc);
                    }
                }
                if r.msg_type == RGFX_CMD_SHARED_EVENT_NAME {
                    if let Ok((m, _)) = RgfxSharedEventName::read_from_prefix(&r.bytes) {
                        active_name_inc.insert(m.name, inc);
                    }
                } else if r.msg_type == RGFX_CMD_SHARED_EVENT_IMPORT
                    && let Ok((m, _)) = RgfxSharedEventImport::read_from_prefix(&r.bytes)
                    && let Some(&ninc) = active_name_inc.get(&m.name)
                    && ninc != inc
                {
                    deps[inc].push(ninc);
                }
                rec_inc.push(Some(inc));
            }
        }
    }

    let mut keep = vec![false; destroyed.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (inc, &is_dead) in destroyed.iter().enumerate() {
        if !is_dead {
            keep[inc] = true;
            stack.push(inc);
        }
    }
    while let Some(inc) = stack.pop() {
        for &pinc in &deps[inc] {
            if !keep[pinc] {
                keep[pinc] = true;
                stack.push(pinc);
            }
        }
    }

    records
        .iter()
        .zip(rec_inc)
        .filter_map(|(r, inc)| inc.filter(|&i| keep[i]).map(|_| r.clone()))
        .collect()
}

/// Complete serialized snapshot of a [`super::GraphicsDevice`].
pub(crate) struct VgpuSnapshot {
    pub(crate) device_snapshot: Vec<u8>,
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
                    e.bytes(&p.bytes);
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
            e.bytes(&b.bytes);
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

        let shared_pool = match d.u8()? {
            0 => None,
            1 => {
                let serial = d.u64()?;
                let pieces = d.read_vec(33, |d| {
                    Some(PoolPieceSnapshot {
                        gpa: d.u64()?,
                        len: d.u64()?,
                        gpu_address: d.u64()?,
                        capture: d.capture()?,
                        bytes: d.bytes()?,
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
        let blocks = d.read_vec(37, |d| {
            Some(PrivateBlockSnapshot {
                gpu_address: d.u64()?,
                context: d.u32()?,
                len: d.u64()?,
                serial: d.u64()?,
                capture: d.capture()?,
                bytes: d.bytes()?,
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
                inline_bytes: Arc::from(d.bytes()?),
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

        assert_eq!(encoded.len(), 89);
        for offset in [29usize, 33, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81, 85] {
            let mut bad = encoded.clone();
            bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(
                VgpuSnapshot::decode(&bad).is_none(),
                "oversized count at offset {offset} must fail cleanly"
            );
        }
    }

    #[test]
    fn live_log_retains_destroyed_parent_library_for_live_pipeline() {
        let log = LiveLog::new(1);
        let ctx = 7u32;

        // Create two libraries: obj 10 (needed by pipeline 20) and obj 11 (unused).
        let lib_bytes = b"MTLB_DUMMY_PAYLOAD".to_vec();
        log.record_library(ctx, 10, Arc::from(lib_bytes.clone()), Some([0x11; 32]));
        log.record_library(ctx, 11, Arc::from(lib_bytes), Some([0x22; 32]));

        // Create a compute pipeline (obj 20) referencing library 10.
        let mut pipe = zerocopy::FromZeros::new_zeroed();
        let pipe_ref: &mut RgfxComputePipelineCreate = &mut pipe;
        pipe_ref.header.r#type = RGFX_CMD_COMPUTE_PIPELINE_CREATE;
        pipe_ref.header.size = std::mem::size_of::<RgfxComputePipelineCreate>() as u32;
        pipe_ref.obj_id = 20;
        pipe_ref.function_library_obj_id = 10;
        log.record_stage3(ctx, pipe_ref.as_bytes());

        // Destroy both libraries (e.g. ARC releasing MTLLibrary after compiling pipeline).
        for dead in [10u64, 11u64] {
            let mut d = zerocopy::FromZeros::new_zeroed();
            let d_ref: &mut RgfxObjectDestroy = &mut d;
            d_ref.header.r#type = RGFX_CMD_OBJECT_DESTROY;
            d_ref.header.size = std::mem::size_of::<RgfxObjectDestroy>() as u32;
            d_ref.obj_id = dead;
            log.record_stage3(ctx, d_ref.as_bytes());
        }

        let (records, _, _, _) = log.export();
        let summary: Vec<(u64, u32)> = records.iter().map(|r| (r.obj_id, r.msg_type)).collect();
        // Library 10 and its trailing destroy must be kept so pipeline 20 can replay;
        // unused library 11 and its destroy must be compacted away.
        assert_eq!(
            summary,
            vec![
                (10, LOG_TAG_ASSEMBLED_LIBRARY),
                (20, RGFX_CMD_COMPUTE_PIPELINE_CREATE),
                (10, RGFX_CMD_OBJECT_DESTROY),
            ]
        );
    }

    /// The recorder holds each distinct library's bytes once, however many keys (the guest's
    /// and the whole-bytes key), records and lookups name it: the resident shape measured when
    /// the recorder was removed (208 MiB under its keys and 97 MiB more in its records for one
    /// benchmark walk), now one allocation per library however often it is named.
    #[test]
    fn a_library_bytes_are_held_once_however_many_name_them() {
        let log = LiveLog::new(1);
        let ctx = 7u32;
        let bytes: Arc<[u8]> = Arc::from(vec![0xABu8; 256 * 1024].as_slice());
        log.record_library(ctx, 10, Arc::clone(&bytes), Some([0x11; 32]));
        for i in 0..8u64 {
            let mut wire = zerocopy::FromZeros::new_zeroed();
            let lookup: &mut RgfxLibraryLookup = &mut wire;
            lookup.header.r#type = RGFX_CMD_LIBRARY_LOOKUP;
            lookup.header.size = std::mem::size_of::<RgfxLibraryLookup>() as u32;
            lookup.obj_id = 20 + i;
            lookup.key = [0x11; 32];
            log.record_library_lookup(ctx, lookup.as_bytes());
        }
        let (records, _, _, _) = log.export();
        let assembled: Vec<&LogRecord> = records
            .iter()
            .filter(|r| r.msg_type == LOG_TAG_ASSEMBLED_LIBRARY)
            .collect();
        assert_eq!(assembled.len(), 9);
        assert!(
            assembled
                .iter()
                .all(|r| Arc::ptr_eq(&r.inline_bytes, &bytes)),
            "a record re-copied the library bytes"
        );
        let logical: usize = assembled.iter().map(|r| r.inline_bytes.len()).sum();
        let mut pointers: Vec<*const u8> = assembled
            .iter()
            .map(|r| Arc::as_ptr(&r.inline_bytes) as *const u8)
            .collect();
        pointers.sort_unstable();
        pointers.dedup();
        let resident = pointers.len() * bytes.len();
        eprintln!(
            "library bytes for 9 namings of one 256 KiB library: logical={logical}, resident={resident}"
        );
        assert_eq!(resident, bytes.len());
        let st = log.state.lock();
        assert!(!st.library_bytes_by_key.is_empty());
        assert!(
            st.library_bytes_by_key
                .values()
                .all(|v| Arc::ptr_eq(v, &bytes)),
            "the key map holds its own copy"
        );
    }
}
