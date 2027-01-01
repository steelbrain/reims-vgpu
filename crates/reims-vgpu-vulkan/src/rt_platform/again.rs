//! What takes a Shared block of rt's over host pages, an import of dma-bufs of them or a copy
//! ([`super::copied`]), at its GPU address again in a later process: rt's `BlockCaptureInfo` as
//! core carries it ([`ImportCapture`]).

use metal2vulkan_runtime as rt;

use crate::core::platform::made_again::ImportCapture;

/// The log target of the refusals.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// What takes `block` at its address again (rt's `Block::capture_info`); `None`, logged, where rt
/// says that nothing does.
pub(super) fn capture_of(block: &rt::Block) -> Option<ImportCapture> {
    let capture = (block.capture_info())
        .inspect_err(|error| {
            log::info!(
                target: TARGET,
                "block {} is taken again at its address by no later process: {error}",
                block.id.get()
            );
        })
        .ok()?;
    Some(ImportCapture {
        imported: capture.imported,
        alloc_len: capture.alloc_len,
        offset: capture.offset,
        len: capture.len,
        gpu_address: capture.gpu_address,
        opaque_buffer_address: capture.opaque_buffer_address,
        opaque_memory_address: capture.opaque_memory_address,
    })
}

/// rt's capture of `again`, a Shared block's.
pub(super) fn of(again: &ImportCapture) -> rt::BlockCaptureInfo {
    rt::BlockCaptureInfo {
        class: rt::MemoryClass::Shared,
        alloc_len: again.alloc_len,
        offset: again.offset,
        len: again.len,
        gpu_address: again.gpu_address,
        opaque_buffer_address: again.opaque_buffer_address,
        opaque_memory_address: again.opaque_memory_address,
        imported: again.imported,
        buffers_only: false,
        host_mapped: false,
    }
}
