//! The committed wire header, `include/reims_graphics_wire.h`, as the guest's kext and option
//! ROM compile it: as C11 and as C++17, with no warning, its records laid out as `wire`'s.

// A failure is the assertion (architecture 17.4).
#![allow(clippy::unwrap_used)]

use reims_vgpu_graphics::ops;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

/// What the guest's code checks of the header: its fields' offsets and its constants, as the
/// design's tables give them. Each record's size is `include/reims_graphics_wire_sizes.h`'s
/// (`tests/wire_sizes.rs`).
const CHECKS: &str = r#"
#include "reims_graphics_wire.h"
#include <stddef.h>
#ifdef __cplusplus
#define CHECK(e) static_assert(e, #e)
#else
#define CHECK(e) _Static_assert(e, #e)
#endif
CHECK(sizeof(RgfxRingHeader) == RGFX_RING_HEADER_SIZE);
CHECK(offsetof(RgfxRingHeader, producer) == 0x00);
CHECK(offsetof(RgfxRingHeader, completed_seqno) == 0x08);
CHECK(offsetof(RgfxRingHeader, consumer) == 0x40);
CHECK(offsetof(RgfxRingHeader, consumer_idle) == 0x80);
CHECK(offsetof(RgfxRingHeader, armed) == 0xc0);
CHECK(offsetof(RgfxMsgHeader, size) == 4);
CHECK(offsetof(RgfxMsgHeader, seqno) == 8);
CHECK(offsetof(RgfxSetScanout, offset) == 32);
CHECK(offsetof(RgfxSetCursor, offset) == 40);
CHECK(offsetof(RgfxSetDisplayPower, on) == 20);
CHECK(RGFX_FEATURE_DISPLAY_POWER == 0x2000000000ULL);
CHECK(offsetof(RgfxDisplays, count) + 4 == RGFX_DISPLAYS_ENTRIES_OFFSET);
CHECK(offsetof(RgfxVblank, count) == 24);
CHECK(offsetof(RgfxPointerOver, y) == 24);
CHECK(offsetof(RgfxPointerOver, buttons) == 28);
CHECK(offsetof(RgfxPointerMotion, wheel) == 24);
CHECK(offsetof(RgfxPointerMotion, buttons) == 28);
CHECK(RGFX_FEATURE_POINTER_MOTION == (1ULL << 51));
CHECK(offsetof(RgfxSetDisplayRate, refresh_mhz) == 20);
CHECK(RGFX_FEATURE_EXT_DISPLAY_RATE == (1u << 3));
CHECK(offsetof(RgfxPointerLook, display) == 16);
CHECK(RGFX_FEATURE_EXT_STOP_REQUEST == (1u << 5));
CHECK(RGFX_FEATURE_EXT_RESUMED == (1u << 8));
CHECK(RGFX_FEATURE_EXT_MANAGED_PLACE == (1u << 10));
CHECK(RGFX_FEATURE_EXT_PIPELINE_AWAIT == (1u << 11));
CHECK(RGFX_FEATURE_EXT_MANAGED_OWN_COPY == (1u << 12));
CHECK(RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES == (1u << 13));
CHECK(RGFX_FEATURE_EXT_RENDER_BARRIER_RESOURCES == (1u << 14));
CHECK(RGFX_FEATURE_EXT_PAGES_NO_MEMORY == (1u << 15));
CHECK(RGFX_FEATURE_EXT_CLIPBOARD == (1u << 17));
CHECK(offsetof(RgfxClipboard, session) == 24 && offsetof(RgfxClipboard, active) == 60);
CHECK(RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK == (1u << 16));
CHECK(RGFX_MANAGED_TEXTURE_LINEAR == 1 && RGFX_MANAGED_TEXTURE_TWO_COPIES == 2);
CHECK(RGFX_MANAGED_ROW_ALIGN == 256);
CHECK(offsetof(RgfxScroll, fine_up) == 24);
CHECK(offsetof(RgfxScrollStep, flags) == 32);
CHECK(offsetof(RgfxTouches, fingers) == 24);
CHECK(sizeof(RgfxTouch) == 12 && RGFX_TOUCHES_MAX == 5);
CHECK(RGFX_FEATURE_VT_MESSAGES == (1ULL << 52));
CHECK(sizeof(RgfxVtMessage) == RGFX_VT_MESSAGE_RUNS_OFFSET);
CHECK(offsetof(RgfxVtMessage, surfaces) == 32);
CHECK(offsetof(RgfxVtSurface, planes) == 40);
CHECK(RGFX_VT_SURFACE_PLANES == 2);
CHECK(offsetof(RgfxVtStatus, status) == 16);
CHECK(sizeof(RgfxVtHostMessage) == RGFX_VT_HOST_MESSAGE_BYTES_OFFSET);
CHECK(RGFX_VT_HOST_MESSAGE_MAX == 0x4000 && RGFX_VT_MESSAGE_MAX == 0xa00000);
CHECK(RGFX_FEATURE_VT_RING == (1ULL << 54));
CHECK(offsetof(RgfxVtRing, produced) == 16);
CHECK(RGFX_VT_RING_OFFSET == 0x20000 && RGFX_VT_RING_DATA_SIZE == 0x200000);
CHECK(RGFX_VT_RING_OFFSET + RGFX_RING_HEADER_SIZE + RGFX_VT_RING_DATA_SIZE <= RGFX_ALLOCATIONS_OFFSET);
CHECK(RGFX_POINTER_BUTTON_LEFT == 1 && RGFX_POINTER_BUTTON_EXTRA == 16);
CHECK(offsetof(RgfxDisplayBounds, min_x) == 20);
CHECK(offsetof(RgfxDisplayBounds, max_y) == 32);
CHECK(RGFX_FEATURE_CURSOR_COLOR == (1ULL << 55));
CHECK(RGFX_FEATURE_BUFFER_ESCAPED == (1ULL << 56));
CHECK(offsetof(RgfxBufferEscaped, obj_id) == 16);
CHECK(offsetof(RgfxBufferEscaped, kind) == 24);
CHECK(RGFX_BUFFER_ESCAPED_GPU_ADDRESS == 0 && RGFX_BUFFER_ESCAPED_RESIDENCY_SET == 3);
CHECK(RGFX_FEATURE_SURFACE_REFILL == (1ULL << 58));
CHECK(RGFX_SURFACE_USE_WRITES == 1 && RGFX_SURFACE_USE_REFILL == 2);
CHECK(offsetof(RgfxCursorCurve, params) == 4);
CHECK(RGFX_FEATURE_POOL == (1ULL << 57));
CHECK(RGFX_REG_POOL_BASE_LO == 0x044 && RGFX_REG_POOL_BASE_HI == 0x048);
CHECK(RGFX_REG_POOL_LENGTH_LO == 0x04c && RGFX_REG_POOL_LENGTH_HI == 0x050);
CHECK(offsetof(RgfxPoolTake, length) == 24);
CHECK(offsetof(RgfxPoolGive, pool_offset) == 24 && offsetof(RgfxPoolGive, length) == 32);
CHECK(offsetof(RgfxPoolBlock, status) == 16 && offsetof(RgfxPoolBlock, pool_offset) == 24);
CHECK(offsetof(RgfxPoolBlock, gpu_address) == 40);
CHECK(RGFX_FEATURE_POOL_ADDRESSES == (1ULL << 59));
CHECK(RGFX_POOL_BLOCK_ALIGN == 0x10000 && RGFX_POOL_TAKE_MAX == 0x100000000ULL);
CHECK(RGFX_FEATURE_PRIVATE_BLOCKS == (1ULL << 60));
CHECK(offsetof(RgfxPrivateTake, context) == 16 && offsetof(RgfxPrivateTake, length) == 24);
CHECK(offsetof(RgfxPrivateTake, holds) == 20);
CHECK(RGFX_PRIVATE_HOLDS_ANYTHING == 0 && RGFX_PRIVATE_HOLDS_BUFFERS == 1);
CHECK(offsetof(RgfxPrivateBlock, mixes) == 20 && RGFX_PRIVATE_MIXES == 1);
CHECK(offsetof(RgfxPrivateGive, gpu_address) == 24 && offsetof(RgfxPrivateGive, length) == 32);
CHECK(offsetof(RgfxPrivateBlock, status) == 16 && offsetof(RgfxPrivateBlock, gpu_address) == 24);
CHECK(offsetof(RgfxPrivateBlock, length) == 32);
CHECK(RGFX_PRIVATE_BLOCK_ALIGN == 0x10000 && RGFX_PRIVATE_TAKE_MAX == 0x10000000000ULL);
CHECK(RGFX_FEATURE_IMPORT_ADDRESSES == (1ULL << 61));
CHECK(offsetof(RgfxPagesAnswer, status) == 16);
CHECK(offsetof(RgfxPagesAnswer, gpu_address) == 24);
CHECK(RGFX_FEATURE_IMPORT_ADDRESSES_LATER == (1 << 9));
CHECK(offsetof(RgfxPagesBufferAddress, obj_id) == 16);
CHECK(offsetof(RgfxManagedTexturePlace, obj_id) == 16);
CHECK(offsetof(RgfxPipelineAwait, obj_id) == 16);
CHECK(RGFX_FEATURE_SURFACE_CACHE_EVERY == (1ULL << 62));
CHECK(RGFX_FEATURE_MANAGED_AT_COPY == (1ULL << 63));
CHECK(RGFX_REG_FEATURES_EXT == 0x058 && RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES == 1);
CHECK(RGFX_FEATURE_EXT_SURFACE_HOLD == (1 << 2) && RGFX_SURFACE_HOLD_ROOM == 0x1000);
CHECK(offsetof(RgfxSharedTextureCreate, resource_id) == 24);
CHECK(offsetof(RgfxSharedTextureCreate, desc) == 32);
CHECK(offsetof(RgfxSharedTextureName, obj_id) == 16 && offsetof(RgfxSharedTextureName, name) == 24);
CHECK(offsetof(RgfxSharedTextureImport, name) == 24);
CHECK(offsetof(RgfxSharedTextureImport, resource_id) == 32);
CHECK(offsetof(RgfxSharedTextureUnname, name) == 24);
CHECK(offsetof(RgfxSharedTexture, status) == 16 && offsetof(RgfxSharedTexture, desc) == 24);
CHECK(offsetof(RgfxCursorColor, on) == 20 && offsetof(RgfxCursorColor, source_curves) == 24);
CHECK(offsetof(RgfxCursorColor, to_xyz) == 120 && offsetof(RgfxCursorColor, from_xyz) == 156);
CHECK(offsetof(RgfxCursorColor, blend_curves) == 192);
CHECK(RGFX_CURVE_BYPASS == 0 && RGFX_CURVE_TYPE0 == 1 && RGFX_CURVE_TYPE4 == 5);
CHECK(RGFX_MAGIC == 0x58464752);
CHECK(RGFX_MSG_PAD == 0);
CHECK(RGFX_CONTROL_SUBMIT_OFFSET == 0x00000);
CHECK(RGFX_CONTROL_COMPLETE_OFFSET == 0x10000);
CHECK(RGFX_ALLOCATIONS_OFFSET == 0x400000);
CHECK(RGFX_SCANOUT_SPAN == 0x8000000);
CHECK(RGFX_CURSOR_SPAN == 0x40000);
CHECK(RGFX_CONTEXT_ALLOCATIONS_OFFSET == 0x8400000);
CHECK(RGFX_FEATURE_MULTI_DISPLAY == (1ULL << 48));
CHECK(RGFX_FEATURE_POINTER_OVER == (1ULL << 49));
CHECK(RGFX_FEATURE_DISPLAY_BOUNDS == (1ULL << 50));
CHECK(RGFX_DISPLAYS_MAX == 4);
CHECK(RGFX_SCANOUT_ROOM_ALIGN == 0x10000);
CHECK(RGFX_SCANOUT_STRIDE_ALIGN == 256);
CHECK(((RGFX_SCANOUT_SPAN / 3) & ~(RGFX_SCANOUT_ROOM_ALIGN - 1)) == 0x2aa0000);
CHECK(RGFX_CONTEXT_OBJ_ID_SHIFT == 40);
CHECK(sizeof(RgfxLibraryCreate) == RGFX_LIBRARY_BYTES_OFFSET);
CHECK(offsetof(RgfxLibraryCreate, key) == 0x28);
CHECK(offsetof(RgfxLibraryFromRegion, key) == 0x50);
CHECK(offsetof(RgfxLibraryLookup, key) == 0x20);
CHECK(offsetof(RgfxCommandBufferInRegion, byte_length) == 0x18);
CHECK(offsetof(RgfxMessageInBlock, message_type) == 0x38);
CHECK(RGFX_RESOURCE_ID_LIMIT == 16381);
CHECK(RGFX_FEATURE_SMALL_ID_CHUNKS == (1 << 23));
CHECK(RGFX_RESOURCE_ID_SMALL_CHUNK == 16);
CHECK(RGFX_RESOURCE_ID_SMALL_CHUNKS == 1020);
CHECK(sizeof(RgfxTextureFromIOSurface) == RGFX_SURFACE_FACTS_OFFSET);
CHECK(offsetof(RgfxSurfaceFacts, chroma_offset) == 0x10);
CHECK(offsetof(RgfxSurfaceFacts, ycbcr_matrix) == 0x20);
CHECK(RGFX_YCBCR_MATRIX_OTHER == 7);
CHECK(offsetof(RgfxTextureView, pixel_format) == 0x28);
CHECK(offsetof(RgfxTextureView, swizzle) == 0x44);
CHECK(RGFX_TEXTURE_VIEW_SUBRANGE == 1);
CHECK(RGFX_TEXTURE_VIEW_SWIZZLE == 2);
CHECK(offsetof(RgfxArgumentLayoutQuery, reply_offset) == 0x18);
CHECK(offsetof(RgfxArgumentLayoutQuery, source) == 0x30);
CHECK(offsetof(RgfxArgumentLayoutQuery, constant_count) == 0x4c);
CHECK(offsetof(RgfxArgumentMemberRecord, layout) == 0x28);
CHECK(RGFX_PASS_FLAG_SAMPLE_POSITIONS == 8);
CHECK(offsetof(RgfxRenderPassSamplePositions, position_bits) == 8);
CHECK(RGFX_PASS_FLAG_VISIBILITY_RESULT == 16);
CHECK(offsetof(RgfxRenderPassVisibility, result_type) == 8);
CHECK(offsetof(RgfxCbScheduled, cb_obj_id) == 16);
CHECK(offsetof(RgfxCbSubmitted, cb_obj_id) == 16);
CHECK(RGFX_FEATURE_CB_SUBMITTED == 4);
CHECK(RGFX_FEATURE_SURFACE_PAGES == 1);
CHECK(offsetof(RgfxSurfacePages, run_count) == 0x14);
CHECK(offsetof(RgfxSurfacePages, runs_offset) == 0x28);
CHECK(offsetof(RgfxSurfacePages, length) == 0x30);
CHECK(RGFX_SURFACE_PAGES_CACHE_OFFSET == sizeof(RgfxSurfacePages));
CHECK(offsetof(RgfxSurfaceDownload, block_offset) == 16);
CHECK(offsetof(RgfxOpSurfaceUse, cpu_gen) == 8);
CHECK(offsetof(RgfxOpSurfaceUse, flags) == 16);
CHECK(RGFX_PRESENT_SURFACE_GEN_OFFSET == sizeof(RgfxPresentSurface));
CHECK(offsetof(RgfxBufferOverSurfacePages, length) == 0x28);
CHECK(offsetof(RgfxBufferOverSurfacePages, options) == 0x30);
CHECK(offsetof(RgfxSamplerState, status) == 16);
CHECK(offsetof(RgfxSamplerState, gpu_resource_id) == 24);
CHECK(RGFX_STATUS_TOO_SMALL == 6);
CHECK(RGFX_STATUS_LOST == 7);
CHECK(RGFX_STATUS_NO_MEMORY == 8);
CHECK(RGFX_ARGUMENT_STRUCT == 11);
CHECK(RGFX_CONTROL_RING_ID == 0);
CHECK(RGFX_CONTROL_VECTOR == 0);
CHECK(RGFX_REG_DRIVER_FEATURES_LO == 0x024);
CHECK(RGFX_REG_DRIVER_FEATURES_HI == 0x028);
CHECK(RGFX_FEATURE_QUIET_SCHEDULED == (1 << 3));
CHECK(offsetof(RgfxRingHeader, producer_waiting) == 0x10);
CHECK(offsetof(RgfxRingHeader, raise_all) == 0xc4);
CHECK(RGFX_QUEUE_CREATE_FLAGS_OFFSET == sizeof(RgfxQueueCreate));
CHECK(RGFX_FEATURE_UNSHARED_QUEUES == (1 << 13));
CHECK(RGFX_QUEUE_UNSHARED == (1 << 3));
CHECK(RGFX_QUEUE_COUNT == (1 << 4) && RGFX_FEATURE_EXT_QUEUE_COUNT == (1u << 6));
CHECK(offsetof(RgfxQueueCreateFlags, max_command_buffer_count) == 4);
CHECK(offsetof(RgfxOpQueueBarrier, before_stages) == 8);
CHECK(offsetof(RgfxSurfaceOrderWait, seqno) == 8);
CHECK(RGFX_FEATURE_COMMIT_ORDER == (1 << 18));
CHECK(RGFX_FEATURE_HOST_TIME == (1 << 20));
CHECK(RGFX_REG_HOST_TIME_LO == 0x038);
CHECK(RGFX_REG_HOST_TIME_HI == 0x03c);
CHECK(RGFX_FEATURE_MANAGED_TEXTURE_SLABS == (1 << 21));
CHECK(RGFX_FEATURE_MANAGED_BUFFER_SLABS == (1 << 22));
CHECK(offsetof(RgfxManagedBufferCreate, gpu_address) == 24);
CHECK(offsetof(RgfxManagedBufferCreate, cpu_buffer_obj_id) == 32);
CHECK(offsetof(RgfxManagedBufferCreate, length) == 40);
CHECK(offsetof(RgfxManagedBufferCreate, options) == 48);
CHECK(RGFX_MANAGED_BUFFER_ZERO_OFFSET == sizeof(RgfxManagedBufferCreate));
CHECK(RGFX_FEATURE_DISPLAY_COLOR == (1 << 24));
CHECK(RGFX_FEATURE_MESH_PIPELINES == (1 << 25));
CHECK(offsetof(RgfxMeshRenderPipelineCreate, colors) == 192);
CHECK(offsetof(RgfxOpDrawMeshThreads, threads_per_object_threadgroup) == 24);
CHECK(offsetof(RgfxOpDrawMeshThreads, threads_per_mesh_threadgroup) == 48);
CHECK(offsetof(RgfxOpDrawMeshThreadgroupsIndirect, threads_per_mesh_threadgroup) == 40);
CHECK(RGFX_PIPELINE_KIND_MESH == 2);
CHECK(RGFX_PIPELINE_REFLECTION_MESH_OFFSET == sizeof(RgfxPipelineReflection));
CHECK(offsetof(RgfxPresentSurface, flags) == 0x1c);
CHECK(RGFX_PRESENT_KEEP == (1 << 0));
CHECK(RGFX_FEATURE_SURFACE_ORDER == (1 << 11));
CHECK(RGFX_FEATURE_SUBMIT_ROOM == (1 << 16));
CHECK(RGFX_FEATURE_SHARED_EVENT_NAMES == (1 << 26));
CHECK(RGFX_FEATURE_OPENCL_MODE == (1 << 27));
CHECK(RGFX_FEATURE_PRIVATE_RENDER_STATE == (1 << 28));
CHECK(RGFX_RENDER_PIPELINE_PRIVATE_STATE == (1 << 6));
CHECK(offsetof(RgfxRenderPipelinePrivateState, sample_coverage) == 8);
CHECK(offsetof(RgfxRenderPipelinePrivateState, logic_operation) == 12);
CHECK(offsetof(RgfxRenderPipelinePrivateState, flags) == 16);
CHECK(offsetof(RgfxSharedEventName, obj_id) == 16);
CHECK(offsetof(RgfxSharedEventName, name) == 24);
CHECK(offsetof(RgfxSharedEventName, listen_queue_obj_id) == 32);
CHECK(offsetof(RgfxSharedEventImport, name) == 24);
CHECK(offsetof(RgfxSharedEventImport, listen_queue_obj_id) == 32);
CHECK(offsetof(RgfxSharedEventValue, status) == 16);
CHECK(offsetof(RgfxSharedEventValue, value) == 24);
CHECK(offsetof(RgfxSharedEventUnname, name) == 24);
CHECK(RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA == 0x1000000000ULL);
CHECK(offsetof(RgfxTextureDidModifyData, obj_id) == 16);
CHECK(RGFX_FEATURE_EXT_TEXTURE_CREATOR == (1u << 7));
CHECK(RGFX_TEXTURE_DID_MODIFY_DATA_CAUSE_OFFSET == sizeof(RgfxTextureDidModifyData));
CHECK(offsetof(RgfxTextureDidModifyDataCause, creator) == 4);
CHECK(RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA == 1 && RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION == 2);
CHECK(RGFX_TEXTURE_FROM_BUFFER_CREATOR_OFFSET == sizeof(RgfxTextureFromBuffer));
CHECK(offsetof(RgfxTextureFromBufferCreator, descriptor_storage_mode) == 4);
CHECK(offsetof(RgfxTextureFromBufferCreator, flags) == 6);
CHECK(RGFX_TEXTURE_CREATOR_PUBLIC == 1 && RGFX_TEXTURE_CREATOR_TILED == 2);
CHECK(RGFX_TEXTURE_CREATOR_SURFACE == 3 && RGFX_TEXTURE_CREATOR_IN_HEAP == 1);
CHECK(RGFX_FEATURE_RATE_MAPS == 0x4000000000ULL);
CHECK(offsetof(RgfxRateMapCreate, obj_id) == 16);
CHECK(offsetof(RgfxRateMapCreate, screen_width) == 24);
CHECK(offsetof(RgfxRateMapCreate, flags) == 48);
CHECK(offsetof(RgfxRateMapCreate, mutability) == 52);
CHECK(offsetof(RgfxRateMapCreate, layer_count) == 56);
CHECK(offsetof(RgfxRateMapCreate, layers_offset) == 60);
CHECK(offsetof(RgfxRateMapLayer, samples_offset) == 8);
CHECK(offsetof(RgfxRateMapState, status) == 16);
CHECK(offsetof(RgfxRateMapState, screen_width) == 24);
CHECK(offsetof(RgfxRateMapState, granularity_width) == 48);
CHECK(offsetof(RgfxRateMapState, layer_count) == 72);
CHECK(offsetof(RgfxRateMapState, parameter_size) == 88);
CHECK(offsetof(RgfxRateMapQuery, at) == 24);
CHECK(offsetof(RgfxRateMapQuery, buffer_obj_id) == 32);
CHECK(offsetof(RgfxRateMapQuery, query) == 40);
CHECK(offsetof(RgfxRateMapQuery, x_bits) == 44);
CHECK(offsetof(RgfxRateMapAnswer, values) == 24);
CHECK(RGFX_PASS_FLAG_RATE_MAP == 32);
CHECK(RGFX_PASS_FLAG_OPENGL_MODE == 64);
CHECK(RGFX_FEATURE_FUNCTION_POINTERS == 0x8000000000ULL);
CHECK(offsetof(RgfxFunctionHandleCreate, obj_id) == 16);
CHECK(offsetof(RgfxFunctionHandleCreate, pipeline_obj_id) == 24);
CHECK(offsetof(RgfxFunctionHandleCreate, function) == 32);
CHECK(offsetof(RgfxFunctionTableCreate, function_count) == 32);
CHECK(offsetof(RgfxFunctionTableSet, first) == 24);
CHECK(offsetof(RgfxFunctionTableSet, count) == 32);
CHECK(offsetof(RgfxFunctionPointerState, status) == 16);
CHECK(offsetof(RgfxFunctionPointerState, gpu_resource_id) == 24);
CHECK(offsetof(RgfxFunctionPointerState, allocated_size) == 32);
CHECK(offsetof(RgfxFunctionPointerState, resource_options) == 40);
CHECK(RGFX_FEATURE_DYNAMIC_LIBRARIES == 0x10000000000ULL);
CHECK(offsetof(RgfxDynamicLibraryCreate, obj_id) == 16);
CHECK(offsetof(RgfxDynamicLibraryCreate, library_obj_id) == 24);
CHECK(RGFX_FEATURE_PIPELINE_KEYS == 0x20000000000ULL);
CHECK(RGFX_FEATURE_ICB_SLOTS_IN_PAGES == 0x40000000000ULL);
CHECK(RGFX_FEATURE_DOORBELL_ASKS == 0x80000000000ULL);
CHECK(RGFX_DOORBELL_ASKS == 1);
CHECK(RGFX_FEATURE_GUEST_TIMES == 0x100000000000ULL);
CHECK(offsetof(RgfxOpGuestTimes, committed_ns) == 8);
CHECK(offsetof(RgfxOpGuestTimes, posted_ns) == 16);
CHECK(RGFX_GUEST_TIMES_POSTED_OFFSET == RGFX_COMMAND_BUFFER_OPS_OFFSET + sizeof(RgfxOpHeader) + 16);
CHECK(RGFX_FEATURE_UPLOADS_WRITTEN == (1ULL << 53));
CHECK(offsetof(RgfxUploadWritten, length) == 8);
CHECK(offsetof(RgfxRingHeader, guest_clock_offset_ns) == 0x18);
CHECK(offsetof(RgfxRingHeader, guest_clock_bound_ns) == 0x20);
CHECK(RGFX_FEATURE_READ_ONLY_PAGES == 0x200000000000ULL);
CHECK(RGFX_SURFACE_PAGES_READ_ONLY == 0x20);
CHECK(RGFX_FEATURE_UNCHANGING_PAGES == 0x80000000ULL);
CHECK((RGFX_FEATURE_UNCHANGING_PAGES & 0xffffffff00000000ULL) == 0);
CHECK(RGFX_SURFACE_PAGES_UNCHANGING == 0x40);
CHECK(RGFX_SURFACE_PAGES_COPY_ON_WRITE == 0x80);
CHECK(RGFX_SURFACE_PAGES_REFUSABLE == 0x1000);
CHECK(offsetof(RgfxIcbSlotPagesRun, block_offset) == 8);
CHECK(offsetof(RgfxIcbSlotPagesRun, block_size) == 16);
CHECK(offsetof(RgfxIcbSlotPagesRun, pages_offset) == 24);
CHECK(offsetof(RgfxIcbSlotPagesRun, first_command) == 32);
CHECK(offsetof(RgfxIcbSlotPagesRun, slot_bytes) == 40);
CHECK(offsetof(RgfxIcbSlotPagesRun, kind) == 44);
CHECK(offsetof(RgfxIcbSlotPagesRun, bindings_b) == 47);
CHECK(RGFX_PIPELINE_REFLECT_KEYED == (1 << 2));
CHECK(RGFX_RENDER_PIPELINE_ANSWER_KEY == (1 << 7));
CHECK(RGFX_COMPUTE_PIPELINE_ANSWER_KEY == (1 << 3));
CHECK(RGFX_PIPELINE_REFLECTION_KEY_OFFSET == sizeof(RgfxPipelineReflection));
CHECK(offsetof(RgfxComputePipelineCreate, function_library_obj_id) == 24);
CHECK(offsetof(RgfxRenderPipelineCreate, vertex_library_obj_id) == 24);
CHECK(offsetof(RgfxRenderPipelineCreate, fragment_library_obj_id) == 32);
CHECK(offsetof(RgfxRenderPipelineCreate, tessellation_partition_mode) == 464);
CHECK(offsetof(RgfxRenderPipelineCreate, max_fragment_call_stack_depth) == 492);
CHECK(RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE == (1 << 8));
CHECK(offsetof(RgfxLinkedFunction, library_obj_id) == 0);
CHECK(offsetof(RgfxPipelineLibrary, name_offset) == 8);
CHECK(offsetof(RgfxPipelineLibrary, name_len) == 12);
CHECK(offsetof(RgfxComputePipelineCreate, library_count) == 92);
CHECK(offsetof(RgfxBufferOverPages, gpu_address) == 24);
CHECK(offsetof(RgfxBufferOverPages, length) == 56);
CHECK(offsetof(RgfxBufferOverPages, options) == 64);
CHECK(RGFX_SURFACE_PAGES_PRIVATE == (1 << 1));
CHECK(RGFX_SAMPLER_CREATE_EXT_OFFSET == sizeof(RgfxSamplerCreate));
CHECK(offsetof(RgfxSamplerCreateExt, lod_bias_bits) == 4);
CHECK(offsetof(RgfxDeviceInfo, family_answers) == 976);
CHECK(offsetof(RgfxDeviceInfo, name) == 1112);
CHECK(offsetof(RgfxDeviceInfo, features_lo) == 0x451);
CHECK(RGFX_DEVICE_NAME_LEN == 256);
CHECK(offsetof(RgfxDeviceInfo, formats) == 1432);
CHECK(offsetof(RgfxFormatAnswers, linear_alignment) == 0x3e);
CHECK(offsetof(RgfxRenderPipelineCreate, colors) == 128);
CHECK(offsetof(RgfxDeviceInfo, sampler_reduction_support) == 0x452);
CHECK(offsetof(RgfxDeviceInfo, linear_row_alignment) == 0x454);
int main(void) { return 0; }
"#;

/// The number of each message (`RGFX_CMD_*` and `RGFX_EVT_*`, one numbering), of each op of a
/// command buffer (`RGFX_OP_*`) and of each of an indirect command buffer's (`RGFX_ICB_OP_*`), in
/// order: what a guest built earlier sends and reads them by, so none ever moves, and a number
/// that goes out of use is not given again. A new one adds its row, and one that goes moves its row
/// to [`RETIRED`].
const NUMBERS: &str = "\
RGFX_CMD_GET_DISPLAYS 0x1
RGFX_CMD_SET_SCANOUT 0x2
RGFX_CMD_SET_CURSOR 0x3
RGFX_CMD_MOVE_CURSOR 0x4
RGFX_CMD_SET_VBLANK 0x5
RGFX_CMD_PRESENT_SURFACE 0x6
RGFX_CMD_DISPLAY_COLOR 0x7
RGFX_CMD_SET_DISPLAY_POWER 0x8
RGFX_CMD_DISPLAY_BOUNDS 0x9
RGFX_CMD_CURSOR_COLOR 0xa
RGFX_CMD_SCROLL_DEVICES 0xb
RGFX_CMD_HIDDEN_PLACES 0xc
RGFX_CMD_SET_DISPLAY_RATE 0xd
RGFX_EVT_COMPLETE 0x100
RGFX_EVT_DISPLAYS 0x101
RGFX_EVT_DISPLAY_CHANGED 0x102
RGFX_EVT_VBLANK 0x103
RGFX_EVT_POINTER_OVER 0x104
RGFX_EVT_POINTER_MOTION 0x105
RGFX_EVT_SCROLL 0x106
RGFX_EVT_POINTER_LOOK 0x107
RGFX_EVT_STOP_REQUEST 0x108
RGFX_EVT_RESUMED 0x109
RGFX_EVT_SCROLL_STEP 0x10a
RGFX_EVT_TOUCHES 0x10b
RGFX_CMD_QUEUE_CREATE 0x200
RGFX_CMD_OBJECT_DESTROY 0x201
RGFX_CMD_HEAP_CREATE 0x202
RGFX_CMD_HEAP_OVER_HOST_MEMORY 0x203
RGFX_CMD_BUFFER_CREATE 0x204
RGFX_CMD_BUFFER_OVER_HOST_MEMORY 0x205
RGFX_CMD_BUFFER_AT_OFFSET 0x206
RGFX_CMD_TEXTURE_CREATE 0x207
RGFX_CMD_TEXTURE_FROM_BUFFER 0x208
RGFX_CMD_TEXTURE_FROM_IOSURFACE 0x209
RGFX_CMD_SAMPLER_CREATE 0x20a
RGFX_CMD_DEPTH_STENCIL_CREATE 0x20b
RGFX_CMD_LIBRARY_CREATE 0x20c
RGFX_CMD_RENDER_PIPELINE_CREATE 0x20d
RGFX_CMD_COMPUTE_PIPELINE_CREATE 0x20e
RGFX_CMD_EVENT_CREATE 0x20f
RGFX_CMD_SHARED_EVENT_CREATE 0x210
RGFX_CMD_FENCE_CREATE 0x211
RGFX_CMD_LIBRARY_FROM_REGION 0x212
RGFX_CMD_LIBRARY_LOOKUP 0x213
RGFX_CMD_BUFFER_DID_MODIFY_RANGE 0x214
RGFX_CMD_MANAGED_TEXTURE_CREATE 0x215
RGFX_CMD_TEXTURE_REPLACE_REGION 0x216
RGFX_CMD_TEXTURE_VIEW 0x217
RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN 0x218
RGFX_CMD_ARGUMENT_LAYOUT 0x219
RGFX_CMD_SHARED_EVENT_SET_VALUE 0x21a
RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER 0x21b
RGFX_CMD_BUFFER_OVER_SURFACE_PAGES 0x21c
RGFX_CMD_VIDEO_SESSION_CREATE 0x21d
RGFX_CMD_BUFFER_OVER_PAGES 0x21e
RGFX_CMD_ICB_CREATE 0x228
RGFX_CMD_ICB_WRITE 0x229
RGFX_CMD_ICB_SLOTS 0x22c
RGFX_CMD_MANAGED_BUFFER_CREATE 0x22d
RGFX_CMD_MESH_RENDER_PIPELINE_CREATE 0x22e
RGFX_CMD_SHARED_EVENT_NAME 0x22f
RGFX_CMD_SHARED_EVENT_IMPORT 0x230
RGFX_CMD_SHARED_EVENT_UNNAME 0x231
RGFX_CMD_TEXTURE_DID_MODIFY_DATA 0x232
RGFX_CMD_RATE_MAP_CREATE 0x233
RGFX_CMD_RATE_MAP_RESET 0x234
RGFX_CMD_RATE_MAP_QUERY 0x235
RGFX_CMD_FUNCTION_HANDLE_CREATE 0x236
RGFX_CMD_FUNCTION_TABLE_CREATE 0x237
RGFX_CMD_FUNCTION_TABLE_SET 0x238
RGFX_CMD_DYNAMIC_LIBRARY_CREATE 0x239
RGFX_CMD_ICB_SLOTS_IN_PAGES 0x23a
RGFX_CMD_BUFFER_ESCAPED 0x23b
RGFX_CMD_HEAP_OVER_POOL 0x23c
RGFX_CMD_PAGES_BUFFER_ADDRESS 0x23d
RGFX_CMD_SHARED_TEXTURE_CREATE 0x23e
RGFX_CMD_SHARED_TEXTURE_NAME 0x23f
RGFX_CMD_SHARED_TEXTURE_IMPORT 0x240
RGFX_CMD_SHARED_TEXTURE_UNNAME 0x241
RGFX_CMD_MANAGED_TEXTURE_PLACE 0x242
RGFX_CMD_PIPELINE_AWAIT 0x243
RGFX_CMD_MESSAGE_IN_BLOCK 0x244
RGFX_CMD_CLIPBOARD 0x245
RGFX_CMD_CONTEXT_CLOSE 0x2f0
RGFX_CMD_BLOCK_RELEASE 0x2f2
RGFX_CMD_BLOCK_GRANT 0x2f3
RGFX_CMD_BLOCK_SHARE 0x2f4
RGFX_CMD_BLOCK_UNSHARE 0x2f5
RGFX_CMD_SURFACE_PAGES 0x2f6
RGFX_CMD_SURFACE_DOWNLOAD 0x2f7
RGFX_CMD_RESOURCE_ID_SMALL_CHUNK 0x2f8
RGFX_CMD_VT_MESSAGE 0x2fa
RGFX_CMD_POOL_TAKE 0x2fb
RGFX_CMD_POOL_GIVE 0x2fc
RGFX_CMD_PRIVATE_TAKE 0x2fd
RGFX_CMD_PRIVATE_GIVE 0x2fe
RGFX_CMD_COMMAND_BUFFER 0x300
RGFX_CMD_COMMAND_BUFFER_IN_REGION 0x301
RGFX_CMD_SCHEDULED_ASK 0x303
RGFX_CMD_COMMAND_BUFFER_PIECE 0x304
RGFX_EVT_CB_COMPLETE 0x400
RGFX_EVT_EVENT_SIGNALLED 0x401
RGFX_EVT_PIPELINE_REFLECTION 0x402
RGFX_EVT_SIZE_AND_ALIGN 0x403
RGFX_EVT_SAMPLER_STATE 0x404
RGFX_EVT_CB_SCHEDULED 0x405
RGFX_EVT_CB_SUBMITTED 0x406
RGFX_EVT_ICB_STATE 0x407
RGFX_EVT_SUBMIT_ROOM 0x408
RGFX_EVT_SHARED_EVENT_VALUE 0x409
RGFX_EVT_RATE_MAP_STATE 0x40a
RGFX_EVT_RATE_MAP_ANSWER 0x40b
RGFX_EVT_FUNCTION_POINTER_STATE 0x40c
RGFX_EVT_VT_STATUS 0x40d
RGFX_EVT_VT_MESSAGE 0x40e
RGFX_EVT_VT_RING 0x40f
RGFX_EVT_POOL_BLOCK 0x410
RGFX_EVT_PRIVATE_BLOCK 0x411
RGFX_EVT_SHARED_TEXTURE 0x412
RGFX_EVT_SURFACE_HOLD_LOWERED 0x413
RGFX_EVT_CLIPBOARD 0x414
RGFX_OP_ENCODER_BEGIN_RENDER 0x1
RGFX_OP_ENCODER_BEGIN_COMPUTE 0x2
RGFX_OP_ENCODER_BEGIN_BLIT 0x3
RGFX_OP_ENCODER_END 0x4
RGFX_OP_SIGNAL_EVENT 0x5
RGFX_OP_WAIT_EVENT 0x6
RGFX_OP_SURFACE_USE 0x7
RGFX_OP_SUBMITTED 0x8
RGFX_OP_ENCODER_BEGIN_VIDEO 0x9
RGFX_OP_QUEUE_BARRIER 0xa
RGFX_OP_SCHEDULED_WANTED 0xb
RGFX_OP_SURFACE_ORDER 0xc
RGFX_OP_COMMIT_ORDER 0xd
RGFX_OP_GUEST_TIMES 0xe
RGFX_OP_UPLOADS_WRITTEN 0xf
RGFX_OP_PIECES_BEFORE 0x10
RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE 0x1000
RGFX_OP_RENDER_SET_VERTEX_BUFFER 0x1001
RGFX_OP_RENDER_SET_FRAGMENT_BUFFER 0x1002
RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE 0x1003
RGFX_OP_RENDER_SET_VIEWPORT 0x1004
RGFX_OP_RENDER_SET_SCISSOR_RECT 0x1005
RGFX_OP_RENDER_DRAW_PRIMITIVES 0x1006
RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES 0x1007
RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES 0x1008
RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE 0x1009
RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT 0x100a
RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES 0x100b
RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE 0x100c
RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT 0x100d
RGFX_OP_RENDER_DRAW_PATCHES 0x100e
RGFX_OP_RENDER_DRAW_PATCHES_INDIRECT 0x100f
RGFX_OP_RENDER_DRAW_INDEXED_PATCHES 0x1010
RGFX_OP_RENDER_DRAW_INDEXED_PATCHES_INDIRECT 0x1011
RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE 0x1012
RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER 0x1015
RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT 0x1016
RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE 0x1017
RGFX_OP_RENDER_UPDATE_FENCE 0x1018
RGFX_OP_RENDER_WAIT_FOR_FENCE 0x1019
RGFX_OP_RENDER_SET_CULL_MODE 0x101a
RGFX_OP_RENDER_SET_FRONT_FACING_WINDING 0x101b
RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE 0x101c
RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI 0x101d
RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE 0x101e
RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION 0x101f
RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION 0x1020
RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION_OPTIONS 0x1021
RGFX_OP_RENDER_SET_COLOR_STORE_ACTION 0x1022
RGFX_OP_RENDER_SET_COLOR_STORE_ACTION_OPTIONS 0x1023
RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE 0x1024
RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET 0x1026
RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET 0x1027
RGFX_OP_RENDER_SET_TILE_BUFFER_OFFSET 0x1028
RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET_ATTRIBUTE_STRIDE 0x1029
RGFX_OP_RENDER_SET_THREADGROUP_MEMORY_LENGTH 0x102a
RGFX_OP_RENDER_SET_LINE_WIDTH 0x102c
RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_SCALE 0x102e
RGFX_OP_RENDER_SET_BLEND_COLOR_RED 0x102f
RGFX_OP_RENDER_SET_DEPTH_BIAS 0x1030
RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED 0x1032
RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE 0x1033
RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE 0x1036
RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_BUFFER 0x103a
RGFX_OP_RENDER_SET_VERTEX_BUFFERS 0x103b
RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS 0x103c
RGFX_OP_RENDER_SET_TILE_BUFFERS 0x103d
RGFX_OP_RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES 0x103e
RGFX_OP_RENDER_SET_VERTEX_TEXTURES 0x103f
RGFX_OP_RENDER_SET_FRAGMENT_TEXTURES 0x1040
RGFX_OP_RENDER_SET_TILE_TEXTURES 0x1041
RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES 0x1042
RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES 0x1043
RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES 0x1044
RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES_LOD_CLAMPS 0x1045
RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES_LOD_CLAMPS 0x1046
RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES_LOD_CLAMPS 0x1047
RGFX_OP_RENDER_SET_SCISSOR_RECTS 0x1048
RGFX_OP_RENDER_SET_VIEWPORTS 0x1049
RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_COUNT 0x104a
RGFX_OP_RENDER_USE_HEAPS 0x104b
RGFX_OP_RENDER_USE_HEAPS_STAGES 0x104c
RGFX_OP_RENDER_USE_RESOURCES 0x104d
RGFX_OP_RENDER_USE_RESOURCES_STAGES 0x104e
RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION_OPTIONS 0x104f
RGFX_OP_RENDER_SET_OBJECT_BUFFERS 0x1051
RGFX_OP_RENDER_SET_MESH_BUFFERS 0x1052
RGFX_OP_RENDER_SET_OBJECT_BUFFER_OFFSET 0x1053
RGFX_OP_RENDER_SET_MESH_BUFFER_OFFSET 0x1054
RGFX_OP_RENDER_SET_OBJECT_TEXTURES 0x1055
RGFX_OP_RENDER_SET_MESH_TEXTURES 0x1056
RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES 0x1057
RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES 0x1058
RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES_LOD_CLAMPS 0x1059
RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES_LOD_CLAMPS 0x105a
RGFX_OP_RENDER_SET_OBJECT_THREADGROUP_MEMORY_LENGTH 0x105b
RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS 0x105c
RGFX_OP_RENDER_DRAW_MESH_THREADS 0x105d
RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT 0x105e
RGFX_OP_RENDER_MEMORY_BARRIER_WITH_RESOURCES 0x105f
RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE 0x2000
RGFX_OP_COMPUTE_SET_BUFFER_OFFSET 0x2001
RGFX_OP_COMPUTE_SET_BUFFER_OFFSET_ATTRIBUTE_STRIDE 0x2002
RGFX_OP_COMPUTE_SET_BUFFERS 0x2003
RGFX_OP_COMPUTE_SET_BUFFERS_ATTRIBUTE_STRIDES 0x2004
RGFX_OP_COMPUTE_SET_TEXTURE 0x2005
RGFX_OP_COMPUTE_SET_TEXTURES 0x2006
RGFX_OP_COMPUTE_SET_SAMPLER_STATES 0x2007
RGFX_OP_COMPUTE_SET_SAMPLER_STATES_LOD_CLAMPS 0x2008
RGFX_OP_COMPUTE_SET_THREADGROUP_MEMORY_LENGTH 0x2009
RGFX_OP_COMPUTE_SET_STAGE_IN_REGION 0x200a
RGFX_OP_COMPUTE_SET_STAGE_IN_REGION_INDIRECT 0x200b
RGFX_OP_COMPUTE_SET_IMAGEBLOCK_WIDTH 0x200c
RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS 0x200d
RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS_INDIRECT 0x200e
RGFX_OP_COMPUTE_DISPATCH_THREADS 0x200f
RGFX_OP_COMPUTE_USE_RESOURCES 0x2011
RGFX_OP_COMPUTE_USE_HEAPS 0x2012
RGFX_OP_COMPUTE_MEMORY_BARRIER_RESOURCES 0x2013
RGFX_OP_COMPUTE_MEMORY_BARRIER_SCOPE 0x2014
RGFX_OP_COMPUTE_UPDATE_FENCE 0x2015
RGFX_OP_COMPUTE_WAIT_FOR_FENCE 0x2016
RGFX_OP_COMPUTE_EXECUTE_COMMANDS_INDIRECT 0x2017
RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER 0x2018
RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLE 0x201e
RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLES 0x201f
RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER 0x3000
RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE 0x3001
RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE_OPTIONS 0x3002
RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER 0x3003
RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER_OPTIONS 0x3004
RGFX_OP_BLIT_COPY_TEXTURE_REGION 0x3005
RGFX_OP_BLIT_COPY_TEXTURE_SLICES 0x3007
RGFX_OP_BLIT_COPY_INDIRECT_COMMAND_BUFFER 0x3008
RGFX_OP_BLIT_FILL_BUFFER 0x3009
RGFX_OP_BLIT_GENERATE_MIPMAPS 0x300d
RGFX_OP_BLIT_OPTIMIZE_FOR_CPU 0x3010
RGFX_OP_BLIT_OPTIMIZE_FOR_CPU_SLICE 0x3011
RGFX_OP_BLIT_OPTIMIZE_FOR_GPU 0x3012
RGFX_OP_BLIT_OPTIMIZE_FOR_GPU_SLICE 0x3013
RGFX_OP_BLIT_OPTIMIZE_INDIRECT_COMMAND_BUFFER 0x3014
RGFX_OP_BLIT_RESET_COMMANDS_IN_BUFFER 0x3015
RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE 0x3016
RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE 0x3017
RGFX_OP_BLIT_UPDATE_FENCE 0x3018
RGFX_OP_BLIT_WAIT_FOR_FENCE 0x3019
RGFX_OP_VIDEO_DECODE_H264 0x4000
RGFX_OP_VIDEO_DECODE_H265 0x4001
RGFX_OP_VIDEO_ENCODE_H264 0x4002
RGFX_OP_VIDEO_ENCODE_H265 0x4003
RGFX_ICB_OP_RENDER_PIPELINE 0x1
RGFX_ICB_OP_VERTEX_BUFFER 0x2
RGFX_ICB_OP_VERTEX_BUFFER_STRIDE 0x3
RGFX_ICB_OP_FRAGMENT_BUFFER 0x4
RGFX_ICB_OP_DRAW 0x5
RGFX_ICB_OP_DRAW_INDEXED 0x6
RGFX_ICB_OP_DRAW_PATCHES 0x7
RGFX_ICB_OP_DRAW_INDEXED_PATCHES 0x8
RGFX_ICB_OP_RENDER_SET_BARRIER 0x9
RGFX_ICB_OP_RENDER_CLEAR_BARRIER 0xa
RGFX_ICB_OP_RENDER_RESET 0xb
RGFX_ICB_OP_RENDER_RESET_RANGE 0xc
RGFX_ICB_OP_COMPUTE_PIPELINE 0x21
RGFX_ICB_OP_KERNEL_BUFFER 0x22
RGFX_ICB_OP_KERNEL_BUFFER_STRIDE 0x23
RGFX_ICB_OP_DISPATCH_THREADGROUPS 0x24
RGFX_ICB_OP_DISPATCH_THREADS 0x25
RGFX_ICB_OP_THREADGROUP_MEMORY 0x26
RGFX_ICB_OP_STAGE_IN_REGION 0x27
RGFX_ICB_OP_IMAGEBLOCK 0x28
RGFX_ICB_OP_COMPUTE_SET_BARRIER 0x29
RGFX_ICB_OP_COMPUTE_CLEAR_BARRIER 0x2a
RGFX_ICB_OP_COMPUTE_RESET 0x2b
RGFX_ICB_OP_COMPUTE_RESET_RANGE 0x2c
";

/// The messages and ops gone from the header, at the numbers no other is given: a guest built with
/// one still sends it, or waits for it, by its number. A row never leaves this list, and a join of
/// two branches keeps both sides' rows: nothing can tell a number dropped here from one never given.
const RETIRED: &str = "\
RGFX_CMD_HEAP_OVER_PAGES 0x22a
RGFX_CMD_BUFFER_MANAGED_AT_OFFSET 0x22b
RGFX_CMD_RESOURCE_ID_CHUNK 0x2f1
RGFX_CMD_PIPELINE_ANSWERS 0x2f9
RGFX_CMD_COMMAND_BUFFER_PART 0x302
RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION 0x1013
RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION_INDEX 0x1014
RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_MODE 0x1025
RGFX_OP_RENDER_SET_ALPHA_TEST_REFERENCE_VALUE 0x102b
RGFX_OP_RENDER_SET_POINT_SIZE 0x102d
RGFX_OP_RENDER_SET_VIEWPORT_TRANSFORM_ENABLED 0x1031
RGFX_OP_RENDER_SET_DEPTH_CLEARED 0x1034
RGFX_OP_RENDER_SET_STENCIL_CLEARED 0x1035
RGFX_OP_RENDER_SET_COLOR_RESOLVE_TEXTURE 0x1037
RGFX_OP_RENDER_SET_DEPTH_RESOLVE_TEXTURE 0x1038
RGFX_OP_RENDER_SET_STENCIL_RESOLVE_TEXTURE 0x1039
RGFX_OP_RENDER_RESET_STATE 0x1050
RGFX_OP_COMPUTE_DISPATCH_THREADS_INDIRECT 0x2010
RGFX_OP_COMPUTE_ENCODE_START_IF 0x2019
RGFX_OP_COMPUTE_ENCODE_START_WHILE 0x201a
RGFX_OP_COMPUTE_ENCODE_START_ELSE 0x201b
RGFX_OP_COMPUTE_ENCODE_START_DO_WHILE 0x201c
RGFX_OP_COMPUTE_COMPRESSED_TEXTURE_REINTERPRETATION_FLUSH 0x201d
RGFX_OP_BLIT_COPY_TEXTURE_REGION_OPTIONS 0x3006
RGFX_OP_BLIT_FILL_BUFFER_PATTERN4 0x300a
RGFX_OP_BLIT_FILL_TEXTURE 0x300b
RGFX_OP_BLIT_FILL_TEXTURE_COLOR 0x300c
RGFX_OP_BLIT_INVALIDATE_COMPRESSED_TEXTURE 0x300e
RGFX_OP_BLIT_INVALIDATE_COMPRESSED_TEXTURE_SLICE 0x300f
";

/// Compiles [`CHECKS`] against the committed header with `cc`, in `language`, with `std`.
fn compile(language: &str, std: &str) {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let tmp = std::env::temp_dir().join(format!("rgfx-wire-{}-{language}.c", std::process::id()));
    std::fs::write(&tmp, CHECKS).unwrap();
    let out = Command::new("cc")
        .args([
            "-x",
            language,
            std,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-fsyntax-only",
        ])
        .arg("-I")
        .arg(dir.join("include"))
        .arg(&tmp)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "{language}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The header compiles as C11, with each record laid out as the design says
#[test]
fn the_wire_header_compiles_as_c11() {
    compile("c", "-std=c11");
}

/// The header compiles as C++17, as the kext includes it
#[test]
fn the_wire_header_compiles_as_cxx17() {
    compile("c++", "-std=c++17");
}

/// The header defines each message and op at the number [`NUMBERS`] gives it and none other, no
/// two of one numbering alike, those [`RETIRED`] lists included, and each op in the group its name
/// says
#[test]
fn every_message_and_op_keeps_its_number() {
    let header = std::fs::read_to_string(
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
            .join("include/reims_graphics_wire.h"),
    )
    .unwrap();
    let numbering = |name: &str| {
        let kinds = [("CMD_", 0), ("EVT_", 0), ("OP_", 1), ("ICB_OP_", 2)];
        let rest = name.strip_prefix("RGFX_")?;
        // A group's own number, and a place in an op.
        if rest.starts_with("OP_GROUP_") || rest == "OP_BODY_OFFSET" {
            return None;
        }
        Some(kinds.iter().find(|(kind, _)| rest.starts_with(kind))?.1)
    };
    let defined: BTreeMap<&str, u16> = header
        .lines()
        .filter_map(|l| l.strip_prefix("#define ")?.split_once(' '))
        .filter(|(name, _)| numbering(name).is_some())
        .map(|(name, number)| (name, number.parse().unwrap()))
        .collect();
    let rows = |table: &'static str| {
        let rows: BTreeMap<&str, u16> = table
            .lines()
            .map(|l| l.split_once(" 0x").unwrap())
            .map(|(name, number)| (name, u16::from_str_radix(number, 16).unwrap()))
            .collect();
        assert_eq!(table.lines().count(), rows.len(), "a name has two rows");
        rows
    };
    let (pinned, retired) = (rows(NUMBERS), rows(RETIRED));
    let differ: Vec<_> = defined
        .iter()
        .filter(|(name, number)| pinned.get(*name) != Some(number))
        .chain(
            pinned
                .iter()
                .filter(|(name, _)| !defined.contains_key(*name)),
        )
        .collect();
    assert!(differ.is_empty(), "moved, new or gone: {differ:x?}");

    let mut taken = BTreeSet::new();
    for (name, &number) in pinned.iter().chain(&retired) {
        assert!(
            taken.insert((numbering(name), number)),
            "{name}: {number:#x} is another's"
        );
        if let Some(op) = name.strip_prefix("RGFX_OP_") {
            let group = match op.split('_').next().unwrap() {
                "RENDER" => ops::RGFX_OP_GROUP_RENDER,
                "COMPUTE" => ops::RGFX_OP_GROUP_COMPUTE,
                "BLIT" => ops::RGFX_OP_GROUP_BLIT,
                "VIDEO" => ops::RGFX_OP_GROUP_VIDEO,
                _ => ops::RGFX_OP_GROUP_FRAMING,
            };
            assert_eq!(ops::op_group(number), group, "{name}");
        }
    }
}

/// Every `#[repr(C)]` record of `wire` and `ops` is in the committed header, but those
/// `cbindgen.toml` excludes: cbindgen writes a record no function names only where its export list
/// names it, and the guest's kext and bundle build their messages from the header
#[test]
fn every_wire_record_is_in_the_header() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let read = |path: PathBuf| std::fs::read_to_string(path).unwrap();
    let header = read(dir.join("include/reims_graphics_wire.h"));
    let config = read(dir.join("cbindgen.toml"));
    let excluded: Vec<&str> = config
        .lines()
        .find_map(|l| l.strip_prefix("exclude = ["))
        .unwrap()
        .split('"')
        .skip(1)
        .step_by(2)
        .collect();
    let mut sources = vec![dir.join("src/wire.rs"), dir.join("src/ops.rs")];
    for entry in std::fs::read_dir(dir.join("src/ops")).unwrap() {
        sources.push(entry.unwrap().path());
    }
    let mut missing = Vec::new();
    let mut records = 0;
    for source in sources {
        let text = read(source);
        let lines: Vec<&str> = text.lines().collect();
        for (n, line) in lines.iter().enumerate() {
            let Some(name) = line
                .strip_prefix("pub struct ")
                .and_then(|rest| rest.split([' ', '{', '<']).next())
            else {
                continue;
            };
            // Its attributes: the lines above it back to its doc comment.
            let attributes = lines[..n]
                .iter()
                .rev()
                .take_while(|l| !l.starts_with("///") && !l.trim().is_empty());
            if !attributes.into_iter().any(|l| *l == "#[repr(C)]") {
                continue;
            }
            records += 1;
            if !excluded.contains(&name) && !header.contains(&format!("}} {name};")) {
                missing.push(name.to_owned());
            }
        }
    }
    assert!(records > 200, "only {records} records found");
    assert!(missing.is_empty(), "not in the header: {missing:?}");
}
