//! The committed wire header, `include/reims_graphics_wire.h`, as the guest's kext and option
//! ROM compile it: as C11 and as C++17, with no warning, its records laid out as `wire`'s.

// A failure is the assertion (architecture 17.4).
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::process::Command;

/// What the guest's code checks of the header: each record's size and fields' offsets, as the
/// design's tables give them.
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
CHECK(sizeof(RgfxMsgHeader) == 16);
CHECK(offsetof(RgfxMsgHeader, size) == 4);
CHECK(offsetof(RgfxMsgHeader, seqno) == 8);
CHECK(sizeof(RgfxSetScanout) == 40);
CHECK(offsetof(RgfxSetScanout, offset) == 32);
CHECK(sizeof(RgfxSetCursor) == 48);
CHECK(offsetof(RgfxSetCursor, offset) == 40);
CHECK(sizeof(RgfxMoveCursor) == 32);
CHECK(sizeof(RgfxSetVblank) == 24);
CHECK(sizeof(RgfxSetDisplayPower) == 24);
CHECK(offsetof(RgfxSetDisplayPower, on) == 20);
CHECK(RGFX_CMD_SET_DISPLAY_POWER == 8);
CHECK(RGFX_FEATURE_DISPLAY_POWER == 0x2000000000ULL);
CHECK(sizeof(RgfxComplete) == 24);
CHECK(offsetof(RgfxDisplays, count) + 4 == RGFX_DISPLAYS_ENTRIES_OFFSET);
CHECK(sizeof(RgfxDisplayEntry) == 16);
CHECK(sizeof(RgfxDisplayScale) == 8);
CHECK(sizeof(RgfxModeEntry) == 12);
CHECK(sizeof(RgfxDisplayChanged) == 24);
CHECK(sizeof(RgfxVblank) == 40);
CHECK(offsetof(RgfxVblank, count) == 24);
CHECK(sizeof(RgfxPointerOver) == 32);
CHECK(offsetof(RgfxPointerOver, y) == 24);
CHECK(offsetof(RgfxPointerOver, buttons) == 28);
CHECK(RGFX_EVT_POINTER_OVER == 0x104);
CHECK(sizeof(RgfxPointerMotion) == 32);
CHECK(offsetof(RgfxPointerMotion, wheel) == 24);
CHECK(offsetof(RgfxPointerMotion, buttons) == 28);
CHECK(RGFX_EVT_POINTER_MOTION == 0x105);
CHECK(RGFX_FEATURE_POINTER_MOTION == (1ULL << 51));
CHECK(RGFX_CMD_SCROLL_DEVICES == 11 && sizeof(RgfxScrollDevices) == 24);
CHECK(RGFX_EVT_SCROLL == 0x106 && sizeof(RgfxScroll) == 32);
CHECK(RGFX_CMD_HIDDEN_PLACES == 12 && sizeof(RgfxHiddenPlaces) == 24);
CHECK(RGFX_CMD_SET_DISPLAY_RATE == 13 && sizeof(RgfxSetDisplayRate) == 24);
CHECK(offsetof(RgfxSetDisplayRate, refresh_mhz) == 20);
CHECK(RGFX_FEATURE_EXT_DISPLAY_RATE == (1u << 3));
CHECK(RGFX_EVT_POINTER_LOOK == 0x107 && sizeof(RgfxPointerLook) == 24);
CHECK(offsetof(RgfxPointerLook, display) == 16);
CHECK(RGFX_EVT_STOP_REQUEST == 0x108 && sizeof(RgfxStopRequest) == 16);
CHECK(RGFX_FEATURE_EXT_STOP_REQUEST == (1u << 5));
CHECK(RGFX_EVT_RESUMED == 0x109 && sizeof(RgfxResumed) == 16);
CHECK(RGFX_FEATURE_EXT_RESUMED == (1u << 8));
CHECK(RGFX_FEATURE_EXT_MANAGED_TWO_COPIES == (1u << 9));
CHECK(RGFX_FEATURE_EXT_MANAGED_PLACE == (1u << 10));
CHECK(RGFX_MANAGED_TEXTURE_LINEAR == 1 && RGFX_MANAGED_TEXTURE_TWO_COPIES == 2);
CHECK(RGFX_MANAGED_ROW_ALIGN == 256);
CHECK(offsetof(RgfxScroll, fine_up) == 24);
CHECK(RGFX_EVT_SCROLL_STEP == 0x10a && sizeof(RgfxScrollStep) == 48);
CHECK(offsetof(RgfxScrollStep, flags) == 32);
CHECK(RGFX_FEATURE_VT_MESSAGES == (1ULL << 52));
CHECK(RGFX_CMD_VT_MESSAGE == 0x2fa);
CHECK(sizeof(RgfxVtMessage) == RGFX_VT_MESSAGE_RUNS_OFFSET);
CHECK(offsetof(RgfxVtMessage, surfaces) == 32);
CHECK(sizeof(RgfxVtSurface) == 88 && offsetof(RgfxVtSurface, planes) == 40);
CHECK(sizeof(RgfxVtSurfacePlane) == 24 && RGFX_VT_SURFACE_PLANES == 2);
CHECK(RGFX_EVT_VT_STATUS == 0x40d && sizeof(RgfxVtStatus) == 24);
CHECK(offsetof(RgfxVtStatus, status) == 16);
CHECK(RGFX_EVT_VT_MESSAGE == 0x40e);
CHECK(sizeof(RgfxVtHostMessage) == RGFX_VT_HOST_MESSAGE_BYTES_OFFSET);
CHECK(RGFX_VT_HOST_MESSAGE_MAX == 0x4000 && RGFX_VT_MESSAGE_MAX == 0xa00000);
CHECK(RGFX_FEATURE_VT_RING == (1ULL << 54));
CHECK(RGFX_EVT_VT_RING == 0x40f && sizeof(RgfxVtRing) == 24);
CHECK(offsetof(RgfxVtRing, produced) == 16);
CHECK(RGFX_VT_RING_OFFSET == 0x20000 && RGFX_VT_RING_DATA_SIZE == 0x200000);
CHECK(RGFX_VT_RING_OFFSET + RGFX_RING_HEADER_SIZE + RGFX_VT_RING_DATA_SIZE <= RGFX_ALLOCATIONS_OFFSET);
CHECK(RGFX_POINTER_BUTTON_LEFT == 1 && RGFX_POINTER_BUTTON_EXTRA == 16);
CHECK(sizeof(RgfxDisplayBounds) == 40);
CHECK(offsetof(RgfxDisplayBounds, min_x) == 20);
CHECK(offsetof(RgfxDisplayBounds, max_y) == 32);
CHECK(RGFX_CMD_DISPLAY_BOUNDS == 9);
CHECK(RGFX_FEATURE_CURSOR_COLOR == (1ULL << 55));
CHECK(RGFX_CMD_CURSOR_COLOR == 10);
CHECK(RGFX_FEATURE_BUFFER_ESCAPED == (1ULL << 56));
CHECK(RGFX_CMD_BUFFER_ESCAPED == 0x23b);
CHECK(sizeof(RgfxBufferEscaped) == 32);
CHECK(offsetof(RgfxBufferEscaped, obj_id) == 16);
CHECK(offsetof(RgfxBufferEscaped, kind) == 24);
CHECK(RGFX_BUFFER_ESCAPED_GPU_ADDRESS == 0 && RGFX_BUFFER_ESCAPED_RESIDENCY_SET == 3);
CHECK(RGFX_FEATURE_SURFACE_REFILL == (1ULL << 58));
CHECK(RGFX_SURFACE_USE_WRITES == 1 && RGFX_SURFACE_USE_REFILL == 2);
CHECK(sizeof(RgfxCursorCurve) == 32 && offsetof(RgfxCursorCurve, params) == 4);
CHECK(sizeof(RgfxCursorColor) == 288);
CHECK(RGFX_FEATURE_POOL == (1ULL << 57));
CHECK(RGFX_REG_POOL_BASE_LO == 0x044 && RGFX_REG_POOL_BASE_HI == 0x048);
CHECK(RGFX_REG_POOL_LENGTH_LO == 0x04c && RGFX_REG_POOL_LENGTH_HI == 0x050);
CHECK(RGFX_CMD_POOL_TAKE == 0x2fb && sizeof(RgfxPoolTake) == 32 && offsetof(RgfxPoolTake, length) == 24);
CHECK(RGFX_CMD_POOL_GIVE == 0x2fc && sizeof(RgfxPoolGive) == 40);
CHECK(offsetof(RgfxPoolGive, pool_offset) == 24 && offsetof(RgfxPoolGive, length) == 32);
CHECK(RGFX_EVT_POOL_BLOCK == 0x410 && sizeof(RgfxPoolBlock) == 48);
CHECK(offsetof(RgfxPoolBlock, status) == 16 && offsetof(RgfxPoolBlock, pool_offset) == 24);
CHECK(offsetof(RgfxPoolBlock, gpu_address) == 40);
CHECK(RGFX_FEATURE_POOL_ADDRESSES == (1ULL << 59));
CHECK(RGFX_POOL_BLOCK_ALIGN == 0x10000 && RGFX_POOL_TAKE_MAX == 0x100000000ULL);
CHECK(RGFX_CMD_HEAP_OVER_POOL == 0x23c);
CHECK(RGFX_FEATURE_PRIVATE_BLOCKS == (1ULL << 60));
CHECK(RGFX_CMD_PRIVATE_TAKE == 0x2fd && sizeof(RgfxPrivateTake) == 32);
CHECK(offsetof(RgfxPrivateTake, context) == 16 && offsetof(RgfxPrivateTake, length) == 24);
CHECK(RGFX_CMD_PRIVATE_GIVE == 0x2fe && sizeof(RgfxPrivateGive) == 40);
CHECK(offsetof(RgfxPrivateGive, gpu_address) == 24 && offsetof(RgfxPrivateGive, length) == 32);
CHECK(RGFX_EVT_PRIVATE_BLOCK == 0x411 && sizeof(RgfxPrivateBlock) == 40);
CHECK(offsetof(RgfxPrivateBlock, status) == 16 && offsetof(RgfxPrivateBlock, gpu_address) == 24);
CHECK(offsetof(RgfxPrivateBlock, length) == 32);
CHECK(RGFX_PRIVATE_BLOCK_ALIGN == 0x10000 && RGFX_PRIVATE_TAKE_MAX == 0x10000000000ULL);
CHECK(RGFX_FEATURE_IMPORT_ADDRESSES == (1ULL << 61));
CHECK(sizeof(RgfxPagesAnswer) == 32 && offsetof(RgfxPagesAnswer, status) == 16);
CHECK(offsetof(RgfxPagesAnswer, gpu_address) == 24);
CHECK(RGFX_FEATURE_IMPORT_ADDRESSES_LATER == (1 << 9));
CHECK(RGFX_CMD_PAGES_BUFFER_ADDRESS == 0x23d && sizeof(RgfxPagesBufferAddress) == 24);
CHECK(offsetof(RgfxPagesBufferAddress, obj_id) == 16);
CHECK(RGFX_CMD_MANAGED_TEXTURE_PLACE == 0x242 && sizeof(RgfxManagedTexturePlace) == 24);
CHECK(offsetof(RgfxManagedTexturePlace, obj_id) == 16);
CHECK(RGFX_FEATURE_SURFACE_CACHE_EVERY == (1ULL << 62));
CHECK(RGFX_FEATURE_MANAGED_AT_COPY == (1ULL << 63));
CHECK(RGFX_REG_FEATURES_EXT == 0x058 && RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES == 1);
CHECK(RGFX_FEATURE_EXT_SURFACE_HOLD == (1 << 2) && RGFX_SURFACE_HOLD_ROOM == 0x1000);
CHECK(RGFX_CMD_SHARED_TEXTURE_CREATE == 0x23e && sizeof(RgfxSharedTextureCreate) == 80);
CHECK(offsetof(RgfxSharedTextureCreate, resource_id) == 24);
CHECK(offsetof(RgfxSharedTextureCreate, desc) == 32);
CHECK(RGFX_CMD_SHARED_TEXTURE_NAME == 0x23f && sizeof(RgfxSharedTextureName) == 32);
CHECK(offsetof(RgfxSharedTextureName, obj_id) == 16 && offsetof(RgfxSharedTextureName, name) == 24);
CHECK(RGFX_CMD_SHARED_TEXTURE_IMPORT == 0x240 && sizeof(RgfxSharedTextureImport) == 40);
CHECK(offsetof(RgfxSharedTextureImport, name) == 24);
CHECK(offsetof(RgfxSharedTextureImport, resource_id) == 32);
CHECK(RGFX_CMD_SHARED_TEXTURE_UNNAME == 0x241 && sizeof(RgfxSharedTextureUnname) == 32);
CHECK(offsetof(RgfxSharedTextureUnname, name) == 24);
CHECK(RGFX_EVT_SHARED_TEXTURE == 0x412 && sizeof(RgfxSharedTexture) == 72);
CHECK(offsetof(RgfxSharedTexture, status) == 16 && offsetof(RgfxSharedTexture, desc) == 24);
CHECK(offsetof(RgfxCursorColor, on) == 20 && offsetof(RgfxCursorColor, source_curves) == 24);
CHECK(offsetof(RgfxCursorColor, to_xyz) == 120 && offsetof(RgfxCursorColor, from_xyz) == 156);
CHECK(offsetof(RgfxCursorColor, blend_curves) == 192);
CHECK(RGFX_CURVE_BYPASS == 0 && RGFX_CURVE_TYPE0 == 1 && RGFX_CURVE_TYPE4 == 5);
CHECK(RGFX_MAGIC == 0x58464752);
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
CHECK(sizeof(RgfxContextClose) == 24);
CHECK(RGFX_CMD_CONTEXT_CLOSE == 0x2f0);
CHECK(sizeof(RgfxLibraryCreate) == RGFX_LIBRARY_BYTES_OFFSET);
CHECK(offsetof(RgfxLibraryCreate, key) == 0x28);
CHECK(sizeof(RgfxLibraryFromRegion) == 112);
CHECK(offsetof(RgfxLibraryFromRegion, key) == 0x50);
CHECK(sizeof(RgfxLibraryLookup) == 64);
CHECK(offsetof(RgfxLibraryLookup, key) == 0x20);
CHECK(RGFX_CMD_LIBRARY_LOOKUP == 0x213);
CHECK(sizeof(RgfxResourceIdChunk) == 24);
CHECK(RGFX_CMD_RESOURCE_ID_CHUNK == 0x2f1);
CHECK(sizeof(RgfxCommandBufferInRegion) == 32);
CHECK(offsetof(RgfxCommandBufferInRegion, byte_length) == 0x18);
CHECK(RGFX_CMD_COMMAND_BUFFER_IN_REGION == 0x301);
CHECK(RGFX_RESOURCE_ID_LIMIT == 16381);
CHECK(RGFX_RESOURCE_ID_CHUNK == 64);
CHECK(RGFX_FEATURE_SMALL_ID_CHUNKS == (1 << 23));
CHECK(RGFX_CMD_RESOURCE_ID_SMALL_CHUNK == 0x2f8);
CHECK(RGFX_CMD_PIPELINE_ANSWERS == 0x2f9);
CHECK(sizeof(RgfxPipelineAnswersQuery) == 24);
CHECK(offsetof(RgfxPipelineAnswersQuery, first) == 16);
CHECK(offsetof(RgfxPipelineAnswersQuery, most) == 20);
CHECK(RGFX_FEATURE_PIPELINE_ANSWERS == 0x800000000000ULL);
CHECK(RGFX_RESOURCE_ID_SMALL_CHUNK == 16);
CHECK(RGFX_RESOURCE_ID_SMALL_CHUNKS == 1020);
CHECK(RGFX_RESOURCE_ID_CHUNKS == 255);
CHECK(sizeof(RgfxTextureFromIOSurface) == RGFX_SURFACE_FACTS_OFFSET);
CHECK(sizeof(RgfxSurfaceFacts) == 40);
CHECK(offsetof(RgfxSurfaceFacts, chroma_offset) == 0x10);
CHECK(offsetof(RgfxSurfaceFacts, ycbcr_matrix) == 0x20);
CHECK(RGFX_YCBCR_MATRIX_OTHER == 7);
CHECK(sizeof(RgfxTextureView) == 72);
CHECK(offsetof(RgfxTextureView, pixel_format) == 0x28);
CHECK(offsetof(RgfxTextureView, swizzle) == 0x44);
CHECK(RGFX_CMD_TEXTURE_VIEW == 0x217);
CHECK(RGFX_TEXTURE_VIEW_SUBRANGE == 1);
CHECK(RGFX_TEXTURE_VIEW_SWIZZLE == 2);
CHECK(sizeof(RgfxArgumentLayoutQuery) == 80);
CHECK(offsetof(RgfxArgumentLayoutQuery, reply_offset) == 0x18);
CHECK(offsetof(RgfxArgumentLayoutQuery, source) == 0x30);
CHECK(offsetof(RgfxArgumentLayoutQuery, constant_count) == 0x4c);
CHECK(sizeof(RgfxArgumentDescriptor) == 24);
CHECK(sizeof(RgfxArgumentLayoutReply) == 16);
CHECK(sizeof(RgfxArgumentLayoutRecord) == 24);
CHECK(sizeof(RgfxArgumentMemberRecord) == 48);
CHECK(offsetof(RgfxArgumentMemberRecord, layout) == 0x28);
CHECK(RGFX_CMD_ARGUMENT_LAYOUT == 0x219);
CHECK(RGFX_EVT_SAMPLER_STATE == 0x404);
CHECK(RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION_OPTIONS == 0x104f);
CHECK(sizeof(RgfxOpSetDepthStoreActionOptions) == 8);
CHECK(RGFX_PASS_FLAG_SAMPLE_POSITIONS == 8);
CHECK(sizeof(RgfxRenderPassSamplePositions) == 136);
CHECK(offsetof(RgfxRenderPassSamplePositions, position_bits) == 8);
CHECK(RGFX_PASS_FLAG_VISIBILITY_RESULT == 16);
CHECK(sizeof(RgfxRenderPassVisibility) == 16);
CHECK(offsetof(RgfxRenderPassVisibility, result_type) == 8);
CHECK(sizeof(RgfxSamplerState) == 32);
CHECK(sizeof(RgfxCbScheduled) == 24);
CHECK(offsetof(RgfxCbScheduled, cb_obj_id) == 16);
CHECK(sizeof(RgfxCbSubmitted) == 24);
CHECK(offsetof(RgfxCbSubmitted, cb_obj_id) == 16);
CHECK(RGFX_EVT_CB_SUBMITTED == 0x406);
CHECK(RGFX_FEATURE_CB_SUBMITTED == 4);
CHECK(RGFX_OP_SUBMITTED == 8);
CHECK(RGFX_FEATURE_SURFACE_PAGES == 1);
CHECK(RGFX_CMD_SURFACE_PAGES == 0x2f6);
CHECK(RGFX_CMD_BUFFER_OVER_SURFACE_PAGES == 0x21c);
CHECK(sizeof(RgfxPageRun) == 16);
CHECK(sizeof(RgfxSurfacePages) == 56);
CHECK(offsetof(RgfxSurfacePages, run_count) == 0x14);
CHECK(offsetof(RgfxSurfacePages, runs_offset) == 0x28);
CHECK(offsetof(RgfxSurfacePages, length) == 0x30);
CHECK(RGFX_SURFACE_PAGES_CACHE_OFFSET == sizeof(RgfxSurfacePages));
CHECK(sizeof(RgfxSurfacePagesCache) == 8);
CHECK(RGFX_CMD_SURFACE_DOWNLOAD == 0x2f7);
CHECK(sizeof(RgfxSurfaceDownload) == 24);
CHECK(offsetof(RgfxSurfaceDownload, block_offset) == 16);
CHECK(RGFX_OP_SURFACE_USE == 7);
CHECK(sizeof(RgfxOpSurfaceUse) == 24);
CHECK(offsetof(RgfxOpSurfaceUse, cpu_gen) == 8);
CHECK(offsetof(RgfxOpSurfaceUse, flags) == 16);
CHECK(RGFX_PRESENT_SURFACE_GEN_OFFSET == sizeof(RgfxPresentSurface));
CHECK(sizeof(RgfxPresentSurfaceGen) == 8);
CHECK(sizeof(RgfxBufferOverSurfacePages) == 56);
CHECK(offsetof(RgfxBufferOverSurfacePages, length) == 0x28);
CHECK(offsetof(RgfxBufferOverSurfacePages, options) == 0x30);
CHECK(offsetof(RgfxSamplerState, status) == 16);
CHECK(offsetof(RgfxSamplerState, gpu_resource_id) == 24);
CHECK(RGFX_STATUS_TOO_SMALL == 6);
CHECK(RGFX_ARGUMENT_STRUCT == 11);
CHECK(RGFX_CONTROL_RING_ID == 0);
CHECK(RGFX_CONTROL_VECTOR == 0);
CHECK(RGFX_REG_DRIVER_FEATURES_LO == 0x024);
CHECK(RGFX_REG_DRIVER_FEATURES_HI == 0x028);
CHECK(RGFX_REG_CONSUMED == 0x02c);
CHECK(RGFX_FEATURE_QUIET_SCHEDULED == (1 << 3));
CHECK(RGFX_FEATURE_QUEUE_VECTORS == (1 << 8));
CHECK(offsetof(RgfxRingHeader, producer_waiting) == 0x10);
CHECK(offsetof(RgfxRingHeader, raise_all) == 0xc4);
CHECK(RGFX_QUEUE_CREATE_FLAGS_OFFSET == sizeof(RgfxQueueCreate));
CHECK(sizeof(RgfxQueueCreate) + sizeof(RgfxQueueCreateFlags) == 64);
CHECK(RGFX_FEATURE_UNSHARED_QUEUES == (1 << 13));
CHECK(RGFX_QUEUE_UNSHARED == (1 << 3));
CHECK(RGFX_QUEUE_COUNT == (1 << 4) && RGFX_FEATURE_EXT_QUEUE_COUNT == (1u << 6));
CHECK(offsetof(RgfxQueueCreateFlags, max_command_buffer_count) == 4);
CHECK(RGFX_OP_QUEUE_BARRIER == 0x000a);
CHECK(sizeof(RgfxOpHeader) + sizeof(RgfxOpQueueBarrier) == 24);
CHECK(offsetof(RgfxOpQueueBarrier, before_stages) == 8);
CHECK(RGFX_OP_SCHEDULED_WANTED == 0x000b);
CHECK(RGFX_OP_SURFACE_ORDER == 0x000c);
CHECK(sizeof(RgfxSurfaceOrderWait) == 16);
CHECK(offsetof(RgfxSurfaceOrderWait, seqno) == 8);
CHECK(RGFX_OP_COMMIT_ORDER == 0x000d);
CHECK(RGFX_FEATURE_COMMIT_ORDER == (1 << 18));
CHECK(RGFX_FEATURE_HOST_TIME == (1 << 20));
CHECK(RGFX_REG_HOST_TIME_LO == 0x038);
CHECK(RGFX_REG_HOST_TIME_HI == 0x03c);
CHECK(RGFX_FEATURE_MANAGED_TEXTURE_SLABS == (1 << 21));
CHECK(RGFX_FEATURE_MANAGED_BUFFER_SLABS == (1 << 22));
CHECK(RGFX_CMD_MANAGED_BUFFER_CREATE == 0x22d);
CHECK(sizeof(RgfxManagedBufferCreate) == 56);
CHECK(offsetof(RgfxManagedBufferCreate, gpu_address) == 24);
CHECK(offsetof(RgfxManagedBufferCreate, cpu_buffer_obj_id) == 32);
CHECK(offsetof(RgfxManagedBufferCreate, length) == 40);
CHECK(offsetof(RgfxManagedBufferCreate, options) == 48);
CHECK(RGFX_MANAGED_BUFFER_ZERO_OFFSET == sizeof(RgfxManagedBufferCreate));
CHECK(sizeof(RgfxManagedBufferZero) == 8);
CHECK(RGFX_FEATURE_DISPLAY_COLOR == (1 << 24));
CHECK(RGFX_FEATURE_MESH_PIPELINES == (1 << 25));
CHECK(RGFX_CMD_MESH_RENDER_PIPELINE_CREATE == 0x22e);
CHECK(sizeof(RgfxMeshRenderPipelineCreate) == 512);
CHECK(offsetof(RgfxMeshRenderPipelineCreate, colors) == 192);
CHECK(RGFX_PIPELINE_KIND_MESH == 2);
CHECK(RGFX_PIPELINE_REFLECTION_MESH_OFFSET == sizeof(RgfxPipelineReflection));
CHECK(sizeof(RgfxPipelineReflection) + sizeof(RgfxMeshPipelineReflection) == 104);
CHECK(RGFX_OP_RENDER_SET_OBJECT_BUFFERS == 0x1051);
CHECK(RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT == 0x105e);
CHECK(sizeof(RgfxOpDrawMeshThreadgroups) == 72);
CHECK(sizeof(RgfxOpDrawMeshThreadgroupsIndirect) == 64);
CHECK(RGFX_CMD_DISPLAY_COLOR == 7);
CHECK(sizeof(RgfxDisplayColor) == 40);
CHECK(sizeof(RgfxColorEntry) == 16);
CHECK(offsetof(RgfxPresentSurface, flags) == 0x1c);
CHECK(RGFX_PRESENT_KEEP == (1 << 0));
CHECK(RGFX_FEATURE_SURFACE_ORDER == (1 << 11));
CHECK(RGFX_FEATURE_SUBMIT_ROOM == (1 << 16));
CHECK(RGFX_EVT_SUBMIT_ROOM == 0x408);
CHECK(RGFX_FEATURE_SHARED_EVENT_NAMES == (1 << 26));
CHECK(RGFX_FEATURE_OPENCL_MODE == (1 << 27));
CHECK(RGFX_FEATURE_PRIVATE_RENDER_STATE == (1 << 28));
CHECK(RGFX_RENDER_PIPELINE_PRIVATE_STATE == (1 << 6));
CHECK(sizeof(RgfxRenderPipelinePrivateState) == 24);
CHECK(offsetof(RgfxRenderPipelinePrivateState, sample_coverage) == 8);
CHECK(offsetof(RgfxRenderPipelinePrivateState, logic_operation) == 12);
CHECK(offsetof(RgfxRenderPipelinePrivateState, flags) == 16);
CHECK(sizeof(RgfxRenderPipelineCreate) % 8 == 0);
CHECK(RGFX_CMD_SHARED_EVENT_NAME == 0x22f);
CHECK(RGFX_CMD_SHARED_EVENT_IMPORT == 0x230);
CHECK(RGFX_CMD_SHARED_EVENT_UNNAME == 0x231);
CHECK(RGFX_EVT_SHARED_EVENT_VALUE == 0x409);
CHECK(sizeof(RgfxSharedEventName) == 40);
CHECK(offsetof(RgfxSharedEventName, obj_id) == 16);
CHECK(offsetof(RgfxSharedEventName, name) == 24);
CHECK(offsetof(RgfxSharedEventName, listen_queue_obj_id) == 32);
CHECK(sizeof(RgfxSharedEventImport) == 40);
CHECK(offsetof(RgfxSharedEventImport, name) == 24);
CHECK(offsetof(RgfxSharedEventImport, listen_queue_obj_id) == 32);
CHECK(sizeof(RgfxSharedEventValue) == 32);
CHECK(offsetof(RgfxSharedEventValue, status) == 16);
CHECK(offsetof(RgfxSharedEventValue, value) == 24);
CHECK(sizeof(RgfxSharedEventUnname) == 32);
CHECK(offsetof(RgfxSharedEventUnname, name) == 24);
CHECK(RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA == 0x1000000000ULL);
CHECK(RGFX_CMD_TEXTURE_DID_MODIFY_DATA == 0x232);
CHECK(sizeof(RgfxTextureDidModifyData) == 24);
CHECK(offsetof(RgfxTextureDidModifyData, obj_id) == 16);
CHECK(RGFX_FEATURE_EXT_TEXTURE_CREATOR == (1u << 7));
CHECK(RGFX_TEXTURE_DID_MODIFY_DATA_CAUSE_OFFSET == sizeof(RgfxTextureDidModifyData));
CHECK(sizeof(RgfxTextureDidModifyDataCause) == 8);
CHECK(offsetof(RgfxTextureDidModifyDataCause, creator) == 4);
CHECK(RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA == 1 && RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION == 2);
CHECK(RGFX_TEXTURE_FROM_BUFFER_CREATOR_OFFSET == sizeof(RgfxTextureFromBuffer));
CHECK(sizeof(RgfxTextureFromBufferCreator) == 8);
CHECK(offsetof(RgfxTextureFromBufferCreator, descriptor_storage_mode) == 4);
CHECK(offsetof(RgfxTextureFromBufferCreator, flags) == 6);
CHECK(RGFX_TEXTURE_CREATOR_PUBLIC == 1 && RGFX_TEXTURE_CREATOR_TILED == 2);
CHECK(RGFX_TEXTURE_CREATOR_SURFACE == 3 && RGFX_TEXTURE_CREATOR_IN_HEAP == 1);
CHECK(RGFX_FEATURE_RATE_MAPS == 0x4000000000ULL);
CHECK(RGFX_CMD_RATE_MAP_CREATE == 0x233);
CHECK(RGFX_CMD_RATE_MAP_RESET == 0x234);
CHECK(RGFX_CMD_RATE_MAP_QUERY == 0x235);
CHECK(RGFX_EVT_RATE_MAP_STATE == 0x40a);
CHECK(RGFX_EVT_RATE_MAP_ANSWER == 0x40b);
CHECK(sizeof(RgfxRateMapCreate) == 64);
CHECK(offsetof(RgfxRateMapCreate, obj_id) == 16);
CHECK(offsetof(RgfxRateMapCreate, screen_width) == 24);
CHECK(offsetof(RgfxRateMapCreate, flags) == 48);
CHECK(offsetof(RgfxRateMapCreate, mutability) == 52);
CHECK(offsetof(RgfxRateMapCreate, layer_count) == 56);
CHECK(offsetof(RgfxRateMapCreate, layers_offset) == 60);
CHECK(sizeof(RgfxRateMapLayer) == 16);
CHECK(offsetof(RgfxRateMapLayer, samples_offset) == 8);
CHECK(sizeof(RgfxRateMapState) == 104);
CHECK(offsetof(RgfxRateMapState, status) == 16);
CHECK(offsetof(RgfxRateMapState, screen_width) == 24);
CHECK(offsetof(RgfxRateMapState, granularity_width) == 48);
CHECK(offsetof(RgfxRateMapState, layer_count) == 72);
CHECK(offsetof(RgfxRateMapState, parameter_size) == 88);
CHECK(sizeof(RgfxRateMapQuery) == 56);
CHECK(offsetof(RgfxRateMapQuery, at) == 24);
CHECK(offsetof(RgfxRateMapQuery, buffer_obj_id) == 32);
CHECK(offsetof(RgfxRateMapQuery, query) == 40);
CHECK(offsetof(RgfxRateMapQuery, x_bits) == 44);
CHECK(sizeof(RgfxRateMapAnswer) == 48);
CHECK(offsetof(RgfxRateMapAnswer, values) == 24);
CHECK(RGFX_PASS_FLAG_RATE_MAP == 32);
CHECK(sizeof(RgfxRenderPassRateMap) == 8);
CHECK(RGFX_FEATURE_FUNCTION_POINTERS == 0x8000000000ULL);
CHECK(RGFX_CMD_FUNCTION_HANDLE_CREATE == 0x236);
CHECK(RGFX_CMD_FUNCTION_TABLE_CREATE == 0x237);
CHECK(RGFX_CMD_FUNCTION_TABLE_SET == 0x238);
CHECK(RGFX_EVT_FUNCTION_POINTER_STATE == 0x40c);
CHECK(sizeof(RgfxLinkedFunction) == 48);
CHECK(sizeof(RgfxFunctionHandleCreate) == 80);
CHECK(offsetof(RgfxFunctionHandleCreate, obj_id) == 16);
CHECK(offsetof(RgfxFunctionHandleCreate, pipeline_obj_id) == 24);
CHECK(offsetof(RgfxFunctionHandleCreate, function) == 32);
CHECK(sizeof(RgfxFunctionTableCreate) == 40);
CHECK(offsetof(RgfxFunctionTableCreate, function_count) == 32);
CHECK(sizeof(RgfxFunctionTableSet) == 40);
CHECK(offsetof(RgfxFunctionTableSet, first) == 24);
CHECK(offsetof(RgfxFunctionTableSet, count) == 32);
CHECK(sizeof(RgfxFunctionPointerState) == 48);
CHECK(offsetof(RgfxFunctionPointerState, status) == 16);
CHECK(offsetof(RgfxFunctionPointerState, gpu_resource_id) == 24);
CHECK(offsetof(RgfxFunctionPointerState, allocated_size) == 32);
CHECK(offsetof(RgfxFunctionPointerState, resource_options) == 40);
CHECK(RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLE == 0x201e);
CHECK(RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLES == 0x201f);
CHECK(sizeof(RgfxComputeOpSetVisibleFunctionTable) == 16);
CHECK(sizeof(RgfxComputeOpSetVisibleFunctionTables) == 16);
CHECK(sizeof(RgfxComputeVisibleFunctionTableBinding) == 8);
CHECK(RGFX_FEATURE_DYNAMIC_LIBRARIES == 0x10000000000ULL);
CHECK(RGFX_CMD_DYNAMIC_LIBRARY_CREATE == 0x239);
CHECK(sizeof(RgfxDynamicLibraryCreate) == 32);
CHECK(offsetof(RgfxDynamicLibraryCreate, obj_id) == 16);
CHECK(offsetof(RgfxDynamicLibraryCreate, library_obj_id) == 24);
CHECK(sizeof(RgfxPipelineLibrary) == 16);
CHECK(RGFX_FEATURE_PIPELINE_KEYS == 0x20000000000ULL);
CHECK(RGFX_FEATURE_ICB_SLOTS_IN_PAGES == 0x40000000000ULL);
CHECK(RGFX_CMD_ICB_SLOTS_IN_PAGES == 0x23a);
CHECK(RGFX_FEATURE_DOORBELL_ASKS == 0x80000000000ULL);
CHECK(RGFX_DOORBELL_ASKS == 1);
CHECK(RGFX_FEATURE_GUEST_TIMES == 0x100000000000ULL);
CHECK(RGFX_OP_GUEST_TIMES == 0x000e);
CHECK(sizeof(RgfxOpGuestTimes) == 24);
CHECK(offsetof(RgfxOpGuestTimes, committed_ns) == 8);
CHECK(offsetof(RgfxOpGuestTimes, posted_ns) == 16);
CHECK(RGFX_GUEST_TIMES_POSTED_OFFSET == RGFX_COMMAND_BUFFER_OPS_OFFSET + sizeof(RgfxOpHeader) + 16);
CHECK(RGFX_FEATURE_UPLOADS_WRITTEN == (1ULL << 53));
CHECK(RGFX_OP_UPLOADS_WRITTEN == 0x000f);
CHECK(sizeof(RgfxUploadWritten) == 16);
CHECK(offsetof(RgfxUploadWritten, length) == 8);
CHECK(offsetof(RgfxRingHeader, guest_clock_offset_ns) == 0x18);
CHECK(offsetof(RgfxRingHeader, guest_clock_bound_ns) == 0x20);
CHECK(RGFX_FEATURE_READ_ONLY_PAGES == 0x200000000000ULL);
CHECK(RGFX_SURFACE_PAGES_READ_ONLY == 0x20);
CHECK(RGFX_FEATURE_UNCHANGING_PAGES == 0x80000000ULL);
CHECK((RGFX_FEATURE_UNCHANGING_PAGES & 0xffffffff00000000ULL) == 0);
CHECK(RGFX_SURFACE_PAGES_UNCHANGING == 0x40);
CHECK(RGFX_SURFACE_PAGES_COPY_ON_WRITE == 0x80);
CHECK(sizeof(RgfxIcbSlotRun) == 32);
CHECK(sizeof(RgfxIcbSlotPagesRun) == 48);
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
CHECK(sizeof(RgfxRenderPipelineCreate) == 496);
CHECK(offsetof(RgfxRenderPipelineCreate, tessellation_partition_mode) == 464);
CHECK(offsetof(RgfxRenderPipelineCreate, max_fragment_call_stack_depth) == 492);
CHECK(RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE == (1 << 8));
CHECK(sizeof(RgfxComputePipelineCreate) == 96);
CHECK(offsetof(RgfxLinkedFunction, library_obj_id) == 0);
CHECK(offsetof(RgfxPipelineLibrary, name_offset) == 8);
CHECK(offsetof(RgfxPipelineLibrary, name_len) == 12);
CHECK(offsetof(RgfxComputePipelineCreate, library_count) == 92);
CHECK(RGFX_CMD_BUFFER_OVER_PAGES == 0x21e);
CHECK(RGFX_FEATURE_MANAGED_AT_OFFSET == (1 << 14));
CHECK(RGFX_CMD_BUFFER_MANAGED_AT_OFFSET == 0x22b);
CHECK(sizeof(RgfxBufferManagedAtOffset) == 64);
CHECK(offsetof(RgfxBufferManagedAtOffset, gpu_address) == 24);
CHECK(offsetof(RgfxBufferManagedAtOffset, heap_obj_id) == 32);
CHECK(offsetof(RgfxBufferManagedAtOffset, offset) == 40);
CHECK(offsetof(RgfxBufferManagedAtOffset, length) == 48);
CHECK(offsetof(RgfxBufferManagedAtOffset, options) == 56);
CHECK(RGFX_FEATURE_HEAP_OVER_PAGES == (1 << 15));
CHECK(RGFX_CMD_HEAP_OVER_PAGES == 0x22a);
CHECK(sizeof(RgfxHeapOverPages) == 64);
CHECK(offsetof(RgfxHeapOverPages, gpu_address) == 24);
CHECK(offsetof(RgfxHeapOverPages, block_offset) == 32);
CHECK(offsetof(RgfxHeapOverPages, block_size) == 40);
CHECK(offsetof(RgfxHeapOverPages, size_bytes) == 48);
CHECK(offsetof(RgfxHeapOverPages, options) == 56);
CHECK(offsetof(RgfxHeapOverPages, heap_type) == 60);
CHECK(sizeof(RgfxBufferOverPages) == 72);
CHECK(offsetof(RgfxBufferOverPages, gpu_address) == 24);
CHECK(offsetof(RgfxBufferOverPages, length) == 56);
CHECK(offsetof(RgfxBufferOverPages, options) == 64);
CHECK(RGFX_SURFACE_PAGES_PRIVATE == (1 << 1));
CHECK(RGFX_CMD_COMMAND_BUFFER_PART == 0x302);
CHECK(sizeof(RgfxCommandBufferPart) == 56);
CHECK(offsetof(RgfxCommandBufferPart, part) == 32);
CHECK(offsetof(RgfxCommandBufferPart, flags) == 36);
CHECK(offsetof(RgfxCommandBufferPart, region_offset) == 40);
CHECK(offsetof(RgfxCommandBufferPart, byte_length) == 48);
CHECK(RGFX_CB_PART_LAST == (1 << 0) && RGFX_CB_PART_ABORT == (1 << 1));
CHECK(RGFX_CB_PARTS_MAX_PARTIAL == 64);
CHECK(RGFX_OP_RENDER_RESET_STATE == 0x1050);
CHECK(RGFX_SAMPLER_CREATE_EXT_OFFSET == sizeof(RgfxSamplerCreate));
CHECK(sizeof(RgfxSamplerCreate) + sizeof(RgfxSamplerCreateExt) == 80);
CHECK(offsetof(RgfxSamplerCreateExt, lod_bias_bits) == 4);
CHECK(offsetof(RgfxDeviceInfo, features_lo) == 0x451);
CHECK(offsetof(RgfxDeviceInfo, sampler_reduction_support) == 0x452);
CHECK(offsetof(RgfxDeviceInfo, linear_row_alignment) == 0x454);
int main(void) { return 0; }
"#;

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
