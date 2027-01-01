// RgfxSubmitGate: which object-lifecycle message types the kext accepts on kRgfxAccelMethodSubmit
// (RgfxAcceleratorUserClient::submitMethod), and which of them change state the kext itself tracks
// and so must be routed rather than posted to the device raw.
//
// Submit carries a process's creates and destroys of its own objects onto the control ring. It
// accepts only the types strictly between QUEUE_CREATE and CONTEXT_CLOSE: a queue is made through
// its own selector (kRgfxAccelMethodQueueCreate, which checks its rings), and CONTEXT_CLOSE, the
// block grant/share/release messages and the Shared pool's takes and gives (>= CONTEXT_CLOSE) are
// the kext's, never a process's. So a process cannot drive block tracking through submit.
//
// Of the accepted range, the command queue is the one object the kext tracks (it watches the
// queue's completion ring and lists it per client), so an OBJECT_DESTROY of a queue must stop the
// watch and drop the queue, not just reach the host: posted raw, it would leave the kext scanning
// a completion ring the host has torn down and whose block the process may then free and another
// take. Every other accepted type names an object only the host tracks, and is posted as it is.
// rgfxSubmitRoutesQueueDestroy names the one type to route; if a later increment adds another
// type that touches kext-tracked state, its entry here (and submit_gate_test) is where it is
// caught.
//
// Submit takes no lock across its post (a pipeline create waits for its answer as long as the
// host's compile takes), so a thread in a submit may post its create after another thread's close
// of the client posted
// the context's CONTEXT_CLOSE, which the device answers having dropped every object of the
// context then. rgfxSubmitDestroysBehind says when the submit follows its create with a destroy.
//
// Header-only and free of the kernel's headers, so its native test (tests/submit_gate_test.cpp)
// builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_SUBMIT_GATE_HPP_
#define RGFX_SUBMIT_GATE_HPP_

#include "RgfxUserClientABI.hpp"
#include "reims_graphics_wire.h"

// Whether submitMethod accepts a message of `type`: an object create or destroy, strictly between
// QUEUE_CREATE and CONTEXT_CLOSE, but a shared event's or a shared texture's name, import and
// unname and the console client's clipboard, which are the kext's alone: a name is a token's
// (RgfxSharedTextureNames.hpp), and a process that posted one could open another process's object
// without holding its token. The caller also checks the obj_id lies in the sender's context.
inline bool rgfxSubmitAdmitted(uint32_t type)
{
	switch (type) {
	case RGFX_CMD_SHARED_EVENT_NAME:
	case RGFX_CMD_SHARED_EVENT_IMPORT:
	case RGFX_CMD_SHARED_EVENT_UNNAME:
	case RGFX_CMD_SHARED_TEXTURE_NAME:
	case RGFX_CMD_SHARED_TEXTURE_IMPORT:
	case RGFX_CMD_SHARED_TEXTURE_UNNAME:
	case RGFX_CMD_CLIPBOARD:
		return false;
	default:
		return type > RGFX_CMD_QUEUE_CREATE && type < RGFX_CMD_CONTEXT_CLOSE;
	}
}

// Whether an accepted `type`, when its obj_id is one of the client's command queues, must be
// routed through the queue-destroy path (stop watching the ring, drop the queue, post the
// destroy) rather than posted raw: only OBJECT_DESTROY, the one accepted type that ends a queue.
inline bool rgfxSubmitRoutesQueueDestroy(uint32_t type)
{
	return type == RGFX_CMD_OBJECT_DESTROY;
}

// The size of a message of `type` kRgfxAccelMethodSubmitBatch takes, 0 for a type it does not
// take: an OBJECT_DESTROY; the creates no one waits for that name no block, a BUFFER_CREATE (a
// buffer the device makes, at a GPU address the bundle picked), a BUFFER_AT_OFFSET
// (the buffer a heap places at an offset), a TEXTURE_CREATE, a TEXTURE_VIEW, a
// MANAGED_TEXTURE_CREATE and a MANAGED_BUFFER_CREATE; a BUFFER_DID_MODIFY_RANGE, a write into
// a Managed buffer the host carries out before any command buffer after it; and a
// BUFFER_ESCAPED, the note that a no-copy buffer's identity left with no message, which the host
// carries out before any command buffer after it too. None is waited for
// nor names a block (rgfxRegionSpans), and each is of one size, which its header must name: a
// MANAGED_BUFFER_CREATE's is the create with its zero bytes (RgfxManagedBufferZero at
// RGFX_MANAGED_BUFFER_ZERO_OFFSET), as the bundle sends every one. A
// TEXTURE_FROM_IOSURFACE is not taken: a present of the surface by any process waits for it on
// the host, so it goes on the ring as it is made. The caller also checks each obj_id lies in the
// sender's context, routes a queue's destroy as rgfxSubmitRoutesQueueDestroy says, and follows a
// create with its destroy as rgfxSubmitDestroysBehind says.
inline uint32_t rgfxSubmitBatchSize(uint32_t type)
{
	switch (type) {
	case RGFX_CMD_OBJECT_DESTROY:
		return sizeof(RgfxObjectDestroy);
	case RGFX_CMD_BUFFER_CREATE:
		return sizeof(RgfxBufferCreate);
	case RGFX_CMD_BUFFER_AT_OFFSET:
		return sizeof(RgfxBufferAtOffset);
	case RGFX_CMD_TEXTURE_CREATE:
		return sizeof(RgfxTextureCreate);
	case RGFX_CMD_TEXTURE_VIEW:
		return sizeof(RgfxTextureView);
	case RGFX_CMD_MANAGED_TEXTURE_CREATE:
		return sizeof(RgfxManagedTextureCreate);
	case RGFX_CMD_MANAGED_BUFFER_CREATE:
		return RGFX_MANAGED_BUFFER_ZERO_OFFSET + sizeof(RgfxManagedBufferZero);
	case RGFX_CMD_BUFFER_DID_MODIFY_RANGE:
		return sizeof(RgfxBufferDidModifyRange);
	case RGFX_CMD_BUFFER_ESCAPED:
		return sizeof(RgfxBufferEscaped);
	default:
		return 0;
	}
}

// Whether a block of the process's own may hold a message of `type` too large for the ring
// (RGFX_CMD_MESSAGE_IN_BLOCK): those whose length a process's own counts decide. The device keeps
// the same list (`lies_in_block`, crates/reims-vgpu-graphics/src/device.rs).
inline bool rgfxLiesInBlock(uint32_t type)
{
	switch (type) {
	case RGFX_CMD_RENDER_PIPELINE_CREATE:
	case RGFX_CMD_MESH_RENDER_PIPELINE_CREATE:
	case RGFX_CMD_COMPUTE_PIPELINE_CREATE:
	case RGFX_CMD_ARGUMENT_LAYOUT:
	case RGFX_CMD_FUNCTION_HANDLE_CREATE:
	case RGFX_CMD_RATE_MAP_CREATE:
	case RGFX_CMD_RATE_MAP_RESET:
		return true;
	default:
		return false;
	}
}

// What the `size`-byte `message` of `type` asks of the device: its own type, or, for a
// MESSAGE_IN_BLOCK, the type its reference says the message in the block has, which decides what is
// waited for and made; the device takes no message of another type for it. 0, a type no client may
// submit, for a reference too short, one of a type no block holds, one longer than the device takes,
// one with a reply span whose type has none, and any where the device does not offer
// MESSAGE_IN_BLOCK in FEATURES_EXT (`featuresExt`): a host built before it answers none.
inline uint32_t rgfxSubmitAsks(uint32_t type, const uint8_t *message, uint64_t size,
                               uint32_t featuresExt)
{
	if (type != RGFX_CMD_MESSAGE_IN_BLOCK)
		return type;
	RgfxMessageInBlock m;
	if ((featuresExt & RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK) == 0 || size < sizeof(m))
		return 0;
	__builtin_memcpy(&m, message, sizeof(m));
	const bool replies = m.message_type == RGFX_CMD_ARGUMENT_LAYOUT;
	if (!rgfxLiesInBlock(m.message_type) || m.byte_length > RGFX_MESSAGE_IN_BLOCK_MAX ||
	    (!replies && (m.reply_offset != 0 || m.reply_length != 0)))
		return 0;
	return m.message_type;
}

// The kext's word the Features call answers (`kext`) with kRgfxKextFeatureMessageInBlock where the
// device offers MESSAGE_IN_BLOCK in FEATURES_EXT (`featuresExt`).
inline uint64_t rgfxBlockMessageKextWord(uint64_t kext, uint32_t featuresExt)
{
	return (featuresExt & RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK) != 0
	           ? kext | kRgfxKextFeatureMessageInBlock
	           : kext & ~static_cast<uint64_t>(kRgfxKextFeatureMessageInBlock);
}

// Whether an accepted `type` is a pipeline create: a render, mesh render or compute pipeline's,
// which the device answers with a PIPELINE_REFLECTION, and which alone a client may post shared
// (kRgfxSubmitShared).
inline bool rgfxSubmitIsPipelineCreate(uint32_t type)
{
	return type == RGFX_CMD_RENDER_PIPELINE_CREATE || type == RGFX_CMD_MESH_RENDER_PIPELINE_CREATE ||
	       type == RGFX_CMD_COMPUTE_PIPELINE_CREATE;
}

// The event that answers a message of an accepted `type` a client may post deferred
// (kRgfxSubmitDeferred): a pipeline create's PIPELINE_REFLECTION, and a PIPELINE_AWAIT's COMPLETE;
// 0 for a type no client may post so. A MESSAGE_IN_BLOCK posted so stands for a pipeline create:
// submitMethod asks this of what it stands for first (rgfxSubmitAsks).
inline uint32_t rgfxSubmitDeferredReply(uint32_t type)
{
	return rgfxSubmitIsPipelineCreate(type) || type == RGFX_CMD_MESSAGE_IN_BLOCK
	           ? RGFX_EVT_PIPELINE_REFLECTION
	       : type == RGFX_CMD_PIPELINE_AWAIT ? RGFX_EVT_COMPLETE
	                                         : 0;
}

// Whether a message of an accepted `type` goes deferred or not at all: a PIPELINE_AWAIT, whose
// answer may be a minute away. Waited for, it would hold one of the create waiters the whole guest
// shares (RgfxAnswerWait.hpp), and an app's many would leave other processes' creates none.
inline bool rgfxSubmitOnlyDeferred(uint32_t type)
{
	return type == RGFX_CMD_PIPELINE_AWAIT;
}

// Whether a message of an accepted `type` makes a host object under its obj_id, which an
// OBJECT_DESTROY of that id drops. The destroy, the queries (a heap texture's size, an argument
// layout, a pipeline's await) and the writes into an object already made (a Managed range or region, a texture's
// didModifyData, a shared event's value, an indirect command buffer's commands, a visible
// function table's entries, a buffer's escape note) make none. A
// type the wire does not name makes none: the device refuses it.
inline bool rgfxSubmitMakes(uint32_t type)
{
	switch (type) {
	case RGFX_CMD_HEAP_CREATE:
	case RGFX_CMD_HEAP_OVER_HOST_MEMORY:
	case RGFX_CMD_BUFFER_CREATE:
	case RGFX_CMD_BUFFER_OVER_HOST_MEMORY:
	case RGFX_CMD_BUFFER_AT_OFFSET:
	case RGFX_CMD_HEAP_OVER_POOL:
	case RGFX_CMD_TEXTURE_CREATE:
	case RGFX_CMD_TEXTURE_FROM_BUFFER:
	case RGFX_CMD_TEXTURE_FROM_IOSURFACE:
	case RGFX_CMD_SAMPLER_CREATE:
	case RGFX_CMD_DEPTH_STENCIL_CREATE:
	case RGFX_CMD_LIBRARY_CREATE:
	case RGFX_CMD_RENDER_PIPELINE_CREATE:
	case RGFX_CMD_MESH_RENDER_PIPELINE_CREATE:
	case RGFX_CMD_COMPUTE_PIPELINE_CREATE:
	case RGFX_CMD_EVENT_CREATE:
	case RGFX_CMD_SHARED_EVENT_CREATE:
	case RGFX_CMD_FENCE_CREATE:
	case RGFX_CMD_LIBRARY_FROM_REGION:
	case RGFX_CMD_LIBRARY_LOOKUP:
	case RGFX_CMD_MANAGED_TEXTURE_CREATE:
	case RGFX_CMD_MANAGED_BUFFER_CREATE:
	case RGFX_CMD_TEXTURE_VIEW:
	case RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER:
	case RGFX_CMD_BUFFER_OVER_SURFACE_PAGES:
	case RGFX_CMD_VIDEO_SESSION_CREATE:
	case RGFX_CMD_BUFFER_OVER_PAGES:
	case RGFX_CMD_ICB_CREATE:
	case RGFX_CMD_RATE_MAP_CREATE:
	case RGFX_CMD_FUNCTION_HANDLE_CREATE:
	case RGFX_CMD_FUNCTION_TABLE_CREATE:
	case RGFX_CMD_DYNAMIC_LIBRARY_CREATE:
	case RGFX_CMD_SHARED_TEXTURE_CREATE:
		return true;
	default:
		return false;
	}
}

// Whether a submitted message of `type`, `posted` on the control ring, must be followed by an
// OBJECT_DESTROY of its obj_id, so the device keeps nothing of it: where it makes an object
// (rgfxSubmitMakes) and either the wait for its answer ended without it (`unanswered`: the
// submitting thread was aborted, its process ending, and the client takes the create as failed),
// or the client's context closed between the submit's check and now (`closedSince`): a create
// posted after its context's CONTEXT_CLOSE is one the device's close never dropped. The destroy
// follows the create on the ring, which the device carries out in order, and a context's number
// is given out again only once its client is freed (RgfxContextNumbers.hpp), so no call of the
// client's is in flight and no later context's object has the id: it drops that object alone,
// cancelling a compile still under way; where the create came before the close after all, it
// finds nothing, which is no error.
inline bool rgfxSubmitDestroysBehind(uint32_t type, bool posted, bool unanswered, bool closedSince)
{
	return posted && rgfxSubmitMakes(type) && (unanswered || closedSince);
}

// What a client's kRgfxAccelMethodTakeAnswers call asks for.
enum RgfxTakeAsk : uint32_t {
	// The client's context is closed: kIOReturnNotOpen.
	kRgfxTakeClosed = 0,
	// The answers the kext keeps, with no struct out to take them: kIOReturnBadArgument.
	kRgfxTakeRefused,
	// To wait for any answer (kRgfxTakeAnyAnswer), which takes none and so has no struct out.
	kRgfxTakeWaitsForAny,
	// The answers, after waiting for one.
	kRgfxTakeAnswers,
};

// What the call asks for whose scalar in is `waitFor`, with a struct out where `structOut`. The
// ask for any answer comes before the struct out is looked at: refused there, it would have the
// bundle call each asynchronous create's handler at once, as on a host without PIPELINE_AWAIT.
inline RgfxTakeAsk rgfxTakeAskOf(bool open, uint64_t waitFor, bool structOut)
{
	return !open                             ? kRgfxTakeClosed
	       : waitFor == kRgfxTakeAnyAnswer ? kRgfxTakeWaitsForAny
	       : structOut                       ? kRgfxTakeAnswers
	                                         : kRgfxTakeRefused;
}

// The kext's word the Features call answers (`kext`) with kRgfxKextFeaturePipelineAwait where the
// device offers PIPELINE_AWAIT in FEATURES_EXT (`featuresExt`): on a host built before it, the
// bundle asks nothing and calls an asynchronous create's handler once the create returns.
inline uint64_t rgfxAwaitKextWord(uint64_t kext, uint32_t featuresExt)
{
	return (featuresExt & RGFX_FEATURE_EXT_PIPELINE_AWAIT) != 0
	           ? kext | kRgfxKextFeaturePipelineAwait
	           : kext & ~static_cast<uint64_t>(kRgfxKextFeaturePipelineAwait);
}

// And with kRgfxKextFeatureBarrierResources where the device offers RENDER_BARRIER_RESOURCES: on a
// host built before it, the bundle sends a barrier over resources as one of their kinds' scopes.
inline uint64_t rgfxBarrierKextWord(uint64_t kext, uint32_t featuresExt)
{
	return (featuresExt & RGFX_FEATURE_EXT_RENDER_BARRIER_RESOURCES) != 0
	           ? kext | kRgfxKextFeatureBarrierResources
	           : kext & ~static_cast<uint64_t>(kRgfxKextFeatureBarrierResources);
}

#endif // RGFX_SUBMIT_GATE_HPP_
