// The native test of RgfxSubmitGate.hpp: submitMethod accepts only the object-lifecycle types
// strictly between QUEUE_CREATE and CONTEXT_CLOSE, and of those only OBJECT_DESTROY (a queue's)
// must be routed through the queue-destroy path rather than posted to the device raw.
#include "RgfxSubmitGate.hpp"
#include "check.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#ifndef RGFX_KEXT_SRC
#error "RGFX_KEXT_SRC, the kext's src directory, comes from the Makefile"
#endif

int main()
{
	// The boundaries: QUEUE_CREATE is made through its own selector, CONTEXT_CLOSE and the
	// block messages above it are the kext's; neither end is accepted through submit.
	check(!rgfxSubmitAdmitted(RGFX_CMD_CLIPBOARD), "CLIPBOARD needs the console client");
	check(!rgfxSubmitAdmitted(RGFX_CMD_QUEUE_CREATE), "QUEUE_CREATE is not a submit message");
	check(!rgfxSubmitAdmitted(RGFX_CMD_CONTEXT_CLOSE), "CONTEXT_CLOSE is the kext's");
	check(!rgfxSubmitAdmitted(RGFX_CMD_RESOURCE_ID_SMALL_CHUNK),
	      "RESOURCE_ID_SMALL_CHUNK is the kext's");
	check(!rgfxSubmitAdmitted(RGFX_CMD_BLOCK_RELEASE), "BLOCK_RELEASE is the kext's");
	check(!rgfxSubmitAdmitted(RGFX_CMD_BLOCK_GRANT), "BLOCK_GRANT is the kext's");
	check(!rgfxSubmitAdmitted(RGFX_CMD_GET_DISPLAYS), "a display command is not a submit message");
	check(!rgfxSubmitAdmitted(RGFX_CMD_PRESENT_SURFACE), "PRESENT_SURFACE is not one");
	check(!rgfxSubmitAdmitted(RGFX_CMD_COMMAND_BUFFER), "a command buffer rides a queue's ring");
	// A shared event's name, import and unname are the kext's, built from a port the caller
	// holds: a process that posted one could make an event of another process's without its port.
	check(!rgfxSubmitAdmitted(RGFX_CMD_SHARED_EVENT_NAME), "SHARED_EVENT_NAME is the kext's");
	check(!rgfxSubmitAdmitted(RGFX_CMD_SHARED_EVENT_IMPORT), "SHARED_EVENT_IMPORT is the kext's");
	check(!rgfxSubmitAdmitted(RGFX_CMD_SHARED_EVENT_UNNAME), "SHARED_EVENT_UNNAME is the kext's");
	check(rgfxSubmitAdmitted(RGFX_CMD_SHARED_EVENT_SET_VALUE), "a shared event's set is a process's");
	// So are a shared texture's, built from a token the caller holds; its create is a process's.
	check(!rgfxSubmitAdmitted(RGFX_CMD_SHARED_TEXTURE_NAME), "SHARED_TEXTURE_NAME is the kext's");
	check(!rgfxSubmitAdmitted(RGFX_CMD_SHARED_TEXTURE_IMPORT),
	      "SHARED_TEXTURE_IMPORT is the kext's");
	check(!rgfxSubmitAdmitted(RGFX_CMD_SHARED_TEXTURE_UNNAME),
	      "SHARED_TEXTURE_UNNAME is the kext's");
	check(rgfxSubmitAdmitted(RGFX_CMD_SHARED_TEXTURE_CREATE) &&
	          rgfxSubmitMakes(RGFX_CMD_SHARED_TEXTURE_CREATE),
	      "a shared texture's create is a process's, and makes its texture");

	// The accepted range: every type strictly between QUEUE_CREATE and CONTEXT_CLOSE.
	check(rgfxSubmitAdmitted(RGFX_CMD_OBJECT_DESTROY), "OBJECT_DESTROY is accepted");
	check(rgfxSubmitAdmitted(RGFX_CMD_BUFFER_OVER_HOST_MEMORY), "a buffer over host memory is");
	check(rgfxSubmitAdmitted(RGFX_CMD_RENDER_PIPELINE_CREATE), "a pipeline create is");
	check(rgfxSubmitAdmitted(RGFX_CMD_VIDEO_SESSION_CREATE), "the last accepted type is");

	// Only OBJECT_DESTROY, with a tracked queue's id, routes through the queue-destroy path.
	// Every other accepted type names an object only the host tracks and is posted as it is.
	check(rgfxSubmitRoutesQueueDestroy(RGFX_CMD_OBJECT_DESTROY),
	      "OBJECT_DESTROY of a tracked queue routes");
	for (uint32_t type = RGFX_CMD_QUEUE_CREATE; type <= RGFX_CMD_CONTEXT_CLOSE; type++) {
		if (type == RGFX_CMD_OBJECT_DESTROY)
			continue;
		check(!rgfxSubmitRoutesQueueDestroy(type),
		      "no other type in the range routes as a queue destroy");
	}
	// A type the gate rejects never reaches the routing question, but is not a queue destroy.
	check(!rgfxSubmitRoutesQueueDestroy(RGFX_CMD_QUEUE_CREATE), "QUEUE_CREATE does not route");
	check(!rgfxSubmitRoutesQueueDestroy(RGFX_CMD_BLOCK_RELEASE), "BLOCK_RELEASE does not route");

	// SubmitBatch takes destroys, the creates no one waits for that name no block, a Managed
	// buffer's modified range and a buffer's escape note, each of its one size: messages no one waits for, which name no
	// block (spans_test), so the batch needs neither answers nor pins; a create is followed by
	// its destroy where a close came since the check. A texture over an IOSurface, which a
	// present waits for, and every other type, accepted by Submit or not, go one call at a time.
	struct Taken {
		uint32_t type;
		uint32_t size;
		bool makes;
	};
	const Taken taken[] = {
		{RGFX_CMD_OBJECT_DESTROY, sizeof(RgfxObjectDestroy), false},
		{RGFX_CMD_BUFFER_CREATE, sizeof(RgfxBufferCreate), true},
		{RGFX_CMD_BUFFER_AT_OFFSET, sizeof(RgfxBufferAtOffset), true},
		{RGFX_CMD_TEXTURE_CREATE, sizeof(RgfxTextureCreate), true},
		{RGFX_CMD_TEXTURE_VIEW, sizeof(RgfxTextureView), true},
		{RGFX_CMD_MANAGED_TEXTURE_CREATE, sizeof(RgfxManagedTextureCreate), true},
		{RGFX_CMD_MANAGED_BUFFER_CREATE,
		 sizeof(RgfxManagedBufferCreate) + sizeof(RgfxManagedBufferZero), true},
		{RGFX_CMD_BUFFER_DID_MODIFY_RANGE, sizeof(RgfxBufferDidModifyRange), false},
		{RGFX_CMD_BUFFER_ESCAPED, sizeof(RgfxBufferEscaped), false},
	};
	for (const Taken &t : taken) {
		check(rgfxSubmitBatchSize(t.type) == t.size, "SubmitBatch takes the type, of its size");
		check(rgfxSubmitAdmitted(t.type) && rgfxSubmitMakes(t.type) == t.makes,
		      "a batched message is one Submit takes, making an object where a create");
	}
	check(rgfxSubmitBatchSize(RGFX_CMD_TEXTURE_FROM_IOSURFACE) == 0,
	      "SubmitBatch does not take a texture over an IOSurface");
	for (uint32_t type = 0; type <= RGFX_CMD_CONTEXT_CLOSE + 64; type++) {
		bool listed = false;
		for (const Taken &t : taken)
			listed = listed || t.type == type;
		if (!listed)
			check(rgfxSubmitBatchSize(type) == 0, "SubmitBatch takes no other type");
	}

	// Which accepted types make an object a destroy then drops: every type of the accepted
	// range is decided here, so a new wire type has to be placed.
	const uint32_t makes[] = {
	    RGFX_CMD_HEAP_CREATE, RGFX_CMD_HEAP_OVER_HOST_MEMORY, RGFX_CMD_BUFFER_CREATE,
	    RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CMD_BUFFER_AT_OFFSET, RGFX_CMD_TEXTURE_CREATE,
	    RGFX_CMD_TEXTURE_FROM_BUFFER, RGFX_CMD_TEXTURE_FROM_IOSURFACE, RGFX_CMD_SAMPLER_CREATE,
	    RGFX_CMD_DEPTH_STENCIL_CREATE, RGFX_CMD_LIBRARY_CREATE, RGFX_CMD_RENDER_PIPELINE_CREATE,
	    RGFX_CMD_COMPUTE_PIPELINE_CREATE, RGFX_CMD_EVENT_CREATE, RGFX_CMD_SHARED_EVENT_CREATE,
	    RGFX_CMD_FENCE_CREATE, RGFX_CMD_LIBRARY_FROM_REGION, RGFX_CMD_LIBRARY_LOOKUP,
	    RGFX_CMD_MANAGED_TEXTURE_CREATE, RGFX_CMD_TEXTURE_VIEW, RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER,
	    RGFX_CMD_BUFFER_OVER_SURFACE_PAGES, RGFX_CMD_VIDEO_SESSION_CREATE,
	    RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_ICB_CREATE,
	    RGFX_CMD_MANAGED_BUFFER_CREATE,
	    RGFX_CMD_MESH_RENDER_PIPELINE_CREATE, RGFX_CMD_RATE_MAP_CREATE,
	    RGFX_CMD_FUNCTION_HANDLE_CREATE, RGFX_CMD_FUNCTION_TABLE_CREATE,
	    RGFX_CMD_DYNAMIC_LIBRARY_CREATE, RGFX_CMD_HEAP_OVER_POOL, RGFX_CMD_SHARED_TEXTURE_CREATE,
	};
	const uint32_t makesNone[] = {
	    RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_BUFFER_DID_MODIFY_RANGE, RGFX_CMD_TEXTURE_REPLACE_REGION,
	    RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN, RGFX_CMD_ARGUMENT_LAYOUT,
	    RGFX_CMD_SHARED_EVENT_SET_VALUE, RGFX_CMD_ICB_WRITE, RGFX_CMD_TEXTURE_DID_MODIFY_DATA,
	    RGFX_CMD_RATE_MAP_RESET, RGFX_CMD_RATE_MAP_QUERY, RGFX_CMD_FUNCTION_TABLE_SET,
	    RGFX_CMD_ICB_SLOTS_IN_PAGES, RGFX_CMD_BUFFER_ESCAPED, RGFX_CMD_MANAGED_TEXTURE_PLACE,
	    RGFX_CMD_PIPELINE_AWAIT,
	    RGFX_CMD_MESSAGE_IN_BLOCK, // which submitMethod takes as what it stands for, below
	};
	for (uint32_t t : makes)
		check(rgfxSubmitAdmitted(t) && rgfxSubmitMakes(t), "a create makes an object");
	for (uint32_t t : makesNone)
		check(rgfxSubmitAdmitted(t) && !rgfxSubmitMakes(t),
		      "a destroy, a query or a write into an object makes none");
	for (uint32_t type = RGFX_CMD_QUEUE_CREATE + 1; type < RGFX_CMD_CONTEXT_CLOSE; type++) {
		bool listed = false;
		for (uint32_t t : makes)
			listed |= t == type;
		for (uint32_t t : makesNone)
			listed |= t == type;
		if (type <= RGFX_CMD_BUFFER_OVER_PAGES ||
		    type == RGFX_CMD_MANAGED_BUFFER_CREATE ||
		    type == RGFX_CMD_MESH_RENDER_PIPELINE_CREATE || type == RGFX_CMD_TEXTURE_DID_MODIFY_DATA ||
		    (type >= RGFX_CMD_RATE_MAP_CREATE && type <= RGFX_CMD_HEAP_OVER_POOL))
			check(listed, "every wire type of the accepted range is placed");
		else if (!listed)
			check(!rgfxSubmitMakes(type), "a type the wire does not name makes none");
	}

	// The Shared pool's takes and gives are the kext's (kRgfxAccelMethodPoolTake and PoolGive),
	// and a heap over a pool block a create of the process's own.
	check(!rgfxSubmitAdmitted(RGFX_CMD_POOL_TAKE) && !rgfxSubmitAdmitted(RGFX_CMD_POOL_GIVE),
	      "a pool take and give are the kext's");
	check(rgfxSubmitAdmitted(RGFX_CMD_HEAP_OVER_POOL), "a heap over a pool block is accepted");
	// And so are a Private block's (kRgfxAccelMethodPrivateTake and PrivateGive).
	check(!rgfxSubmitAdmitted(RGFX_CMD_PRIVATE_TAKE) && !rgfxSubmitAdmitted(RGFX_CMD_PRIVATE_GIVE),
	      "a Private take and give are the kext's");

	// The pipeline creates, which the device answers with a PIPELINE_REFLECTION and a client may
	// post deferred or shared: the render, mesh render and compute pipelines', and no other type.
	for (uint32_t type = RGFX_CMD_QUEUE_CREATE + 1; type < RGFX_CMD_CONTEXT_CLOSE; type++)
		check(rgfxSubmitIsPipelineCreate(type) == (type == RGFX_CMD_RENDER_PIPELINE_CREATE ||
		                                           type == RGFX_CMD_MESH_RENDER_PIPELINE_CREATE ||
		                                           type == RGFX_CMD_COMPUTE_PIPELINE_CREATE),
		      "the render, mesh render and compute pipeline creates are the pipeline creates");
	check(rgfxSubmitAdmitted(RGFX_CMD_MESH_RENDER_PIPELINE_CREATE), "a mesh pipeline create is accepted");

	// What goes deferred, and the event that answers it: a pipeline create, or a pipeline's await,
	// which goes no other way, as its answer may be a compile away and a waiter is the guest's.
	for (uint32_t type = RGFX_CMD_QUEUE_CREATE + 1; type < RGFX_CMD_CONTEXT_CLOSE; type++) {
		if (type == RGFX_CMD_MESSAGE_IN_BLOCK)
			continue; // as what it stands for, below
		const uint32_t reply = rgfxSubmitIsPipelineCreate(type) ? RGFX_EVT_PIPELINE_REFLECTION
		                       : type == RGFX_CMD_PIPELINE_AWAIT ? RGFX_EVT_COMPLETE
		                                                         : 0;
		check(rgfxSubmitDeferredReply(type) == reply, "a create's reflection, an await's COMPLETE");
		check(rgfxSubmitOnlyDeferred(type) == (type == RGFX_CMD_PIPELINE_AWAIT),
		      "an await alone is never waited for in the submit");
	}
	// The wait for any answer has no struct out, and reaches the wait without one; the answers'
	// own ask needs one, and a closed context is told from a refusal.
	for (bool structOut : {false, true}) {
		check(rgfxTakeAskOf(true, kRgfxTakeAnyAnswer, structOut) == kRgfxTakeWaitsForAny,
		      "the ask for any answer waits, with a struct out or none");
		for (uint64_t waitFor : {uint64_t{0}, uint64_t{41}, uint64_t{kRgfxTakeAnyAnswer}})
			check(rgfxTakeAskOf(false, waitFor, structOut) == kRgfxTakeClosed,
			      "a closed context's ask is told so");
	}
	check(rgfxTakeAskOf(true, 0, true) == kRgfxTakeAnswers &&
	          rgfxTakeAskOf(true, 41, true) == kRgfxTakeAnswers,
	      "the kept answers go to a struct out");
	check(rgfxTakeAskOf(true, 0, false) == kRgfxTakeRefused &&
	          rgfxTakeAskOf(true, 41, false) == kRgfxTakeRefused,
	      "and to nothing else");
	// The kext's method decides by it alone: a test of the struct out of its own, as the method had
	// before there was an ask for any answer, would refuse that ask.
	{
		std::ifstream in(std::string(RGFX_KEXT_SRC) + "/RgfxAcceleratorUserClientContexts.cpp");
		std::stringstream text;
		text << in.rdbuf();
		const std::string source = text.str();
		const size_t at = source.find("IOReturn RgfxAcceleratorUserClient::takeAnswersMethod(");
		check(at != std::string::npos, "the kext has the method");
		const std::string method = source.substr(at, source.find("\n}\n", at) - at);
		const size_t ask = method.find(
		    "switch (rgfxTakeAskOf(open, a->scalarInput[0], a->structureOutput != nullptr)) {");
		check(ask != std::string::npos, "it asks rgfxTakeAskOf");
		const std::string before = method.substr(0, ask);
		check(before.find("structureOutput") == std::string::npos &&
		          before.find("!open") == std::string::npos,
		      "and looks at neither the struct out nor the context before");
		const size_t any = method.find("case kRgfxTakeWaitsForAny:", ask);
		const size_t next = method.find("case ", any + 1);
		check(any != std::string::npos &&
		          method.substr(any, next - any).find(
		              "return owner->takeDeferred(ctx, kRgfxTakeAnyAnswer,") != std::string::npos,
		      "the ask for any answer reaches the wait");
	}
	// The kext's word: the await only where the device offers it.
	check(rgfxAwaitKextWord(kRgfxKextFeaturePagesBlock, RGFX_FEATURE_EXT_PIPELINE_AWAIT) ==
	          (kRgfxKextFeaturePagesBlock | kRgfxKextFeaturePipelineAwait),
	      "offered: the bit");
	check(rgfxAwaitKextWord(kRgfxKextFeaturePagesBlock | kRgfxKextFeaturePipelineAwait,
	                        ~RGFX_FEATURE_EXT_PIPELINE_AWAIT) == kRgfxKextFeaturePagesBlock,
	      "not offered, as by a host built before it: no bit");
	// And the barrier over resources, a bit past the word's first 31.
	check(rgfxBarrierKextWord(kRgfxKextFeaturePagesBlock,
	                          RGFX_FEATURE_EXT_RENDER_BARRIER_RESOURCES) ==
	          (kRgfxKextFeaturePagesBlock | uint64_t(1) << 31),
	      "offered: the barrier's bit");
	check(rgfxBarrierKextWord(kRgfxKextFeaturePagesBlock | kRgfxKextFeatureBarrierResources,
	                          ~RGFX_FEATURE_EXT_RENDER_BARRIER_RESOURCES) ==
	          kRgfxKextFeaturePagesBlock,
	      "not offered: no barrier's bit");

	// And a message in a block.
	check(rgfxBlockMessageKextWord(kRgfxKextFeaturePagesBlock, RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK) ==
	          (kRgfxKextFeaturePagesBlock | uint64_t(1) << 36),
	      "offered: the bit of a message in a block");
	check(rgfxBlockMessageKextWord(kRgfxKextFeaturePagesBlock | kRgfxKextFeatureMessageInBlock,
	                               ~RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK) == kRgfxKextFeaturePagesBlock,
	      "not offered: no such bit");

	// A MESSAGE_IN_BLOCK is taken as the message it says it stands for, of the types whose length a
	// process decides, and as no message a client may submit where the device does not offer it, it
	// is too short or names a message the device does not take. Any other message is what it is.
	const uint32_t inBlock[] = {
	    RGFX_CMD_RENDER_PIPELINE_CREATE, RGFX_CMD_MESH_RENDER_PIPELINE_CREATE,
	    RGFX_CMD_COMPUTE_PIPELINE_CREATE, RGFX_CMD_ARGUMENT_LAYOUT, RGFX_CMD_FUNCTION_HANDLE_CREATE,
	    RGFX_CMD_RATE_MAP_CREATE, RGFX_CMD_RATE_MAP_RESET,
	};
	auto asks = [](const RgfxMessageInBlock &m, uint64_t size, uint32_t offered) {
		return rgfxSubmitAsks(RGFX_CMD_MESSAGE_IN_BLOCK, reinterpret_cast<const uint8_t *>(&m), size,
		                      offered);
	};
	const uint32_t offered = RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK;
	for (uint32_t type = 0; type <= RGFX_CMD_COMMAND_BUFFER; type++) {
		bool listed = false;
		for (uint32_t t : inBlock)
			listed = listed || t == type;
		RgfxMessageInBlock m = {};
		m.message_type = type;
		m.byte_length = RGFX_MESSAGE_IN_BLOCK_MAX;
		check(rgfxLiesInBlock(type) == listed && asks(m, sizeof(m), offered) == (listed ? type : 0),
		      "a block holds the types whose length a process decides, and no other");
		check(asks(m, sizeof(m), ~offered) == 0 && asks(m, sizeof(m) - 8, offered) == 0,
		      "none where the device offers it not, nor of a reference too short");
		m.byte_length += 8;
		check(asks(m, sizeof(m), offered) == 0, "none longer than the device takes");
		m.byte_length = 64;
		m.reply_length = 8;
		check(asks(m, sizeof(m), offered) == (type == RGFX_CMD_ARGUMENT_LAYOUT ? type : 0),
		      "a reply's span is an argument layout's alone");
		if (type != RGFX_CMD_MESSAGE_IN_BLOCK)
			check(rgfxSubmitAsks(type, reinterpret_cast<const uint8_t *>(&m), sizeof(m), 0) == type,
			      "any other message is what it is");
	}
	check(!rgfxSubmitAdmitted(0), "what a refused reference stands for is no message a client posts");
	check(rgfxSubmitDeferredReply(RGFX_CMD_MESSAGE_IN_BLOCK) == RGFX_EVT_PIPELINE_REFLECTION,
	      "one posted deferred is answered as the pipeline create it stands for");

	// A destroy follows a create only where it was posted and made something, and either its wait
	// ended unanswered (its thread aborted) or its context closed since the submit's check.
	check(rgfxSubmitDestroysBehind(RGFX_CMD_TEXTURE_CREATE, true, false, true),
	      "a span-less create posted across its context's close is destroyed behind");
	check(rgfxSubmitDestroysBehind(RGFX_CMD_RENDER_PIPELINE_CREATE, true, false, true),
	      "a pipeline create across the close too");
	check(rgfxSubmitDestroysBehind(RGFX_CMD_SAMPLER_CREATE, true, true, false),
	      "a create whose thread was aborted before its answer is destroyed behind");
	check(!rgfxSubmitDestroysBehind(RGFX_CMD_TEXTURE_CREATE, true, false, false),
	      "an answered create of an open context is kept");
	check(!rgfxSubmitDestroysBehind(RGFX_CMD_TEXTURE_CREATE, false, false, true),
	      "nothing follows a message never posted");
	check(!rgfxSubmitDestroysBehind(RGFX_CMD_ARGUMENT_LAYOUT, true, true, true),
	      "a query makes nothing, so nothing follows it");
	check(!rgfxSubmitDestroysBehind(RGFX_CMD_OBJECT_DESTROY, true, false, true),
	      "a destroy is not destroyed behind");
	check(!rgfxSubmitDestroysBehind(RGFX_CMD_SHARED_EVENT_SET_VALUE, true, false, true),
	      "nor a write into an object");
	check(!rgfxSubmitDestroysBehind(RGFX_CMD_ICB_WRITE, true, true, true),
	      "nor an indirect command buffer's commands");
	// The abort: a pipeline create's thread aborted while its compile runs (its process ending)
	// posts the destroy behind the create, which cancels the compile, for every type that waits
	// for an answer; a size query makes nothing to destroy.
	const uint32_t answered[] = {RGFX_CMD_RENDER_PIPELINE_CREATE, RGFX_CMD_COMPUTE_PIPELINE_CREATE,
	                             RGFX_CMD_MESH_RENDER_PIPELINE_CREATE, RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_ICB_CREATE, RGFX_CMD_LIBRARY_CREATE,
	                             RGFX_CMD_LIBRARY_LOOKUP, RGFX_CMD_LIBRARY_FROM_REGION};
	for (uint32_t t : answered)
		check(rgfxSubmitDestroysBehind(t, true, true, false),
		      "an answered create whose thread was aborted is destroyed behind");
	check(!rgfxSubmitDestroysBehind(RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN, true, true, false),
	      "a size query whose thread was aborted is not");

	std::printf("submit_gate_test: OK (%d checks)\n", checks);
	return 0;
}
