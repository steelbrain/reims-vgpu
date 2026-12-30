/*
 * RgfxEncoder: turns a guest command buffer's encoder operations into the
 * reims-graphics op-stream wire format and posts the whole command buffer on a
 * queue's submission ring (docs/graphics-kext/design.md, "Stage 3 wire protocol:
 * the Metal-call stream"). It mirrors the host command-buffer decoder it feeds,
 * crates/reims-vgpu/src/graphics/decode/{cmdbuf,render,compute,blit}.rs, byte for
 * byte.
 *
 * The builder opens one `RGFX_CMD_COMMAND_BUFFER` message for a (queue, command
 * buffer) pair, then the guest appends encoder passes and, inside each, the
 * encoder's commands, and finally posts it:
 *   - `beginRenderPass`/`beginComputePass`/`beginBlitPass` and `endEncoder`
 *     write the framing ops (`RGFX_OP_ENCODER_*`);
 *   - `put` writes an op that is one record: an `RgfxOpHeader`, then the record the
 *     caller filled, 8-byte aligned, exactly as the host reads it. The buffer's own
 *     event ops between encoders (`RGFX_OP_SIGNAL_EVENT`, `RGFX_OP_WAIT_EVENT`) go
 *     this way too;
 *   - a method each writes the ops whose record takes floats as bits or a flag, and
 *     the array-tailed ops, which take a count and an element array and write head
 *     then elements;
 *   - `finish` fills `op_bytes` and posts via the ring writer.
 *
 * Every wire write goes through a struct type so the layout stays locked. The
 * render-encoder op bodies (`RgfxOp*`), the compute-encoder op bodies
 * (`RgfxComputeOp*`) and the blit-encoder op bodies (`RgfxBlitOp*`), together with
 * the pass and element records, all come from the committed header
 * (`reims_graphics_wire.h`), generated from the crates/reims-vgpu-graphics/src/ops
 * modules. Ops with the same fields share one record (`RgfxOpSetBufferOffset`). Where
 * a name recurs across the groups with different fields (`UseResources`), its record
 * carries the group's prefix, as a flat C namespace cannot hold both.
 * RgfxWireLayout's static_asserts pin every size against the header.
 *
 * This is our own code: it knows nothing of Apple's Metal SPI. The Metal device
 * shell translates each encoder selector into these plain fields and puts them
 * while the matching encoder is open.
 */

#ifndef RGFX_ENCODER_HPP_
#define RGFX_ENCODER_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "RgfxHeapHome.hpp"
#include "RgfxMemoryShadow.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxRingWriter.hpp"
#include "reims_graphics_wire.h"

/// A block of the device region a command buffer's message lies in, from its queue's pool
/// (RgfxMessageBlocks): its region offset, its CPU address, its size and its kind. A write-back
/// one can be read back, as a message built there a piece at a time is (RgfxEncoder); one that is
/// not is write-combined where the kext maps parts so, and is only written.
struct RgfxMessageBlock {
	uint64_t offset;
	volatile uint8_t *ptr;
	uint64_t size;
	bool writeBack;
};

/// Copies the `n` bytes of a message at `from` to `at` bytes into `block`: into a write-back one, on
/// x86-64, with streaming stores (SSE2), which write whole lines without first fetching them, as the
/// host's CPU read these last; into any other with a plain copy. Whether they were streaming stores,
/// for tests.
bool rgfxCopyToBlock(const RgfxMessageBlock &block, uint64_t at, const uint8_t *from, size_t n);

/// Where a command buffer's message goes once it is too large for its queue's ring: blocks of
/// the device region, which the host reads it from (COMMAND_BUFFER_IN_REGION). In the bundle,
/// the queue's RgfxBodyPool (RgfxUploads.h). Locked: any thread's encoder takes and gives back.
class RgfxMessageBlocks {
public:
	/// A block of at least `size` bytes, write-back or not; false where the region has no room.
	virtual bool take(uint64_t size, bool writeBack, RgfxMessageBlock *block) = 0;
	/// Takes back a block no message posted is in, or whose command buffer is done.
	virtual void giveBack(const RgfxMessageBlock &block) = 0;

protected:
	~RgfxMessageBlocks() = default;
};

/// The buffers a queue's last command buffers were built in, at most kKept of them, for its next
/// ones: a buffer is in the CPU's caches still, and as large as the largest message built in it, so
/// the next one is not copied as it grows. In the bundle, one a queue (RgfxCommandQueue). Locked:
/// command buffers are made and posted on any thread.
class RgfxMessageStores {
public:
	/// GL's renderer builds two at a time, a frame's and its uploads'.
	static constexpr size_t kKept = 2;

	RgfxMessageStores() = default;
	~RgfxMessageStores();
	RgfxMessageStores(const RgfxMessageStores &) = delete;
	RgfxMessageStores &operator=(const RgfxMessageStores &) = delete;

	/// The buffer given back last (malloc's, now the caller's), of at least `least` bytes, its size
	/// in `*size`; null where none is.
	uint8_t *take(size_t least, size_t *size);
	/// Takes `store`, a malloc'd buffer of `size` bytes: with kKept held already, the smallest is
	/// freed.
	void giveBack(uint8_t *store, size_t size);

private:
	struct Store {
		uint8_t *bytes;
		size_t size;
	};
	std::mutex m_lock;
	Store m_held[kKept]; // the first m_count, the one given back last at the end
	size_t m_count = 0;
};

/// A queue's command buffers whose first ops go to the host before they are committed
/// (RgfxPieces.hpp).
class RgfxPieces;

/// The kinds of render state an encoder sets that Metal gives a defined default at each
/// encoder's start (MTLRenderCommandEncoder.h; for the two SPI setters, what an encoder draws
/// before any call), each with the op that sets it: what a parallel pass sets back between its
/// sub-encoders (RgfxEncoder::appendSegment). Bindings are not among them: a function that reads
/// an index nothing was bound at is outside Metal's contract.
enum : uint32_t {
	kRgfxRenderStateCullMode = 1u << 0,          // None
	kRgfxRenderStateFrontFacing = 1u << 1,       // Clockwise
	kRgfxRenderStateFillMode = 1u << 2,          // Fill
	kRgfxRenderStateDepthClipMode = 1u << 3,     // Clip
	kRgfxRenderStateDepthBias = 1u << 4,         // 0, 0, 0
	kRgfxRenderStateBlendColor = 1u << 5,        // 0, 0, 0, 0
	kRgfxRenderStateStencilReference = 1u << 6,  // 0, 0
	kRgfxRenderStateViewport = 1u << 7,          // the target's size, depth 0 to 1
	kRgfxRenderStateScissor = 1u << 8,           // the target's size
	kRgfxRenderStateDepthStencil = 1u << 9,      // nil: the default depth-stencil state
	kRgfxRenderStateVisibility = 1u << 10,       // Disabled, offset 0
	kRgfxRenderStateTessellationScale = 1u << 11, // 1.0
	kRgfxRenderStatePrimitiveRestart = 1u << 12,  // strips restart at their index type's all-ones index
	kRgfxRenderStateProvokingVertex = 1u << 13    // mode 0: the first vertex
};

/// The index of a setPrimitiveRestartEnabled:index: op that sets an encoder's indexed strips back
/// to restarting at their index type's all-ones index, as before any call: a 16-bit strip
/// restarts at the lesser of the index and 0xffff, a 32-bit one at the index (measured on an
/// Intel UHD 630, macOS 26.7.1, and the host's runtime's on an M4).
constexpr uint64_t kRgfxRestartAtAllOnes = 0xffffffffu;
/// The index of one, not enabled, after which the draws restart at no index: what a restart that
/// is off means in a pass in OpenGL's mode (RGFX_PASS_FLAG_OPENGL_MODE), and sent in one alone.
constexpr uint64_t kRgfxRestartNever = 0;

/// The size of a render pass's target, which Metal's default viewport and scissor rectangle
/// cover: what a parallel pass's sub-encoder starts from (RgfxEncoder::appendSegment).
struct RgfxRenderTargetSize {
	uint64_t width;
	uint64_t height;
};

/// Builds one `RGFX_CMD_COMMAND_BUFFER` message — its header, then a stream of
/// encoder ops — and posts it on a queue's submission ring. One encoder is open
/// at a time, between a `begin*` and `endEncoder`; the op methods are called while
/// the matching encoder is open, as the host's walk expects (`decode::cmdbuf`).
///
/// The message is built in a buffer of the builder's own and posted from there on its queue's
/// ring where it fits. A larger one goes to a block of the queue's region pool (setMessageBlocks),
/// where the ring names it: up to kPiecesFrom bytes at the commit, in one copy. As a message grows
/// past that, what there is of it is copied there at once, and the rest is still built in the
/// builder's own buffer, a piece of kPiece bytes that stays in the CPU's nearest cache: a full
/// piece is copied to its place in the block in one run, and the commit copies the last piece alone.
/// No op is changed once it is made, but for the id of a buffer drawn from its copy, which the
/// commit writes over the buffer's own (renameAt): the header and the ops a commit puts first lie
/// at the message's start, in the block's room for them. No op is built in the block itself: the
/// host read the block's lines last, and an op written there cost 2 to 8 ns more than in the builder's
/// buffer (encode_probe, 10,000 calls a buffer, a 26.7.2 guest of a Ryzen host). A block pieces go
/// to is write-back memory, as the message is read back out of one it outgrows (roomInBlock); one a
/// whole message is copied to at the commit is write-combined where the kext maps parts so. Each op
/// takes its whole length at once (a pointer bump) and is stored with fixed-size copies. Room
/// before the header takes the SURFACE_USE ops a commit puts first (prependSurfaceUses), so they
/// move nothing.
///
/// A segment (SegmentOf) is a stream of ops alone, with no header: a parallel render pass's
/// sub-encoder writes one of its own, on its own thread, and the pass joins them into its
/// command buffer's stream in the order they were made (appendSegment).
///
/// Thread safety: none; one thread writes a builder at a time, as Metal's command buffer and
/// encoders are used. A segment is its own builder.
class RgfxEncoder {
public:
	/// A builder that will post to `ring` (a queue's submission ring) a command
	/// buffer `cb_obj_id` on the queue `queue_obj_id`. `ring` outlives the builder.
	/// The message has room for `reserve` bytes before it grows: its queue's guess
	/// (RgfxCommandQueue's rgfxMessageReserve), so its ops are not copied as it grows. Where
	/// `stores` holds a buffer with that room the message is built in it, and once it is posted the
	/// buffer goes back there. The bytes posted are the same either way.
	RgfxEncoder(RgfxRingWriter &ring, RgfxObjId queue_obj_id, RgfxObjId cb_obj_id,
	            size_t reserve = 0, std::shared_ptr<RgfxMessageStores> stores = nullptr);

	/// What a segment is made of: the builder whose command buffer it is part of.
	struct SegmentOf {
		const RgfxEncoder &parent;
	};
	/// A segment of `of.parent`'s command buffer: an op stream with no header, which keeps what
	/// it names where the parent does (setKeeper, keepStamp), and is joined into the parent by
	/// appendSegment.
	explicit RgfxEncoder(SegmentOf of);

	~RgfxEncoder();
	RgfxEncoder(const RgfxEncoder &) = delete;
	RgfxEncoder &operator=(const RgfxEncoder &) = delete;

	/// Where a message too large for the ring goes: a block of `blocks`, taken at the commit, or a
	/// write-back one from the op on that takes the message past kPiecesFrom. `hint` is the queue's guess of the
	/// message's size: as the message outgrows the ring the builder's own buffer grows to it at
	/// once, up to kPiecesFrom, and a block taken past that holds as much, so a large message is not
	/// moved at each doubling. The builder's own buffer starts no larger than the ring's half
	/// whatever the guess, so a message that fits the ring rides it. Where `blocks` has none to
	/// give past kPiecesFrom, the message is built on in the builder's own buffer, and copied into
	/// one at the commit.
	void setMessageBlocks(std::shared_ptr<RgfxMessageBlocks> blocks, uint64_t hint)
	{
		m_blocks = std::move(blocks);
		m_sizeHint = hint;
	}

	/// Where the kext took COMMAND_BUFFER_PIECES: the queue's `pieces` (borrowed; null for none, the
	/// default), through which every
	/// RgfxPieces::kPieceOps bytes of the op stream go to the host as they are made, at the op that
	/// would go past them. The message then holds the ops after them, behind a PIECES_BEFORE that
	/// counts theirs. From the first ops a piece does not take (rgfxPieceTakes), a parallel pass's
	/// segment, a piece that did not go, or the first op put first at the commit, no more go. A
	/// buffer of fewer ops sends none. One whose builder goes with pieces sent and no message
	/// posted is told abandoned. Set once, before the first op.
	void setPieces(RgfxPieces *pieces);
	/// The bytes of ops sent in pieces.
	uint64_t piecedBytes() const { return m_pieced; }
	/// Moves the blocks the buffer's pieces lie in to `blocks`, and with them those the queue's
	/// abandoned buffers left (RgfxPieces::takeLeft): the caller's before the message is posted,
	/// given back to the pool as the buffer completes, or left (leavePieceBlocks) where it never
	/// went on its ring.
	void takePieceBlocks(std::vector<RgfxMessageBlock> &blocks);
	/// Leaves `blocks` to the queue, as the host may still have to read them (RgfxPieces::leave).
	void leavePieceBlocks(std::vector<RgfxMessageBlock> &blocks);

	// --- framing --------------------------------------------------------------

	/// Opens a render encoder for `desc` and its `color_count`
	/// [`RgfxRenderPassColorAttachment`] records, then the pass's sample positions where
	/// `positions` is not null, then its visibility result buffer where `visibility` is not null,
	/// then its rasterization rate map where `rate_map` is not null. `desc.color_count` is set
	/// from `color_count`, `RGFX_PASS_FLAG_SAMPLE_POSITIONS` from `positions`,
	/// `RGFX_PASS_FLAG_VISIBILITY_RESULT` from `visibility` and `RGFX_PASS_FLAG_RATE_MAP` from
	/// `rate_map`, so each always agrees with what follows.
	void beginRenderPass(RgfxRenderPassDesc desc, const RgfxRenderPassColorAttachment *colors,
	                     uint32_t color_count,
	                     const RgfxRenderPassSamplePositions *positions = nullptr,
	                     const RgfxRenderPassVisibility *visibility = nullptr,
	                     const RgfxRenderPassRateMap *rate_map = nullptr);
	/// Opens a compute encoder for Metal's default pass (empty body).
	void beginComputePass();
	/// Opens a compute encoder whose pass sets `MTLDispatchType` `dispatch_type`.
	void beginComputePass(uint32_t dispatch_type);
	/// Opens a blit encoder (no body).
	void beginBlitPass();
	/// Opens a video encoder on the video session `session` (RGFX_OP_ENCODER_BEGIN_VIDEO), the
	/// command buffer's only encoder.
	void beginVideoPass(RgfxObjId session);
	/// Ends the open encoder (`endEncoding`).
	void endEncoder();
	/// Whether an encoder is open on the stream: a begin op written and its end not yet. The
	/// command buffer's event calls end the process then, as Metal's do.
	bool encoderOpen() const { return m_encoderOpen; }
	/// The begin op of the open encoder (RGFX_OP_ENCODER_BEGIN_*), 0 where none is open.
	uint32_t openEncoderOp() const { return m_encoderOpen ? m_encoderOp : 0; }

	// --- video ops (RGFX_OP_VIDEO_*, group 4) ----------------------------------

	/// Decodes an H.264 access unit (RGFX_OP_VIDEO_DECODE_H264): `body` then the `size` bytes of
	/// SPS and PPS NAL units at `parameterSets` (none where `size` is 0), padded to whole words.
	void videoDecodeH264(const RgfxVideoOpDecode &body, const uint8_t *parameterSets,
	                     uint32_t size);
	/// Decodes an HEVC access unit (RGFX_OP_VIDEO_DECODE_H265), as videoDecodeH264 does: `body`
	/// then the `size` bytes of parameter sets at `parameterSets`, padded to whole words.
	void videoDecodeH265(const RgfxVideoOpDecode &body, const uint8_t *parameterSets,
	                     uint32_t size);
	/// Encodes a frame (RGFX_OP_VIDEO_ENCODE_H264 or RGFX_OP_VIDEO_ENCODE_H265, `tag`): `body`,
	/// then the session's settings at `settings` where they changed since its last encode (null
	/// for none); the op's settings_size says which.
	void videoEncode(uint16_t tag, const RgfxVideoOpEncode &body,
	                 const RgfxVideoEncodeSettings *settings);

	// --- render ops (RGFX_OP_RENDER_*, group 1) --------------------------------

	void renderSetViewport(double origin_x, double origin_y, double width, double height,
	                       double znear, double zfar);
	void renderSetLineWidth(float line_width);
	void renderSetTessellationFactorScale(float scale);
	void renderSetBlendColor(float red, float green, float blue, float alpha);
	void renderSetDepthBias(float depth_bias, float slope_scale, float clamp);
	void renderSetPrimitiveRestartEnabled(uint64_t index, bool enabled);
	/// The mesh draws: each size is width, height and depth.
	void renderDrawMeshThreadgroups(const uint64_t threadgroups_per_grid[3],
	                                const uint64_t threads_per_object_threadgroup[3],
	                                const uint64_t threads_per_mesh_threadgroup[3]);
	void renderDrawMeshThreads(const uint64_t threads_per_grid[3],
	                           const uint64_t threads_per_object_threadgroup[3],
	                           const uint64_t threads_per_mesh_threadgroup[3]);
	void renderDrawMeshThreadgroupsIndirect(RgfxObjId indirect_buffer,
	                                        uint64_t indirect_buffer_offset,
	                                        const uint64_t threads_per_object_threadgroup[3],
	                                        const uint64_t threads_per_mesh_threadgroup[3]);
	void renderSetScissorRects(const RgfxOpScissorRect *rects, uint32_t count);
	void renderSetViewports(const RgfxOpViewport *viewports, uint32_t count);
	void renderSetVertexAmplificationCount(const RgfxViewMapping *mappings, uint32_t count);
	void renderUseHeaps(const RgfxHeapBinding *heaps, uint32_t count);
	void renderUseHeapsStages(const RgfxHeapBinding *heaps, uint32_t count, uint64_t stages);
	void renderUseResources(const RgfxResourceBinding *resources, uint32_t count, uint64_t usage);
	void renderUseResourcesStages(const RgfxResourceBinding *resources, uint32_t count,
	                              uint64_t usage, uint64_t stages);
	/// `resources` in a barrier between the stages `after` and `before`, where the kext's word
	/// says the host takes one (setBarrierResources).
	void renderMemoryBarrierResources(const RgfxResourceBinding *resources, uint32_t count,
	                                  uint64_t after, uint64_t before);

	// --- a stage's bindings ----------------------------------------------------

	/// The array op of a stage's bindings of one kind, `count` of them from index `location`: `op`
	/// is the stage's op for the kind, RGFX_OP_RENDER_SET_VERTEX_BUFFERS or
	/// RGFX_OP_COMPUTE_SET_TEXTURES and the like, whose records `bindings` are.
	void setBindings(uint16_t op, uint64_t location,
	                 const RgfxBufferBinding *bindings, uint32_t count);
	void setBindings(uint16_t op, uint64_t location,
	                 const RgfxBufferStrideBinding *bindings, uint32_t count);
	void setBindings(uint16_t op, uint64_t location,
	                 const RgfxTextureBinding *bindings, uint32_t count);
	void setBindings(uint16_t op, uint64_t location,
	                 const RgfxSamplerBinding *bindings, uint32_t count);
	void setBindings(uint16_t op, uint64_t location,
	                 const RgfxSamplerLodBinding *bindings, uint32_t count);
	void setBindings(uint16_t op, uint64_t location,
	                 const RgfxComputeVisibleFunctionTableBinding *bindings, uint32_t count);

	// --- compute ops (RGFX_OP_COMPUTE_*, group 2) ------------------------------

	void computeUseResources(const RgfxComputeResourceRef *resources, uint32_t count,
	                         uint64_t usage);
	void computeUseHeaps(const RgfxHeapBinding *heaps, uint32_t count);
	void computeMemoryBarrierResources(const RgfxComputeResourceRef *resources,
	                                   uint32_t count);

	// --- finish ---------------------------------------------------------------

	/// Sets `op_bytes` and posts the command buffer, waiting for room
	/// (RgfxRingWriter::post, `whileWaiting` called as it waits): on the ring where the message
	/// fits it (fitsRing()), else as a COMMAND_BUFFER_IN_REGION naming a block taken now from
	/// setMessageBlocks's pool, into which it is copied, the message from the block's start. The
	/// block must stay the process's until the buffer completes: it goes to `*held` (when not
	/// null) before the message is posted, whether or not the post succeeds, and its holder
	/// gives it back to the pool then; else the builder holds it until it goes. Returns whether the message was posted: false for one no block could be had for,
	/// or too long for a header's `size`. On success `*out_seqno` (when not null) holds the
	/// stamped seqno, which the completion carries. `beforePublish` gets the seqno before the
	/// host can see the buffer (RgfxRingWriter::tryPost), so its completion is expected first.
	/// `via` (when not null) hands the publish to the control ring's held messages
	/// (RgfxRingWriter::tryPost): false, with `via->refused`, where a held message the buffer may
	/// name was refused.
	bool finish(uint64_t *out_seqno = nullptr, const std::function<void()> &whileWaiting = {},
	            const std::function<void(uint64_t)> &beforePublish = {},
	            RgfxMessageBlock *held = nullptr, RgfxPublishVia *via = nullptr);

	/// Where finish() posted nothing, for want of a block or of what the buffer may name: drops
	/// every op but the buffer's event waits and signals and its asks for its records, in their
	/// order, for finish() to post in its place. False, with nothing left worth a post, where it
	/// signals no event.
	bool leaveEvents();

	/// Whether the finished message goes on the ring (RgfxRingWriter::fits), not in a block.
	bool fitsRing() const;

	/// Whether the op stream's last op is the buffer's ask for its submission (appendSubmitted),
	/// which the host answers at the doorbell where it need wait for nothing. For a message that
	/// fits the ring (fitsRing), whose ops all lie in the builder's own buffer.
	bool endsInAsk() const
	{
		RgfxOpHeader last = {};
		if (static_cast<size_t>(m_cur - m_ops) < sizeof(last))
			return false;
		std::memcpy(&last, m_cur - sizeof(last), sizeof(last));
		return last.tag == RGFX_OP_SUBMITTED && last.len == sizeof(last);
	}

	/// The finished message's length: the header, the op stream and the surface uses before it,
	/// and the guest's times and the count of its pieces' ops finish() puts first (stampGuestTimes,
	/// setPieces). The pieces' ops are not in it.
	uint64_t messageSize() const
	{
		return RGFX_COMMAND_BUFFER_OPS_OFFSET + opBytes() + (m_timesPending ? kGuestTimesBytes : 0) +
		       (m_pieced != 0 && !m_piecesTold ? kPiecesBeforeBytes : 0);
	}

	/// The bytes the message holds before it grows, or before it goes to a larger block.
	size_t capacity() const
	{
		if (m_inBlock)
			return static_cast<size_t>(m_block.size - m_blockOps) + RGFX_COMMAND_BUFFER_OPS_OFFSET +
			       m_prefix;
		return static_cast<size_t>(m_end - m_ops) + RGFX_COMMAND_BUFFER_OPS_OFFSET + m_prefix;
	}

	/// Whether the message goes to a block of the region pool, which the builder holds: from the
	/// op that took it past kPiecesFrom, or the commit, until finish hands the block to its holder,
	/// or for good where it is given none.
	bool inBlock() const { return m_inBlock; }

	/// The op-stream bytes the message holds so far (its size less the header).
	uint64_t opBytes() const { return m_sent + static_cast<uint64_t>(m_cur - m_ops) + m_prefix; }

	/// Where the op stream starts, the surface uses put first, then the ops: opBytes() of it lie
	/// there, but for a message in a block (inBlock), whose last piece joins it at finish. For
	/// tests and diagnostics.
	const uint8_t *ops() const
	{
		return (m_inBlock ? const_cast<const uint8_t *>(m_block.ptr) + m_blockOps : m_ops) - m_prefix;
	}

	// --- IOSurface copies this command buffer writes -------------------------

	/// Records that the command buffer writes the IOSurface copy `shadow` (opaque
	/// here: the Metal shell's RgfxSurfaceShadow), which its completion writes back
	/// to the surface's pages. Held until taken.
	void noteSurfaceWrite(std::shared_ptr<void> shadow)
	{
		if (m_surfaceWrites.empty() || m_surfaceWrites.back() != shadow)
			m_surfaceWrites.push_back(std::move(shadow));
	}
	/// The copies recorded so far, which the caller now holds.
	std::vector<std::shared_ptr<void>> takeSurfaceWrites() { return std::move(m_surfaceWrites); }
	/// Records that the command buffer uses the IOSurface view `shadow`, whose block is cached
	/// on the host (opaque here: the Metal shell's RgfxSurfaceShadow), once for a run of the
	/// same view. Held until taken.
	void noteSurfaceUse(std::shared_ptr<void> shadow)
	{
		if (m_surfaceUses.empty() || m_surfaceUses.back() != shadow)
			m_surfaceUses.push_back(std::move(shadow));
	}
	/// The uses recorded so far, which the caller now holds.
	std::vector<std::shared_ptr<void>> takeSurfaceUses() { return std::move(m_surfaceUses); }
	/// Records that the command buffer runs a pipeline the host is not known to have compiled:
	/// `compiled`, false as yet, or null where the caller cannot tell which it runs (an indirect
	/// command buffer's), once for a run of the same one. Held until taken.
	void noteCompile(const std::shared_ptr<std::atomic<bool>> &compiled)
	{
		if (m_compiles.empty() || m_compiles.back() != compiled)
			m_compiles.push_back(compiled);
	}
	/// The compiles recorded so far, which the caller now holds.
	std::vector<std::shared_ptr<std::atomic<bool>>> takeCompiles() { return std::move(m_compiles); }
	/// Records that a draw or dispatch of the command buffer may write a texture through an
	/// argument buffer: its function's arguments are unknown, or one of its argument buffers
	/// writes textures (RgfxSurfaceBindings::noteWrites). A texture a residency set holds is
	/// reached so with no use named (the Metal shell's rgfxNoteResidentSurfaces).
	void noteIndirectTextureWrites() { m_indirectTextureWrites = true; }
	/// Whether a draw or dispatch so far may write a texture through an argument buffer
	/// (noteIndirectTextureWrites).
	bool indirectTextureWrites() const { return m_indirectTextureWrites; }
	/// Records that the command buffer uses the IOSurface view `shadow`, a copy of the surface's
	/// pages, which its commit syncs from them where a CPU wrote them since (the Metal shell's
	/// RgfxSurfaceShadow, opaque here; its caller notes each once a command buffer, by
	/// keepStamp). Held until taken.
	void noteSurfaceSync(std::shared_ptr<void> shadow) { m_surfaceSyncs.push_back(std::move(shadow)); }
	/// The copies recorded so far, which the caller now holds.
	std::vector<std::shared_ptr<void>> takeSurfaceSyncs() { return std::move(m_surfaceSyncs); }
	/// Appends the op `tag` with its record `body`, whose fields the caller names.
	template <typename Body>
	__attribute__((always_inline)) void put(uint16_t tag, const Body &body)
	{
		m_renderStateSet |= renderStateOf(tag);
		appendOp(tag, &body, sizeof(body));
	}
	/// Asks the host for the buffer's submission (`RGFX_OP_SUBMITTED`, where the device has
	/// RGFX_FEATURE_CB_SUBMITTED): it posts RGFX_EVT_CB_SUBMITTED ahead of the buffer's other
	/// records.
	void appendSubmitted() { appendOp(RGFX_OP_SUBMITTED); }
	/// Asks the host to raise the buffer's CB_SCHEDULED on its quiet queue
	/// (`RGFX_OP_SCHEDULED_WANTED`, RgfxCommandQueue's quiet).
	void appendScheduledWanted() { appendOp(RGFX_OP_SCHEDULED_WANTED); }
	/// Puts the `count` `RGFX_OP_SURFACE_USE` ops of bodies `uses` at the op stream's start,
	/// before its first encoder, where the host reads them before the buffer's work.
	void prependSurfaceUses(const RgfxOpSurfaceUse *uses, size_t count);
	/// Puts one RGFX_OP_SURFACE_ORDER naming `waits` (`count` of them, none among them) before
	/// the op stream's first op, as prependSurfaceUses does.
	void prependSurfaceOrder(const RgfxSurfaceOrderWait *waits, size_t count);
	/// Puts one RGFX_OP_COMMIT_ORDER naming `waits` (`count` of them) before the op stream's first
	/// op, as prependSurfaceOrder does; nothing where `count` is 0.
	void prependCommitOrder(const RgfxSurfaceOrderWait *waits, size_t count);
	/// Puts one RGFX_OP_UPLOADS_WRITTEN of the `count` records `written` (the bytes the buffer's
	/// encoders wrote in each Managed upload chunk, RgfxUploadArena::tellWritten) before the op
	/// stream's first op, as prependCommitOrder does; nothing where `count` is 0.
	void prependUploadsWritten(const RgfxUploadWritten *written, size_t count);
	/// Puts a compute pass that declares the `count` resources `named` with `usage`, and does nothing
	/// else, before the op stream's first op, as prependCommitOrder does; nothing where `count` is 0.
	/// The host carries out a long buffer in parts, each on the GPU before the next is recorded, so
	/// what all of them need is in the first.
	void prependPassNaming(const RgfxComputeResourceRef *named, size_t count, uint64_t usage);
	/// No op from here goes to the host before the message (setPieces).
	void sendNoMorePieces() { endPieces(); }
	/// Where the device's word holds RGFX_FEATURE_GUEST_TIMES: the finished stream starts with
	/// RGFX_OP_GUEST_TIMES (the last op put first, by finish), the buffer made at `beganNs`, the
	/// guest's clock (rgfxGuestClockNs), committed as noteCommitted says, and posted as its message
	/// goes on the ring (RgfxRingWriter::tryPost's `stampAt`; for a message in a block, written
	/// into the block under the ring's lock). Set as the buffer is made.
	void stampGuestTimes(uint64_t beganNs)
	{
		m_timesPending = true;
		m_times.began_ns = beganNs;
	}
	/// Whether the buffer's stream will start with the guest's times (stampGuestTimes).
	bool stampsGuestTimes() const { return m_timesPending; }
	/// Whether a render encoder's barrier over resources names them (renderMemoryBarrierResources),
	/// where the kext's word holds kRgfxKextFeatureBarrierResources; else it is one of scopes. Set
	/// as the buffer is made, and a segment's is its parent's.
	void setBarrierResources(bool names) { m_barrierResources = names; }
	bool barrierResources() const { return m_barrierResources; }
	/// The commit was entered at `committedNs`, the guest's clock.
	void noteCommitted(uint64_t committedNs) { m_times.committed_ns = committedNs; }
	/// Where the command buffer keeps the objects its encoders name, as Metal's command buffer
	/// with retained references keeps what it encodes: `keep(context, object, resource)` for
	/// each one (once for a run of the same object), from the encode until the buffer completes
	/// or goes. A parallel pass's segments keep there too, each on its own thread, so `keep` is
	/// locked. None set: nothing is kept.
	void setKeeper(void (*keep)(void *context, const void *object, bool resource), void *context)
	{
		m_keep = keep;
		m_keepContext = context;
	}
	/// Keeps `object` where the command buffer keeps what it encodes (setKeeper). `resource`
	/// says whether it is one of the Metal shell's resources (RgfxResource), as its naming
	/// found: the keeper counts those in flight with no class lookup of its own.
	void keep(const void *object, bool resource)
	{
		if (m_keep == nullptr || object == nullptr || object == m_lastKept)
			return;
		m_lastKept = object; // kept, so no other object takes its address meanwhile
		m_keep(m_keepContext, object, resource);
	}
	/// The command buffer's own stamp, which no other command buffer's builder has, and which
	/// its segments share: an object that records the stamp of the last builder to keep it
	/// (the Metal shell's RgfxResource) is kept once a command buffer, at its first naming.
	uint64_t keepStamp() const { return m_keepStamp; }
	/// The id of `object` where the builder named it before and it was kept (namedNote): a
	/// command buffer keeps what it names until it completes, so no other object takes its
	/// address meanwhile. A few recent objects are held, by address.
	bool namedBefore(const void *object, uint64_t *id) const
	{
		const Named &n = m_named[namedSlot(object)];
		if (n.object != object)
			return false;
		*id = n.id;
		return true;
	}
	/// Notes that `object`, named `id`, is kept (keep), and that a naming of it needs nothing
	/// noted but its id: none of its copies a commit or a completion syncs (the Metal shell's
	/// IOSurface and app-memory copies). Nothing where nothing is kept (no keeper).
	void namedNote(const void *object, uint64_t id)
	{
		if (m_keep != nullptr)
			m_named[namedSlot(object)] = {object, id};
	}
	/// A naming of a buffer the command buffer draws from, which its commit may answer with the
	/// buffer's copy in the GPU's memory (the Metal shell's RgfxChooseDrawCopies): the buffer,
	/// borrowed as the command buffer keeps it, and where in the op stream its id lies (kNoNaming: the
	/// command buffer draws from it, and no naming is to change).
	struct Drawn {
		const void *buffer;
		uint64_t at;
	};
	static constexpr uint64_t kNoNaming = UINT64_MAX;
	/// The bytes of ops so far, from the first op an encoder made, those sent in pieces among them:
	/// where the next op goes, even one whose room sends a piece first.
	uint64_t streamBytes() const
	{
		return m_pieced + (m_inBlock ? m_sent : 0) + static_cast<uint64_t>(m_cur - m_ops);
	}
	/// Records a Drawn. Nothing in a segment, whose ops move as it is joined, nor where nothing is
	/// kept (no keeper): every naming stays the buffer's own. From a naming the commit may change,
	/// no more ops go in pieces (setPieces): one a piece took would be drawn from the buffer
	/// itself, which on a GPU with memory of its own costs far more than its later start.
	void noteDrawn(const void *buffer, uint64_t at)
	{
		if (m_ring == nullptr || m_keep == nullptr)
			return;
		m_drawn.push_back({buffer, at});
		if (at != kNoNaming)
			endPieces();
	}
	/// The namings recorded so far, which the caller now holds.
	std::vector<Drawn> takeDrawn() { return std::move(m_drawn); }
	/// Writes `id` over the id at `at` in the stream (streamBytes as its op was put, plus its place
	/// in the op), in the block where the message went to one a piece at a time. Nothing where a
	/// COMMAND_BUFFER_PIECE took the op (setPieces): the host has it as it was put.
	void renameAt(uint64_t at, RgfxObjId id)
	{
		if (at < m_pieced)
			return;
		at -= m_pieced;
		uint8_t *to = m_ops + at;
		if (m_inBlock)
			to = at < m_sent ? const_cast<uint8_t *>(m_block.ptr) + m_blockOps + at
			                 : m_ops + (at - m_sent);
		std::memcpy(to, &id, sizeof(id));
	}
	/// Records that the command buffer uses the copy of app memory `shadow` (a no-copy
	/// buffer's; RgfxMemoryShadow.hpp), which its commit syncs in, and, where `writes`, its
	/// completion writes back; none of one no command buffer syncs. Held until taken.
	void noteShadowUse(const std::shared_ptr<RgfxMemoryShadow> &shadow, bool writes)
	{
		if (!shadow->syncsAtCommits())
			return;
		if (!m_shadowUses.empty() && m_shadowUses.back().shadow == shadow) {
			m_shadowUses.back().writes = m_shadowUses.back().writes || writes;
			return;
		}
		m_shadowUses.push_back({shadow, writes});
	}
	/// The uses recorded so far, which the caller now holds.
	std::vector<RgfxShadowUse> takeShadowUses() { return std::move(m_shadowUses); }
	/// Records that the command buffer names a Shared heap whose bytes may move (RgfxHeapHome.hpp),
	/// or a buffer in it, once. No more ops go in pieces (setPieces) from here: the host would record
	/// them with the heap where it lies now, and its bytes may move before the commit.
	void noteHeapHome(RgfxHeapHome &home)
	{
		for (const std::shared_ptr<RgfxHeapHome> &noted : m_heapHomes) {
			if (noted.get() == &home)
				return;
		}
		if (home.settled())
			return;
		m_heapHomes.push_back(home.weak_from_this().lock());
		endPieces();
	}
	/// The heaps recorded so far, which the caller now holds.
	std::vector<std::shared_ptr<RgfxHeapHome>> takeHeapHomes() { return std::move(m_heapHomes); }

	// --- parallel render passes ---------------------------------------------------

	/// The render state, of the kinds Metal gives a defined default (kRgfxRenderState*), that
	/// this builder's ops have set: what a parallel pass resets after the segment.
	uint32_t renderStateSet() const { return m_renderStateSet; }

	/// Joins `segment` (one of this command buffer's, SegmentOf) at the stream's end: its ops,
	/// then the surface and app-memory uses it recorded, which this builder now holds. Before
	/// its ops, the render state an earlier segment set (`reset`, kRgfxRenderState*) is set
	/// back to Metal's defaults with the ops that set it, the viewport and scissor rectangle
	/// to `target`'s whole size, as each sub-encoder of a parallel pass starts from them.
	void appendSegment(RgfxEncoder &segment, uint32_t reset, const RgfxRenderTargetSize &target);

	// --- a command buffer in parts --------------------------------------------------

	/// Cuts the stream in two: this builder keeps the ops so far, its encoder ended, and `rest`, an
	/// empty builder of the same queue, opens the encoder again with the state and bindings the ops
	/// left, for the ops to come. A render pass ends with every attachment stored, and opens again
	/// with every one loaded. The two one after the other draw and write what the one does. `rest`
	/// keeps on this builder's stamp what the buffer kept so far (keepStamp), and holds what this one
	/// recorded of its uses too, as its own work may use any of it.
	///
	/// Null where it did, else why not, with neither builder changed: the ops so far would not come
	/// out the same in a command buffer of their own, and no later cut of the stream would do either.
	/// A visibility query counts, an event, a fence or a barrier is among them, an attachment
	/// resolves, a stage but the vertex, the fragment and the compute one is bound, or a naming may
	/// yet change (renameAt), or the CPU's writes under them are copied at the commit
	/// (noteShadowUse).
	const char *cut(RgfxEncoder &rest);
	/// Whether an op came since the stream began, or since the cut that made it.
	bool hasOps() const { return streamBytes() != m_startBytes; }
	/// Whether a render pass is among its encoders.
	bool renders() const { return m_renders; }
	/// Names the command buffer its message is of from here: a cut's two builders are of two.
	void setCommandBuffer(RgfxObjId cb_obj_id) { m_head.cb_obj_id = cb_obj_id; }

private:
	/// The state and bindings an encoder's ops leave (RgfxPassState.cpp).
	friend class RgfxPassState;
	/// Cuts the open render pass, at `pass`, for cut(), and answers as it does.
	const char *cutRenderPass(uint8_t *pass, RgfxEncoder &rest);
	/// An encoder opens with the next op.
	void opened(uint32_t op)
	{
		m_encoderOpen = true;
		m_encoderOp = op;
		m_encoderAt = streamBytes();
	}
	/// Room for `bytes` more of the prefix, before the ops: the ops move up where the room the
	/// header leaves is short. Where the bytes go.
	uint8_t *prependRoom(size_t bytes);
	/// The bytes before the header a commit's surface uses take with no move: 64 of them.
	static constexpr size_t kHeadroom = 64 * (RGFX_OP_BODY_OFFSET + sizeof(RgfxOpSurfaceUse));
	/// The size a message grows past before it is built a piece at a time. Chosen between two that
	/// were timed with encode_probe on an Iris Xe host: pieces gained nothing at 336 KB, where the
	/// calls cost about what the commit saved, and 79 us of 631 at 1.68 MB. Timed on both sides
	/// since (docs/graphics-kext/design.md, "A command buffer too large").
	static constexpr size_t kPiecesFrom = 512 * 1024;
	/// The bytes of a message in a block that are built at a time, before they are copied there:
	/// half of the smallest first-level data cache of the hosts' CPUs, 32 KiB.
	static constexpr size_t kPiece = 16 * 1024;
	/// The bytes the guest's times take in the stream.
	static constexpr size_t kGuestTimesBytes = RGFX_OP_BODY_OFFSET + sizeof(RgfxOpGuestTimes);
	/// Puts the guest's times first where they are to go (stampGuestTimes), once: whether it did.
	bool prependGuestTimes();
	/// The bytes the count of the pieces' ops takes in the stream.
	static constexpr size_t kPiecesBeforeBytes = RGFX_OP_BODY_OFFSET + sizeof(RgfxOpPiecesBefore);

	/// finish()'s post of the message.
	bool postMessage(uint64_t *out_seqno, const std::function<void()> &whileWaiting,
	                 const std::function<void(uint64_t)> &beforePublish, RgfxMessageBlock *held,
	                 RgfxPublishVia *via);
	/// Sends the ops in the builder's own buffer as a piece, whole: whether they went.
	bool sendPiece();
	/// No op from here goes in a piece: the builder's own buffer grows as with none (setPieces).
	void endPieces();
	/// Where ops go in pieces, ends the room for them at a piece's length, or `n` bytes past the
	/// last op where that is more.
	void endRoomAtPiece(size_t n);
	/// Tells the host that the pieces sent are of no message, where any were.
	void abandonPieces();

	// The render state the op `tag` sets (kRgfxRenderState*), 0 for any other op.
	static constexpr uint32_t renderStateOf(uint16_t tag)
	{
		switch (tag) {
		case RGFX_OP_RENDER_SET_SCISSOR_RECT:
			return kRgfxRenderStateScissor;
		case RGFX_OP_RENDER_SET_CULL_MODE:
			return kRgfxRenderStateCullMode;
		case RGFX_OP_RENDER_SET_FRONT_FACING_WINDING:
			return kRgfxRenderStateFrontFacing;
		case RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE:
			return kRgfxRenderStateFillMode;
		case RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI:
			return kRgfxRenderStateDepthClipMode;
		case RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE:
			return kRgfxRenderStateProvokingVertex;
		case RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE:
			return kRgfxRenderStateVisibility;
		case RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE:
			return kRgfxRenderStateStencilReference;
		case RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE:
			return kRgfxRenderStateDepthStencil;
		default:
			return 0;
		}
	}
	// Takes `n` bytes at the stream's end (growing it where it has less room) and answers them.
	__attribute__((always_inline)) uint8_t *reserve(size_t n)
	{
		if (__builtin_expect(static_cast<size_t>(m_end - m_cur) < n, 0))
			grow(n);
		uint8_t *at = m_cur;
		m_cur += n;
		return at;
	}
	// Writes an op's header, of `len` bytes in all, at `at`.
	__attribute__((always_inline)) static void putHeader(uint8_t *at, uint16_t tag, size_t len)
	{
		RgfxOpHeader h;
		h.tag = tag;
		h.flags = 0;
		h.len = static_cast<uint32_t>(len);
		std::memcpy(at, &h, sizeof(h));
	}
	// Appends an op with no body (header only, len 8).
	__attribute__((always_inline)) void appendOp(uint16_t tag)
	{
		putHeader(reserve(RGFX_OP_BODY_OFFSET), tag, RGFX_OP_BODY_OFFSET);
	}
	// Appends an op whose body is `n` bytes at `body` (an 8-multiple); len = 8 + n.
	__attribute__((always_inline)) void appendOp(uint16_t tag, const void *body, size_t n)
	{
		uint8_t *at = reserve(RGFX_OP_BODY_OFFSET + n);
		putHeader(at, tag, RGFX_OP_BODY_OFFSET + n);
		std::memcpy(at + RGFX_OP_BODY_OFFSET, body, n);
	}
	// Appends an array-tailed op: `head` (`head_n` bytes) then `count` elements of
	// `stride` bytes at `elems`; len = 8 + head_n + count*stride. Inline, so a caller's
	// constant sizes make its copies plain stores: a bind of one element (setBuffer:,
	// setSamplerState:) is one of these.
	template <typename Binding>
	void appendBindings(uint16_t op, uint64_t location, const Binding *bindings, uint32_t count);
	__attribute__((always_inline)) void appendArrayOp(uint16_t tag, const void *head,
	                                                  size_t head_n, const void *elems,
	                                                  uint32_t count, size_t stride)
	{
		const size_t tail = static_cast<size_t>(count) * stride;
		uint8_t *at = reserve(RGFX_OP_BODY_OFFSET + head_n + tail);
		putHeader(at, tag, RGFX_OP_BODY_OFFSET + head_n + tail);
		std::memcpy(at + RGFX_OP_BODY_OFFSET, head, head_n);
		if (count == 1)
			std::memcpy(at + RGFX_OP_BODY_OFFSET + head_n, elems, stride);
		else if (tail != 0)
			std::memcpy(at + RGFX_OP_BODY_OFFSET + head_n, elems, tail);
	}
	// Makes room for `n` more bytes: a larger buffer of the builder's own, or, for a message past
	// kPiecesFrom, a block of the region pool, the bytes so far copied there and an empty piece.
	void grow(size_t n);
	// The builder's own buffer is an empty piece, with room for an op of `n` bytes.
	void pieceOf(size_t n);
	// Copies the piece's ops to their place in the block, and empties it. False, and nothing done,
	// where the block has no room and no larger one is to be had.
	bool pieceToBlock();
	// Makes the block hold `bytes`: where it is smaller, a larger one, the message so far copied
	// over. False, and nothing done, where none is to be had.
	bool roomInBlock(uint64_t bytes);
	// The whole message back in a buffer of the builder's own, with room for `n` bytes more, the
	// block given back.
	void backToStore(size_t n);
	// Lets the storage go: the builder's own buffer freed, and its block, if any, given back.
	void freeStore();
	// As freeStore, the message posted or in the block it is posted from: the buffer goes to
	// m_stores where there is one, unless it is larger than a message is built in (kPiecesFrom).
	void letStoreGo();
	// Gives back the block the builder holds, if any.
	void giveBackBlock();
	// A video op of `tag`: its header, the `n` bytes of its body at `body`, then the `size` bytes
	// at `parameterSets` (a decode's parameter sets, an encode's settings), padded with zeros to
	// whole words.
	void appendVideoDecode(uint16_t tag, const void *body, size_t n, const uint8_t *parameterSets,
	                       uint32_t size);

	struct Named {
		const void *object;
		uint64_t id;
	};
	static constexpr size_t kNamedSlots = 32; // 2^(64 - 59)
	static size_t namedSlot(const void *object)
	{
		// Fibonacci hashing: objects a malloc zone lays out a power of two apart spread too.
		return static_cast<size_t>((reinterpret_cast<uint64_t>(object) * 0x9e3779b97f4a7c15ull) >> 59);
	}

	RgfxRingWriter *m_ring; // null for a segment
	RgfxCommandBuffer m_head;
	// The storage: a buffer of the builder's own (malloc) from m_store to m_end, the op stream in
	// it from m_ops (kHeadroom and the header before it, none for a segment) to m_cur. The ops put
	// first lie in the m_prefix bytes before m_ops (prependRoom). Past kPiecesFrom (m_inBlock) the
	// message lies in the region block m_block instead: its first op m_blockOps into it, the ops
	// put first before that, m_sent bytes of ops there so far; the buffer is the piece the next ops
	// are built in, from m_ops, its start.
	uint8_t *m_store = nullptr;
	uint8_t *m_ops = nullptr;
	uint8_t *m_cur = nullptr;
	uint8_t *m_end = nullptr;
	size_t m_storeSize = 0; // the buffer's bytes from m_store, past m_end where it is a piece
	size_t m_prefix = 0;
	bool m_inBlock = false;
	uint64_t m_blockOps = 0;
	uint64_t m_sent = 0;
	// The guest's times, to go first at finish while pending (stampGuestTimes).
	bool m_timesPending = false;
	bool m_barrierResources = false;
	RgfxOpGuestTimes m_times = {};
	RgfxMessageBlock m_block = {};
	std::shared_ptr<RgfxMessageBlocks> m_blocks;
	std::shared_ptr<RgfxMessageStores> m_stores;
	uint64_t m_sizeHint = 0;
	// The queue's pieces (setPieces), whether the next ops may still go in one, the bytes of ops
	// sent, whether the stream holds their count, and the blocks they lie in, the last one filled
	// so far.
	RgfxPieces *m_pieces = nullptr;
	bool m_piecing = false;
	bool m_piecesTold = false;
	uint64_t m_pieced = 0;
	uint64_t m_pieceFilled = 0;
	std::vector<RgfxMessageBlock> m_pieceBlocks;
	uint32_t m_renderStateSet = 0;
	// Whether an encoder is open (encoderOpen).
	bool m_encoderOpen = false;
	uint32_t m_encoderOp = 0; // openEncoderOp
	bool m_renders = false; // renders
	// Where the latest encoder's ops begin in the stream (streamBytes), and what the stream has
	// before its own first op (hasOps).
	uint64_t m_encoderAt = 0;
	uint64_t m_startBytes = 0;
	uint64_t m_keepStamp;
	std::vector<std::shared_ptr<void>> m_surfaceWrites;
	std::vector<std::shared_ptr<void>> m_surfaceUses;
	std::vector<std::shared_ptr<void>> m_surfaceSyncs;
	std::vector<RgfxShadowUse> m_shadowUses;
	std::vector<std::shared_ptr<RgfxHeapHome>> m_heapHomes;
	std::vector<std::shared_ptr<std::atomic<bool>>> m_compiles;
	std::vector<Drawn> m_drawn;
	bool m_indirectTextureWrites = false;
	void (*m_keep)(void *, const void *, bool) = nullptr;
	void *m_keepContext = nullptr;
	const void *m_lastKept = nullptr;
	Named m_named[kNamedSlots] = {};
};

#endif // RGFX_ENCODER_HPP_
