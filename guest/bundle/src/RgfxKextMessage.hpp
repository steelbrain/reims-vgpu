/*
 * RgfxKextMessage: one message of the process's to the device, as the kext takes it
 * (kRgfxAccelMethodSubmit). The kext posts a message on the control ring, which takes none larger
 * than kRgfxRingMessageMax. Most messages have a size of their own, but a pipeline's create names
 * every function linked to it, with its constants, and an app may link hundreds: such a message
 * lies in a block of the process's own, and the ring carries a reference to it, MESSAGE_IN_BLOCK
 * (docs/graphics-kext/design.md, "Messages in blocks").
 *
 * The bundle's one submit call (rgfxKextSubmitMessage, RgfxMetalDevice.mm) takes this type and
 * nothing else, so no sender decides by itself what is too large, and none drops a message without
 * a line in the log.
 */

#ifndef RGFX_KEXT_MESSAGE_HPP_
#define RGFX_KEXT_MESSAGE_HPP_

#include <cstdint>

#include "reims_graphics_wire.h"

class RgfxRegion;

/// The largest message the kext posts on the control ring (ReimsGraphics::kLifecycleMessageMax):
/// half the ring.
constexpr uint32_t kRgfxRingMessageMax = RGFX_CONTROL_RING_DATA_SIZE / 2;

class RgfxKextMessage {
public:
	/// The `size` bytes at `message`, its header's type stamped, as the kext takes them: themselves
	/// where the ring takes them, else a reference to their copy in a block of `blocks`, which is
	/// null where the kext takes no message in a block (kRgfxKextFeatureMessageInBlock). Where they
	/// can go neither way it holds nothing (bytes() is null), logged once for each type and reason.
	/// `message` outlives it.
	RgfxKextMessage(RgfxRegion *blocks, const void *message, uint32_t size);

	/// Hands the block back. The host reads the message as it carries the reference out, and the
	/// kext frees the block behind what the process posted before, so it goes as soon as the submit
	/// has returned, answered or not.
	~RgfxKextMessage();

	RgfxKextMessage(const RgfxKextMessage &) = delete;
	RgfxKextMessage &operator=(const RgfxKextMessage &) = delete;

	/// What the submit carries, or null where the message cannot go.
	const void *bytes() const { return m_bytes; }
	uint32_t size() const { return m_size; }

private:
	const void *m_bytes = nullptr;
	uint32_t m_size = 0;
	RgfxMessageInBlock m_reference = {};
	RgfxRegion *m_blocks = nullptr; // where m_reference's block goes back, null for none
};

/// Logs that a message of `type`, `size` bytes long, was not sent, as `why` says: once for each type
/// and reason.
void rgfxLogUnsent(uint32_t type, uint64_t size, const char *why);

#endif // RGFX_KEXT_MESSAGE_HPP_
