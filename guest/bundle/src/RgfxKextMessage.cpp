/*
 * RgfxKextMessage: a message as the kext takes it, on the ring or in a block
 * (RgfxKextMessage.hpp).
 */

#include "RgfxKextMessage.hpp"
#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"
#include "RgfxRegion.hpp"

#include <cstddef>
#include <cstring>

RgfxKextMessage::RgfxKextMessage(RgfxRegion *blocks, const void *message, uint32_t size)
{
	if (size <= kRgfxRingMessageMax) {
		m_bytes = message;
		m_size = size;
		return;
	}
	RgfxMsgHeader header;
	std::memcpy(&header, message, sizeof(header));
	if (blocks == nullptr) {
		rgfxLogUnsent(header.type, size, "the kext or the host takes no message in a block");
		return;
	}
	if (size > RGFX_MESSAGE_IN_BLOCK_MAX) {
		rgfxLogUnsent(header.type, size, "it is larger than any message may be");
		return;
	}
	const RgfxRegion::Block block = blocks->allocate(size);
	if (!block.ok) {
		rgfxLogUnsent(header.type, size, "the device's region has no room for it");
		return;
	}
	m_blocks = blocks;
	std::memcpy(const_cast<uint8_t *>(block.ptr), message, size);
	m_reference.header.type = RGFX_CMD_MESSAGE_IN_BLOCK;
	m_reference.header.size = sizeof(m_reference);
	std::memcpy(&m_reference.obj_id, static_cast<const uint8_t *>(message) + sizeof(header),
	            sizeof(m_reference.obj_id));
	m_reference.region_offset = block.offset;
	m_reference.byte_length = size;
	m_reference.message_type = header.type;
	if (header.type == RGFX_CMD_ARGUMENT_LAYOUT) {
		RgfxArgumentLayoutQuery query;
		std::memcpy(&query, message, sizeof(query));
		m_reference.reply_offset = query.reply_offset;
		m_reference.reply_length = query.reply_length;
	}
	m_bytes = &m_reference;
	m_size = sizeof(m_reference);
}

RgfxKextMessage::~RgfxKextMessage()
{
	if (m_blocks != nullptr)
		m_blocks->release(m_reference.region_offset);
}

void rgfxLogUnsent(uint32_t type, uint64_t size, const char *why)
{
	static char site;
	if (rgfxLogFirst(&site, rgfxLogKindOf(why) ^ type))
		os_log_error(rgfxLog(),
		             "RGFX: a message of type 0x%x and %llu bytes was not sent, as %{public}s: what "
		             "it asked for is refused (logged once for each type and reason)",
		             type, (unsigned long long)size, why);
}
