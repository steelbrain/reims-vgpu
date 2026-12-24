/*
 * One frame out of a packet of macOS's and into one, for each interface of the kext: the device's
 * rings hold Ethernet frames in buffers of their own, so that each is copied once.
 */

#pragma once

#include <string.h>

#include "abi/IOSkywalkPackets.h"
#include "reims_wlan_wire.h"

// Copies the packet's frame to `to`, a buffer of a ring's; its length, or 0 where it holds none the
// device takes.
inline uint32_t rwlnTakeFrame(const IOSkywalkPacket *packet, uint8_t *to)
{
	const uint32_t length = packet->getDataLength(), size = packet->getBufferSize();
	const uint32_t offset = packet->getDataOffset();
	const auto *base = packet->getPacketBufferCount() == 1
	                       ? static_cast<const uint8_t *>(packet->getDataVirtualAddress())
	                       : nullptr;
	if (!base || length < RWL_FRAME_MIN || length > RWL_FRAME_MAX || offset > size ||
	    length > size - offset)
		return 0;
	memcpy(to, base + offset, length);
	return length;
}

// Gives macOS one frame in a packet of `pool`, by `queue`; false where it has no packet or no room
// for it now.
inline bool rwlnGiveFrame(IOSkywalkPacketBufferPool *pool, IOSkywalkRxCompletionQueue *queue,
                          const uint8_t *frame, uint32_t length)
{
	IOSkywalkPacket *packet = nullptr;
	if (pool->allocatePacket(1, &packet, 1) != kIOReturnSuccess || !packet)
		return false;
	auto *made = static_cast<IOSkywalkNetworkPacket *>(packet);
	IOReturn r = packet->prepareWithQueue(nullptr, 0, 0);
	void *bytes = r == kIOReturnSuccess && packet->getPacketBufferCount() == 1
	                  ? packet->getDataVirtualAddress()
	                  : nullptr;
	if (r == kIOReturnSuccess && (!bytes || packet->getBufferSize() < length))
		r = kIOReturnNoSpace;
	if (r == kIOReturnSuccess) {
		memcpy(bytes, frame, length);
		const auto *head = static_cast<const uint8_t *>(bytes);
		uint8_t link = 14;
		for (int tags = 0; tags < 2; tags++) {
			const uint8_t *type = head + link - 2;
			const bool tag = (type[0] == 0x81 && type[1] == 0x00) || (type[0] == 0x88 && type[1] == 0xa8);
			if (!tag || length < link + 4u)
				break;
			link += 4;
		}
		r = packet->setDataOffsetAndLength(0, length);
		if (r == kIOReturnSuccess)
			r = made->setHeadroom(0);
		if (r == kIOReturnSuccess)
			r = made->setLinkHeaderLength(link);
		static const uint8_t kEveryone[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
		if (r == kIOReturnSuccess && (head[0] & 1))
			r = memcmp(head, kEveryone, 6) == 0 ? made->setIsLinkBroadcast(true)
			                                    : made->setIsLinkMulticast(true);
		if (r == kIOReturnSuccess)
			r = made->setRxChecksumInfo(0, 0); // macOS checks the sums itself
	}
	if (r == kIOReturnSuccess)
		r = queue->enqueuePackets(&packet, 1, 0);
	if (r != kIOReturnSuccess)
		pool->deallocatePacket(packet);
	return r == kIOReturnSuccess;
}
