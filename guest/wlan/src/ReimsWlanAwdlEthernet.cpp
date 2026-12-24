/*
 * awdl0 on macOS 13 (ReimsWlanAwdl.hpp): what differs from the later releases, whose interfaces are
 * another kind. macOS's Wi-Fi family has the whole of the interface here, its network interface,
 * its queues and the keeper of its peers; the adapter makes one of a class of its own, and has its
 * requests by number, in one method. The frames are mbufs.
 *
 * The rest is the same as on the later releases: the device's side, the windows' clock and what each
 * request sets (ReimsWlanAwdl.cpp).
 */

#include "ReimsWlanAwdl.hpp"

#if RWLN_AWDL && !RWLN_SKYWALK

#include "ReimsWlan.hpp"
#include "RwlnBlocks.hpp"

#include <IOKit/IOLib.h>
#include <string.h>
#include <sys/errno.h>

// --- The controller -----------------------------------------------------------------------------

IO80211VirtualInterface *ReimsWlan::createVirtualInterface(ether_addr *address, uint32_t role)
{
	if (role != ReimsWlanAwdl::kRole)
		return IO80211Controller::createVirtualInterface(address, role);
	return address ? ReimsWlanAwdl::withController(this, &device.awdl, address->octet) : nullptr;
}

IOReturn ReimsWlan::makeAwdl(const uint8_t address[6], char *name, size_t size)
{
	ReimsWlanAwdl *held = heldAwdl();
	if (held && !held->there()) { // macOS ends it, or it could not be made
		held->release();
		return kIOReturnError;
	}
	if (!held) {
		static const uint8_t kNone[6] = {};
		if (!device.awdlOffered())
			return kIOReturnUnsupported;
		if ((address[0] & 1) || memcmp(address, kNone, 6) == 0)
			return kIOReturnBadArgument;
		if (!device.makeAwdl())
			return kIOReturnNoMemory;
		ether_addr own;
		memcpy(&own, address, 6);
		// The family has createVirtualInterface() make it, attaches it and makes its network
		// interface.
		IO80211VirtualInterface *made = nullptr;
		if (!attachVirtualInterface(&made, &own, ReimsWlanAwdl::kRole, false) || !made) {
			device.awdl.drop();
			return kIOReturnError;
		}
		// Once attached it goes the way macOS ends it, also where the rest of it could not be made.
		awdl = static_cast<ReimsWlanAwdl *>(made);
		if (!awdl->publish()) {
			device.awdl.drop();
			return kIOReturnError;
		}
		made->registerService();
		held = heldAwdl();
	}
	if (!held)
		return kIOReturnError;
	const char *const now = held->getBSDName();
	strlcpy(name, now && *now ? now : "awdl0", size);
	held->release();
	return kIOReturnSuccess;
}

// The interface, retained, or none.
ReimsWlanAwdl *ReimsWlan::heldAwdl()
{
	ReimsWlanAwdl *held = nullptr;
	loop->runAction(
	    [](OSObject *owner, void *to, void *, void *, void *) -> IOReturn {
		    auto *self = static_cast<ReimsWlan *>(owner);
		    if (self->awdl)
			    self->awdl->retain();
		    *static_cast<ReimsWlanAwdl **>(to) = self->awdl;
		    return kIOReturnSuccess;
	    },
	    this, &held, nullptr, nullptr, nullptr);
	return held;
}

// The adapter's, as it goes, and the interface's own, where macOS ends that alone: as on the later
// releases, the adapter keeps the interface until the rings are freed.
void ReimsWlan::dropAwdl()
{
	if (!awdl || __atomic_exchange_n(&awdlGoes, true, __ATOMIC_ACQ_REL))
		return;
	ReimsWlanAwdl *const gone = awdl;
	if (gone) {
		gone->unpublish();
		device.awdl.drop();
		loop->runAction(
		    [](OSObject *owner, void *, void *, void *, void *) -> IOReturn {
			    static_cast<ReimsWlan *>(owner)->awdl = nullptr;
			    return kIOReturnSuccess;
		    },
		    this, nullptr, nullptr, nullptr, nullptr);
	}
	__atomic_store_n(&awdlGoes, false, __ATOMIC_RELEASE);
	if (gone)
		gone->release();
}

void ReimsWlan::interrupted()
{
	if (awdl)
		awdl->serviceSoon();
}

IOReturn ReimsWlan::enableVirtualInterface(IO80211VirtualInterface *which)
{
	const IOReturn result = IO80211Controller::enableVirtualInterface(which);
	if (ReimsWlanAwdl *const own = OSDynamicCast(ReimsWlanAwdl, which)) {
		own->setEnabled(true);
		return kIOReturnSuccess;
	}
	return result;
}

IOReturn ReimsWlan::disableVirtualInterface(IO80211VirtualInterface *which)
{
	if (ReimsWlanAwdl *const own = OSDynamicCast(ReimsWlanAwdl, which)) {
		own->setEnabled(false);
		return kIOReturnSuccess;
	}
	return IO80211Controller::disableVirtualInterface(which);
}

// The requests of awdl0, as apple80211Request() takes the station's: in a block of the kext's own,
// of which as much is copied as the request has. The family asks some as it makes the interface.
IOReturn ReimsWlan::apple80211VirtualRequest(uint32_t command, int number,
                                             IO80211VirtualInterface *which, void *data)
{
	const bool set = (command & 0xff) == 200;
	auto *const of = OSDynamicCast(ReimsWlanAwdl, which);
	const bool station = number == kRwlnCapabilities && !set; // the adapter's own answer
	const RwlnBlock *const block = station ? rwlnBlock(number, set) : rwlnAwdlBlock(number, set);
	if (!of || !block) {
		if (of)
			of->refuse(number, set);
		return EOPNOTSUPP;
	}
	if (!data && !block->bare)
		return EINVAL;
	if (data && !rwlnInKernel(data)) {
		of->refuse(number, set);
		return EFAULT;
	}
	const size_t size = set ? block->set : block->get;
	void *const room = IOMallocZero(kRwlnBlockMax);
	if (!room)
		return ENOMEM;
	const IOReturn result = rwlnInBlock(data, size, set, room, [=](void *own) {
		return station ? take(number, set, own) : rwlnErrnoOf(of->answer(number, set, own));
	});
	IOFree(room, kRwlnBlockMax);
	return result;
}

// --- The interface ------------------------------------------------------------------------------

bool ReimsWlanAwdl::publish()
{
	queue = controller->getWorkLoop();
	if (queue)
		queue->retain();
	if (!queue || !makeTimers()) {
		IOLog("ReimsWlan: no AWDL: there is no work loop or timer for it\n");
		unpublish();
		return false;
	}
	started();
	return true;
}

void ReimsWlanAwdl::setEnabled(bool now)
{
	gated([this, now] {
		if (enabled == now)
			return kIOReturnSuccess;
		enabled = now;
		if (now) {
			startOutputQueues();
			serviceSoon();
		} else {
			stopOutputQueues();
		}
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::answer(int number, bool set, void *data)
{
#define RWLN_ANSWER(kind, method, argument, at, size)                                              \
	if (number == at && set == (#method[0] == 's'))                                                \
		return method(static_cast<argument>(data));
	RWLN_AWDL_NUMBERED(RWLN_ANSWER)
#undef RWLN_ANSWER
	return kIOReturnUnsupported;
}

// What the later releases ask of the station.
IOReturn ReimsWlanAwdl::getSUPPORTED_CHANNELS(apple80211_sup_channel_data *data)
{
	rwlnPutChannels(data);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanAwdl::getHT_CAPABILITY(apple80211_ht_capability *data)
{
	const RwlnAbilities can = controller->awdlAbilities();
	if (!can.ht())
		return kIOReturnUnsupported;
	rwlnPutHtCapability(data, can);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanAwdl::getVHT_CAPABILITY(apple80211_vht_capability *data)
{
	const RwlnAbilities can = controller->awdlAbilities();
	if (!can.vht())
		return kIOReturnUnsupported;
	rwlnPutVhtCapability(data, can);
	return kIOReturnSuccess;
}

void ReimsWlanAwdl::refuse(int number, bool set)
{
	if (number < 0 || number >= static_cast<int>(kNumbers))
		return;
	uint8_t &count = refusedCounts[set ? 1 : 0][number];
	if (count != UINT8_MAX)
		count++;
	__atomic_store_n(&refusedChanged, true, __ATOMIC_RELAXED);
	reportSoon();
}

void ReimsWlanAwdl::reportRefused()
{
	if (!__atomic_exchange_n(&refusedChanged, false, __ATOMIC_RELAXED))
		return;
	constexpr size_t kSize = 2048;
	auto *text = static_cast<char *>(IOMallocZero(kSize));
	if (!text)
		return;
	size_t at = 0;
	for (uint32_t set = 0; set < 2; set++)
		for (uint32_t n = 0; n < kNumbers && at + 24 < kSize; n++)
			if (refusedCounts[set][n])
				at += static_cast<size_t>(snprintf(text + at, kSize - at, "%s 0x%x:%u ",
				                                   set ? "set" : "get", n, refusedCounts[set][n]));
	setProperty("RefusedRequests", text);
	IOFree(text, kSize);
}

// --- The data path ------------------------------------------------------------------------------

// Gives macOS one frame; false where it has no room for it now.
bool ReimsWlanAwdl::deliver(const uint8_t *frame, uint32_t length)
{
	mbuf_t made = packetOf(frame, length);
	if (!made)
		return false;
	inputPacket(made, nullptr);
	return true;
}

// An action frame's body, for the family, which keeps the peers by them.
void ReimsWlanAwdl::heard(const RwlAwdlFrame &frame, const uint8_t *body, uint32_t length)
{
	mbuf_t made = packetOf(body, length);
	if (!made) {
		counters.unheld++;
		return;
	}
	uint8_t about[kRwlnAwdlHeardSize];
	rwlnPutAwdlHeard(about, frame);
	counters.heard++;
	bpfTapInput(made, kRwlnActionFrame, about, sizeof(about));
}

mbuf_t ReimsWlanAwdl::packetOf(const uint8_t *bytes, uint32_t length)
{
	mbuf_t made = controller->allocatePacket(length);
	if (made && mbuf_copyback(made, 0, length, bytes, MBUF_DONTWAIT) != 0) {
		controller->freePacket(made);
		made = nullptr;
	}
	return made;
}

void ReimsWlanAwdl::completeSent() {} // a frame is copied as it is sent

void ReimsWlanAwdl::restartTransmit()
{
	if (!stalled || !enabled)
		return;
	if (on && side->running() && side->transmit.room() == 0 && !side->transmit.waitForRoom())
		return;
	stalled = false;
	send();
}

// The family's queues are not taken from yet: what macOS sends stays in them.
void ReimsWlanAwdl::send() {}

#endif
