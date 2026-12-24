/*
 * awdl0 on macOS 13, 12 and 11 (ReimsWlanAwdl.hpp): what differs from the later releases, whose
 * interfaces are another kind. macOS's Wi-Fi family has the whole of the interface here, its network interface,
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
#include <net/ethernet.h>
#include <net/if.h>
#include <net/kpi_interface.h>
#include <string.h>
#include <sys/errno.h>

// --- The controller -----------------------------------------------------------------------------

IO80211VirtualInterface *ReimsWlan::createVirtualInterface(ether_addr *address, uint32_t role)
{
	if (role != ReimsWlanAwdl::kInterfaceRole)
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
		if (!attachVirtualInterface(&made, &own, ReimsWlanAwdl::kInterfaceRole, false) || !made) {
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
		if (!gone->isInactive())
			detachVirtualInterface(gone, false);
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

// On the family's gate, which is the adapter's work loop's.
IOReturn ReimsWlan::requestPacketTx(void *which, uint32_t count)
{
	if (!awdl || which != static_cast<IO80211VirtualInterface *>(awdl))
		return IO80211Controller::requestPacketTx(which, count);
	awdl->send();
	return kIOReturnSuccess;
}

IOReturn ReimsWlan::setVirtualHardwareAddress(IO80211VirtualInterface *which, ether_addr *address)
{
	ReimsWlanAwdl *const own = OSDynamicCast(ReimsWlanAwdl, which);
	return own && address ? own->setAddress(*address) : kIOReturnUnsupported;
}

IOReturn ReimsWlan::enableVirtualInterface(IO80211VirtualInterface *which)
{
	ReimsWlanAwdl *const own = OSDynamicCast(ReimsWlanAwdl, which);
	if (!own)
		return IO80211Controller::enableVirtualInterface(which);
	own->setEnabled(true);
	return kIOReturnSuccess;
}

IOReturn ReimsWlan::disableVirtualInterface(IO80211VirtualInterface *which)
{
	ReimsWlanAwdl *const own = OSDynamicCast(ReimsWlanAwdl, which);
	if (!own)
		return IO80211Controller::disableVirtualInterface(which);
	own->setEnabled(false);
	return kIOReturnSuccess;
}

// The requests of awdl0, as apple80211Request() takes the station's: in a block of the kext's own,
// of which as much is copied as the request has. The family asks some as it makes the interface.
IOReturn ReimsWlan::apple80211VirtualRequest(uint32_t command, int number,
                                             IO80211VirtualInterface *which, void *data)
{
	const bool set = (command & 0xff) == 200;
	auto *const of = OSDynamicCast(ReimsWlanAwdl, which);
	const bool station = rwlnAwdlAsksAdapter(number, set);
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
	// The family asks what the adapter can do as it makes the interface, with a block on its stack
	// that is shorter than the station's.
	const size_t size = number == kRwlnCapabilities ? kRwlnCapabilitiesTold : set ? block->set : block->get;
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

void ReimsWlanAwdl::setEnabled(bool now)
{
	gated([this, now] {
		if (enabled == now)
			return kIOReturnSuccess;
		enabled = now;
		if (now) {
			startOutputQueues();
			serviceSoon(); // has the link follow too
		} else {
			stopOutputQueues();
			giveBackTaken();
			stalled = false;
			followLink();
		}
		return kIOReturnSuccess;
	});
}

// The keeper of the peers sets AWDL up once the interface's link comes up, and until then takes no
// service of any program's. On the later releases the family sees to it. It does so only for an
// interface that the family counts as enabled, which is so after setEnabled() has ended, and takes
// the link down again where it comes up before.
void ReimsWlanAwdl::followLink()
{
	const bool up = enabled && (ifnet_flags(getIfnet()) & IFF_UP) && enabledBySystem();
	if (enabled && !up)
		passTimer->setTimeoutMS(10);
	if (up == linkUp)
		return;
	linkUp = up;
	setLinkState(static_cast<IO80211LinkState>(up ? 2 : 1), 1);
}

// The Wi-Fi has power again: the family takes the link down as the machine goes to sleep.
void ReimsWlanAwdl::powered()
{
	gated([this] {
		linkUp = false;
		followLink();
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

// Asked for only where the adapter does AWDL on two bands.
IOReturn ReimsWlanAwdl::getCHANNELS_INFO(apple80211_channels_info *data)
{
	const uint32_t awdl = controller->awdlChannels();
	if (!rwlnAwdlTwoBands(awdl))
		return kIOReturnUnsupported;
	rwlnPutChannelsInfo(data, awdl);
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

// The adapter needs no list of its own: a frame says whom it is for. macOS hears so once this has
// returned, as it notes only then that it waits for the answer.
IOReturn ReimsWlanAwdl::setPEER_CACHE_CONTROL(apple80211_peer_cache_control *data)
{
	const RwlnAwdlPeer peer = rwlnReadAwdlPeer(data);
	const uint32_t what = rwlnGet<uint32_t>(data, 0x04);
	return gated([this, &peer, what]() -> IOReturn {
		reportSoon();
		if (peer.done == 0) {
			unknownPeers++;
			unknownWhat = what;
			return kIOReturnBadArgument;
		}
		if (!peers.ask(peer))
			return kIOReturnNoResources;
		serviceSoon();
		return kIOReturnSuccess;
	});
}

void ReimsWlanAwdl::tellPeers()
{
	// One that macOS asks for as it hears of another waits for the next pass.
	RwlnAwdlPeer peer;
	for (uint32_t left = peers.waiting(); left && peers.next(peer); left--) {
		uint8_t message[kRwlnAwdlPeerDoneSize];
		rwlnPutAwdlPeerDone(message, peer);
		tell(kRwlnAwdlPeerDone, message, sizeof(message));
	}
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
	char told[192];
	snprintf(told, sizeof(told),
	         "called %u asked %u nothing %u stalled %u full %u, peers asked %u added %u removed "
	         "%u, of another kind %u (%u)",
	         called, asked, nothing, stalled, isOutputFlowControlled(), peers.asked, peers.added,
	         peers.removed, unknownPeers, unknownWhat);
	setProperty("Queue", told);
	size_t shown = static_cast<size_t>(snprintf(told, sizeof(told), "not from awdl0 %u", strangeSource));
	for (uint32_t i = 0; i < 2; i++) {
		shown += static_cast<size_t>(snprintf(told + shown, sizeof(told) - shown, "; %s %u:",
		                                      i ? "group" : "one", shapeLength[i]));
		for (const uint8_t byte : shape[i])
			shown += static_cast<size_t>(snprintf(told + shown, sizeof(told) - shown, " %02x", byte));
	}
	setProperty("Shape", told);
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
	// What the family is told of a frame beside it, with nothing in it.
	alignas(8) uint8_t about[0x80] = {};
	inputPacket(made, reinterpret_cast<packet_info_tag *>(about));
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

// Those taken last, as far as the device has room for them: each is copied, and goes back to the
// family at once.
bool ReimsWlanAwdl::sendTaken()
{
	RwlnProducer &ring = side->transmit;
	const bool carries = on && side->running();
	for (; takenAt < takenCount; takenAt++) {
		if (carries && ring.room() == 0)
			break;
		mbuf_t const frame = takenFrames[takenAt];
		const size_t length = mbuf_pkthdr_len(frame);
		const bool goes = carries && length >= RWL_FRAME_MIN && length <= RWL_FRAME_MAX &&
		                  mbuf_copydata(frame, 0, length, side->transmitBuffer(ring.slot())) == 0;
		if (goes) {
			const uint8_t *const bytes = side->transmitBuffer(ring.slot());
			if (!(bytes[0] & 1))
				counters.sentToOne++;
			if (memcmp(bytes + 6, self, 6) != 0)
				strangeSource++;
			memcpy(shape[bytes[0] & 1], bytes + 12, sizeof(shape[0]));
			shapeLength[bytes[0] & 1] = static_cast<uint32_t>(length);
			ring.filled(static_cast<uint32_t>(length));
			counters.sent++;
		} else {
			counters.dropped++;
		}
		reportTransmitStatus(frame, goes ? 0 : ENXIO, nullptr);
	}
	if (ring.publish())
		side->ring(1u << RWL_RING_TRANSMIT);
	return takenAt == takenCount;
}

// Takes what waits in the family's queues, in runs, until there is nothing more or no room for it.
void ReimsWlanAwdl::send()
{
	called++;
	reportSoon();
	if (!enabled || stalled)
		return;
	for (;;) {
		if (!sendTaken()) {
			// It goes on once the device has taken some, which it interrupts for.
			stalled = true;
			if (side->transmit.waitForRoom())
				serviceSoon();
			return;
		}
		TxPacketRequest request = {};
		request.frames = kTaken;
		request.unicast = 4 * kOfOneClass;
		request.multicast = kForGroups;
		for (uint32_t i = 0; i < 4; i++)
			request.classes[i] = kOfOneClass;
		dequeueTxPackets(&request);
		asked++;
		takenAt = takenCount = 0;
		for (__mbuf *list : request.lists) {
			while (list) {
				mbuf_t const frame = list;
				list = mbuf_nextpkt(frame);
				mbuf_setnextpkt(frame, nullptr);
				if (takenCount < kTaken)
					takenFrames[takenCount++] = frame;
				else // more than were asked for
					reportTransmitStatus(frame, ENXIO, nullptr);
			}
		}
		if (takenCount == 0) {
			nothing++;
			return;
		}
	}
}

// What was taken and not sent goes back as not sent.
void ReimsWlanAwdl::giveBackTaken()
{
	for (; takenAt < takenCount; takenAt++)
		reportTransmitStatus(takenFrames[takenAt], ENXIO, nullptr);
	takenAt = takenCount = 0;
}

IOReturn ReimsWlanAwdl::setAddress(ether_addr &address)
{
	const IOReturn result = setMacAddress(address);
	return result != kIOReturnSuccess ? result
	       : ifnet_set_lladdr(getIfnet(), address.octet, sizeof(address.octet)) == 0
	           ? kIOReturnSuccess
	           : kIOReturnError;
}

#endif
