// Parts follow mt7925-macos-wifi. Copyright (c) 2026 thanhnndev and contributors. abi/NOTICE says
// which parts, and has the licence text.
#include "ReimsWlanAwdl.hpp"

#if RWLN_AWDL

#include "ReimsWlan.hpp"
#if RWLN_SKYWALK
#include "RwlnPackets.hpp"
#endif
#include "abi/IO80211PeerManager.h"

#include <IOKit/IOLib.h>
#include <net/ethernet.h>
#include <string.h>

#if RWLN_SKYWALK
#define super IO80211AWDLProtocol
OSDefineMetaClassAndStructors(ReimsWlanAwdl, IO80211AWDLProtocol)
#else
#define super IO80211P2PInterface
OSDefineMetaClassAndStructors(ReimsWlanAwdl, IO80211P2PInterface)
#endif

namespace {

template <typename T> void drop(T *&object)
{
	if (object)
		object->release();
	object = nullptr;
}

const uint8_t kEveryone[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};

enum Request : uint32_t {
#define RWLN_NUMBER(kind, method, argument) kRequest_##method,
	RWLN_AWDL_REQUESTS(RWLN_NUMBER)
#undef RWLN_NUMBER
};

const char *const kRequestNames[] = {
#define RWLN_NAME(kind, method, argument) #method,
    RWLN_AWDL_REQUESTS(RWLN_NAME)
#undef RWLN_NAME
};

// In the machine's own units.
uint64_t uptime()
{
	uint64_t now = 0;
	clock_get_uptime(&now);
	return now;
}

// Under the adapter's gate. An adapter that never started may have none, and nobody asks it then.
template <typename Work> void underGate(ReimsWlan *adapter, Work work)
{
	IOWorkLoop *const gate = adapter->getWorkLoop();
	if (!gate) {
		work();
		return;
	}
	gate->runAction(
	    [](OSObject *, void *context, void *, void *, void *) -> IOReturn {
		    (*static_cast<Work *>(context))();
		    return kIOReturnSuccess;
	    },
	    adapter, &work, nullptr, nullptr, nullptr);
}

} // namespace

// --- The adapter's ------------------------------------------------------------------------------

// Who makes and who ends the interface is settled under the gate (RwlnOne.hpp). Neither takes the gate
// for the work itself: the family may wait for another thread in any call here, and lets go of a gate
// that it came with.

IOReturn ReimsWlan::makeAwdl(const uint8_t address[6], char *name, size_t size)
{
	bool makes = false;
	underGate(this, [this, &makes] { makes = direct.begins(); });
	if (makes)
		if (const IOReturn result = newAwdl(address); result != kIOReturnSuccess)
			return result;
	ReimsWlanAwdl *held = heldAwdl();
	const bool there = held && held->there(); // not where it is being made or ended, or was refused
	if (there) {
		// It may have no name yet: awdl0 is what it will get.
		const char *const now = held->getBSDName();
		strlcpy(name, now && *now ? now : "awdl0", size);
	}
	OSSafeReleaseNULL(held);
	return there ? kIOReturnSuccess : kIOReturnError;
}

IOReturn ReimsWlan::newAwdl(const uint8_t address[6])
{
	static const uint8_t kNone[6] = {};
	IOReturn result = kIOReturnSuccess;
	ReimsWlanAwdl *made = nullptr;
	if (!device.awdlOffered())
		result = kIOReturnUnsupported;
	else if ((address[0] & 1) || memcmp(address, kNone, 6) == 0)
		result = kIOReturnBadArgument;
	else if (!device.makeAwdl())
		result = kIOReturnNoMemory;
	else if (!(made = startAwdl(address)))
		result = kIOReturnError;
	if (!made) {
		device.awdl.drop();
		underGate(this, [this] { direct.gone(); });
		return result;
	}
	underGate(this, [this, made] { direct.shows(made); });
	// Once started it goes the way macOS ends it, also where the rest of it could not be made.
	const bool there = made->publish();
	if (there)
		showAwdl(made);
	else
		device.awdl.drop();
	bool stays = false;
	underGate(this, [this, made, &stays] { stays = direct.made(made->over()); });
	if (!stays)
		endAwdl(made);
	return there && stays ? kIOReturnSuccess : kIOReturnError;
}

void ReimsWlan::dropAwdl(ReimsWlanAwdl *which)
{
	ReimsWlanAwdl *gone = nullptr;
	underGate(this, [this, which, &gone] { gone = direct.ends(which); });
	if (gone)
		endAwdl(gone);
}

// The adapter keeps the interface until the rings are freed, as another made meanwhile would be given
// the rings that go.
void ReimsWlan::endAwdl(ReimsWlanAwdl *gone)
{
	gone->unpublish();
	hideAwdl(gone);
	device.awdl.drop();
	underGate(this, [this] { direct.gone(); });
	gone->release();
}

void ReimsWlan::stopAwdl()
{
	constexpr uint32_t kWaitMs = 10000;
	dropAwdl(nullptr);
	bool none = false;
	for (uint32_t ms = 0; ms < kWaitMs; ms++) {
		underGate(this, [this, &none] { none = direct.none(); });
		if (none)
			return;
		IOSleep(1);
	}
	IOLog("ReimsWlan: AWDL has not ended as its adapter goes\n");
}

ReimsWlanAwdl *ReimsWlan::heldAwdl()
{
	ReimsWlanAwdl *held = nullptr;
	underGate(this, [this, &held] {
		held = direct.now();
		if (held)
			held->retain();
	});
	return held;
}

// On the gate, as the station's interrupt runs there.
void ReimsWlan::interrupted()
{
	if (ReimsWlanAwdl *const own = direct.now())
		own->serviceSoon();
}

uint64_t ReimsWlanAwdl::uptimeUs()
{
	uint64_t ns = 0;
	absolutetime_to_nanoseconds(uptime(), &ns);
	return ns / 1000;
}

// --- Making it ----------------------------------------------------------------------------------

ReimsWlanAwdl *ReimsWlanAwdl::withController(ReimsWlan *controller, RwlnSide *side,
                                             const uint8_t address[6])
{
	auto *made = OSTypeAlloc(ReimsWlanAwdl);
	if (!made)
		return nullptr;
	ether_addr own;
	memcpy(&own, address, 6);
	made->controller = controller;
	made->side = side;
	memcpy(made->self, address, 6);
	made->role.role = RWL_AWDL_MASTER;
	memcpy(made->role.master, address, 6);
	memcpy(made->role.top, address, 6);
	// Its own requests come from here on. macOS 13's family attaches what it had made itself.
	if (!made->init(controller, &own, kInterfaceRole, "awdl")
#if RWLN_SKYWALK
	    || !made->attach(controller)
#endif
	) {
		made->release();
		return nullptr;
	}
	return made;
}

#if RWLN_SKYWALK
bool ReimsWlanAwdl::makeQueues()
{
	IOSkywalkPacketBufferPool::PoolOptions options = {};
	options.packets = options.field_04 = kPoolPackets;
	options.bufferSize = kPoolBuffer;
	options.field_0c = options.field_14 = 1;
	pool = IOSkywalkPacketBufferPool::withName("ReimsWlanAwdlPool", this, 1, &options);
	if (!pool)
		return false;
	submission = IOSkywalkTxSubmissionQueue::withPool(
	    pool, kDepth, 0, this,
	    [](OSObject *owner, IOSkywalkTxSubmissionQueue *, IOSkywalkPacket *const *packets,
	       uint32_t count, void *) -> uint32_t {
		    return static_cast<ReimsWlanAwdl *>(owner)->submit(packets, count);
	    },
	    this, 0);
	sentQueue = IOSkywalkTxCompletionQueue::withPool(
	    pool, kDepth, 1, this,
	    [](OSObject *, IOSkywalkTxCompletionQueue *, IOSkywalkPacket **, uint32_t, void *)
	        -> uint32_t { return 0; },
	    this, 0);
	receivedQueue = IOSkywalkRxCompletionQueue::withPool(
	    pool, kDepth, 2, this,
	    [](OSObject *, IOSkywalkRxCompletionQueue *, IOSkywalkPacket **, uint32_t, void *)
	        -> uint32_t { return 0; },
	    this, 0);
	return submission && sentQueue && receivedQueue;
}
#endif

bool ReimsWlanAwdl::makeTimers()
{
	passTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		static_cast<ReimsWlanAwdl *>(owner)->service();
	});
	windowTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		static_cast<ReimsWlanAwdl *>(owner)->onWindow();
	});
	retryTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		auto *made = static_cast<ReimsWlanAwdl *>(owner);
		if (made->wanted && !made->on)
			made->turn(true);
		made->serviceSoon();
	});
	reportTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		static_cast<ReimsWlanAwdl *>(owner)->report();
	});
	IOTimerEventSource *all[] = {passTimer, windowTimer, retryTimer, reportTimer};
	for (IOTimerEventSource *timer : all)
		if (!timer || queue->addEventSource(timer) != kIOReturnSuccess)
			return false;
	return true;
}

#if RWLN_SKYWALK
// The family needs the controller, which its start() takes, before the network stack attaches the
// interface: deferBSDAttach(false), the controller's, comes last.
bool ReimsWlanAwdl::begin()
{
	deferBSDAttach(true);
	if (super::start(controller))
		return true;
	IOLog("ReimsWlan: no AWDL: macOS's Wi-Fi family refused its interface\n");
	return false;
}
#endif

bool ReimsWlanAwdl::publish()
{
#if RWLN_SKYWALK
	uint8_t block[0x130] = {};
	auto *info = reinterpret_cast<RegistrationInfo *>(block);
	const char *what = nullptr;
	queue = IO80211SkywalkInterface::getWorkQueue();
	if (queue)
		queue->retain();
	if (!queue || !makeQueues() || !makeTimers()) {
		what = "there is no pool, queue or timer for it";
	} else {
		initRegistrationInfo(info, 1, sizeof(block));
		rwlnPut<uint32_t>(block, 0x0c, 3);
		rwlnPut<uint32_t>(block, 0x14, 2);
		rwlnPut<uint32_t>(block, 0x24, 0x80);
		rwlnPut<uint32_t>(block, 0x28, 0x80);
		rwlnPut<const char *>(block, 0x30, "awdl");
		rwlnPut<uint32_t>(block, 0x38, 0); // awdl0
		rwlnPut<uint16_t>(block, 0x3c, kHeadroom);
		rwlnPut<uint32_t>(block, 0x40, 6);
		memcpy(block + 0x108, self, 6);
		IOSkywalkPacketQueue *queues[] = {submission, sentQueue, receivedQueue};
		for (IOSkywalkPacketQueue *each : queues)
			if (queue->addEventSource(each) != kIOReturnSuccess)
				what = "a packet queue was not added";
		if (!what && registerEthernetInterface(info, queues, 3, pool, pool, 0) != kIOReturnSuccess)
			what = "the network stack refused it";
	}
	if (what) {
		IOLog("ReimsWlan: no AWDL: %s\n", what);
		unpublish();
		return false;
	}
	rwlnSayGate(this, controller, queue);
	registerService(kIOServiceAsynchronous);
	setRunningState(false);
#else // macOS 13's family has registered it by now
	queue = controller->getWorkLoop();
	if (queue)
		queue->retain();
	if (!queue || !makeTimers()) {
		IOLog("ReimsWlan: no AWDL: there is no work loop or timer for it\n");
		unpublish();
		return false;
	}
	rwlnSayGate(this, controller, getWorkLoop());
#endif
	// As with the station's (ReimsWlanInterface::publish), the network stack holds the interface by
	// now, so it stays where the device refuses its side: one that hears nobody, until the device
	// takes it.
	gated([this] {
		published = true;
		if (!ready() && wanted)
			retryTimer->setTimeoutMS(rwlnAwdlAgainMs(refusals));
		serviceSoon();
		return kIOReturnSuccess;
	});
	return true;
}

void ReimsWlanAwdl::unpublish()
{
	if (!queue || ended)
		return;
	// Once: the device's side is the controller's, which may go first.
	const IOReturn first = gated([this]() -> IOReturn {
		if (ended)
			return kIOReturnNotOpen;
		ended = true;
		published = enabled = wanted = on = false;
		side->stop();
#if RWLN_SKYWALK
		while (sentCount && sentQueue &&
		       sentQueue->enqueuePackets(&sent[sentCount - 1], 1, 0) == kIOReturnSuccess)
			sentCount--;
#else
		giveBackTaken();
#endif
		sentCount = 0;
		return kIOReturnSuccess;
	});
	if (first != kIOReturnSuccess)
		return;
	IOTimerEventSource *timers[] = {passTimer, windowTimer, retryTimer, reportTimer};
	for (IOTimerEventSource *timer : timers) {
		if (!timer)
			continue;
		timer->cancelTimeout();
		if (timer->getWorkLoop())
			queue->removeEventSource(timer);
	}
#if RWLN_SKYWALK
	IOSkywalkPacketQueue *queues[] = {submission, sentQueue, receivedQueue};
	for (IOSkywalkPacketQueue *each : queues) {
		if (!each)
			continue;
		each->disable();
		if (each->getWorkLoop())
			queue->removeEventSource(each);
	}
	drop(submission);
	drop(sentQueue);
	drop(receivedQueue);
	drop(pool);
#endif
}

void ReimsWlanAwdl::stop(IOService *provider)
{
	// The adapter ends it, or whoever makes it does, who looks at over(): one thread alone. The adapter
	// may stay, and make another.
	__atomic_store_n(&stopping, true, __ATOMIC_RELEASE);
	controller->dropAwdl(this);
	super::stop(provider);
}

void ReimsWlanAwdl::free()
{
	unpublish();
	drop(passTimer);
	drop(windowTimer);
	drop(retryTimer);
	drop(reportTimer);
	drop(queue);
	super::free();
}

#if RWLN_SKYWALK
const char *ReimsWlanAwdl::getBSDNamePrefix() { return "awdl"; }
CCLogStream *ReimsWlanAwdl::getLogger() const { return controller->getLogger(); }
#if RWLN_MACOS >= 15
IO80211Controller *ReimsWlanAwdl::getController() { return controller; }
#endif
uint32_t ReimsWlanAwdl::getHardwareAssists() { return 0; }
#endif

// AWDL starts anew under an address macOS changes.
IOReturn ReimsWlanAwdl::setMacAddress(ether_addr &address)
{
	if (address.octet[0] & 1)
		return kIOReturnBadArgument;
	return gated([this, &address] {
		if (memcmp(self, address.octet, 6) == 0)
			return kIOReturnSuccess;
		if (role.role == RWL_AWDL_MASTER)
			memcpy(role.master, address.octet, 6);
		if (memcmp(role.top, self, 6) == 0)
			memcpy(role.top, address.octet, 6);
		memcpy(self, address.octet, 6);
		if (wanted) {
			turn(false);
			turn(true);
		}
		return kIOReturnSuccess;
	});
}

#if RWLN_MACOS == 14
// macOS 14 leaves it to the driver to have the family know the address, and AWDL's side of it told.
IOReturn ReimsWlanAwdl::setAddress(ether_addr &address)
{
	const IOReturn result = setMacAddress(address);
	if (result != kIOReturnSuccess)
		return result;
	setSelfMacAddr(&address);
	tell(kRwlnAwdlAddress, &address, sizeof(address));
	return kIOReturnSuccess;
}
#endif

// --- The data path ------------------------------------------------------------------------------

#if RWLN_SKYWALK
IOReturn ReimsWlanAwdl::enable(uint32_t options)
{
	const IOReturn result = super::enable(options);
	if (result != kIOReturnSuccess)
		return result;
	return gated([this] {
		if (!published)
			return kIOReturnNotReady;
		if (!enabled) {
			sentQueue->enable();
			receivedQueue->enable();
			submission->enable();
			enabled = true;
			serviceSoon();
		}
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::disable(uint32_t options)
{
	gated([this] {
		if (enabled)
			submission->disable(); // the completion queues stay, for the packets still to give back
		enabled = false;
		return kIOReturnSuccess;
	});
	return super::disable(options);
}

// As the station's (ReimsWlanInterface::submit): a frame is copied, and its packet given back once
// this action has returned.
uint32_t ReimsWlanAwdl::submit(IOSkywalkPacket *const *packets, uint32_t count)
{
	if (!enabled || !packets)
		return 0;
	RwlnProducer &ring = side->transmit;
	const bool carries = on && side->running();
	bool one = false; // a frame for one peer
	uint32_t n = 0;
	for (; n < count && sentCount < kDepth; n++) {
		IOSkywalkPacket *packet = packets[n];
		if (!packet)
			continue;
		if (carries && ring.room() == 0)
			break;
		const uint32_t length =
		    carries ? rwlnTakeFrame(packet, side->transmitBuffer(ring.slot())) : 0;
		if (length) {
			if (!(side->transmitBuffer(ring.slot())[0] & 1)) {
				one = true;
				counters.sentToOne++;
#if RWLN_AWDL_COUNTS_SENT
				countSent(packet, side->transmitBuffer(ring.slot()));
#endif
			}
			ring.filled(length);
			counters.sent++;
		} else {
			counters.dropped++;
		}
		sent[sentCount++] = packet;
	}
	if (ring.publish())
		side->ring(1u << RWL_RING_TRANSMIT);
	if (IO80211PeerManager *const manager = one ? getPeerManager() : nullptr)
		manager->setLastUnicastTxLinkActivity(uptime());
	bool again = sentCount != 0;
	if (n < count) {
		stalled = true;
		if (carries && ring.waitForRoom())
			again = true;
	}
	if (again)
		serviceSoon();
	return n;
}

#if RWLN_AWDL_COUNTS_SENT
// macOS counts a frame to one peer only where its driver says that it goes. While that count grows it
// plans the link's windows for data, and else as for a link with nothing to send, which leaves most of
// them empty.
void ReimsWlanAwdl::countSent(IOSkywalkPacket *packet, const uint8_t *frame)
{
	uint8_t to[6]; // the frame's first bytes
	memcpy(to, frame, sizeof(to));
	// macOS writes and reads there, at most 45 bytes in where that was read. The kext loads on a few
	// builds where it was not, so this is as much as macOS's own driver gives.
	uint64_t scratch[24] = {};
	constexpr auto kBestEffort = static_cast<apple80211_wme_ac>(0);
	logSkywalkTxReqPacket(reinterpret_cast<IO80211NetworkPacket *>(packet),
	                      reinterpret_cast<PacketSkywalkScratch *>(scratch), to, kBestEffort, true);
}
#endif

void ReimsWlanAwdl::completeSent()
{
	uint32_t done = 0;
	while (done < sentCount && sentQueue->enqueuePackets(&sent[done], 1, 0) == kIOReturnSuccess)
		done++;
	sentCount -= done;
	if (sentCount && done)
		memmove(sent, sent + done, sentCount * sizeof(sent[0]));
}

void ReimsWlanAwdl::restartTransmit()
{
	if (!stalled || !enabled || sentCount == kDepth)
		return;
	if (on && side->running() && side->transmit.room() == 0 && !side->transmit.waitForRoom())
		return;
	stalled = false;
	submission->requestDequeue(nullptr, 1);
}
#endif // RWLN_SKYWALK; the other kind is in ReimsWlanAwdlEthernet.cpp

// True: it left frames for the next pass.
bool ReimsWlanAwdl::takeFrames()
{
	RwlnConsumer &ring = side->receive;
	bool more = false, one = false;
	for (uint32_t n = 0; ring.ready() != 0; n++) {
		if (n == kReceiveBudget) {
			more = true;
			break;
		}
		const uint32_t length = ring.length();
		const uint8_t *const frame = side->receiveBuffer(ring.slot());
		if (!enabled || length < RWL_FRAME_MIN || length > RWL_FRAME_MAX)
			counters.refusedFrames++;
#if RWLN_SKYWALK
		else if (!rwlnGiveFrame(pool, receivedQueue, frame, length))
#else
		else if (!deliver(frame, length))
#endif
			counters.dry++; // lost, as on the air
		else {
			counters.received++;
			if (!(frame[0] & 1)) {
				one = true;
				counters.receivedByOne++;
			}
		}
		ring.taken();
	}
	if (ring.giveBack())
		side->ring(1u << RWL_RING_RECEIVE);
#if RWLN_SKYWALK // macOS 13's family sees it itself
	if (IO80211PeerManager *const manager = one ? getPeerManager() : nullptr)
		manager->setLastUnicastRxLinkActivity(uptime());
#else
	(void)one;
#endif
	return more;
}

// --- The device's side --------------------------------------------------------------------------

void ReimsWlanAwdl::serviceSoon()
{
	if (published)
		passTimer->setTimeoutUS(0);
}

void ReimsWlanAwdl::service()
{
	if (!published)
		return;
#if !RWLN_SKYWALK
	followLink();
#endif
#if RWLN_AWDL_TELLS_PEERS
	tellPeers();
#endif
	// First, as macOS may wait to send until these are back.
	completeSent();
	if (!side->running()) {
		restartTransmit();
		if (sentCount)
			passTimer->setTimeoutMS(1);
		return;
	}
	const bool events = takeEvents();
	postDue();
	const bool frames = takeFrames();
	restartTransmit();
	if (side->transmit.broken || side->request.broken || side->receive.broken || side->event.broken) {
		failed("the device wrote an index no ring can hold");
		serviceSoon();
		return;
	}
	if (events || frames || side->event.waitForMore() || side->receive.waitForMore() ||
	    (due && side->request.waitForRoom()))
		serviceSoon();
	else if (sentCount)
		passTimer->setTimeoutMS(1); // macOS had no room for a packet given back
}

// Whether the device's side runs, started anew where it does not. It holds nothing macOS has set
// then. The guest's log hears of the first refusals alone, as the device may go on for good. A
// request may still come as the interface ends: the side is not started then, whose rings the
// adapter frees.
bool ReimsWlanAwdl::ready()
{
	if (!published)
		return false;
	if (side->running())
		return true;
	if (const char *what = side->start()) {
		if (refusals++ < kToldOf)
			IOLog("ReimsWlan: no AWDL for now: %s\n", what);
		return false;
	}
	refusals = 0;
	return true;
}

// It is started again after a while where macOS wants AWDL still, or once it does.
void ReimsWlanAwdl::failed(const char *what)
{
	if (failures++ < kToldOf)
		IOLog("ReimsWlan: AWDL stops: %s\n", what);
	side->stop();
	on = false;
	clock.forget();
	windowTimer->cancelTimeout();
	if (wanted)
		retryTimer->setTimeoutMS(rwlnAwdlAgainMs(refusals));
}

// True: it left events for the next pass.
bool ReimsWlanAwdl::takeEvents()
{
	RwlnConsumer &ring = side->event;
	uint32_t n = 0;
	for (; n < 64 && ring.ready() != 0; n++) {
		uint32_t length = ring.length();
		if (length > sizeof(record))
			length = sizeof(record);
		memcpy(record, side->eventBuffer(ring.slot()), length);
		ring.taken();
		RwlHeader header = {};
		if (length >= sizeof(header))
			memcpy(&header, record, sizeof(header));
		if (header.length < sizeof(header) || header.length > length)
			counters.bad++;
		else if (header.kind == RWL_AWDL_EVENT_STATE && header.length >= sizeof(RwlAwdlState))
			onState(rwlnGet<uint32_t>(record, offsetof(RwlAwdlState, state)));
		else if (header.kind == RWL_AWDL_EVENT_FRAME && header.length >= sizeof(RwlAwdlFrame))
			onFrame(header);
		else if (header.kind == RWL_AWDL_EVENT_CLOCK && header.length >= sizeof(RwlAwdlClock))
			onClock(rwlnGet<RwlAwdlClock>(record, 0));
		else if (header.kind == RWL_AWDL_EVENT_SENT && header.length >= sizeof(RwlAwdlSent))
			onSent(header.id, rwlnGet<uint32_t>(record, offsetof(RwlAwdlSent, result)));
		else
			counters.bad++;
	}
	if (ring.giveBack())
		side->ring(1u << RWL_RING_EVENT);
	if (n)
		reportSoon();
	return n == 64;
}

void ReimsWlanAwdl::tell(uint32_t code, void *data, size_t length)
{
#if RWLN_MACOS >= 15
	controller->postMessage(this, code, data, length, true);
#elif !RWLN_SKYWALK
	postMessage(code, data, length);
#else
	postMessage(code, data, length, false); // the interface's own, as the station's
#endif
}

void ReimsWlanAwdl::onState(uint32_t state)
{
	counters.state = state;
	on = wanted && state == RWL_AWDL_ON;
	if (on) {
		busies = 0;
		return;
	}
	clock.forget();
	windowTimer->cancelTimeout();
	if (wanted && state != RWL_AWDL_OFF)
		retryTimer->setTimeoutMS(rwlnAwdlAgainMs(busies++));
}

// A frame's body goes to the family in a buffer of its own, which the family gives back.
void ReimsWlanAwdl::onFrame(const RwlHeader &header)
{
	const auto frame = rwlnGet<RwlAwdlFrame>(record, 0);
	const uint8_t *const body = record + sizeof(frame);
	const auto length = static_cast<uint32_t>(header.length - sizeof(frame));
	if (!on || !rwlnAwdlBody(body, length)) {
		counters.bad++;
		return;
	}
#if RWLN_SKYWALK
	IO80211DynamicBufferPool *const heardPool = controller->awdlHeard();
	IO80211Buffer *const buffer = heardPool ? heardPool->getBuffer() : nullptr;
	if (!buffer) {
		counters.unheld++;
		if (!heardPool)
			counters.poolless++;
		return;
	}
	buffer->writeBytes(0, body, length);
	buffer->setLength(length);
	uint8_t about[kRwlnAwdlHeardSize];
	rwlnPutAwdlHeard(about, frame);
	counters.heard++;
	bpfTapInput(buffer, kRwlnActionFrame, about, sizeof(about));
#else
	heard(frame, body, length);
#endif
}

void ReimsWlanAwdl::onClock(const RwlAwdlClock &said)
{
	if (!on)
		return;
	const bool first = !clock.known;
	clock.take(said, uptimeUs());
	counters.clocks++;
	if (first) {
		windowOpen = false;
		lastWindow = clock.windowAt(clock.at(uptimeUs())) - 1;
	}
	windowTimer->setTimeoutUS(0);
}

// A window's start and end, which macOS hears of as RwlnAwdlClock::told says. It holds its election at
// an end.
void ReimsWlanAwdl::onWindow()
{
	if (!published || !on || !clock.known)
		return;
	const uint64_t now = clock.at(uptimeUs());
	const uint32_t which = clock.windowAt(now);
	const uint64_t start = clock.startAt(now);
	const auto into = static_cast<uint32_t>(now - start);
	const auto end = [&](uint64_t at) {
		uint8_t message[kRwlnAwdlWindowEndSize];
		rwlnPutAwdlWindowEnd(message, static_cast<uint32_t>(at));
		tell(kRwlnAwdlWindowEnd, message, sizeof(message));
		counters.ends++;
		windowOpen = false;
	};
	if (which != lastWindow) {
		lastWindow = which;
		if (windowOpen)
			end(start);
		const RwlnAwdlClock::Told told = clock.told(which, sequence);
		if (into > kLate) {
			counters.late++;
		} else if (told != RwlnAwdlClock::kNothing) {
			const RwlAwdlChannel none = {};
			const RwlAwdlChannel &at = told == RwlnAwdlClock::kServed ? clock.channel(which) : none;
			uint8_t message[kRwlnAwdlWindowStartSize];
			rwlnPutAwdlWindowStart(message, which, static_cast<uint32_t>(start), role, at);
			tell(kRwlnAwdlWindowStart, message, sizeof(message));
			counters.starts++;
			windowOpen = true;
			// macOS may send in an open window, and the host is not where a peer would hear it.
			if (told == RwlnAwdlClock::kEmpty)
				end(now);
		}
	}
	windowTimer->setTimeoutUS(RwlnAwdlClock::kWindow - into + 100);
}

void ReimsWlanAwdl::onSent(uint32_t id, uint32_t result)
{
	auto &send = sends[id % kSends];
	if (id == 0 || send.id != id)
		return; // of a template the host could not read, or of long ago
	send.id = 0;
	(result == RWL_AWDL_SENT_OK ? counters.heardOf : counters.unheardOf)++;
	if (send.to[0] & 1)
		return;
	uint8_t message[kRwlnAwdlSentSize];
	rwlnPutAwdlSent(message, send.to, result == RWL_AWDL_SENT_OK);
#if RWLN_MACOS >= 15
	reportDataPathEvents(kRwlnAwdlSent, message, sizeof(message), true);
#else
	tell(kRwlnAwdlSent, message, 0); // macOS 14 and 13 are told of the block alone, not of its length
#endif
}

// --- The requests' way to the device ------------------------------------------------------------

uint32_t ReimsWlanAwdl::nextId()
{
	if (++lastId == 0)
		++lastId;
	return lastId;
}

bool ReimsWlanAwdl::post(void *made, uint32_t kind, uint32_t length, uint32_t id,
                         const uint8_t *records, uint32_t count)
{
	RwlnProducer &ring = side->request;
	if (!side->running() || length + count > RWL_AWDL_REQUEST_MAX || ring.room() == 0)
		return false;
	RwlHeader header = {};
	header.kind = kind;
	header.length = length + count;
	header.id = id;
	memcpy(made, &header, sizeof(header));
	uint8_t *const to = side->requestBuffer(ring.slot());
	memcpy(to, made, length);
	if (count)
		memcpy(to + length, records, count);
	ring.filled(length + count);
	if (ring.publish())
		side->ring(1u << RWL_RING_REQUEST);
	return true;
}

// macOS has set something: the host hears of it now where AWDL is on, and of all of it once it is.
void ReimsWlanAwdl::set(uint32_t which)
{
	given |= which;
	if (wanted)
		due |= which;
	postDue();
}

void ReimsWlanAwdl::turn(bool now)
{
	wanted = now;
	on = false;
	clock.forget();
	due = now ? kPower | given : 0;
	if (!published)
		return;
	windowTimer->cancelTimeout();
	if (now) {
		if (ready())
			postDue();
		else
			retryTimer->setTimeoutMS(rwlnAwdlAgainMs(refusals));
		return;
	}
	RwlAwdlPower power = {};
	if (side->running() && !post(&power, RWL_AWDL_REQUEST_POWER, sizeof(power), 0))
		failed("the device takes no requests"); // so it does not send on
}

void ReimsWlanAwdl::postDue()
{
	if (!published || !side->running())
		return;
	if (due & kPower) {
		RwlAwdlPower power = {};
		power.on = 1;
		memcpy(power.address, self, 6);
		if (!post(&power, RWL_AWDL_REQUEST_POWER, sizeof(power), 0))
			return;
		due &= ~kPower;
	}
	if (due & kSequence) {
		if (!post(&sequence, RWL_AWDL_REQUEST_SEQUENCE, sizeof(sequence), 0))
			return;
		due &= ~kSequence;
	}
	if (due & kRole) {
		if (!post(&role, RWL_AWDL_REQUEST_ROLE, sizeof(role), 0))
			return;
		due &= ~kRole;
	}
	if (due & kTemplate) {
		RwlAwdlTemplate made = {};
		made.period = kRwlnAwdlPeriod;
		if (!post(&made, RWL_AWDL_REQUEST_TEMPLATE, sizeof(made), nextId(), frameTemplate, templateLength))
			return;
		due &= ~kTemplate;
	}
	if (due & kRepeat) {
		RwlAwdlRepeat made = {};
		made.offset = offset;
		made.windows = windows;
		if (!post(&made, RWL_AWDL_REQUEST_REPEAT, sizeof(made), nextId(), frameRepeat, repeatLength))
			return;
		due &= ~kRepeat;
	}
}

// --- macOS's requests ---------------------------------------------------------------------------

#define RWLN_BODY_ANSWER(method, argument)
#define RWLN_BODY_ACCEPT(method, argument)                                                         \
	IOReturn ReimsWlanAwdl::method(argument)                                                       \
	{                                                                                              \
		counted(kRequest_##method);                                                                \
		return kIOReturnSuccess;                                                                   \
	}
#define RWLN_BODY_REFUSE(method, argument)                                                         \
	IOReturn ReimsWlanAwdl::method(argument)                                                       \
	{                                                                                              \
		counted(kRequest_##method);                                                                \
		return kIOReturnUnsupported;                                                               \
	}
#define RWLN_BODY(kind, method, argument) RWLN_BODY_##kind(method, argument)
RWLN_AWDL_REQUESTS(RWLN_BODY)
#undef RWLN_BODY
#undef RWLN_BODY_ANSWER
#undef RWLN_BODY_ACCEPT
#undef RWLN_BODY_REFUSE

// The start of each method of its own: it is counted, and refused without its argument.
#define RWLN_TAKE(method)                                                                          \
	counted(kRequest_##method);                                                                    \
	if (!data)                                                                                     \
	return kIOReturnBadArgument

IOReturn ReimsWlanAwdl::getAWDL_SYNC_ENABLED(apple80211_awdl_sync_enabled *data)
{
	RWLN_TAKE(getAWDL_SYNC_ENABLED);
	rwlnPutAwdlEnabled(data, wanted);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanAwdl::setAWDL_SYNC_ENABLED(apple80211_awdl_sync_enabled *data)
{
	RWLN_TAKE(setAWDL_SYNC_ENABLED);
	return gated([this, data] {
		const bool now = rwlnAwdlEnabled(data);
		if (now != wanted)
			turn(now);
		return kIOReturnSuccess;
	});
}

// macOS reads back what it set, and goes on only where it finds it.
IOReturn ReimsWlanAwdl::getAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE(
    apple80211_awdl_sync_channel_sequence *data)
{
	RWLN_TAKE(getAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE);
	if (!(given & kSequence))
		return kIOReturnNotReady;
	memcpy(static_cast<void *>(data), keptSequence, sizeof(keptSequence));
	return kIOReturnSuccess;
}

IOReturn ReimsWlanAwdl::setAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE(
    apple80211_awdl_sync_channel_sequence *data)
{
	RWLN_TAKE(setAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE);
	return gated([this, data]() -> IOReturn {
		RwlAwdlSequence read = sequence;
		if (!rwlnReadAwdlSequence(data, read))
			return kIOReturnBadArgument;
		memcpy(keptSequence, static_cast<const void *>(data), sizeof(keptSequence));
		sequence = read;
		set(kSequence);
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::getAWDL_MASTER_CHANNEL(apple80211_awdl_master_channel *data)
{
	RWLN_TAKE(getAWDL_MASTER_CHANNEL);
	if (rwlnGet<uint32_t>(keptMaster, 0) == 0)
		return kIOReturnNotReady;
	memcpy(static_cast<void *>(data), keptMaster, sizeof(keptMaster));
	return kIOReturnSuccess;
}

IOReturn ReimsWlanAwdl::setAWDL_MASTER_CHANNEL(apple80211_awdl_master_channel *data)
{
	RWLN_TAKE(setAWDL_MASTER_CHANNEL);
	return gated([this, data] {
		memcpy(keptMaster, static_cast<const void *>(data), sizeof(keptMaster));
		sequence.master = rwlnAwdlChannel(rwlnGet<uint32_t>(data, 4), 0);
		if (given & kSequence)
			set(kSequence);
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::getAWDL_SYNC_STATE(apple80211_awdl_sync_state *data)
{
	RWLN_TAKE(getAWDL_SYNC_STATE);
	if (rwlnGet<uint32_t>(keptState, 4) == 0) { // its own master, before any election
		rwlnPut<uint32_t>(keptState, 0, 1);
		rwlnPut<uint32_t>(keptState, 4, RWL_AWDL_MASTER);
		memcpy(keptState + 8, self, 6);
	}
	memcpy(static_cast<void *>(data), keptState, sizeof(keptState));
	return kIOReturnSuccess;
}

IOReturn ReimsWlanAwdl::setAWDL_SYNC_STATE(apple80211_awdl_sync_state *data)
{
	RWLN_TAKE(setAWDL_SYNC_STATE);
	return gated([this, data]() -> IOReturn {
		if (!rwlnReadAwdlState(data, self, role))
			return kIOReturnBadArgument;
		memcpy(keptState, static_cast<const void *>(data), sizeof(keptState));
		set(kRole);
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::getAWDL_ELECTION_PARAMS(apple80211_awdl_election_params *data)
{
	RWLN_TAKE(getAWDL_ELECTION_PARAMS);
	if (rwlnGet<uint32_t>(keptElection, 0) == 0) {
		rwlnPut<uint32_t>(keptElection, 0, 1);
		memcpy(keptElection + 0x16, self, 6);
	}
	memcpy(static_cast<void *>(data), keptElection, sizeof(keptElection));
	return kIOReturnSuccess;
}

IOReturn ReimsWlanAwdl::setAWDL_ELECTION_PARAMS(apple80211_awdl_election_params *data)
{
	RWLN_TAKE(setAWDL_ELECTION_PARAMS);
	return gated([this, data] {
		memcpy(keptElection, static_cast<const void *>(data), sizeof(keptElection));
		rwlnReadAwdlElection(data, role);
		set(kRole);
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::setAWDL_ELECTION_METRIC(apple80211_awdl_election_metric *data)
{
	RWLN_TAKE(setAWDL_ELECTION_METRIC);
	return gated([this, data] {
		role.metric = rwlnGet<uint32_t>(data, 4);
		if (role.role == RWL_AWDL_MASTER)
			role.top_metric = role.metric;
		set(kRole);
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::setAWDL_SYNC_FRAME_TEMPLATE(apple80211_awdl_sync_frame_template *data)
{
	RWLN_TAKE(setAWDL_SYNC_FRAME_TEMPLATE);
	return gated([this, data]() -> IOReturn {
		const RwlnAwdlRecords records = rwlnAwdlTemplate(data);
		if (!records.good)
			return kIOReturnBadArgument;
		if (records.length)
			memcpy(frameTemplate, records.bytes, records.length);
		templateLength = records.length;
		counters.templates++;
		set(kTemplate);
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::setAWDL_OOB_AUTO_REQUEST(apple80211_awdl_oob_request *data)
{
	RWLN_TAKE(setAWDL_OOB_AUTO_REQUEST);
	return gated([this, data]() -> IOReturn {
		const RwlnAwdlRecords records = rwlnAwdlIndication(data);
		if (!records.good)
			return kIOReturnBadArgument;
		if (records.length)
			memcpy(frameRepeat, records.bytes, records.length);
		repeatLength = records.length;
		offset = rwlnAwdlOffset(data);
		windows = rwlnAwdlWindows(data);
		counters.repeats++;
		set(kRepeat);
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanAwdl::setAWDL_OOB_REQUEST(apple80211_awdl_oob_request *data)
{
	RWLN_TAKE(setAWDL_OOB_REQUEST);
	return gated([this, data]() -> IOReturn {
		const RwlnAwdlRecords records = rwlnAwdlIndication(data);
		if (!records.good)
			return kIOReturnBadArgument;
		if (!records.length)
			return kIOReturnSuccess;
		if (!on)
			return kIOReturnNotReady;
		const uint8_t *const peer = rwlnAwdlPeer(data, self);
		RwlAwdlSend send = {};
		memcpy(send.to, peer ? peer : kEveryone, 6);
		send.subtype = kRwlnAwdlIndication;
		send.when = peer ? RWL_AWDL_SEND_PEER : RWL_AWDL_SEND_NOW;
		const uint32_t id = nextId();
		if (!post(&send, RWL_AWDL_REQUEST_SEND, sizeof(send), id, records.bytes, records.length))
			return kIOReturnNoResources;
		sends[id % kSends].id = id;
		memcpy(sends[id % kSends].to, send.to, 6);
		counters.sends++;
		return kIOReturnSuccess;
	});
}

#if RWLN_SKYWALK && RWLN_AWDL_TELLS_PEERS
// The driver needs no list of its own: a frame says whom it is for. macOS hears so once this has
// returned (ReimsWlanAwdlEthernet.cpp has macOS 13's, 12's and 11's).
IOReturn ReimsWlanAwdl::setPEER_CACHE_CONTROL(apple80211_peer_cache_control *data)
{
	RWLN_TAKE(setPEER_CACHE_CONTROL);
	return gated([this, data]() -> IOReturn {
		const RwlnAwdlPeer peer = rwlnReadAwdlPeer(data);
		if (peer.done && !peers.ask(peer))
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
#endif

// --- The registry -------------------------------------------------------------------------------

void ReimsWlanAwdl::counted(uint32_t request)
{
	__atomic_fetch_add(&requestCounts[request], 1, __ATOMIC_RELAXED);
	reportSoon();
}

void ReimsWlanAwdl::reportSoon()
{
	if (__atomic_exchange_n(&reporting, true, __ATOMIC_RELAXED))
		return;
	const IOReturn soon = gated([this]() -> IOReturn {
		return published ? reportTimer->setTimeoutMS(1000) : kIOReturnNotReady;
	});
	if (soon != kIOReturnSuccess)
		__atomic_store_n(&reporting, false, __ATOMIC_RELAXED);
}

void ReimsWlanAwdl::report()
{
	__atomic_store_n(&reporting, false, __ATOMIC_RELAXED);
	constexpr size_t kSize = 3072;
	auto *text = static_cast<char *>(IOMallocZero(kSize));
	if (!text)
		return;
	snprintf(text, kSize,
	         "wanted %u on %u state %u role %u clocks %u starts %u ends %u late %u heard %u unheld %u "
	         "(no pool %u) bad %u templates %u (%u bytes) repeats %u (%u bytes) sends %u ok %u not %u sent %u dropped "
	         "%u received %u refused %u dry %u; for one peer: sent %u received %u",
	         wanted, on, counters.state, role.role, counters.clocks, counters.starts, counters.ends,
	         counters.late, counters.heard, counters.unheld, counters.poolless,
	         counters.bad, counters.templates,
	         templateLength, counters.repeats, repeatLength, counters.sends, counters.heardOf,
	         counters.unheardOf, counters.sent, counters.dropped, counters.received,
	         counters.refusedFrames, counters.dry, counters.sentToOne, counters.receivedByOne);
	setProperty("Awdl", text);
	size_t at = 0;
	text[0] = 0;
	for (uint32_t i = 0; i < kRwlnAwdlRequests && at + 80 < kSize; i++)
		if (requestCounts[i])
			at += static_cast<size_t>(
			    snprintf(text + at, kSize - at, "%s:%u ", kRequestNames[i], requestCounts[i]));
	setProperty("Requests", text);
	IOFree(text, kSize);
#if !RWLN_SKYWALK
	reportRefused();
#endif
}

#endif
