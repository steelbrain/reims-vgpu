// Parts follow WTLWireless. Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026
// thanhnndev and contributors. abi/NOTICE says which parts, and has the licence texts.
#include "ReimsWlanInterface.hpp"

#include "ReimsWlan.hpp"

#include <IOKit/IOCommandGate.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOMessage.h>
#include <IOKit/pwr_mgt/IOPM.h>
#include <libkern/OSKextLib.h>
#include <net/ethernet.h>
#include <net/if.h>
#include <net/kpi_interface.h>
#include <string.h>
#include <sys/sockio.h>

#if RWLN_SKYWALK
#include "RwlnPackets.hpp"
#endif

#if RWLN_SKYWALK
#define super IO80211InfraProtocol
OSDefineMetaClassAndStructors(ReimsWlanInterface, IO80211InfraProtocol)
#else
#define super IO80211Interface
OSDefineMetaClassAndStructors(ReimsWlanInterface, IO80211Interface)
#endif

#if RWLN_MACOS >= 15
// The way for a driver to make a request of macOS's Wi-Fi itself, a member of the interface that no
// header declares (IO80211SkywalkInterface::routeIoctlToWcl). A release may be without it: the kext
// binds all the same, and only the host's own connection does not show by itself.
extern "C" IOReturn rwlnRouteToFamily(IO80211SkywalkInterface *interface, uint32_t command,
                                      uint32_t type, void *data, unsigned long size)
    __asm("__ZN23IO80211SkywalkInterface15routeIoctlToWclEjjPvm") __attribute__((weak_import));
#endif

// IOKit's, as IOKit/pwr_mgt/RootDomain.h declares it, which does not compile in the macOS 27.2 SDK.
extern "C" IONotifier *registerPrioritySleepWakeInterest(IOServiceInterestHandler handler, void *self,
                                                         void *ref);

namespace {

bool hasWayToFamily()
{
#if RWLN_MACOS >= 15
	return reinterpret_cast<const void *>(&rwlnRouteToFamily) != gOSKextUnresolved;
#else
	return true; // the driver itself tells of the link
#endif
}

template <typename T> void drop(T *&object)
{
	if (object)
		object->release();
	object = nullptr;
}

#if RWLN_SKYWALK
// The block the network stack takes an Ethernet interface by, whose layout no header gives.
constexpr size_t kRegistrationSize = 0x130;
#endif

// The session that has the console: twice its ID, and one more once its login is done; 0 where
// there is none. IOKit keeps the sessions at the registry's root; no name is read of one.
uint32_t consoleSession()
{
	OSObject *property = IORegistryEntry::getRegistryRoot()->copyProperty("IOConsoleUsers");
	uint32_t id = 0;
	if (auto *const users = OSDynamicCast(OSArray, property)) {
		for (unsigned int i = 0; i < users->getCount() && id == 0; i++) {
			auto *const user = OSDynamicCast(OSDictionary, users->getObject(i));
			if (!user || user->getObject("kCGSSessionOnConsoleKey") != kOSBooleanTrue)
				continue;
			if (auto *const number = OSDynamicCast(OSNumber, user->getObject("kCGSSessionIDKey")))
				id = number->unsigned32BitValue() * 2 +
				     (user->getObject("kCGSessionLoginDoneKey") == kOSBooleanTrue);
		}
	}
	OSSafeReleaseNULL(property);
	return id;
}

#if RWLN_MACOS >= 15
// The family's request to join a network (APPLE80211_IOC_ASSOCIATE), as a set.
constexpr uint32_t kSetRequest = 0x802869c8, kAssociate = 20;
// What that way answers where macOS's Wi-Fi did not take the request.
constexpr IOReturn kNobodyTook = static_cast<IOReturn>(0xe082280f);
#endif

#if RWLN_MACOS >= 15
// How long macOS has to ask once the request was taken. One made too soon after a start, a sleep or
// a power-on, or while a join runs, is lost without a word.
constexpr uint32_t kTakenMs = 4000;
#endif
#if RWLN_MACOS == 15
// How long macOS has to take in the network it is told of before it is asked to join it, and how long
// after a look at a scan that runs comes the next one, in ms.
constexpr uint32_t kHeardMs = 100;
#endif

bool stationAddress(const uint8_t address[6])
{
	return !(address[0] & 1) &&
	       (address[0] | address[1] | address[2] | address[3] | address[4] | address[5]);
}

} // namespace

void rwlnSayGate(IOService *interface, const ReimsWlan *adapter, const IOWorkLoop *its)
{
	const IOWorkLoop *const own = adapter->getWorkLoop();
	const IOCommandGate *const gate = adapter->getCommandGate();
	const bool one = its == own && gate && gate->getWorkLoop() == own;
	interface->setProperty("OneGate", one ? 1 : 2, 32);
	if (!one)
		IOLog("ReimsWlan: %s is on another gate than its adapter\n", interface->getName());
}

uint64_t ReimsWlanInterface::uptimeMs()
{
	uint64_t now = 0, ns = 0;
	clock_get_uptime(&now);
	absolutetime_to_nanoseconds(now, &ns);
	return ns / 1000000;
}

// --- Making it ----------------------------------------------------------------------------------

#if RWLN_SKYWALK
ReimsWlanInterface *ReimsWlanInterface::withController(ReimsWlan *controller, RwlnDevice *device)
{
	auto *made = OSTypeAlloc(ReimsWlanInterface);
	if (!made)
		return nullptr;
	ether_addr address;
	memcpy(&address, device->address(), 6);
	made->linkLock = IOLockAlloc();
#if RWLN_MACOS >= 15
	if (!made->linkLock || !made->init() ||
	    !made->IO80211SkywalkInterface::init(controller, &address)) {
#else
	made->heardNetworks = static_cast<RwlnHeard *>(IOMallocZero(sizeof(RwlnHeard)));
	if (!made->linkLock || !made->heardNetworks || !made->init() ||
	    !made->IO80211SkywalkInterface::init(controller)) {
#endif
		made->release();
		return nullptr;
	}
	made->setInterfaceRole(1); // the adapter's station
	made->setInterfaceId(0);
#if RWLN_MACOS < 15
	made->setSelfMacAddr(&address);
#endif
	made->controller = controller;
	made->device = device;
	memcpy(made->station, device->address(), 6);
	if (!made->attach(controller)) {
		made->release();
		return nullptr;
	}
	return made;
}

#if RWLN_MACOS == 14
// macOS 14 makes no network interface of a link with four transmit queues unless each of its four
// classes of service has one: background, best effort, video and voice. A queue made with no class
// named has none of its own.
static constexpr uint32_t kServiceClasses[] = {0x00100080, 0x00000000, 0x00380100, 0x00400180};
#endif

bool ReimsWlanInterface::makeQueues()
{
	IOSkywalkPacketBufferPool::PoolOptions options = {};
	options.packets = options.field_04 = kPoolPackets;
	options.bufferSize = kPoolBuffer;
	options.field_0c = options.field_14 = 1;
	pool = IOSkywalkPacketBufferPool::withName("ReimsWlanPool", this, 1, &options);
	if (!pool)
		return false;
	unusedQueue = IOSkywalkRxSubmissionQueue::withPool(
	    pool, kReceiveDepth, 0, 0, this,
	    [](OSObject *, IOSkywalkRxSubmissionQueue *, IOSkywalkPacket *const *, uint32_t, void *)
	        -> uint32_t { return 0; },
	    this, 0);
	bool made = unusedQueue != nullptr;
	for (uint32_t i = 0; i < kSubmissions; i++) {
		submissions[i] = IOSkywalkTxSubmissionQueue::withPool(
		    pool, kTransmitDepth, i, this,
#if RWLN_MACOS == 14
		    nullptr,
#endif
		    [](OSObject *owner, IOSkywalkTxSubmissionQueue *, IOSkywalkPacket *const *packets,
		       uint32_t count, void *) -> uint32_t {
			    return static_cast<ReimsWlanInterface *>(owner)->submit(packets, count);
		    },
#if RWLN_MACOS == 14
		    this, 0, kServiceClasses[i]);
#else
		    this, 0);
#endif
		made = made && submissions[i];
	}
	sentQueue = IOSkywalkTxCompletionQueue::withPool(
	    pool, kTransmitDepth, kSubmissions, this,
	    [](OSObject *, IOSkywalkTxCompletionQueue *, IOSkywalkPacket **, uint32_t, void *)
	        -> uint32_t { return 0; },
	    this, 0);
	receivedQueue = IOSkywalkRxCompletionQueue::withPool(
	    pool, kReceiveDepth, kSubmissions + 1, this,
	    [](OSObject *, IOSkywalkRxCompletionQueue *, IOSkywalkPacket **, uint32_t, void *)
	        -> uint32_t { return 0; },
	    this, 0);
	return made && sentQueue && receivedQueue;
}
#endif // RWLN_SKYWALK; the other kind is in ReimsWlanEthernet.cpp

bool ReimsWlanInterface::makeSources()
{
	interrupt = IOInterruptEventSource::interruptEventSource(
	    this,
	    [](OSObject *owner, IOInterruptEventSource *, int) {
		    auto *self = static_cast<ReimsWlanInterface *>(owner);
		    self->counters.interrupts++;
		    self->serviceSoon();
#if RWLN_AWDL
		    self->controller->interrupted();
#endif
	    },
	    device->pci(), device->interrupt());
	passTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		static_cast<ReimsWlanInterface *>(owner)->service();
	});
	scanTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		auto *self = static_cast<ReimsWlanInterface *>(owner);
#if RWLN_MACOS < 15
		if (self->partDue) {
			self->onScanDone(RWL_SCAN_OK);
			return;
		}
#endif
		if (self->scanId == 0)
			return;
		IOLog("ReimsWlan: the device left a scan unanswered (its state is %u)\n",
		      self->device->status());
		self->scanId = 0;
		self->onScanDone(RWL_SCAN_FAILED);
	});
	joinTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		auto *self = static_cast<ReimsWlanInterface *>(owner);
		if (self->joinId == 0)
			return;
		IOLog("ReimsWlan: the device left a join unanswered (its state is %u)\n",
		      self->device->status());
		self->postBare(RWL_REQUEST_LEAVE, self->joinId); // that join alone
		self->onJoinFailed(RWL_JOIN_FAILED_TIMEOUT);
	});
	retryTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		static_cast<ReimsWlanInterface *>(owner)->serviceSoon();
	});
	reportTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *owner, IOTimerEventSource *) {
		static_cast<ReimsWlanInterface *>(owner)->report();
	});
	takeCall = thread_call_allocate(
	    [](thread_call_param_t self, thread_call_param_t) {
		    static_cast<ReimsWlanInterface *>(self)->takeLink();
	    },
	    this);
	if (!takeCall)
		return false;
	// What the machine can do as it goes to sleep and wakes, before the processes hear of it, airportd
	// among them. The messages of a sleep and a wake come to a kext only where the machine stopped in
	// between; one with no such sleep, a VM's for example, goes dark and lights up again.
	sleepInterest = registerPrioritySleepWakeInterest(
	    [](void *self, void *, UInt32 type, IOService *, void *argument, vm_size_t) -> IOReturn {
		    const auto *change = static_cast<const IOPMSystemCapabilityChangeParameters *>(argument);
		    if (type != kIOMessageSystemCapabilityChange || !change || change->changeFlags == 0)
			    return kIOReturnSuccess; // no flags: how things are as this registers
		    const bool wakes = (change->toCapabilities & kIOPMSystemCapabilityGraphics) != 0;
		    __atomic_store_n(&static_cast<ReimsWlanInterface *>(self)->sleepWord,
		                     uptimeMs() << 1 | wakes, __ATOMIC_RELEASE);
		    return kIOReturnSuccess;
	    },
	    this, nullptr);
	IOEventSource *all[] = {interrupt, passTimer, scanTimer, joinTimer, retryTimer, reportTimer};
	for (IOEventSource *source : all)
		if (!source || queue->addEventSource(source) != kIOReturnSuccess)
			return false;
	takes = true;
	return true;
}

#if RWLN_SKYWALK
bool ReimsWlanInterface::publish()
{
	uint8_t block[kRegistrationSize] = {};
	auto *info = reinterpret_cast<RegistrationInfo *>(block);
	initRegistrationInfo(info, 1, sizeof(block));
	rwlnPut<uint32_t>(block, 0x0c, 3);
	rwlnPut<uint32_t>(block, 0x10, 1); // the adapter's station
	rwlnPut<uint32_t>(block, 0x14, 2);
	rwlnPut<uint32_t>(block, 0x24, 0x80);
	rwlnPut<uint32_t>(block, 0x28, 0x80);
	rwlnPut<uint16_t>(block, 0x3c, kHeadroom);
	memcpy(block + 0x108, station, 6);

	// The network stack attaches the interface once all of it is there (deferBSDAttach(false),
	// the controller's).
	deferBSDAttach(true);
	const char *what = nullptr;
	if (!super::start(controller)) {
		IOLog("ReimsWlan: no Wi-Fi interface: macOS's Wi-Fi family refused it\n");
		return false;
	}
	queue = getWorkQueue();
	if (queue)
		queue->retain();
	if (!queue || !makeQueues() || !makeSources()) {
		what = "there is no pool, queue or timer for it";
	} else {
		IOSkywalkPacketQueue *queues[kSubmissions + 2];
		for (uint32_t i = 0; i < kSubmissions; i++)
			queues[i] = submissions[i];
		queues[kSubmissions] = sentQueue;
		queues[kSubmissions + 1] = receivedQueue;
		for (IOSkywalkPacketQueue *each : queues)
			if (queue->addEventSource(each) != kIOReturnSuccess)
				what = "a packet queue was not added";
		// Both buffer sizes are told without the headroom.
		rwlnPut<uint32_t>(block, 0x48, rwlnGet<uint32_t>(block, 0x48) - kHeadroom);
		rwlnPut<uint32_t>(block, 0x4c, rwlnGet<uint32_t>(block, 0x4c) - kHeadroom);
#if RWLN_MACOS >= 15
		if (!what && registerInfraEthernetInterface(info, queues, kSubmissions + 2, pool, pool) !=
		                 kIOReturnSuccess)
#else
		// macOS 14's family has no such method: the interface is registered as any other.
		if (!what && registerEthernetInterface(info, queues, kSubmissions + 2, pool, pool, 0) !=
		                 kIOReturnSuccess)
#endif
			what = "the network stack refused it";
	}
	if (!what) {
		rwlnSayGate(this, controller, queue);
		registerService(kIOServiceAsynchronous);
		setRunningState(false);
		// From here on the guest has Wi-Fi, and the device's state says so to the host. One that
		// does not start leaves macOS an interface that finds no network: the network stack
		// holds it by now, and the host leaves the guest its wired card.
		gated([this] {
			published = true;
			interrupt->enable();
			startDevice();
			return kIOReturnSuccess;
		});
	}
	if (what) {
		IOLog("ReimsWlan: no Wi-Fi interface: %s\n", what);
		unpublish();
		return false;
	}
	return true;
}
#endif // RWLN_SKYWALK; the other kind is in ReimsWlanEthernet.cpp

bool ReimsWlanInterface::startDevice()
{
	scanId = joinId = 0;
	secretKept = false;
	hostLink.up = taking = taken = false;
	readiness.again();
	if (const char *what = device->start()) {
		IOLog("ReimsWlan: the device did not start: %s\n", what);
		return false;
	}
	if (memcmp(station, device->hostAddress(), 6) != 0)
		postAddress();
	if (powered)
		postPower();
	serviceSoon();
	return true;
}

// The reverse of publish(), from wherever it got to.
void ReimsWlanInterface::unpublish()
{
	if (!queue || ended)
		return;
	const IOReturn first = gated([this]() -> IOReturn {
		if (ended)
			return kIOReturnNotOpen;
		ended = true;
		published = enabled = takes = false;
		device->stop();
#if RWLN_SKYWALK
		while (sentCount && sentQueue && sentQueue->enqueuePackets(&sent[sentCount - 1], 1, 0) ==
		                                     kIOReturnSuccess)
			sentCount--;
		sentCount = 0;
#endif
		return kIOReturnSuccess;
	});
	if (first != kIOReturnSuccess)
		return;
	if (sleepInterest) {
		sleepInterest->remove(); // waits for a call under way
		sleepInterest = nullptr;
	}
	// It waits for the gate at times, which is free here, and starts nothing once unpublished.
	if (takeCall) {
		thread_call_cancel_wait(takeCall);
		thread_call_free(takeCall);
		takeCall = nullptr;
	}
	if (interrupt)
		interrupt->disable();
	IOTimerEventSource *timers[] = {passTimer, scanTimer, joinTimer, retryTimer, reportTimer};
	for (IOTimerEventSource *timer : timers)
		if (timer)
			timer->cancelTimeout();
#if RWLN_SKYWALK
	IOSkywalkPacketQueue *queues[kSubmissions + 2];
	for (uint32_t i = 0; i < kSubmissions; i++)
		queues[i] = submissions[i];
	queues[kSubmissions] = sentQueue;
	queues[kSubmissions + 1] = receivedQueue;
	for (IOSkywalkPacketQueue *each : queues)
		if (each)
			each->disable();
#endif
	IOEventSource *sources[] = {interrupt, passTimer, scanTimer, joinTimer, retryTimer, reportTimer};
	for (IOEventSource *source : sources)
		if (source && source->getWorkLoop())
			queue->removeEventSource(source);
#if RWLN_SKYWALK
	for (IOSkywalkPacketQueue *each : queues)
		if (each && each->getWorkLoop())
			queue->removeEventSource(each);
#endif
	drop(interrupt);
#if RWLN_SKYWALK
	for (IOSkywalkTxSubmissionQueue *&each : submissions)
		drop(each);
	drop(sentQueue);
	drop(receivedQueue);
	drop(unusedQueue);
	drop(pool);
#endif
}

void ReimsWlanInterface::stop(IOService *provider)
{
	unpublish();
	super::stop(provider);
}

void ReimsWlanInterface::free()
{
	unpublish();
	// Until here a call may still reach a timer: IOKit has one that is off its loop do nothing.
	drop(passTimer);
	drop(scanTimer);
	drop(joinTimer);
	drop(retryTimer);
	drop(reportTimer);
	drop(queue);
	if (linkLock)
		IOLockFree(linkLock);
#if RWLN_MACOS < 15
	if (heardNetworks)
		IOFree(heardNetworks, sizeof(*heardNetworks));
#endif
	super::free();
}

// --- What the family looks up -------------------------------------------------------------------

#if RWLN_SKYWALK
CCLogStream *ReimsWlanInterface::getLogger() const
{
	return controller ? controller->getLogger() : nullptr;
}
#if RWLN_MACOS >= 15
IO80211Controller *ReimsWlanInterface::getController() { return controller; }
#endif
uint32_t ReimsWlanInterface::getTxQueueDepth() { return kTransmitDepth; }
uint32_t ReimsWlanInterface::getRxQueueCapacity() { return kReceiveDepth; }
IOSkywalkPacketQueue *ReimsWlanInterface::getMultiCastQueue() { return nullptr; }
uint16_t ReimsWlanInterface::getTxHeadroom() { return kHeadroom; }
IOSkywalkRxCompletionQueue *ReimsWlanInterface::getRxCompQueue() { return receivedQueue; }
IOSkywalkTxCompletionQueue *ReimsWlanInterface::getTxCompQueue() { return sentQueue; }
IOSkywalkTxSubmissionQueue *ReimsWlanInterface::getTxSubQueue(apple80211_wme_ac category)
{
	const auto i = static_cast<uint32_t>(category);
	return i < kSubmissions ? submissions[i] : nullptr;
}
IOSkywalkPacketBufferPool *ReimsWlanInterface::getTxPacketPool() { return pool; }
IOSkywalkPacketBufferPool *ReimsWlanInterface::getRxPacketPool() { return pool; }
uint8_t ReimsWlanInterface::getNumTxQueues() { return kSubmissions; }
// The device takes whole frames, with their checksums.
uint32_t ReimsWlanInterface::getHardwareAssists() { return 0; }

// --- The data path ------------------------------------------------------------------------------

IOReturn ReimsWlanInterface::enable(uint32_t options)
{
	const IOReturn result = super::enable(options);
	return result == kIOReturnSuccess ? enableDatapath() : result;
}

IOReturn ReimsWlanInterface::disable(uint32_t options)
{
	disableDatapath();
	return super::disable(options);
}

IOReturn ReimsWlanInterface::enableDatapath()
{
	return gated([this]() -> IOReturn {
		if (!published)
			return kIOReturnNotReady;
		if (enabled)
			return kIOReturnSuccess;
		sentQueue->enable();
		receivedQueue->enable();
		for (IOSkywalkTxSubmissionQueue *each : submissions)
			each->enable();
		enabled = true;
		setRunningState(true);
		// A link the host already has is told of now.
		serviceSoon();
		reportSoon();
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanInterface::disableDatapath()
{
	return gated([this]() -> IOReturn {
		if (!enabled)
			return kIOReturnSuccess;
		enabled = false;
		setRunningState(false);
		// The completion queues stay, for the packets still to give back.
		for (IOSkywalkTxSubmissionQueue *each : submissions)
			each->disable();
		reportSoon();
		return kIOReturnSuccess;
	});
}

// A submission queue's packets: each frame is copied to the device's ring, and its packet given
// back once this action has returned, as the queue counts it as taken only then.
uint32_t ReimsWlanInterface::submit(IOSkywalkPacket *const *packets, uint32_t count)
{
	if (!enabled || !packets)
		return 0;
	RwlnProducer &ring = device->transmit;
	const bool carries = hostLink.told && device->running();
	uint32_t n = 0;
	for (; n < count && sentCount < kTransmitDepth; n++) {
		IOSkywalkPacket *packet = packets[n];
		if (!packet)
			continue;
		// Without a link there is nowhere to send to: the packet is given back unsent.
		if (carries) {
			if (ring.room() == 0)
				break;
			if (const uint32_t length = rwlnTakeFrame(packet, device->transmitBuffer(ring.slot()))) {
				ring.filled(length);
				counters.sent++;
			} else {
				counters.dropped++;
			}
		} else {
			counters.dropped++;
		}
		sent[sentCount++] = packet;
	}
	if (ring.publish())
		device->ring(1u << RWL_RING_TRANSMIT);
	bool again = sentCount != 0;
	if (n < count) {
		// The queues start again once packets are given back, or on the device's interrupt.
		stalled = true;
		if (carries && ring.waitForRoom())
			again = true;
	}
	if (again)
		serviceSoon();
	return n;
}

void ReimsWlanInterface::completeSent()
{
	uint32_t done = 0;
	while (done < sentCount && sentQueue->enqueuePackets(&sent[done], 1, 0) == kIOReturnSuccess)
		done++;
	sentCount -= done;
	if (sentCount) {
		if (done)
			memmove(sent, sent + done, sentCount * sizeof(sent[0]));
		retryTimer->setTimeoutMS(1);
	}
}

void ReimsWlanInterface::restartTransmit()
{
	if (!stalled || !enabled || sentCount == kTransmitDepth)
		return;
	if (hostLink.told && device->running() && device->transmit.room() == 0 &&
	    !device->transmit.waitForRoom())
		return;
	stalled = false;
	for (IOSkywalkTxSubmissionQueue *each : submissions)
		each->requestDequeue(nullptr, 1);
}
#endif // RWLN_SKYWALK; the other kind is in ReimsWlanEthernet.cpp

ReimsWlanInterface::Frames ReimsWlanInterface::takeFrames()
{
	RwlnConsumer &ring = device->receive;
	Frames result = Frames::Done;
	for (uint32_t n = 0; ring.ready() != 0; n++) {
		if (n == kReceiveBudget) {
			result = Frames::More;
			break;
		}
		const uint32_t length = ring.length();
		if (!enabled || !hostLink.told || length < RWL_FRAME_MIN || length > RWL_FRAME_MAX) {
			counters.refusedFrames++;
		} else if (!deliver(device->receiveBuffer(ring.slot()), length)) {
			counters.dry++;
			result = Frames::Dry;
			break;
		}
		ring.taken();
	}
	if (ring.giveBack())
		device->ring(1u << RWL_RING_RECEIVE);
#if !RWLN_SKYWALK
	flushInputQueue();
#endif
	return result;
}

#if RWLN_SKYWALK
bool ReimsWlanInterface::deliver(const uint8_t *frame, uint32_t length)
{
	if (!rwlnGiveFrame(pool, receivedQueue, frame, length))
		return false;
	counters.received++;
	return true;
}
#endif // RWLN_SKYWALK; the other kind is in ReimsWlanEthernet.cpp

// --- The device's side --------------------------------------------------------------------------

void ReimsWlanInterface::serviceSoon()
{
	if (published)
		passTimer->setTimeoutUS(0);
}

void ReimsWlanInterface::service()
{
	if (!published)
		return;
	completeSent();
	// Its own message, from a pass: the family is still inside its request when it asks.
	if (joinAborted) {
		joinAborted = false;
		tell(kRwlnJoinAborted, nullptr, 0);
	}
#if RWLN_MACOS >= 15
	if (scanEnd.tells())
		onScanDone(RWL_SCAN_OK);
#endif
	// Before the device's events: one may be a link that comes up.
	if (hostLink.ends())
		withdraw();
	if (!device->running()) {
		restartTransmit();
		return;
	}
	clearSecret();
	if (readiness.says(enabled, powered))
		onReady();
	const bool events = takeEvents();
	if (taken) {
		taken = false;
		if (hostLink.up && enabled &&
		    rwlnSameName(takenName, takenLength, network.ssid, network.ssid_length)) {
			if (hostLink.told)
				withdraw();
			announce();
		} else {
			onJoinFailed(RWL_JOIN_FAILED_OTHER); // the host's link went meanwhile
		}
	}
	if (enabled && hostLink.due())
		takeSoon();
#if RWLN_SAYS_CHANNEL
	if (hostLink.saysNoChannel())
		sayChannel(false);
	if (hostLink.saysChannel())
		sayChannel(true);
#endif
	const Frames frames = takeFrames();
	restartTransmit();
	if (device->transmit.broken || device->request.broken || device->receive.broken ||
	    device->event.broken) {
		deviceFailed("the device wrote an index no ring can hold");
		return;
	}
	if (frames == Frames::Dry)
		retryTimer->setTimeoutMS(2);
	// The device interrupts for what comes after these looks at its rings; what is there already
	// is the next pass's.
	if (events || frames == Frames::More || device->event.waitForMore() ||
	    (frames != Frames::Dry && device->receive.waitForMore()))
		serviceSoon();
}

void ReimsWlanInterface::deviceFailed(const char *what)
{
	IOLog("ReimsWlan: Wi-Fi stops: %s\n", what);
	device->stop();
	hostLink.up = false;
	if (hostLink.told)
		withdraw();
	if (joinId != 0 || taken) {
		taken = false;
		onJoinFailed(RWL_JOIN_FAILED_OTHER);
	}
	if (scanId != 0) {
		scanId = 0;
		onScanDone(RWL_SCAN_FAILED);
	}
#if RWLN_MACOS < 15
	if (partDue)
		onScanDone(RWL_SCAN_FAILED);
	heardNetworks->cut();
#endif
}

// True: it left events for the next pass.
bool ReimsWlanInterface::takeEvents()
{
	RwlnConsumer &ring = device->event;
	uint32_t n = 0;
	for (; n < 64 && ring.ready() != 0; n++) {
		uint32_t length = ring.length();
		if (length > sizeof(record))
			length = sizeof(record);
		memcpy(record, device->eventBuffer(ring.slot()), length);
		ring.taken();
		RwlHeader header = {};
		if (length >= sizeof(header))
			memcpy(&header, record, sizeof(header));
		if (header.length < sizeof(header) || header.length > length) {
			badEvent(header.kind, "header");
			continue;
		}
		length = header.length;
		if (header.kind == RWL_EVENT_NETWORK) {
			onNetwork(header, length);
		} else if (header.kind == RWL_EVENT_SCAN_DONE && length >= sizeof(RwlScanDone)) {
			if (header.id != 0 && header.id == scanId) {
				scanId = 0;
				onScanDone(rwlnGet<uint32_t>(record, offsetof(RwlScanDone, status)));
			}
		} else if (header.kind == RWL_EVENT_JOIN_FAILED && length >= sizeof(RwlJoinFailed)) {
			if (header.id != 0 && header.id == joinId)
				onJoinFailed(rwlnGet<uint32_t>(record, offsetof(RwlJoinFailed, reason)));
		} else if (header.kind == RWL_EVENT_LINK) {
			onLink(header, length);
		} else if (header.kind == RWL_EVENT_QUALITY && length >= sizeof(RwlQualityEvent)) {
			onQuality(rwlnGet<RwlQuality>(record, offsetof(RwlQualityEvent, quality)));
		} else if (header.kind == RWL_EVENT_READY) {
			onReady();
		} else {
			badEvent(header.kind, "kind or length");
		}
	}
	if (ring.giveBack())
		device->ring(1u << RWL_RING_EVENT);
	if (n)
		reportSoon();
	return n == 64;
}

void ReimsWlanInterface::tell(uint32_t code, void *data, size_t length)
{
	if (code < sizeof(messageCounts) / sizeof(messageCounts[0]))
		messageCounts[code]++;
#if RWLN_MACOS >= 15
	controller->postMessage(this, code, data, length, true);
#else
	// Two words of what a message says, of those that say how a scan, a join or a link ended.
	uint32_t said[2] = {};
	if (code == kRwlnJoinEnd && data)
		memcpy(said, static_cast<const uint8_t *>(data) + 8, sizeof(said));
	else if (code == kRwlnScanDone || code == kRwlnAssociated || code == kRwlnAuthenticated)
		memcpy(said, data, length < sizeof(said) ? length : sizeof(said));
	noted('m', code, said[0], said[1]);
#if RWLN_SKYWALK
	// The interface's: the controller's own does nothing here but write to the log.
	super::postMessage(code, data, length, true);
#else
	postMessage(code, data, length);
#endif
#endif
}

#if RWLN_MACOS < 15
#if RWLN_SKYWALK
IOReturn ReimsWlanInterface::postMessage(uint32_t code, void *data, unsigned long length, bool wait)
{
	noted('f', code);
	return super::postMessage(code, data, length, wait);
}
#endif

void ReimsWlanInterface::noted(char what, uint32_t number, uint32_t first, uint32_t second)
{
	const uint32_t i = __atomic_fetch_add(&orderCount, 1, __ATOMIC_RELAXED) % kOrder;
	order[i] = {uptimeMs(), number, first, second, what};
}
#endif

void ReimsWlanInterface::badEvent(uint32_t kind, const char *why)
{
	counters.badEvents++;
	counters.badKind = kind;
	counters.badWhy = why;
}

void ReimsWlanInterface::onNetwork(const RwlHeader &header, uint32_t length)
{
	if (length < sizeof(RwlNetworkEvent)) {
		badEvent(header.kind, "length");
		return;
	}
	const auto found = rwlnGet<RwlNetwork>(record, offsetof(RwlNetworkEvent, network));
	if (header.id == 0 || header.id != scanId)
		return; // a scan that ended
	const auto behind = length - static_cast<uint32_t>(sizeof(RwlNetworkEvent));
	if (const char *const fault = rwlnNetworkFault(found, behind)) {
		if (found.band == RWL_BAND_6)
			counters.sixGhz++; // no fault of the device's: macOS is told of no such channel
		else
			badEvent(header.kind, fault);
		return;
	}
	counters.networks++;
#if RWLN_MACOS < 15
	heardNetworks->put(found, record + sizeof(RwlNetworkEvent));
#else
	tell(kRwlnScanResult, message, rwlnPutBeacon(message, found, record + sizeof(RwlNetworkEvent)));
#endif
}

void ReimsWlanInterface::onScanDone(uint32_t status)
{
	scanTimer->cancelTimeout();
#if RWLN_MACOS < 15
	if (partDue)
		heardNetworks->again();
	else
		heardNetworks->ends(status == RWL_SCAN_OK, uptimeMs());
	partDue = false;
#endif
#if RWLN_SKYWALK
	uint32_t failed = status == RWL_SCAN_OK ? 0 : 1;
	tell(kRwlnScanDone, &failed, sizeof(failed));
#else
	tell(kRwlnScanDone, nullptr, 0);
#endif
	reportSoon();
}

void ReimsWlanInterface::onJoinFailed(uint32_t reason)
{
	joinId = 0;
	joinTimer->cancelTimeout();
	counters.joinsFailed++;
#if RWLN_MACOS < 15
	joinStatus = rwlnJoinStatus(reason);
#endif
	rwlnTellJoinFailed(joinAt, reason, [this](uint32_t code, void *data, size_t length) {
		tell(code, data, length);
	});
	reportSoon();
}

void ReimsWlanInterface::onLink(const RwlHeader &header, uint32_t length)
{
	if (length < sizeof(RwlLink)) {
		badEvent(header.kind, "length");
		return;
	}
	if (rwlnGet<uint32_t>(record, offsetof(RwlLink, up)) == 0) {
		hostLink.up = false;
		if (hostLink.told)
			withdraw();
		return;
	}
	auto now = rwlnGet<RwlNetwork>(record, offsetof(RwlLink, network));
	const char *fault = rwlnNetworkFault(now, length - static_cast<uint32_t>(sizeof(RwlLink)));
	if (!fault && now.ssid_length == 0)
		fault = "no name";
	if (fault) {
		badEvent(header.kind, fault);
		return;
	}
	const bool answers = header.id != 0 && header.id == joinId;
	if (answers) {
		joinId = 0;
		joinTimer->cancelTimeout();
		counters.joined++;
	} else {
		counters.unasked++;
	}
	const bool elsewhere = hostLink.movesTo(now.bssid);
	// Another network, or the answer to a join of the same one: macOS waits for a join's messages.
	if (hostLink.stays(answers, rwlnSameName(now.ssid, now.ssid_length, network.ssid,
	                                         network.ssid_length))) {
		// It keeps the access point it joined, which to it is on another channel now.
		if (elsewhere)
			counters.moves++;
		memcpy(now.bssid, network.bssid, 6);
	} else if (hostLink.told) {
#if RWLN_MACOS < 15
		hostLink.parted |= answers; // macOS left it by joining another
#endif
		withdraw();
	}
#if RWLN_TELLS_MOVES || RWLN_SAYS_CHANNEL
	uint8_t was[kRwlnChannelSize], is[kRwlnChannelSize];
	rwlnPutChannel(was, network);
	rwlnPutChannel(is, now);
#endif
	IOLockLock(linkLock);
	network = now;
	memcpy(elements, record + sizeof(RwlLink), now.elements_length);
	IOLockUnlock(linkLock);
	// macOS asks for the channel as the link comes up, and AWDL plans by it from then on.
#if RWLN_TELLS_MOVES
	if (hostLink.told && memcmp(was, is, sizeof(is)) != 0)
		tell(kRwlnChannelMoved, is, sizeof(is));
#elif RWLN_SAYS_CHANNEL
	if (memcmp(was, is, sizeof(is)) != 0)
		hostLink.channelMoved();
#endif
	quality = rwlnGet<RwlQuality>(record, offsetof(RwlLink, quality));
	hostLink.came(answers);
	takeDue = false; // a try that is far off gives way to one that comes soon
	if (hostLink.told)
		setMeasure(rwlnLinkMeasure(quality.signal));
	if (answers && enabled && hostLink.due())
		announce();
	// Else service() has macOS ask for it, once the data path is up.
}

void ReimsWlanInterface::takeSoon()
{
	if (!hasWayToFamily() || takeDue || taking || !published || !powered || joinId != 0)
		return;
	if (const uint32_t ms = hostLink.ask()) {
#if RWLN_MACOS == 15
		heardOf = false;
#endif
		takeIn(ms);
	}
}

void ReimsWlanInterface::takeIn(uint32_t ms)
{
	takeDue = true;
	takeAt = uptimeMs() + ms;
	uint64_t at = 0;
	clock_interval_to_deadline(ms, kMillisecondScale, &at);
	thread_call_enter_delayed(takeCall, at);
}

#if RWLN_MACOS >= 15
// The request is made with the queue's gate held, and never on the queue's own thread, so this runs
// on one of its own. The call may take up to 50 s, with the gate let go meanwhile: what macOS makes
// of it, setWCL_ASSOCIATE(), comes during it on another thread, or after it. So nothing read before
// the request holds after it.
void ReimsWlanInterface::takeLink()
{
	asked([this] {
		if (uptimeMs() < takeAt)
			return kIOReturnSuccess; // put off while this waited for the gate
		takeDue = false;
		if (routing) {
			takeIn(kTakenMs); // the last request is still under way, on another thread
			return kIOReturnSuccess;
		}
		if (taking) {
			// macOS took the last request and never asked.
			taking = false;
			if (hostLink.ask() == 0)
				return kIOReturnSuccess;
		}
		if (!published || !hostLink.due() || !enabled || !powered || taken || joinId != 0)
			return kIOReturnSuccess;
		// macOS joins only a network it has heard of, so it hears of this one first. It may have it
		// by another access point alone, so every other try goes by the name.
#if RWLN_MACOS >= 26
		tell(kRwlnScanResult, heard, rwlnPutBeacon(heard, network, elements));
#else
		// macOS 15 drops a scan's result while no scan runs, and its first scan comes a minute after
		// Wi-Fi came on where it has no network saved: each request before that was refused, and
		// there are only so many. So the network is told of as one heard outside a scan, which macOS
		// keeps at any time, and ahead of the request, which may overtake a message. The request ends
		// a scan that runs, so it waits for one.
		if (!heardOf || scanId != 0) {
			if (!heardOf)
				tell(kRwlnHeard, heard, rwlnPutBeacon(heard, network, elements));
			heardOf = true;
			takeIn(kHeardMs);
			return kIOReturnSuccess;
		}
		heardOf = false;
#endif
		rwlnPutAssociate(associate, network, elements, station, (hostLink.asked & 1) != 0);
		taking = true;
		counters.takes++;
		routing = true;
		const uint64_t since = uptimeMs();
		const IOReturn result =
		    hasWayToFamily()
		        ? rwlnRouteToFamily(this, kSetRequest, kAssociate, associate, sizeof(associate))
		        : kNobodyTook;
		routing = false;
		const uint64_t waited = uptimeMs() - since;
		if (waited > counters.takeWaited)
			counters.takeWaited = static_cast<uint32_t>(waited);
		// On macOS 15 the last refusal stays, which nothing else tells of.
		if (RWLN_MACOS >= 26 || result != kIOReturnSuccess)
			counters.takeResult = static_cast<uint32_t>(result);
		if (result != kIOReturnSuccess)
			counters.takesRefused++;
		reportSoon();
		// A 0 does not say that macOS will ask: only its asking does.
		if (!published || hostLink.told || taken || !taking)
			return kIOReturnSuccess;
		if (result == kIOReturnSuccess) {
			takeIn(kTakenMs); // looks again whether macOS asked
		} else {
			taking = false;
			takeSoon();
		}
		return kIOReturnSuccess;
	});
}
#else
// macOS 14 takes a link that came up by itself, so the host's is told of as one of the driver's.
void ReimsWlanInterface::takeLink()
{
	asked([this] {
		if (uptimeMs() < takeAt)
			return kIOReturnSuccess; // put off while this waited for the gate
		takeDue = false;
		if (published && hostLink.due() && enabled && powered && joinId == 0) {
			announce();
#if RWLN_SAYS_CHANNEL
			serviceSoon();
#endif
		}
		return kIOReturnSuccess;
	});
}
#endif

// The link's state in the family's own numbers, 1 down and 2 up.
inline void ReimsWlanInterface::setState(bool up)
{
#if RWLN_MACOS < 15
	noted(up ? 'u' : 'd', 0);
#endif
	const auto state = static_cast<IO80211LinkState>(up ? 2 : 1);
#if RWLN_MACOS >= 26
	setLinkState(state, 0, false, 0, 0);
#elif RWLN_MACOS == 15
	setLinkState(state, 0, false, 0);
#elif RWLN_MACOS == 14
	setLinkState(state, rwlnLinkReason(up, hostLink.parted), false, 0);
#else
	setLinkState(state, rwlnLinkReason(up, hostLink.parted));
#endif
}

// The messages a join of the network leaves macOS with, whoever joined it: the network as a scan
// finds it, the link up, and the join's steps done. macOS then asks for the network joined.
void ReimsWlanInterface::announce()
{
	// Ahead of the rest: macOS asks for the network joined (getWCL_BSS_INFO) as the link comes up.
	hostLink.tells(uptimeMs());
	taking = false;
	counters.linkUps++;
	qualityAt = uptimeMs();
#if RWLN_TELLS_ACCESS_POINT
	// AWDL looks for the network's channel as the link comes up, and asks for it (getCHANNEL) only
	// where the interface has an access point.
	uint8_t accessPoint[6];
	memcpy(accessPoint, network.bssid, sizeof(accessPoint));
	setCurrentApAddress(reinterpret_cast<ether_addr *>(accessPoint));
#endif
	controller->setLinkStatus(kIONetworkLinkValid | kIONetworkLinkActive,
	                          controller->getSelectedMedium(), quality.transmit_kbps * 1000ull);
	setState(true);
#if RWLN_MACOS < 15
	joinStatus = 0;
	// macOS 14 has no word of its own for a link it took.
	if (hostLink.taken())
		counters.hosts++;
	device->link(true);
#endif
	rwlnTellJoined(message, network, elements, [this](uint32_t code, void *data, size_t length) {
		tell(code, data, length);
	});
	setMeasure(rwlnLinkMeasure(quality.signal));
	reportSoon();
}

#if RWLN_SAYS_CHANNEL
// AWDL asks for the channel (getCHANNEL) at a number the family did not have.
void ReimsWlanInterface::sayChannel(bool there)
{
	alignas(4) uint8_t is[kRwlnChannelSize] = {};
	if (there)
		rwlnPutChannel(is, network);
	else
		rwlnPut<uint32_t>(is, 0, 1);
	controller->setInfraChannel(reinterpret_cast<apple80211_channel *>(is));
#if RWLN_MACOS == 14
	// Its family sends AWDL that as a message through the controller, which passes on none. AWDL gets
	// it from awdl0, and then reads the channel said above. A link's end it reads by itself.
	if (there)
		controller->tellAwdlChannel(is);
#endif
}
#endif

void ReimsWlanInterface::withdraw()
{
	hostLink.ended();
	device->link(false);
	counters.linkDowns++;
#if RWLN_TELLS_ACCESS_POINT
	setCurrentApAddress(nullptr); // an address of zeros would count as one
#endif
	controller->setLinkStatus(kIONetworkLinkValid, nullptr, 0);
	setState(false);
#if RWLN_MACOS >= 15
	uint8_t data[kRwlnLinkStatusSize];
	rwlnPutLinkStatus(data, network.bssid, false);
	tell(kRwlnLinkStatus, data, sizeof(data));
#endif
	setMeasure(-1);
	reportSoon();
}

// Notes the login session at the console, and a sleep and a wake, for the registry. Looked at with
// each report and each word of the link's quality, so within seconds of a login, and as macOS leaves.
void ReimsWlanInterface::lookAtConsole()
{
	const uint32_t id = consoleSession();
	if (id != console)
		happened(id == 0 ? 'n' : id & 1 ? 'd' : 'c');
	console = id;
	const uint64_t word = __atomic_load_n(&sleepWord, __ATOMIC_ACQUIRE);
	if (word == sleepSeen)
		return;
	sleepSeen = word;
	happened(word & 1 ? 'w' : 'z');
}

void ReimsWlanInterface::happened(char what)
{
	times[timesCount % kTimes] = {what, uptimeMs()};
	timesCount++;
}

void ReimsWlanInterface::onQuality(const RwlQuality &now)
{
	if (!hostLink.up)
		return;
	lookAtConsole();
	quality = now;
	IOLockLock(linkLock);
	network.signal = now.signal;
	network.noise = now.noise;
	IOLockUnlock(linkLock);
	if (!hostLink.told)
		return;
#if RWLN_MACOS >= 26
	// These keep a link macOS 26 would end for the beacons it missed. macOS 15 counts none: it asks
	// for the network joined every 5 s, and ends a link only once it had no answer for 60 s. It takes
	// the quality in another layout too, which is not written here.
	const uint64_t at = uptimeMs();
	const uint32_t beacons = rwlnBeaconsIn(at - qualityAt, network.beacon_interval);
	qualityAt = at;
	rwlnPutBeacons(message, beacons);
	tell(kRwlnBeacons, message, kRwlnBeaconsSize);
	rwlnPutLinkQuality(message, now.signal, now.noise, beacons, qualityCount++, counters.received);
	tell(kRwlnLinkQuality, message, kRwlnLinkQualitySize);
#endif
	setMeasure(rwlnLinkMeasure(now.signal));
}

// The network stack's measure, without which macOS's push service takes the link for a bad one.
void ReimsWlanInterface::setMeasure(int now)
{
	if (now == lastMeasure)
		return;
	lastMeasure = now;
	setLQM(static_cast<uint64_t>(static_cast<int64_t>(now)));
}

// The adapter is there and its firmware up. Without it macOS has an adapter with no driver: it
// neither joins the networks it knows nor asks for the station's address.
void ReimsWlanInterface::onReady()
{
	counters.readies++;
	uint8_t available[kRwlnAvailableSize];
	rwlnPutAvailable(available);
	tell(kRwlnDriverAvailable, available, sizeof(available));
	uint32_t ready = 1;
	tell(kRwlnInterfacesReady, &ready, sizeof(ready));
}

// --- The requests' way to the device ------------------------------------------------------------

uint32_t ReimsWlanInterface::nextId()
{
	if (++lastId == 0)
		lastId = 1;
	return lastId;
}

bool ReimsWlanInterface::post(void *request, uint32_t kind, uint32_t length, uint32_t id)
{
	RwlnProducer &ring = device->request;
	if (!published || !device->running() || ring.room() == 0)
		return false;
	const RwlHeader header = {kind, length, id, 0};
	memcpy(request, &header, sizeof(header));
	memcpy(device->requestBuffer(ring.slot()), request, length);
	ring.filled(length);
	if (ring.publish())
		device->ring(1u << RWL_RING_REQUEST);
	reportSoon();
	return true;
}

bool ReimsWlanInterface::postBare(uint32_t kind, uint32_t id)
{
	RwlHeader request = {};
	return post(&request, kind, sizeof(request), id);
}

void ReimsWlanInterface::postPower()
{
	RwlPower request = {};
	request.on = !powered ? 0 : kRwlnSixGhz ? 1 | RWL_POWER_SIX : 1;
	post(&request, RWL_REQUEST_POWER, sizeof(request), 0);
}

bool ReimsWlanInterface::postAddress()
{
	RwlAddress request = {};
	memcpy(request.address, station, 6);
	return post(&request, RWL_REQUEST_ADDRESS, sizeof(request), 0);
}

// A join, whose key stays in memory no longer than it must: the caller's copy goes at once, and
// the ring's once the device took it.
bool ReimsWlanInterface::postJoin(RwlJoin &join)
{
	clearSecret();
	const uint32_t slot = device->request.next;
	const uint32_t id = nextId();
	const bool posted = !secretKept && post(&join, RWL_REQUEST_JOIN, sizeof(join), id);
	memcpy(joinAt, join.bssid, 6);
	rwlnClear(&join, sizeof(join));
	if (!posted)
		return false;
	secretSlot = slot;
	secretKept = true;
	joinId = id;
	joinTimer->setTimeoutMS(kJoinMs);
	counters.joins++;
	joinAborted = false;
	if (device->request.waitUntilPast(slot))
		clearSecret();
	return true;
}

void ReimsWlanInterface::clearSecret()
{
	if (!secretKept || !device->request.isPast(secretSlot))
		return;
	// Not 0: `device->request.count`, as a secret went into a slot of the ring.
	rwlnClear(device->requestBuffer(secretSlot % device->request.count), sizeof(RwlJoin));
	secretKept = false;
}

void ReimsWlanInterface::setPower(bool on)
{
	const bool came = on && !powered;
	powered = on; // also for a device not started yet, which is told as it starts
	gated([this, on, came] {
		if (!published)
			return kIOReturnSuccess;
		if (on && !device->running())
			startDevice(); // which passes the power on
		else
			postPower();
		if (came) {
			readiness.again();
			serviceSoon();
		}
		return kIOReturnSuccess;
	});
}

// The address macOS gives the station: before a join, one of its own for that network.
#if RWLN_MACOS >= 15
#if RWLN_MACOS >= 26
IOReturn ReimsWlanInterface::setMacAddress(mloAddrArray &wanted) // its first is the station's
#else
IOReturn ReimsWlanInterface::setMacAddress(ether_addr &wanted)
#endif
{
	uint8_t address[6];
	memcpy(address, &wanted, 6);
	if (!stationAddress(address))
		return kIOReturnBadArgument;
	return gated([this, &address]() -> IOReturn {
		memcpy(station, address, 6);
		// Not permitted is the one refusal a join goes on from.
		return postAddress() ? kIOReturnSuccess : kIOReturnNotPermitted;
	});
}

#endif

#if RWLN_SKYWALK
// macOS also sets the interface's address past setMacAddress, and macOS 14 only so.
IOReturn ReimsWlanInterface::processBSDCommand(__ifnet *netif, uint32_t command, void *data)
{
	const IOReturn result = super::processBSDCommand(netif, command, data);
	if (command == SIOCSIFLLADDR && netif)
		followAddress(netif);
	return result;
}
#endif // RWLN_SKYWALK; the other kind is in ReimsWlanEthernet.cpp

void ReimsWlanInterface::followAddress(__ifnet *netif)
{
	uint8_t address[6];
	if (ifnet_lladdr_copy_bytes(reinterpret_cast<ifnet_t>(netif), address, sizeof(address)) != 0 ||
	    !stationAddress(address))
		return;
	gated([this, &address] {
		if (memcmp(station, address, 6) != 0) {
			memcpy(station, address, 6);
			postAddress();
		}
		return kIOReturnSuccess;
	});
}

// --- The registry's counters --------------------------------------------------------------------

// Outside the gate, as what reads for macOS's family does not wait for it.
void ReimsWlanInterface::reportSoon()
{
	if (__atomic_load_n(&published, __ATOMIC_ACQUIRE) &&
	    !__atomic_exchange_n(&reporting, true, __ATOMIC_RELAXED))
		reportTimer->setTimeoutMS(1000);
}

void ReimsWlanInterface::counted(uint32_t request)
{
	requestCounts[request]++;
#if RWLN_MACOS < 15
	// What macOS wants done, and each network it takes of a scan; the rest it asks all the time.
#define RWLN_DOES(kind, method, argument) #method[0] == 's',
	static constexpr bool kDoes[] = {RWLN_REQUESTS(RWLN_DOES)};
#undef RWLN_DOES
	if (kDoes[request])
		noted('r', request);
#endif
	reportSoon();
}

#if RWLN_MACOS < 15
// In ms since the start, as "Times": the requests to do something (r) by their names, a leave's
// with its reason (l), a scan's type, its number of channels with the first of them, and the length
// of its name (s), the messages the driver posts (m) with two of their words, those the family posts
// by itself (f), and the link's state set to up (u) and down (d).
void ReimsWlanInterface::reportOrder()
{
#define RWLN_NAME(kind, method, argument) #method,
	static const char *const kNames[] = {RWLN_REQUESTS(RWLN_NAME)};
#undef RWLN_NAME
	constexpr size_t kSize = 16384;
	auto *text = static_cast<char *>(IOMallocZero(kSize));
	if (!text)
		return;
	const uint32_t count = __atomic_load_n(&orderCount, __ATOMIC_RELAXED);
	size_t at = static_cast<size_t>(
	    snprintf(text, kSize, "reporter-asked %u noted %u ", controller->reporterAsked, count));
	for (uint32_t i = count > kOrder ? count - kOrder : 0; i < count && at + 96 < kSize; i++) {
		const auto &one = order[i % kOrder];
		int put;
		if (one.what == 'r')
			put = snprintf(text + at, kSize - at, "%llu r %s, ", one.at, kNames[one.number]);
		else
			put = snprintf(text + at, kSize - at, "%llu %c 0x%x %x %x, ", one.at, one.what, one.number,
			               one.first, one.second);
		at += static_cast<size_t>(put);
	}
	setProperty("Order", text);
	IOFree(text, kSize);
}
#endif

// What a harness reads with ioreg: counts and states, never a name, an address or a key.
void ReimsWlanInterface::report()
{
	__atomic_store_n(&reporting, false, __ATOMIC_RELAXED);
	controller->reportRefused();
	lookAtConsole();
#if RWLN_MACOS < 15
	reportOrder();
#endif
#if !RWLN_SKYWALK
	tellUntilPower();
#endif
	constexpr size_t kSize = 4096;
	auto *text = static_cast<char *>(IOMallocZero(kSize));
	if (!text)
		return;
	const Counters &c = counters;
	snprintf(text, kSize, "published %u enabled %u powered %u device %u host-link %u told %u",
	         published, enabled, powered, device->running(), hostLink.up, hostLink.told);
	setProperty("State", text);
	snprintf(text, kSize,
	         "scans %u networks %u joins %u joined %u failed %u leaves %u unasked %u hosts %u moves %u "
	         "ups %u downs %u "
	         "family-ups %u family-downs %u readies %u six-ghz %u bad %u (last %u: %s)",
	         c.scans, c.networks, c.joins, c.joined, c.joinsFailed, c.leaves, c.unasked, c.hosts,
	         c.moves, c.linkUps, c.linkDowns, c.familyLinkUp, c.familyLinkDown, c.readies,
	         c.sixGhz, c.badEvents, c.badKind, c.badWhy ? c.badWhy : "none");
	setProperty("Station", text);
	snprintf(text, kSize, "sent %u dropped %u received %u refused %u dry %u interrupts %u", c.sent,
	         c.dropped, c.received, c.refusedFrames, c.dry, c.interrupts);
	setProperty("Frames", text);
	// In which form macOS hands over a key, how many requests to join this driver has no word for, and
	// the kinds of security and the cipher the last of either named.
	snprintf(text, kSize, "open %u master-key %u password %u unread %u last-security 0x%x last-cipher %u",
	         c.keys[RWL_KEY_NONE], c.keys[RWL_KEY_PMK], c.keys[RWL_KEY_PASSWORD], c.unreadJoins,
	         c.askedSecurity, c.askedCipher);
	setProperty("Keys", text);
	snprintf(text, kSize,
	         "way-in %u tries %u refused %u last 0x%x waited-ms %u asked-by-macOS %u due %u waiting %u "
	         "spared %u",
	         hasWayToFamily(), c.takes, c.takesRefused, c.takeResult,
	         c.takeWaited, c.takesAsked, takeDue, taking, hostLink.spared);
	setProperty("Host link", text);
	// The last of them, oldest first, in ms since the start: the console without a session (n), with
	// one (c), with its login done (d), a way to sleep (z), a wake (w), and macOS's leaves, answered
	// with the link again (s) or passed on (l).
	size_t put = 0;
	text[0] = 0;
	for (uint32_t i = timesCount > kTimes ? timesCount - kTimes : 0; i < timesCount; i++)
		put += static_cast<size_t>(snprintf(text + put, kSize - put, "%c %llu ", times[i % kTimes].what,
		                                    times[i % kTimes].at));
	setProperty("Times", text);
#if RWLN_MACOS >= 26
	// What it said with the last of those leaves, oldest first: the codes, without the address.
	put = 0;
	text[0] = 0;
	for (uint32_t i = leavesCount > kLeaves ? leavesCount - kLeaves : 0; i < leavesCount; i++) {
		for (const uint8_t byte : leaves[i % kLeaves])
			put += static_cast<size_t>(snprintf(text + put, kSize - put, "%02x", byte));
		put += static_cast<size_t>(snprintf(text + put, kSize - put, " "));
	}
	setProperty("Leaves", text);
#endif
	size_t at = 0;
	text[0] = 0;
	for (uint32_t i = 0; i < 0x100 && at + 24 < kSize; i++)
		if (messageCounts[i])
			at += static_cast<size_t>(snprintf(text + at, kSize - at, "0x%x:%u ", i, messageCounts[i]));
	setProperty("Messages", text);
#define RWLN_NAME(kind, method, argument) #method,
	static const char *const kNames[] = {RWLN_REQUESTS(RWLN_NAME)};
#undef RWLN_NAME
	at = 0;
	text[0] = 0;
	for (uint32_t i = 0; i < kRwlnRequests && at + 64 < kSize; i++)
		if (requestCounts[i])
			at += static_cast<size_t>(
			    snprintf(text + at, kSize - at, "%s:%u ", kNames[i], requestCounts[i]));
	setProperty("Requests", text);
	IOFree(text, kSize);
}
