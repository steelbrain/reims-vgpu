/*
 * The controller and the interface's data path on macOS 13, 12 and 11, where a Wi-Fi driver of this
 * kind is a network driver as IOKit has them (abi/macos13): the frames are mbufs, which macOS sends
 * from an output queue and is given by inputPacket(), and its requests come by number to one method
 * of the controller. The rest is the same as on the later releases: the device's side, the link and
 * what each request is answered (ReimsWlanInterface.cpp, ReimsWlanRequests.cpp).
 *
 * One gate holds here too, the family's own work loop's: the output queue takes it for each frame,
 * and the interface's timers and gated() use it.
 */

#include "ReimsWlan.hpp"

#include "ReimsWlanAwdl.hpp"
#include "ReimsWlanInterface.hpp"
#include "RwlnBlocks.hpp"
#include "RwlnBuild.hpp"
#include "RwlnPayloads.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/network/IOGatedOutputQueue.h>
#include <IOKit/network/IONetworkMedium.h>
#include <libkern/version.h>
#include <net/ethernet.h>
#include <net/if.h>
#include <string.h>
#include <sys/kpi_mbuf.h>
#include <sys/sockio.h>

// The family's work loop, which its controller looks for. Only its maker is called by name.
class IO80211WorkLoop {
public:
	static IO80211WorkLoop *workLoop();
};

#define super IO80211Controller
OSDefineMetaClassAndStructors(ReimsWlan, IO80211Controller)

namespace {

// On the device, the macOS the kext did not start on.
#if RWLN_AWDL
const char kRefused[] = "ReimsWlanAwdlUnknownKernel";
#define RWLN_WITHOUT "AWDL" // the kext without it takes the device then
#else
const char kRefused[] = "ReimsWlanUnknownKernel";
#define RWLN_WITHOUT "Wi-Fi"
#endif
constexpr uint32_t kSendDepth = 512;

// The requests the controller answers itself, by their numbers.
enum : int {
	kPower = 0x13,
	kDriverVersion = 0x2b,
	kHardwareVersion = 0x2c,
	kCountry = 0x33,
	kMakeInterface = 0x5e,
};

IOReturn putVersion(void *data, const char *text)
{
	const size_t length = strlen(text);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint16_t>(data, 4, static_cast<uint16_t>(length));
	memcpy(static_cast<uint8_t *>(data) + 6, text, length + 1);
	return kIOReturnSuccess;
}

} // namespace

// --- The controller -----------------------------------------------------------------------------

IOService *ReimsWlan::probe(IOService *provider, SInt32 *score)
{
	if (!rwlnKernelKnown(version)) {
		// In the registry too, where Graft's own refusals are.
		provider->setProperty(kRefused, version);
		IOLog("ReimsWlan: no " RWLN_WITHOUT " on this macOS, whose Wi-Fi classes the kext does not know: %s\n",
		      version);
		// The kext without AWDL says it for both.
		IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
		if (!RWLN_AWDL && pci)
			rwlnTell(pci, RWL_DRIVER_NO_TYPES);
		return nullptr;
	}
	return super::probe(provider, score) ? this : nullptr;
}

bool ReimsWlan::start(IOService *provider)
{
	IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
	if (!pci)
		return false;
	country[0] = 'X'; // no country: "XZ"
	country[1] = 'Z';
	if (const char *what = device.open(pci)) {
		IOLog("ReimsWlan: the device is not started: %s\n", what);
		device.close();
		return false;
	}
	// It makes the work loop and the output queue, by the methods below.
	if (!super::start(provider)) {
		IOLog("ReimsWlan: not started: macOS's Wi-Fi family refused the adapter\n");
		device.close();
		return false;
	}
	OSDictionary *media = OSDictionary::withCapacity(1);
	IONetworkMedium *automatic = IONetworkMedium::medium(kIOMediumIEEE80211Auto, 0);
	const bool medium = media && automatic && IONetworkMedium::addMedium(media, automatic) &&
	                    publishMediumDictionary(media) && setCurrentMedium(automatic) &&
	                    setSelectedMedium(automatic);
	OSSafeReleaseNULL(automatic);
	OSSafeReleaseNULL(media);
	setLinkStatus(kIONetworkLinkValid);
	IONetworkInterface *made = nullptr;
	if (medium && attachInterface(&made, false)) {
		interface = OSDynamicCast(ReimsWlanInterface, made);
		// Its own requests come as it is registered.
		if (interface && interface->publish())
			made->registerService();
		else
			dropInterface();
	}
	registerService();
	if (interface)
		device.tellStarted();
	else
		// The adapter stays, with no interface; the device stays stopped.
		IOLog("ReimsWlan: macOS has no Wi-Fi interface: %s\n",
		      medium ? "it was not taken" : "there is no medium");
	return true;
}

void ReimsWlan::dropInterface()
{
	ReimsWlanInterface *gone = interface;
	interface = nullptr;
	if (!gone)
		return;
	detachInterface(static_cast<IONetworkInterface *>(gone), true);
	gone->release();
}

void ReimsWlan::stop(IOService *provider)
{
#if RWLN_AWDL
	stopAwdl();
#endif
	device.stop();
	dropInterface();
	super::stop(provider);
}

void ReimsWlan::free()
{
	device.close();
	if (loop) {
		loop->release();
		loop = nullptr;
	}
	super::free();
}

bool ReimsWlan::createWorkLoop()
{
	if (!loop)
		loop = reinterpret_cast<IOWorkLoop *>(IO80211WorkLoop::workLoop());
	return loop != nullptr;
}

IOWorkLoop *ReimsWlan::getWorkLoop() const { return loop; }

IONetworkInterface *ReimsWlan::createInterface()
{
	return ReimsWlanInterface::withController(this, &device);
}

IOOutputQueue *ReimsWlan::createOutputQueue()
{
	return IOGatedOutputQueue::withTarget(this, getWorkLoop(), kSendDepth);
}

IOReturn ReimsWlan::enable(IONetworkInterface *which)
{
	const IOReturn result = super::enable(which);
	if (interface && which == interface) {
		interface->setEnabled(true);
		if (IOOutputQueue *const queue = getOutputQueue()) {
			queue->setCapacity(kSendDepth);
			queue->start();
		}
	}
	return result;
}

IOReturn ReimsWlan::disable(IONetworkInterface *which)
{
	if (interface && which == interface) {
		if (IOOutputQueue *const queue = getOutputQueue()) {
			queue->stop();
			queue->setCapacity(0);
			queue->flush();
		}
		interface->setEnabled(false);
	}
	return super::disable(which);
}

UInt32 ReimsWlan::outputPacket(mbuf_t frame, void *)
{
	const UInt32 result = interface ? interface->send(frame) : UInt32(kIOReturnOutputDropped);
	if (result != UInt32(kIOReturnOutputStall)) // a frame that stalls stays the queue's
		freePacket(frame);
	return result;
}

IOReturn ReimsWlan::getHardwareAddress(IOEthernetAddress *address)
{
	if (!address)
		return kIOReturnBadArgument;
	memcpy(address, device.address(), sizeof(*address));
	return kIOReturnSuccess;
}

IOReturn ReimsWlan::setHardwareAddress(const IOEthernetAddress *address)
{
	return address && interface && interface->setAddress(address->bytes) ? kIOReturnSuccess
	                                                                     : kIOReturnBadArgument;
}

// The host's card takes every frame that is for the guest.
IOReturn ReimsWlan::setPromiscuousMode(bool) { return kIOReturnSuccess; }
IOReturn ReimsWlan::setMulticastMode(bool) { return kIOReturnSuccess; }
IOReturn ReimsWlan::setMulticastList(IOEthernetAddress *, UInt32) { return kIOReturnSuccess; }

IOReturn ReimsWlan::selectMedium(const IONetworkMedium *medium)
{
	if (!medium || medium->getType() != kIOMediumIEEE80211Auto)
		return kIOReturnUnsupported;
	return setSelectedMedium(medium) ? kIOReturnSuccess : kIOReturnError;
}

const OSString *ReimsWlan::newVendorString() const { return OSString::withCString("Reims"); }
const OSString *ReimsWlan::newModelString() const { return OSString::withCString("ReimsWlan"); }

// --- macOS's requests ---------------------------------------------------------------------------

// A caller's block holds what this release has of the data and no more, and some are on a stack: the
// answer is made in a block of the kext's own, and as much as the caller has room for is copied.
IOReturn ReimsWlan::apple80211Request(uint32_t command, int number, IO80211Interface *, void *data)
{
	// The two commands of an interface's ioctl for Wi-Fi: 'i' 200 sets, 'i' 201 gets.
	const bool set = (command & 0xff) == 200;
	const RwlnBlock *const block = rwlnBlock(number, set);
	if (!block) {
		refuse(number, set);
		return EOPNOTSUPP;
	}
	if (!data && !block->bare)
		return EINVAL;
	if (data && !rwlnInKernel(data)) { // a program's, which stops the machine if it is written here
		refuse(number, set);
		return EFAULT;
	}
	const size_t size = set ? block->set : block->get;
	void *const room = IOMallocZero(kRwlnBlockMax);
	if (!room)
		return ENOMEM;
#if RWLN_AWDL
	const bool in = set && number != kMakeInterface; // which has an answer too, and is copied both ways
#else
	const bool in = set;
#endif
	const IOReturn result = rwlnInBlock(data, size, in, room, [this, number, set](void *own) {
		return take(number, set, own);
	});
	if (!powerSet && interface && result != EOPNOTSUPP) // which refuse() lists
		interface->askedBeforePower(number, set, result);
	rwlnClear(room, kRwlnBlockMax); // a request to join has the network's key
	IOFree(room, kRwlnBlockMax);
	if (result == EOPNOTSUPP)
		refuse(number, set);
	return result;
}

IOReturn ReimsWlan::take(int number, bool set, void *data)
{
	switch (number) {
	case kRwlnCapabilities:
		if (set)
			break;
#if RWLN_AWDL
		rwlnPutCapabilities(data, device.awdlOffered(), device.awdlChannels());
#else
		rwlnPutCapabilities(data);
#endif
		return kIOReturnSuccess;
#if RWLN_AWDL
	case kMakeInterface: { // the address it is to have, its kind, and room for the name it got
		auto *const bytes = static_cast<uint8_t *>(data);
		if (!set || rwlnGet<uint32_t>(data, 0x0c) != ReimsWlanAwdl::kInterfaceRole)
			break;
		return rwlnErrnoOf(makeAwdl(bytes + 4, reinterpret_cast<char *>(bytes) + 0x10, 15));
	}
#endif
	case kDriverVersion:
		return set ? EOPNOTSUPP : putVersion(data, "ReimsWlan " BUNDLE_VERSION);
	case kHardwareVersion:
		return set ? EOPNOTSUPP : putVersion(data, "Reims virtual Wi-Fi");
	case kPower:
		if (!set) {
			rwlnPut<uint32_t>(data, 4, 1);
			rwlnPut<uint32_t>(data, 8, power);
		} else {
			const uint32_t want = rwlnGet<uint32_t>(data, 8);
			powerSet = true;
			if (want != power) {
				power = want;
				if (interface)
					interface->setPower(want != 0);
#if RWLN_AWDL
				if (ReimsWlanAwdl *const own = want != 0 ? heldAwdl() : nullptr) {
					own->powered();
					own->release();
				}
#endif
			}
		}
		return kIOReturnSuccess;
	case kCountry: // the host's radio keeps the host's own: macOS's is only remembered
		if (set)
			memcpy(country, static_cast<const uint8_t *>(data) + 4, sizeof(country));
		else
			memcpy(static_cast<uint8_t *>(data) + 4, country, sizeof(country));
		return kIOReturnSuccess;
	default:
		break;
	}
	return rwlnErrnoOf(interface ? interface->answer(number, set, data) : kIOReturnNotReady);
}

void ReimsWlan::refuse(int number, bool set)
{
	if (!powerSet && interface)
		interface->askedBeforePower(number, set, EOPNOTSUPP);
	if (number < 0 || number >= static_cast<int>(kCommands))
		return;
	uint16_t &count = refused[set ? 1 : 0][number];
	if (count != UINT16_MAX)
		count++;
	__atomic_store_n(&refusedChanged, 1, __ATOMIC_RELAXED);
	if (interface)
		interface->reportSoon();
}

void ReimsWlan::reportRefused()
{
	if (!__atomic_exchange_n(&refusedChanged, 0, __ATOMIC_RELAXED))
		return;
	constexpr size_t kSize = 4096;
	auto *text = static_cast<char *>(IOMallocZero(kSize));
	if (!text)
		return;
	size_t at = 0;
	for (uint32_t set = 0; set < 2; set++)
		for (uint32_t c = 0; c < kCommands && at + 24 < kSize; c++)
			if (refused[set][c])
				at += static_cast<size_t>(snprintf(text + at, kSize - at, "%s 0x%x:%u ",
				                                   set ? "set" : "get", c, refused[set][c]));
	setProperty("RefusedCommands", text);
	IOFree(text, kSize);
}

// What the family asks of an adapter by methods it does not export, so that a class of a kext's
// has its own.
IOReturn ReimsWlan::apple80211_ioctl(IO80211Interface *which, __ifnet *netif, unsigned long command,
                                     void *data)
{
	return apple80211_ioctl(which, nullptr, netif, command, data);
}
IOReturn ReimsWlan::monitorModeSetEnabled(IO80211Interface *, bool, uint32_t) { return EOPNOTSUPP; }
IOReturn ReimsWlan::stopDMA() { return kIOReturnSuccess; }
IOReturn ReimsWlan::hardwareOutputQueueDepth(IO80211Interface *) { return 0; }
IOReturn ReimsWlan::performCountryCodeOperation(IO80211Interface *, IO80211CountryCodeOp)
{
	return kIOReturnSuccess;
}
// The host's station has the handshake of a network with a password. The family would start a
// supplicant of its own once the join is asked for, and macOS would take the join for failed.
bool ReimsWlan::useAppleRSNSupplicant(IO80211Interface *) { return false; }
bool ReimsWlan::useAppleRSNSupplicant(IO80211VirtualInterface *) { return false; }
IOReturn ReimsWlan::enableFeature(IO80211FeatureCode, void *) { return kIOReturnUnsupported; }
bool ReimsWlan::requiresExplicitMBufRelease() { return false; }
bool ReimsWlan::flowIdSupported() { return false; }
IOReturn ReimsWlan::getLogPipes(CCPipe **, CCPipe **, CCPipe **) { return kIOReturnUnsupported; }
IOReturn ReimsWlan::enablePacketTimestamping() { return kIOReturnUnsupported; }
IOReturn ReimsWlan::disablePacketTimestamping() { return kIOReturnUnsupported; }
bool ReimsWlan::isAssociatedToMovingNetwork() { return false; }

// --- The interface ------------------------------------------------------------------------------

ReimsWlanInterface *ReimsWlanInterface::withController(ReimsWlan *controller, RwlnDevice *device)
{
	auto *made = OSTypeAlloc(ReimsWlanInterface);
	if (!made)
		return nullptr;
	made->linkLock = IOLockAlloc();
	made->heardNetworks = static_cast<RwlnHeard *>(IOMallocZero(sizeof(RwlnHeard)));
	made->controller = controller;
	made->device = device;
	memcpy(made->station, device->address(), 6);
	if (!made->linkLock || !made->heardNetworks || !made->init(controller)) {
		made->release();
		return nullptr;
	}
	return made;
}

bool ReimsWlanInterface::publish()
{
	queue = controller->getWorkLoop();
	if (queue)
		queue->retain();
	if (!queue || !makeSources()) {
		IOLog("ReimsWlan: no Wi-Fi interface: there is no work loop or timer for it\n");
		unpublish();
		return false;
	}
	rwlnSayGate(this, controller, getWorkLoop());
	// From here on the guest has Wi-Fi, and the device's state says so to the host.
	gated([this] {
		published = true;
		interrupt->enable();
		startDevice();
		return kIOReturnSuccess;
	});
	return true;
}

void ReimsWlanInterface::setEnabled(bool on)
{
	gated([this, on] {
		if (!published || enabled == on)
			return kIOReturnSuccess;
		enabled = on;
		stalled = false;
		if (on)
			serviceSoon(); // a link the host already has is told of now
		reportSoon();
		return kIOReturnSuccess;
	});
}

// A frame to send, on the output queue's way and so with the gate held.
uint32_t ReimsWlanInterface::send(mbuf_t frame)
{
	RwlnProducer &ring = device->transmit;
	const size_t length = mbuf_pkthdr_len(frame);
	// Without a link there is nowhere to send to.
	if (!enabled || !hostLink.told || !device->running() || length < RWL_FRAME_MIN ||
	    length > RWL_FRAME_MAX) {
		counters.dropped++;
		return kIOReturnOutputDropped;
	}
	if (ring.room() == 0) {
		// The queue goes on once the device has taken some, which it interrupts for.
		stalled = true;
		if (ring.waitForRoom())
			serviceSoon();
		return kIOReturnOutputStall;
	}
	if (mbuf_copydata(frame, 0, length, device->transmitBuffer(ring.slot())) != 0) {
		counters.dropped++;
		return kIOReturnOutputDropped;
	}
	ring.filled(static_cast<uint32_t>(length));
	counters.sent++;
	if (ring.publish())
		device->ring(1u << RWL_RING_TRANSMIT);
	return kIOReturnOutputSuccess;
}

void ReimsWlanInterface::completeSent() {} // a frame is copied as it is sent

void ReimsWlanInterface::restartTransmit()
{
	if (!stalled || !enabled)
		return;
	if (hostLink.told && device->running() && device->transmit.room() == 0 &&
	    !device->transmit.waitForRoom())
		return;
	stalled = false;
	if (IOOutputQueue *const waiting = controller->getOutputQueue())
		waiting->service(IOBasicOutputQueue::kServiceAsync);
}

// Gives macOS one frame; false where it has no room for it now. The pass's frames go up together
// (takeFrames).
bool ReimsWlanInterface::deliver(const uint8_t *frame, uint32_t length)
{
	mbuf_t made = controller->allocatePacket(length);
	if (!made)
		return false;
	if (mbuf_copyback(made, 0, length, frame, MBUF_DONTWAIT) != 0) {
		controller->freePacket(made);
		return false;
	}
	inputPacket(made, length, kInputOptionQueuePacket, nullptr);
	counters.received++;
	return true;
}

#if RWLN_MACOS == 13
// The first time macOS starts with the adapter, it names it some seconds after its Wi-Fi service came
// up. The service looks for the interface in the registry as the kernel says that it is attached, and
// never again. It goes by two properties that the family sets only at the end of the attach, a few ms
// later: the service would find no adapter and leave Wi-Fi off until the next start.
IOReturn ReimsWlanInterface::attachToDataLinkLayer(uint32_t options, void *parameter)
{
	static const char kName[] = "IOInterfaceName", kRole[] = "IO80211InterfaceRole";
	char name[IFNAMSIZ];
	snprintf(name, sizeof(name), "%s%u", getNamePrefix(), getUnitNumber());
	setProperty(kName, name);
	setProperty(kRole, "Infrastructure");
	const IOReturn result = IO80211Interface::attachToDataLinkLayer(options, parameter);
	if (result != kIOReturnSuccess) {
		removeProperty(kName);
		removeProperty(kRole);
	}
	return result;
}
#endif

// macOS also sets the interface's address past its Wi-Fi requests.
SInt32 ReimsWlanInterface::performCommand(IONetworkController *of, unsigned long command, void *first,
                                          void *second)
{
	const SInt32 result = IO80211Interface::performCommand(of, command, first, second);
	if (command == SIOCSIFLLADDR && getIfnet())
		followAddress(reinterpret_cast<__ifnet *>(getIfnet()));
	return result;
}

bool ReimsWlanInterface::setAddress(const uint8_t address[6])
{
	if ((address[0] & 1) ||
	    !(address[0] | address[1] | address[2] | address[3] | address[4] | address[5]))
		return false;
	return gated([this, address] {
		memcpy(station, address, 6);
		postAddress();
		return kIOReturnSuccess;
	}) == kIOReturnSuccess;
}

void ReimsWlanInterface::askedBeforePower(int number, bool set, IOReturn result)
{
	noted('q', static_cast<uint32_t>(number), set, static_cast<uint32_t>(result));
	reportSoon();
}

// macOS sets the power of an adapter it has taken in, on or off as it was left, and again where it
// hears that the adapter is there. Until it has, it is told so once a second, for a minute at most: it
// starts to listen some time after the adapter is there.
void ReimsWlanInterface::tellUntilPower()
{
	constexpr uint32_t kTellings = 60;
	if (!published || controller->powerWasSet() || tellings >= kTellings ||
	    __atomic_load_n(&orderCount, __ATOMIC_RELAXED) == 0) // macOS has not asked anything yet
		return;
	tellings++;
	uint8_t available[kRwlnAvailableSize];
	rwlnPutAvailable(available);
	tell(kRwlnDriverAvailable, available, sizeof(available));
	reportSoon();
}

IOReturn ReimsWlanInterface::answer(int number, bool set, void *data)
{
#define RWLN_ANSWER(kind, method, argument, at)                                                    \
	if (number == at && set == (#method[0] == 's'))                                                \
		return method(static_cast<argument>(data));
	RWLN_NUMBERED(RWLN_ANSWER)
#undef RWLN_ANSWER
	return kIOReturnUnsupported;
}
