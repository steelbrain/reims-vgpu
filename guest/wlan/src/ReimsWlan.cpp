// Parts follow WTLWireless. Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026
// thanhnndev and contributors. abi/NOTICE says which parts, and has the licence texts.
#include "ReimsWlan.hpp"

#include "ReimsWlanAwdl.hpp"
#include "ReimsWlanInterface.hpp"
#include "RwlnBuild.hpp"
#include "RwlnGate.hpp"
#include "RwlnPayloads.hpp"
#include "RwlnTypes.hpp"

#include <IOKit/IOCommandGate.h>
#include <IOKit/IOLib.h>
#include <IOKit/network/IONetworkMedium.h>
#include <libkern/version.h>
#include <string.h>

#define super IO80211Controller
OSDefineMetaClassAndStructors(ReimsWlan, IO80211Controller)

namespace {

const char kName[] = "ReimsWlan";
#define TEXT(name) #name
#define TEXT_OF(macro) TEXT(macro)
const char kOwner[] = TEXT_OF(BUNDLE_ID);
#undef TEXT_OF
#undef TEXT
// On the device, the macOS the kext did not start on.
#if RWLN_AWDL
const char kRefused[] = "ReimsWlanAwdlUnknownKernel";
#define RWLN_WITHOUT "AWDL" // the kext without it takes the device then
#else
const char kRefused[] = "ReimsWlanUnknownKernel";
#define RWLN_WITHOUT "Wi-Fi"
#endif
// What an adapter answers for a request it does not take: ENOTSUP's own value.
constexpr int kProhibited = 0x3a;

// corecapture's and the family's objects, whose classes the kext only names (abi/CoreCapture.h).
template <typename T> void drop(T *&object)
{
	if (object)
		reinterpret_cast<OSObject *>(object)->release();
	object = nullptr;
}
bool startCapture(void *service, IOService *owner)
{
	return service && static_cast<IOService *>(service)->start(owner);
}

// The commands the adapter takes. The family asks before it calls a request's handler, so what is
// not here macOS sees as a feature this adapter does not have.
bool taken(int command)
{
	switch (command) {
	case 0x04: // CHANNEL
	case 0x05: // POWERSAVE
	case 0x08: // RATE
	case 0x0c: // CARD_CAPABILITIES
	case 0x0f: // OP_MODE
	case 0x10: // RSSI
	case 0x11: // NOISE, which macOS 15 and later answer by themselves
	case 0x13: // POWER
	case 0x14: // ASSOCIATE, which on macOS 15 and 26 only the driver asks for, for the host's link
	case 0x1b: // SUPPORTED_CHANNELS
	case 0x2b: // DRIVER_VERSION
	case 0x2c: // HARDWARE_VERSION
	case 0x33: // COUNTRY_CODE
	case 0x37: // GUARD_INTERVAL
	case 0x39: // MCS
	case 0xc3: // MCS_VHT
	case 0xfe: // HW_SUPPORTED_CHANNELS
	case 0x15a: // BEACON_INFO
	case 0x167: // HW_ADDR
	case 0x16b: // USB_HOST_NOTIFICATION
	case 0x170: // the station's address
#if RWLN_MACOS >= 15
	case 0x1a9: // WCL_LEAVE_NETWORK
	case 0x1ab: // WCL_LOW_LATENCY_INFO
	case 0x1ac: // WCL_SET_ROAM_LOCK
	case 0x1b1: // WCL_BSS_INFO
	case 0x1b2: // WCL_TRAFFIC_COUNTERS
	case 0x1b3: // WCL_SCAN_ABORT
	case 0x1b5: // WCL_ARP_MODE
	case 0x1b6: // WCL_JOIN_ABORT
	case 0x1b7: // WCL_TRIGGER_CC
	case 0x1b9: // WCL_SCAN_REQ
	case 0x1ba: // WCL_ASSOCIATE
	case 0x1bb: // WCL_QOS_PARAMS
	case 0x1bc: // WCL_LINK_UP_DONE
	case 0x1be: // WCL_SET_SCAN_HOME_AWAY_TIME
	case 0x1c6: // WCL_LINK_STATE_UPDATE
	case 0x1cc: // WCL_EXTENDED_BSS_INFO
	case 0x1d5: // OS_FEATURE_FLAGS
	case 0x1eb: // WCL_WNM_OPS
	case 0x1f6: // WCL_UPDATE_FAST_LANE
	case 0x200: // INFRA_ENUMERATED
	case 0x22d: // DBRG_ENTROPY
#else
	case 0x01: // SSID
	case 0x02: // AUTH_TYPE
	case 0x09: // BSSID
	case 0x0a: // SCAN_REQ
	case 0x0b: // SCAN_RESULT
	case 0x0d: // STATE
	case 0x0e: // PHY_MODE
	case 0x16: // DISASSOCIATE
	case 0x2e: // RSN_IE
	case 0x30: // AP_IE_LIST
	case 0x32: // ASSOCIATION_STATUS
	case 0x5a: // SCANCACHE_CLEAR
	case 0x67: // CURRENT_NETWORK
	case 0x9c: // LINK_CHANGED_EVENT_DATA
	case 0x1d5: // OS_FEATURE_FLAGS
#endif
		return true;
	case 0x1c1: // WCL_CHANNELS_INFO, whose block is known on macOS 26 alone
		return RWLN_MACOS >= 26;
	default:
		return false;
	}
}

#if RWLN_AWDL
// Those of an AWDL interface, and the request for one.
bool takenForAwdl(int command)
{
	switch (command) {
	case 0x5e: // VIRTUAL_IF_CREATE
	case 0x74: // SYNC_PARAMS
	case 0x75: // SYNC_ENABLED
	case 0x76: // EXTENSION_STATE_MACHINE_PARAMETERS
	case 0x7a: // ELECTION_ID
	case 0x7d: // BSSID
	case 0x7e: // ELECTION_METRIC
	case 0x81: // SYNCHRONIZATION_CHANNEL_SEQUENCE
	case 0x82: // PEER_CACHE_MAXIMUM_SIZE
	case 0x84: // MASTER_CHANNEL
	case 0x86: // SYNC_STATE
	case 0x87: // ELECTION_RSSI_THRESHOLDS
	case 0x88: // PRESENCE_MODE
	case 0x8f: // PEER_CACHE_CONTROL
	case 0x95: // OOB_REQUEST
	case 0x97: // SYNC_FRAME_TEMPLATE
	case 0x9b: // ELECTION_PARAMS
	case 0x9e: // DEVICE_CAPABILITIES
	case 0xa4: // PEER_TRAFFIC_REGISTRATION
	case 0xcd: // SECONDARY_MASTER_CHANNEL
	case 0xd0: // AF_TX_MODE
	case 0xd5: // MIN_RATE
	case 0xdb: // ENCRYPTION_KEYS
	case 0xdc: // ENCRYPTION_TYPE
	case 0xe1: // OOB_AUTO_REQUEST
	case 0xe2: // TXCAL_PERIOD
	case 0xe5: // AWDL_ADVERTISERS
	case 0xf7: // DEV_STATS
	case 0x107: // DFSP_UCSA_CONFIG
	case 0x125: // COMPANION_SKYWALK_IF_CREATE
	case 0x152: // CCA
	case 0x155: // AF_SECONDARY_PAYLOAD_CAPABILITIES
	case 0x156: // OOB_SEC_PAYLOAD_REQUEST
	case 0x158: // LLW_PARAMS
	case 0x1b0: // CONFIG
	case 0x1d3: // RTG_PEER_STATS_CONFIG
		return true;
	default:
		return false;
	}
}
#endif

IOReturn putVersion(apple80211_version_data *data, const char *text)
{
	if (!data)
		return kIOReturnBadArgument;
	const size_t length = strlen(text);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint16_t>(data, 4, static_cast<uint16_t>(length));
	memcpy(reinterpret_cast<uint8_t *>(data) + 6, text, length + 1);
	return kIOReturnSuccess;
}

} // namespace

IOService *ReimsWlan::probe(IOService *provider, SInt32 *score)
{
	// Before the family's own probe, which would be called by a slot this macOS may not have there.
	if (!rwlnKernelKnown(version)) {
		// In the registry too, where Graft's own refusals are.
		provider->setProperty(kRefused, version);
		IOLog("ReimsWlan: no " RWLN_WITHOUT
		      " on this macOS, whose Wi-Fi classes the kext does not know: %s\n",
		      version);
#if RWLN_TYPES
		const uint32_t word = rwlnCompareTypes(provider);
#else
		const uint32_t word = RWL_DRIVER_NO_TYPES;
#endif
		// The kext without AWDL says it for both.
		IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
		if (!RWLN_AWDL && pci)
			rwlnTell(pci, word);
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
	startLoop = provider->getWorkLoop();
	if (!startLoop)
		startLoop = IOWorkLoop::workLoop();
	else
		startLoop->retain();
	// Without a log and a fault reporter the kernel panics as the adapter starts.
	if (!startLoop || !createWorkQueue() || !makeLogger() || !makeFaultReporter()) {
		IOLog("ReimsWlan: not started: no work queue, log or fault reporter\n");
		device.close();
		return false;
	}
	if (!super::start(provider)) {
		IOLog("ReimsWlan: not started: macOS's Wi-Fi family refused the adapter\n");
		device.close();
		return false;
	}
	shareGate();

	// One medium, Wi-Fi's automatic one: the network stack fails its media requests without any.
	OSDictionary *media = OSDictionary::withCapacity(1);
	IONetworkMedium *automatic = IONetworkMedium::medium(kIOMediumIEEE80211Auto, 0);
	const bool medium = media && automatic && IONetworkMedium::addMedium(media, automatic) &&
	                    publishMediumDictionary(media) && setSelectedMedium(automatic);
	OSSafeReleaseNULL(automatic);
	OSSafeReleaseNULL(media);
	registerService();
	if (!medium || !makeInterface()) {
		// The adapter stays, with no interface, as the family is not made to lose one it has
		// just started; the device stays stopped.
		IOLog("ReimsWlan: macOS has no Wi-Fi interface: %s\n",
		      medium ? "it was not taken" : "there is no medium");
		return true;
	}
	device.tellStarted();
	return true;
}

// The capture pipes' options are WTLWireless's (abi/NOTICE).
bool ReimsWlan::makeLogger()
{
	auto *pipe = static_cast<uint8_t *>(IOMallocZero(kCCPipeOptionsSize));
	auto *stream = static_cast<uint8_t *>(IOMallocZero(kCCStreamOptionsSize));
	if (pipe && stream) {
		rwlnPut<uint32_t>(pipe, kCCPipeType, 0);
		rwlnPut<uint64_t>(pipe, kCCPipeSize, 0x10000);
		rwlnPut<uint64_t>(pipe, kCCPipeNotifySize, 0x6666);
		rwlnPut<uint32_t>(pipe, kCCPipeNotifyTime, 1000);
		strlcpy(reinterpret_cast<char *>(pipe) + kCCPipeFileName, kName, 0x100);
		strlcpy(reinterpret_cast<char *>(pipe) + kCCPipeIdentifier, kName, 0x100);
		rwlnPut<uint32_t>(pipe, kCCPipeFileSize, 0x200000);
		rwlnPut<uint32_t>(pipe, kCCPipeFiles, 2);
		strlcpy(reinterpret_cast<char *>(pipe) + kCCPipeDirectory, "WiFi", 0x100);
		rwlnPut<uint32_t>(stream, kCCStreamType, 0);
		rwlnPut<uint64_t>(stream, kCCStreamLevels, ~0ull);
		strlcpy(reinterpret_cast<char *>(stream) + kCCStreamName, kName, 0xf0);
		logPipe = CCPipe::withOwnerNameCapacity(getProvider() ? getProvider() : this, kOwner, kName,
		                                        reinterpret_cast<CCPipeOptions *>(pipe));
		if (logPipe) // a stream made with no pipe panics the kernel
			logStream = CCStream::withPipeAndName(logPipe, kName,
			                                      reinterpret_cast<CCStreamOptions *>(stream));
	}
	if (pipe)
		IOFree(pipe, kCCPipeOptionsSize);
	if (stream)
		IOFree(stream, kCCStreamOptionsSize);
	return logStream != nullptr;
}

bool ReimsWlan::makeFaultReporter()
{
	static const char kFaults[] = "ReimsWlanFaults";
	auto *pipe = static_cast<uint8_t *>(IOMallocZero(kCCPipeOptionsSize));
	auto *stream = static_cast<uint8_t *>(IOMallocZero(kCCStreamOptionsSize));
	IOService *owner = getProvider() ? getProvider() : this;
	if (pipe && stream) {
		rwlnPut<uint32_t>(pipe, kCCPipeType, 1);
		rwlnPut<uint32_t>(pipe, kCCPipeLogType, 2);
		rwlnPut<uint64_t>(pipe, kCCPipeDataType, 6);
		rwlnPut<uint64_t>(pipe, kCCPipeSize, 0x40);
		strlcpy(reinterpret_cast<char *>(pipe) + kCCPipeFileName, kFaults, 0x100);
		strlcpy(reinterpret_cast<char *>(pipe) + kCCPipeIdentifier, kFaults, 0x100);
		strlcpy(reinterpret_cast<char *>(pipe) + kCCPipeDirectory, "WiFi", 0x100);
		rwlnPut<IOService *>(pipe, kCCPipeOwner, owner);
		rwlnPut<uint32_t>(stream, kCCStreamType, 1);
		rwlnPut<uint64_t>(stream, kCCStreamLevels, ~0ull);
		faultPipe = CCPipe::withOwnerNameCapacity(owner, kOwner, kFaults,
		                                          reinterpret_cast<CCPipeOptions *>(pipe));
		if (faultPipe)
			faultStream = CCStream::withPipeAndName(faultPipe, kFaults,
			                                        reinterpret_cast<CCStreamOptions *>(stream));
		if (faultStream)
			streamReporter = CCFaultReporter::withStreamWorkloop(
			    reinterpret_cast<CCDataStream *>(faultStream), workQueue);
#if RWLN_MACOS >= 15
		if (streamReporter)
			faultReporter = IO80211FaultReporter::allocWithParams(streamReporter);
#endif
	}
	if (pipe)
		IOFree(pipe, kCCPipeOptionsSize);
	if (stream)
		IOFree(stream, kCCStreamOptionsSize);
#if RWLN_MACOS >= 15
	return faultReporter != nullptr;
#else
	return streamReporter != nullptr;
#endif
}

bool ReimsWlan::makeInterface()
{
	ReimsWlanInterface *made = ReimsWlanInterface::withController(this, &device);
	if (!made)
		return false;
	if (!attachInterface(made, this)) {
		made->release();
		return false;
	}
	interface = made; // its own requests come as it is published
	if (!made->publish()) {
		interface = nullptr;
		detachInterface(made, false);
		made->release();
		return false;
	}
	// The capture pipes start once the interface is registered: one that never starts panics at
	// the first fault macOS reports, and one started earlier holds the interface's start up.
	IOService *owner = getProvider();
	if (!startCapture(logPipe, owner) || !startCapture(faultPipe, owner) ||
	    !startCapture(faultStream, owner))
		IOLog("ReimsWlan: macOS's capture of Wi-Fi faults did not start\n");
	// The network stack now attaches the interface and names it.
	made->deferBSDAttach(false);
	return true;
}

void ReimsWlan::dropInterface()
{
	ReimsWlanInterface *gone = interface;
	interface = nullptr;
	if (!gone)
		return;
	detachInterface(gone, false);
	gone->release();
}

#if RWLN_AWDL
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
		ReimsWlanAwdl *made = ReimsWlanAwdl::withController(this, &device.awdl, address);
		if (!made || !made->begin()) {
			if (made)
				made->detach(this);
			OSSafeReleaseNULL(made);
			device.awdl.drop();
			return kIOReturnError;
		}
		// Once started it goes the way macOS ends it, also where the rest of it could not be made.
		awdl = made;
		if (!made->publish()) {
			device.awdl.drop();
			return kIOReturnError;
		}
		setAwdlInterface(made);
		// The network stack now attaches the interface and names it.
		made->deferBSDAttach(false);
		held = heldAwdl();
	}
	// It may have no name yet: awdl0 is what it will get.
	if (!held)
		return kIOReturnError;
	const char *const now = held->getBSDName();
	strlcpy(name, now && *now ? now : "awdl0", size);
	held->release();
	return kIOReturnSuccess;
}

#if RWLN_MACOS < 15
void ReimsWlan::tellAwdlChannel(void *channel)
{
	if (awdl && awdl->there())
		awdl->reportDataPathEvents(kRwlnChannelMoved, channel, kRwlnChannelSize, true);
}

IOReturn ReimsWlan::setVirtualHardwareAddress(IO80211VirtualInterface *of, ether_addr *address)
{
	ReimsWlanAwdl *held = heldAwdl();
	const IOReturn result =
	        held && held == of && address ? held->setAddress(*address) : kIOReturnUnsupported;
	OSSafeReleaseNULL(held);
	return result;
}
#endif

// The interface, retained, or none.
ReimsWlanAwdl *ReimsWlan::heldAwdl()
{
	ReimsWlanAwdl *held = nullptr;
	workQueue->runAction(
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

// The adapter's, as it goes, and the interface's own, where macOS ends that alone. The adapter keeps
// the interface until the rings are freed, as makeAwdl makes no other meanwhile: it would be given
// the rings that go. The interrupt's handler looks at it under the gate.
void ReimsWlan::dropAwdl()
{
	if (!awdl || __atomic_exchange_n(&awdlGoes, true, __ATOMIC_ACQ_REL))
		return;
	ReimsWlanAwdl *const gone = awdl;
	if (gone) {
		gone->unpublish();
		setAwdlInterface(nullptr);
		device.awdl.drop();
		workQueue->runAction(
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

IO80211DynamicBufferPool *ReimsWlan::awdlHeard()
{
	if (!heardPool) {
		IO80211BufferPoolOptions options = {};
		options.buffers = 32;
		options.size = RWL_AWDL_BODY_MAX;
		options.name = "ReimsWlanAwdl";
		heardPool = IO80211DynamicBufferPool::withOptions(&options);
	}
	return heardPool;
}

void ReimsWlan::interrupted()
{
	if (awdl)
		awdl->serviceSoon();
}
#endif

void ReimsWlan::stop(IOService *provider)
{
#if RWLN_AWDL
	dropAwdl();
#endif
	device.stop();
	dropInterface();
	super::stop(provider);
}

void ReimsWlan::free()
{
#if RWLN_AWDL
	dropAwdl();
#endif
	dropInterface();
#if RWLN_MACOS >= 15
	drop(faultReporter);
#endif
	drop(streamReporter);
	drop(faultStream);
	drop(faultPipe);
	drop(logStream);
	drop(logPipe);
	// The network controller takes its gate off the loop it started with.
	if (gateShared)
		rwlnMoveGate(getCommandGate(), startLoop);
	OSSafeReleaseNULL(workQueue);
	OSSafeReleaseNULL(startLoop);
	device.close();
	super::free();
}

bool ReimsWlan::createWorkQueue()
{
	if (!workQueue)
		workQueue = IO80211WorkQueue::workQueue();
	return workQueue != nullptr;
}

IO80211WorkQueue *ReimsWlan::getWorkQueue() const { return workQueue; }

// The queue, but as the network controller starts: it asks the loop for its thread then, and panics
// on the queue, which has none.
IOWorkLoop *ReimsWlan::getWorkLoop() const { return gateShared ? workQueue : startLoop; }

// The network controller has made its command gate on the loop it started with, and keeps it there.
// macOS's Wi-Fi family goes through that gate with the queue's gate held, and waits there with the
// queue's let go. On a loop of its own the command gate stayed closed meanwhile: a request that then
// took the queue waited for the command gate, what the first one waited for needed the queue, and
// Wi-Fi hung until the next boot. So the command gate moves to the queue, before macOS has an
// interface to ask anything of.
void ReimsWlan::shareGate()
{
	gateShared = true;
	const bool one = rwlnMoveGate(getCommandGate(), static_cast<IOWorkLoop *>(workQueue));
	setProperty("Gates", one ? 1 : 2, 32);
	if (!one)
		IOLog("ReimsWlan: the network controller's gate is not on the Wi-Fi queue\n");
}

CCLogStream *ReimsWlan::getLogger() const { return reinterpret_cast<CCLogStream *>(logStream); }
#if RWLN_MACOS >= 15
IO80211FaultReporter *ReimsWlan::getFaultReporterFromDriver() { return faultReporter; }
#else
// The family's scan manager writes a line to it as the interface starts, without a look at what it
// was given: a null one panics the kernel.
CCLogStream *ReimsWlan::getDriverTextLog() { return getLogger(); }

CCFaultReporter *ReimsWlan::getFaultReporterFromDriver()
{
	reporterAsked++;
	return streamReporter;
}
#endif

IOReturn ReimsWlan::selectMedium(const IONetworkMedium *medium)
{
	if (!medium || medium->getType() != kIOMediumIEEE80211Auto)
		return kIOReturnUnsupported;
	return setSelectedMedium(medium) ? kIOReturnSuccess : kIOReturnError;
}

IOReturn ReimsWlan::getHardwareAddress(IOEthernetAddress *address)
{
	if (!address)
		return kIOReturnBadArgument;
	memcpy(address, device.address(), sizeof(*address));
	return kIOReturnSuccess;
}

int ReimsWlan::isCommandProhibited(int command)
{
	if (taken(command))
		return 0;
#if RWLN_AWDL
	if (takenForAwdl(command) && device.awdlOffered())
		return 0;
	if (command == 0xcf && rwlnAwdlTwoBands(device.awdlChannels())) // CHANNELS_INFO, of the station
		return 0;
	if (command == 0x9a && device.awdlAbilities().ht()) // HT_CAPABILITY, of the station
		return 0;
	if (command == 0xd6 && device.awdlAbilities().vht()) // VHT_CAPABILITY, of the station
		return 0;
#endif
	if (command >= 0 && command < static_cast<int>(kCommands)) {
		if (refused[command] != UINT16_MAX)
			refused[command]++;
		__atomic_store_n(&refusedChanged, 1, __ATOMIC_RELAXED);
		if (interface)
			interface->reportSoon();
	}
	return kProhibited;
}

void ReimsWlan::reportRefused()
{
	if (!__atomic_exchange_n(&refusedChanged, 0, __ATOMIC_RELAXED))
		return;
	constexpr size_t kSize = 2048;
	auto *text = static_cast<char *>(IOMallocZero(kSize));
	if (!text)
		return;
	size_t at = 0;
	for (uint32_t c = 0; c < kCommands && at + 24 < kSize; c++)
		if (refused[c])
			at += static_cast<size_t>(snprintf(text + at, kSize - at, "0x%x:%u ", c, refused[c]));
	setProperty("RefusedCommands", text);
	IOFree(text, kSize);
}

IOReturn ReimsWlan::handleCardSpecific(IO80211SkywalkInterface *, unsigned long, void *, bool)
{
	return kIOReturnUnsupported;
}

IOReturn ReimsWlan::getDRIVER_VERSION(IO80211SkywalkInterface *, apple80211_version_data *data)
{
	return putVersion(data, "ReimsWlan " BUNDLE_VERSION);
}

IOReturn ReimsWlan::getHARDWARE_VERSION(IO80211SkywalkInterface *, apple80211_version_data *data)
{
	return putVersion(data, "Reims virtual Wi-Fi");
}

IOReturn ReimsWlan::getCARD_CAPABILITIES(IO80211SkywalkInterface *, apple80211_capability_data *data)
{
	if (!data)
		return kIOReturnBadArgument;
#if RWLN_AWDL
	rwlnPutCapabilities(data, device.awdlOffered(), device.awdlChannels());
#else
	rwlnPutCapabilities(data);
#endif
	return kIOReturnSuccess;
}

IOReturn ReimsWlan::getPOWER(IO80211SkywalkInterface *, apple80211_power_data *data)
{
	if (!data)
		return kIOReturnBadArgument;
	rwlnPut<uint32_t>(data, 4, 1);
	rwlnPut<uint32_t>(data, 8, power);
	return kIOReturnSuccess;
}

IOReturn ReimsWlan::setPOWER(IO80211SkywalkInterface *, apple80211_power_data *data)
{
	if (!data)
		return kIOReturnBadArgument;
	const uint32_t want = rwlnGet<uint32_t>(data, 8);
	if (want != power) {
		power = want;
		if (interface)
			interface->setPower(want != 0);
	}
	return kIOReturnSuccess;
}

IOReturn ReimsWlan::getCOUNTRY_CODE(IO80211SkywalkInterface *, apple80211_country_code_data *data)
{
	if (!data)
		return kIOReturnBadArgument;
	memcpy(reinterpret_cast<uint8_t *>(data) + 4, country, sizeof(country));
	return kIOReturnSuccess;
}

// The host's radio keeps the host's own country: macOS's is only remembered.
IOReturn ReimsWlan::setCOUNTRY_CODE(IO80211SkywalkInterface *, apple80211_country_code_data *data)
{
	if (!data)
		return kIOReturnBadArgument;
	memcpy(country, reinterpret_cast<const uint8_t *>(data) + 4, sizeof(country));
	return kIOReturnSuccess;
}

IOReturn ReimsWlan::setGET_DEBUG_INFO(IO80211SkywalkInterface *, apple80211_debug_command *)
{
	return kIOReturnUnsupported;
}
