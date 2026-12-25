/*
 * ReimsWlan: the guest's Wi-Fi adapter on the reims-wlan device. macOS sees an IO80211Controller
 * of its own Wi-Fi family with one station interface (ReimsWlanInterface.hpp), so its Wi-Fi menu
 * and settings are the native ones. There is no radio in the guest: a scan, a join and a leave
 * are requests to the device (reims_wlan_wire.h), which the host carries out on its own Wi-Fi,
 * and the frames are Ethernet frames on the device's rings.
 *
 * The controller holds what the family asks of an adapter rather than of an interface: its work
 * queue, on which everything here runs, its log and fault reporter, its versions, capabilities,
 * power and country, and which requests it takes at all.
 *
 * A kernel whose Wi-Fi classes this kext was not compiled for never gets here: Graft refuses the
 * kext, or probe() does (RwlnBuild.hpp). The device then stays stopped, which tells the host that
 * the guest still needs its wired card.
 */

#pragma once

#include "RwlnDevice.hpp"
#include "RwlnOne.hpp"
#include "abi/Release.h"
#if RWLN_SKYWALK
#include "abi/CoreCapture.h"
#include "abi/IO80211Controller.h"
#else
#include "abi/macos13/IO80211Controller.h"

#include <sys/errno.h>
#endif

class IO80211DynamicBufferPool;
class ReimsWlanAwdl;
class ReimsWlanInterface;
class ReimsWlan;

// Everything here goes by one gate, the adapter's. That macOS's family uses it for an interface of
// the adapter's too is an assumption of ours, no rule of Apple's: the registry says whether it holds
// ("OneGate", 1 where it does), and the guest's log where it does not. `its` is the loop the family
// has the interface on.
void rwlnSayGate(IOService *interface, const ReimsWlan *adapter, const IOWorkLoop *its);

// What both kinds of adapter have for AWDL's interface (ReimsWlanAwdl.cpp). Of a release's own are the
// three that call its family: startAwdl() makes one as far as it can still be thrown away, or answers
// null, showAwdl() gives it to macOS once it is published, and hideAwdl() takes it from there again.
#define RWLN_AWDL_OWNER                                                                            \
	IOReturn newAwdl(const uint8_t address[6]);                                                    \
	void endAwdl(ReimsWlanAwdl *gone);                                                             \
	void stopAwdl(); /* as the adapter goes: waits for one that is being made or ended */          \
	ReimsWlanAwdl *heldAwdl(); /* retained, or none */                                             \
	ReimsWlanAwdl *startAwdl(const uint8_t address[6]);                                            \
	void showAwdl(ReimsWlanAwdl *made);                                                            \
	void hideAwdl(ReimsWlanAwdl *gone);

#if RWLN_SKYWALK
class ReimsWlan : public IO80211Controller {
	OSDeclareDefaultStructors(ReimsWlan)

public:
	IOService *probe(IOService *provider, SInt32 *score) override;
	bool start(IOService *provider) override;
	void stop(IOService *provider) override;
	void free() override;
	IOWorkLoop *getWorkLoop() const override;
	IOReturn selectMedium(const IONetworkMedium *medium) override;
	IOReturn getHardwareAddress(IOEthernetAddress *address) override;

	bool createWorkQueue() override;
	IO80211WorkQueue *getWorkQueue() const override;
#if RWLN_MACOS >= 15
	CCLogStream *getLogger() const override;
	IO80211FaultReporter *getFaultReporterFromDriver() override;
#else
	CCLogStream *getLogger() const;
	CCLogStream *getDriverTextLog() override;
	CCFaultReporter *getFaultReporterFromDriver() override;
#endif

	int isCommandProhibited(int command) override;
	IOReturn handleCardSpecific(IO80211SkywalkInterface *interface, unsigned long command,
	                            void *data, bool set) override;
	IOReturn getDRIVER_VERSION(IO80211SkywalkInterface *, apple80211_version_data *data) override;
	IOReturn getHARDWARE_VERSION(IO80211SkywalkInterface *, apple80211_version_data *data) override;
	IOReturn getCARD_CAPABILITIES(IO80211SkywalkInterface *,
	                              apple80211_capability_data *data) override;
	IOReturn getPOWER(IO80211SkywalkInterface *, apple80211_power_data *data) override;
	IOReturn setPOWER(IO80211SkywalkInterface *, apple80211_power_data *data) override;
	IOReturn getCOUNTRY_CODE(IO80211SkywalkInterface *, apple80211_country_code_data *data) override;
	IOReturn setCOUNTRY_CODE(IO80211SkywalkInterface *, apple80211_country_code_data *data) override;
	IOReturn setGET_DEBUG_INFO(IO80211SkywalkInterface *, apple80211_debug_command *data) override;

	// Writes how often macOS asked for each command the adapter does not take into the registry
	// ("RefusedCommands"), where that changed.
	void reportRefused();

#if RWLN_AWDL
	// macOS asks for its AWDL interface, under an address of its own: the interface's name.
	IOReturn makeAwdl(const uint8_t address[6], char *name, size_t size);
	// Ends AWDL's interface: `which`, where it is still that one, or whichever there is.
	void dropAwdl(ReimsWlanAwdl *which);
	// The buffers of the frames AWDL hears, under the gate. They are the adapter's, one pool for all
	// the interfaces macOS makes and ends, and kept: the family gives them back late.
	IO80211DynamicBufferPool *awdlHeard();
	void interrupted(); // the device interrupted, for either of its sides
#if RWLN_MACOS < 15
	// The Wi-Fi network's channel (rwlnPutChannel), told to AWDL alone, under the gate.
	void tellAwdlChannel(void *channel);
	// macOS gives awdl0 another address.
	IOReturn setVirtualHardwareAddress(IO80211VirtualInterface *of, ether_addr *address) override;
#endif
#endif

private:
	void shareGate();
	bool makeLogger();
	bool makeFaultReporter();
	bool makeInterface();
	void dropInterface();
#if RWLN_AWDL
	RWLN_AWDL_OWNER
#endif

	RwlnDevice device;
	IOWorkLoop *startLoop; // the PCI slot's, or one of the adapter's own
	IO80211WorkQueue *workQueue;
	bool gateShared; // IO80211Controller's start returned: from then on the work loop is the queue
	CCPipe *logPipe;
	CCStream *logStream;
	CCPipe *faultPipe;
	CCStream *faultStream;
	CCFaultReporter *streamReporter;
#if RWLN_MACOS >= 15
	IO80211FaultReporter *faultReporter;
#endif
	ReimsWlanInterface *interface;
#if RWLN_AWDL
	RwlnOne<ReimsWlanAwdl> direct;
	IO80211DynamicBufferPool *heardPool;
#endif

	uint32_t power;     // as macOS last set it
	uint8_t country[3]; // as macOS last set it
	static constexpr uint32_t kCommands = 0x240;
	uint16_t refused[kCommands];
	uint32_t refusedChanged;
#if RWLN_MACOS < 15
public:
	uint32_t reporterAsked; // how often macOS asked for the fault reporter
#endif
};
#else
static constexpr int kRwlnCapabilities = 0x0c; // the request for what the adapter can do

// These releases take an answer as an errno: that there is no link, that it is busy, and so on.
inline IOReturn rwlnErrnoOf(IOReturn result)
{
	switch (static_cast<uint32_t>(result)) {
	case static_cast<uint32_t>(kIOReturnSuccess):
	case EIO: // after the last network of a scan
		return result;
	case static_cast<uint32_t>(kIOReturnBadArgument):
		return EINVAL;
	case static_cast<uint32_t>(kIOReturnNotReady):
		return EBUSY;
	case static_cast<uint32_t>(kIOReturnUnsupported):
		return EOPNOTSUPP;
	default:
		return ENXIO;
	}
}

// macOS 13's, 12's and 11's, in ReimsWlanEthernet.cpp: a network driver as IOKit has them.
class ReimsWlan : public IO80211Controller {
	OSDeclareDefaultStructors(ReimsWlan)

public:
	IOService *probe(IOService *provider, SInt32 *score) override;
	bool start(IOService *provider) override;
	void stop(IOService *provider) override;
	void free() override;
	bool createWorkLoop() override;
	IOWorkLoop *getWorkLoop() const override;
	IONetworkInterface *createInterface() override;
	IOOutputQueue *createOutputQueue() override;
	IOReturn enable(IONetworkInterface *which) override;
	IOReturn disable(IONetworkInterface *which) override;
	UInt32 outputPacket(mbuf_t frame, void *) override;
	IOReturn getHardwareAddress(IOEthernetAddress *address) override;
	IOReturn setHardwareAddress(const IOEthernetAddress *address) override;
	IOReturn setPromiscuousMode(bool on) override;
	IOReturn setMulticastMode(bool on) override;
	IOReturn setMulticastList(IOEthernetAddress *list, UInt32 count) override;
	IOReturn selectMedium(const IONetworkMedium *medium) override;
	const OSString *newVendorString() const override;
	const OSString *newModelString() const override;

	using IO80211Controller::apple80211_ioctl;
	IOReturn apple80211Request(uint32_t command, int number, IO80211Interface *which,
	                           void *data) override;
	IOReturn apple80211_ioctl(IO80211Interface *which, __ifnet *netif, unsigned long command,
	                          void *data) override;
	IOReturn monitorModeSetEnabled(IO80211Interface *, bool, uint32_t) override;
	IOReturn stopDMA() override;
	IOReturn hardwareOutputQueueDepth(IO80211Interface *) override;
	IOReturn performCountryCodeOperation(IO80211Interface *, IO80211CountryCodeOp) override;
	bool useAppleRSNSupplicant(IO80211Interface *) override;
	bool useAppleRSNSupplicant(IO80211VirtualInterface *) override;
	IOReturn enableFeature(IO80211FeatureCode, void *) override;
	bool requiresExplicitMBufRelease() override;
	bool flowIdSupported() override;
	IOReturn getLogPipes(CCPipe **, CCPipe **, CCPipe **) override;
	IOReturn enablePacketTimestamping() override;
	IOReturn disablePacketTimestamping() override;
	bool isAssociatedToMovingNetwork() override;

	// Writes how often macOS asked for each request the adapter does not take into the registry
	// ("RefusedCommands"), where that changed.
	void reportRefused();
	uint32_t reporterAsked; // nobody asks for a fault reporter here
	bool powerWasSet() const { return powerSet; }

#if RWLN_AWDL
	// The family's calls for an interface beside the station's, which is awdl0 alone.
	IOReturn apple80211VirtualRequest(uint32_t command, int number, IO80211VirtualInterface *which,
	                                  void *data) override;
	IO80211VirtualInterface *createVirtualInterface(ether_addr *address, uint32_t role) override;
	IOReturn setVirtualHardwareAddress(IO80211VirtualInterface *which, ether_addr *address) override;
	IOReturn requestPacketTx(void *which, uint32_t count) override; // it has frames to send
	IOReturn enableVirtualInterface(IO80211VirtualInterface *which) override;
	IOReturn disableVirtualInterface(IO80211VirtualInterface *which) override;

	// Ends AWDL's interface: `which`, where it is still that one, or whichever there is.
	void dropAwdl(ReimsWlanAwdl *which);
	void interrupted(); // the device interrupted, for either of its sides
	uint32_t awdlChannels() const { return device.awdlChannels(); }
	RwlnAbilities awdlAbilities() const { return device.awdlAbilities(); }
#endif

private:
	void dropInterface();
#if RWLN_AWDL
	// macOS asks for its AWDL interface, under an address of its own: the interface's name.
	IOReturn makeAwdl(const uint8_t address[6], char *name, size_t size);
	RWLN_AWDL_OWNER
	RwlnOne<ReimsWlanAwdl> direct;
#endif
	IOReturn take(int number, bool set, void *data); // the request, in a block of kRwlnBlockMax
	void refuse(int number, bool set);               // counts one the adapter does not take

	RwlnDevice device;
	IOWorkLoop *loop;
	ReimsWlanInterface *interface;
	uint32_t power;     // as macOS last set it
	bool powerSet;      // macOS has set it, to on or to off
	uint8_t country[3]; // as macOS last set it
	static constexpr uint32_t kCommands = 0x240;
	uint16_t refused[2][kCommands]; // of a get and of a set
	uint32_t refusedChanged;
};
#endif
