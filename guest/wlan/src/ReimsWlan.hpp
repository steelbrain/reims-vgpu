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
#include "abi/CoreCapture.h"
#include "abi/IO80211Controller.h"

class ReimsWlanInterface;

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

private:
	bool makeLogger();
	bool makeFaultReporter();
	bool makeInterface();
	void dropInterface();

	RwlnDevice device;
	IOWorkLoop *providerLoop;
	IO80211WorkQueue *workQueue;
	bool baseStarted; // IO80211Controller's start returned: from then on the work loop is the queue
	CCPipe *logPipe;
	CCStream *logStream;
	CCPipe *faultPipe;
	CCStream *faultStream;
	CCFaultReporter *streamReporter;
#if RWLN_MACOS >= 15
	IO80211FaultReporter *faultReporter;
#endif
	ReimsWlanInterface *interface;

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
