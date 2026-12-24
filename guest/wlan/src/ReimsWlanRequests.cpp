// Parts follow WTLWireless. Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026
// thanhnndev and contributors. abi/NOTICE says which parts, and has the licence texts.
/*
 * What the interface answers to each request of macOS's Wi-Fi family (abi/IO80211InfraProtocol.h).
 * The layouts are RwlnPayloads.hpp's, or a few words written here; what is answered comes of the
 * host's own link. A request the adapter has no answer for is not supported, which macOS carries
 * on from.
 */

#include "ReimsWlanInterface.hpp"

#include "ReimsWlan.hpp"

#include <net/ethernet.h>

namespace {

// What an adapter answers about a link, or a channel, that it does not have.
constexpr IOReturn kNotAssociated = static_cast<IOReturn>(0xe0822403);
constexpr IOReturn kNoChannel = static_cast<IOReturn>(0xe0822801);

enum Request : uint32_t {
#define RWLN_NUMBER(kind, method, argument) kRequest_##method,
	RWLN_REQUESTS(RWLN_NUMBER)
#undef RWLN_NUMBER
};

} // namespace

// The requests the table gives no method of their own.
#define RWLN_BODY_ANSWER(method, argument)
#define RWLN_BODY_ACCEPT(method, argument)                                                         \
	IOReturn ReimsWlanInterface::method(argument)                                                  \
	{                                                                                              \
		counted(kRequest_##method);                                                                \
		return kIOReturnSuccess;                                                                   \
	}
#define RWLN_BODY_REFUSE(method, argument)                                                         \
	IOReturn ReimsWlanInterface::method(argument)                                                  \
	{                                                                                              \
		counted(kRequest_##method);                                                                \
		return kIOReturnUnsupported;                                                               \
	}
#if RWLN_AWDL
#define RWLN_BODY_DIRECT(method, argument) RWLN_BODY_ANSWER(method, argument)
#else
#define RWLN_BODY_DIRECT(method, argument) RWLN_BODY_REFUSE(method, argument)
#endif
#define RWLN_BODY(kind, method, argument) RWLN_BODY_##kind(method, argument)
RWLN_REQUESTS(RWLN_BODY)
#undef RWLN_BODY
#undef RWLN_BODY_ANSWER
#undef RWLN_BODY_ACCEPT
#undef RWLN_BODY_REFUSE
#undef RWLN_BODY_DIRECT

// The start of each method of its own: it is counted, and refused without its argument.
#define RWLN_TAKE(method)                                                                          \
	counted(kRequest_##method);                                                                    \
	if (!data)                                                                                     \
	return kIOReturnBadArgument

// --- The adapter --------------------------------------------------------------------------------

IOReturn ReimsWlanInterface::getSUPPORTED_CHANNELS(apple80211_sup_channel_data *data)
{
	RWLN_TAKE(getSUPPORTED_CHANNELS);
	rwlnPutChannels(data);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getHW_SUPPORTED_CHANNELS(apple80211_sup_channel_data *data)
{
	RWLN_TAKE(getHW_SUPPORTED_CHANNELS);
	rwlnPutChannels(data);
	return kIOReturnSuccess;
}

#if RWLN_MACOS >= 15
// Not asked of on macOS 15 (ReimsWlan.cpp's taken()), whose block is not known here.
IOReturn ReimsWlanInterface::getWCL_CHANNELS_INFO(apple80211ChannelInfo *data)
{
	RWLN_TAKE(getWCL_CHANNELS_INFO);
	if (RWLN_MACOS < 26)
		return kIOReturnUnsupported;
	rwlnPutCoreChannels(data);
	return kIOReturnSuccess;
}
#endif

#if RWLN_SKYWALK && (RWLN_MACOS >= 15 || RWLN_AWDL)
// Asked for only where the adapter does AWDL on two bands (ReimsWlan::isCommandProhibited()).
IOReturn ReimsWlanInterface::getCHANNELS_INFO(apple80211_channels_info *data)
{
	RWLN_TAKE(getCHANNELS_INFO);
#if RWLN_AWDL
	if (const uint32_t awdl = device->awdlChannels(); rwlnAwdlTwoBands(awdl)) {
		rwlnPutChannelsInfo(data, awdl);
		return kIOReturnSuccess;
	}
#endif
	return kIOReturnUnsupported;
}
#endif

#if RWLN_AWDL && RWLN_SKYWALK
// What AWDL's frames say of the link. Asked for only where the host tells it, as the above.
IOReturn ReimsWlanInterface::getHT_CAPABILITY(apple80211_ht_capability *data)
{
	RWLN_TAKE(getHT_CAPABILITY);
	const RwlnAbilities can = device->awdlAbilities();
	if (!can.ht())
		return kIOReturnUnsupported;
	rwlnPutHtCapability(data, can);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getVHT_CAPABILITY(apple80211_vht_capability *data)
{
	RWLN_TAKE(getVHT_CAPABILITY);
	const RwlnAbilities can = device->awdlAbilities();
	if (!can.vht())
		return kIOReturnUnsupported;
	rwlnPutVhtCapability(data, can);
	return kIOReturnSuccess;
}
#endif

IOReturn ReimsWlanInterface::getHW_ADDR(apple80211_hw_mac_address *data)
{
	RWLN_TAKE(getHW_ADDR);
	rwlnPut<uint32_t>(data, 0, 1);
	memcpy(reinterpret_cast<uint8_t *>(data) + 4, device->address(), 6);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getPOWERSAVE(apple80211_powersave_data *data)
{
	RWLN_TAKE(getPOWERSAVE);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, 0); // the host's radio saves its own power
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getOP_MODE(apple80211_opmode_data *data)
{
	RWLN_TAKE(getOP_MODE);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, hostLink.told ? 1 : 0); // a station
	return kIOReturnSuccess;
}

#if RWLN_SKYWALK && (RWLN_MACOS >= 15 || RWLN_AWDL)
// An interface beside the station's: the one of AWDL alone, where the kext and the host have it. The
// block holds the address it is to have and its kind, and takes the name it got.
IOReturn ReimsWlanInterface::setVIRTUAL_IF_CREATE(apple80211_virt_if_create_data *data)
{
	RWLN_TAKE(setVIRTUAL_IF_CREATE);
#if RWLN_AWDL
	constexpr uint32_t kAwdlRole = 6;
	auto *const bytes = reinterpret_cast<uint8_t *>(data);
	if (rwlnGet<uint32_t>(data, 0x0c) == kAwdlRole)
		return controller->makeAwdl(bytes + 4, reinterpret_cast<char *>(bytes) + 0x10, 15);
#endif
	return kIOReturnUnsupported;
}
#endif

// --- The link -----------------------------------------------------------------------------------

IOReturn ReimsWlanInterface::getCHANNEL(apple80211_channel_data *data)
{
	RWLN_TAKE(getCHANNEL);
	if (!hostLink.told)
		return kNoChannel;
	IOLockLock(linkLock);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, 1);
	rwlnPut<uint32_t>(data, 8, network.channel);
	rwlnPut<uint32_t>(data, 12,
	                  rwlnChannelFlags(network.band, network.channel, network.center, network.width));
	IOLockUnlock(linkLock);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getRATE(apple80211_rate_data *data)
{
	RWLN_TAKE(getRATE);
	if (!hostLink.told)
		return kNotAssociated;
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, 1);
	rwlnPut<uint32_t>(data, 8, quality.transmit_kbps / 1000);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getRSSI(apple80211_rssi_data *data)
{
	RWLN_TAKE(getRSSI);
	if (!hostLink.told)
		return kNotAssociated;
	bzero(reinterpret_cast<uint8_t *>(data) + 4, 0x30);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, 1); // one antenna
	rwlnPut<int32_t>(data, 0x0c, quality.signal);
	rwlnPut<int32_t>(data, 0x1c, quality.signal); // of all of them
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getGUARD_INTERVAL(apple80211_guard_interval_data *data)
{
	RWLN_TAKE(getGUARD_INTERVAL);
	if (!hostLink.told)
		return kNotAssociated;
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, quality.short_guard ? 400 : 800);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getMCS(apple80211_mcs_data *data)
{
	RWLN_TAKE(getMCS);
	if (!hostLink.told)
		return kNotAssociated;
	rwlnPut<uint32_t>(data, 0, 1);
	// 802.11n counts its indices through the streams, the later standards within one.
	if (quality.phy == RWL_PHY_HT)
		rwlnPut<uint32_t>(data, 4, quality.mcs + 8u * (quality.streams ? quality.streams - 1u : 0u));
	else if (quality.phy != RWL_PHY_LEGACY)
		rwlnPut<uint32_t>(data, 4, quality.mcs);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getMCS_VHT(apple80211_mcs_vht_data *data)
{
	RWLN_TAKE(getMCS_VHT);
	if (!hostLink.told)
		return kNotAssociated;
	rwlnPut<uint32_t>(data, 0, 1);
	if (quality.phy == RWL_PHY_VHT) {
		rwlnPut<uint32_t>(data, 0x04, quality.mcs);
		rwlnPut<uint32_t>(data, 0x08, quality.streams);
		rwlnPut<uint32_t>(data, 0x0c, quality.width);
		rwlnPut<uint32_t>(data, 0x10, quality.short_guard ? 400 : 800);
	}
	return kIOReturnSuccess;
}

#if RWLN_MACOS >= 15
IOReturn ReimsWlanInterface::getWCL_BSS_INFO(apple80211_beacon_msg *data)
{
	RWLN_TAKE(getWCL_BSS_INFO);
	if (!hostLink.told)
		return kIOReturnError;
	IOLockLock(linkLock);
	rwlnPutBeacon(data, network, elements);
	IOLockUnlock(linkLock);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getBEACON_INFO(apple80211_beacon_info_t *data)
{
	RWLN_TAKE(getBEACON_INFO);
	if (!hostLink.told)
		return kNotAssociated;
	IOLockLock(linkLock);
	rwlnPutFrame(data, network, elements);
	IOLockUnlock(linkLock);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getWCL_EXTENDED_BSS_INFO(apple80211_extended_bss_info *data)
{
	RWLN_TAKE(getWCL_EXTENDED_BSS_INFO);
	IOLockLock(linkLock);
	rwlnPutExtended(data, hostLink.told ? &network : nullptr, elements);
	IOLockUnlock(linkLock);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getWCL_TRAFFIC_COUNTERS(apple80211_wcl_traffic_counters *data)
{
	RWLN_TAKE(getWCL_TRAFFIC_COUNTERS);
	bzero(data, 0x38);
	return kIOReturnSuccess;
}

// Asked before each join, which a low-latency session would hold up.
IOReturn ReimsWlanInterface::getWCL_LOW_LATENCY_INFO(apple80211_low_latency_info *data)
{
	RWLN_TAKE(getWCL_LOW_LATENCY_INFO);
	rwlnPut<uint32_t>(data, 0, 0);
	return kIOReturnSuccess;
}

// What macOS made of the link, by its own account.
IOReturn ReimsWlanInterface::setWCL_LINK_STATE_UPDATE(apple80211_wcl_update_link_state *data)
{
	if (!data)
		return kIOReturnBadArgument;
	const bool up = rwlnGet<uint8_t>(data, 6) != 0;
	return gated([this, up] {
		if (up)
			counters.familyLinkUp++;
		else
			counters.familyLinkDown++;
		if (up && hostLink.taken())
			counters.hosts++;
		device->link(up && hostLink.told);
		reportSoon();
		return kIOReturnSuccess;
	});
}

#else

// macOS 14 asks the driver itself what it is connected to, and what it heard.

// What an adapter answers after the last network a scan heard.
constexpr IOReturn kNoMoreResults = 5;

IOReturn ReimsWlanInterface::getSSID(apple80211_ssid_data *data)
{
	RWLN_TAKE(getSSID);
	if (!hostLink.told)
		return kNotAssociated;
	IOLockLock(linkLock);
	rwlnPutName(data, network);
	IOLockUnlock(linkLock);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getBSSID(apple80211_bssid_data *data)
{
	RWLN_TAKE(getBSSID);
	if (!hostLink.told)
		return kNotAssociated;
	IOLockLock(linkLock);
	rwlnPut<uint32_t>(data, 0, 1);
	memcpy(reinterpret_cast<uint8_t *>(data) + 4, network.bssid, 6);
	IOLockUnlock(linkLock);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getAUTH_TYPE(apple80211_authtype_data *data)
{
	RWLN_TAKE(getAUTH_TYPE);
	if (!hostLink.told)
		return kNotAssociated;
	IOLockLock(linkLock);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, 1); // open authentication, as all but WEP's
	rwlnPut<uint32_t>(data, 8, rwlnUpperOf(rwlnSecurityOf(elements, network.elements_length)));
	IOLockUnlock(linkLock);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getSTATE(apple80211_state_data *data)
{
	RWLN_TAKE(getSTATE);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, hostLink.told ? kRwlnStateRuns : scanId != 0 ? kRwlnStateScans
	                                                          : kRwlnStateIdle);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getPHY_MODE(apple80211_phymode_data *data)
{
	RWLN_TAKE(getPHY_MODE);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, kRwlnPhysAll);
	rwlnPut<uint32_t>(data, 8, hostLink.told ? rwlnPhyMode(quality.phy, network.band) : 0);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getNOISE(apple80211_noise_data *data)
{
	RWLN_TAKE(getNOISE);
	if (!hostLink.told)
		return kNotAssociated;
	bzero(reinterpret_cast<uint8_t *>(data) + 4, 0x30);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, 1); // one antenna
	rwlnPut<int32_t>(data, 0x0c, quality.noise);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getRSN_IE(apple80211_rsn_ie_data *data)
{
	RWLN_TAKE(getRSN_IE);
	if (!hostLink.told)
		return kNotAssociated;
	IOLockLock(linkLock);
	const bool there = rwlnPutSecurity(data, network, elements);
	IOLockUnlock(linkLock);
	return there ? kIOReturnSuccess : kIOReturnNotFound;
}

IOReturn ReimsWlanInterface::getAP_IE_LIST(apple80211_ap_ie_data *data)
{
	RWLN_TAKE(getAP_IE_LIST);
	if (!hostLink.told)
		return kNotAssociated;
	IOLockLock(linkLock);
	const bool given = rwlnPutElements(data, network, elements);
	IOLockUnlock(linkLock);
	return given ? kIOReturnSuccess : kIOReturnBadArgument;
}

IOReturn ReimsWlanInterface::getASSOCIATION_STATUS(apple80211_assoc_status_data *data)
{
	RWLN_TAKE(getASSOCIATION_STATUS);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, rwlnJoinStands(joinId != 0 || taken, joinStatus));
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getLINK_CHANGED_EVENT_DATA(apple80211_link_changed_event_data *data)
{
	RWLN_TAKE(getLINK_CHANGED_EVENT_DATA);
	rwlnPutLinkChange(data, hostLink.told, quality.signal, hostLink.parted);
	return kIOReturnSuccess;
}

IOReturn ReimsWlanInterface::getCURRENT_NETWORK(apple80211_scan_result *data)
{
	RWLN_TAKE(getCURRENT_NETWORK);
	if (!hostLink.told)
		return kNotAssociated;
	IOLockLock(linkLock);
	rwlnPutScanResult(data, network, elements);
	IOLockUnlock(linkLock);
	return kIOReturnSuccess;
}

// One network a call, until there is no more.
IOReturn ReimsWlanInterface::getSCAN_RESULT(apple80211_scan_result *data)
{
	RWLN_TAKE(getSCAN_RESULT);
	return gated([this, data]() -> IOReturn {
		const RwlnHeard::Network *const next = heardNetworks->next();
		if (!next)
			return kNoMoreResults;
#if RWLN_SKYWALK
		rwlnPutScanResult(data, next->network, next->elements);
#else
		// macOS takes its address, and copies it before it asks for the next.
		rwlnPutScanResult(heardResult, next->network, next->elements);
		rwlnPut<const void *>(data, 0, heardResult);
#endif
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanInterface::setSCANCACHE_CLEAR(void *)
{
	counted(kRequest_setSCANCACHE_CLEAR);
	return gated([this] {
		heardNetworks->clear();
		return kIOReturnSuccess;
	});
}

// Before a join, an address of the station's own for that network.
IOReturn ReimsWlanInterface::setSET_MAC_ADDRESS(apple80211_set_mac_address *data)
{
	RWLN_TAKE(setSET_MAC_ADDRESS);
	ether_addr address;
	memcpy(&address, reinterpret_cast<const uint8_t *>(data) + 4, 6);
#if RWLN_SKYWALK
	return setHardwareAddress(&address);
#else
	return setAddress(address.octet) ? kIOReturnSuccess : kIOReturnBadArgument;
#endif
}
#endif

// --- Scanning, joining and leaving --------------------------------------------------------------

// The four requests have a name of their own on macOS 14, which asks its driver what the family's
// Wi-Fi core asks it on the later ones.
#if RWLN_MACOS >= 15
IOReturn ReimsWlanInterface::setWCL_SCAN_REQ(apple80211ScanRequest *data)
{
	RWLN_TAKE(setWCL_SCAN_REQ);
#else
IOReturn ReimsWlanInterface::setSCAN_REQ(apple80211_scan_data *data)
{
	RWLN_TAKE(setSCAN_REQ);
#endif
	RwlScan scan = {};
	scan.ssid_length = rwlnGet<uint32_t>(data, kRwlnScanName);
	if (scan.ssid_length > RWL_SSID_MAX)
		return kIOReturnBadArgument;
	memcpy(scan.ssid, reinterpret_cast<const uint8_t *>(data) + kRwlnScanName + 4,
	       scan.ssid_length);
#if RWLN_MACOS < 15
	// Its type, its channels and the first of them, and the length of its name.
	noted('s', rwlnGet<uint32_t>(data, 0x34),
	      rwlnGet<uint32_t>(data, 0x44) << 16 | rwlnGet<uint32_t>(data, 0x4c), scan.ssid_length);
#endif
	return gated([this, &scan] {
#if RWLN_MACOS < 15
		if (heardNetworks->answers(scan, uptimeMs())) {
			partDue = true;
			scanTimer->setTimeoutMS(RwlnHeard::kPartMs);
			return kIOReturnSuccess;
		}
#endif
		const uint32_t id = nextId();
		if (!post(&scan, RWL_REQUEST_SCAN, sizeof(scan), id))
			return kIOReturnNotReady;
		// It takes the place of one still running, whose networks no longer count.
		scanId = id;
#if RWLN_MACOS < 15
		partDue = false;
		heardNetworks->begins(scan);
#endif
		scanTimer->setTimeoutMS(kScanMs);
		counters.scans++;
		return kIOReturnSuccess;
	});
}

#if RWLN_MACOS >= 15
IOReturn ReimsWlanInterface::setWCL_SCAN_ABORT(void *)
{
	counted(kRequest_setWCL_SCAN_ABORT);
#else
IOReturn ReimsWlanInterface::setABORT_SCAN(apple80211_abort_scan *)
{
	counted(kRequest_setABORT_SCAN);
#endif
	return gated([this] {
		if (scanId != 0) {
			scanId = 0;
			postBare(RWL_REQUEST_SCAN_STOP);
			onScanDone(RWL_SCAN_OK);
#if RWLN_MACOS < 15
			heardNetworks->cut();
#endif
		}
#if RWLN_MACOS < 15
		if (partDue)
			onScanDone(RWL_SCAN_OK);
#endif
		return kIOReturnSuccess;
	});
}

#if RWLN_MACOS >= 15
IOReturn ReimsWlanInterface::setWCL_ASSOCIATE(apple80211AssocCandidates *data)
{
	RWLN_TAKE(setWCL_ASSOCIATE);
#else
IOReturn ReimsWlanInterface::setASSOCIATE(apple80211_assoc_data *data)
{
	RWLN_TAKE(setASSOCIATE);
#endif
	RwlJoin join;
	if (!rwlnReadJoin(data, join)) {
		rwlnClear(&join, sizeof(join));
		return gated([this, data] {
			counters.unreadJoins++;
			rwlnJoinKind(data, counters.askedSecurity, counters.askedCipher);
			return kIOReturnUnsupported;
		});
	}
	const IOReturn result = gated([this, &join, data] {
		// The join this driver had macOS ask for, of the network the host is on: the device is not
		// asked, and the next pass answers it.
		if (rwlnKeyIsNone(join) ||
		    (taking && rwlnSameName(join.ssid, join.ssid_length, network.ssid, network.ssid_length))) {
			taking = false;
			taken = true;
			joinAborted = false;
			memcpy(joinAt, join.bssid, 6);
			memcpy(takenName, join.ssid, sizeof(takenName));
			takenLength = join.ssid_length;
			counters.takesAsked++;
			serviceSoon();
			return kIOReturnSuccess;
		}
		counters.keys[join.key_kind & 3]++;
		rwlnJoinKind(data, counters.askedSecurity, counters.askedCipher);
		return postJoin(join) ? kIOReturnSuccess : kIOReturnNotReady;
	});
	rwlnClear(&join, sizeof(join));
	return result;
}

#if RWLN_MACOS >= 15
IOReturn ReimsWlanInterface::setWCL_LEAVE_NETWORK(apple80211_leave_network *data)
{
	counted(kRequest_setWCL_LEAVE_NETWORK);
#else
IOReturn ReimsWlanInterface::setDISASSOCIATE(apple80211_disassoc_data *data)
{
	counted(kRequest_setDISASSOCIATE);
	noted('l', 0, data ? rwlnGet<uint32_t>(data, 4) : ~0u);
#endif
	return gated([this, data] {
		lookAtConsole();
		const uint32_t spared = hostLink.spared;
		const uint32_t join = joinId;
		const bool passed = hostLink.leave(join != 0, uptimeMs());
		happened(hostLink.spared != spared ? 's' : 'l');
#if RWLN_MACOS >= 26
		if (data)
			memcpy(leaves[leavesCount++ % kLeaves], data, kRwlnLeaveSaid);
#else
		(void)data;
#endif
		joinId = 0;
		// A try for the host's link that waits gives way to one that comes when this leave says.
		taking = taken = takeDue = false;
		joinTimer->cancelTimeout();
		counters.leaves++;
		serviceSoon(); // which ends the link
		if (!passed)
			return kIOReturnSuccess;
		// A join that runs alone, not the host's own link it was to replace, which may be back.
		return postBare(RWL_REQUEST_LEAVE, join) ? kIOReturnSuccess : kIOReturnNotReady;
	});
}

#if RWLN_MACOS >= 15
IOReturn ReimsWlanInterface::setWCL_JOIN_ABORT(RwlnAbortJoin *)
{
	counted(kRequest_setWCL_JOIN_ABORT);
	return gated([this] {
		if (const uint32_t id = joinId) {
			joinId = 0;
			joinTimer->cancelTimeout();
			postBare(RWL_REQUEST_LEAVE, id); // that join alone, not a link from before it
		}
		taking = taken = false;
		joinAborted = true; // the family joins nothing more until it is told
		serviceSoon();
		return kIOReturnSuccess;
	});
}
#endif
