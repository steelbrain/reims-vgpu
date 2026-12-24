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
#define RWLN_BODY(kind, method, argument) RWLN_BODY_##kind(method, argument)
RWLN_REQUESTS(RWLN_BODY)
#undef RWLN_BODY
#undef RWLN_BODY_ANSWER
#undef RWLN_BODY_ACCEPT
#undef RWLN_BODY_REFUSE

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

// Not asked of on macOS 15 (ReimsWlan.cpp's taken()), whose block is not known here.
IOReturn ReimsWlanInterface::getWCL_CHANNELS_INFO(apple80211ChannelInfo *data)
{
	RWLN_TAKE(getWCL_CHANNELS_INFO);
	if (RWLN_MACOS < 26)
		return kIOReturnUnsupported;
	rwlnPutCoreChannels(data);
	return kIOReturnSuccess;
}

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

// --- Scanning, joining and leaving --------------------------------------------------------------

IOReturn ReimsWlanInterface::setWCL_SCAN_REQ(apple80211ScanRequest *data)
{
	RWLN_TAKE(setWCL_SCAN_REQ);
	RwlScan scan = {};
	scan.ssid_length = rwlnGet<uint32_t>(data, 0x1c);
	if (scan.ssid_length > RWL_SSID_MAX)
		return kIOReturnBadArgument;
	memcpy(scan.ssid, reinterpret_cast<const uint8_t *>(data) + 0x20, scan.ssid_length);
	return gated([this, &scan] {
		const uint32_t id = nextId();
		if (!post(&scan, RWL_REQUEST_SCAN, sizeof(scan), id))
			return kIOReturnNotReady;
		// It takes the place of one still running, whose networks no longer count.
		scanId = id;
		scanTimer->setTimeoutMS(kScanMs);
		counters.scans++;
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanInterface::setWCL_SCAN_ABORT(void *)
{
	counted(kRequest_setWCL_SCAN_ABORT);
	return gated([this] {
		if (scanId != 0) {
			scanId = 0;
			postBare(RWL_REQUEST_SCAN_STOP);
			onScanDone(RWL_SCAN_OK);
		}
		return kIOReturnSuccess;
	});
}

IOReturn ReimsWlanInterface::setWCL_ASSOCIATE(apple80211AssocCandidates *data)
{
	RWLN_TAKE(setWCL_ASSOCIATE);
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

IOReturn ReimsWlanInterface::setWCL_LEAVE_NETWORK(apple80211_leave_network *)
{
	counted(kRequest_setWCL_LEAVE_NETWORK);
	return gated([this] {
		lookAtConsole();
		const uint32_t spared = hostLink.spared;
		const bool wished = hostLink.leave(joinId != 0, uptimeMs());
		happened(hostLink.spared != spared ? 's' : 'l');
		joinId = 0;
		taking = taken = false;
		joinTimer->cancelTimeout();
		counters.leaves++;
		serviceSoon(); // which ends the link
		if (!wished)
			return kIOReturnSuccess;
		return postBare(RWL_REQUEST_LEAVE) ? kIOReturnSuccess : kIOReturnNotReady;
	});
}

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
