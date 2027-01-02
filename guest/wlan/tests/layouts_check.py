#!/usr/bin/env python3
"""Check the layouts Graft recorded of the built kext's Apple classes (`make test` runs it).

    python3 -I -B tests/layouts_check.py RELEASE ARCH LAYOUTS [awdl]

RELEASE is the macOS the kext is for, 27, 26 or 15 to 11; LAYOUTS is the layouts.json of its ARCH build,
and `awdl` says that it is the kext with AWDL.
Graft refuses a guest whose classes have other sizes or slot counts than these, and calls none by
name, so a wrong declaration would show only in a guest. The numbers here are the test's own, as read
of macOS 26.7.2, 15.8.2, 14.8.9, 13.7.8, 12.7.6 and 11.7.11 for x86-64 and of 27.3 for arm64, with slots counted from a
class's first method. An arm64 kernel has six slots more: OSMetaClassBase's four from 13 on, and
IOService's two before the slot that is 135 on x86-64.
"""

import json
import sys

PURE = "___cxa_pure_virtual"
INFRA = "__ZN21IO80211InfraInterface"
SKYWALK = "__ZN23IO80211SkywalkInterface"
VIRTUAL = "__ZN23IO80211VirtualInterface"
NETWORK = "__ZN25IOSkywalkNetworkInterface"
CONTROLLER = "__ZN17IO80211Controller"
# Four slots of the network controller's that the SDK leaves unnamed. An arm64 kernel has methods there and
# signs its call by a method's name, so a kext signed by the reserved one panics it at the first call.
NAMED_ON_ARM64 = {325 + i: "__ZN19IONetworkController" + name for i, name in enumerate((
    "11outputStartEP18IONetworkInterfacej",
    "27setInputPacketPollingEnableEP18IONetworkInterfaceb",
    "16pollInputPacketsEP18IONetworkInterfacejP11IOMbufQueuePv",
    "28networkInterfaceNotificationEP18IONetworkInterfacejPv"))}
# Of each class its size, its slot count and the slots where the releases part.
EXPECTED = {
    "26": {
        "IO80211Controller": (0x128, 463, {}),
        "IO80211InfraProtocol": (0x130, 668, {
            128: NETWORK + "13willTerminateEP9IOServicej",
            293: NETWORK + "17setRxFlowSteeringEjP31ifnet_traffic_descriptor_commonj",
            294: INFRA + "18setInterfaceEnableEb",
            368: INFRA + "17isDebounceOnGoingEv",
            369: INFRA + "9linkStateEv",
            390: INFRA + "19setRxDataStallStatsEP22apple80211_stat_reportP31apple80211_rx_data_stall_report",
            406: INFRA + "24createLinkQualityMonitorEP11IO80211Peerb",
            415: SKYWALK + "14getSelfMacAddrEv",
            416: SKYWALK + "13getPacketPoolEP8OSString",
            460: SKYWALK + "12syncDPSStatsEP26apple82011_postMessage_dps",
            461: INFRA + "12setLinkStateE16IO80211LinkStatejbjj",
            462: INFRA + "20setLinkStateInternalE16IO80211LinkStatejbjj",
            463: INFRA + "19setCurrentApAddressEP10ether_addr",
            464: INFRA + "21setWCL_ADVISORTY_INFOEP28apple80211_wcl_advisory_info",
            465: INFRA + "20getWCL_TX_RX_LATENCYEP28apple80211_wcl_tx_rx_latency",
            466: INFRA + "24setWCL_LINK_STATE_UPDATEEP32apple80211_wcl_update_link_state",
            467: INFRA + "13createLQMDataEv",
            468: PURE,
        }),
        # Of the kext with AWDL alone.
        "IO80211AWDLProtocol": (0x130, 568, {
            206: VIRTUAL + "6attachEP9IOService",
            353: VIRTUAL + "17createPeerManagerEv",
            364: VIRTUAL + "21logSkywalkTxReqPacketEP20IO80211NetworkPacketP20PacketSkywalkScratchPh17apple80211_wme_acb",
            390: SKYWALK + "19setRxDataStallStatsEP22apple80211_stat_reportP31apple80211_rx_data_stall_report",
            408: VIRTUAL + "20getP2PSkywalkPeerMgrEv",
            460: SKYWALK + "12syncDPSStatsEP26apple82011_postMessage_dps",
            461: VIRTUAL + "4initEP17IO80211ControllerP10ether_addrjPKc",
            462: VIRTUAL + "12setLinkStateE16IO80211LinkStatej",
            471: VIRTUAL + "34setAwdlCurrentChannelSequenceIndexEj",
            487: VIRTUAL + "18freePendingPacketsEPP20IO80211NetworkPacketj",
            488: PURE,
            489: VIRTUAL + "33_RESERVEDIO80211VirtualInterface0Ev",
            504: VIRTUAL + "34_RESERVEDIO80211VirtualInterface15Ev",
        }),
    },
    "15": {
        "IO80211Controller": (0x128, 463, {}),
        "IO80211InfraProtocol": (0x120, 655, {
            128: "__ZN18IOSkywalkInterface13willTerminateEP9IOServicej",
            293: INFRA + "18setInterfaceEnableEb",
            367: INFRA + "17isDebounceOnGoingEv",
            368: INFRA + "12setLinkStateE16IO80211LinkStatejbj",
            369: INFRA + "9linkStateEv",
            390: INFRA + "16getWmeTxCountersEPy",
            405: INFRA + "24createLinkQualityMonitorEP11IO80211PeerP9IOService",
            414: SKYWALK + "14getSelfMacAddrEv",
            415: PURE,
            416: SKYWALK + "13getPacketPoolEP8OSString",
            459: SKYWALK + "18getLastRxTimeStampERy",
            460: INFRA + "20setLinkStateInternalE16IO80211LinkStatejbj",
            461: INFRA + "19setCurrentApAddressEP10ether_addr",
            462: INFRA + "21setWCL_ADVISORTY_INFOEP28apple80211_wcl_advisory_info",
            463: INFRA + "20getWCL_TX_RX_LATENCYEP28apple80211_wcl_tx_rx_latency",
            464: INFRA + "13createLQMDataEv",
        }),
        "IO80211AWDLProtocol": (0x120, 563, {
            206: VIRTUAL + "6attachEP9IOService",
            352: VIRTUAL + "17createPeerManagerEv",
            363: VIRTUAL + "21logSkywalkTxReqPacketEP20IO80211NetworkPacketP20PacketSkywalkScratchPh17apple80211_wme_acb",
            390: VIRTUAL + "16getWmeTxCountersEPy",
            407: VIRTUAL + "20getP2PSkywalkPeerMgrEv",
            415: PURE,
            459: SKYWALK + "18getLastRxTimeStampERy",
            460: VIRTUAL + "4initEP17IO80211ControllerP10ether_addrjPKc",
            461: VIRTUAL + "12setLinkStateE16IO80211LinkStatej",
            470: VIRTUAL + "34setAwdlCurrentChannelSequenceIndexEj",
            474: VIRTUAL + "18configureAQMOutputEv",
            481: VIRTUAL + "14p2pMulticastTxEPP20IO80211NetworkPacketj",
            483: VIRTUAL + "18freePendingPacketsEPP20IO80211NetworkPacketj",
            484: VIRTUAL + "33_RESERVEDIO80211VirtualInterface0Ev",
            499: VIRTUAL + "34_RESERVEDIO80211VirtualInterface15Ev",
        }),
    },
    "14": {
        "IO80211Controller": (0x128, 471, {
            357: CONTROLLER + "18setHardwareAddressEPK17IOEthernetAddress",
            394: PURE,
            395: CONTROLLER + "15createWorkQueueEv",
            396: "__ZNK17IO80211Controller12getWorkQueueEv",
            400: CONTROLLER + "21useAppleRSNSupplicantEP23IO80211VirtualInterface",
            407: CONTROLLER + "24apple80211SkywalkRequestEjiP23IO80211SkywalkInterfacePvS2_",
            408: PURE,
            412: CONTROLLER + "13enableFeatureE18IO80211FeatureCodePv",
            413: PURE,
            420: PURE,
            436: CONTROLLER + "26getFaultReporterFromDriverEv",
            444: CONTROLLER + "15attachInterfaceEP8OSObjectP9IOService",
            452: CONTROLLER + "7disableEP23IO80211SkywalkInterface",
            469: CONTROLLER + "11postMessageEjPvmjS0_",
            470: CONTROLLER + "16setMulticastListEPK10ether_addrj",
        }),
        "IO80211InfraProtocol": (0x120, 682, {
            128: "__ZN18IOSkywalkInterface13willTerminateEP9IOServicej",
            291: INFRA + "18setInterfaceEnableEb",
            318: NETWORK + "24reportDetailedLinkStatusEPK14if_link_status",
            320: NETWORK + "21deregisterLogicalLinkEv",
            333: INFRA + "18getHardwareAddressEP10ether_addr",
            334: INFRA + "18setHardwareAddressEP10ether_addr",
            354: INFRA + "11postMessageEjPvmb",
            367: INFRA + "17isDebounceOnGoingEv",
            368: INFRA + "12setLinkStateE16IO80211LinkStatejbj",
            369: INFRA + "9linkStateEv",
            389: INFRA + "16getWmeTxCountersEPy",
            392: INFRA + "8willRoamEP10ether_addrj",
            406: INFRA + "24createLinkQualityMonitorEP11IO80211PeerP9IOService",
            412: SKYWALK + "4initEP9IOService",
            415: SKYWALK + "14setSelfMacAddrEP10ether_addr",
            416: SKYWALK + "13getPacketPoolEP8OSString",
            427: SKYWALK + "15getCurrentBssidEv",
            445: SKYWALK + "9getRingMDEP20IO80211APIUserClienty",
            446: INFRA + "20setLinkStateInternalE16IO80211LinkStatejbjR34apple80211_link_changed_event_data",
            448: INFRA + "15setCurrentBssidEP10ether_addr",
            450: INFRA + "20getWCL_TX_RX_LATENCYEP28apple80211_wcl_tx_rx_latency",
        }),
        "IO80211AWDLProtocol": (0x120, 547, {
            206: VIRTUAL + "6attachEP9IOService",
            334: VIRTUAL + "18setHardwareAddressEP10ether_addr",
            353: VIRTUAL + "17createPeerManagerEv",
            354: VIRTUAL + "11postMessageEjPvmb",
            363: VIRTUAL + "21logSkywalkTxReqPacketEP20IO80211NetworkPacketP20PacketSkywalkScratchPh17apple80211_wme_acb",
            368: SKYWALK + "12setLinkStateE16IO80211LinkStatejbj",
            389: VIRTUAL + "16getWmeTxCountersEPy",
            391: VIRTUAL + "15enabledBySystemEv",
            408: VIRTUAL + "20getP2PSkywalkPeerMgrEv",
            415: SKYWALK + "14setSelfMacAddrEP10ether_addr",
            445: SKYWALK + "9getRingMDEP20IO80211APIUserClienty",
            446: VIRTUAL + "4initEP17IO80211ControllerP10ether_addrjPKc",
            447: VIRTUAL + "12setLinkStateE16IO80211LinkStatej",
            456: VIRTUAL + "18configureAQMOutputEv",
            463: VIRTUAL + "14p2pMulticastTxEPP20IO80211NetworkPacketj",
            468: VIRTUAL + "20reportTransmitStatusEP6__mbufiP14packet_info_tx",
            469: VIRTUAL + "33_RESERVEDIO80211VirtualInterface0Ev",
            484: VIRTUAL + "34_RESERVEDIO80211VirtualInterface15Ev",
        }),
    },
}
# macOS 27's, as an arm64 kernel has them: it runs on no Intel Mac.
EXPECTED["27"] = {
    "IO80211Controller": (0x128, 471, {
        468: "__ZN17IO80211Controller16setMulticastListEPK10ether_addrj",
        469: "__ZN17IO80211Controller23getTotalRxUnicastFramesER24apple80211_tracker_stats",
        470: "__ZN17IO80211Controller34reportsPerInterfacePeerCacheLimitsEv",
    }),
    "IO80211InfraProtocol": (0x130, 690, {
        328: NETWORK + "13getTSOOptionsEPNS_19IOSkywalkTSOOptionsE",
        329: NETWORK + "17ipsecOffloadSAAddEP16ipsec_offload_saPy",
        333: NETWORK + "24ipsecOffloadPolicyDeleteEy",
        334: NETWORK + "35_RESERVEDIOSkywalkNetworkInterface0Ev",
        366: INFRA + "11postMessageEjPvmb",
        367: INFRA + "21postMessageOutOfOrderEjPvmb",
        460: SKYWALK + "20postPeerPresenceDoneEP10ether_addrb",
        463: SKYWALK + "23getTotalRxUnicastFramesER34apple80211_tracker_interface_stats",
        474: SKYWALK + "12syncDPSStatsEP26apple82011_postMessage_dps",
        475: INFRA + "12setLinkStateE16IO80211LinkStatejbjj",
        481: INFRA + "13createLQMDataEv",
        482: INFRA + "16setBT_COEX_FLAGSEP21apple80211_state_data",
        483: PURE,
    }),
}
# The older kind, whose requests come by number, with nothing pure.
EXPECTED["13"] = EXPECTED["12"] = {
    "IO80211Controller": (0x418, 457, {
        310: CONTROLLER + "6enableEP18IONetworkInterface",
        314: CONTROLLER + "15createInterfaceEv",
        403: CONTROLLER + "16apple80211_ioctlEP16IO80211InterfaceP23IO80211VirtualInterfaceP7__ifnetmPv",
        408: CONTROLLER + "24apple80211SkywalkRequestEjiP23IO80211SkywalkInterfacePv",
        429: CONTROLLER + "11inputPacketEP6__mbuf",
        440: CONTROLLER + "7disableEP23IO80211SkywalkInterface",
    }),
    "IO80211Interface": (0x340, 363, {
        267: "__ZN16IO80211Interface4initEP19IONetworkController",
        300: "__ZN16IO80211Interface14performCommandEP19IONetworkControllermPvS2_",
        342: "__ZN16IO80211Interface12setLinkStateE16IO80211LinkStatej",
        346: "__ZN16IO80211Interface14handleDebugCmdEP24apple80211_debug_command",
    }),
}
# Two methods came to the network controller with macOS 13. Before it Graft finds others in their slots,
# and passes over a reserved one's name alone.
for release, sixth, seventh in (("13", "20allocatePacketNoWaitEj", "18setHardwareAssistsEjj"),
                                ("12", "29_RESERVEDIONetworkController6Ej", "29_RESERVEDIONetworkController7Ejj")):
    size, count, slots = EXPECTED[release]["IO80211Controller"]
    EXPECTED[release] = {**EXPECTED[release], "IO80211Controller": (size, count, {
        **slots, 329: "__ZN19IONetworkController" + sixth, 330: "__ZN19IONetworkController" + seventh})}
# macOS 11's controller has 16 bytes more, and no other slots.
EXPECTED["11"] = {**EXPECTED["12"], "IO80211Controller": (0x428, *EXPECTED["12"]["IO80211Controller"][1:])}
# Of the kexts with AWDL alone, whose interface's class leaves nothing open. macOS 12's and 11's has
# three methods more.
P2P = "__ZN19IO80211P2PInterface"
P2P_SLOTS = {
    18: VIRTUAL + "4freeEv",
    128: VIRTUAL + "13willTerminateEP9IOServicej",
    206: VIRTUAL + "6attachEP9IOService",
    241: VIRTUAL + "15errnoFromReturnEi",
    258: VIRTUAL + "21powerStateDidChangeToEmmP9IOService",
    266: VIRTUAL + "4initEP17IO80211ControllerP10ether_addrjPKc",
    267: P2P + "17createPeerManagerEP10ether_addrPP18IO80211PeerManager",
    269: VIRTUAL + "12setLinkStateE16IO80211LinkStatej",
    270: VIRTUAL + "36dequeueOutputPacketsWithServiceClassEj18IOMbufServiceClassPP6__mbufS3_PjPy",
    274: VIRTUAL + "11inputPacketEP6__mbufP15packet_info_tag",
    276: VIRTUAL + "29controllerDidChangePowerStateEP17IO80211ControllermjP9IOService",
    282: VIRTUAL + "11outputStartEj",
    284: P2P + "13setUnitNumberEPKc",
    285: P2P + "16initIfnetEparamsEP18ifnet_init_eparams",
    287: P2P + "14configureIfnetEv",
    303: VIRTUAL + "34_RESERVEDIO80211VirtualInterface15Ev",
    304: P2P + "29_RESERVEDIO80211P2PInterface0Ev",
    319: P2P + "30_RESERVEDIO80211P2PInterface15Ev",
}
MORE = {
    278: VIRTUAL + "16postPeerPresenceEP10ether_addriiiPc",
    279: VIRTUAL + "15postPeerAbsenceEP10ether_addr",
    280: VIRTUAL + "20postPeerPresenceIPv6EP10ether_addriiiPcPh",
}
EXPECTED["13"] = {**EXPECTED["13"], "IO80211P2PInterface": (0x220, 320, P2P_SLOTS)}
for older in ("12", "11"):
    EXPECTED[older] = {**EXPECTED[older], "IO80211P2PInterface": (0x228, 323, {
        **{slot + 3 if slot >= 278 else slot: name for slot, name in P2P_SLOTS.items()}, **MORE})}
# Methods that a kext cannot leave to the family. On macOS 14 its own answers nothing where it needs
# something, and the kernel panics. On 13 and older its own has it do the handshake of a network with
# a password, which the host's station does, and every such join fails. Only the kext's attach has 13's
# Wi-Fi service find the interface. macOS 14's six requests are pure, so Graft goes by their names in
# Apple's own driver, the types of what they take included.
SUPPLICANT = "__ZN9ReimsWlan21useAppleRSNSupplicantEP"
STATION = "__ZN18ReimsWlanInterface"
ANSWERED = {
    "14": {"ReimsWlan": ["__ZN9ReimsWlan16getDriverTextLogEv"],
           "ReimsWlanInterface": [STATION + method for method in (
               "15getROAM_PROFILEEP33apple80211_roam_profile_band_data",
               "15setROAM_PROFILEEP33apple80211_roam_profile_band_data",
               "26getWCL_VALID_CHANNEL_COUNTEPm",
               "26getWCL_P2P_STATUS_FOR_SCANEP16p2pStatusForScan",
               "25setBTCOEX_DISABLE_ULOFDMAEPj",
               "16setWCL_ASSOCIATEEP27apple80211_assoc_candidates")]},
    **{release: {"ReimsWlan": [SUPPLICANT + "16IO80211Interface", SUPPLICANT + "23IO80211VirtualInterface"]}
       for release in ("13", "12", "11")},
}
ANSWERED["13"] = {**ANSWERED["13"], "ReimsWlanInterface": [STATION + "21attachToDataLinkLayerEjPv"]}
# The same of awdl0's class, whose method for a new address is pure too.
AWDL_ANSWERED = {release: "__ZN13ReimsWlanAwdl13setMacAddressER10ether_addr" for release in ("26", "15")}
# The first of the requests, which are pure to the last slot.
REQUESTS = {"27": 484, "26": 469, "15": 465, "14": 451}
AWDL_CLASSES = ("IO80211AWDLProtocol", "IO80211P2PInterface")
AWDL, AWDL_REQUESTS = "IO80211AWDLProtocol", {"26": 505, "15": 500, "14": 485}


def on_arm64(slot):
    """An x86-64 kernel's slot on arm64, and so a count of them."""
    return slot + (4 if slot >= 13 else 0) + (2 if slot >= 135 else 0)


def main(argv):
    if argv[4:] not in ([], ["awdl"]) or len(argv) < 4 or argv[1] not in EXPECTED or argv[2] not in ("x86_64", "arm64e"):
        raise SystemExit(__doc__)
    release = argv[1]
    expected = {n: e for n, e in EXPECTED[release].items() if n not in AWDL_CLASSES or argv[4:]}
    here = on_arm64 if argv[2] == "arm64e" and release != "27" else lambda slot: slot
    with open(argv[3], encoding="utf-8") as file:
        recorded = json.load(file)
    built = {c["name"]: c for c in recorded["classes"]}
    errors, checks = [], 0

    def check(ok, what):
        nonlocal checks
        checks += 1
        if not ok:
            errors.append(what)

    check(sorted(built) == sorted(expected), f"the classes are {sorted(built)}")
    for name, (size, count, slots) in expected.items():
        if name == "IO80211Controller" and argv[2] == "arm64e":
            named = {on_arm64(s): n for s, n in NAMED_ON_ARM64.items()} if release == "27" else NAMED_ON_ARM64
            slots = {**slots, **named}
        count, slots = here(count), {here(slot): want for slot, want in slots.items()}
        layout = built.get(name, {"size": 0, "slots": []})
        check(layout["size"] == size, f"{name} has {layout['size']:#x} bytes, not {size:#x}")
        check(len(layout["slots"]) == count, f"{name} has {len(layout['slots'])} slots, not {count}")
        for slot, want in slots.items():
            have = layout["slots"][slot] if slot < len(layout["slots"]) else "nothing"
            check(have == want, f"{name}'s slot {slot} is {have}, not {want}")
    if release in REQUESTS:
        requests = built.get("IO80211InfraProtocol", {"slots": []})["slots"][here(REQUESTS[release]):]
        check(requests and set(requests) == {PURE}, "a request is not pure")
    consumers = {c["name"]: c["slots"] for c in recorded["consumers"]}
    for name, methods in ANSWERED.get(release, {}).items():
        if argv[4:]:  # the driver with AWDL has other names (Release.h)
            direct = name.replace("ReimsWlan", "ReimsWlanDirect")
            methods = [m.replace(f"{len(name)}{name}", f"{len(direct)}{direct}") for m in methods]
            name = direct
        for method in methods:
            check(method in consumers.get(name, []), f"{name} has no {method}, and macOS's own or none is called")
    if argv[4:] and release in AWDL_ANSWERED:
        check(AWDL_ANSWERED[release] in consumers.get("ReimsWlanAwdl", []), "awdl0's address goes by another type")
    if AWDL in expected:
        requests = built.get(AWDL, {"slots": []})["slots"][here(AWDL_REQUESTS[release]):]
        check(requests and set(requests) == {PURE}, "a request of AWDL's is not pure")
    for error in errors:
        print(f"layouts_check: macOS {release}: {error}", file=sys.stderr)
    if errors:
        return 1
    print(f"layouts_check: OK ({checks} checks, macOS {release}, {argv[2]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
