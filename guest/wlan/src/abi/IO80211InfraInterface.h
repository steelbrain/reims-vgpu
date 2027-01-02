// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IO80211InfraInterface, a class of Apple's on macOS 26.7, or on 15.8 where RWLN_MACOS is 15
// (both x86-64), or on 27.3 where it is 27 (arm64): its size, its virtual methods in their slots'
// order and the methods it exports. A number is a slot of macOS 26's, counted from the vtable's
// first word; where another release has a method more or less, its slots from there on are a few
// off. A return type is not in a method's exported name, so those of methods we neither call nor
// override are a guess.
// macOS 14's is in macos14.

#pragma once

#include "Release.h"

#if RWLN_MACOS < 15
#include "macos14/IO80211InfraInterface.h"
#else

#include "IO80211SkywalkInterface.h"
#include <stdint.h>

struct ether_addr;
struct __mbuf;
class IO80211NetworkPacket;
class IO80211Peer;
class IOSkywalkPacketBufferPool;
class IOSkywalkPacketQueue;
struct PacketSkywalkScratch;
struct TxCompletionEnqueueStats;
struct TxSubmissionDequeueStats;
struct __ifnet;
struct apple80211_ManagementInformationBasedot11_counters;
struct apple80211_cca_report;
struct apple80211_channel;
struct apple80211_chip_counters_rx;
struct apple80211_chip_counters_tx;
struct apple80211_chip_error_counters_tx;
struct apple80211_frame_counters;
struct apple80211_infra_specific_stats;
struct apple80211_interface_availability;
struct apple80211_lqm_summary;
struct apple80211_rx_data_stall_report;
struct apple80211_scan_data;
struct apple80211_stat_report;
struct apple80211_state_data;
struct apple80211_wcl_advisory_info;
struct apple80211_wcl_tx_rx_latency;
struct apple80211_wcl_update_link_state;
struct ether_header;
struct ifnet_init_eparams;
struct mloAddrArray;
struct nicproxy_info_s;
struct packet_info_tag;
struct sockaddr_dl;
#ifndef RWLN_ENUM_IO80211LinkState
#define RWLN_ENUM_IO80211LinkState
enum IO80211LinkState : uint32_t {};
#endif
#ifndef RWLN_ENUM_apple80211_wme_ac
#define RWLN_ENUM_apple80211_wme_ac
enum apple80211_wme_ac : uint32_t {};
#endif

static constexpr unsigned long kIO80211InfraInterfaceSize = RWLN_MACOS >= 26 ? 0x130 : 0x120;

class IO80211InfraInterface : public IO80211SkywalkInterface {
#if RWLN_MACOS >= 26
	OSDeclareAbstractStructors(IO80211InfraInterface)
#else
	OSDeclareDefaultStructors(IO80211InfraInterface)
#endif

public:
	// Apple overrides these, so a qualified call must name this class's own.
	bool init() override; // 19
	void free() override; // 20
	// 135
	IOReturn configureReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override;
	// 136
	IOReturn updateReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override;
	bool start(IOService *a1) override; // 186
	void stop(IOService *a1) override; // 187
	IOReturn setPowerState(unsigned long a1, IOService *a2) override; // 255
	// 286
	IOReturn initBSDInterfaceParameters(ifnet_init_eparams *a1, sockaddr_dl **a2) override;
	IOReturn prepareBSDInterface(__ifnet *a1, uint32_t a2) override; // 287
	IOReturn processBSDCommand(__ifnet *a1, uint32_t a2, void *a3) override; // 292
	void setInterfaceEnable(bool a1) override; // 296
	uint32_t getHardwareAssists() override; // 308
	IOReturn bpfTap(uint32_t a1, uint32_t a2) override; // 318
	IOReturn hwConfigNicProxyData(nicproxy_info_s *a1) override; // 343
	IOReturn postMessage(uint32_t a1, void *a2, unsigned long a3, bool a4) override; // 357
#if RWLN_MACOS >= 27
	IOReturn postMessageOutOfOrder(uint32_t a1, void *a2, unsigned long a3, bool a4) override;
#endif
	// 359
	void recordOutputPackets(TxSubmissionDequeueStats *a1, TxSubmissionDequeueStats *a2) override;
	// 361
	void logTxPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2, apple80211_wme_ac a3,
	        bool a4) override;
	// 362
	void logTxCompletionPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2, uint8_t *a3,
	        apple80211_wme_ac a4, int a5, uint32_t a6, bool a7, bool a8) override;
	// 363
	void recordCompletionPackets(TxCompletionEnqueueStats *a1, TxCompletionEnqueueStats *a2) override;
	// 364
	IOReturn inputPacket(IO80211NetworkPacket *a1, packet_info_tag *a2, ether_header *a3, bool *a4,
	        bool a5) override;
	IOReturn pendingPackets(uint8_t a1) override; // 367
	IOReturn packetSpace(uint8_t a1) override; // 368
	bool isDebounceOnGoing() override; // 370
#if RWLN_MACOS < 26
	// 370 on macOS 15
	bool setLinkState(IO80211LinkState a1, uint32_t a2, bool a3, uint32_t a4) override;
#endif
	uint32_t linkState() override; // 371
	// 372
	IOReturn setScanningState(uint32_t a1, bool a2, apple80211_scan_data *a3, int a4) override;
	void setDataPathState(bool a1) override; // 373
	IO80211ScanManager *getScanManager() override; // 374
	void updateLinkParameters(apple80211_interface_availability *a1) override; // 376
	void updateInterfaceCoexRiskPct(uint64_t a1) override; // 377
	IOReturn setLQM(uint64_t a1) override; // 378
	void updateLinkStatus() override; // 379
	void updateLinkStatusGated() override; // 380
	// 381
	void setInterfaceExtendedCCA(apple80211_channel a1, apple80211_cca_report *a2) override;
	void setInterfaceCCA(apple80211_channel a1, int a2) override; // 382
	void setInterfaceNF(apple80211_channel a1, long long a2) override; // 383
	void setInterfaceOFDMDesense(apple80211_channel a1, long long a2) override; // 384
	void setDebugFlags(uint64_t a1, uint32_t a2) override; // 386
	uint32_t debugFlags() override; // 387
	// 388
	void setInterfaceChipCounters(apple80211_stat_report *a1, apple80211_chip_counters_tx *a2,
	        apple80211_chip_error_counters_tx *a3, apple80211_chip_counters_rx *a4) override;
	// 389
	void setInterfaceMIBdot11(apple80211_stat_report *a1,
	        apple80211_ManagementInformationBasedot11_counters *a2) override;
	// 390
	void setFrameStats(apple80211_stat_report *a1, apple80211_frame_counters *a2) override;
	// 391
	void setInfraSpecificFrameStats(apple80211_stat_report *a1,
	        apple80211_infra_specific_stats *a2) override;
#if RWLN_MACOS >= 26
	// 392
	void setRxDataStallStats(apple80211_stat_report *a1, apple80211_rx_data_stall_report *a2) override;
#endif
	IOReturn getWmeTxCounters(uint64_t *a1) override; // 393
	void setPeerManagerLogFlag(uint32_t a1, uint32_t a2, uint32_t a3) override; // 394
	bool setWoWEnabled(bool a1) override; // 395
	bool wowEnabled() override; // 396
#if RWLN_MACOS >= 26
	IOReturn createLinkQualityMonitor(IO80211Peer *a1, bool a2) override; // 408
#else
	IOReturn createLinkQualityMonitor(IO80211Peer *a1, IOService *a2) override;
#endif
	IOReturn releaseLinkQualityMonitor(IO80211Peer *a1) override; // 409
	uint32_t getAssocState() override; // 429
	IOReturn getLQMSummary(apple80211_lqm_summary *a1) override; // 440

	// Its own, slots 463 to 470, 462 to 466 on macOS 15, and one more on 27.
#if RWLN_MACOS >= 26
	// 463
	virtual bool setLinkState(IO80211LinkState a1, uint32_t a2, bool a3, uint32_t a4, uint32_t a5);
	// 464
	virtual bool setLinkStateInternal(IO80211LinkState a1, uint32_t a2, bool a3, uint32_t a4,
	        uint32_t a5);
#else
	virtual bool setLinkStateInternal(IO80211LinkState a1, uint32_t a2, bool a3, uint32_t a4);
#endif
	virtual void setCurrentApAddress(ether_addr *a1); // 465
	virtual IOReturn setWCL_ADVISORTY_INFO(apple80211_wcl_advisory_info *a1); // 466
	virtual IOReturn getWCL_TX_RX_LATENCY(apple80211_wcl_tx_rx_latency *a1); // 467
#if RWLN_MACOS >= 26
	virtual IOReturn setWCL_LINK_STATE_UPDATE(apple80211_wcl_update_link_state *a1); // 468
#endif
	virtual IOReturn createLQMData(); // 469
#if RWLN_MACOS >= 27
	virtual IOReturn setBT_COEX_FLAGS(apple80211_state_data *a1);
#endif
#if RWLN_MACOS >= 26
	virtual IOReturn setMacAddress(mloAddrArray &a1) = 0; // 470
#endif

	IOReturn registerInfraEthernetInterface(IOSkywalkEthernetInterface::RegistrationInfo *info,
	        IOSkywalkPacketQueue **queues, uint32_t count, IOSkywalkPacketBufferPool *txPool,
	        IOSkywalkPacketBufferPool *rxPool);

protected:
	uint8_t opaqueIO80211InfraInterface[kIO80211InfraInterfaceSize - sizeof(IO80211SkywalkInterface)];
};

static_assert(sizeof(IO80211InfraInterface) == kIO80211InfraInterfaceSize,
              "IO80211InfraInterface has another size");

#endif
