// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in ../NOTICE, which says where this one is from.
//
// IO80211InfraInterface, a class of Apple's, on macOS 14.8 (x86-64): its size, its virtual methods
// in their slots' order and the methods it exports. A number is a slot, counted from the vtable's
// first word. A return type is not in a method's exported name, so those of methods we neither call
// nor override are a guess.

#pragma once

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
struct apple80211_link_changed_event_data;
struct apple80211_lqm_summary;
struct apple80211_scan_data;
struct apple80211_stat_report;
struct apple80211_wcl_advisory_info;
struct apple80211_wcl_tx_rx_latency;
struct ether_header;
struct ifnet_init_eparams;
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

class IO80211InfraInterface : public IO80211SkywalkInterface {
	OSDeclareDefaultStructors(IO80211InfraInterface)

public:
	// Apple overrides these, so a qualified call must name this class's own.
	bool init() override; // 19
	void free() override; // 20
	// 135
	IOReturn configureReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override;
	IOReturn updateReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override; // 136
	bool start(IOService *a1) override; // 186
	IOReturn initBSDInterfaceParameters(ifnet_init_eparams *a1, sockaddr_dl **a2) override; // 284
	IOReturn prepareBSDInterface(__ifnet *a1, uint32_t a2) override; // 285
	IOReturn processBSDCommand(__ifnet *a1, uint32_t a2, void *a3) override; // 290
	void setInterfaceEnable(bool a1) override; // 293
	uint32_t getHardwareAssists() override; // 305
	IOReturn bpfTap(uint32_t a1, uint32_t a2) override; // 315
	IOReturn getHardwareAddress(ether_addr *a1) override; // 335
	IOReturn setHardwareAddress(ether_addr *a1) override; // 336
	IOReturn postMessage(uint32_t a1, void *a2, unsigned long a3, bool a4) override; // 356
	// 358
	void recordOutputPackets(TxSubmissionDequeueStats *a1, TxSubmissionDequeueStats *a2) override;
	// 360
	void logTxPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2, apple80211_wme_ac a3,
	        bool a4) override;
	// 361
	void logTxCompletionPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2, uint8_t *a3,
	        apple80211_wme_ac a4, int a5, uint32_t a6, bool a7) override;
	// 362
	void recordCompletionPackets(TxCompletionEnqueueStats *a1,
	        TxCompletionEnqueueStats *a2) override;
	// 363
	IOReturn inputPacket(IO80211NetworkPacket *a1, packet_info_tag *a2, ether_header *a3,
	        bool *a4) override;
	IOReturn pendingPackets(uint8_t a1) override; // 366
	IOReturn packetSpace(uint8_t a1) override; // 367
	bool isDebounceOnGoing() override; // 369
	bool setLinkState(IO80211LinkState a1, uint32_t a2, bool a3, uint32_t a4) override; // 370
	uint32_t linkState() override; // 371
	// 372
	IOReturn setScanningState(uint32_t a1, bool a2, apple80211_scan_data *a3, int a4) override;
	void setDataPathState(bool a1) override; // 373
	IO80211ScanManager *getScanManager() override; // 374
	void updateLinkParameters(apple80211_interface_availability *a1) override; // 375
	void updateInterfaceCoexRiskPct(uint64_t a1) override; // 376
	IOReturn setLQM(uint64_t a1) override; // 377
	void updateLinkStatus() override; // 378
	void updateLinkStatusGated() override; // 379
	void setInterfaceExtendedCCA(apple80211_channel a1, apple80211_cca_report *a2) override; // 380
	void setInterfaceCCA(apple80211_channel a1, int a2) override; // 381
	void setInterfaceNF(apple80211_channel a1, long long a2) override; // 382
	void setInterfaceOFDMDesense(apple80211_channel a1, long long a2) override; // 383
	void setDebugFlags(uint64_t a1, uint32_t a2) override; // 385
	uint32_t debugFlags() override; // 386
	// 387
	void setInterfaceChipCounters(apple80211_stat_report *a1, apple80211_chip_counters_tx *a2,
	        apple80211_chip_error_counters_tx *a3, apple80211_chip_counters_rx *a4) override;
	// 388
	void setInterfaceMIBdot11(apple80211_stat_report *a1,
	        apple80211_ManagementInformationBasedot11_counters *a2) override;
	void setFrameStats(apple80211_stat_report *a1, apple80211_frame_counters *a2) override; // 389
	// 390
	void setInfraSpecificFrameStats(apple80211_stat_report *a1,
	        apple80211_infra_specific_stats *a2) override;
	IOReturn getWmeTxCounters(uint64_t *a1) override; // 391
	void setEnabledBySystem(bool a1) override; // 392
	bool enabledBySystem() override; // 393
	void willRoam(ether_addr *a1, uint32_t a2) override; // 394
	void setPeerManagerLogFlag(uint32_t a1, uint32_t a2, uint32_t a3) override; // 395
	bool setWoWEnabled(bool a1) override; // 396
	bool wowEnabled() override; // 397
	IOReturn createLinkQualityMonitor(IO80211Peer *a1, IOService *a2) override; // 408
	IOReturn releaseLinkQualityMonitor(IO80211Peer *a1) override; // 409
	uint32_t getAssocState() override; // 430
	IOReturn getLQMSummary(apple80211_lqm_summary *a1) override; // 441

	// Its own, slots 448 to 452.
	// 448
	virtual bool setLinkStateInternal(IO80211LinkState a1, uint32_t a2, bool a3, uint32_t a4,
	        apple80211_link_changed_event_data &a5);
	virtual void setPoweredOnByUser(bool a1); // 449
	virtual void setCurrentBssid(ether_addr *a1); // 450
	virtual IOReturn setWCL_ADVISORTY_INFO(apple80211_wcl_advisory_info *a1); // 451
	virtual IOReturn getWCL_TX_RX_LATENCY(apple80211_wcl_tx_rx_latency *a1); // 452

	IOReturn registerInfraEthernetInterface(IOSkywalkEthernetInterface::RegistrationInfo *info,
	        IOSkywalkPacketQueue **queues, uint32_t count, IOSkywalkPacketBufferPool *txPool,
	        IOSkywalkPacketBufferPool *rxPool);

protected:
	uint8_t opaqueIO80211InfraInterface[0x120 - sizeof(IO80211SkywalkInterface)];
};

static_assert(sizeof(IO80211InfraInterface) == 0x120, "IO80211InfraInterface has another size");
