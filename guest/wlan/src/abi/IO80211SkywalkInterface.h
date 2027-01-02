// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IO80211SkywalkInterface, a class of Apple's on macOS 26.7, or on 15.8 where RWLN_MACOS is 15
// (both x86-64), or on 27.3 where it is 27 (arm64): its size, its virtual methods in their slots'
// order and the methods it exports. A number is a slot of macOS 26's, counted from the vtable's
// first word; where another release has a method more or less, its slots from there on are a few
// off. A return type is not in a method's exported name, so those of methods we neither call nor
// override are a guess.
// macOS 14's is in macos14.

#pragma once

#include "Release.h"

#if RWLN_MACOS < 15
#include "macos14/IO80211SkywalkInterface.h"
#else

#include "IOSkywalkEthernetInterface.h"
#include <stdint.h>

struct ether_addr;
struct __mbuf;
class CCLogStream;
class IO80211APIUserClient;
class IO80211Controller;
class IO80211FlowQueue;
class IO80211FlowQueueHash;
class IO80211NetworkPacket;
class IO80211Peer;
class IO80211PeerManager;
class IO80211ScanManager;
class IO80211WorkQueue;
class IOSkywalkPacketBufferPool;
class IOSkywalkPacketQueue;
class IOSkywalkRxCompletionQueue;
class IOSkywalkTxCompletionQueue;
class IOSkywalkTxSubmissionQueue;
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
struct apple80211_data_path_interface_stats;
struct apple80211_data_path_peer_stats;
struct apple80211_debug_command;
struct apple80211_frame_counters;
struct apple80211_infra_specific_stats;
struct apple80211_interface_availability;
struct apple80211_latency_all_ac;
struct apple80211_lqm_summary;
struct apple80211_rx_data_stall_report;
struct apple80211_scan_data;
struct apple80211_stat_report;
struct apple80211_tracker_interface_stats;
struct apple82011_postMessage_dps;
struct ether_header;
struct ifnet_init_eparams;
struct packet_info_tag;
struct sockaddr_dl;
struct userPrintCtx;
#ifndef RWLN_ENUM_IO80211LinkState
#define RWLN_ENUM_IO80211LinkState
enum IO80211LinkState : uint32_t {};
#endif
#ifndef RWLN_ENUM_apple80211_wme_ac
#define RWLN_ENUM_apple80211_wme_ac
enum apple80211_wme_ac : uint32_t {};
#endif

static constexpr unsigned long kIO80211SkywalkInterfaceSize = RWLN_MACOS >= 26 ? 0x128 : 0x118;

class IO80211SkywalkInterface : public IOSkywalkEthernetInterface {
#if RWLN_MACOS >= 26
	OSDeclareDefaultStructors(IO80211SkywalkInterface)
#else
	OSDeclareAbstractStructors(IO80211SkywalkInterface)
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
	// 240
	IOReturn newUserClient(task *a1, void *a2, uint32_t a3, OSDictionary *a4,
	        IOUserClient **a5) override;
	const char *stringFromReturn(int a1) override; // 242
	int errnoFromReturn(int a1) override; // 243
	IOReturn setPowerState(unsigned long a1, IOService *a2) override; // 255
	unsigned long maxCapabilityForDomainState(unsigned long a1) override; // 256
	unsigned long initialPowerStateForDomainState(unsigned long a1) override; // 257
	IOReturn enable(uint32_t a1) override; // 268
	IOReturn disable(uint32_t a1) override; // 269
	// 286
	IOReturn initBSDInterfaceParameters(ifnet_init_eparams *a1, sockaddr_dl **a2) override;
	IOReturn prepareBSDInterface(__ifnet *a1, uint32_t a2) override; // 287
	IOReturn processBSDCommand(__ifnet *a1, uint32_t a2, void *a3) override; // 292
	void setInterfaceEnable(bool a1) override; // 296
	void setRunningState(bool a1) override; // 297
	IOReturn handleChosenMedia(uint32_t a1) override; // 298
	IOReturn getSupportedMediaArray(uint32_t *a1, uint32_t *a2) override; // 299
	uint32_t getFeatureFlags() override; // 313
	const char *classNameOverride() override; // 321
	IOReturn getHardwareAddress(ether_addr *a1) override; // 335
	IOReturn setHardwareAddress(ether_addr *a1) override; // 336
	void setPromiscuousModeEnable(bool a1, uint32_t a2) override; // 341

	// Its own, slots 355 to 462, 354 to 461 on macOS 15, and three more on 27.
	virtual IO80211PeerManager *createPeerManager(); // 355
	virtual IO80211Peer *createPeer(uint8_t const *a1, IO80211PeerManager *a2); // 356
	virtual IOReturn postMessage(uint32_t a1, void *a2, unsigned long a3, bool a4); // 357
#if RWLN_MACOS >= 27
	virtual IOReturn postMessageOutOfOrder(uint32_t a1, void *a2, unsigned long a3, bool a4);
#endif
	// 358
	virtual IOReturn reportDataPathEvents(uint32_t a1, void *a2, unsigned long a3, bool a4);
	// 359
	virtual void recordOutputPackets(TxSubmissionDequeueStats *a1, TxSubmissionDequeueStats *a2);
	virtual void recordOutputPacket(apple80211_wme_ac a1, int a2, int a3); // 360
	// 361
	virtual void logTxPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2, apple80211_wme_ac a3,
	        bool a4);
	// 362
	virtual void logTxCompletionPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2,
	        uint8_t *a3, apple80211_wme_ac a4, int a5, uint32_t a6, bool a7, bool a8);
	// 363
	virtual void recordCompletionPackets(TxCompletionEnqueueStats *a1, TxCompletionEnqueueStats *a2);
	// 364
	virtual IOReturn inputPacket(IO80211NetworkPacket *a1, packet_info_tag *a2, ether_header *a3,
	        bool *a4, bool a5);
	// 365
	virtual IOReturn forwardInfraRelayPackets(IO80211NetworkPacket *a1, ether_header *a2);
	// 366
	virtual void logSkywalkTxReqPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2,
	        uint8_t *a3, apple80211_wme_ac a4, bool a5);
	virtual IOReturn pendingPackets(uint8_t a1); // 367
	virtual IOReturn packetSpace(uint8_t a1); // 368
	virtual bool isChipInterfaceReady(); // 369
	virtual bool isDebounceOnGoing(); // 370
#if RWLN_MACOS < 26
	// 370 on macOS 15
	virtual bool setLinkState(IO80211LinkState a1, uint32_t a2, bool a3, uint32_t a4);
#endif
	virtual uint32_t linkState(); // 371
	// 372
	virtual IOReturn setScanningState(uint32_t a1, bool a2, apple80211_scan_data *a3, int a4);
	virtual void setDataPathState(bool a1); // 373
	virtual IO80211ScanManager *getScanManager(); // 374
	virtual IO80211Controller *getController(); // 375
	virtual void updateLinkParameters(apple80211_interface_availability *a1); // 376
	virtual void updateInterfaceCoexRiskPct(uint64_t a1); // 377
	virtual IOReturn setLQM(uint64_t a1); // 378
	virtual void updateLinkStatus(); // 379
	virtual void updateLinkStatusGated(); // 380
	// 381
	virtual void setInterfaceExtendedCCA(apple80211_channel a1, apple80211_cca_report *a2);
	virtual void setInterfaceCCA(apple80211_channel a1, int a2); // 382
	virtual void setInterfaceNF(apple80211_channel a1, long long a2); // 383
	virtual void setInterfaceOFDMDesense(apple80211_channel a1, long long a2); // 384
	virtual IOReturn removePacketQueue(IO80211FlowQueueHash *a1); // 385
	virtual void setDebugFlags(uint64_t a1, uint32_t a2); // 386
	virtual uint32_t debugFlags(); // 387
	// 388
	virtual void setInterfaceChipCounters(apple80211_stat_report *a1, apple80211_chip_counters_tx *a2,
	        apple80211_chip_error_counters_tx *a3, apple80211_chip_counters_rx *a4);
	// 389
	virtual void setInterfaceMIBdot11(apple80211_stat_report *a1,
	        apple80211_ManagementInformationBasedot11_counters *a2);
	// 390
	virtual void setFrameStats(apple80211_stat_report *a1, apple80211_frame_counters *a2);
	// 391
	virtual void setInfraSpecificFrameStats(apple80211_stat_report *a1,
	        apple80211_infra_specific_stats *a2);
#if RWLN_MACOS >= 26
	// 392
	virtual void setRxDataStallStats(apple80211_stat_report *a1, apple80211_rx_data_stall_report *a2);
#endif
	virtual IOReturn getWmeTxCounters(uint64_t *a1); // 393
	virtual void setPeerManagerLogFlag(uint32_t a1, uint32_t a2, uint32_t a3); // 394
	virtual bool setWoWEnabled(bool a1); // 395
	virtual bool wowEnabled(); // 396
	virtual IOReturn printDataPath(userPrintCtx *a1); // 397
	virtual uint32_t getDataQueueDepth(); // 398
	virtual IO80211FlowQueue *findOrCreateFlowQueue(IO80211FlowQueueHash a1); // 399
	// 400
	virtual IO80211FlowQueue *findOrCreateFlowQueueWithCache(IO80211FlowQueueHash a1, bool *a2);
	virtual IO80211FlowQueue *findExistingFlowQueue(IO80211FlowQueueHash a1); // 401
	virtual IOReturn removePacketQueue(IO80211FlowQueueHash const *a1); // 402
	virtual void flushPacketQueues(); // 403
	virtual IOReturn cachePeer(ether_addr *a1, uint32_t *a2); // 404
	virtual bool shouldLog(uint64_t a1); // 405
	virtual void vlogDebug(uint64_t a1, char const *a2, __builtin_va_list a3); // 406
	virtual void vlogDebugBPF(uint64_t a1, char const *a2, __builtin_va_list a3); // 407
#if RWLN_MACOS >= 26
	virtual IOReturn createLinkQualityMonitor(IO80211Peer *a1, bool a2); // 408
#else
	virtual IOReturn createLinkQualityMonitor(IO80211Peer *a1, IOService *a2);
#endif
	virtual IOReturn releaseLinkQualityMonitor(IO80211Peer *a1); // 409
	virtual IO80211PeerManager *getP2PSkywalkPeerMgr(); // 410
	virtual int isCommandProhibited(int a1); // 411
	virtual IO80211Peer *findPeer(ether_addr &a1); // 412
	virtual void setNotificationProperty(OSSymbol const *a1, OSObject const *a2); // 413
	virtual OSDictionary *getWorkerMatchingDict(OSString *a1); // 414
	virtual bool init(IOService *a1, ether_addr *a2); // 415
	virtual bool isInterfaceEnabled(); // 416
	virtual ether_addr *getSelfMacAddr(); // 417
#if RWLN_MACOS < 26
	virtual IOReturn setMacAddress(ether_addr &a1) = 0; // 417 on macOS 15
#endif
	virtual IOSkywalkPacketBufferPool *getPacketPool(OSString *a1); // 418
	virtual CCLogStream *getLogger() const; // 419
	virtual IOReturn handleSIOCSIFADDR(); // 420
	virtual IOReturn debugHandler(apple80211_debug_command *a1); // 421
	virtual IOReturn statsDump(); // 422
	virtual IOReturn powerOnNotification(); // 423
	virtual IOReturn powerOffNotification(); // 424
	virtual uint32_t getTxQueueDepth(); // 425
	virtual uint32_t getRxQueueCapacity(); // 426
	virtual void updateRxCounter(uint64_t a1); // 427
	virtual IOSkywalkPacketQueue *getMultiCastQueue(); // 428
	virtual uint32_t getAssocState(); // 429
	virtual void notifyQueueState(apple80211_wme_ac a1, uint16_t a2); // 430
	virtual uint16_t getTxHeadroom(); // 431
	virtual IOSkywalkRxCompletionQueue *getRxCompQueue(); // 432
	virtual IOSkywalkTxCompletionQueue *getTxCompQueue(); // 433
	virtual IOSkywalkTxSubmissionQueue *getTxSubQueue(apple80211_wme_ac a1); // 434
	virtual IOSkywalkPacketBufferPool *getTxPacketPool(); // 435
	virtual IOSkywalkPacketBufferPool *getRxPacketPool(); // 436
	virtual IOReturn enableDatapath(); // 437
	virtual IOReturn disableDatapath(); // 438
	virtual uint8_t getNumTxQueues(); // 439
	virtual IOReturn getLQMSummary(apple80211_lqm_summary *a1); // 440
	virtual uint32_t getEventPipeSize(); // 441
	virtual IOReturn createEventPipe(IO80211APIUserClient *a1); // 442
	virtual void destroyEventPipe(IO80211APIUserClient *a1); // 443
	virtual void setUserBufferInfo(IOMemoryDescriptor *a1, uint64_t a2); // 444
	// 445
	virtual IOReturn postMessageIOUC(char const *a1, uint32_t a2, void *a3, unsigned long a4);
	virtual bool isIOUCPipeOpened(); // 446
	virtual IOMemoryDescriptor *getRingMD(IO80211APIUserClient *a1, uint64_t a2); // 447
	virtual IOReturn attachPeer(ether_addr *a1); // 448
	virtual IOReturn detachPeer(ether_addr *a1); // 449
#if RWLN_MACOS >= 27
	virtual void postPeerPresenceDone(ether_addr *a1, bool a2);
#endif
	virtual void setDebugTrafficReport(bool a1); // 450
	virtual IOReturn getDataPathInterfaceStats(apple80211_data_path_interface_stats *a1); // 451
#if RWLN_MACOS >= 27
	virtual IOReturn getTotalRxUnicastFrames(apple80211_tracker_interface_stats &a1);
#endif
	virtual IOReturn getDataPathPeerStats(apple80211_data_path_peer_stats *a1); // 452
	virtual IOReturn getLastQueuePacketTime(ether_addr *a1); // 453
	virtual IOReturn getLastRxUnicastLinkActivityTime(ether_addr *a1); // 454
	virtual void updateInterfaceDataStats(apple80211_data_path_interface_stats *a1); // 455
	virtual void updatePeerDataStats(apple80211_data_path_peer_stats *a1); // 456
	virtual void logTxLatency(uint8_t *a1, uint32_t a2, uint64_t a3); // 457
	virtual void logRxLatency(uint32_t a1, uint64_t a2); // 458
	// 459
	virtual IOReturn getNClearTxRxLatency(apple80211_latency_all_ac *a1,
	        apple80211_latency_all_ac *a2);
	virtual IOReturn getLastTxTimeStamp(uint64_t &a1); // 460
	virtual IOReturn getLastRxTimeStamp(uint64_t &a1); // 461
#if RWLN_MACOS >= 26
	virtual IOReturn syncDPSStats(apple82011_postMessage_dps *a1); // 462
#endif

	uint32_t getInterfaceRole();
	void setInterfaceRole(uint32_t role);
	uint32_t getInterfaceId();
	IO80211WorkQueue *getWorkQueue();
	IO80211PeerManager *getPeerManager();
	void setInterfaceId(uint32_t id);

protected:
	uint8_t opaqueIO80211SkywalkInterface[kIO80211SkywalkInterfaceSize -
	                                      sizeof(IOSkywalkEthernetInterface)];
};

static_assert(sizeof(IO80211SkywalkInterface) == kIO80211SkywalkInterfaceSize,
              "IO80211SkywalkInterface has another size");

#endif
