// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2026 thanhnndev and contributors. The notice and licence text are in ../NOTICE,
// which says where this one is from.
//
// IO80211VirtualInterface, a class of Apple's, on macOS 14.8 (x86-64), whose interfaces are beside an
// adapter's station: its size, its virtual methods in their slots' order and the methods it exports.
// A number is a slot, counted from the vtable's first word. A return type is not in a method's
// exported name, so those of methods we neither call nor override are a guess.

#pragma once

#include "IO80211SkywalkInterface.h"
#include <stdint.h>

class IO80211Buffer;
class IO80211FlowQueueHash;
struct packet_info_tx;

static constexpr unsigned long kIO80211VirtualInterfaceSize = 0x120;

class IO80211VirtualInterface : public IO80211SkywalkInterface {
	OSDeclareDefaultStructors(IO80211VirtualInterface)

public:
	// Apple overrides these, so a qualified call must name this class's own.
	void free() override; // 20
	// 135
	IOReturn configureReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override;
	IOReturn updateReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override; // 136
	bool start(IOService *a1) override; // 186
	void stop(IOService *a1) override; // 187
	bool terminate(uint32_t a1) override; // 194
	bool attach(IOService *a1) override; // 208
	void detach(IOService *a1) override; // 209
	// 240
	IOReturn newUserClient(task *a1, void *a2, uint32_t a3, OSDictionary *a4, IOUserClient **a5)
	        override;
	const char *stringFromReturn(int a1) override; // 242
	IOReturn enable(uint32_t a1) override; // 268
	IOReturn prepareBSDInterface(__ifnet *a1, uint32_t a2) override; // 285
	IOReturn processBSDCommand(__ifnet *a1, uint32_t a2, void *a3) override; // 290
	void setInterfaceEnable(bool a1) override; // 293
	uint32_t getFeatureFlags() override; // 310
	IOReturn bpfTap(uint32_t a1, uint32_t a2) override; // 315
	IOReturn setHardwareAddress(ether_addr *a1) override; // 336
	void setMulticastAddresses(ether_addr const *a1, uint32_t a2) override; // 339
	IO80211PeerManager *createPeerManager() override; // 355
	IOReturn postMessage(uint32_t a1, void *a2, unsigned long a3, bool a4) override; // 356
	// 360
	void logTxPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2, apple80211_wme_ac a3,
	        bool a4) override;
	// 361
	void logTxCompletionPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2, uint8_t *a3,
	        apple80211_wme_ac a4, int a5, uint32_t a6, bool a7) override;
	// 363
	IOReturn inputPacket(IO80211NetworkPacket *a1, packet_info_tag *a2, ether_header *a3, bool *a4)
	        override;
	// 365
	void logSkywalkTxReqPacket(IO80211NetworkPacket *a1, PacketSkywalkScratch *a2, uint8_t *a3,
	        apple80211_wme_ac a4, bool a5) override;
	IOReturn pendingPackets(uint8_t a1) override; // 366
	IOReturn packetSpace(uint8_t a1) override; // 367
	uint32_t linkState() override; // 371
	// 372
	IOReturn setScanningState(uint32_t a1, bool a2, apple80211_scan_data *a3, int a4) override;
	void updateLinkParameters(apple80211_interface_availability *a1) override; // 375
	void updateInterfaceCoexRiskPct(uint64_t a1) override; // 376
	void setInterfaceNF(apple80211_channel a1, long long a2) override; // 382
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
	void setInfraSpecificFrameStats(apple80211_stat_report *a1, apple80211_infra_specific_stats *a2)
	        override;
	IOReturn getWmeTxCounters(uint64_t *a1) override; // 391
	void setEnabledBySystem(bool a1) override; // 392
	bool enabledBySystem() override; // 393
	bool setWoWEnabled(bool a1) override; // 396
	bool wowEnabled() override; // 397
	IOReturn printDataPath(userPrintCtx *a1) override; // 398
	IO80211FlowQueue *findOrCreateFlowQueue(IO80211FlowQueueHash a1) override; // 399
	// 400
	IO80211FlowQueue *findOrCreateFlowQueueWithCache(IO80211FlowQueueHash a1, bool *a2) override;
	IO80211FlowQueue *findExistingFlowQueue(IO80211FlowQueueHash a1) override; // 401
	IOReturn removePacketQueue(IO80211FlowQueueHash const *a1) override; // 402
	void flushPacketQueues() override; // 403
	IOReturn cachePeer(ether_addr *a1, uint32_t *a2) override; // 404
	bool shouldLog(uint64_t a1) override; // 405
	void vlogDebug(uint64_t a1, char const *a2, __builtin_va_list a3) override; // 406
	void vlogDebugBPF(uint64_t a1, char const *a2, __builtin_va_list a3) override; // 407
	IO80211PeerManager *getP2PSkywalkPeerMgr() override; // 410
	uint32_t getEventPipeSize() override; // 442
	IOReturn createEventPipe(IO80211APIUserClient *a1) override; // 443

	// Its own, slots 448 to 486.
	virtual bool init(IO80211Controller *a1, ether_addr *a2, uint32_t a3, char const *a4); // 448
	virtual IOReturn setLinkState(IO80211LinkState a1, uint32_t a2); // 449
	virtual IOReturn forwardPacket(IO80211NetworkPacket *a1); // 450
	virtual IOReturn handleIoctl(__ifnet *a1, unsigned long a2, void *a3); // 451
	virtual IOReturn addPeerToCache(uint8_t *a1); // 452
	virtual IOReturn deletePeerFromCache(uint8_t *a1); // 453
	virtual IOReturn handleDebugCmd(apple80211_debug_command *a1); // 454
	virtual bool isOutputFlowControlled(); // 455
	virtual void setOutputFlowControlled(); // 456
	virtual IOReturn clearOutputFlowControlled(); // 457
	virtual IOReturn configureAQMOutput(); // 458
	virtual IOReturn attachToBpf(); // 459
	virtual IOReturn configureIfnet(); // 460
	virtual IOReturn reset(); // 461
	// 462
	virtual IOReturn dupAndTransmitMcastPacket(IO80211NetworkPacket *a1, uint8_t *a2, uint8_t *a3);
	virtual IOReturn freeMulticastPacket(IO80211NetworkPacket *a1); // 463
	virtual IOReturn triggerAWDLMulticastTx(uint32_t a1, uint8_t a2); // 464
	virtual IOReturn p2pMulticastTx(IO80211NetworkPacket **a1, uint32_t a2); // 465
	virtual IOReturn sendPendingPacketsToStack(IO80211NetworkPacket **a1, uint32_t a2); // 466
	virtual IOReturn freePendingPackets(IO80211NetworkPacket **a1, uint32_t a2); // 467
	virtual IOReturn outputPacket(__mbuf *a1, void *a2); // 468
	virtual IOReturn inputPacket(__mbuf *a1, packet_info_tag *a2); // 469
	virtual IOReturn reportTransmitStatus(__mbuf *a1, int a2, packet_info_tx *a3); // 470
	virtual void _RESERVEDIO80211VirtualInterface0();
	virtual void _RESERVEDIO80211VirtualInterface1();
	virtual void _RESERVEDIO80211VirtualInterface2();
	virtual void _RESERVEDIO80211VirtualInterface3();
	virtual void _RESERVEDIO80211VirtualInterface4();
	virtual void _RESERVEDIO80211VirtualInterface5();
	virtual void _RESERVEDIO80211VirtualInterface6();
	virtual void _RESERVEDIO80211VirtualInterface7();
	virtual void _RESERVEDIO80211VirtualInterface8();
	virtual void _RESERVEDIO80211VirtualInterface9();
	virtual void _RESERVEDIO80211VirtualInterface10();
	virtual void _RESERVEDIO80211VirtualInterface11();
	virtual void _RESERVEDIO80211VirtualInterface12();
	virtual void _RESERVEDIO80211VirtualInterface13();
	virtual void _RESERVEDIO80211VirtualInterface14();
	virtual void _RESERVEDIO80211VirtualInterface15();

	// A frame of kind 12 is an action frame, which the interface's peer manager takes: `buffer` holds
	// its body, and is the family's from here on, `about` says where it was heard (RwlnAwdl.hpp).
	void bpfTapInput(IO80211Buffer *buffer, unsigned int kind, void *about, unsigned long length);

protected:
	uint8_t opaqueIO80211VirtualInterface[kIO80211VirtualInterfaceSize -
	                                     sizeof(IO80211SkywalkInterface)];
};

static_assert(sizeof(IO80211VirtualInterface) == kIO80211VirtualInterfaceSize,
              "IO80211VirtualInterface has another size");
