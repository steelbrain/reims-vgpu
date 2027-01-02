// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IOSkywalkEthernetInterface, a class of Apple's on macOS 26.7, or on 15.8 where RWLN_MACOS is 15
// (both x86-64), or on 27.3 where it is 27 (arm64): its size, its virtual methods in their slots'
// order and the methods it exports. A number is a slot of macOS 26's, counted from the vtable's
// first word; where another release has a method more or less, its slots from there on are a few
// off. A return type is not in a method's exported name, so those of methods we neither call nor
// override are a guess.

#pragma once

#include "IOSkywalkNetworkInterface.h"
#include <stdint.h>

struct ether_addr;
struct __mbuf;
struct __ifnet;
struct ifnet_init_eparams;
struct nicproxy_info_s;
struct nicproxy_limits_info_s;
struct sockaddr_dl;

static constexpr unsigned long kIOSkywalkEthernetInterfaceSize = RWLN_MACOS >= 26 ? 0x120 : 0x110;

class IOSkywalkEthernetInterface : public IOSkywalkNetworkInterface {
	OSDeclareDefaultStructors(IOSkywalkEthernetInterface)

public:
	struct RegistrationInfo;
	// Apple overrides these, so a qualified call must name this class's own.
	void free() override; // 20
	bool init(OSDictionary *a1) override; // 75
	// 240
	IOReturn newUserClient(task *a1, void *a2, uint32_t a3, OSDictionary *a4,
	        IOUserClient **a5) override;
	IOReturn setPowerState(unsigned long a1, IOService *a2) override; // 255
	IOReturn enable(uint32_t a1) override; // 268
	// 286
	IOReturn initBSDInterfaceParameters(ifnet_init_eparams *a1, sockaddr_dl **a2) override;
	IOReturn prepareBSDInterface(__ifnet *a1, uint32_t a2) override; // 287
	IOReturn processBSDCommand(__ifnet *a1, uint32_t a2, void *a3) override; // 292
	IOReturn getPacketTapInfo(uint32_t *a1, uint32_t *a2) override; // 300
	IOReturn enableNetworkWake(uint32_t a1) override; // 303
	uint32_t getMaxTransferUnit() override; // 305
	uint32_t getMinPacketSize() override; // 307
	uint32_t getInterfaceFamily() override; // 310
	uint32_t getInterfaceSubFamily() override; // 311
	uint32_t getInitialMedia() override; // 312
	const char *getBSDNamePrefix() override; // 319

	// Its own, slots 335 to 354. macOS 14 has one more ahead of them, at 334.
#if RWLN_MACOS < 15
	virtual IOReturn registerNetworkInterfaceWithLogicalLink(
	        IOSkywalkEthernetInterface::RegistrationInfo const *a1, IOSkywalkLogicalLink *a2,
	        IOSkywalkPacketBufferPool *a3, IOSkywalkPacketBufferPool *a4, uint32_t a5);
#endif
	virtual IOReturn getHardwareAddress(ether_addr *a1); // 335
	virtual IOReturn setHardwareAddress(ether_addr *a1); // 336
	virtual void setLinkLayerAddress(ether_addr *a1); // 337
	// 338
	virtual IOReturn configureMulticastFilter(uint32_t a1, ether_addr const *a2, uint32_t a3);
	virtual void setMulticastAddresses(ether_addr const *a1, uint32_t a2); // 339
	virtual void setAllMulticastModeEnable(bool a1); // 340
	virtual void setPromiscuousModeEnable(bool a1, uint32_t a2); // 341
	virtual IOReturn reportNicProxyLimits(nicproxy_limits_info_s a1); // 342
	virtual IOReturn hwConfigNicProxyData(nicproxy_info_s *a1); // 343
	virtual void _RESERVEDIOSkywalkEthernetInterface0();
	virtual void _RESERVEDIOSkywalkEthernetInterface1();
	virtual void _RESERVEDIOSkywalkEthernetInterface2();
	virtual void _RESERVEDIOSkywalkEthernetInterface3();
	virtual void _RESERVEDIOSkywalkEthernetInterface4();
	virtual void _RESERVEDIOSkywalkEthernetInterface5();
	virtual void _RESERVEDIOSkywalkEthernetInterface6();
	virtual void _RESERVEDIOSkywalkEthernetInterface7();
	virtual void _RESERVEDIOSkywalkEthernetInterface8();
	virtual void _RESERVEDIOSkywalkEthernetInterface9();
	virtual void _RESERVEDIOSkywalkEthernetInterface10();

	IOReturn initRegistrationInfo(RegistrationInfo *info, uint32_t version, unsigned long size);
	IOReturn registerEthernetInterface(const RegistrationInfo *info, IOSkywalkPacketQueue **queues,
	        uint32_t count, IOSkywalkPacketBufferPool *txPool, IOSkywalkPacketBufferPool *rxPool,
	        uint32_t a6);

protected:
	uint8_t opaqueIOSkywalkEthernetInterface[kIOSkywalkEthernetInterfaceSize -
	                                         sizeof(IOSkywalkNetworkInterface)];
};

static_assert(sizeof(IOSkywalkEthernetInterface) == kIOSkywalkEthernetInterfaceSize,
              "IOSkywalkEthernetInterface has another size");
