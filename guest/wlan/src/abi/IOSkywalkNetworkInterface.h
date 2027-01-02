// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IOSkywalkNetworkInterface, a class of Apple's on macOS 26.7, or on 15.8 where RWLN_MACOS is 15
// (both x86-64), or on 27.3 where it is 27 (arm64): its size, its virtual methods in their slots'
// order and the methods it exports. A number is a slot of macOS 26's, counted from the vtable's
// first word; where another release has a method more or less, its slots from there on are a few
// off. A return type is not in a method's exported name, so those of methods we neither call nor
// override are a guess.

#pragma once

#include "IOSkywalkInterface.h"
#include "Release.h"
#include <stdint.h>

struct ether_addr;
struct __mbuf;
class IOSkywalkLogicalLink;
class IOSkywalkPacketBufferPool;
class IOSkywalkPacketQueue;
struct __ifnet;
struct if_link_status;
struct ifdrv;
struct ifnet_init_eparams;
struct ifnet_traffic_descriptor_common;
struct ipsec_offload_policy;
struct ipsec_offload_sa;
struct sockaddr_dl;

static constexpr unsigned long kIOSkywalkNetworkInterfaceSize = RWLN_MACOS >= 26 ? 0xe0 : 0xd0;

class IOSkywalkNetworkInterface : public IOSkywalkInterface {
	OSDeclareAbstractStructors(IOSkywalkNetworkInterface)

public:
	struct IOSkywalkTSOOptions;
	struct RegistrationInfo;
	// Apple overrides these, so a qualified call must name this class's own.
	void free() override; // 20
	bool init(OSDictionary *a1) override; // 75
#if RWLN_MACOS >= 26
	bool willTerminate(IOService *a1, uint32_t a2) override; // 130
#endif
	void stop(IOService *a1) override; // 187
	void joinPMtree(IOService *a1) override; // 246
	IOReturn setAggressiveness(unsigned long a1, unsigned long a2) override; // 250
	IOReturn enable(uint32_t a1) override; // 268
	IOReturn disable(uint32_t a1) override; // 269

	// Its own, slots 284 to 334, to 333 on macOS 14 and 15, and five more on 27. 14 has the first two
	// at 321 and 322, and those between two lower than 15.
#if RWLN_MACOS >= 15
	// 284
	virtual IOReturn registerNetworkInterfaceWithLogicalLink(
	        IOSkywalkNetworkInterface::RegistrationInfo const *a1, IOSkywalkLogicalLink *a2,
	        IOSkywalkPacketBufferPool *a3, IOSkywalkPacketBufferPool *a4, uint32_t a5);
	virtual IOReturn deregisterLogicalLink(); // 285
#endif
	// 286
	virtual IOReturn initBSDInterfaceParameters(ifnet_init_eparams *a1, sockaddr_dl **a2) = 0;
	virtual IOReturn prepareBSDInterface(__ifnet *a1, uint32_t a2); // 287
	virtual IOReturn finalizeBSDInterface(__ifnet *a1, uint32_t a2); // 288
	virtual __ifnet *getBSDInterface() const; // 289
	virtual void setBSDName(char const *a1); // 290
	virtual const char *getBSDName() const; // 291
	virtual IOReturn processBSDCommand(__ifnet *a1, uint32_t a2, void *a3); // 292
	virtual IOReturn processInterfaceCommand(ifdrv *a1); // 293
	virtual IOReturn interfaceAdvisoryEnable(bool a1); // 294
#if RWLN_MACOS >= 26
	// 295
	virtual void setRxFlowSteering(uint32_t a1, ifnet_traffic_descriptor_common *a2, uint32_t a3);
#endif
	virtual void setInterfaceEnable(bool a1); // 296
	virtual void setRunningState(bool a1); // 297
	virtual IOReturn handleChosenMedia(uint32_t a1); // 298
	virtual IOReturn getSupportedMediaArray(uint32_t *a1, uint32_t *a2); // 299
	virtual IOReturn getPacketTapInfo(uint32_t *a1, uint32_t *a2); // 300
	// 301
	virtual IOReturn getUnsentDataByteCount(uint32_t *a1, uint32_t *a2, uint32_t a3) const;
	virtual IOReturn getSupportedWakeFlags(uint32_t *a1); // 302
	virtual IOReturn enableNetworkWake(uint32_t a1); // 303
	// 304
	virtual IOReturn calculateRingSizeForQueue(IOSkywalkPacketQueue const *a1, uint32_t *a2) const;
	virtual uint32_t getMaxTransferUnit(); // 305
	virtual void setMaxTransferUnit(uint32_t a1); // 306
	virtual uint32_t getMinPacketSize(); // 307
	virtual uint32_t getHardwareAssists(); // 308
	virtual void setHardwareAssists(uint32_t a1, uint32_t a2); // 309
	virtual uint32_t getInterfaceFamily(); // 310
	virtual uint32_t getInterfaceSubFamily(); // 311
	virtual uint32_t getInitialMedia(); // 312
	virtual uint32_t getFeatureFlags(); // 313
	virtual uint32_t getTxDataOffset(); // 314
	virtual IOReturn captureInterfaceState(uint32_t a1); // 315
	virtual IOReturn restoreInterfaceState(uint32_t a1); // 316
	virtual IOReturn setMTU(uint32_t a1); // 317
	virtual IOReturn bpfTap(uint32_t a1, uint32_t a2); // 318
	virtual const char *getBSDNamePrefix(); // 319
	virtual uint32_t getBSDUnitNumber(); // 320
	virtual const char *classNameOverride(); // 321
	virtual IOReturn deferBSDAttach(bool a1); // 322
	virtual IOReturn reportDetailedLinkStatus(if_link_status const *a1); // 323
#if RWLN_MACOS < 15
	virtual IOReturn registerNetworkInterfaceWithLogicalLink(
	        IOSkywalkNetworkInterface::RegistrationInfo const *a1, IOSkywalkLogicalLink *a2,
	        IOSkywalkPacketBufferPool *a3, IOSkywalkPacketBufferPool *a4, uint32_t a5);
	virtual IOReturn deregisterLogicalLink();
#endif
	virtual IOReturn getTSOOptions(IOSkywalkNetworkInterface::IOSkywalkTSOOptions *a1); // 324
#if RWLN_MACOS >= 27
	virtual IOReturn ipsecOffloadSAAdd(ipsec_offload_sa *a1, uint64_t *a2);
	virtual IOReturn ipsecOffloadSADelete(uint64_t a1);
	virtual IOReturn ipsecOffloadSAAdvanceESN(uint64_t a1, uint64_t a2);
	virtual IOReturn ipsecOffloadPolicyAdd(ipsec_offload_policy *a1, uint64_t *a2);
	virtual IOReturn ipsecOffloadPolicyDelete(uint64_t a1);
#endif
	virtual void _RESERVEDIOSkywalkNetworkInterface0();
	virtual void _RESERVEDIOSkywalkNetworkInterface1();
	virtual void _RESERVEDIOSkywalkNetworkInterface2();
	virtual void _RESERVEDIOSkywalkNetworkInterface3();
	virtual void _RESERVEDIOSkywalkNetworkInterface4();
	virtual void _RESERVEDIOSkywalkNetworkInterface5();
	virtual void _RESERVEDIOSkywalkNetworkInterface6();
	virtual void _RESERVEDIOSkywalkNetworkInterface7();
	virtual void _RESERVEDIOSkywalkNetworkInterface8();
	virtual void _RESERVEDIOSkywalkNetworkInterface9();

protected:
	uint8_t opaqueIOSkywalkNetworkInterface[kIOSkywalkNetworkInterfaceSize -
	                                        sizeof(IOSkywalkInterface)];
};

static_assert(sizeof(IOSkywalkNetworkInterface) == kIOSkywalkNetworkInterfaceSize,
              "IOSkywalkNetworkInterface has another size");
