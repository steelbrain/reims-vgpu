// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IO80211Controller, a class of Apple's on macOS 15.8 and 26.7 (x86-64): its size, its virtual
// methods in their slots' order and the methods it exports. A number is a slot, counted from the
// vtable's first word. A return type is not in a method's exported name, so those of methods we
// neither call nor override are a guess.
// macOS 14's is in macos14.
//
// Four slots of IONetworkController's, 327 to 330, are reserved by name in the SDK's header, and in
// macOS 15.8.2's kernel hold outputStart, setInputPacketPollingEnable, pollInputPackets and
// networkInterfaceNotification: a derived class must not take them for unused.

#pragma once

#include "Release.h"

#if RWLN_MACOS < 15
#include "macos14/IO80211Controller.h"
#else

#if defined(__arm64e__)
// The SDK's IONetworkController leaves its reserved slots 2 to 5 (331 to 334) unnamed, and the
// kernel's has methods there. An arm64e slot is signed with a number made of its method's name, so
// the kernel's call of one signed by the reserved name would panic: they get the kernel's names
// here. An x86-64 slot has no signature.
#ifdef _IONETWORKCONTROLLER_H
#error "include this before IOKit/network/IONetworkController.h, whose slots it names"
#endif
class IOMbufQueue;
#define _RESERVEDIONetworkController2() outputStart(IONetworkInterface *, unsigned int)
#define _RESERVEDIONetworkController3() setInputPacketPollingEnable(IONetworkInterface *, bool)
#define _RESERVEDIONetworkController4() \
	pollInputPackets(IONetworkInterface *, unsigned int, IOMbufQueue *, void *)
#define _RESERVEDIONetworkController5() \
	networkInterfaceNotification(IONetworkInterface *, unsigned int, void *)
#endif
#include <IOKit/network/IOEthernetController.h>
#include <stdint.h>
#if defined(__arm64e__)
#undef _RESERVEDIONetworkController2
#undef _RESERVEDIONetworkController3
#undef _RESERVEDIONetworkController4
#undef _RESERVEDIONetworkController5
#endif

struct ether_addr;
struct __mbuf;
class CCLogStream;
class CCPipe;
struct FlowIdMetadata;
class IO80211CommandGate;
class IO80211FaultReporter;
class IO80211FlowQueue;
class IO80211InterfaceAVCAdvisory;
class IO80211PostOffice;
class IO80211SkywalkInterface;
class IO80211VirtualInterface;
class IO80211WorkQueue;
struct apple80211_capability_data;
struct apple80211_country_code_data;
struct apple80211_debug_command;
struct apple80211_platform_config;
struct apple80211_power_data;
struct apple80211_version_data;
#ifndef RWLN_ENUM_IO80211CountryCodeOp
#define RWLN_ENUM_IO80211CountryCodeOp
enum IO80211CountryCodeOp : uint32_t {};
#endif
#ifndef RWLN_ENUM_IO80211FeatureCode
#define RWLN_ENUM_IO80211FeatureCode
enum IO80211FeatureCode : uint32_t {};
#endif

class IO80211Controller : public IOEthernetController {
	OSDeclareAbstractStructors(IO80211Controller)

public:
	// Apple overrides these, so a qualified call must name this class's own.
	void free() override; // 20
	bool init(OSDictionary *a1) override; // 75
	// 135
	IOReturn configureReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override;
	// 136
	IOReturn updateReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override;
	bool start(IOService *a1) override; // 186
	void stop(IOService *a1) override; // 187
	IOWorkLoop *getWorkLoop() const override; // 211
	const char *stringFromReturn(int a1) override; // 242
	int errnoFromReturn(int a1) override; // 243
	UInt32 getFeatures() const override; // 270
	const OSString *newVendorString() const override; // 271
	const OSString *newModelString() const override; // 272
	bool createWorkLoop() override; // 308
	IOReturn getHardwareAddress(IOEthernetAddress *a1) override; // 358
	IOReturn setMulticastMode(bool a1) override; // 360
	IOReturn setPromiscuousMode(bool a1) override; // 362

	// Its own, slots 396 to 464.
	virtual int isCommandProhibited(int a1) = 0; // 396
	virtual bool createWorkQueue(); // 397
	virtual IOReturn debugStateInit(); // 398
	virtual IO80211WorkQueue *getWorkQueue() const; // 399
	virtual IOReturn requestPacketTx(void *a1, uint32_t a2); // 400
	virtual IO80211CommandGate *getIO80211CommandGate() const; // 401
	virtual IO80211SkywalkInterface *getPrimarySkywalkInterface(); // 402
	virtual IOReturn bpfOutputPacket(OSObject *a1, uint32_t a2, __mbuf *a3); // 403
	virtual bool monitorModeSetEnabled(bool a1, uint32_t a2); // 404
	// 405
	virtual IOReturn handleCardSpecific(IO80211SkywalkInterface *a1, unsigned long a2, void *a3,
	        bool a4) = 0;
	virtual IOReturn hardwareOutputQueueDepth(); // 406
	virtual IOReturn performCountryCodeOperation(IO80211CountryCodeOp a1); // 407
	virtual IOReturn dataLinkLayerAttachComplete(); // 408
	virtual IOReturn enableFeature(IO80211FeatureCode a1, void *a2); // 409
	// 410
	virtual IOReturn getDRIVER_VERSION(IO80211SkywalkInterface *a1, apple80211_version_data *a2) = 0;
	// 411
	virtual IOReturn getHARDWARE_VERSION(IO80211SkywalkInterface *a1, apple80211_version_data *a2) = 0;
	// 412
	virtual IOReturn getCARD_CAPABILITIES(IO80211SkywalkInterface *a1,
	        apple80211_capability_data *a2) = 0;
	// 413
	virtual IOReturn getPOWER(IO80211SkywalkInterface *a1, apple80211_power_data *a2) = 0;
	// 414
	virtual IOReturn setPOWER(IO80211SkywalkInterface *a1, apple80211_power_data *a2) = 0;
	// 415
	virtual IOReturn getCOUNTRY_CODE(IO80211SkywalkInterface *a1,
	        apple80211_country_code_data *a2) = 0;
	// 416
	virtual IOReturn setCOUNTRY_CODE(IO80211SkywalkInterface *a1,
	        apple80211_country_code_data *a2) = 0;
	// 417
	virtual IOReturn setGET_DEBUG_INFO(IO80211SkywalkInterface *a1, apple80211_debug_command *a2) = 0;
	// 418
	virtual IOReturn getPLATFORM_CONFIG(IO80211SkywalkInterface *a1, apple80211_platform_config *a2);
	virtual IOReturn enableVirtualInterface(IO80211VirtualInterface *a1); // 419
	virtual IOReturn disableVirtualInterface(IO80211VirtualInterface *a1); // 420
	virtual IOReturn requiresExplicitMBufRelease(); // 421
	virtual IOReturn flowIdSupported(); // 422
	virtual IOReturn requestFlowQueue(FlowIdMetadata const *a1); // 423
	virtual IOReturn releaseFlowQueue(IO80211FlowQueue *a1); // 424
	virtual IOReturn getLogPipes(CCPipe **a1, CCPipe **a2, CCPipe **a3); // 425
	virtual CCLogStream *getLogger() const = 0; // 426
	virtual IOReturn enableFeatureForLoggingFlags(uint64_t a1); // 427
	virtual IOReturn requestQueueSizeAndTimeout(uint16_t *a1, uint16_t *a2); // 428
	virtual IOReturn enablePacketTimestamping(); // 429
	virtual IOReturn disablePacketTimestamping(); // 430
	virtual IOReturn getPacketTSCounter(); // 431
	virtual IOReturn getDriverTextLog(); // 432
	virtual IOReturn selfDiagnosticsReport(int a1, char const *a2, uint32_t a3); // 433
	virtual IO80211FaultReporter *getFaultReporterFromDriver() = 0; // 434
	virtual IOReturn allocIO80211RecursiveLock(); // 435
	virtual uint32_t getDataQueueDepth(OSObject *a1); // 436
	virtual bool wasDynSARInFailSafeMode(); // 437
	virtual void updateAdvisoryScoresIfNeed(); // 438
	virtual IOReturn getAVCAdvisoryInfo(IO80211InterfaceAVCAdvisory *a1); // 439
	virtual IOReturn getActionFramePoolCapacity(); // 440
	virtual IO80211PostOffice *getPostOffice(); // 441
	virtual IO80211PostOffice *CreatePostOffice(); // 442
	virtual bool attachInterface(OSObject *a1, IOService *a2); // 443
	virtual IOReturn detachInterface(OSObject *a1, bool a2); // 444
	virtual IOReturn createVirtualInterface(ether_addr *a1, uint32_t a2); // 445
	// 446
	virtual IOReturn attachVirtualInterface(IO80211VirtualInterface **a1, ether_addr *a2, uint32_t a3,
	        bool a4);
	virtual IOReturn detachVirtualInterface(IO80211VirtualInterface *a1, bool a2); // 447
	virtual void _RESERVEDIO80211Controller0();
	virtual void _RESERVEDIO80211Controller1();
	virtual void _RESERVEDIO80211Controller2();
	virtual void _RESERVEDIO80211Controller3();
	virtual void _RESERVEDIO80211Controller4();
	virtual void _RESERVEDIO80211Controller5();
	virtual void _RESERVEDIO80211Controller6();
	virtual void _RESERVEDIO80211Controller7();
	virtual void _RESERVEDIO80211Controller8();
	virtual void _RESERVEDIO80211Controller9();
	virtual void _RESERVEDIO80211Controller10();
	virtual void _RESERVEDIO80211Controller11();
	virtual void _RESERVEDIO80211Controller12();
	virtual void _RESERVEDIO80211Controller13();
	virtual void _RESERVEDIO80211Controller14();
	virtual void _RESERVEDIO80211Controller15();
	virtual void setMulticastList(ether_addr const *a1, uint32_t a2); // 464

	IOReturn postMessage(IO80211SkywalkInterface *iface, uint32_t code, void *data,
	        unsigned long length, bool flag);
	void setAwdlInterface(IO80211VirtualInterface *interface);

protected:
	uint8_t opaqueIO80211Controller[0x128 - sizeof(IOEthernetController)];
};

static_assert(sizeof(IO80211Controller) == 0x128, "IO80211Controller has another size");

#endif
