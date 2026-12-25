// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in ../NOTICE, which says where this one is from.
//
// IO80211Controller, a class of Apple's, on macOS 14.8 (x86-64): its size, its virtual methods in
// their slots' order. A number is a slot, counted from the vtable's first word. A return type is
// not in a method's exported name, so those of methods we neither call nor override are a guess.

#pragma once

#include "../NetworkSlots.h"
#include <stdint.h>

struct ether_addr;
struct __mbuf;
class CCFaultReporter;
class CCLogStream;
class CCPipe;
struct FlowIdMetadata;
class IO80211CommandGate;
class IO80211FlowQueue;
class IO80211InterfaceAVCAdvisory;
class IO80211SkywalkInterface;
class IO80211VirtualInterface;
class IO80211WorkQueue;
struct apple80211_capability_data;
struct apple80211_channel;
struct apple80211_country_code_data;
struct apple80211_debug_command;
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
	IOReturn setHardwareAddress(const IOEthernetAddress *a1) override; // 359
	IOReturn setMulticastMode(bool a1) override; // 360
	IOReturn setPromiscuousMode(bool a1) override; // 362

	// Its own, slots 396 to 472.
	virtual int isCommandProhibited(int a1) = 0; // 396
	virtual bool createWorkQueue(); // 397
	virtual IO80211WorkQueue *getWorkQueue() const; // 398
	virtual IOReturn requestPacketTx(void *a1, uint32_t a2); // 399
	virtual IO80211CommandGate *getIO80211CommandGate() const; // 400
	virtual IOReturn getHardwareAddressForInterface(IOEthernetAddress *a1); // 401
	virtual bool useAppleRSNSupplicant(IO80211VirtualInterface *a1); // 402
	virtual IO80211SkywalkInterface *getPrimarySkywalkInterface(); // 403
	virtual IOReturn bpfOutputPacket(OSObject *a1, uint32_t a2, __mbuf *a3); // 404
	virtual bool monitorModeSetEnabled(bool a1, uint32_t a2); // 405
	// 406
	virtual IOReturn apple80211_ioctl(IO80211SkywalkInterface *a1, unsigned long a2, void *a3,
	        bool a4, bool a5);
	// 407
	virtual IOReturn apple80211VirtualRequest(uint32_t a1, int a2, IO80211VirtualInterface *a3,
	        void *a4);
	// 408
	virtual IOReturn apple80211SkywalkRequest(uint32_t a1, int a2, IO80211SkywalkInterface *a3,
	        void *a4);
	// 409
	virtual IOReturn apple80211SkywalkRequest(uint32_t a1, int a2, IO80211SkywalkInterface *a3,
	        void *a4, void *a5);
	// 410
	virtual IOReturn handleCardSpecific(IO80211SkywalkInterface *a1, unsigned long a2, void *a3,
	        bool a4) = 0;
	virtual IOReturn hardwareOutputQueueDepth(); // 411
	virtual IOReturn performCountryCodeOperation(IO80211CountryCodeOp a1); // 412
	virtual IOReturn dataLinkLayerAttachComplete(); // 413
	virtual IOReturn enableFeature(IO80211FeatureCode a1, void *a2); // 414
	// 415
	virtual IOReturn getDRIVER_VERSION(IO80211SkywalkInterface *a1,
	        apple80211_version_data *a2) = 0;
	// 416
	virtual IOReturn getHARDWARE_VERSION(IO80211SkywalkInterface *a1,
	        apple80211_version_data *a2) = 0;
	// 417
	virtual IOReturn getCARD_CAPABILITIES(IO80211SkywalkInterface *a1,
	        apple80211_capability_data *a2) = 0;
	virtual IOReturn getPOWER(IO80211SkywalkInterface *a1, apple80211_power_data *a2) = 0; // 418
	virtual IOReturn setPOWER(IO80211SkywalkInterface *a1, apple80211_power_data *a2) = 0; // 419
	// 420
	virtual IOReturn getCOUNTRY_CODE(IO80211SkywalkInterface *a1,
	        apple80211_country_code_data *a2) = 0;
	// 421
	virtual IOReturn setCOUNTRY_CODE(IO80211SkywalkInterface *a1,
	        apple80211_country_code_data *a2) = 0;
	// 422
	virtual IOReturn setGET_DEBUG_INFO(IO80211SkywalkInterface *a1,
	        apple80211_debug_command *a2) = 0;
	virtual IOReturn setVirtualHardwareAddress(IO80211VirtualInterface *a1, ether_addr *a2); // 423
	virtual IOReturn enableVirtualInterface(IO80211VirtualInterface *a1); // 424
	virtual IOReturn disableVirtualInterface(IO80211VirtualInterface *a1); // 425
	virtual IOReturn requiresExplicitMBufRelease(); // 426
	virtual IOReturn flowIdSupported(); // 427
	virtual IOReturn requestFlowQueue(FlowIdMetadata const *a1); // 428
	virtual IOReturn releaseFlowQueue(IO80211FlowQueue *a1); // 429
	virtual IOReturn getLogPipes(CCPipe **a1, CCPipe **a2, CCPipe **a3); // 430
	virtual IOReturn enableFeatureForLoggingFlags(uint64_t a1); // 431
	virtual IOReturn requestQueueSizeAndTimeout(uint16_t *a1, uint16_t *a2); // 432
	virtual IOReturn enablePacketTimestamping(); // 433
	virtual IOReturn disablePacketTimestamping(); // 434
	virtual IOReturn getPacketTSCounter(); // 435
	virtual CCLogStream *getDriverTextLog(); // 436
	virtual IOReturn selfDiagnosticsReport(int a1, char const *a2, uint32_t a3); // 437
	virtual CCFaultReporter *getFaultReporterFromDriver(); // 438
	virtual uint32_t getDataQueueDepth(OSObject *a1); // 439
	virtual bool isAssociatedToMovingNetwork(); // 440
	virtual bool wasDynSARInFailSafeMode(); // 441
	virtual void updateAdvisoryScoresIfNeed(); // 442
	virtual IOReturn getAVCAdvisoryInfo(IO80211InterfaceAVCAdvisory *a1); // 443
	// 444
	virtual IOReturn apple80211_ioctl_get(IO80211SkywalkInterface *a1, void *a2, bool a3, bool a4);
	// 445
	virtual IOReturn apple80211_ioctl_set(IO80211SkywalkInterface *a1, void *a2, bool a3, bool a4);
	virtual bool attachInterface(OSObject *a1, IOService *a2); // 446
	// 447
	virtual IOReturn apple80211_ioctl_get(IO80211VirtualInterface *a1, void *a2, bool a3, bool a4);
	// 448
	virtual IOReturn apple80211_ioctl_set(IO80211VirtualInterface *a1, void *a2, bool a3, bool a4);
	virtual IOReturn detachInterface(OSObject *a1, bool a2); // 449
	virtual IOReturn createVirtualInterface(ether_addr *a1, uint32_t a2); // 450
	// 451
	virtual IOReturn attachVirtualInterface(IO80211VirtualInterface **a1, ether_addr *a2,
	        uint32_t a3, bool a4);
	virtual IOReturn detachVirtualInterface(IO80211VirtualInterface *a1, bool a2); // 452
	virtual IOReturn enable(IO80211SkywalkInterface *a1); // 453
	virtual IOReturn disable(IO80211SkywalkInterface *a1); // 454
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
	virtual void postMessage(uint32_t a1, void *a2, unsigned long a3, uint32_t a4, void *a5); // 471
	virtual void setMulticastList(ether_addr const *a1, uint32_t a2); // 472

	void setAwdlInterface(IO80211VirtualInterface *interface);
	void setInfraChannel(apple80211_channel *channel);

protected:
	uint8_t opaqueIO80211Controller[0x128 - sizeof(IOEthernetController)];
};

static_assert(sizeof(IO80211Controller) == 0x128, "IO80211Controller has another size");
