// IO80211Controller, a class of Apple's on macOS 13.7, 12.7 and 11.7 (x86-64): its size, its virtual methods in
// their slots' order and the methods it exports that the kext calls. A number is a slot, counted
// from the class's first method. A return type is not in a method's exported name, so those of
// methods we neither call nor override are a guess.
//
// These releases' Wi-Fi drivers of this kind are network drivers as IOKit has them, with frames in
// mbufs, whose requests come by number (IO80211Controller::apple80211Request).

#pragma once

#include "IONetworkController.h"

#include <IOKit/network/IOEthernetController.h>
#include <stdint.h>

struct ether_addr;
struct __mbuf;
struct __ifnet;
struct FlowIdMetadata;
struct apple80211_country_code_data;
class CCPipe;
class IO80211FlowQueue;
class IO80211Interface;
class IO80211SkywalkInterface;
class IO80211VirtualInterface;
class IOSkywalkInterface;
struct apple80211_channel;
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
	// Apple overrides these, so a qualified call must name this class's own. It has slot 325,
	// IONetworkController's outputStart, too, which the SDK's header has as a reserved one.
	void free() override; // 18
	bool init(OSDictionary *a1) override; // 73
	// 133
	IOReturn configureReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override;
	IOReturn updateReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override; // 134
	bool start(IOService *a1) override; // 184
	void stop(IOService *a1) override; // 185
	IOService *getProvider() const override; // 208
	IOWorkLoop *getWorkLoop() const override; // 209
	const char *stringFromReturn(int a1) override; // 240
	int errnoFromReturn(int a1) override; // 241
	IOOutputQueue *getOutputQueue() const override; // 291
	bool createWorkLoop() override; // 306
	IOReturn enable(IONetworkInterface *a1) override; // 310
	IOReturn disable(IONetworkInterface *a1) override; // 311
	bool attachInterface(IONetworkInterface **a1, bool a2) override; // 312
	void detachInterface(IONetworkInterface *a1, bool a2) override; // 313
	IONetworkInterface *createInterface() override; // 314
	bool configureInterface(IONetworkInterface *a1) override; // 315
	IOReturn getHardwareAddress(IOEthernetAddress *a1) override; // 356

	// Its own, slots 394 to 456. Where it says "not exported", a kext cannot name this class's method,
	// so a class derived from it has one of its own.
	virtual IOReturn requestPacketTx(void *a1, uint32_t a2); // 394
	// 395
	virtual IOReturn getHardwareAddressForInterface(IO80211Interface *a1, IOEthernetAddress *a2);
	virtual void inputMonitorPacket(__mbuf *a1, uint32_t a2, void *a3, unsigned long a4); // 396
	virtual uint32_t outputRaw80211Packet(IO80211Interface *a1, __mbuf *a2); // 397
	virtual uint32_t outputActionFrame(IO80211Interface *a1, __mbuf *a2); // 398
	virtual uint32_t bpfOutputPacket(OSObject *a1, uint32_t a2, __mbuf *a3); // 399
	// not exported
	virtual IOReturn monitorModeSetEnabled(IO80211Interface *a1, bool a2, uint32_t a3);
	virtual IO80211Interface *getNetworkInterface(); // 401
	virtual IO80211SkywalkInterface *getPrimarySkywalkInterface(); // 402
	// 403
	virtual IOReturn apple80211_ioctl(IO80211Interface *a1, IO80211VirtualInterface *a2,
	        __ifnet *a3, unsigned long a4, void *a5);
	// 404
	virtual IOReturn apple80211_ioctl(IO80211SkywalkInterface *a1, unsigned long a2, void *a3);
	// not exported
	virtual IOReturn apple80211_ioctl(IO80211Interface *a1, __ifnet *a2, unsigned long a3,
	        void *a4);
	// not exported
	virtual IOReturn apple80211Request(uint32_t a1, int a2, IO80211Interface *a3, void *a4);
	// 407
	virtual IOReturn apple80211VirtualRequest(uint32_t a1, int a2, IO80211VirtualInterface *a3,
	        void *a4);
	// 408
	virtual IOReturn apple80211SkywalkRequest(uint32_t a1, int a2, IO80211SkywalkInterface *a3,
	        void *a4);
	virtual IOReturn stopDMA(); // not exported
	virtual IOReturn hardwareOutputQueueDepth(IO80211Interface *a1); // not exported
	// not exported
	virtual IOReturn performCountryCodeOperation(IO80211Interface *a1, IO80211CountryCodeOp a2);
	virtual bool useAppleRSNSupplicant(IO80211Interface *a1); // 412
	virtual bool useAppleRSNSupplicant(IO80211VirtualInterface *a1); // 413
	virtual void dataLinkLayerAttachComplete(IO80211Interface *a1); // 414
	virtual IOReturn enableFeature(IO80211FeatureCode a1, void *a2); // not exported
	virtual IOReturn setVirtualHardwareAddress(IO80211VirtualInterface *a1, ether_addr *a2); // 416
	virtual IOReturn enableVirtualInterface(IO80211VirtualInterface *a1); // 417
	virtual IOReturn disableVirtualInterface(IO80211VirtualInterface *a1); // 418
	virtual bool requiresExplicitMBufRelease(); // not exported
	virtual bool flowIdSupported(); // not exported
	virtual IO80211FlowQueue *requestFlowQueue(FlowIdMetadata const *a1); // 421
	virtual IOReturn releaseFlowQueue(IO80211FlowQueue *a1); // 422
	virtual IOReturn getLogPipes(CCPipe **a1, CCPipe **a2, CCPipe **a3); // not exported
	virtual IOReturn enablePacketTimestamping(); // not exported
	virtual IOReturn disablePacketTimestamping(); // not exported
	virtual IOReturn selfDiagnosticsReport(int a1, char const *a2, uint32_t a3); // 426
	virtual uint32_t getDataQueueDepth(OSObject *a1); // 427
	virtual bool isAssociatedToMovingNetwork(); // not exported
	virtual uint32_t inputPacket(__mbuf *a1); // 429
	// 430
	virtual IOReturn apple80211_ioctl_get(IO80211Interface *a1, IO80211VirtualInterface *a2,
	        __ifnet *a3, void *a4);
	virtual IOReturn apple80211_ioctl_get(IO80211SkywalkInterface *a1, void *a2); // 431
	// 432
	virtual IOReturn apple80211_ioctl_set(IO80211Interface *a1, IO80211VirtualInterface *a2,
	        __ifnet *a3, void *a4);
	virtual IOReturn apple80211_ioctl_set(IO80211SkywalkInterface *a1, void *a2); // 433
	virtual bool attachInterface(IOSkywalkInterface *a1, IOService *a2); // 434
	virtual void detachInterface(IOSkywalkInterface *a1, bool a2); // 435
	virtual IO80211VirtualInterface *createVirtualInterface(ether_addr *a1, uint32_t a2); // 436
	// 437
	virtual bool attachVirtualInterface(IO80211VirtualInterface **a1, ether_addr *a2,
	        uint32_t a3, bool a4);
	virtual void detachVirtualInterface(IO80211VirtualInterface *a1, bool a2); // 438
	virtual IOReturn enable(IO80211SkywalkInterface *a1); // 439
	virtual IOReturn disable(IO80211SkywalkInterface *a1); // 440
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

	void setInfraChannel(apple80211_channel *channel);

protected:
	// 16 bytes more on macOS 11.
	uint8_t opaqueIO80211Controller[(RWLN_MACOS >= 12 ? 0x418 : 0x428) - sizeof(IOEthernetController)];
};

static_assert(sizeof(IO80211Controller) == (RWLN_MACOS >= 12 ? 0x418 : 0x428),
              "IO80211Controller has another size");
