// IO80211Interface, a class of Apple's on macOS 13.7, 12.7 and 11.7 (x86-64): its size, its virtual methods in
// their slots' order and the methods it exports that the kext calls. A number is a slot, counted
// from the class's first method. A return type is not in a method's exported name, so those of
// methods we neither call nor override are a guess.
//
// These releases' Wi-Fi drivers of this kind are network drivers as IOKit has them, with frames in
// mbufs, whose requests come by number (IO80211Controller::apple80211Request).

#pragma once

#include "IONetworkController.h"

#include <IOKit/network/IOEthernetInterface.h>
#include <stdint.h>

struct __mbuf;
struct apple80211_debug_command;
#ifndef RWLN_ENUM_IO80211LinkState
#define RWLN_ENUM_IO80211LinkState
enum IO80211LinkState : uint32_t {};
#endif

class IO80211Interface : public IOEthernetInterface {
	OSDeclareDefaultStructors(IO80211Interface)

public:
	// Apple overrides these, so a qualified call must name this class's own.
	void free() override; // 18
	// 133
	IOReturn configureReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override;
	IOReturn updateReport(IOReportChannelList *a1, uint32_t a2, void *a3, void *a4) override; // 134
	bool terminate(uint32_t a1) override; // 192
	bool attach(IOService *a1) override; // 206
	void detach(IOService *a1) override; // 207
	// 238
	IOReturn newUserClient(task_t a1, void *a2, uint32_t a3, OSDictionary *a4,
	        IOUserClient **a5) override;
	const char *stringFromReturn(int a1) override; // 240
	int errnoFromReturn(int a1) override; // 241
	bool init(IONetworkController *a1) override; // 267
	uint32_t inputPacket(__mbuf *a1, uint32_t a2, uint32_t a3, void *a4) override; // 271
	bool inputEvent(uint32_t a1, void *a2) override; // 274
	// 300
	SInt32 performCommand(IONetworkController *a1, unsigned long a2, void *a3, void *a4) override;
	IOReturn attachToDataLinkLayer(uint32_t a1, void *a2) override; // 308
	void detachFromDataLinkLayer(uint32_t a1, void *a2) override; // 309

	// Its own, slots 340 to 362.
	virtual void setPoweredOnByUser(bool a1); // 340
	virtual void setEnabledBySystem(bool a1); // 341
	virtual bool setLinkState(IO80211LinkState a1, uint32_t a2); // 342
	virtual bool setLinkState(IO80211LinkState a1, int a2, uint32_t a3); // 343
	virtual uint32_t outputPacket(__mbuf *a1, void *a2); // 344
	virtual void setLinkQualityMetric(int a1); // 345
	virtual void handleDebugCmd(apple80211_debug_command *a1); // 346
	virtual void _RESERVEDIO80211Interface0();
	virtual void _RESERVEDIO80211Interface1();
	virtual void _RESERVEDIO80211Interface2();
	virtual void _RESERVEDIO80211Interface3();
	virtual void _RESERVEDIO80211Interface4();
	virtual void _RESERVEDIO80211Interface5();
	virtual void _RESERVEDIO80211Interface6();
	virtual void _RESERVEDIO80211Interface7();
	virtual void _RESERVEDIO80211Interface8();
	virtual void _RESERVEDIO80211Interface9();
	virtual void _RESERVEDIO80211Interface10();
	virtual void _RESERVEDIO80211Interface11();
	virtual void _RESERVEDIO80211Interface12();
	virtual void _RESERVEDIO80211Interface13();
	virtual void _RESERVEDIO80211Interface14();
	virtual void _RESERVEDIO80211Interface15();

	void postMessage(uint32_t code, void *data, unsigned long length);
	void setLQM(uint64_t measure);

protected:
	uint8_t opaqueIO80211Interface[0x340 - sizeof(IOEthernetInterface)];
};

static_assert(sizeof(IO80211Interface) == 0x340, "IO80211Interface has another size");
