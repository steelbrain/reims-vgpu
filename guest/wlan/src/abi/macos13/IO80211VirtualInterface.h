// IO80211VirtualInterface and the child of it that macOS 13.7, 12.7 and 11.7 (x86-64) make awdl0 of,
// IO80211P2PInterface, classes of Apple's: their sizes, their virtual methods in their slots' order
// and the methods they export that the kext calls. A number is a slot, counted from the class's
// first method. A return type is not in a method's exported name, so those of methods we neither
// call nor override are a guess.
//
// The two leave nothing open: the family makes the network interface, its queues and the keeper of
// its peers. An adapter has the frames to send taken from it and gives it those that arrive, in
// mbufs, and answers its requests by number (IO80211Controller::apple80211VirtualRequest).
//
// macOS 12's and 11's have 8 bytes more, and three methods more from slot 278 on, so the numbers
// after them are three higher there.

#pragma once

#include "../Release.h"

#if RWLN_AWDL

#include "IO80211Controller.h"
#include "IO80211Interface.h"

#include <sys/kpi_mbuf.h>

struct ifnet_init_eparams;
struct packet_info_tag;
struct packet_info_tx;
class IO80211PeerManager;
enum IOMbufServiceClass : uint32_t;

// What an adapter asks an interface's queues for, and is given: how many frames in all, how many of
// them for one peer and how many for a group, and of the first how many of each of the four classes
// of traffic. Afterwards each class has the number of its frames, and its list has them, each on
// the one before; those for a group are in the first list.
struct TxPacketRequest {
	uint16_t field_00;
	uint16_t frames, unicast, multicast;
	uint16_t classes[8];
	__mbuf *lists[8];
	uint16_t field_58[4];
};
static_assert(sizeof(TxPacketRequest) == 0x60, "TxPacketRequest has another size");

class IO80211VirtualInterface : public IOService {
	OSDeclareDefaultStructors(IO80211VirtualInterface)

public:
	// Apple overrides these, so a qualified call must name this class's own.
	void free() override; // 18
	bool willTerminate(IOService *a1, uint32_t a2) override; // 128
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
	IOReturn powerStateWillChangeTo(unsigned long a1, unsigned long a2, IOService *a3) override; // 257
	IOReturn powerStateDidChangeTo(unsigned long a1, unsigned long a2, IOService *a3) override; // 258

	// Its own, slots 266 to 303.
	// 266
	virtual bool init(IO80211Controller *a1, ether_addr *a2, uint32_t a3, char const *a4);
	virtual bool createPeerManager(ether_addr *a1, IO80211PeerManager **a2); // 267
	virtual uint32_t getMediumType(); // 268
	virtual bool setLinkState(IO80211LinkState a1, uint32_t a2); // 269
	// 270
	virtual IOReturn dequeueOutputPacketsWithServiceClass(uint32_t a1, IOMbufServiceClass a2,
	        __mbuf **a3, __mbuf **a4, uint32_t *a5, uint64_t *a6);
	virtual uint32_t outputPacket(__mbuf *a1, void *a2); // 271
	virtual void setEnabledBySystem(bool a1); // 272
	virtual IOReturn handleIoctl(unsigned long a1, void *a2); // 273
	virtual uint32_t inputPacket(__mbuf *a1, packet_info_tag *a2); // 274: the frame is the family's
	// 275
	virtual IOReturn controllerWillChangePowerState(IO80211Controller *a1, unsigned long a2,
	        uint32_t a3, IOService *a4);
	// 276
	virtual IOReturn controllerDidChangePowerState(IO80211Controller *a1, unsigned long a2,
	        uint32_t a3, IOService *a4);
	virtual void handleDebugCmd(apple80211_debug_command *a1); // 277
#if RWLN_MACOS < 13
	virtual IOReturn postPeerPresence(ether_addr *a1, int a2, int a3, int a4, char *a5);
	virtual IOReturn postPeerAbsence(ether_addr *a1);
	virtual IOReturn postPeerPresenceIPv6(ether_addr *a1, int a2, int a3, int a4, char *a5,
	        unsigned char *a6);
#endif
	virtual void signalOutputThread(); // 278
	virtual bool isOutputFlowControlled(); // 279
	virtual void setOutputFlowControlled(); // 280
	virtual void clearOutputFlowControlled(); // 281
	virtual void outputStart(uint32_t a1); // 282
	virtual bool configureAQMOutput(); // 283
	virtual bool setUnitNumber(char const *a1); // 284
	virtual void initIfnetEparams(ifnet_init_eparams *a1); // 285
	virtual void attachToBpf(); // 286
	virtual bool configureIfnet(); // 287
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

	void postMessage(uint32_t code, void *data, unsigned long length);
	// A frame of kind 12 is an action frame, which the interface's keeper of its peers takes: `body`
	// holds what follows its header and is the family's from here on, `about` says where it was
	// heard (RwlnAwdl.hpp).
	void bpfTapInput(__mbuf *body, unsigned int kind, void *about, unsigned long length);
	// Each frame taken is to be reported, which gives it back to the family: status 0 says that it
	// went out. The family gives none once too many are not reported.
	void dequeueTxPackets(TxPacketRequest *request);
	void reportTransmitStatus(__mbuf *frame, int status, packet_info_tx *about);
	bool enabledBySystem(); // as setEnabledBySystem() left it
	void startOutputQueues();
	void stopOutputQueues();
	const char *getBSDName();
	__ifnet *getIfnet();

protected:
	uint8_t opaqueIO80211VirtualInterface[(RWLN_MACOS >= 13 ? 0x220 : 0x228) - sizeof(IOService)];
};

static_assert(sizeof(IO80211VirtualInterface) == (RWLN_MACOS >= 13 ? 0x220 : 0x228),
              "IO80211VirtualInterface has another size");

class IO80211P2PInterface : public IO80211VirtualInterface {
	OSDeclareDefaultStructors(IO80211P2PInterface)

public:
	// Apple overrides these, so a qualified call must name this class's own.
	bool createPeerManager(ether_addr *a1, IO80211PeerManager **a2) override; // 267
	bool setUnitNumber(char const *a1) override; // 284
	void initIfnetEparams(ifnet_init_eparams *a1) override; // 285
	void attachToBpf() override; // 286
	bool configureIfnet() override; // 287

	// Its own, slots 304 to 319.
	virtual void _RESERVEDIO80211P2PInterface0();
	virtual void _RESERVEDIO80211P2PInterface1();
	virtual void _RESERVEDIO80211P2PInterface2();
	virtual void _RESERVEDIO80211P2PInterface3();
	virtual void _RESERVEDIO80211P2PInterface4();
	virtual void _RESERVEDIO80211P2PInterface5();
	virtual void _RESERVEDIO80211P2PInterface6();
	virtual void _RESERVEDIO80211P2PInterface7();
	virtual void _RESERVEDIO80211P2PInterface8();
	virtual void _RESERVEDIO80211P2PInterface9();
	virtual void _RESERVEDIO80211P2PInterface10();
	virtual void _RESERVEDIO80211P2PInterface11();
	virtual void _RESERVEDIO80211P2PInterface12();
	virtual void _RESERVEDIO80211P2PInterface13();
	virtual void _RESERVEDIO80211P2PInterface14();
	virtual void _RESERVEDIO80211P2PInterface15();
};

static_assert(sizeof(IO80211P2PInterface) == sizeof(IO80211VirtualInterface),
              "IO80211P2PInterface has another size");

#endif
