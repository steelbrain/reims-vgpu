/*
 * ReimsWlanInterface: the station interface macOS joins networks and sends frames through
 * (ReimsWlan.hpp). Its requests go to the device and the device's events come back as the
 * messages an adapter's firmware causes, in the family's layouts (RwlnPayloads.hpp).
 *
 * Everything runs on the controller's work queue: the device's interrupt, the packet queues'
 * actions and, through gated(), the family's requests, whichever thread they come on. service()
 * is the one place the device's side is worked off. Between passes nothing polls; the other timers
 * are for a scan or a join the device leaves unanswered, for a packet pool that ran dry, and for
 * the counters in the registry.
 *
 * service() runs from a timer that is due at once, never from an interrupt source or a queue's
 * action. A timer's action holds the queue's gate on a thread of its own; the others run on the
 * queue's own thread, and from there setLinkState() panics in the family ("trying to send on
 * thread"). The family may let go of the gate, or keep it and wait, while it is told something, so
 * no other timer runs service(), and what it reads of the link is under a lock of its own.
 *
 * The link. The host's radio is the truth: a LINK event says whether the host is connected and to
 * what. The interface tells macOS once its data path is up, by the messages a finished join
 * causes. macOS leaves a link at once that it did not ask for, so for a host that is already
 * connected when the guest starts, or changes its network by itself, the interface has macOS ask:
 * takeLink() makes the request to join that a person's choice in the menu leads to, and the join
 * is answered here, from the link the host has. It never reaches the device, so nothing of it
 * can touch the host's connection, and no password is asked or known. What becomes of a link that
 * macOS leaves is in RwlnLink.hpp.
 *
 * macOS 14's family has no Wi-Fi core that a scan's networks, a join and a link go through: it
 * asks the driver itself, in requests of its own (ReimsWlanRequests.cpp).
 */

#pragma once

#include <IOKit/IOInterruptEventSource.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOTimerEventSource.h>
#include <kern/thread_call.h>

#include "RwlnDevice.hpp"
#if RWLN_MACOS < 15
#include "RwlnHeard.hpp"
#endif
#include "RwlnLink.hpp"
#if RWLN_MACOS >= 15
#include "RwlnScan.hpp"
#endif
#include "RwlnPayloads.hpp"
#if RWLN_SKYWALK
#include "abi/IO80211InfraProtocol.h"
#include "abi/IO80211WorkQueue.h"
#include "abi/IOSkywalkPackets.h"
using RwlnInterfaceBase = IO80211InfraProtocol;
using RwlnQueue = IO80211WorkQueue;
#else
#include <IOKit/network/IOBasicOutputQueue.h>

#include "abi/Requests.h"
#include "abi/macos13/IO80211Interface.h"
using RwlnInterfaceBase = IO80211Interface;
using RwlnQueue = IOWorkLoop;
#endif

class ReimsWlan;

class ReimsWlanInterface : public RwlnInterfaceBase {
	OSDeclareDefaultStructors(ReimsWlanInterface)

public:
	// Made and attached to its controller, not registered yet.
	static ReimsWlanInterface *withController(ReimsWlan *controller, RwlnDevice *device);
	// Registers it with macOS, its packet pool and queues, and then starts the device.
	bool publish();

	// The controller's: macOS turned Wi-Fi on or off; the registry's counters changed.
	void setPower(bool on);
	void reportSoon();

	void stop(IOService *provider) override;
	void free() override;
#if RWLN_SKYWALK
	IOReturn enable(uint32_t options) override;
	IOReturn disable(uint32_t options) override;
	IOReturn enableDatapath() override;
	IOReturn disableDatapath() override;
	uint32_t getHardwareAssists() override;
	IOReturn processBSDCommand(__ifnet *netif, uint32_t command, void *data) override;

	CCLogStream *getLogger() const override;
#if RWLN_MACOS >= 15
	IO80211Controller *getController() override;
#endif
	uint32_t getTxQueueDepth() override;
	uint32_t getRxQueueCapacity() override;
	IOSkywalkPacketQueue *getMultiCastQueue() override;
	uint16_t getTxHeadroom() override;
	IOSkywalkRxCompletionQueue *getRxCompQueue() override;
	IOSkywalkTxCompletionQueue *getTxCompQueue() override;
	IOSkywalkTxSubmissionQueue *getTxSubQueue(apple80211_wme_ac category) override;
	IOSkywalkPacketBufferPool *getTxPacketPool() override;
	IOSkywalkPacketBufferPool *getRxPacketPool() override;
	uint8_t getNumTxQueues() override;

#if RWLN_MACOS >= 26
	IOReturn setMacAddress(mloAddrArray &addresses) override;
	IOReturn setWCL_LINK_STATE_UPDATE(apple80211_wcl_update_link_state *data) override;
#elif RWLN_MACOS >= 15
	IOReturn setMacAddress(ether_addr &address) override;
#else
	// The family's own messages, which it posts on the interface: only noted.
	IOReturn postMessage(uint32_t code, void *data, unsigned long length, bool wait) override;
#endif
#else
	SInt32 performCommand(IONetworkController *of, unsigned long command, void *first,
	                      void *second) override;
#if RWLN_MACOS == 13
	IOReturn attachToDataLinkLayer(uint32_t options, void *parameter) override;
#endif

	// The controller's: a request of macOS's by its number; the frames to send; whether the network
	// stack has the interface up.
	IOReturn answer(int number, bool set, void *data);
	void askedBeforePower(int number, bool set, IOReturn result); // for the registry
	uint32_t send(mbuf_t frame);
	void setEnabled(bool on);
	bool setAddress(const uint8_t address[6]);
#endif
	// Every request of the protocol, in ReimsWlanRequests.cpp.
#if RWLN_SKYWALK
#define RWLN_OVERRIDE(kind, method, argument) IOReturn method(argument data) override;
#else
#define RWLN_OVERRIDE(kind, method, argument) IOReturn method(argument data);
#endif
	RWLN_REQUESTS(RWLN_OVERRIDE)
#undef RWLN_OVERRIDE

private:
	// The family fixes four submission queues, one an access category.
	static constexpr uint32_t kSubmissions = 4;
	static constexpr uint32_t kTransmitDepth = 0x200, kReceiveDepth = 0x400;
	static constexpr uint32_t kPoolPackets = 0x1300, kPoolBuffer = 0x800;
	static constexpr uint32_t kHeadroom = 0x40;
	// The frames one pass takes before it lets the queue's other work run.
	static constexpr uint32_t kReceiveBudget = 256;
	// How long a scan and a join may stay unanswered.
	static constexpr uint32_t kScanMs = 25000, kJoinMs = 30000;

	template <typename Work> IOReturn gated(Work work)
	{
		if (!queue)
			return kIOReturnNotReady;
		return queue->runAction(
		    [](OSObject *, void *context, void *, void *, void *) -> IOReturn {
			    return (*static_cast<Work *>(context))();
		    },
		    this, &work, nullptr, nullptr, nullptr);
	}
	// gated(), for what needs the timers. macOS's family has the interface before they are made and
	// until it is freed, and nothing says that it asks for nothing meanwhile: what it asks then is
	// refused, with nothing touched. From the timers on it is taken, as macOS may ask as soon as the
	// interface is registered.
	template <typename Work> IOReturn asked(Work work)
	{
		return gated([this, &work]() -> IOReturn {
			return takes ? static_cast<IOReturn>(work()) : kIOReturnNotReady;
		});
	}

	bool makeQueues();
	bool makeSources();
	// The queue and the timers stay until the interface is freed, as a request may still be under way.
	void unpublish();

	// The device's side, under the gate.
	enum class Frames { Done, More, Dry };
	bool startDevice();
	void service();
	void serviceSoon();
	bool takeEvents();
	Frames takeFrames();
	bool deliver(const uint8_t *frame, uint32_t length);
#if RWLN_SKYWALK
	uint32_t submit(IOSkywalkPacket *const *packets, uint32_t count);
#endif
	void completeSent();
	void restartTransmit();
	void deviceFailed(const char *what);

	// The requests, under the gate. False: there is no room for one more.
	bool post(void *record, uint32_t kind, uint32_t length, uint32_t id);
	bool postBare(uint32_t kind, uint32_t id = 0);
	void postPower();
	bool postAddress();
	bool postJoin(RwlJoin &join);
	void clearSecret();
	uint32_t nextId();
	void followAddress(__ifnet *netif);

	// The events.
	void onNetwork(const RwlHeader &header, uint32_t length);
	void onScanDone(uint32_t status);
	void onJoinFailed(uint32_t reason);
	void badEvent(uint32_t kind, const char *why);
	void onLink(const RwlHeader &header, uint32_t length);
	void onQuality(const RwlQuality &quality);
	void lookAtConsole();
	void happened(char what);
	static uint64_t uptimeMs();
	void onReady();
	// Tells macOS of the link the host has, once the data path is up.
	void announce();
	void withdraw();
#if RWLN_SAYS_CHANNEL
	void sayChannel(bool there);
#endif
	void setState(bool up);
	// Has macOS ask for the link the host has: soon, and then on a thread of its own.
	void takeSoon();
	void takeIn(uint32_t ms);
	void takeLink();
	void tell(uint32_t code, void *data, size_t length);
	void setMeasure(int measure);

	// The registry's counters, at most once a second.
	void counted(uint32_t request);
	void report();
#if RWLN_MACOS < 15
	void noted(char what, uint32_t number, uint32_t first = 0, uint32_t second = 0);
	void reportOrder();
#endif

	ReimsWlan *controller; // not held: the controller owns the interface
	RwlnDevice *device;
	RwlnQueue *queue;

#if RWLN_SKYWALK
	IOSkywalkPacketBufferPool *pool;
	IOSkywalkTxSubmissionQueue *submissions[kSubmissions];
	IOSkywalkTxCompletionQueue *sentQueue;
	IOSkywalkRxCompletionQueue *receivedQueue;
	IOSkywalkRxSubmissionQueue *unusedQueue; // made as WTLWireless makes it, and never registered
#endif
	IOInterruptEventSource *interrupt;
	IOTimerEventSource *passTimer, *scanTimer, *joinTimer, *retryTimer, *reportTimer;

#if RWLN_SKYWALK
	// Packets copied to the device and not yet given back to macOS.
	IOSkywalkPacket *sent[kTransmitDepth];
	uint32_t sentCount;
#endif
	bool stalled; // the submission queues wait for room

	bool published; // registered, and the device started
	bool takes;     // the timers are there, and the interface has not ended
	bool ended;     // unpublished
	bool enabled;   // the data path is up
	bool powered;   // as macOS last asked
	bool readyDue;  // macOS is still to hear that the adapter is up
	uint8_t station[6];
	uint32_t lastId, scanId, joinId; // 0: none runs
	uint8_t joinAt[6];               // the access point the join asked for
	bool joinAborted;                // the family is owed the end of a join it gave up
#if RWLN_MACOS >= 15
	RwlnScanEnd scanEnd;
#endif
	uint32_t secretSlot; // the slot index of a join the device has not taken yet
	bool secretKept;

	// The host's link, and what macOS knows of it.
	RwlnLink hostLink;
	uint8_t hostAt[6]; // the access point the host was on last, where macOS has the one it joined
	// The last changes of the console and leaves of macOS's, for the registry.
	static constexpr uint32_t kTimes = 16;
	struct {
		char what;
		uint64_t at;
	} times[kTimes];
	uint32_t timesCount;
#if RWLN_MACOS >= 26
	// What macOS said with its last leaves, for the registry.
	static constexpr uint32_t kLeaves = 8;
	uint8_t leaves[kLeaves][kRwlnLeaveSaid];
	uint32_t leavesCount;
#endif
	// When the machine last went to sleep or woke, in ms since the start times two, and one more for
	// a wake: written past the gate, by the power management's thread, and taken by lookAtConsole().
	IONotifier *sleepInterest;
	uint64_t sleepWord, sleepSeen;
	uint32_t console; // consoleSession() as last looked at
	// The join macOS is to ask for, for a link it does not know of: takeLink() is to run, the family
	// has the request, and macOS asked.
	thread_call_t takeCall;
	bool takeDue, taking, taken;
	uint64_t takeAt; // when it is to run at the earliest, in ms since the start
	bool routing; // the call that makes the request has not returned
#if RWLN_MACOS == 15
	bool heardOf; // macOS was told of the network for the try at hand
#endif
#if RWLN_MACOS < 15
	RwlnHeard *heardNetworks; // what macOS is given of a scan
	bool partDue;             // a scan that the last one answers is owed its end
#if !RWLN_SKYWALK
	void tellUntilPower();
	uint32_t tellings; // how often
	alignas(8) uint8_t heardResult[kRwlnScanResultSize]; // the one of them given last
#endif
	uint32_t joinStatus;      // how the last join ended, 0 where it worked
	// The last things macOS asked for and was told, in their order, for the registry.
	static constexpr uint32_t kOrder = 256;
	struct {
		uint64_t at;
		uint32_t number, first, second;
		char what;
	} order[kOrder];
	uint32_t orderCount;
#endif
	uint8_t takenName[RWL_SSID_MAX], takenLength; // what macOS asked for
	uint8_t associate[kRwlnAssociateSize]; // takeLink()'s request, and its network as heard: a
	uint8_t heard[kRwlnBeaconMax];         // pass may be in the middle of a message of its own
	IOLock *linkLock; // of network and elements, for the family's reads; service() alone writes them
	RwlNetwork network;
	uint8_t elements[RWL_ELEMENTS_MAX];
	RwlQuality quality;
	int lastMeasure; // the link measure macOS was last given
	uint64_t qualityAt;
	uint32_t qualityCount;

	uint8_t record[RWL_EVENT_MAX];  // the event being read
	uint8_t message[kRwlnBeaconMax]; // the message being made

	struct Counters {
		uint32_t interrupts, sent, dropped, received, refusedFrames, dry;
		uint32_t scans, networks, joins, joined, joinsFailed, leaves, linkUps, linkDowns, unasked;
		uint32_t readies, familyLinkUp, familyLinkDown;
		uint32_t sixGhz; // the networks heard on a band macOS is not told of
		uint32_t badEvents, badKind; // the events refused, and of the last its kind and what is wrong
		const char *badWhy;
		uint32_t hosts; // the links of the host's own that macOS took
		uint32_t moves; // the host's from one access point to another that macOS kept its link over
		uint32_t keys[4]; // the joins by RWL_KEY_*
		uint32_t unreadJoins;
		uint32_t askedSecurity, askedCipher; // of the last request to join, read or not
		uint32_t takes, takesRefused, takesAsked, takeResult, takeWaited;
	} counters;
	uint32_t messageCounts[0x100];
	uint32_t requestCounts[kRwlnRequests];
	bool reporting;
};
