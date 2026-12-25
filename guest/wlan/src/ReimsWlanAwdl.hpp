/*
 * ReimsWlanAwdl: the interface macOS calls awdl0, for AWDL, the link between nearby Apple devices
 * that AirDrop uses (macOS 26, and 15 to 11 on x86-64). macOS makes it by a request to the station's
 * interface once the adapter says it can do AWDL, which it does where the host's radio can.
 *
 * macOS's Wi-Fi family runs the protocol. What it sets here goes to the device (reims_wlan_wire.h) as
 * its frames' contents, its role and the channels it wants, and the host's radio sends and listens.
 * What the radio hears comes back to the family whole; of the windows' clock, which the host keeps,
 * the interface makes the family's messages at each window's start and end (RwlnAwdl.hpp).
 *
 * Everything runs on the controller's work queue, as the station's interface does
 * (ReimsWlanInterface.hpp), whose interrupt is this one's too. The side of the device behind it is one
 * of its own: what goes wrong here ends AWDL and leaves the Wi-Fi alone.
 *
 * That of macOS 13 to 11 is another kind, with frames in mbufs and its requests by number, as the
 * station's is: what is its own is in ReimsWlanAwdlEthernet.cpp.
 */

#pragma once

#include "abi/Release.h"

#if RWLN_AWDL

#include <IOKit/IOTimerEventSource.h>

#include "RwlnAwdl.hpp"
#include "RwlnDevice.hpp"
#if RWLN_SKYWALK
#include "abi/IO80211AWDLProtocol.h"
#include "abi/IO80211Buffer.h"
#include "abi/IO80211WorkQueue.h"
#include "abi/IOSkywalkPackets.h"
using RwlnAwdlBase = IO80211AWDLProtocol;
using RwlnAwdlQueue = IO80211WorkQueue;
#else
#include "abi/RequestsAwdl.h"
#include "abi/macos13/IO80211VirtualInterface.h"
using RwlnAwdlBase = IO80211P2PInterface;
using RwlnAwdlQueue = IOWorkLoop;
#endif

class ReimsWlan;

class ReimsWlanAwdl : public RwlnAwdlBase {
	OSDeclareDefaultStructors(ReimsWlanAwdl)

public:
	static constexpr uint32_t kInterfaceRole = RWLN_MACOS >= 13 ? 6 : 4; // AWDL's, for macOS
	// Made and attached to its controller, for an address macOS gave; not registered yet.
	static ReimsWlanAwdl *withController(ReimsWlan *controller, RwlnSide *side,
	                                     const uint8_t address[6]);
#if RWLN_SKYWALK
	// Starts it under macOS's Wi-Fi family. False: it was refused, and may go.
	bool begin();
#endif
	// Registers it with macOS as awdl0, with its packets and queues, and starts the device's side.
	// False: macOS has no awdl0, and the interface stays, out of use, until the adapter goes.
	bool publish();
	bool there() const { return published; }
	bool over() const { return __atomic_load_n(&stopping, __ATOMIC_ACQUIRE); } // macOS ends it
	// The reverse, from wherever it got to. The queue and the timers stay until it is freed, as a
	// request of macOS's may still be under way.
	void unpublish();
	// The controller's, under the gate: the device interrupted.
	void serviceSoon();

	void stop(IOService *provider) override;
	void free() override;
#if RWLN_SKYWALK
	IOReturn enable(uint32_t options) override;
	IOReturn disable(uint32_t options) override;
	const char *getBSDNamePrefix() override;
	CCLogStream *getLogger() const override;
#if RWLN_MACOS >= 15
	IO80211Controller *getController() override;
#endif
	uint32_t getHardwareAssists() override;
#else
	// The controller's: the network stack has the interface up, or not; frames wait to be sent; a
	// request of macOS's by its number.
	void setEnabled(bool on);
	void powered(); // the Wi-Fi has power again
	void send();
	IOReturn answer(int number, bool set, void *data);
	void refuse(int number, bool set); // counts one the interface does not take
#endif
#if RWLN_MACOS >= 15
	IOReturn setMacAddress(ether_addr &address) override;
#else
	// macOS 14 and 13 ask the controller for another address (ReimsWlan::setVirtualHardwareAddress).
	IOReturn setMacAddress(ether_addr &address);
	IOReturn setAddress(ether_addr &address);
#endif

#if RWLN_SKYWALK
#define RWLN_OVERRIDE(kind, method, argument) IOReturn method(argument data) override;
#else
#define RWLN_OVERRIDE(kind, method, argument) IOReturn method(argument data);
#endif
	RWLN_AWDL_REQUESTS(RWLN_OVERRIDE)
#undef RWLN_OVERRIDE

private:
	static constexpr uint32_t kDepth = 0x100, kPoolPackets = 0x400, kPoolBuffer = 0x800;
	static constexpr uint32_t kHeadroom = 0x40, kReceiveBudget = 128;
	// How many failures of one kind the guest's log hears of.
	static constexpr uint32_t kToldOf = 4;
	// How much of a window may be over before the message of its start says nothing any more, in us.
	static constexpr uint32_t kLate = RwlnAwdlClock::kWindow / 2;

	// What macOS set, each a request of the device's that is made again whenever AWDL comes on.
	enum Set : uint32_t { kPower = 1, kSequence = 2, kRole = 4, kTemplate = 8, kRepeat = 16 };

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

#if RWLN_SKYWALK
	bool makeQueues();
#endif
	bool makeTimers();

	// The device's side, under the gate.
	void service();
	bool ready();
	void failed(const char *what);
	bool takeEvents();
	bool takeFrames();
#if RWLN_SKYWALK
	uint32_t submit(IOSkywalkPacket *const *packets, uint32_t count);
#if RWLN_AWDL_COUNTS_SENT
	void countSent(IOSkywalkPacket *packet, const uint8_t *frame);
#endif
#else
	void heard(const RwlAwdlFrame &frame, const uint8_t *body, uint32_t length);
	bool deliver(const uint8_t *frame, uint32_t length);
	void followLink();
	mbuf_t packetOf(const uint8_t *bytes, uint32_t length);
	bool sendTaken(); // false: the device has no room for all of them
	void giveBackTaken();
#endif
#if RWLN_AWDL_TELLS_PEERS
	void tellPeers();
#endif
	void completeSent();
	void restartTransmit();

	// The requests, under the gate: those of `due` that there is room for.
	void set(uint32_t which);
	void postDue();
	bool post(void *record, uint32_t kind, uint32_t length, uint32_t id, const uint8_t *records = nullptr,
	          uint32_t count = 0);
	void turn(bool on);
	uint32_t nextId();

	// The events.
	void onState(uint32_t state);
	void onFrame(const RwlHeader &header);
	void onClock(const RwlAwdlClock &said);
	void onSent(uint32_t id, uint32_t result);
	void onWindow();
	void tell(uint32_t code, void *data, size_t length);

	void counted(uint32_t request);
	void reportSoon();
	void report();
	static uint64_t uptimeUs();

	ReimsWlan *controller; // not held: the controller owns the interface
	RwlnSide *side;
	RwlnAwdlQueue *queue;
#if RWLN_SKYWALK
	IOSkywalkPacketBufferPool *pool;
	IOSkywalkTxSubmissionQueue *submission;
	IOSkywalkTxCompletionQueue *sentQueue;
	IOSkywalkRxCompletionQueue *receivedQueue;
#endif
	IOTimerEventSource *passTimer, *windowTimer, *retryTimer, *reportTimer;

#if RWLN_SKYWALK
	IOSkywalkPacket *sent[kDepth]; // copied to the device and not yet given back to macOS
#endif
	uint32_t sentCount; // of them; macOS 13's go back at once
#if !RWLN_SKYWALK
	// Taken from the family's queues, in their order, and not given to the device yet.
	static constexpr uint32_t kOfOneClass = 8, kForGroups = 8;
	static constexpr uint32_t kTaken = 4 * kOfOneClass + kForGroups;
	mbuf_t takenFrames[kTaken];
	uint32_t takenAt, takenCount;
	bool linkUp; // as the family was told
	RwlnAwdlLinkWait linkWait;
	RwlnAwdlPeers peers;
	uint32_t unknownPeers, unknownWhat; // requests that do neither, and what the last one asked for
	// How often the family said that frames wait, was asked for some, and had none then.
	uint32_t called, asked, nothing;
	uint32_t plain; // frames without AWDL's own header
	static constexpr size_t kAddresses = 12; // the two in front of a frame
#elif RWLN_AWDL_TELLS_PEERS
	RwlnAwdlPeers peers;
#endif
	bool stalled; // the submission queue waits for room

	bool published, enabled;
	bool ended; // unpublished
	bool stopping;
	uint32_t refusals; // of the device's side in a row
	uint32_t failures; // in all, of one that ran
	uint32_t busies;   // how often in a row the host could not have AWDL on
	bool wanted;  // macOS has AWDL on
	bool on;      // the host has
	uint32_t given; // of Set, what macOS has set
	uint32_t due;   // of those, what the device is still to hear
	uint8_t self[6];
	uint32_t lastId;

	RwlAwdlRole role;
	RwlAwdlSequence sequence;
	uint32_t offset, windows; // of the frame repeated
	uint8_t frameTemplate[RWL_AWDL_TEMPLATE_MAX], frameRepeat[RWL_AWDL_RECORDS_MAX];
	uint32_t templateLength, repeatLength;
	// macOS's blocks, as it reads them back.
	uint8_t keptSequence[kRwlnAwdlSequenceSize], keptMaster[kRwlnAwdlMasterChannelSize],
	    keptState[kRwlnAwdlSyncStateSize], keptElection[kRwlnAwdlElectionSize];

	RwlnAwdlClock clock;
	bool windowOpen; // macOS was told of its start
	uint32_t lastWindow;

	// Whom the last frames sent once were for.
	static constexpr uint32_t kSends = 16;
	struct {
		uint32_t id;
		uint8_t to[6];
	} sends[kSends];

	uint8_t record[RWL_AWDL_EVENT_MAX]; // the event being read

	struct Counters {
		uint32_t sent, sentToOne, dropped, received, receivedByOne, refusedFrames, dry;
		uint32_t heard, unheld, poolless, bad, clocks, starts, ends, late;
		uint32_t templates, repeats, sends, heardOf, unheardOf, state;
	} counters;
	uint32_t requestCounts[kRwlnAwdlRequests];
#if !RWLN_SKYWALK
	static constexpr uint32_t kNumbers = 0x240;
	uint8_t refusedCounts[2][kNumbers]; // of a get and of a set, by the number
	bool refusedChanged;
	void reportRefused();
#endif
	bool reporting;
};

#endif
