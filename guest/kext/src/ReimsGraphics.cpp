/*
 * ReimsGraphics: the reims-graphics device's display driver (ReimsGraphics.hpp
 * says what it does and on which threads).
 */

#include "ReimsGraphics.hpp"
#include "RgfxAccelerator.hpp"
#include "RgfxAnswerLook.hpp"
#include "RgfxBatterySource.hpp"
#include "RgfxBootConsole.hpp"
#include "RgfxCompletionArm.hpp"
#include "RgfxControlRing.hpp"
#include "RgfxDisplayPower.hpp"
#include "RgfxFeatures.hpp"
#include "RgfxLifecycleAnswers.hpp"
#include "RgfxPat.hpp"
#include "RgfxPipeColor.hpp"
#include "RgfxPointerDevice.hpp"
#include "RgfxRegionMapping.hpp"
#include "RgfxResumed.hpp"
#include "RgfxRingPosts.hpp"
#include "RgfxStopRequest.hpp"
#include "RgfxSubmitGate.hpp"
#include "RgfxSurfaceHold.hpp"
#include "RgfxTrackpadDevice.hpp"
#include "RgfxVectorCounts.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/IOMessage.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/IOUserClient.h>
#include <kern/clock.h>
#include <kern/task.h>
#include <kern/task_ref.h>
#include <kern/thread.h>
#include <libkern/libkern.h>
#include <libkern/OSKextLib.h>

#include "RgfxAccelTypes.hpp"
#include "RgfxDeviceBars.hpp"
#include "RgfxDisplayIdentity.hpp"
#include "RgfxTrace.hpp"

OSDefineMetaClassAndStructors(RgfxStopRequestService, IOService);

#if defined(__x86_64__)
#define super IOFramebuffer
OSDefineMetaClassAndStructors(ReimsGraphics, IOFramebuffer);
#else
#define super IOMobileFramebufferLegacy
OSDefineMetaClassAndStructors(ReimsGraphics, IOMobileFramebufferLegacy);
#endif

namespace {

// The control ring's byte ring is a power of two, so an index wraps with a mask.
constexpr UInt32 kRingBytes = RGFX_CONTROL_RING_DATA_SIZE;
constexpr UInt32 kRingMask = kRingBytes - 1;
static_assert((kRingBytes & kRingMask) == 0, "the ring size is not a power of two");
constexpr UInt32 kHeaderBytes = sizeof(RgfxMsgHeader);

// A message's size is a multiple of this.
constexpr UInt32 kMsgAlign = 8;

// What a call naming a mode or depth the framebuffer does not hold answers (RgfxDisplayModes.hpp).
static_assert(kRgfxIOReturnError == static_cast<uint32_t>(kIOReturnError) &&
                  kRgfxIOReturnUnsupportedMode == static_cast<uint32_t>(kIOReturnUnsupportedMode),
              "RgfxDisplayModes.hpp's statuses are IOReturn's");
#if defined(__x86_64__)
// A mode the device no longer shows (RgfxDisplayModes.hpp).
static_assert(kRgfxModeNeverShowFlag == kDisplayModeNeverShowFlag,
              "RgfxDisplayModes.hpp's never-show flag is IOGraphicsTypes.h's");
// The display's connection is built in (RgfxDisplayIdentity.hpp).
static_assert(kRgfxDisplayConnectionFlags == kIOConnectionBuiltIn,
              "RgfxDisplayIdentity.hpp's connection flags are IOGraphicsTypes.h's built-in one");
IOReturn noSuchMode(RgfxModeCall call)
{
	return static_cast<IOReturn>(rgfxNoSuchModeStatus(call));
}
#endif

// The ring header's fields, by their offset in it (each in a 64-byte line).
constexpr UInt32 kRingProducer = __builtin_offsetof(RgfxRingHeader, producer);
constexpr UInt32 kRingConsumer = __builtin_offsetof(RgfxRingHeader, consumer);
constexpr UInt32 kRingConsumerIdle = __builtin_offsetof(RgfxRingHeader, consumer_idle);
constexpr UInt32 kRingMemoryRoom = __builtin_offsetof(RgfxRingHeader, memory_room);
constexpr UInt32 kRingProducerWaiting = __builtin_offsetof(RgfxRingHeader, producer_waiting);
constexpr UInt32 kRingArmed = __builtin_offsetof(RgfxRingHeader, armed);
constexpr UInt32 kRingGuestClockOffset = __builtin_offsetof(RgfxRingHeader, guest_clock_offset_ns);
constexpr UInt32 kRingGuestClockBound = __builtin_offsetof(RgfxRingHeader, guest_clock_bound_ns);

// Scanout rows start on 256-byte boundaries, as the option ROM's do, so the
// boot frame keeps its layout when the driver takes the display over.
constexpr UInt32 kStrideAlign = 256;
constexpr UInt32 kMaxDimension = kRgfxDisplayMaxDimension;

// How long a command waits for ring space, and then for its answer. Both keep a deadline, as
// neither waits for the host's work: the ring's room frees as the host's reader takes messages
// off it into the contexts' lanes, which it does behind no compile, so a ring full for 5 s is a
// host that stopped reading; and the asks answered within kAnswerTimeoutMs are the display's
// commands, which the host's display answers on no context's lane. A wait behind a compile has no
// deadline (RgfxAnswerWait.hpp).
constexpr UInt32 kPostTimeoutMs = 5000;
constexpr UInt32 kAnswerTimeoutMs = 5000;
// How often the control ring's room line is logged at most, while posts sleep for room: a summary,
// at most once a minute (docs/conventions.md).
constexpr UInt32 kRoomLogMs = 60000;
// How often ring 0's count line is logged at most (noteRingPosts): a summary, at most once a minute
// (docs/conventions.md).
constexpr UInt32 kRingPostsLogMs = 60000;

// Ring 0's posts and doorbells by kind (RgfxRingPosts.hpp), the device's: a head posts on display
// 0's ring.
RgfxRingPosts gRingPosts = {};

// Answers carry the device's status; a payload the driver cannot read is
// answered with this one.
constexpr UInt32 kStatusUnreadable = 0xffffffff;

// The ring's header fields: atomic, as the protocol orders them.
inline UInt64 load64(const volatile UInt8 *p)
{
	return __atomic_load_n(reinterpret_cast<const volatile UInt64 *>(p), __ATOMIC_ACQUIRE);
}

inline void store64(volatile UInt8 *p, UInt64 value)
{
	__atomic_store_n(reinterpret_cast<volatile UInt64 *>(p), value, __ATOMIC_RELEASE);
}

inline UInt32 load32(const volatile UInt8 *p)
{
	return __atomic_load_n(reinterpret_cast<const volatile UInt32 *>(p), __ATOMIC_ACQUIRE);
}

inline void store32(volatile UInt8 *p, UInt32 value)
{
	__atomic_store_n(reinterpret_cast<volatile UInt32 *>(p), value, __ATOMIC_RELEASE);
}

inline void fullFence()
{
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
}

// Ring 0's submit ring as RgfxControlRing.hpp writes it: the rings' mapping, and the
// write-combined one of the data's span (null where none was made: every word then goes through
// the rings' mapping).
struct ControlWords {
	volatile UInt8 *rings;
	volatile UInt8 *combined;

	void data(UInt32 at, UInt64 word, bool viaCombined)
	{
		volatile UInt8 *p = viaCombined && combined ? combined + (at - kRgfxControlWcFrom)
		                                            : rings + at;
		*reinterpret_cast<volatile UInt64 *>(p) = word;
	}
	void storeFence() { rgfxStoreFence(); }
	void publish(UInt64 count) { store64(rings + RGFX_CONTROL_SUBMIT_OFFSET + kRingProducer, count); }
	void fullFence() { ::fullFence(); }
	UInt32 consumerIdle() { return load32(rings + RGFX_CONTROL_SUBMIT_OFFSET + kRingConsumerIdle); }
};

// A payload's 32-bit field, little-endian as x86-64 is.
inline UInt32 field32(const volatile UInt8 *payload, UInt32 offset)
{
	return *reinterpret_cast<const volatile UInt32 *>(payload + offset);
}

// The guest's clock in nanoseconds, which RgfxVblankClock maps the host's stamps in, and back: an
// x86-64 guest's mach_absolute_time counts nanoseconds, and an arm64 guest's its timebase's ticks.
inline UInt64 clockNs(UInt64 absolute)
{
#if defined(__arm64__)
	UInt64 ns = 0;
	absolutetime_to_nanoseconds(absolute, &ns);
	return ns;
#else
	return absolute;
#endif
}

inline UInt64 clockAbsolute(UInt64 ns)
{
#if defined(__arm64__)
	UInt64 absolute = 0;
	nanoseconds_to_absolutetime(ns, &absolute);
	return absolute;
#else
	return ns;
#endif
}

} // namespace

// MARK: - Registers and the control rings

UInt32 ReimsGraphics::readRegister(UInt32 offset) const
{
	return rgfxDeviceRead32(registers, offset, mailbox);
}

void ReimsGraphics::writeRegister(UInt32 offset, UInt32 value)
{
	rgfxDeviceWrite32(registers, offset, value, mailbox);
}

volatile UInt8 *ReimsGraphics::ring(UInt32 offset) const
{
	return rings + offset;
}

// Puts one command on ring 0 if it fits, without blocking: callable with a
// spin lock held. The doorbell rings only when the host's consumer sleeps. A head's
// commands go on display 0's ring, as do all of the ring's calls below.
bool ReimsGraphics::tryPost(UInt32 type, const void *message, UInt32 size, UInt64 *seqno,
                            UInt64 *waiterSeqno)
{
	if (isHead())
		return device->tryPost(type, message, size, seqno, waiterSeqno);
	if (size < kHeaderBytes || size % kMsgAlign || size > kLifecycleMessageMax || !ready)
		return false;
	IOSimpleLockLock(submitLock);
	const bool written = writeLocked(type, message, size, seqno, waiterSeqno);
	const bool bell = written && publishLocked();
	IOSimpleLockUnlock(submitLock);
	if (bell)
		ringControl();
	return written;
}

// Writes one command at the producer's place if it fits, submitLock held, without publishing
// it: false where the ring has no room for it.
bool ReimsGraphics::writeLocked(UInt32 type, const void *message, UInt32 size, UInt64 *seqno,
                                UInt64 *waiterSeqno)
{
	volatile UInt8 *header = ring(RGFX_CONTROL_SUBMIT_OFFSET);
	ControlWords words = {rings, controlData};
	UInt64 used = produced - load64(header + kRingConsumer);
	UInt32 offset = static_cast<UInt32>(produced) & kRingMask;
	UInt32 tail = kRingBytes - offset;
	UInt32 pad = tail < size ? tail : 0;
	if (used > kRingBytes || kRingBytes - used < static_cast<UInt64>(pad) + size)
		return false;
	if (pad) {
		// A message never wraps: type 0 pads to the ring's end. When 8
		// bytes are left, they hold its type and size alone.
		const UInt32 padHeader[4] = {RGFX_MSG_PAD, pad, 0, 0};
		rgfxControlWrite(words, offset, padHeader, pad >= kHeaderBytes ? 16 : 8);
		produced += pad;
		offset = 0;
	}
	UInt64 s = nextSeqno++;
	if (waiterSeqno)
		__atomic_store_n(waiterSeqno, s, __ATOMIC_RELEASE);
	// The caller filled the payload fields; the header is stamped here.
	const RgfxMsgHeader h = {type, size, s};
	rgfxControlWrite(words, offset, &h, kHeaderBytes);
	rgfxControlWrite(words, offset + kHeaderBytes, static_cast<const UInt8 *>(message) + kHeaderBytes,
	                 size - kHeaderBytes);
	produced += size;
	rgfxRingPostNote(gRingPosts, rgfxRingKind(type, message, size));
	if (seqno)
		*seqno = s;
	return true;
}

// Publishes what writeLocked wrote, submitLock held, after it: whether the host's consumer sleeps,
// and ringControl is to wake it once the lock is let go (rgfxControlPublishWantsBell).
bool ReimsGraphics::publishLocked()
{
	ControlWords words = {rings, controlData};
	const bool bell = rgfxControlPublishWantsBell(words, produced);
	rgfxRingPublishNote(gRingPosts, bell);
	return bell;
}

// Ring 0's doorbell, out of submitLock: its write exits to the host, which no other CPU's post
// waits out.
void ReimsGraphics::ringControl()
{
	writeRegister(RGFX_REG_DOORBELL, RGFX_CONTROL_RING_ID);
}

// Puts one command on ring 0, waiting for space (waitForRoom): thread context only. A message
// that can never fit is refused at once.
IOReturn ReimsGraphics::post(UInt32 type, const void *message, UInt32 size, UInt64 *seqno,
                             UInt64 *waiterSeqno)
{
	if (isHead())
		return device->post(type, message, size, seqno, waiterSeqno);
	if (size < kHeaderBytes || size % kMsgAlign || size > kLifecycleMessageMax)
		return kIOReturnBadArgument;
	uint64_t deadline = 0;
	clock_interval_to_deadline(kPostTimeoutMs, kMillisecondScale, &deadline);
	if (rgfxRingRoomPost([&] { return roomMark(); },
	                     [&] { return tryPost(type, message, size, seqno, waiterSeqno); },
	                     [&] {
		                     if (!ready)
			                     return false;
		                     askForRoom();
		                     return true;
	                     },
	                     [&](UInt64 mark) { return waitForRoom(mark, deadline); }))
		return kIOReturnSuccess;
	if (!ready)
		return kIOReturnNotReady;
	// Once per command type a boot: every post meets a ring that stays full.
	static char site;
	if (rgfxFirstCalls(&site, type, 1))
		IOLog("ReimsGraphics: command %u: the control ring stayed full\n", type);
	return kIOReturnTimeout;
}

UInt64 ReimsGraphics::roomMark() const
{
	return rgfxRingRoomMark(isHead() ? device->room : room);
}

void ReimsGraphics::askForRoom()
{
	if (isHead())
		return device->askForRoom();
	store32(ring(RGFX_CONTROL_SUBMIT_OFFSET) + kRingProducerWaiting, 1);
	fullFence();
}

bool ReimsGraphics::waitForRoom(UInt64 mark, uint64_t deadline)
{
	if (isHead())
		return device->waitForRoom(mark, deadline);
	uint64_t backstop = 0;
	nanoseconds_to_absolutetime(uint64_t{kRgfxRingRoomBackstopUs} * 1000, &backstop);
	rgfxRingRoomWait(room);
	bool log = false;
	RgfxRingRoomStats seen = {};
	IOLockLock(stateLock);
	if (ready && rgfxRingRoomSleeps(room, mark)) {
		const uint64_t from = mach_absolute_time();
		const wait_result_t r = IOLockSleepDeadline(
		    stateLock, &room, rgfxRingRoomSleepUntil(from, backstop, deadline), THREAD_UNINT);
		uint64_t ns = 0, nowNs = 0;
		const uint64_t to = mach_absolute_time();
		absolutetime_to_nanoseconds(to - from, &ns);
		absolutetime_to_nanoseconds(to, &nowNs);
		log = rgfxRingRoomNote(roomStats, ns, r == THREAD_AWAKENED, nowNs,
		                       static_cast<uint64_t>(kRoomLogMs) * 1000000ull);
		seen = roomStats;
	}
	IOLockUnlock(stateLock);
	rgfxRingRoomDone(room);
	if (log)
		IOLog("ReimsGraphics: control ring room: %llu sleeps (%llu woken by a pass), %llu us "
		      "asleep in all, %llu us at most; %llu SUBMIT_ROOM records taken\n",
		      seen.sleeps, seen.woken, seen.sleptNs / 1000, seen.mostNs / 1000,
		      __atomic_load_n(&roomRecords, __ATOMIC_RELAXED));
	return ready && mach_absolute_time() < deadline;
}

// Sends a display-control command and waits for its answer, COMPLETE or DISPLAYS, which the
// work loop hands over: thread context only, never on the work loop.
IOReturn ReimsGraphics::command(UInt32 type, const void *message, UInt32 size)
{
	if (isHead())
		return device->command(type, message, size);
	uint64_t deadline = 0;
	clock_interval_to_deadline(kAnswerTimeoutMs, kMillisecondScale, &deadline);
	// Take a waiter first, so the answer finds this thread by seqno once the message is on the
	// ring; a free one frees up with the shared array as its event.
	ControlWaiter *w = nullptr;
	IOLockLock(stateLock);
	while (!w && ready) {
		for (UInt32 i = 0; i < kControlWaiters && !w; i++) {
			if (!controlWaiters[i].waiting)
				w = &controlWaiters[i];
		}
		if (!w && IOLockSleepDeadline(stateLock, controlWaiters, deadline, THREAD_UNINT) ==
		              THREAD_TIMED_OUT)
			break;
	}
	if (!w) {
		const bool up = ready;
		IOLockUnlock(stateLock);
		if (!up)
			return kIOReturnNotReady;
		IOLog("ReimsGraphics: command %u: every control waiter is taken\n", type);
		return kIOReturnBusy;
	}
	w->waiting = true;
	w->seqno = 0;
	w->status = 0;
	w->done = false;
	IOLockUnlock(stateLock);

	UInt64 s = 0;
	const uint64_t from = mach_absolute_time();
	IOReturn r = post(type, message, size, &s, &w->seqno);
	IOLockLock(stateLock);
	while (r == kIOReturnSuccess && !w->done) {
		if (!ready)
			r = kIOReturnNotReady;
		else if (IOLockSleepDeadline(stateLock, &w->done, deadline, THREAD_UNINT) ==
		             THREAD_TIMED_OUT &&
		         !w->done)
			r = kIOReturnTimeout;
	}
	UInt32 status = w->status;
	w->waiting = false;
	w->seqno = 0;
	// A slot freed: the free event is the shared array, the slot seekers'.
	IOLockWakeup(stateLock, controlWaiters, false);
	const uint64_t to = mach_absolute_time();
	uint64_t ns = 0, nowNs = 0;
	absolutetime_to_nanoseconds(to - from, &ns);
	absolutetime_to_nanoseconds(to, &nowNs);
	const RgfxSlowLine slow = slowAnswers.waited(type, ns, nowNs);
	const RgfxSlowAnswers::Counts counts = slowAnswers.told;
	IOLockUnlock(stateLock);
	if (slow == RgfxSlowLine::First)
		IOLog("ReimsGraphics: command %u (seqno %llu) waited %llu ms: its caller stopped for "
		      "that long\n",
		      type, s, ns / 1000000);
	else if (slow == RgfxSlowLine::Count)
		IOLog("ReimsGraphics: %u more commands waited 100 ms or longer, command %u the longest: "
		      "%llu ms\n",
		      counts.commands, counts.mostType, counts.mostNs / 1000000);

	// Once per command type, and status, a boot.
	if (r == kIOReturnTimeout) {
		static char unanswered;
		if (rgfxFirstCalls(&unanswered, type, 1))
			IOLog("ReimsGraphics: command %u (seqno %llu): no answer\n", type, s);
		return kIOReturnTimeout;
	}
	if (r != kIOReturnSuccess)
		return r;
	if (status != 0) {
		static char refused;
		if (rgfxFirstCalls(&refused, (static_cast<UInt64>(type) << 32) | status, 1))
			IOLog("ReimsGraphics: command %u (seqno %llu): status %u\n", type, s, status);
		return kIOReturnError;
	}
	return kIOReturnSuccess;
}

IOReturn ReimsGraphics::postLifecycle(UInt32 type, const void *message, UInt32 size,
                                      UInt32 replyType, void *reply, UInt32 replyCapacity,
                                      UInt32 *replyLength, UInt64 *seqno, UInt32 timeoutMs)
{
	if (replyLength)
		*replyLength = 0;
	if (!replyType)
		return post(type, message, size, seqno);
	// An answer the event handler would drop: no thread waits for it, as none would wake.
	if (!rgfxLifecycleAnswer(replyType)) {
		IOLog("ReimsGraphics: lifecycle %u: no event of type %u answers a waiter\n", type,
		      replyType);
		return kIOReturnUnsupported;
	}

	// Take a waiter of the ask's kind, so the answer finds this thread once the message is on the
	// ring. Both waits, for the waiter and for the answer, are in `timeoutMs`'s mode
	// (RgfxAnswerWait.hpp), and end where the device stops: quiesce wakes them.
	uint64_t deadline = 0;
	if (rgfxWaitHasDeadline(timeoutMs))
		clock_interval_to_deadline(timeoutMs, kMillisecondScale, &deadline);
	const UInt32 interruptible =
	    rgfxWaitInterruptible(timeoutMs) ? THREAD_INTERRUPTIBLE : THREAD_UNINT;
	// Sleeps on `event` under stateLock until woken, or past the deadline where there is one.
	auto sleepOn = [this, deadline, interruptible](void *event) {
		const wait_result_t r =
		    deadline ? IOLockSleepDeadline(stateLock, event, deadline, interruptible)
		             : IOLockSleep(stateLock, event, interruptible);
		return r == THREAD_TIMED_OUT     ? kRgfxSleepTimedOut
		       : r == THREAD_INTERRUPTED ? kRgfxSleepInterrupted
		                                 : kRgfxSleepWoken;
	};
	auto upNow = [this] { return answers(); };
	const RgfxWaiterKind kind = rgfxWaiterKind(type);
	LifecycleWaiter *w = nullptr;
	IOLockLock(stateLock);
	const RgfxWaitEnd took = rgfxAwait(
	    [this, kind, &w] {
		    const int32_t at = rgfxFreeWaiter(
		        kind, [this](uint32_t i) { return lifecycleWaiters[i].replyType == 0; });
		    w = at >= 0 ? &lifecycleWaiters[at] : nullptr;
		    return w != nullptr;
	    },
	    upNow, [&sleepOn, this] { return sleepOn(lifecycleWaiters); });
	// No waiter, the message not posted: kIOReturnBusy where the wait for one ended at its
	// deadline or at the thread's abort, so the caller never takes it for a message posted and
	// unanswered (kIOReturnTimeout, kIOReturnAborted below).
	if (took != kRgfxWaitAnswered) {
		IOLockUnlock(stateLock);
		if (took == kRgfxWaitStopped)
			return kIOReturnNotReady;
		static char untaken;
		if (rgfxFirstCalls(&untaken, (static_cast<UInt64>(type) << 32) | took, 1))
			IOLog("ReimsGraphics: lifecycle %u: every waiter of its kind is taken, %s\n", type,
			      took == kRgfxWaitTimedOut ? "past its deadline" : "and its thread aborted");
		return kIOReturnBusy;
	}
	w->seqno = 0;
	w->replyType = replyType;
	w->length = 0;
	w->done = false;
	const bool download = type == RGFX_CMD_SURFACE_DOWNLOAD;
	const UInt64 lookNs = rgfxAnswerLookNs(download, w->downloadMisses);
	IOLockUnlock(stateLock);

	UInt64 s = 0;
	IOReturn r = post(type, message, size, &s, &w->seqno);
	const UInt64 posted = mach_absolute_time();
	// Most answers come within tens of microseconds: looked for here first (RgfxAnswerLook.hpp).
	if (r == kIOReturnSuccess)
		lookForAnswer(w, lookNs);
	IOLockLock(stateLock);
	// Each waiter sleeps on its own `done`, so an answer wakes only the thread it is for, not
	// every waiter (which, with many in flight, would herd on stateLock and starve the work loop
	// that delivers the answers). The free event below stays the shared array, a slot's seekers'.
	if (r == kIOReturnSuccess)
		r = rgfxWaitReturn(rgfxAwait([w] { return w->done; }, upNow,
		                             [&sleepOn, w] { return sleepOn(&w->done); }));
	if (r == kIOReturnSuccess) {
		if (download)
			w->downloadMisses = rgfxDownloadMisses(
			    w->downloadMisses, clockNs(mach_absolute_time() - posted));
		UInt32 n = w->length < replyCapacity ? w->length : replyCapacity;
		memcpy(reply, w->reply, n);
		if (replyLength)
			*replyLength = n;
	}
	w->replyType = 0;
	w->seqno = 0;
	IOLockWakeup(stateLock, lifecycleWaiters, false);
	IOLockUnlock(stateLock);
	// Once per command type and end a boot (docs/conventions.md).
	static char unanswered;
	if ((r == kIOReturnTimeout || r == kIOReturnAborted || r == kIOReturnNotReady) &&
	    rgfxFirstCalls(&unanswered, (static_cast<UInt64>(type) << 32) | static_cast<UInt32>(r),
	                   1))
		IOLog("ReimsGraphics: lifecycle %u (seqno %llu): no answer: %s\n", type, s,
		      r == kIOReturnTimeout   ? "its deadline passed"
		      : r == kIOReturnAborted ? "its thread was aborted"
		                              : "the device stopped");
	if (seqno)
		*seqno = s;
	return r;
}

IOReturn ReimsGraphics::postDeferred(UInt32 context, UInt32 type, const void *message,
                                     UInt32 size, UInt64 *seqno, const UInt8 *key)
{
	IOLockLock(stateLock);
	const int slot = deferredAnswers.reserve(context, key, rgfxSubmitDeferredReply(type));
	IOLockUnlock(stateLock);
	if (slot < 0)
		return kIOReturnNoResources;
	UInt64 s = 0;
	// The slot's seqno is stamped before the device can see the create, so its answer finds it.
	IOReturn r = post(type, message, size, &s, deferredAnswers.seqnoOf(slot));
	if (r != kIOReturnSuccess) {
		IOLockLock(stateLock);
		deferredAnswers.cancel(slot);
		IOLockUnlock(stateLock);
	}
	if (seqno)
		*seqno = s;
	return r;
}

IOReturn ReimsGraphics::takeDeferred(UInt32 context, UInt64 waitFor, UInt32 timeoutMs, UInt8 *out,
                                     UInt32 capacity, UInt32 *length, UInt32 *count)
{
	uint64_t deadline = 0;
	if (rgfxWaitHasDeadline(timeoutMs))
		clock_interval_to_deadline(timeoutMs, kMillisecondScale, &deadline);
	const UInt32 interruptible =
	    rgfxWaitInterruptible(timeoutMs) ? THREAD_INTERRUPTIBLE : THREAD_UNINT;
	IOLockLock(stateLock);
	const bool any = waitFor == kRgfxTakeAnyAnswer;
	const RgfxWaitEnd end = rgfxAwait(
	    [this, context, waitFor, any] {
		    if (any)
			    return deferredAnswers.any(context) != DeferredAnswers::kWaiting;
		    return waitFor == 0 ||
		           deferredAnswers.state(context, waitFor) != DeferredAnswers::kWaiting;
	    },
	    [this] { return answers(); },
	    [this, deadline, interruptible] {
		    const wait_result_t r =
		        deadline
		            ? IOLockSleepDeadline(stateLock, &deferredAnswers, deadline, interruptible)
		            : IOLockSleep(stateLock, &deferredAnswers, interruptible);
		    return r == THREAD_TIMED_OUT     ? kRgfxSleepTimedOut
		           : r == THREAD_INTERRUPTED ? kRgfxSleepInterrupted
		                                     : kRgfxSleepWoken;
	    });
	const bool none = any && deferredAnswers.any(context) == DeferredAnswers::kAbsent;
	*length = *count = 0;
	if (!any)
		*length = deferredAnswers.take(context, out, capacity, count);
	IOLockUnlock(stateLock);
	const IOReturn r = rgfxWaitReturn(end);
	if (r == kIOReturnSuccess && none)
		return kIOReturnNotFound;
	// Once per end a boot (docs/conventions.md).
	static char unanswered;
	if (r != kIOReturnSuccess && rgfxFirstCalls(&unanswered, static_cast<UInt32>(r), 1))
		IOLog("ReimsGraphics: context %u: no answer to its deferred post (seqno %llu): %s\n",
		      context, waitFor,
		      r == kIOReturnTimeout   ? "its deadline passed"
		      : r == kIOReturnAborted ? "its thread was aborted"
		                              : "the device stopped");
	return r;
}

void ReimsGraphics::dropDeferred(UInt32 context)
{
	IOLockLock(stateLock);
	deferredAnswers.drop(context);
	IOLockWakeup(stateLock, &deferredAnswers, false);
	IOLockUnlock(stateLock);
}

void ReimsGraphics::forgetDeferred(UInt64 seqno)
{
	IOLockLock(stateLock);
	deferredAnswers.forget(seqno);
	IOLockWakeup(stateLock, &deferredAnswers, false);
	IOLockUnlock(stateLock);
}

bool ReimsGraphics::findSharedPipeline(const UInt8 *key, UInt64 seqno, UInt64 objId,
                                       RgfxPipelineReflection *out)
{
	if (!sharedPipelines)
		return false;
	IOLockLock(stateLock);
	const bool found = sharedPipelines->find(key, seqno, objId, out);
	IOLockUnlock(stateLock);
	return found;
}

void ReimsGraphics::learnSharedPipeline(const UInt8 *reply, UInt32 length)
{
	if (!sharedPipelines)
		return;
	IOLockLock(stateLock);
	sharedPipelines->learn(reply, length);
	IOLockUnlock(stateLock);
}

void ReimsGraphics::kickWorkLoop()
{
	if (isHead()) {
		device->kickWorkLoop();
		return;
	}
	// IOFramebuffer::stop unregisters its interrupts after stop's quiesce, and each unregistration
	// kicks: a kick then finds the gate shut and signals nothing.
	if (rgfxKickBegin(kickGate))
		kick->interruptOccurred(nullptr, nullptr, 0);
	rgfxKickEnd(kickGate);
}

// MARK: - The display's panel

static_assert(kRgfxMessageDeviceWillPowerOff == kIOMessageDeviceWillPowerOff,
              "RgfxDisplayPower.hpp's WillPowerOff is the kernel's");
static_assert(kRgfxMessageDeviceHasPoweredOn == kIOMessageDeviceHasPoweredOn,
              "RgfxDisplayPower.hpp's HasPoweredOn is the kernel's");

// Where the host took DISPLAY_POWER, the x86-64 framebuffer follows the display wrangler's power:
// its handler registers the framebuffer's general interest in the wrangler once it is published,
// or at once where it is already. An arm64 guest has none, and the arm64e framebuffer does not
// take DISPLAY_POWER (RgfxFeatures.hpp).
void ReimsGraphics::startDisplayPower()
{
#if defined(__x86_64__)
	if (!displayPowerTaken)
		return;
	OSDictionary *matching = serviceMatching("IODisplayWrangler");
	IONotifier *notifier = matching ? addMatchingNotification(gIOFirstPublishNotification, matching,
	                                                          wranglerPublished, this)
	                                : nullptr;
	OSSafeReleaseNULL(matching);
	if (!notifier) {
		IOLog("ReimsGraphics: no notification of the display wrangler: the display stays lit "
		      "through its sleep\n");
		return;
	}
	IOLockLock(stateLock);
	wranglerNotifier = notifier;
	IOLockUnlock(stateLock);
#endif
}

// Each notifier's remove waits for its handler where one runs: the publication's first, which
// may register the interest, then the interest's.
void ReimsGraphics::stopDisplayPower()
{
	IOLockLock(stateLock);
	IONotifier *notifier = wranglerNotifier;
	wranglerNotifier = nullptr;
	IOLockUnlock(stateLock);
	if (notifier)
		notifier->remove();
	IOLockLock(stateLock);
	IONotifier *interest = wranglerInterest;
	wranglerInterest = nullptr;
	IOLockUnlock(stateLock);
	if (interest)
		interest->remove();
}

bool ReimsGraphics::wranglerPublished(void *target, void *, IOService *wrangler, IONotifier *)
{
	ReimsGraphics *self = static_cast<ReimsGraphics *>(target);
	IOLockLock(self->stateLock);
	const bool registered = self->wranglerInterest != nullptr;
	IOLockUnlock(self->stateLock);
	if (registered)
		return true;
	IONotifier *interest =
	    wrangler->registerInterest(gIOGeneralInterest, wranglerMessage, self, nullptr);
	IOLockLock(self->stateLock);
	if (!self->wranglerInterest) {
		self->wranglerInterest = interest;
		interest = nullptr;
	}
	IOLockUnlock(self->stateLock);
	if (interest)
		interest->remove();
	IOLog("ReimsGraphics: the display's panel %s the display wrangler's power\n",
	      self->wranglerInterest ? "follows" : "cannot follow");
	return true;
}

// The wrangler's power messages: the panel each leaves (RgfxDisplayPower.hpp), which the work loop
// tells the host. Every message is answered at once: the framebuffer holds up no power change.
IOReturn ReimsGraphics::wranglerMessage(void *target, void *, UInt32 type, IOService *,
                                        void *argument, vm_size_t size)
{
	ReimsGraphics *self = static_cast<ReimsGraphics *>(target);
	const IOPowerStateChangeNotification *change =
	    argument && size >= sizeof(IOPowerStateChangeNotification)
	        ? static_cast<const IOPowerStateChangeNotification *>(argument)
	        : nullptr;
	const RgfxPanel panel =
	    rgfxPanelAfter(type, change != nullptr, change ? change->stateNumber : 0);
	if (panel == RgfxPanel::Unchanged)
		return kIOReturnSuccess;
	const bool lit = panel == RgfxPanel::On;
	if (self->wantPanel(lit))
		IOLog("ReimsGraphics: the display wrangler goes to power state %lu: the display's panel "
		      "%s\n",
		      change->stateNumber, lit ? "lights" : "goes dark");
	return kIOReturnSuccess;
}

// The wrangler's power is every display's: display 0's framebuffer sets each head's panel too.
bool ReimsGraphics::wantPanel(bool lit)
{
	IOSimpleLockLock(interruptLock);
	bool changed = panelWanted != lit;
	panelWanted = lit;
	for (UInt32 i = 1; i < RGFX_DISPLAYS_MAX; i++) {
		if (ReimsGraphics *head = heads[i]) {
			changed = changed || head->panelWanted != lit;
			head->panelWanted = lit;
		}
	}
	IOSimpleLockUnlock(interruptLock);
	if (changed)
		kickWorkLoop();
	return changed;
}

// MARK: - The work loop

RgfxVectorCounts gRgfxVectorCounts = {};

void ReimsGraphics::serviceAction(OSObject *owner, IOInterruptEventSource *sender, int)
{
	ReimsGraphics *self = static_cast<ReimsGraphics *>(owner);
	rgfxVectorCount(sender == self->kick ? gRgfxVectorCounts.kickPasses
	                                     : gRgfxVectorCounts.vectorPasses);
	self->service();
}

// At primary interrupt context, as each interrupt of the vector arrives, with interrupts disabled:
// the accelerator looks at its queues' completion rings and wakes their clients' completion
// threads itself. Then the reasons the work loop's pass is wanted (RgfxPassWanted.hpp), counted
// (RgfxVectorCounts.hpp): the pass runs only where one holds (true), so a queue's completion with
// nothing else owed wakes no work loop thread. Before the device is ready, every interrupt goes
// on to the pass, which then does nothing.
bool ReimsGraphics::filterAction(OSObject *owner, IOFilterInterruptEventSource *)
{
	ReimsGraphics *self = static_cast<ReimsGraphics *>(owner);
	rgfxVectorCount(gRgfxVectorCounts.interrupts);
	if (__atomic_load_n(&self->ready, __ATOMIC_ACQUIRE)) {
		if (self->queueFilterLock) {
			IOSimpleLockLock(self->queueFilterLock);
			if (self->queueFilter)
				self->queueFilter(self->queueFilterTarget);
			IOSimpleLockUnlock(self->queueFilterLock);
		}
		const volatile UInt8 *events = self->ring(RGFX_CONTROL_COMPLETE_OFFSET);
		const uint32_t wants = rgfxPassWants(
		    self->room, self->passWords, [events] { return load64(events + kRingProducer); },
		    [] { return rgfxSurfaceLocksWaiting(); });
		rgfxVectorCountWants(wants);
		if (!rgfxFilterAnswer(wants))
			return false;
	}
	rgfxVectorCount(gRgfxVectorCounts.filterPasses);
	return true;
}

// Drains the completion ring, then arms its interrupt and looks again, so an
// event published meanwhile is never left without one. Then sends what
// IOFramebuffer asked of vblank, and a display refresh a DISPLAY_CHANGED
// asked for, neither of which may wait for ring space here: the host may be
// waiting for this loop to free the completion ring.
void ReimsGraphics::service()
{
	if (!ready)
		return;
	// The records since the last pass's take, a waiter's take's among them (takeAction): the
	// pass follows them up.
	const UInt64 followed = __atomic_load_n(&passWords.passConsumed, __ATOMIC_RELAXED);
	takeCompletions();
	rgfxPassTook(passWords, consumed);
	bool did = consumed != followed;
	// The host has moved on: a post waiting for room on the control ring looks again.
	if (rgfxRingRoomPass(room)) {
		IOLockLock(stateLock);
		IOLockWakeup(stateLock, &room, false);
		IOLockUnlock(stateLock);
		did = true;
	}
	// The pass's mark, before any post of its own that may find no room (RgfxPassWanted.hpp).
	const UInt64 mark = rgfxPassMark(passWords, room);
	const UInt64 wakes = rgfxVectorRead(gRgfxVectorCounts.loopWakes) +
	                     rgfxVectorRead(gRgfxVectorCounts.lockWakes);

	// The queues' completions share the vector: the accelerator looks at its rings.
	IOSimpleLockLock(interruptLock);
	OSObject *queues = queueTarget;
	QueueInterruptHook queuesHook = queueHook;
	if (queues)
		queues->retain();
	IOSimpleLockUnlock(interruptLock);
	if (queues) {
		queuesHook(queues);
		queues->release();
	}

	// Each display's, display 0's first, then the refresh.
	ReimsGraphics *fbs[RGFX_DISPLAYS_MAX];
	const UInt32 n = copyDisplays(fbs);
	UInt32 last = 0;
	const UInt32 served = rgfxPassPosts(
	    kServiceNoRoom,
	    [this, &fbs, n] {
		    UInt32 tried = 0;
		    for (UInt32 i = 0; i < n; i++)
			    tried |= serviceDisplay(fbs[i]);
		    tried |= sendCursorImages();
		    if (refreshes.wanted()) {
			    UInt64 seqno = 0;
			    RgfxGetDisplays getDisplays = {};
			    tried |= kServiceDid;
			    if (tryPost(RGFX_CMD_GET_DISPLAYS, &getDisplays, sizeof(getDisplays), &seqno))
				    refreshes.posted(seqno);
			    else
				    tried |= kServiceNoRoom;
		    }
		    return tried;
	    },
	    [this] { askForRoom(); }, &last);
	releaseDisplays(fbs, n);
	// A post that found no room is tried again at the next pass: the next interrupt's filter
	// finds `retry` set, the host's SUBMIT_ROOM's among them, or, where one was counted since the
	// mark and may have read it clear, the work loop makes one more pass at once
	// (RgfxPassWanted.hpp).
	if ((last & kServiceNoRoom) && rgfxPassRetry(passWords, room, mark)) {
		rgfxVectorCount(gRgfxVectorCounts.retryKicks);
		kickWorkLoop();
	}
	if (!did && !served &&
	    rgfxVectorRead(gRgfxVectorCounts.loopWakes) + rgfxVectorRead(gRgfxVectorCounts.lockWakes) ==
	        wakes)
		rgfxVectorCount(gRgfxVectorCounts.emptyPasses);
	noteRingPosts();
}

// Ring 0's count line (RgfxRingPosts.hpp), on the work loop: at a pass a post came before, at most
// once a minute. The kinds are the wire's message types, SET_VBLANK's split into its starts and
// stops.
void ReimsGraphics::noteRingPosts()
{
	uint64_t nowNs = 0;
	absolutetime_to_nanoseconds(mach_absolute_time(), &nowNs);
	if (!rgfxRingPostsDue(gRingPosts, nowNs, static_cast<uint64_t>(kRingPostsLogMs) * 1000000ull))
		return;
	char line[640];
	rgfxRingPostsLine(gRingPosts, line, sizeof(line));
	IOLog("ReimsGraphics: ring 0 at %llu.%03llu s: %s\n", nowNs / 1000000000ull,
	      (nowNs / 1000000ull) % 1000, line);
}

UInt32 ReimsGraphics::serviceDisplay(ReimsGraphics *fb)
{
	IOSimpleLockLock(interruptLock);
	Interrupt late = {};
	if (fb->displayChange.armed(fb->connect.enabled && fb->connect.proc))
		late = fb->connect;
	const bool panel = fb->panelWanted;
	IOSimpleLockUnlock(interruptLock);
	bool glides = false;
	// A wheel's notches glide a step at each refresh of display 0 (pointerGlide), and no further
	// once its panel goes dark.
	if (fb == this) {
		if (!panel)
			endPointerGlide();
		glides = pointerGlides();
	}
	UInt32 served = 0;
	if (late.proc) {
		late.proc(late.target, late.ref);
		served |= kServiceDid;
	}
	served |= postVblank(fb, glides);
	if (rgfxPanelToSend(displayPowerTaken, panel, fb->panelTold)) {
		RgfxSetDisplayPower p = {};
		p.display = fb->displayId;
		p.on = panel ? 1u : 0u;
		served |= kServiceDid;
		if (tryPost(RGFX_CMD_SET_DISPLAY_POWER, &p, sizeof(p), nullptr))
			fb->panelTold = panel;
		else
			served |= kServiceNoRoom;
	}
	return served | postKept(fb);
}

// Display `fb`'s SET_VBLANK where it wants its VBLANKs, or, `glides`, the wheel does, and the host
// was last told otherwise: posted under keptLock, so the newest want is the last the host is told,
// whether the work loop posts it or a swap's present (wakeMobileVblanks). Never blocks.
UInt32 ReimsGraphics::postVblank(ReimsGraphics *fb, bool glides)
{
	UInt32 served = 0;
	IOSimpleLockLock(keptLock);
	IOSimpleLockLock(interruptLock);
	const bool want = glides || fb->vblankWanted || fb->pipes.anyVblank();
	IOSimpleLockUnlock(interruptLock);
	if (want != fb->vblankSent) {
		RgfxSetVblank v = {};
		v.display = fb->displayId;
		v.enabled = want ? 1u : 0u;
		served = kServiceDid;
		if (tryPost(RGFX_CMD_SET_VBLANK, &v, sizeof(v), nullptr))
			fb->vblankSent = want;
		else
			served |= kServiceNoRoom;
	}
	IOSimpleLockUnlock(keptLock);
	return served;
}

// What display `fb` keeps for want of room (RgfxKeptPosts.hpp), posted again.
UInt32 ReimsGraphics::postKept(ReimsGraphics *fb)
{
	const auto served = [](RgfxKeptAgain again) -> UInt32 {
		return again == RgfxKeptAgain::Nothing  ? 0
		       : again == RgfxKeptAgain::Posted ? kServiceDid
		                                        : kServiceDid | kServiceNoRoom;
	};
	UInt32 did = 0;
	IOSimpleLockLock(keptLock);
	did |= served(rgfxPostKept(fb->keptCursor, [fb](const RgfxMoveCursor &m) {
		return fb->tryPost(RGFX_CMD_MOVE_CURSOR, &m, sizeof(m), nullptr);
	}));
	did |= served(rgfxPostKept(fb->keptRate, [fb](const RgfxSetDisplayRate &m) {
		return fb->tryPost(RGFX_CMD_SET_DISPLAY_RATE, &m, sizeof(m), nullptr);
	}));
#if defined(__arm64e__)
	did |= served(rgfxPostKept(fb->keptScanout, [fb](const RgfxSetScanout &m) {
		return fb->tryPost(RGFX_CMD_SET_SCANOUT, &m, sizeof(m), nullptr);
	}));
	did |= served(rgfxPostKept(fb->keptPresent, [fb](const Present &p) {
		return fb->sendPresent(p, &fb->mobilePresentSeqno);
	}));
#endif
	IOSimpleLockUnlock(keptLock);
	return did;
}

// MOVE_CURSOR `m` of this display on the ring, or kept, the display's newest alone, for the work
// loop to post once there is room (RgfxKeptPosts.hpp): false where the device is stopped. Never
// blocks.
bool ReimsGraphics::postCursor(const RgfxMoveCursor &m)
{
	if (!device || !device->ready)
		return false;
	IOSimpleLockLock(device->keptLock);
	const bool posted = rgfxPostOrKeep(keptCursor, m, [this](const RgfxMoveCursor &c) {
		return tryPost(RGFX_CMD_MOVE_CURSOR, &c, sizeof(c), nullptr);
	});
	IOSimpleLockUnlock(device->keptLock);
	if (!posted)
		kickWorkLoop();
	return true;
}

bool ReimsGraphics::startCursorImage()
{
	if (!cursorBuffer)
		cursorBuffer = static_cast<UInt8 *>(IOMalloc(kCursorSlot));
	if (!cursorBuffer)
		return false;
	__atomic_store_n(&cursorRefused, false, __ATOMIC_RELAXED);
	ReimsGraphics *owner = isHead() ? device : this;
	IOLockLock(owner->cursorLock);
	owner->cursorImages[displayId] = cursorBuffer;
	IOLockUnlock(owner->cursorLock);
	return true;
}

void ReimsGraphics::stopCursorImage()
{
	ReimsGraphics *owner = isHead() ? device : this;
	if (!owner->cursorLock)
		return;
	IOLockLock(owner->cursorLock);
	owner->cursorSlot.drop(displayId);
	owner->cursorImages[displayId] = nullptr;
	IOLockUnlock(owner->cursorLock);
}

UInt8 *ReimsGraphics::beginCursorImage()
{
	if (!device || !device->ready)
		return nullptr;
	IOLockLock(device->cursorLock);
	UInt8 *pixels = device->cursorImages[displayId];
	if (!pixels)
		IOLockUnlock(device->cursorLock);
	return pixels;
}

void ReimsGraphics::endCursorImage(bool written, RgfxSetCursor c)
{
	UInt32 sent = 0;
	if (written) {
		c.display = displayId;
		c.offset = regionSize - kCursorSlot;
		device->cursorSlot.keep(displayId, c);
		sent = device->sendCursorImagesLocked();
	} else {
		// One that waited may have lost its pixels to this one's.
		device->cursorSlot.drop(displayId);
	}
	IOLockUnlock(device->cursorLock);
	// The pass asks for room and tries again.
	if (sent & kServiceNoRoom)
		kickWorkLoop();
}

UInt32 ReimsGraphics::sendCursorImages()
{
	IOLockLock(cursorLock);
	const UInt32 did = sendCursorImagesLocked();
	IOLockUnlock(cursorLock);
	return did;
}

UInt32 ReimsGraphics::sendCursorImagesLocked()
{
	if (!cursorSlot.waiting())
		return 0;
	const uint64_t now = mach_absolute_time();
	uint64_t patience = 0;
	nanoseconds_to_absolutetime(static_cast<uint64_t>(kAnswerTimeoutMs) * 1000000ull, &patience);
	const UInt64 late = cursorSlot.busy(now, patience) ? 0 : cursorSlot.taken;
	const RgfxCursorSent sent = rgfxCursorSend(
	    cursorSlot, now, patience,
	    [this](uint32_t d) {
		    memcpy(cursorPixels, cursorImages[d],
		           static_cast<size_t>(cursorSlot.kept[d].width) * cursorSlot.kept[d].height * 4);
	    },
	    [this](const RgfxSetCursor &c, uint64_t *seqno) {
		    return tryPost(RGFX_CMD_SET_CURSOR, &c, sizeof(c), nullptr,
		                   reinterpret_cast<UInt64 *>(seqno));
	    });
	static char unanswered;
	if (late && sent != RgfxCursorSent::Nothing && rgfxFirstCalls(&unanswered, 0, 1))
		IOLog("ReimsGraphics: command %u (seqno %llu): no answer\n", RGFX_CMD_SET_CURSOR, late);
	return sent == RgfxCursorSent::Nothing  ? 0
	       : sent == RgfxCursorSent::Posted ? kServiceDid
	                                        : kServiceDid | kServiceNoRoom;
}

void ReimsGraphics::cursorAnswered(UInt64 seqno, UInt32 status)
{
	IOLockLock(cursorLock);
	const UInt32 d = rgfxCursorAnswered(cursorSlot);
	IOLockUnlock(cursorLock);
	if (status == RGFX_STATUS_OK)
		return;
	static char refused;
	if (rgfxFirstCalls(&refused, status, 1))
		IOLog("ReimsGraphics: command %u (seqno %llu): status %u\n", RGFX_CMD_SET_CURSOR, seqno,
		      status);
	if (ReimsGraphics *fb = copyDisplay(d)) {
		__atomic_store_n(&fb->cursorRefused, true, __ATOMIC_RELEASE);
		fb->release();
	}
}

UInt32 ReimsGraphics::copyDisplays(ReimsGraphics **out)
{
	UInt32 n = 0;
	retain();
	out[n++] = this;
	IOSimpleLockLock(interruptLock);
	for (UInt32 i = 1; i < RGFX_DISPLAYS_MAX; i++) {
		if (ReimsGraphics *head = heads[i]) {
			head->retain();
			out[n++] = head;
		}
	}
	IOSimpleLockUnlock(interruptLock);
	return n;
}

void ReimsGraphics::releaseDisplays(ReimsGraphics **fbs, UInt32 n)
{
	for (UInt32 i = 0; i < n; i++)
		fbs[i]->release();
}

ReimsGraphics *ReimsGraphics::copyDisplay(UInt32 display)
{
	if (isHead())
		return device->copyDisplay(display);
	if (display == 0) {
		retain();
		return this;
	}
	if (display >= RGFX_DISPLAYS_MAX || !interruptLock)
		return nullptr;
	IOSimpleLockLock(interruptLock);
	ReimsGraphics *head = heads[display];
	if (head)
		head->retain();
	IOSimpleLockUnlock(interruptLock);
	return head;
}

// The completion ring drained, then its interrupt armed and the ring looked at again, so an event
// published meanwhile is never left without one; armed only where something changed since the
// last arm found it empty (RgfxCompletionArm.hpp): in the work loop's gate (service, takeAction).
void ReimsGraphics::takeCompletions()
{
	struct Ring {
		ReimsGraphics *self;
		volatile UInt8 *events;
		uint64_t producer() { return load64(events + kRingProducer); }
		void take(uint64_t end) { self->drainEvents(end); }
		void arm()
		{
			store32(events + kRingArmed, 1);
			fullFence();
		}
	} completions = {this, ring(RGFX_CONTROL_COMPLETE_OFFSET)};
	rgfxTakeAndArm(completions, consumed, armedAt);
}

// A waiter's take of the completion ring (lookForAnswer), in the work loop's gate as the work
// loop's own, `waiter` the LifecycleWaiter it looks for. The rest of service() follows the
// records it took: where it took one other than the waiter's own answer, it kicks the work loop
// (rgfxTakeKicks), since a record taken before the host's look at `armed` raises no interrupt.
IOReturn ReimsGraphics::takeAction(OSObject *owner, void *waiter, void *, void *, void *)
{
	ReimsGraphics *self = static_cast<ReimsGraphics *>(owner);
	if (!self->ready)
		return kIOReturnSuccess;
	const LifecycleWaiter *w = static_cast<const LifecycleWaiter *>(waiter);
	const bool answered = w && __atomic_load_n(&w->done, __ATOMIC_ACQUIRE);
	const UInt64 from = self->eventsTaken;
	self->takeCompletions();
	const bool own = w && !answered && __atomic_load_n(&w->done, __ATOMIC_ACQUIRE);
	if (rgfxTakeKicks(self->eventsTaken - from, own)) {
		rgfxVectorCount(gRgfxVectorCounts.takeKicks);
		self->kickWorkLoop();
	}
	return kIOReturnSuccess;
}

// Looks for `w`'s answer for at most `lookNs` (rgfxAnswerLookNs, RgfxAnswerLook.hpp), taking the
// completion ring in the work loop's gate where it holds a record the work loop has not taken,
// and the gate is free (lookGate's attemptAction): it never waits for it, as its holder may wait
// for a lock this thread's caller holds (the event hooks take the release table's lock and the
// pipe clients'), which only the sleep's deadline below bounds. A device that stops meanwhile ends
// the look: its caller then waits as before.
void ReimsGraphics::lookForAnswer(const LifecycleWaiter *w, UInt64 lookNs)
{
	IOCommandGate *gate = lookGate;
	if (!ready || !gate)
		return;
	gate->retain();
	volatile UInt8 *events = ring(RGFX_CONTROL_COMPLETE_OFFSET);
	uint64_t span = 0;
	nanoseconds_to_absolutetime(lookNs, &span);
	rgfxLookForAnswer(
	    mach_absolute_time() + span, [] { return mach_absolute_time(); },
	    [this, w] {
		    return !__atomic_load_n(&ready, __ATOMIC_RELAXED) ||
		           __atomic_load_n(&w->done, __ATOMIC_ACQUIRE);
	    },
	    [events] { return load64(events + kRingProducer) != load64(events + kRingConsumer); },
	    [gate, w] {
		    return gate->attemptAction(&ReimsGraphics::takeAction,
		                               const_cast<LifecycleWaiter *>(w)) == kIOReturnSuccess;
	    },
	    [] { rgfxAnswerLookPause(); });
	gate->release();
}

void ReimsGraphics::drainEvents(UInt64 end)
{
	volatile UInt8 *header = ring(RGFX_CONTROL_COMPLETE_OFFSET);
	volatile UInt8 *bytes = header + RGFX_RING_HEADER_SIZE;
	const UInt64 from = consumed;
	while (consumed != end) {
		static char outOfRange;
		if (end - consumed > kRingBytes) {
			if (rgfxFirstCalls(&outOfRange, 0, 1))
				IOLog("ReimsGraphics: the completion ring's producer is out of range; skipping to "
				      "it\n");
			consumed = end;
			break;
		}
		UInt32 offset = static_cast<UInt32>(consumed % kRingBytes);
		UInt32 tail = kRingBytes - offset;
		if (tail < kHeaderBytes) {
			// Too few bytes for a header: the producer padded to the end.
			consumed += tail;
			continue;
		}
		const volatile UInt8 *m = bytes + offset;
		UInt32 type = field32(m, 0);
		UInt32 size = field32(m, 4);
		UInt64 seqno = *reinterpret_cast<const volatile UInt64 *>(m + 8);
		if (type == RGFX_MSG_PAD) {
			consumed += tail;
			continue;
		}
		if (size < kHeaderBytes || size % kMsgAlign || size > tail || size > end - consumed) {
			static char malformed;
			if (rgfxFirstCalls(&malformed, type, 1))
				IOLog("ReimsGraphics: malformed event (type %u, size %u); skipping the ring's "
				      "contents\n",
				      type, size);
			consumed = end;
			break;
		}
		handleEvent(type, seqno, m + kHeaderBytes, size - kHeaderBytes);
		consumed += size;
		eventsTaken++;
	}
	if (consumed != from)
		store64(header + kRingConsumer, consumed);
}

void ReimsGraphics::handleEvent(UInt32 type, UInt64 seqno, const volatile UInt8 *payload, UInt32 size)
{
	switch (type) {
	case RGFX_EVT_COMPLETE: {
		if (answerLifecycle(type, seqno, payload, size))
			return;
		UInt32 status = size >= sizeof(uint32_t) ? field32(payload, 0) : kStatusUnreadable;
		// A cursor image's, which no thread waits for: the slot is free for the next, which this
		// pass sends (service).
		if (cursorSlot.answers(seqno)) {
			cursorAnswered(seqno, status);
			return;
		}
		// A block release's, which no thread waits for: the accelerator's.
		IOSimpleLockLock(interruptLock);
		OSObject *releases = releaseTarget;
		ReleaseAnswerHook releasesHook = releaseHook;
		if (releases)
			releases->retain();
		IOSimpleLockUnlock(interruptLock);
		if (releases) {
			const bool released = releasesHook(releases, seqno, status);
			releases->release();
			if (released)
				return;
		}
		answer(seqno, status);
		// Every pipe client of every display: the one whose transaction this answers takes it,
		// at the time of the refresh of its display the host answered in.
		const UInt64 nowNs = clockNs(mach_absolute_time());
		ReimsGraphics *fbs[RGFX_DISPLAYS_MAX];
		const UInt32 displays = copyDisplays(fbs);
		for (UInt32 d = 0; d < displays; d++) {
			ReimsGraphics *fb = fbs[d];
			UInt64 shown = clockAbsolute(fb->vblankClock.shownAt(nowNs, kVblanksRest));
			OSObject *clients[kMaxPipeClients];
			IOSimpleLockLock(interruptLock);
			UInt32 n = fb->pipes.all(clients);
			PipePresentHook hook = fb->pipePresentHook;
			for (UInt32 i = 0; i < n; i++)
				clients[i]->retain();
			IOSimpleLockUnlock(interruptLock);
			for (UInt32 i = 0; i < n; i++) {
				if (hook)
					hook(clients[i], seqno, status, shown);
				clients[i]->release();
			}
		}
		releaseDisplays(fbs, displays);
		// The display shows a surface from this answer: the boot screen under it, black, once.
		if (status == RGFX_STATUS_OK && !bootScreenCleared &&
		    seqno == __atomic_load_n(&bootScreenSeqno, __ATOMIC_ACQUIRE)) {
			__atomic_store_n(&bootScreenCleared, true, __ATOMIC_RELEASE);
			clearBootScreen();
		}
		return;
	}
	case RGFX_EVT_DISPLAYS: {
		answer(seqno, parseDisplays(payload, size));
		const UInt32 refreshed = refreshes.answered(seqno);
		if (!refreshed)
			return;
		// The refresh a DISPLAY_CHANGED asked for: now IOFramebuffer
		// senses the connection again, or once it has its connect interrupt
		// registered and on (RgfxDisplayModes.hpp, RgfxConnectChange), on
		// each display the refresh was for.
#if defined(__arm64e__)
		// On arm64 a list that changed the modes is republished, off this work loop, and the
		// processes told (republishMobileDisplay): display 0's, and each head's while it is in the
		// table, which its stop takes it out of before it waits for its call (stopHead).
		if (mobileChange.refreshed() && mobileChangeCall)
			thread_call_enter(mobileChangeCall);
		IOSimpleLockLock(interruptLock);
		for (UInt32 i = 1; i < RGFX_DISPLAYS_MAX; i++) {
			ReimsGraphics *head = heads[i];
			if (head && head->mobileChange.refreshed() && head->mobileChangeCall)
				thread_call_enter(head->mobileChangeCall);
		}
		IOSimpleLockUnlock(interruptLock);
#endif
		ReimsGraphics *fbs[RGFX_DISPLAYS_MAX];
		const UInt32 displays = copyDisplays(fbs);
		Interrupt fires[RGFX_DISPLAYS_MAX] = {};
		IOSimpleLockLock(interruptLock);
		for (UInt32 d = 0; d < displays; d++) {
			ReimsGraphics *fb = fbs[d];
			const UInt32 index = fb == this ? 0 : fb->displayId;
			if ((refreshed & (1u << index)) &&
			    fb->displayChange.changed(fb->connect.enabled && fb->connect.proc))
				fires[d] = fb->connect;
		}
		IOSimpleLockUnlock(interruptLock);
		for (UInt32 d = 0; d < displays; d++) {
			if (fires[d].enabled && fires[d].proc)
				fires[d].proc(fires[d].target, fires[d].ref);
		}
		releaseDisplays(fbs, displays);
		return;
	}
	case RGFX_EVT_DISPLAY_CHANGED:
		// A refresh for the display it names (rgfxEventDisplay).
		refreshes.changed(drivenIndex(rgfxEventDisplay(payload, size)));
		return;
	case RGFX_EVT_SUBMIT_ROOM:
		// The host took from the control ring after a post set its producer_waiting: the pass
		// that drains this wakes the posts waiting for room (service). Counted for the room line.
		__atomic_fetch_add(&roomRecords, 1, __ATOMIC_RELAXED);
		return;
	case RGFX_EVT_VBLANK: {
		// The refresh of the display it names (rgfxEventDisplay): its framebuffer's.
		ReimsGraphics *fb = copyDisplay(drivenIndex(rgfxEventDisplay(payload, size)));
		if (!fb)
			return;
		if (fb == this)
			pointerGlide();
		OSObject *clients[kMaxPipeClients];
		IOSimpleLockLock(interruptLock);
		const Interrupt fire = fb->vblank;
		UInt32 n = fb->pipes.wantingVblank(clients);
		PipeVblankHook hook = fb->pipeVblankHook;
		for (UInt32 i = 0; i < n; i++)
			clients[i]->retain();
		IOSimpleLockUnlock(interruptLock);
		// The event's count and the host's stamp are 8 and 16 bytes into its payload
		// (RgfxVblank); the refresh's time is the stamp in the guest's clock.
		UInt64 count = size >= 16 ? *reinterpret_cast<const volatile UInt64 *>(payload + 8) : 0;
		UInt64 now = clockNs(mach_absolute_time());
		const UInt64 stamp =
		    size >= 24 ? *reinterpret_cast<const volatile UInt64 *>(payload + 16) : 0;
		// The host's clock, read between two of ours (RgfxVblankClock::reading) where the reading
		// held no longer does (readingDue), as each register's read is an exit to the host: only
		// LO's read is timed.
		UInt64 after = now;
		if (fb->vblankClock.readingDue(stamp, now)) {
			UInt32 hi = readRegister(RGFX_REG_HOST_TIME_HI);
			UInt64 before = clockNs(mach_absolute_time());
			UInt32 lo = readRegister(RGFX_REG_HOST_TIME_LO);
			after = clockNs(mach_absolute_time());
			UInt32 hiAgain = readRegister(RGFX_REG_HOST_TIME_HI);
			fb->vblankClock.reading(before, RgfxVblankClock::hostTime(hi, lo, hiAgain), after);
		}
		// The bundle stamps its command buffers (GUEST_TIMES): the held reading's offset and
		// bound go in ring 0's header for the host: the offset, then the bound with release,
		// which the host reads first.
		int64_t offset = 0;
		uint64_t bound = 0;
		if (fb->vblankClock.offsetAt(after, &offset, &bound)) {
			volatile UInt8 *header = ring(RGFX_CONTROL_SUBMIT_OFFSET);
			store64(header + kRingGuestClockOffset, static_cast<UInt64>(offset));
			store32(header + kRingGuestClockBound, RgfxVblankClock::headerBound(bound));
		}
		UInt64 time = clockAbsolute(size >= 24 ? fb->vblankClock.vblank(count, stamp, now) : now);
		UInt64 next = clockAbsolute(size >= 24 ? fb->vblankClock.next()
		                                       : now + RgfxVblankClock::kDefaultPeriodNs);
		for (UInt32 i = 0; i < n; i++) {
			if (hook)
				hook(clients[i], count, time, next);
			clients[i]->release();
		}
		if (fire.enabled && fire.proc)
			fire.proc(fire.target, fire.ref);
		fb->release();
		return;
	}
	case RGFX_EVT_POINTER_MOTION:
		// The host's pointer drives the guest's own mouse (RgfxPointerDevice.hpp), in a game: no
		// glide goes on into it.
		endPointerGlide();
		pointerMotion(payload, size);
		return;
	case RGFX_EVT_SCROLL:
	case RGFX_EVT_SCROLL_STEP:
		// The host's scrolling scrolls the guest's own mouse (RgfxPointerMotion.hpp).
		pointerScroll(payload, size, type == RGFX_EVT_SCROLL_STEP);
		return;
#if defined(__x86_64__)
	case RGFX_EVT_POINTER_LOOK:
		// The host's pointer moved the tablet while the cursor hides: the kext looks where the
		// hidden cursor goes (RgfxHiddenCursor.hpp).
		pointerLook(payload, size);
		return;
#endif
	case RGFX_EVT_TOUCHES:
		// The fingers of a gesture on the host's touchpad are on the guest's trackpad
		// (RgfxTrackpad.hpp).
		pointerTouches(payload, size);
		return;
	case RGFX_EVT_BATTERY:
		// The host's battery, for the guest's menu bar (RgfxBattery.hpp).
		batteryTold(payload, size);
		return;
	case RGFX_EVT_VT_MESSAGE:
		// The host's side's message, for the guest's VideoToolbox (RgfxVtService.hpp).
		vtMessage(payload, size);
		return;
	case RGFX_EVT_VT_RING:
		// The host's side's messages in the VideoToolbox ring, through the count the event
		// carries, at the event's place among the others (RgfxVtRing.hpp).
		vtRing(payload, size);
		return;
	case RGFX_EVT_POINTER_OVER:
		// The host's pointer is over another display: the cursor goes there
		// (ReimsGraphicsPointer.cpp).
		pointerOver(payload, size);
		return;
	case RGFX_EVT_SURFACE_HOLD_LOWERED:
		// The host lowered a hold word a CPU lock waits on (RgfxSurfaceHold.hpp): its vector is
		// the wake, as this pass's end wakes the waiting locks (RgfxAccelerator::queueInterrupt).
		return;
	case RGFX_EVT_STOP_REQUEST:
		// The host asks the guest to shut down (RgfxStopRequest.hpp).
		stopRequested();
		return;
	case RGFX_EVT_RESUMED:
		// The VM was suspended and has come back: the guest's wall clock is set (RgfxResumed.hpp),
		// each display's clock learns the host's anew, no glide goes on, and no finger is on the
		// trackpad.
		resumed();
		endPointerGlide();
		if (RgfxTrackpadDevice *trackpad = __atomic_load_n(&trackpadDevice, __ATOMIC_ACQUIRE))
			trackpad->lift();
		return;
	default:
		// The creates' and queries' answers, a POOL_TAKE's POOL_BLOCK, a PRIVATE_TAKE's
		// PRIVATE_BLOCK, and a VT_MESSAGE's VT_STATUS (RgfxVtService.hpp): each for the
		// thread that waits for it (RgfxLifecycleAnswers.hpp).
		if (rgfxLifecycleAnswer(type))
			answerLifecycle(type, seqno, payload, size);
		return;
	}
}

namespace {
// The display whose RESUMED setClockResumed answers next, held until it has; the last of several.
ReimsGraphics *gResumedDisplay = nullptr;

// Has RgfxGate set the wall clock from the machine's clock, once (RgfxResumed.hpp), logs how long
// that took, as the read of the machine's clock may wait for it, and tells the host whether it was
// set through gResumedDisplay. On the kernel's thread-call thread, with no lock of the kext's held.
void setClockResumed(thread_call_param_t, thread_call_param_t)
{
	// Taken before the clock is set: a RESUMED that comes later enters the call again. None where a
	// run that was still going took the display of the RESUMED this one was entered for.
	ReimsGraphics *told = __atomic_exchange_n(&gResumedDisplay, nullptr, __ATOMIC_ACQ_REL);
	if (!told)
		return;
	OSDictionary *match = IOService::serviceMatching("RgfxGate");
	IOService *gate = match ? IOService::copyMatchingService(match) : nullptr;
	OSSafeReleaseNULL(match);
	const UInt64 from = mach_absolute_time();
	const IOReturn set = gate ? gate->callPlatformFunction(kRgfxResumedFunction, false, nullptr,
	                                                       nullptr, nullptr, nullptr)
	                          : kIOReturnNoDevice;
	const UInt64 took = clockNs(mach_absolute_time() - from) / 1000;
	OSSafeReleaseNULL(gate);
	if (set == kIOReturnSuccess)
		IOLog("ReimsGraphics: the VM was suspended and has come back: the clock was set from the "
		      "machine's in %llu us\n",
		      took);
	else
		IOLog("ReimsGraphics: the VM was suspended and has come back: the clock was not set (0x%x), "
		      "and is behind until the time service sets it\n",
		      set);
	told->tellClock(set == kIOReturnSuccess);
	told->release();
}

// setClockResumed's call, made at the first RESUMED and kept for the kext's life.
thread_call_t gResumedCall = nullptr;
} // namespace

// The host resumed the VM: the clock is set on a thread call, once for each event
// (RgfxResumed.hpp). In the work loop's gate, as every event is taken, and sometimes on the thread
// of a caller that waits for an answer and holds locks of its own (lookForAnswer), so nothing here
// waits for the machine's clock.
void ReimsGraphics::resumed()
{
	ReimsGraphics *fbs[RGFX_DISPLAYS_MAX];
	const UInt32 displays = copyDisplays(fbs);
	for (UInt32 i = 0; i < displays; i++)
		fbs[i]->vblankClock.resumed();
	releaseDisplays(fbs, displays);
	// The host's features may be another's (RgfxFeatureWordCopy).
	if (RgfxAccelerator *accelerator = copyAccelerator()) {
		accelerator->resumedOnHost();
		accelerator->release();
	}
	if (!gResumedCall)
		gResumedCall = thread_call_allocate(setClockResumed, nullptr);
	if (gResumedCall) {
		retain();
		if (ReimsGraphics *before = __atomic_exchange_n(&gResumedDisplay, this, __ATOMIC_ACQ_REL))
			before->release();
		thread_call_enter(gResumedCall);
	} else
		IOLog("ReimsGraphics: the VM was suspended and has come back: no thread call to set the "
		      "clock\n");
}

// Tells the host whether the guest's clock was `set` (GUEST_CLOCK).
void ReimsGraphics::tellClock(bool set)
{
	writeRegister(RGFX_REG_GUEST_CLOCK, rgfxGuestClockWord(set));
}

#if defined(__arm64e__)
// Has RgfxGate asked, once its service is there, whether it can set the clock at a RESUMED. The
// device's own start calls it after its last reset, as a reset has the host forget the word.
void ReimsGraphics::startClock()
{
	OSDictionary *matching = serviceMatching("RgfxGate");
	IONotifier *notifier = matching ? addMatchingNotification(gIOFirstPublishNotification, matching,
	                                                          gatePublished, this)
	                                : nullptr;
	OSSafeReleaseNULL(matching);
	if (!notifier) {
		IOLog("ReimsGraphics: no notification of RgfxGate: the host counts the time the VM stands "
		      "still\n");
		return;
	}
	IOLockLock(stateLock);
	gateNotifier = notifier;
	IOLockUnlock(stateLock);
}

// The remove waits for the handler where it runs.
void ReimsGraphics::stopClock()
{
	IOLockLock(stateLock);
	IONotifier *notifier = gateNotifier;
	gateNotifier = nullptr;
	IOLockUnlock(stateLock);
	if (notifier)
		notifier->remove();
}

// Tells the host that this guest sets its clock itself (RgfxResumed.hpp).
bool ReimsGraphics::gatePublished(void *target, void *, IOService *gate, IONotifier *)
{
	ReimsGraphics *self = static_cast<ReimsGraphics *>(target);
	const IOReturn can = gate->callPlatformFunction(kRgfxSetsClockFunction, false, nullptr, nullptr,
	                                                nullptr, nullptr);
	const bool says = rgfxSaysItSetsClock(can == kIOReturnSuccess,
	                                      self->readRegister(RGFX_REG_DRIVER_FEATURES_EXT));
	if (says)
		self->writeRegister(RGFX_REG_GUEST_CLOCK, RGFX_GUEST_CLOCK_SETS);
	IOLog("ReimsGraphics: the clock is %s after a stop of the VM (0x%x)\n",
	      says ? "set by this guest" : "the host's to keep", can);
	return true;
}
#endif

// The host asked the guest to shut down: the first request of a boot, where the kext took
// STOP_REQUEST, publishes an RgfxStopRequestService under this framebuffer, display 0's, whose
// rings the event came on; launchd then runs the job RgfxGate wrote, macOS's own
// /sbin/shutdown -h now (RgfxStopRequest.hpp). On the work loop's thread, as every event is taken; registerService
// matches on IOKit's own threads, so nothing here waits for launchd.
void ReimsGraphics::stopRequested()
{
	if (!rgfxStopRequestPublishes(stopRequestTaken ? RGFX_FEATURE_EXT_STOP_REQUEST : 0,
	                              stopRequestPublished))
		return;
	stopRequestPublished = true;
	RgfxStopRequestService *nub = OSTypeAlloc(RgfxStopRequestService);
	if (!nub || !nub->init() || !nub->attach(this)) {
		IOLog("ReimsGraphics: the host asked the guest to shut down: no %s could be made\n",
		      RGFX_STOP_REQUEST_CLASS);
		if (nub)
			nub->release();
		return;
	}
	nub->registerService();
	nub->release();
	IOLog("ReimsGraphics: the host asked the guest to shut down: %s published\n",
	      RGFX_STOP_REQUEST_CLASS);
}

// Display 0's, once its start is done: the guest's own mouse, where the host took
// POINTER_MOTION and none is up yet (a start after a reset keeps the one it has).
void ReimsGraphics::startPointerDevice()
{
	if (__atomic_load_n(&pointerDevice, __ATOMIC_ACQUIRE))
		return;
	if (!pointerMotionTaken) {
		IOLog("ReimsGraphics: the host offers no POINTER_MOTION, as one with no window: the guest "
		      "gets no mouse or scroller of ours\n");
		return;
	}
	RgfxPointerDevice *made = RgfxPointerDevice::withProvider(this, false);
	if (!made) {
		IOLog("ReimsGraphics: the guest's mouse for POINTER_MOTION did not start\n");
		return;
	}
	__atomic_store_n(&pointerDevice, made, __ATOMIC_RELEASE);
	IOLog("ReimsGraphics: the guest's mouse for POINTER_MOTION is up\n");
	// The host's scrolling goes to it from here, sideways included, until the next reset: a
	// wheel's notches to the mouse, whole or as glides, and on x86-64 a touchpad's distance to the
	// scroller where it is up, as the mouse's notches where it is not. An arm64 guest's tablet
	// takes the distance itself.
#if defined(__x86_64__)
	RgfxPointerDevice *scroller = RgfxPointerDevice::withProvider(this, true);
	if (!scroller)
		IOLog("ReimsGraphics: the guest's scroller did not start: the mouse takes its scrolling\n");
	__atomic_store_n(&scrollerDevice, scroller, __ATOMIC_RELEASE);
#endif
	// The trackpad is made once the host has a touchpad's fingers for it.
	__atomic_store_n(&trackpadCall, thread_call_allocate(makeTrackpad, this), __ATOMIC_RELEASE);
	nameScrollDevices(trackpadCall != nullptr);
#if defined(__x86_64__)
	// The kext reports where its hidden cursor goes when the host asks, where it can look
	// (RgfxHiddenCursor.hpp): the host counts a hide as a game's only once the hidden cursor has
	// followed the tablet. A host built before HIDDEN_PLACES answers UNKNOWN_COMMAND and asks
	// nothing.
	if (__atomic_load_n(&hiddenCall, __ATOMIC_ACQUIRE) && hiddenLock) {
		RgfxHiddenPlaces places = rgfxHiddenPlacesReported();
		if (post(RGFX_CMD_HIDDEN_PLACES, &places, sizeof(places), nullptr) != kIOReturnSuccess)
			IOLog("ReimsGraphics: HIDDEN_PLACES was not sent: each hide counts as a game's\n");
	}
#endif
}

// Names the guest's devices that scroll to the host, and its trackpad where it has one or can make it
// (SCROLL_DEVICES). An arm64 guest's mouse takes a wheel's notches alone, as its tablet scrolls
// smoothly itself; to a host built before RGFX_SCROLL_DEVICE_NOTCHES that names no wheel, so all the
// scrolling goes on to the tablet.
void ReimsGraphics::nameScrollDevices(bool trackpad)
{
	RgfxScrollDevices devices = {};
#if defined(__x86_64__)
	devices.devices = RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_GLIDE;
	if (__atomic_load_n(&scrollerDevice, __ATOMIC_ACQUIRE))
		devices.devices |= RGFX_SCROLL_DEVICE_PRECISE | RGFX_SCROLL_DEVICE_PHASES;
#else
	devices.devices = RGFX_SCROLL_DEVICE_NOTCHES;
#endif
	if (trackpad)
		devices.devices |= RGFX_SCROLL_DEVICE_TOUCHES;
	if (post(RGFX_CMD_SCROLL_DEVICES, &devices, sizeof(devices), nullptr) != kIOReturnSuccess)
		IOLog("ReimsGraphics: SCROLL_DEVICES was not sent: the tablet keeps the scrolling\n");
}

// The thread call that makes the trackpad, and comes again once macOS's driver has had its time to
// take it: where there is none by then, or it has none, the host scrolls the guest's other devices
// from there, as it did before.
void ReimsGraphics::makeTrackpad(thread_call_param_t framebuffer, thread_call_param_t)
{
	auto *me = static_cast<ReimsGraphics *>(framebuffer);
	RgfxTrackpadDevice *trackpad = __atomic_load_n(&me->trackpadDevice, __ATOMIC_ACQUIRE);
	if (!trackpad) {
		trackpad = RgfxTrackpadDevice::withProvider(me);
		__atomic_store_n(&me->trackpadDevice, trackpad, __ATOMIC_RELEASE);
		if (trackpad) {
			IOLog("ReimsGraphics: the guest's trackpad is up\n");
			uint64_t deadline = 0;
			clock_interval_to_deadline(30, kSecondScale, &deadline);
			if (thread_call_t call = __atomic_load_n(&me->trackpadCall, __ATOMIC_ACQUIRE))
				thread_call_enter_delayed(call, deadline);
			return;
		}
	}
	if (trackpad && trackpad->isTaken())
		return;
	IOLog("ReimsGraphics: %s: the guest's scroller takes the host's touchpad\n",
	      trackpad ? "macOS's driver did not take the guest's trackpad"
	               : "the guest's trackpad did not start");
	me->nameScrollDevices(false);
}

// Display 0's stop, once the work loop hands the device nothing more: the device stops and goes.
void ReimsGraphics::stopPointerDevice()
{
	// The call may enter itself once more: the second wait cancels that one.
	if (thread_call_t call = __atomic_exchange_n(&trackpadCall, nullptr, __ATOMIC_ACQ_REL)) {
		thread_call_cancel_wait(call);
		thread_call_cancel_wait(call);
		thread_call_free(call);
	}
	if (RgfxTrackpadDevice *trackpad =
	        __atomic_exchange_n(&trackpadDevice, nullptr, __ATOMIC_ACQ_REL)) {
		trackpad->end();
		trackpad->terminate();
		trackpad->release();
	}
	if (RgfxPointerDevice *scroller =
	        __atomic_exchange_n(&scrollerDevice, nullptr, __ATOMIC_ACQ_REL)) {
		scroller->dropEventService();
		scroller->terminate();
		scroller->release();
	}
	RgfxPointerDevice *mouse = __atomic_exchange_n(&pointerDevice, nullptr, __ATOMIC_ACQ_REL);
	if (!mouse)
		return;
	mouse->dropEventService();
	mouse->terminate();
	mouse->release();
}

// handleEvent's POINTER_MOTION, on the device's work loop: its reports to the guest's mouse.
void ReimsGraphics::pointerMotion(const volatile UInt8 *payload, UInt32 size)
{
	RgfxMotion motion = {};
	RgfxPointerDevice *mouse = __atomic_load_n(&pointerDevice, __ATOMIC_ACQUIRE);
	if (!mouse || !rgfxPointerMotionRead(payload, size, &motion)) {
		static char unread;
		if (rgfxFirstCalls(&unread, size, 1))
			IOLog("ReimsGraphics: a POINTER_MOTION of %u bytes moves nothing%s\n", size,
			      mouse ? "" : " (no mouse is up)");
		return;
	}
	mouse->post(motion);
}

// handleEvent's TOUCHES, on the device's work loop: the fingers on the trackpad now. The first has the
// trackpad made, which its own fingers are too early for.
void ReimsGraphics::pointerTouches(const volatile UInt8 *payload, UInt32 size)
{
	RgfxTouched touched = {};
	if (!rgfxTouchesRead(payload, size, &touched)) {
		static char unread;
		if (rgfxFirstCalls(&unread, size, 1))
			IOLog("ReimsGraphics: a TOUCHES of %u bytes touches nothing\n", size);
		return;
	}
	if (RgfxTrackpadDevice *trackpad = __atomic_load_n(&trackpadDevice, __ATOMIC_ACQUIRE)) {
		if (touched.count)
			endPointerGlide();
		trackpad->put(touched);
		return;
	}
	thread_call_t call = __atomic_load_n(&trackpadCall, __ATOMIC_ACQUIRE);
	if (call && !trackpadAsked) {
		trackpadAsked = true;
		thread_call_enter(call);
	}
}

// Display 0's start, before the driver is ready: the call that shows the host's battery, one run of
// it at a time, entered again by what the host says meanwhile.
void ReimsGraphics::startBattery()
{
	if (!batteryCall)
		batteryCall = thread_call_allocate_with_options(
		    showBattery, this, THREAD_CALL_PRIORITY_KERNEL, THREAD_CALL_OPTIONS_ONCE);
	if (!batteryCall)
		IOLog("ReimsGraphics: no thread call to show the host's battery\n");
}

// handleEvent's BATTERY, on the device's work loop, or on the thread of a caller that waits for an
// answer and holds locks of its own: macOS is told on the thread call.
void ReimsGraphics::batteryTold(const volatile UInt8 *payload, UInt32 size)
{
	RgfxBatteryWord word = 0;
	if (!rgfxBatteryRead(payload, size, &word)) {
		static char unread;
		if (rgfxFirstCalls(&unread, size, 1))
			IOLog("ReimsGraphics: a BATTERY of %u bytes says nothing\n", size);
		return;
	}
	__atomic_store_n(&batteryWord, word, __ATOMIC_RELEASE);
	if (batteryCall)
		thread_call_enter(batteryCall);
}

// The thread call: the power source says what the host said last. The first battery publishes it, and
// it says it some times more over the next minutes (kRgfxBatteryLooks).
void ReimsGraphics::showBattery(thread_call_param_t framebuffer, thread_call_param_t)
{
	auto *me = static_cast<ReimsGraphics *>(framebuffer);
	const RgfxBatteryWord word = __atomic_load_n(&me->batteryWord, __ATOMIC_ACQUIRE);
	if (me->batterySource) {
		me->batterySource->say(word);
		if (me->batteryLooks)
			me->batterySource->tellAgain();
	} else if (rgfxBatteryPublishes(word, false)) {
		me->batterySource = RgfxBatterySource::withProvider(me, word);
		me->batteryLooks = me->batterySource ? kRgfxBatteryLooks : 0;
		static char told;
		if (rgfxFirstCalls(&told, me->batterySource != nullptr, 1))
			IOLog("ReimsGraphics: the host's battery is %s\n",
			      me->batterySource ? "the guest's"
			                        : "not shown: its power source did not start");
	}
	if (me->batteryLooks == 0 || __atomic_load_n(&me->batteryStops, __ATOMIC_ACQUIRE))
		return;
	me->batteryLooks--;
	uint64_t deadline;
	clock_interval_to_deadline(kRgfxBatteryLookSeconds, kSecondScale, &deadline);
	thread_call_enter_delayed(me->batteryCall, deadline);
}

// Display 0's stop, once the work loop hands the device nothing more.
void ReimsGraphics::stopBattery()
{
	if (batteryCall) {
		// A run that had begun may have entered the next, which the second cancel ends: that one
		// enters none.
		__atomic_store_n(&batteryStops, true, __ATOMIC_RELEASE);
		thread_call_cancel_wait(batteryCall);
		thread_call_cancel_wait(batteryCall);
		thread_call_free(batteryCall);
		batteryCall = nullptr;
	}
	if (batterySource) {
		batterySource->end();
		batterySource->terminate();
		batterySource->release();
		batterySource = nullptr;
	}
}

// handleEvent's SCROLL and SCROLL_STEP (`step`), on the device's work loop: its notches to the
// guest's mouse, gliding or whole, and its distance to the scroller.
void ReimsGraphics::pointerScroll(const volatile UInt8 *payload, UInt32 size, bool step)
{
	RgfxScrolled scrolled = {};
	RgfxPointerDevice *mouse = __atomic_load_n(&pointerDevice, __ATOMIC_ACQUIRE);
	if (!mouse || !(step ? rgfxScrollStepRead(payload, size, &scrolled)
	                     : rgfxScrollRead(payload, size, &scrolled))) {
		static char unread;
		if (rgfxFirstCalls(&unread, size, 1))
			IOLog("ReimsGraphics: a SCROLL%s of %u bytes scrolls nothing%s\n",
			      step ? "_STEP" : "", size,
			      mouse ? "" : " (no mouse is up)");
		return;
	}
	RgfxPointerDevice *scroller = __atomic_load_n(&scrollerDevice, __ATOMIC_ACQUIRE);
	// A key or a button ends what glides, and a coast ends with it and with any scrolling. A
	// touchpad's scroll leaves a wheel's glide going: its gesture may start with a step the host
	// takes for a notch.
	if (scrolled.flags & RGFX_SCROLL_STEP_END)
		mouse->endGlide();
	if (scroller)
		scroller->endGlide();
	if ((scrolled.notchesUp || scrolled.notchesRight) &&
	    !((scrolled.flags & RGFX_SCROLL_STEP_GLIDE) && mouse->glide(scrolled)))
		mouse->scroll(scrolled);
	if (scroller &&
	    (scrolled.fineUp || scrolled.fineRight || scrolled.phase || scrolled.momentum))
		scroller->scrollFine(scrolled);
}

// Whether a wheel's notches still glide on the mouse or a gesture coasts on the scroller, and their
// step at a refresh, on the work loop.
bool ReimsGraphics::pointerGlides()
{
	RgfxPointerDevice *mouse = __atomic_load_n(&pointerDevice, __ATOMIC_ACQUIRE);
	RgfxPointerDevice *scroller = __atomic_load_n(&scrollerDevice, __ATOMIC_ACQUIRE);
	return (mouse && mouse->glides()) || (scroller && scroller->glides());
}

void ReimsGraphics::pointerGlide()
{
	if (RgfxPointerDevice *mouse = __atomic_load_n(&pointerDevice, __ATOMIC_ACQUIRE))
		mouse->stepGlide();
	if (RgfxPointerDevice *scroller = __atomic_load_n(&scrollerDevice, __ATOMIC_ACQUIRE))
		scroller->stepGlide();
}

// Drops what still glides or coasts, on the work loop.
void ReimsGraphics::endPointerGlide()
{
	if (RgfxPointerDevice *mouse = __atomic_load_n(&pointerDevice, __ATOMIC_ACQUIRE))
		mouse->endGlide();
	if (RgfxPointerDevice *scroller = __atomic_load_n(&scrollerDevice, __ATOMIC_ACQUIRE))
		scroller->endGlide();
}

// Hands a lifecycle message's answer to its waiting thread, or keeps a deferred create's for its
// process: false where neither waits for an answer of this type to `seqno`.
bool ReimsGraphics::answerLifecycle(UInt32 type, UInt64 seqno, const volatile UInt8 *payload,
                                    UInt32 size)
{
	if (seqno == 0)
		return false;
	bool found = false;
	IOLockLock(stateLock);
	for (UInt32 i = 0; i < kLifecycleWaiters && !found; i++) {
		LifecycleWaiter &w = lifecycleWaiters[i];
		if (w.replyType != type || w.done ||
		    __atomic_load_n(&w.seqno, __ATOMIC_ACQUIRE) != seqno)
			continue;
		found = true;
		RgfxMsgHeader h = {type, size + kHeaderBytes, seqno};
		UInt32 n = size + kHeaderBytes < kLifecycleReplyMax ? size + kHeaderBytes
		                                                    : kLifecycleReplyMax;
		memcpy(w.reply, &h, kHeaderBytes);
		for (UInt32 b = kHeaderBytes; b < n; b++)
			w.reply[b] = payload[b - kHeaderBytes];
		w.length = n;
		w.done = true;
		// Only the thread this answer is for: its own `done` event, one thread.
		IOLockWakeup(stateLock, &w.done, true);
	}
	// Else a deferred create's (postDeferred), kept for its process to take; its waiters, if any,
	// look again. The shared pipelines take the device's own answer (RgfxSharedPipelines::
	// answered): one posted for a kept answer whose pipeline the device did not make forgets the
	// kept answer, so the next equal create waits for its own, and a made pipeline's keyed answer
	// replaces the kept one.
	bool refused = false;
	UInt8 refusedKey[DeferredAnswers::kKeyBytes];
	if (!found && deferredAnswers.answer(RgfxMsgHeader{type, size + kHeaderBytes, seqno},
	                                     payload, size, &refused, refusedKey)) {
		found = true;
		if (sharedPipelines && type == RGFX_EVT_PIPELINE_REFLECTION) {
			UInt8 reply[SharedPipelines::kKeyedReplyBytes];
			RgfxMsgHeader h = {type, size + kHeaderBytes, seqno};
			UInt32 n = size + kHeaderBytes < sizeof(reply) ? size + kHeaderBytes : sizeof(reply);
			memcpy(reply, &h, kHeaderBytes);
			for (UInt32 b = kHeaderBytes; b < n; b++)
				reply[b] = payload[b - kHeaderBytes];
			sharedPipelines->answered(reply, n, refused ? refusedKey : nullptr);
		}
		IOLockWakeup(stateLock, &deferredAnswers, false);
	}
	IOLockUnlock(stateLock);
	return found;
}

// Hands a display-control answer (a COMPLETE or a DISPLAYS) to its command() thread, matched by
// seqno. A COMPLETE no command() waits for (a PRESENT_SURFACE's, which the pipe clients take
// instead) matches no waiter and is dropped.
void ReimsGraphics::answer(UInt64 seqno, UInt32 status)
{
	if (seqno == 0)
		return;
	IOLockLock(stateLock);
	for (UInt32 i = 0; i < kControlWaiters; i++) {
		ControlWaiter &w = controlWaiters[i];
		if (w.waiting && !w.done && __atomic_load_n(&w.seqno, __ATOMIC_ACQUIRE) == seqno) {
			w.status = status;
			w.done = true;
			// Only the thread this answer is for: its own `done` event, one thread.
			IOLockWakeup(stateLock, &w.done, true);
			break;
		}
	}
	IOLockUnlock(stateLock);
}

// Takes the displays' modes from a DISPLAYS answer (RgfxDisplayTable.hpp, rgfxListDisplays), and
// where the host took DISPLAY_SCALE each one's host screen's scale, the record after its own, into
// display 0's framebuffer and each head's (takeListing). Where the framebuffer took MULTI_DISPLAY,
// the start's first answer fixes how many displays the kext drives. Returns the answer's status.
UInt32 ReimsGraphics::parseDisplays(const volatile UInt8 *payload, UInt32 size)
{
	RgfxListedDisplay listed[RGFX_DISPLAYS_MAX];
	UInt32 count = 0, stored = 0;
	if (!rgfxListDisplays(payload, size, displayScaleTaken, listed, RGFX_DISPLAYS_MAX, &count,
	                      &stored))
		return kStatusUnreadable;
	ReimsGraphics *fbs[RGFX_DISPLAYS_MAX];
	const UInt32 n = copyDisplays(fbs);
	IOLockLock(stateLock);
	if (!displayCount)
		displayCount = rgfxDisplaysDriven(multiDisplayTaken, count);
	for (UInt32 i = 0; i < n; i++)
		fbs[i]->takeListing(listed, stored, payload);
	IOLockUnlock(stateLock);
	releaseDisplays(fbs, n);
	return 0;
}

// This framebuffer's display of those listed: display 0's is the first listed when it starts,
// and the display of that id after; a head's, its display's id. A list without it leaves the
// display disconnected with its modes. Modes its scanout room cannot hold are left out. A list
// that changes the modes or the scale makes the next server connection drop the mode
// configuration the last one left (newUserClient), and on arm64 the display published again,
// its density with it.
void ReimsGraphics::takeListing(const RgfxListedDisplay *listed, UInt32 n,
                                const volatile UInt8 *payload)
{
	const int at = haveDisplay || isHead() ? rgfxFindListed(listed, n, displayId) : (n ? 0 : -1);
	if (at < 0) {
		connected = false;
		return;
	}
	const RgfxListedDisplay &d = listed[at];
	Mode fresh[kMaxModes];
	UInt32 freshCount = 0, freshPreferred = kMaxModes;
	UInt64 limit = scanoutLimit();
	for (UInt32 j = 0; j < d.modeCount && freshCount < kMaxModes; j++) {
		UInt32 entry = d.modesAt + j * sizeof(RgfxModeEntry);
		Mode m = {0, field32(payload, entry), field32(payload, entry + 4),
		          field32(payload, entry + 8)};
		if (!m.width || !m.height || m.width > kMaxDimension || m.height > kMaxDimension ||
		    static_cast<UInt64>(strideFor(m.width)) * m.height > limit) {
			IOLog("ReimsGraphics: display %u: mode %ux%u left out: the region cannot hold it\n",
			      d.id, m.width, m.height);
			continue;
		}
		if (j == d.preferred)
			freshPreferred = freshCount;
		fresh[freshCount++] = m;
	}
	haveDisplay = true;
	displayId = d.id;
	connected = d.connected != 0;
#if defined(__x86_64__)
	roomWrites.listed(connected);
#endif
	const bool rescaled = d.scale != displayScale;
	displayScale = d.scale;
	const bool changed = modeSet.take(fresh, freshCount, freshPreferred) || rescaled;
	if (changed)
		modeConfig.listChanged();
#if defined(__arm64e__)
	mobileChange.listed(changed);
#endif
}

// MARK: - Modes and scanout

UInt32 ReimsGraphics::refreshMhzOf(const IODetailedTimingInformationV2 &t)
{
	UInt64 total = static_cast<UInt64>(t.horizontalActive + t.horizontalBlanking) *
	               (t.verticalActive + t.verticalBlanking);
	return rgfxTimingRefreshMhz(t.pixelClock, total);
}

ReimsGraphics::Mode ReimsGraphics::nativeMode(const Mode &m) const
{
	Mode native = m;
	for (UInt32 i = 0; i < modeSet.modeCount; i++) {
		if (modeSet.modes[i].id == modeSet.preferredId)
			native = modeSet.modes[i];
	}
	return native;
}

void ReimsGraphics::imageSize(const Mode &m, UInt16 *width, UInt16 *height) const
{
	// The preferred mode's size at the display's density; the EDID's is a reference display's.
	Mode native = nativeMode(m);
	*width = static_cast<UInt16>(rgfxDisplayMillimetres(native.width, displayScale));
	*height = static_cast<UInt16>(rgfxDisplayMillimetres(native.height, displayScale));
}

// A mode's information flags: valid, and safe where the guest may start on it by itself
// (RgfxDisplayModes::starts); the preferred mode is the default and the display's native one; and
// a mode RgfxMode::hiDpi takes on the display's host screen, `scale120ths`, is valid for HiDPI
// (kDisplayModeValidForHiResFlag). WindowServer then lists the mode at half its points each way as
// well, drawn at all its pixels, and starts on that one where the display's density says so
// (kRgfxDisplayConnectionFlags, RgfxDisplayIdentity.hpp). Measured on the x86-64 guest, macOS
// 26.7.2: a 1600x900 HiDPI mode, once chosen, kept to the next boot. A mode whose pixels do not
// halve exactly has no HiDPI one; the host offers this framebuffer even modes, since with a native
// 3841x2161 the guest never brought its display up, with the flag or without it (CoreGraphics
// listed no mode, and the framebuffer's mode was set again every 10 seconds). A mode the device no
// longer shows is answered never shown (rgfxListedModeFlags).
UInt32 ReimsGraphics::modeFlags(const Mode &m, bool preferred, bool starts, UInt32 scale120ths)
{
	UInt32 flags = kDisplayModeValidFlag;
	if (starts)
		flags |= kDisplayModeSafeFlag;
	if (preferred)
		flags |= kDisplayModeDefaultFlag | kDisplayModeNativeFlag;
	if (m.hiDpi(scale120ths))
		flags |= kDisplayModeValidForHiResFlag;
	return flags;
}

UInt32 ReimsGraphics::strideFor(UInt32 width)
{
	return (width * 4 + kStrideAlign - 1) & ~(kStrideAlign - 1);
}

// The scanout buffer's room: RGFX_SCANOUT_SPAN at the guest's allocations, before the
// accelerator's blocks (RgfxScanoutOwner.hpp), so no mode reaches a process's memory; with several
// displays, this framebuffer's display's share of it (RgfxDisplayTable.hpp, rgfxDisplayRoom).
RgfxRoom ReimsGraphics::scanoutRoom() const
{
	return rgfxDisplayRoom(regionSize, kCursorSlot, isHead() ? displayId : 0, drivenDisplays(),
	                       displayConnectTaken);
}

// The span of the scanout's room that IOFramebuffer is handed (getApertureRange, getVRAMRange), as a
// descriptor of its own, made for each ask, and never a sub-range of the region or of BAR 5: a
// sub-range's mappings are its parent's, on the parent's one VM object. IOFramebuffer maps the
// aperture into the kernel write-combined at every mode change, and the room into its owner's
// task the same way, while the kext and the processes map the region write-back. A mapping that
// asks for another cache mode than its VM object has changes the object's, and the kernel first
// waits there for every fault in flight on the object, holding IOKit's one lock over all memory
// descriptors. A fault on device memory takes that lock too, so a process that touched a block
// just mapped for it at the moment of a mode change never got its page, the mode change never
// ended, and everything that maps memory waited behind the two: the guest froze (a macOS 15.8.2
// guest, 95 s after its start; the kernel's threads read from its memory, the wait and the lock
// from the public xnu source). An object made for the ask has no process's fault on it.
IODeviceMemory *ReimsGraphics::roomMemory(UInt64 offset, UInt64 length) const
{
	const bool tail = offset >= RGFX_SCANOUTS_OFFSET;
	IODeviceMemory *of = tail ? scanouts : region;
	const UInt64 from = tail ? offset - RGFX_SCANOUTS_OFFSET : offset;
	if (!of || !length || from > of->getLength() || length > of->getLength() - from)
		return nullptr;
	return IODeviceMemory::withRange(of->getPhysicalSegment(from, nullptr, kIOMemoryMapperNone),
	                                 length);
}

IOMemoryMap *ReimsGraphics::mapRoom(UInt64 offset, UInt64 length) const
{
	const bool tail = offset >= RGFX_SCANOUTS_OFFSET;
	IODeviceMemory *of = tail ? scanouts : region;
	if (!of)
		return nullptr;
	return of->createMappingInTask(kernel_task, 0, kIOMapAnywhere | kIOMapCopybackCache,
	                               tail ? offset - RGFX_SCANOUTS_OFFSET : offset, length);
}

UInt64 ReimsGraphics::scanoutLimit() const
{
	return scanoutRoom().length;
}

// The boot screen, black: the logo and progress bar the firmware and the kernel's console drew
// into the scanout, which the display shows again whenever it shows the scanout (PRESENT_SURFACE
// 0, when the last display pipe client goes: WindowServer's quit at a shutdown, or its crash).
// Measured on a macOS 26.7.2 guest: a shutdown showed the boot frame of 13 s in, unchanged, until
// power off. Cleared on the work loop at the answer of the first present of a surface, while the
// display shows that surface, so the clear is never seen; once, as nothing draws the boot screen
// again. A clear that finds no mapping is not tried again.
void ReimsGraphics::clearBootScreen()
{
	if (!region)
		return;
	IOLockLock(stateLock);
	const UInt64 largest = largestScanout;
	// A mode that moves the picture blanks it as it ends (layBootPicture).
	const bool ours = bootPicture.goes();
#if defined(__arm64e__)
	// The host learns the mode's rows now that it reads none of them (holdScanout).
	if (bootScanoutHeld) {
		bootScanoutHeld = false;
		IOSimpleLockLock(device->keptLock);
		const bool posted = rgfxPostOrKeep(keptScanout, bootScanout, [this](const RgfxSetScanout &m) {
			return tryPost(RGFX_CMD_SET_SCANOUT, &m, sizeof(m), nullptr);
		});
		IOSimpleLockUnlock(device->keptLock);
		if (!posted)
			kickWorkLoop();
	}
#endif
	IOLockUnlock(stateLock);
	if (!ours)
		return;
	const UInt64 length = rgfxBootScreenSpan(bootConsole, largest, scanoutLimit());
	if (length == 0)
		return;
	IOMemoryMap *map = region->createMappingInTask(
	    kernel_task, 0, kIOMapAnywhere | kIOMapCopybackCache, RGFX_ALLOCATIONS_OFFSET, length);
	if (!map) {
		IOLog("ReimsGraphics: display %u: the boot screen was not cleared: no mapping of it\n",
		      displayId);
		return;
	}
	bzero(reinterpret_cast<void *>(map->getVirtualAddress()), static_cast<size_t>(length));
	map->release();
	IOLog("ReimsGraphics: display %u: the boot screen cleared (%llu bytes of the scanout)\n",
	      displayId, length);
}

// The picture out of the scanout, at the size it goes back in, and the scanout black after, so the
// display shows none of it in the rows of the mode `to` that is about to be set. A scanout that
// finds no mapping is left as it is.
void ReimsGraphics::liftBootPicture(const RgfxRows &to, BootPictureMove *move)
{
	*move = {};
	move->to = to;
	IOLockLock(stateLock);
	move->from = bootPicture.rows;
	const bool moves = bootPicture.moves(to);
	IOLockUnlock(stateLock);
	if (!moves)
		return;
	const UInt64 had = move->from.bytes(), has = to.bytes();
	move->map = mapRoom(scanoutRoom().offset, had > has ? had : has);
	if (!move->map) {
		IOLog("ReimsGraphics: display %u: the boot screen was not moved: no mapping of it\n",
		      displayId);
		IOLockLock(stateLock);
		bootPicture.moved(to, false);
		IOLockUnlock(stateLock);
		return;
	}
	UInt8 *scanout = reinterpret_cast<UInt8 *>(move->map->getVirtualAddress());
	const RgfxPictureFit fit = rgfxPictureFit(move->from, to);
	move->box = rgfxPictureBox(scanout, move->from, fit);
	if (move->box.bytes())
		move->kept = static_cast<UInt32 *>(IOMalloc(move->box.bytes()));
	if (move->kept)
		rgfxTakePicture(scanout, move->from, fit, move->box, move->kept);
	bzero(scanout, static_cast<size_t>(had));
}

// The picture lifted, back into the scanout, whose rows are the new mode's where the host `set` it.
// Where it did not, the scanout stays black.
void ReimsGraphics::layBootPicture(bool set, BootPictureMove *move)
{
	if (!move->map)
		return;
	UInt8 *scanout = reinterpret_cast<UInt8 *>(move->map->getVirtualAddress());
	const bool lays = set && move->kept;
	if (lays)
		rgfxPutPicture(scanout, move->to, move->box, move->kept);
	const RgfxRows &now = set ? move->to : move->from;
	IOLockLock(stateLock);
	const bool blank = bootPicture.moved(now, lays);
	IOLockUnlock(stateLock);
	if (blank)
		bzero(scanout, static_cast<size_t>(now.bytes()));
	IOLog("ReimsGraphics: display %u: the boot screen moved from %ux%u to %ux%u: %ux%u of it at "
	      "(%u, %u)%s\n",
	      displayId, move->from.width, move->from.height, now.width, now.height, move->box.width,
	      move->box.height, move->box.x, move->box.y, !lays || blank ? ", black" : "");
	if (move->kept)
		IOFree(move->kept, move->box.bytes());
	move->map->release();
	*move = {};
}

// The display's whole room, as the VRAM range gives it, through a write-back mapping: the mode
// the processes' windows and the locks map the scanout in, as the accelerator zeroes a block
// before a window maps it (RgfxBlockZero.hpp). Once per new owner, so its time is logged each
// time, the mapping's (made and taken down) apart from the stores'.
bool ReimsGraphics::zeroScanoutRoom()
{
	const RgfxRoom own = scanoutRoom();
	if (!region || !own.length)
		return true;
	const UInt64 made = mach_absolute_time();
	IOMemoryMap *map = mapRoom(own.offset, own.length);
	if (!map) {
		IOLog("ReimsGraphics: display %u: the scanout's room was not zeroed: no mapping of it\n",
		      displayId);
		return false;
	}
	const UInt64 mapped = mach_absolute_time();
	bzero(reinterpret_cast<void *>(map->getVirtualAddress()), static_cast<size_t>(own.length));
	const UInt64 stored = mach_absolute_time();
	map->release();
	const UInt64 mapNs = clockNs(mapped - made) + clockNs(mach_absolute_time() - stored);
	IOLog("ReimsGraphics: display %u: the scanout's room zeroed for its new owner: %llu KiB, "
	      "%llu us mapping, %llu us stores\n",
	      displayId, own.length >> 10, mapNs / 1000, clockNs(stored - mapped) / 1000);
	return true;
}

// Tells the host the rate of the mode set, `refreshMhz`. One the host never answered, the ring or
// the waiters full, is still owed: it is posted again, or kept for the work loop to post once there
// is room (postKept), as the display would refresh at the rate before until the next mode. The host
// keeps the last rate it takes, so one it did take and answered late is the same twice.
void ReimsGraphics::setDisplayRate(UInt32 refreshMhz)
{
	RgfxSetDisplayRate rate = {};
	rate.display = displayId;
	rate.refresh_mhz = refreshMhz;
	// One kept is of a mode before this one: it goes before this one is sent, never after.
	IOSimpleLockLock(device->keptLock);
	keptRate = {};
	IOSimpleLockUnlock(device->keptLock);
	const IOReturn r = command(RGFX_CMD_SET_DISPLAY_RATE, &rate, sizeof(rate));
	if (r == kIOReturnSuccess)
		return;
	// A device that stopped takes none, and a rate the host refused (kIOReturnError) it refuses
	// again.
	const bool owed = r != kIOReturnError && r != kIOReturnNotReady;
	IOLog("ReimsGraphics: display %u: the rate %u.%03u Hz not set (0x%x): %s\n", displayId,
	      refreshMhz / 1000, refreshMhz % 1000, r,
	      owed ? "it is sent again" : "its refreshes keep the rate before");
	if (!owed)
		return;
	IOSimpleLockLock(device->keptLock);
	const bool posted = rgfxPostOrKeep(keptRate, rate, [this](const RgfxSetDisplayRate &m) {
		return tryPost(RGFX_CMD_SET_DISPLAY_RATE, &m, sizeof(m), nullptr);
	});
	IOSimpleLockUnlock(device->keptLock);
	if (!posted)
		kickWorkLoop();
}

#if defined(__arm64e__)
// Whether the host is told the scanout `s` only once the display shows a surface: while it shows the
// boot screen, whose rows the kernel's console goes on drawing in (RgfxBootPicture::waits). Else the
// caller sends it, and none before it is sent any more.
bool ReimsGraphics::holdScanout(const RgfxSetScanout &s, const RgfxRows &rows)
{
	IOLockLock(stateLock);
	bootScanoutHeld = bootPicture.waits(rows);
	bootScanout = s;
	const bool held = bootScanoutHeld;
	IOSimpleLockLock(device->keptLock);
	keptScanout = {};
	IOSimpleLockUnlock(device->keptLock);
	IOLockUnlock(stateLock);
	if (held)
		IOLog("ReimsGraphics: display %u: the boot screen keeps its rows till a surface is shown\n",
		      displayId);
	return held;
}
#endif

IOReturn ReimsGraphics::setScanout(const Mode &mode)
{
	UInt32 stride = strideFor(mode.width);
	const RgfxRoom own = scanoutRoom();
	if (static_cast<UInt64>(stride) * mode.height > own.length)
		return kIOReturnNoSpace;
	RgfxSetScanout s = {};
	s.display = displayId;
	s.width = mode.width;
	s.height = mode.height;
	s.stride = stride;
	s.offset = own.offset;
	const RgfxRows rows = {mode.width, mode.height, stride};
#if defined(__arm64e__)
	const bool held = holdScanout(s, rows);
#else
	const bool held = false;
#endif
	if (!held) {
		BootPictureMove move;
		liftBootPicture(rows, &move);
		const IOReturn r = command(RGFX_CMD_SET_SCANOUT, &s, sizeof(s));
		layBootPicture(r == kIOReturnSuccess, &move);
		if (r != kIOReturnSuccess)
			return r;
	}
	// Where the host took DISPLAY_RATE, it lists each size again at its screen's other rates, and
	// runs the display's refreshes at the rate of the mode set; a host that did not lists one rate.
	if (displayRateTaken)
		setDisplayRate(mode.refreshMhz);
	const UInt64 span = static_cast<UInt64>(stride) * mode.height;
	IOLockLock(stateLock);
	modeSet.set(mode);
	if (span > largestScanout)
		largestScanout = span;
	IOLockUnlock(stateLock);
	IOLog("ReimsGraphics: display %u: scanout %ux%u at %u.%03u Hz, stride %u\n", displayId,
	      mode.width, mode.height, mode.refreshMhz / 1000, mode.refreshMhz % 1000, stride);
	return kIOReturnSuccess;
}

bool ReimsGraphics::currentScanout(UInt32 *width, UInt32 *height, UInt32 *bytesPerRow,
                                   UInt64 *offset)
{
	if (!stateLock)
		return false;
	IOLockLock(stateLock);
	bool have = modeSet.haveCurrent;
	Mode m = modeSet.current;
	IOLockUnlock(stateLock);
	if (!have)
		return false;
	*width = m.width;
	*height = m.height;
	*bytesPerRow = strideFor(m.width);
	*offset = scanoutRoom().offset;
	return true;
}

// MARK: - IOService

RgfxAccelerator *ReimsGraphics::copyAccelerator()
{
	if (!pci)
		return nullptr;
	RgfxAccelerator *accelerator = nullptr;
	if (OSIterator *clients = pci->getClientIterator()) {
		while (OSObject *o = clients->getNextObject()) {
			accelerator = OSDynamicCast(RgfxAccelerator, o);
			if (accelerator) {
				accelerator->retain();
				break;
			}
		}
		clients->release();
	}
	return accelerator;
}

#if defined(__x86_64__)
// IOFramebuffer makes the connection; a server connection's task is the scanout's owner from
// then on, in place of the one before it (RgfxScanoutOwner.hpp).
IOReturn ReimsGraphics::newUserClient(task_t owningTask, void *securityID, UInt32 type,
                                      IOUserClient **clientH)
{
	// WindowServer's first server connection settles whether the accelerator registers this
	// boot (RgfxAccelerator::settleBundle), before IOFramebuffer makes the connection and with no
	// lock of ours held.
	if (type == kIOFBServerConnectType) {
		if (RgfxAccelerator *accelerator = copyAccelerator()) {
			accelerator->settleBundle();
			accelerator->release();
		}
	}
	if (type != kIOFBServerConnectType || !stateLock) {
		return super::newUserClient(owningTask, securityID, type, clientH);
	}
	IOLockLock(stateLock);
	const IOUserClient *held = static_cast<const IOUserClient *>(scanoutOwner.client);
	bool clear = false;
	bool marked = scanoutOwner.beginOpen(owningTask, held && !held->isInactive(), &clear);
	bool stale = modeConfig.serverOpens();
	const bool zero = roomWrites.zeroes(clear, displayConnectTaken);
	IOLockUnlock(stateLock);
	if (clear) {
		// A task that is not the scanout's last owner: the room holds what that owner left, which
		// goes before this task owns it (RgfxScanoutOwner.hpp). A room the kernel will not map
		// for the zeros fails the open, as a block's does its grant. A room whose display was not
		// plugged in since its last zeros holds no owner's bytes, and is left unwritten, so the
		// host commits none of its pages (RgfxRoomWrites).
		const bool zeroed = zero ? zeroScanoutRoom() : true;
		if (!zero)
			IOLog("ReimsGraphics: display %u: the scanout's room kept for its new owner: not "
			      "plugged in since its last zeros\n",
			      displayId);
		const void *oldTask = nullptr, *oldClient = nullptr;
		IOLockLock(stateLock);
		if (zeroed)
			roomWrites.ownerMoved(connected);
		else
			scanoutOwner.endOpen(owningTask, nullptr, marked, &oldTask, &oldClient);
		IOLockUnlock(stateLock);
		if (!zeroed)
			return kIOReturnNoMemory;
	}
	if (stale && getProperty(kIOFBConfigKey)) {
		// Made from a list the device has changed since (RgfxDisplayModes.hpp).
		removeProperty(kIOFBConfigKey);
		IOLog("ReimsGraphics: the display's modes changed since the last server connection: "
		      "its mode configuration is dropped\n");
	}
	IOReturn r = super::newUserClient(owningTask, securityID, type, clientH);
	IOUserClient *made = r == kIOReturnSuccess && clientH ? *clientH : nullptr;
	if (made) {
		task_reference(owningTask);
		made->retain();
	}
	const void *oldTask = nullptr, *oldClient = nullptr;
	IOLockLock(stateLock);
	scanoutOwner.endOpen(owningTask, made, marked, &oldTask, &oldClient);
	IOLockUnlock(stateLock);
	if (oldTask)
		task_deallocate(static_cast<task_t>(const_cast<void *>(oldTask)));
	if (oldClient)
		static_cast<const IOUserClient *>(oldClient)->release();
	RgfxCaller caller;
	if (made)
		IOLog("ReimsGraphics: the scanout's owner is %s[%d], which holds the server connection\n",
		      caller.name, caller.pid);
	else
		IOLog("ReimsGraphics: %s[%d]'s server connection was not made (0x%x): the scanout's "
		      "owner stays\n",
		      caller.name, caller.pid, r);
	return r;
}
#endif

// IOAcceleratorFamily2's IOAccelMemoryMap::getAssignedGPUVirtualAddressLength() const,
// referenced weakly and never called (assignedLengthExported). Graft binds it (src/graft.json),
// to gOSKextUnresolved where the release lacks it, so OSKextSymbolIsResolved tells; a weak import
// that OpenCore's linker binds could not be told from one present (docs/lessons.md).
// An arm64 kernel collection has no IOAcceleratorFamily2, so the arm64e kext references nothing
// of it and reads the function as absent.
#if defined(__x86_64__)
extern "C" void rgfxAssignedGPUVirtualAddressLength()
    __asm("__ZNK16IOAccelMemoryMap34getAssignedGPUVirtualAddressLengthEv") __attribute__((weak_import));
#endif

bool ReimsGraphics::start(IOService *provider)
{
	// A head (startHeads) starts on display 0's device.
	if (isHead())
		return startHead(provider);
	device = this;
	pci = OSDynamicCast(IOPCIDevice, provider);
	if (!pci)
		return false;
	// Before IOFramebuffer's start can move the console onto this framebuffer.
	publishBootConsole();
	submitLock = IOSimpleLockAlloc();
	interruptLock = IOSimpleLockAlloc();
	queueFilterLock = IOSimpleLockAlloc();
	keptLock = IOSimpleLockAlloc();
	stateLock = IOLockAlloc();
	presentsLock = IOLockAlloc();
	cursorLock = IOLockAlloc();
	if (!submitLock || !interruptLock || !queueFilterLock || !keptLock || !stateLock ||
	    !presentsLock || !cursorLock)
		return false;
	cursorSlot.reset();
	bzero(cursorImages, sizeof(cursorImages));
	if (!startCursorImage())
		return false;
#if defined(__x86_64__)
	if (!hiddenLock)
		hiddenLock = IOSimpleLockAlloc();
	if (!hiddenLock)
		return false;
#endif
	// The answers kept by pipeline key, empty at each start. Without the table, none is kept and
	// every create waits.
	if (!sharedPipelines)
		sharedPipelines = static_cast<SharedPipelines *>(IOMalloc(sizeof(SharedPipelines)));
	if (sharedPipelines)
		sharedPipelines->clear();
	started = false;
	nextSeqno = 1;
	largestScanout = 0;
	bootScreenSeqno = 0;
	bootScreenCleared = false;
	bootPicture = {};
	modeSet.reset();
	taken = false;
	displayColorTaken = false;
	displayScaleTaken = false;
	displayRateTaken = false;
	stopRequestTaken = false;
	stopRequestPublished = false;
	displayScale = 0;
	displayPowerTaken = false;
	multiDisplayTaken = false;
	pointerMotionTaken = false;
#if defined(__arm64e__)
	cursorColorTaken = false;
#endif
	vtMessagesTaken = false;
	vtService = nullptr;
	vtConsumed = 0;
	displayBoundsTaken = false;
	boundsTold = {};
	keptCursor = {};
	keptRate = {};
	slowAnswers = {};
	displayCount = 0;
	refreshes = {};
	wranglerNotifier = nullptr;
#if defined(__arm64e__)
	gateNotifier = nullptr;
#endif
	wranglerInterest = nullptr;
	// The device is lit from its reset (design.md, "The display's sleep").
	panelWanted = true;
	panelTold = true;
	roomStats = {};
	roomRecords = 0;
#if defined(__x86_64__)
	assignedLength = &rgfxAssignedGPUVirtualAddressLength != nullptr &&
	                 OSKextSymbolIsResolved(rgfxAssignedGPUVirtualAddressLength);
#else
	assignedLength = false;
#endif

	pci->setMemoryEnable(true);
	// setBusMasterEnable, which the SDK deprecates in favour of setBusLeadEnable: it is virtual, so
	// the call goes through IOPCIDevice's vtable, whose slot for it holds the same member on macOS 11
	// to 26, and the kext imports nothing for it. setBusLeadEnable is a plain member the kernel links
	// by name, and macOS 11's IOPCIFamily does not export it.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	pci->setBusMasterEnable(true);
#pragma clang diagnostic pop

	int msixIndex = -1;
	IOReturn r = kIOReturnSuccess;
	UInt32 count = 0;
	RgfxGetDisplays getDisplays = {};

	if (!rgfxMapRegisters(pci, "ReimsGraphics", &registerMap, &registers, &mailbox))
		goto fail;
#if defined(__x86_64__)
	// Before the region's first mapping: the guest PAT's entry 2 to write-back on every CPU, so
	// that the region's write-back asks are write-back on AMD and Windows hosts, and again at each
	// wake (RgfxPat.hpp).
	rgfxPatWriteBackEverywhere("start");
	rgfxPatWatchWakes();
#endif

	if (!rgfxFindRegion(pci, "ReimsGraphics", registers, mailbox,
	                    RGFX_ALLOCATIONS_OFFSET + kCursorSlot, &region, &regionSize))
		goto fail;
	ringMap = region->createMappingInTask(kernel_task, 0, kIOMapAnywhere | kIOMapCopybackCache, 0,
	                                      RGFX_ALLOCATIONS_OFFSET);
	cursorMap = region->createMappingInTask(kernel_task, 0, kIOMapAnywhere | kIOMapCopybackCache,
	                                        regionSize - kCursorSlot, kCursorSlot);
	if (!ringMap || !cursorMap) {
		IOLog("ReimsGraphics: BAR2 not mapped\n");
		goto fail;
	}
	rings = reinterpret_cast<volatile UInt8 *>(ringMap->getVirtualAddress());
	cursorPixels = reinterpret_cast<UInt8 *>(cursorMap->getVirtualAddress());
	// Ring 0's submit data, write-combined where the region's write-combined mappings are
	// ordinary memory (RgfxControlRing.hpp), from a descriptor of its own: a mapping's cache mode
	// is set on its descriptor's one VM object (RgfxAccelerator::copyWriteCombinedRegion). Without
	// it, the data goes through `rings` as before.
	if (kRgfxControlWriteCombines) {
		IODeviceMemory *span = IODeviceMemory::withRange(
		    region->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone) + kRgfxControlWcFrom,
		    kRgfxControlWcTo - kRgfxControlWcFrom);
		if (span) {
			controlDataMap = span->createMappingInTask(
			    kernel_task, 0, kIOMapAnywhere | kIOMapWriteCombineCache, 0,
			    kRgfxControlWcTo - kRgfxControlWcFrom);
			span->release();
		}
		if (controlDataMap)
			controlData = reinterpret_cast<volatile UInt8 *>(controlDataMap->getVirtualAddress());
	}

	// MSI-X vector 0 is the device's first message-signalled interrupt.
	for (int i = 0;; i++) {
		int type = 0;
		if (pci->getInterruptType(i, &type) != kIOReturnSuccess)
			break;
		if (type & (kIOInterruptTypePCIMessaged | kIOInterruptTypePCIMessagedX)) {
			msixIndex = i;
			break;
		}
	}
	if (msixIndex < 0) {
		IOLog("ReimsGraphics: no MSI-X interrupt\n");
		goto fail;
	}
	// Its filter wakes the queues' completion waiters as an interrupt arrives (filterAction), and
	// lets each through to the work loop.
	workLoop = IOWorkLoop::workLoop();
	if (workLoop) {
		msix = IOFilterInterruptEventSource::filterInterruptEventSource(this, serviceAction,
		                                                                filterAction, pci, msixIndex);
		kick = IOInterruptEventSource::interruptEventSource(this, serviceAction);
	}
	if (!msix || !kick || workLoop->addEventSource(msix) != kIOReturnSuccess ||
	    workLoop->addEventSource(kick) != kIOReturnSuccess) {
		IOLog("ReimsGraphics: no work loop\n");
		goto fail;
	}
	rgfxKickOpen(kickGate);
	// The gate a waiter takes the completion ring in (lookForAnswer): without it, waiters sleep
	// for their answers alone.
	lookGate = IOCommandGate::commandGate(this);
	if (lookGate && workLoop->addEventSource(lookGate) != kIOReturnSuccess)
		OSSafeReleaseNULL(lookGate);
	if (!lookGate)
		IOLog("ReimsGraphics: no gate for waiters to look for their answers in: they sleep for "
		      "them\n");

	// The device from scratch: reset, then the features the kext takes of the host's offer
	// (RgfxFeatures.hpp), then take the rings' counters as they stand and say the driver is
	// ready. Every refusal above leaves the device untouched; from here on it is ours, and it is
	// reset again when the kext lets it go.
	taken = true;
	writeRegister(RGFX_REG_STATUS, RGFX_STATUS_RESET);
	{
		uint64_t offered = (static_cast<uint64_t>(readRegister(RGFX_REG_FEATURES_HI)) << 32) |
		                   readRegister(RGFX_REG_FEATURES_LO);
		// PAGES_16K first, where the kext takes it: a host whose page is 16 KiB shows the
		// features over guest RAM only from that take on (RgfxFeatures.hpp).
		if (const uint64_t first = rgfxDriverFeaturesFirst(offered)) {
			writeRegister(RGFX_REG_DRIVER_FEATURES_HI, static_cast<UInt32>(first >> 32));
			offered = (static_cast<uint64_t>(readRegister(RGFX_REG_FEATURES_HI)) << 32) |
			          readRegister(RGFX_REG_FEATURES_LO);
		}
#if defined(__arm64e__)
		// MULTI_DISPLAY only where the firmware placed display 1's node as well as display 0's
		// (RgfxFeatures.hpp): a process expects a service for each node it counts.
		mobileNodes = countMobileNodes();
		IOLog("ReimsGraphics: the firmware placed display nodes for %u displays\n", mobileNodes);
		const uint64_t wanted = rgfxDriverFeatures(offered, mobileNodes);
#else
		const uint64_t wanted = rgfxDriverFeatures(offered);
#endif
		writeRegister(RGFX_REG_DRIVER_FEATURES_LO, static_cast<UInt32>(wanted));
		writeRegister(RGFX_REG_DRIVER_FEATURES_HI, static_cast<UInt32>(wanted >> 32));
		const uint64_t took =
		    (static_cast<uint64_t>(readRegister(RGFX_REG_DRIVER_FEATURES_HI)) << 32) |
		    readRegister(RGFX_REG_DRIVER_FEATURES_LO);
		IOLog("ReimsGraphics: features offered 0x%llx, taken 0x%llx of 0x%llx\n", offered, took,
		      wanted);
		// The same three words on the registry, where the guest's tools read them at any time:
		// the kernel's message buffer has let go of the line by the time a login runs.
		setProperty("RgfxFeaturesOffered", offered, 64);
		setProperty("RgfxFeaturesWanted", wanted, 64);
		setProperty("RgfxFeaturesTaken", took, 64);
		displayColorTaken = (took & RGFX_FEATURE_DISPLAY_COLOR) != 0;
		displayScaleTaken = (took & RGFX_FEATURE_DISPLAY_SCALE) != 0;
		displayPowerTaken = (took & RGFX_FEATURE_DISPLAY_POWER) != 0;
		multiDisplayTaken = (took & RGFX_FEATURE_MULTI_DISPLAY) != 0;
		pointerMotionTaken = (took & RGFX_FEATURE_POINTER_MOTION) != 0;
		vtMessagesTaken = (took & RGFX_FEATURE_VT_MESSAGES) != 0;
#if defined(__arm64e__)
		cursorColorTaken = (took & RGFX_FEATURE_CURSOR_COLOR) != 0;
#endif
		constexpr uint64_t kCarriesPast = RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER |
		                                  RGFX_FEATURE_DISPLAY_BOUNDS;
		displayBoundsTaken = (took & kCarriesPast) == kCarriesPast;
		// Of feature bits 64 to 95, those taken (RgfxSurfaceHold.hpp): SURFACE_HOLD,
		// DISPLAY_RATE, and DISPLAY_CONNECT where BAR 5 maps the scanouts' whole span. Nothing
		// touches BAR 5 before the take: the host maps its memory only from then. A host older
		// than DRIVER_FEATURES_EXT reads 0 at both offsets and ignores the write.
		UInt64 scanoutsBar = 0;
#if defined(__x86_64__)
		scanouts = pci->getDeviceMemoryWithRegister(kIOPCIConfigBaseAddress5);
		if (scanouts) {
			scanouts->retain();
			scanoutsBar = scanouts->getLength();
		}
#endif
		const UInt32 offeredExt = readRegister(RGFX_REG_FEATURES_EXT);
		writeRegister(RGFX_REG_DRIVER_FEATURES_EXT, rgfxDriverFeaturesExt(offeredExt, scanoutsBar));
		const UInt32 tookExt = readRegister(RGFX_REG_DRIVER_FEATURES_EXT);
		displayRateTaken = (tookExt & RGFX_FEATURE_EXT_DISPLAY_RATE) != 0;
		displayConnectTaken = (tookExt & RGFX_FEATURE_EXT_DISPLAY_CONNECT) != 0;
		if (!displayConnectTaken)
			OSSafeReleaseNULL(scanouts);
		stopRequestTaken = (tookExt & RGFX_FEATURE_EXT_STOP_REQUEST) != 0;
		IOLog("ReimsGraphics: features 64 to 95 offered 0x%x, taken 0x%x\n", offeredExt, tookExt);
		setProperty("RgfxFeaturesExtOffered", offeredExt, 32);
		setProperty("RgfxFeaturesExtTaken", tookExt, 32);
	}
	produced = load64(ring(RGFX_CONTROL_SUBMIT_OFFSET) + kRingProducer);
	consumed = load64(ring(RGFX_CONTROL_COMPLETE_OFFSET) + kRingConsumer);
	passWords = {consumed, 0};
	// The VideoToolbox ring lies in the rings' mapping, before the guest's allocations.
	static_assert(RGFX_VT_RING_OFFSET + RGFX_RING_HEADER_SIZE + RGFX_VT_RING_DATA_SIZE <=
	                  RGFX_ALLOCATIONS_OFFSET,
	              "the VideoToolbox ring lies in the rings' mapping");
	vtConsumed = load64(ring(RGFX_VT_RING_OFFSET) + kRingConsumer);
	armedAt = kRgfxNotArmed;
	startBattery();
	writeRegister(RGFX_REG_STATUS, RGFX_STATUS_DRIVER_READY);
	ready = true;
	msix->enable();
	kick->enable();
	kickWorkLoop();

	r = command(RGFX_CMD_GET_DISPLAYS, &getDisplays, sizeof(getDisplays));
	IOLockLock(stateLock);
	count = haveDisplay ? modeSet.modeCount : 0;
	IOLockUnlock(stateLock);
	if (r != kIOReturnSuccess || !count) {
		IOLog("ReimsGraphics: the device lists no usable display\n");
		goto fail;
	}
	IOLog("ReimsGraphics: display %u, %u modes, region 0x%llx bytes\n", displayId, count, regionSize);
	if (displayCount > 1) {
		const RgfxRoom own = scanoutRoom();
		IOLog("ReimsGraphics: %u displays, each a framebuffer of its own; display 0's scanout room "
		      "0x%llx bytes at 0x%llx\n",
		      displayCount, own.length, own.offset);
		// The display count the accelerator states (DisplayPortCount), before it can register.
		if (RgfxAccelerator *accelerator = copyAccelerator()) {
			accelerator->setProperty("DisplayPortCount", static_cast<unsigned long long>(displayCount),
			                         64);
			accelerator->release();
		}
	}

	publishFramebuffer();
#if defined(__arm64e__)
	if (!startMobile())
		goto fail;
#endif
	if (!startPointer())
		goto fail;

	startDisplayPower();
#if defined(__arm64e__)
	startClock();
	// Where the heads start too, the class's start holds this display's registration, and each
	// head's start its own, until the heads have started or the hold is due, and the release
	// registers them on a thread call that keeps processes' reads waiting until they have matched
	// (RgfxRegisterHold.hpp). Without the lock or the call, the release registers them at once.
	if (!registerLock)
		registerLock = IOLockAlloc();
	if (registerLock && !registerCall)
		registerCall = thread_call_allocate(registrationsReleased, this);
	releasedDisplays = 0;
	registerWindow.end();
	{
		uint64_t due = 0;
		clock_interval_to_deadline(static_cast<uint32_t>(kRgfxRegisterHoldNs / 1000000),
		                           kMillisecondScale, &due);
		IOLockLock(stateLock);
		registerHold.open(rgfxFramebuffersOf(displayCount, mobileNodes), due);
		IOLockUnlock(stateLock);
	}
	noteWindowServer();
#endif
	// The device is ours and its rings are up: contexts may open from here, as the class's start
	// can register the framebuffer and WindowServer open it before it returns.
	__atomic_store_n(&started, true, __ATOMIC_RELEASE);
	// The display's first mode moves it, or waits for it, where the firmware's was another.
	bootPicture.boots(bootConsole, scanoutLimit());
	if (super::start(provider)) {
#if defined(__arm64e__)
		// A change of the modes since startMobile published them.
		if (mobileChange.started())
			thread_call_enter(mobileChangeCall);
#endif
		// The other displays' framebuffers, registered after this one.
		startHeads();
#if defined(__arm64e__)
		releaseRegistrations();
		watchWindowServer();
#endif
		startPointerDevice();
		startVtService();
		return true;
	}
fail:
	__atomic_store_n(&started, false, __ATOMIC_RELEASE);
	stopDisplayPower();
#if defined(__arm64e__)
	stopClock();
#endif
#if defined(__x86_64__)
	// The PAT keeps its entry 2 write-back; no wake reapplies it once the kext's code may go.
	rgfxPatStopWatching();
#endif
#if defined(__arm64e__)
	// Nothing held is registered: the service did not start.
	if (stateLock) {
		IOLockLock(stateLock);
		registerHold.release();
		IOLockUnlock(stateLock);
	}
	freeRegistrations();
	stopMobile();
#endif
	quiesce();
	stopBattery();
#if defined(__arm64e__)
	freeMobileChanges();
#endif
	freePointer();
	teardown();
	return false;
}

// Every thread waiting for the device's answer, or for a waiter or the ring's room to ask with,
// is woken under stateLock and finds the device stopped (ready false), so a wait with no deadline
// (RgfxAnswerWait.hpp) ends with the device; and so are the surfaces' CPU locks waiting for the
// device (rgfxSurfaceLocksStopped). A command posted after it is refused at once.
void ReimsGraphics::endAnswers()
{
	if (stateLock) {
		IOLockLock(stateLock);
		__atomic_store_n(&ready, false, __ATOMIC_RELEASE);
		for (ControlWaiter &w : controlWaiters)
			IOLockWakeup(stateLock, &w.done, false);
		for (LifecycleWaiter &w : lifecycleWaiters)
			IOLockWakeup(stateLock, &w.done, false);
		IOLockWakeup(stateLock, controlWaiters, false);
		IOLockWakeup(stateLock, lifecycleWaiters, false);
		IOLockWakeup(stateLock, &deferredAnswers, false);
		IOLockWakeup(stateLock, &room, false);
		IOLockUnlock(stateLock);
		rgfxSurfaceLocksStopped();
		rgfxSharedTexturesStopped();
	} else {
		ready = false;
	}
}

// The device's PCI function is going (pulled out, as on VMware when the host stops serving it):
// nothing answers any more, so the device stops answering now rather than at stop, which IOKit
// calls only once every client has gone, each process's accelerator connection among them, and
// each of those closes waits for an answer.
bool ReimsGraphics::willTerminate(IOService *provider, IOOptionBits options)
{
	if (!isHead())
		endAnswers();
	return super::willTerminate(provider, options);
}

void ReimsGraphics::stop(IOService *provider)
{
	if (isHead()) {
		stopHead(provider);
		return;
	}
	__atomic_store_n(&started, false, __ATOMIC_RELEASE);
#if defined(__arm64e__)
	freeRegistrations();
#endif
	stopHeads();
	stopDisplayPower();
#if defined(__arm64e__)
	stopClock();
#endif
#if defined(__x86_64__)
	rgfxPatStopWatching();
#endif
#if defined(__arm64e__)
	stopMobile();
#endif
	quiesce();
	stopPointerDevice();
	stopBattery();
	stopVtService();
#if defined(__arm64e__)
	freeMobileChanges();
#endif
	freePointer();
	super::stop(provider);
	teardown();
}

// No more commands, and no work loop action left running: removing an event
// source waits for its action.
void ReimsGraphics::quiesce()
{
	endAnswers();
	if (!workLoop)
		return;
	if (msix) {
		msix->disable();
		workLoop->removeEventSource(msix);
	}
	if (kick) {
		rgfxKickClose(kickGate, [] { IODelay(1); });
		kick->disable();
		workLoop->removeEventSource(kick);
	}
	if (lookGate)
		workLoop->removeEventSource(lookGate);
}

// The boot framebuffer the platform expert's console info names now, before IOFramebuffer moves
// the console onto this framebuffer, as the RgfxBootFramebuffer property (RgfxBootConsole.hpp),
// and once in the log; kept for clearBootScreen.
void ReimsGraphics::publishBootConsole()
{
	PE_Video video = {};
	IOPlatformExpert *platform = getPlatform();
	const bool answered = platform && platform->getConsoleInfo(&video) == kIOReturnSuccess;
	const RgfxBootConsole boot = rgfxBootConsole(answered, video.v_baseAddr, video.v_rowBytes,
	                                             video.v_width, video.v_height, video.v_depth);
	bootConsole = boot;
	IOLog("ReimsGraphics: boot framebuffer %s 0x%llx (%ux%u, %u bytes a row, %u bits)\n",
	      boot.answered ? "at" : "unknown,", boot.address, boot.width, boot.height, boot.rowBytes,
	      boot.depth);
	OSDictionary *dict = OSDictionary::withCapacity(6);
	if (!dict)
		return;
	dict->setObject("Answered", boot.answered ? kOSBooleanTrue : kOSBooleanFalse);
	const struct {
		const char *key;
		UInt64 value;
		UInt32 bits;
	} fields[] = {
		{"Address", boot.address, 64}, {"Width", boot.width, 32},
		{"Height", boot.height, 32},   {"RowBytes", boot.rowBytes, 32},
		{"Depth", boot.depth, 32},
	};
	for (const auto &f : fields) {
		if (OSNumber *n = OSNumber::withNumber(f.value, f.bits)) {
			dict->setObject(f.key, n);
			n->release();
		}
	}
	setProperty(kRgfxBootFramebufferKey, dict);
	dict->release();
}

// A start refused before it took the device leaves it unreset, writing nothing to a device whose
// registers it may misread (design.md, "The wire's version"). One that took it resets it, and the
// reset keeps the scanout (design.md, "Reset"), so the boot framebuffer driver the OS falls back to
// after a failed start is still seen.
//
// The device's mappings (its registers, rings, control data, cursor slot and region) stay until
// the framebuffer is freed (releaseMappings), not just stopped: the accelerator and its clients,
// which are not the framebuffer's clients and may stop after it, post on its rings and ring its
// doorbell, each holding the framebuffer, up to their own stops; a post that read it ready as it
// stopped writes into mappings that are still there.
void ReimsGraphics::teardown()
{
	if (registers && taken)
		writeRegister(RGFX_REG_STATUS, RGFX_STATUS_RESET);
	taken = false;
	OSSafeReleaseNULL(msix);
	OSSafeReleaseNULL(kick);
	OSSafeReleaseNULL(lookGate);
	OSSafeReleaseNULL(workLoop);
}

void ReimsGraphics::releaseMappings()
{
	OSSafeReleaseNULL(cursorMap);
	OSSafeReleaseNULL(controlDataMap);
	OSSafeReleaseNULL(ringMap);
	OSSafeReleaseNULL(region);
	OSSafeReleaseNULL(scanouts);
	OSSafeReleaseNULL(registerMap);
	rings = nullptr;
	controlData = nullptr;
	cursorPixels = nullptr;
	registers = nullptr;
}

void ReimsGraphics::publishFramebuffer()
{
	// The display's accelerator and pipe, which the wrangler, CoreDisplay and IOPresentment read
	// off the framebuffer when it is published: every display is a pipe of the one accelerator on
	// the same PCI device, named by its service-plane path, which is the PCI device's path and
	// the accelerator's class name whichever of the two starts first. An accelerator that starts
	// after renames the PCI device (GFX0) and names itself again by its new path
	// (RgfxAccelerator::copyFramebuffer, nameAccelerator). A head takes display 0's name of it.
	// IOAccelIndex is the display's pipe of that accelerator, its id, which IOPresentment
	// associates the display's pipe client with (RgfxDisplayPipeUserClient's associate), as a
	// Mac's GPU numbers the framebuffers it drives: a MacBook Pro 2019's Radeon Pro 5300M gives
	// its five IOAccelIndex 0 to 4, each its IOFBDependentIndex (measured on macOS 26.7.1).
	if (isHead()) {
		if (OSObject *named = device->copyProperty("IOAccelTypes")) {
			setProperty("IOAccelTypes", named);
			named->release();
		}
	} else {
		char path[512];
		int length = sizeof(path) - sizeof("/RgfxAccelerator");
		if (pci->getPath(path, &length, gIOServicePlane)) {
			strlcat(path, "/RgfxAccelerator", sizeof(path));
			setProperty("IOAccelTypes", path);
		}
	}
	setProperty("IOAccelIndex", isHead() ? displayId : 0u, 32);

#if defined(__x86_64__)
	// Display 0's framebuffer is its controller's first dependent (index 0), named by its own
	// registry ID, and each head the dependent of that ID at its display's index: IOGraphics makes
	// one controller of the framebuffers of a dependent ID, each at its index, and the first of
	// them to open links every one started (IOGraphics' open source, IOFBController). Where the
	// framebuffer took DISPLAY_CONNECT, each head is a controller of its own instead, its own
	// registry ID at index 0, so a plug or an unplug of one display leaves the others'
	// IODisplayConnect as it was (RgfxDisplayTable.hpp, rgfxDependentOf). IOFramebuffer finishes
	// a framebuffer's open (postOpen) only for one with a dependent ID: there it publishes
	// kIOFBNeedsRefreshKey, initialises the scanout (initFB) and tests the hardware cursor, which
	// publishes kIOFBCursorInfoKey.
	const RgfxDependent dependent =
	    rgfxDependentOf(device->getRegistryEntryID(), getRegistryEntryID(),
	                    isHead() ? displayId : 0u, displayConnectTaken);
	setProperty(kIOFBDependentIDKey, dependent.id, 64);
	setProperty(kIOFBDependentIndexKey, dependent.index, 32);

	// The timings the OS may program (validateDetailedTiming takes only the device's modes
	// among them). The scanout has no signal of its own, so any sync and level goes, and
	// nothing optional (interlace, DSC: a version 1 range); no link limits are given, as no
	// link carries the pixels. RGB at 8 bits, in one-pixel steps.
	{
		IODisplayTimingRange range;
		bzero(&range, sizeof(range));
		range.version = kIOTimingRangeV1;
		range.minPixelClock = 1000000;
		range.maxPixelClock = 100000000000ull;
		range.supportedSyncFlags = kIORangeSupportsSeparateSyncs | kIORangeSupportsSyncOnGreen |
		                           kIORangeSupportsCompositeSync | kIORangeSupportsVSyncSerration;
		range.supportedSignalLevels = kIORangeSupportsSignal_0700_0300 | kIORangeSupportsSignal_0714_0286 |
		                              kIORangeSupportsSignal_1000_0400 | kIORangeSupportsSignal_0700_0000;
		range.minFrameRate = 1;
		range.maxFrameRate = 1000;
		range.minLineRate = 1;
		range.maxLineRate = 100000000;
		range.maxHorizontalTotal = 2 * kMaxDimension;
		range.maxVerticalTotal = 2 * kMaxDimension;
		range.charSizeHorizontalActive = 1;
		range.charSizeHorizontalBlanking = 1;
		range.charSizeHorizontalSyncOffset = 1;
		range.charSizeHorizontalSyncPulse = 1;
		range.charSizeVerticalActive = 1;
		range.charSizeVerticalBlanking = 1;
		range.charSizeVerticalSyncOffset = 1;
		range.charSizeVerticalSyncPulse = 1;
		range.charSizeHorizontalBorderLeft = 1;
		range.charSizeHorizontalBorderRight = 1;
		range.charSizeVerticalBorderTop = 1;
		range.charSizeVerticalBorderBottom = 1;
		range.charSizeHorizontalTotal = 1;
		range.charSizeVerticalTotal = 1;
		range.minHorizontalActiveClocks = 1;
		range.maxHorizontalActiveClocks = kMaxDimension;
		range.maxHorizontalBlankingClocks = kMaxDimension;
		range.maxHorizontalSyncOffsetClocks = kMaxDimension;
		range.maxHorizontalPulseWidthClocks = kMaxDimension;
		range.minVerticalActiveClocks = 1;
		range.maxVerticalActiveClocks = kMaxDimension;
		range.maxVerticalBlankingClocks = kMaxDimension;
		range.maxVerticalSyncOffsetClocks = kMaxDimension;
		range.maxVerticalPulseWidthClocks = kMaxDimension;
		range.supportedPixelEncoding = kIORangePixelEncodingRGB444;
		range.supportedBitsPerColorComponent = kIORangeBitsPerColorComponent8;
		range.supportedColorimetryModes = kIORangeColorimetryNativeRGB | kIORangeColorimetrysRGB;
		range.supportedDynamicRangeModes = kIORangeDynamicRangeSDR;
		OSData *data = OSData::withBytes(&range, sizeof(range));
		if (data) {
			setProperty(kIOFBTimingRangeKey, data);
			data->release();
		}
	}

	// The class name user space reads for the framebuffer: IOObjectCopyClass and IOObjectGetClass
	// answer this property where the service carries it. CoreDisplay takes the display's GPU
	// vendor from that name, searching it for the vendor names it knows, and keeps WindowServer's
	// accelerated, transactional display model (kIOWindowServerActiveAttribute) off for a name in
	// which it finds none, as it does for "ReimsGraphics".
	setProperty("IOClassNameOverride", "ReimsGraphicsAMD");
#endif
}

// MARK: - The other displays' framebuffers

// Each display from 1 gets a framebuffer of this class, a head, attached to the PCI device as
// display 0's is, at its display's location, and started there: its start (startHead) reads its
// modes from the device and registers it, after display 0's, before WindowServer opens any of them
// (IOGraphics links the framebuffers of a dependent ID that have started as the first one opens).
// On arm64 each framebuffer's registration is held meanwhile, and display 0's start registers them
// together once the heads have started (RgfxRegisterHold.hpp); a head that fails to start, or a
// hold past its deadline, ends the hold before the next head starts, and a head started after
// that registers as it starts. A head that does not start leaves its display undriven, its window
// black; the others go on.
void ReimsGraphics::startHeads()
{
#if defined(__arm64e__)
	// On arm64, a framebuffer for each display with a node the firmware placed
	// (rgfxFramebuffersOf).
	const UInt32 count = rgfxFramebuffersOf(displayCount, mobileNodes);
	for (UInt32 i = count; i < displayCount && i < RGFX_DISPLAYS_MAX; i++)
		IOLog("ReimsGraphics: display %u has no node under /arm-io, so no framebuffer\n", i);
#else
	const UInt32 count = displayCount;
#endif
	for (UInt32 i = 1; i < count && i < RGFX_DISPLAYS_MAX; i++) {
		const bool headStarted = startHeadAt(i);
#if defined(__arm64e__)
		IOLockLock(stateLock);
		const bool due = registerHold.due(!headStarted, mach_absolute_time());
		IOLockUnlock(stateLock);
		if (due)
			releaseRegistrations();
#else
		(void)headStarted;
#endif
	}
}

// Display `i`'s head, made, attached to the PCI device and started: whether it started.
bool ReimsGraphics::startHeadAt(UInt32 i)
{
	ReimsGraphics *head = OSTypeAlloc(ReimsGraphics);
	if (!head || !head->init()) {
		OSSafeReleaseNULL(head);
		IOLog("ReimsGraphics: display %u: no framebuffer for it: no memory\n", i);
		return false;
	}
	retain();
	head->device = this;
	head->displayId = i;
	char location[8];
	snprintf(location, sizeof(location), "%u", i);
	head->setLocation(location);
	// The table holds the allocation's reference.
	IOSimpleLockLock(interruptLock);
	heads[i] = head;
	IOSimpleLockUnlock(interruptLock);
	const bool attached = head->attach(pci);
	if (!attached || !head->start(pci)) {
		IOLog("ReimsGraphics: display %u: its framebuffer did not start\n", i);
		if (attached)
			head->detach(pci);
		dropHead(head);
		return false;
	}
	IOLog("ReimsGraphics: display %u: its framebuffer started\n", i);
	return true;
}

// The heads go as display 0's framebuffer stops: out of the table, so the work loop hands them
// nothing more, then terminated, which stops each (stopHead).
void ReimsGraphics::stopHeads()
{
	for (UInt32 i = 1; i < RGFX_DISPLAYS_MAX; i++) {
		IOSimpleLockLock(interruptLock);
		ReimsGraphics *head = heads[i];
		heads[i] = nullptr;
		IOSimpleLockUnlock(interruptLock);
		if (!head)
			continue;
		static_cast<IOService *>(head)->terminate();
		head->release();
	}
}

void ReimsGraphics::dropHead(ReimsGraphics *head)
{
	bool held = false;
	IOSimpleLockLock(interruptLock);
	for (UInt32 i = 1; i < RGFX_DISPLAYS_MAX; i++) {
		if (heads[i] == head) {
			heads[i] = nullptr;
			held = true;
		}
	}
	IOSimpleLockUnlock(interruptLock);
	if (held)
		head->release();
}

// A head's start: display 0's device, rings, locks and features, its own display's modes from a
// GET_DISPLAYS of its own (parseDisplays hands each framebuffer its display), then IOFramebuffer's
// start, which registers it.
bool ReimsGraphics::startHead(IOService *provider)
{
	pci = OSDynamicCast(IOPCIDevice, provider);
	if (!pci || !device->region || !device->ready || !startCursorImage())
		return false;
	stateLock = device->stateLock;
	interruptLock = device->interruptLock;
	presentsLock = device->presentsLock;
	region = device->region;
	region->retain();
	regionSize = device->regionSize;
	scanouts = device->scanouts;
	if (scanouts)
		scanouts->retain();
	displayConnectTaken = device->displayConnectTaken;
	cursorPixels = device->cursorPixels;
	displayColorTaken = device->displayColorTaken;
#if defined(__arm64e__)
	cursorColorTaken = device->cursorColorTaken;
#endif
	displayScaleTaken = device->displayScaleTaken;
	displayRateTaken = device->displayRateTaken;
	displayPowerTaken = device->displayPowerTaken;
	assignedLength = device->assignedLength;
	keptCursor = {};
	keptRate = {};
	started = false;
	modeSet.reset();
	largestScanout = 0;
	// The boot screen is display 0's alone (clearBootScreen).
	bootScreenCleared = true;
	bootPicture = {};
	IOSimpleLockLock(interruptLock);
	panelWanted = device->panelWanted;
	IOSimpleLockUnlock(interruptLock);
	panelTold = true;

	RgfxGetDisplays getDisplays = {};
	IOReturn r = command(RGFX_CMD_GET_DISPLAYS, &getDisplays, sizeof(getDisplays));
	IOLockLock(stateLock);
	const UInt32 count = haveDisplay ? modeSet.modeCount : 0;
	IOLockUnlock(stateLock);
	const RgfxRoom own = scanoutRoom();
	if (r != kIOReturnSuccess || !count) {
		IOLog("ReimsGraphics: display %u: the device lists no usable modes for it (0x%x)\n",
		      displayId, r);
		OSSafeReleaseNULL(region);
		OSSafeReleaseNULL(scanouts);
		return false;
	}
	IOLog("ReimsGraphics: display %u, %u modes, scanout room 0x%llx bytes at 0x%llx\n", displayId,
	      count, own.length, own.offset);
	publishFramebuffer();
#if defined(__arm64e__)
	// The head's display as a process finds it, and its pipe, as display 0's start sets up its
	// own.
	if (!startMobile()) {
		stopMobile();
		freeMobileChanges();
		OSSafeReleaseNULL(region);
		OSSafeReleaseNULL(scanouts);
		return false;
	}
#endif
	__atomic_store_n(&started, true, __ATOMIC_RELEASE);
	if (super::start(provider)) {
#if defined(__arm64e__)
		// As display 0's start.
		if (mobileChange.started())
			thread_call_enter(mobileChangeCall);
#endif
		return true;
	}
	__atomic_store_n(&started, false, __ATOMIC_RELEASE);
#if defined(__arm64e__)
	stopMobile();
	freeMobileChanges();
#endif
	OSSafeReleaseNULL(region);
	OSSafeReleaseNULL(scanouts);
	return false;
}

// A head's stop: out of display 0's table first, so the work loop hands it nothing more. On arm64
// the work loop asks for the head's display changes only while the head is in the table and
// started (handleEvent), so its thread call is waited for and let go once the head is out.
void ReimsGraphics::stopHead(IOService *provider)
{
	__atomic_store_n(&started, false, __ATOMIC_RELEASE);
	stopCursorImage();
	device->dropHead(this);
#if defined(__arm64e__)
	stopMobile();
	freeMobileChanges();
#endif
	super::stop(provider);
	// Its region goes at the free, as display 0's mappings do (releaseMappings).
}

void ReimsGraphics::nameAccelerator(const char *path)
{
	if (isHead()) {
		device->nameAccelerator(path);
		return;
	}
	ReimsGraphics *fbs[RGFX_DISPLAYS_MAX];
	const UInt32 n = copyDisplays(fbs);
	for (UInt32 i = 0; i < n; i++) {
		OSString *named = OSDynamicCast(OSString, fbs[i]->getProperty("IOAccelTypes"));
		if (rgfxAccelTypesStale(named ? named->getCStringNoCopy() : nullptr, path))
			fbs[i]->setProperty("IOAccelTypes", path);
	}
	releaseDisplays(fbs, n);
}

void ReimsGraphics::free()
{
	// A head's locks are display 0's, which frees them; it lets display 0's framebuffer go.
	if (isHead()) {
		interruptLock = nullptr;
		stateLock = presentsLock = nullptr;
		stopCursorImage();
		ReimsGraphics *owner = device;
		device = nullptr;
		owner->release();
	}
	device = nullptr;
	if (cursorLock)
		IOLockFree(cursorLock);
	cursorLock = nullptr;
	if (cursorBuffer)
		IOFree(cursorBuffer, kCursorSlot);
	cursorBuffer = nullptr;
#if defined(__x86_64__)
	// A head's is display 0's: never made on it.
	if (hiddenLock)
		IOSimpleLockFree(hiddenLock);
	hiddenLock = nullptr;
#endif
	// Display 0's alone: a head posts under it, and is gone.
	if (keptLock)
		IOSimpleLockFree(keptLock);
	keptLock = nullptr;
	if (submitLock)
		IOSimpleLockFree(submitLock);
	if (interruptLock)
		IOSimpleLockFree(interruptLock);
	// No filter call is running: quiesce disabled the vector's source, which waits for one
	// (IOInterruptController::disableInterrupt), and teardown let it go.
	if (queueFilterLock)
		IOSimpleLockFree(queueFilterLock);
	queueFilterLock = nullptr;
	if (stateLock)
		IOLockFree(stateLock);
	if (presentsLock)
		IOLockFree(presentsLock);
	submitLock = interruptLock = nullptr;
	stateLock = presentsLock = nullptr;
	if (sharedPipelines)
		IOFree(sharedPipelines, sizeof(SharedPipelines));
	sharedPipelines = nullptr;
	const void *oldTask = nullptr, *oldClient = nullptr;
	scanoutOwner.clear(&oldTask, &oldClient);
	if (oldTask)
		task_deallocate(static_cast<task_t>(const_cast<void *>(oldTask)));
	if (oldClient)
		static_cast<const IOUserClient *>(oldClient)->release();
	OSObject *clients[kMaxPipeClients];
	UInt32 held = pipes.all(clients);
	for (UInt32 i = 0; i < held; i++) {
		bool showScanout = false;
		pipes.remove(clients[i], &showScanout);
		clients[i]->release();
	}
	OSSafeReleaseNULL(queueTarget);
	OSSafeReleaseNULL(releaseTarget);
	// No one holds the framebuffer: no post or doorbell can reach the mappings any more.
	releaseMappings();
#if defined(__arm64e__)
	OSSafeReleaseNULL(mobileSwapAnswer);
	OSSafeReleaseNULL(mobileSwapLoop);
	// Its call let go in stop, or where the start failed; none is pending, as a pending call holds
	// the framebuffer.
	if (registerCall)
		thread_call_free(registerCall);
	registerCall = nullptr;
	if (registerLock)
		IOLockFree(registerLock);
	registerLock = nullptr;
	if (mobileICC)
		IOFree(mobileICC, sizeof(RgfxICCState));
	mobileICC = nullptr;
	if (mobileICCLock)
		IOLockFree(mobileICCLock);
	mobileICCLock = nullptr;
#endif
	super::free();
}

#if defined(__x86_64__)
// MARK: - IOFramebuffer: the device and its modes

IOReturn ReimsGraphics::enableController()
{
	Mode m;
	IOLockLock(stateLock);
	IODisplayModeID startup = modeSet.startupId;
	bool ok = modeSet.modeFor(startup, &m);
	IOLockUnlock(stateLock);
	return ok ? setScanout(m) : kIOReturnNotReady;
}

IODeviceMemory *ReimsGraphics::getApertureRange(IOPixelAperture aperture)
{
	if (aperture != kIOFBSystemAperture || !region)
		return nullptr;
	Mode m;
	IOLockLock(stateLock);
	bool ok = modeSet.haveCurrent ? (m = modeSet.current, true)
	                              : modeSet.modeFor(modeSet.startupId, &m);
	IOLockUnlock(stateLock);
	if (!ok)
		return nullptr;
	UInt64 length = round_page_64(static_cast<UInt64>(strideFor(m.width)) * m.height);
	return roomMemory(scanoutRoom().offset, length);
}

// The scanout's room. IOFramebuffer maps it into the task that asks for it on a user client (its
// server connection, and its shared one for any task of the console's user), calling this on that
// task's thread (IOGraphics' open source, clientMemoryForType). It asks in its own setup too
// (setupForCurrentConfig: in the kernel, inside the server connection's open, and for each new
// mode on the thread of the task that set it), where it reads the room's size into
// kIOFBMemorySizeKey and the aperture's offset in it. So the room goes to the scanout's owner on
// the connection it holds alone, and IOFramebuffer's setup and every other task get none
// (RgfxScanoutOwner.hpp): the framebuffer publishes no memory size. The aperture
// (getApertureRange), which the kernel maps for the console, is another range, and stays.
IODeviceMemory *ReimsGraphics::getVRAMRange()
{
	if (!region)
		return nullptr;
	task_t task = current_task();
	bool ownerConnected = false;
	bool inSetup = false;
	if (task != kernel_task && stateLock) {
		IOLockLock(stateLock);
		const IOUserClient *client = static_cast<const IOUserClient *>(scanoutOwner.client);
		ownerConnected = scanoutOwner.holdsConnection(task, client && !client->isInactive());
		inSetup = scanoutOwner.inSetup(current_thread());
		IOLockUnlock(stateLock);
	}
	bool given = rgfxMayMapVram(task, kernel_task, ownerConnected, inSetup);
	static char site;
	RgfxCaller caller;
	if (caller.pid != 0 && rgfxFirstCalls(&site, static_cast<UInt64>(caller.pid), 4))
		IOLog("ReimsGraphics: the VRAM range %s %s[%d]\n",
		      given ? "goes to the scanout's owner" : "is refused to", caller.name, caller.pid);
	if (!given)
		return nullptr;
	const RgfxRoom own = scanoutRoom();
	return roomMemory(own.offset, own.length);
}

// IOFramebuffer's setup for the current mode: the thread that runs it is marked while it runs, so
// the VRAM range it asks for there is refused (getVRAMRange).
IOReturn ReimsGraphics::setupForCurrentConfig()
{
	const void *outer = nullptr;
	if (stateLock) {
		IOLockLock(stateLock);
		outer = scanoutOwner.beginSetup(current_thread());
		IOLockUnlock(stateLock);
	}
	IOReturn r = super::setupForCurrentConfig();
	if (stateLock) {
		IOLockLock(stateLock);
		scanoutOwner.endSetup(outer);
		IOLockUnlock(stateLock);
	}
	return r;
}

const char *ReimsGraphics::getPixelFormats()
{
	static const char formats[] = IO32BitDirectPixels "\0";
	return formats;
}

IOItemCount ReimsGraphics::getDisplayModeCount()
{
	IOLockLock(stateLock);
	reportedCount = modeSet.list(nullptr);
	IOLockUnlock(stateLock);
	return reportedCount;
}

// The caller's array holds the count last reported. A DISPLAYS answer may
// change the list in between: then the array still names the mode set, and the
// connect interrupt that follows has IOFramebuffer ask again (Modes::fill).
IOReturn ReimsGraphics::getDisplayModes(IODisplayModeID *allDisplayModes)
{
	IOLockLock(stateLock);
	modeSet.fill(allDisplayModes, reportedCount);
	IOLockUnlock(stateLock);
	return kIOReturnSuccess;
}

IOReturn ReimsGraphics::getInformationForDisplayMode(IODisplayModeID displayMode,
                                                     IODisplayModeInformation *info)
{
	Mode m;
	IOLockLock(stateLock);
	bool ok = modeSet.modeFor(displayMode, &m);
	bool preferred = ok && modeSet.isPreferred(m);
	const bool starts = ok && modeSet.starts(m, displayScale);
	const bool stale = ok && modeSet.stale(m.id);
	const UInt32 scale = displayScale;
	UInt16 mmWide = 0, mmHigh = 0;
	if (ok)
		imageSize(m, &mmWide, &mmHigh);
	IOLockUnlock(stateLock);
	if (!info)
		return kIOReturnBadArgument;
	if (!ok)
		return noSuchMode(RgfxModeCall::ModeInformation);
	bzero(info, sizeof(*info));
	info->nominalWidth = m.width;
	info->nominalHeight = m.height;
	info->refreshRate = static_cast<IOFixed1616>((static_cast<UInt64>(m.refreshMhz) << 16) / 1000);
	info->maxDepthIndex = 0;
	info->flags = rgfxListedModeFlags(modeFlags(m, preferred, starts, scale), stale);
	info->imageWidth = mmWide;
	info->imageHeight = mmHigh;
	return kIOReturnSuccess;
}

UInt64 ReimsGraphics::getPixelFormatsForDisplayMode(IODisplayModeID, IOIndex)
{
	return 0;
}

IOReturn ReimsGraphics::getPixelInformation(IODisplayModeID displayMode, IOIndex depth,
                                            IOPixelAperture aperture, IOPixelInformation *pixelInfo)
{
	if (depth != 0 || aperture != kIOFBSystemAperture || !pixelInfo)
		return noSuchMode(RgfxModeCall::PixelInformation);
	Mode m;
	IOLockLock(stateLock);
	bool ok = modeSet.modeFor(displayMode, &m);
	IOLockUnlock(stateLock);
	if (!ok)
		return noSuchMode(RgfxModeCall::PixelInformation);
	// 32-bit BGRA8: little-endian 0x00RRGGBB words.
	bzero(pixelInfo, sizeof(*pixelInfo));
	pixelInfo->bytesPerRow = strideFor(m.width);
	pixelInfo->bitsPerPixel = 32;
	pixelInfo->pixelType = kIORGBDirectPixels;
	pixelInfo->componentCount = 3;
	pixelInfo->bitsPerComponent = 8;
	pixelInfo->componentMasks[0] = 0x00ff0000;
	pixelInfo->componentMasks[1] = 0x0000ff00;
	pixelInfo->componentMasks[2] = 0x000000ff;
	strlcpy(pixelInfo->pixelFormat, IO32BitDirectPixels, sizeof(pixelInfo->pixelFormat));
	pixelInfo->activeWidth = m.width;
	pixelInfo->activeHeight = m.height;
	return kIOReturnSuccess;
}

IOReturn ReimsGraphics::getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth)
{
	IOLockLock(stateLock);
	IODisplayModeID id = modeSet.haveCurrent ? modeSet.current.id : modeSet.startupId;
	IOLockUnlock(stateLock);
	if (displayMode)
		*displayMode = id;
	if (depth)
		*depth = 0;
	return kIOReturnSuccess;
}

IOReturn ReimsGraphics::setDisplayMode(IODisplayModeID displayMode, IOIndex depth)
{
	if (depth != 0)
		return noSuchMode(RgfxModeCall::SetMode);
	Mode m;
	IOLockLock(stateLock);
	bool ok = modeSet.modeFor(displayMode, &m);
	IOLockUnlock(stateLock);
	return ok ? setScanout(m) : noSuchMode(RgfxModeCall::SetMode);
}

IOReturn ReimsGraphics::getStartupDisplayMode(IODisplayModeID *displayMode, IOIndex *depth)
{
	IOLockLock(stateLock);
	IODisplayModeID id = modeSet.startupId;
	IOLockUnlock(stateLock);
	if (displayMode)
		*displayMode = id;
	if (depth)
		*depth = 0;
	return kIOReturnSuccess;
}

IOReturn ReimsGraphics::setStartupDisplayMode(IODisplayModeID displayMode, IOIndex depth)
{
	if (depth != 0)
		return noSuchMode(RgfxModeCall::SetStartupMode);
	Mode m;
	IOLockLock(stateLock);
	bool ok = modeSet.modeFor(displayMode, &m);
	if (ok)
		modeSet.startupId = displayMode;
	IOLockUnlock(stateLock);
	return ok ? kIOReturnSuccess : noSuchMode(RgfxModeCall::SetStartupMode);
}

// Each mode is a fixed-rate panel's, with the timing rgfxModeTiming gives it.
IOReturn ReimsGraphics::getTimingInfoForDisplayMode(IODisplayModeID displayMode,
                                                    IOTimingInformation *info)
{
	Mode m;
	IODetailedTimingInformationV2 given;
	IOLockLock(stateLock);
	bool ok = modeSet.modeFor(displayMode, &m);
	const Modes::Programmed *p = modeSet.programmedFor(displayMode);
	if (p)
		given = p->timing;
	IOLockUnlock(stateLock);
	if (!info)
		return kIOReturnBadArgument;
	if (!ok)
		return noSuchMode(RgfxModeCall::TimingInformation);
	if (p) {
		// A programmed timing is no standard one: it is given back as the OS gave it.
		bzero(info, sizeof(*info));
		info->appleTimingID = kIOTimingIDInvalid;
		info->flags = kIODetailedTimingValid;
		info->detailedInfo.v2 = given;
		return kIOReturnSuccess;
	}
	const RgfxModeTiming timing = rgfxModeTiming(m);
	bzero(info, sizeof(*info));
	info->appleTimingID = kIOTimingIDApple_FixedRateLCD;
	info->flags = kIODetailedTimingValid;
	IODetailedTimingInformationV2 &t = info->detailedInfo.v2;
	t.pixelClock = timing.pixelClock;
	t.minPixelClock = timing.pixelClock;
	t.maxPixelClock = timing.pixelClock;
	t.horizontalActive = timing.hActive;
	t.horizontalBlanking = timing.hBlank;
	t.horizontalSyncOffset = timing.hFront;
	t.horizontalSyncPulseWidth = timing.hSync;
	t.verticalActive = timing.vActive;
	t.verticalBlanking = timing.vBlank;
	t.verticalSyncOffset = timing.vFront;
	t.verticalSyncPulseWidth = timing.vSync;
	// Reduced blanking's sync: horizontal positive, vertical negative.
	t.horizontalSyncConfig = kIOSyncPositivePolarity;
	t.verticalSyncConfig = 0;
	return kIOReturnSuccess;
}

// IOFramebuffer gives a mode's valid, safe and default flags from IODisplay, which asks this
// (IOFramebuffer::extGetInformationForDisplayMode and IODisplay::getConnectFlagsForDisplayMode,
// read from IOGraphics' published source): unanswered, every mode is valid and safe alone. Of
// the modes valid and safe, IOGraphicsLib's default is the one flagged default, else the one of
// the most pixels (IOKitUser's published source), and WindowServer takes the default when the
// display changes. Measured on the x86-64 guest, macOS 26.7.2, with no flag answered here: once
// the window shrank, the mode set, which stays listed until another is set, was the default, so
// the guest kept it. The preferred mode is the default, and a mode the framebuffer does not list
// is left to IODisplay.
IOReturn ReimsGraphics::connectFlags(IOIndex connectIndex, IODisplayModeID displayMode,
                                     IOOptionBits *flags)
{
	Mode m;
	IOLockLock(stateLock);
	bool ok = modeSet.modeFor(displayMode, &m);
	bool preferred = ok && modeSet.isPreferred(m);
	const bool starts = ok && modeSet.starts(m, displayScale);
	const bool stale = ok && modeSet.stale(m.id);
	const UInt32 scale = displayScale;
	IOLockUnlock(stateLock);
	IOReturn r = kIOReturnUnsupported;
	if (connectIndex != 0 || !flags)
		r = kIOReturnBadArgument;
	else if (ok) {
		*flags = rgfxListedModeFlags(modeFlags(m, preferred, starts, scale), stale) &
		         kDisplayModeSafetyFlags;
		r = kIOReturnSuccess;
	}
	return r;
}

// A timing the device can show: a listed mode's size and rate, unscaled and progressive. For a
// mode description, the description's mode information is filled in.
IOReturn ReimsGraphics::validateDetailedTiming(void *description, IOByteCount descripSize)
{
	IOFBDisplayModeDescription *desc = nullptr;
	IODetailedTimingInformationV2 *t = nullptr;
	if (description && descripSize == sizeof(IOFBDisplayModeDescription)) {
		desc = static_cast<IOFBDisplayModeDescription *>(description);
		t = &desc->timingInfo.detailedInfo.v2;
	} else if (description && descripSize == sizeof(IODetailedTimingInformationV2)) {
		t = static_cast<IODetailedTimingInformationV2 *>(description);
	} else {
		return kIOReturnUnsupported;
	}
	bool scaled = (t->horizontalScaled && t->horizontalScaled != t->horizontalActive) ||
	              (t->verticalScaled && t->verticalScaled != t->verticalActive) ||
	              t->horizontalScaledInset || t->verticalScaledInset;
	UInt32 refresh = refreshMhzOf(*t);
	Mode host;
	IOLockLock(stateLock);
	bool ok = !scaled && !(t->signalConfig & kIOInterlacedCEATiming) &&
	          modeSet.deviceMode(t->horizontalActive, t->verticalActive, refresh, &host);
	bool preferred = ok && host.id == modeSet.preferredId;
	const bool starts = ok && modeSet.starts(host, displayScale);
	const UInt32 scale = displayScale;
	UInt16 mmWide = 0, mmHigh = 0;
	if (ok)
		imageSize(host, &mmWide, &mmHigh);
	IOLockUnlock(stateLock);
	if (!ok)
		return kIOReturnUnsupportedMode;
	if (desc) {
		IODisplayModeInformation &info = desc->info;
		bzero(&info, sizeof(info));
		info.nominalWidth = t->horizontalActive;
		info.nominalHeight = t->verticalActive;
		info.refreshRate = static_cast<IOFixed1616>((static_cast<UInt64>(refresh) << 16) / 1000);
		info.maxDepthIndex = 0;
		info.flags = modeFlags(host, preferred, starts, scale);
		info.imageWidth = mmWide;
		info.imageHeight = mmHigh;
	}
	return kIOReturnSuccess;
}

// Each element is an OSData of an IODetailedTimingInformationV2 whose first reserved word is
// the mode ID the OS gave it, at or past kIODisplayModeIDReservedBase. The mode set takes the ID
// of a programmed timing of its size and rate, as the list now names it.
IOReturn ReimsGraphics::setDetailedTimings(OSArray *array)
{
	UInt32 programmed = 0;
	IOLockLock(stateLock);
	modeSet.clearProgrammed();
	for (UInt32 i = 0; array && i < array->getCount(); i++) {
		OSData *data = OSDynamicCast(OSData, array->getObject(i));
		if (!data || data->getLength() < sizeof(IODetailedTimingInformationV2))
			continue;
		IODetailedTimingInformationV2 t;
		memcpy(&t, data->getBytesNoCopy(), sizeof(t));
		IODisplayModeID id = static_cast<IODisplayModeID>(t.__reservedA[0]);
		if (!t.horizontalActive || !t.verticalActive || t.horizontalActive > kMaxDimension ||
		    t.verticalActive > kMaxDimension)
			continue;
		Mode m = {id, t.horizontalActive, t.verticalActive, refreshMhzOf(t)};
		if (modeSet.addProgrammed(id, m, t, kIODisplayModeIDReservedBase) &&
		    modeSet.deviceMode(m.width, m.height, m.refreshMhz, nullptr))
			programmed++;
	}
	modeSet.followProgrammed();
	UInt32 count = modeSet.programmedCount;
	IOLockUnlock(stateLock);
	if (array)
		setProperty(kIOFBDetailedTimingsKey, array);
	else
		removeProperty(kIOFBDetailedTimingsKey);
	IOLog("ReimsGraphics: display %u: %u programmed timings, %u of them the device's modes\n",
	      displayId, count, programmed);
	return kIOReturnSuccess;
}

// MARK: - IOFramebuffer: attributes and the display's connection

IOReturn ReimsGraphics::getAttribute(IOSelect attribute, uintptr_t *value)
{
	if (attribute == kIOHardwareCursorAttribute) {
		if (value)
			*value = 1;
		return kIOReturnSuccess;
	}
	if (attribute == kIOWindowServerActiveAttribute) {
		// WindowServer's access to the display, as it last set it (setAttribute).
		if (!value)
			return kIOReturnBadArgument;
		*value = windowServerActive;
		return kIOReturnSuccess;
	}
	return super::getAttribute(attribute, value);
}

IOReturn ReimsGraphics::setAttribute(IOSelect attribute, uintptr_t value)
{
	// The device has no power states of its own, and the framebuffer registers none (Power).
	if (attribute == kIOPowerAttribute) {
		return kIOReturnSuccess;
	}
	if (attribute == kIOWindowServerActiveAttribute) {
		// WindowServer's access to the display (a kIOWSAA_ state: CPU only, GPU only, or moving
		// between them, with or without the transactional bit, which the display pipe's
		// transactions follow): recorded, for getAttribute. The display shows the scanout, or
		// the surface the display pipe last presented, in every state.
		windowServerActive = static_cast<UInt32>(value);
		return kIOReturnSuccess;
	}
	return super::setAttribute(attribute, value);
}

IOItemCount ReimsGraphics::getConnectionCount()
{
	return 1;
}

IOReturn ReimsGraphics::getAttributeForConnection(IOIndex connectIndex, IOSelect attribute,
                                                  uintptr_t *value)
{
	if (connectIndex != 0)
		return kIOReturnBadArgument;
	switch (attribute) {
	case kConnectionEnable:
	case kConnectionCheckEnable:
		if (!value)
			return kIOReturnBadArgument;
		IOLockLock(stateLock);
		*value = connected ? 1 : 0;
		IOLockUnlock(stateLock);
		return kIOReturnSuccess;
	case kConnectionFlags:
		// Built in, so the display's density picks its default scale (RgfxDisplayIdentity.hpp).
		if (!value)
			return kIOReturnBadArgument;
		*value = kRgfxDisplayConnectionFlags;
		return kIOReturnSuccess;
	case kConnectionSupportsHLDDCSense:
		// The driver's own EDID, block by block (getDDCBlock); value may be null.
		return kIOReturnSuccess;
	case kConnectionSupportsLLDDCSense:
	case kConnectionSupportsAppleSense:
		// No I2C lines and no sense lines.
		return kIOReturnUnsupported;
	default:
		// IOFramebuffer answers the rest, the display's parameters among them
		// (kConnectionDisplayParameterCount and kConnectionDisplayParameters: its red, green and
		// blue gamma scales and its VBL multiplier), which IODisplay publishes as
		// IODisplayParameters.
		return super::getAttributeForConnection(connectIndex, attribute, value);
	}
}

IOReturn ReimsGraphics::setAttributeForConnection(IOIndex connectIndex, IOSelect attribute,
                                                  uintptr_t value)
{
	if (connectIndex != 0)
		return kIOReturnBadArgument;
	switch (attribute) {
	case kConnectionProbe:
	case kConnectionChanged:
	case kConnectionPower:
		// The modes are already the device's latest: the driver asks again
		// on every DISPLAY_CHANGED before it signals the change.
		return kIOReturnSuccess;
	default:
		return super::setAttributeForConnection(connectIndex, attribute, value);
	}
}

// MARK: - The display's EDID
// The EDID is one base block, made from the display's id, its host screen's scale and its native
// mode's size (RgfxDisplayIdentity.hpp).
bool ReimsGraphics::makeEdid(UInt32 index, UInt8 *b) const
{
	if (index > 0)
		return false;
	const Mode native = nativeMode(modeSet.current);
	rgfxDisplayEdid(b, displayId, displayScale, native.width, native.height);
	return true;
}

bool ReimsGraphics::hasDDCConnect(IOIndex connectIndex)
{
	IOLockLock(stateLock);
	bool r = connectIndex == 0 && haveDisplay && connected;
	IOLockUnlock(stateLock);
	return r;
}

// Block 1 is the base block, as IODisplay asks for it; there is no other.
IOReturn ReimsGraphics::getDDCBlock(IOIndex connectIndex, UInt32 blockNumber, IOSelect blockType,
                                    IOOptionBits options, UInt8 *data, IOByteCount *length)
{
	if (connectIndex != 0 || blockType != kIODDCBlockTypeEDID || !blockNumber || !data || !length ||
	    *length < kEdidBlockBytes)
		return kIOReturnBadArgument;
	IOLockLock(stateLock);
	bool ok = haveDisplay && makeEdid(blockNumber - 1, data);
	IOLockUnlock(stateLock);
	if (!ok)
		return kIOReturnUnsupported;
	*length = kEdidBlockBytes;
	return kIOReturnSuccess;
}

// MARK: - Power

// The framebuffer stays out of power management, as the stock framebuffer does: it registers no
// power states, so it and its AppleDisplay stay at power state 0 while the display wrangler idles
// and wakes. IOFramebuffer then never turns the display's sleep into one of the framebuffer's:
// WindowServer hears of no display sleep and takes no sleep image, and goes on presenting. The
// framebuffer hears of the display's sleep from the wrangler's own power messages instead, and the
// host's panel goes dark with it ("The display's panel", above). With IOFBDependentID published,
// IOFramebuffer counts the framebuffer usable from its start without a power driver.

// MARK: - IOFramebuffer: the hardware cursor

// IOFramebuffer converts the image into the slot as packed little-endian
// 0xAARRGGBB words, premultiplied: BGRA8 in memory, the format SET_CURSOR
// takes. IOFramebuffer calls this in its gate and is answered before the
// host is (beginCursorImage): an image the host then refuses, as of a display
// unplugged meanwhile, is not drawn in software in its place.
IOReturn ReimsGraphics::setCursorImage(void *cursorImage)
{
	if (!device || !device->ready)
		return kIOReturnNotReady;
	IOHardwareCursorDescriptor desc;
	bzero(&desc, sizeof(desc));
	desc.majorVersion = kHardwareCursorDescriptorMajorVersion;
	desc.minorVersion = kHardwareCursorDescriptorMinorVersion;
	desc.width = kCursorMax;
	desc.height = kCursorMax;
	desc.bitDepth = 32;
	IOHardwareCursorInfo info;
	bzero(&info, sizeof(info));
	info.majorVersion = kHardwareCursorInfoMajorVersion;
	info.minorVersion = kHardwareCursorInfoMinorVersion;
	info.hardwareCursorData = beginCursorImage();
	if (!info.hardwareCursorData)
		return kIOReturnNotReady;
	const bool written =
	    convertCursorImage(cursorImage, &desc, &info) && info.cursorWidth && info.cursorHeight;
	RgfxSetCursor c = {};
	c.width = info.cursorWidth;
	c.height = info.cursorHeight;
	c.hot_x = info.cursorHotSpotX;
	c.hot_y = info.cursorHotSpotY;
	endCursorImage(written, c);
	if (!written)
		return kIOReturnUnsupported;
	hotX = info.cursorHotSpotX;
	hotY = info.cursorHotSpotY;
	return kIOReturnSuccess;
}

// IOFramebuffer gives the image's top-left corner; MOVE_CURSOR takes the
// hotspot's place. The displays' rectangles that changed follow it (tellBounds).
// Never blocks: a hide, or a last move, may be followed by no other call, so a state
// that finds the ring full is kept for the work loop to post (postCursor).
IOReturn ReimsGraphics::setCursorState(SInt32 x, SInt32 y, bool visible)
{
	RgfxMoveCursor m = {};
	m.display = displayId;
	m.x = x + static_cast<SInt32>(hotX);
	m.y = y + static_cast<SInt32>(hotY);
	m.visible = visible ? 1u : 0u;
	// The move and what it left of the cursor, under the hidden cursor's lock: a look at the hidden
	// cursor posts its report under it too, so none follows a show it was read before.
	ReimsGraphics *owner = isHead() ? device : this;
	IOSimpleLock *hidden = owner->hiddenLock;
	if (hidden)
		IOSimpleLockLock(hidden);
	const bool posted = postCursor(m);
	if (hidden) {
		const UInt32 index = owner->drivenIndex(displayId);
		if (posted && index < RGFX_DISPLAYS_MAX)
			rgfxHiddenCursorPosted(&owner->hiddenCursors[index], m.x, m.y, visible,
			                       sharedCursorAt());
		IOSimpleLockUnlock(hidden);
	}
	owner->tellBounds();
	return posted ? kIOReturnSuccess : kIOReturnBusy;
}

// MARK: - IOFramebuffer: vblank and connect interrupts

// A registration starts enabled. The VBLANK events follow the vblank one:
// the work loop sends SET_VBLANK when IOFramebuffer turns it on or off.
IOReturn ReimsGraphics::registerForInterruptType(IOSelect interruptType, IOFBInterruptProc proc,
                                                 OSObject *target, void *ref, void **interruptRef)
{
	Interrupt *i = interruptType == kIOFBVBLInterruptType       ? &vblank
	               : interruptType == kIOFBConnectInterruptType ? &connect
	                                                            : nullptr;
	if (!i)
		return kIOReturnUnsupported;
	IOSimpleLockLock(interruptLock);
	*i = {proc, target, ref, true};
	if (i == &vblank)
		vblankWanted = true;
	IOSimpleLockUnlock(interruptLock);
	if (interruptRef)
		*interruptRef = i;
	kickWorkLoop();
	return kIOReturnSuccess;
}

IOReturn ReimsGraphics::unregisterInterrupt(void *interruptRef)
{
	if (interruptRef != &vblank && interruptRef != &connect)
		return kIOReturnBadArgument;
	Interrupt *i = static_cast<Interrupt *>(interruptRef);
	IOSimpleLockLock(interruptLock);
	*i = {};
	if (i == &vblank)
		vblankWanted = false;
	IOSimpleLockUnlock(interruptLock);
	kickWorkLoop();
	return kIOReturnSuccess;
}

IOReturn ReimsGraphics::setInterruptState(void *interruptRef, UInt32 state)
{
	if (interruptRef != &vblank && interruptRef != &connect)
		return kIOReturnBadArgument;
	Interrupt *i = static_cast<Interrupt *>(interruptRef);
	IOSimpleLockLock(interruptLock);
	i->enabled = state == kEnabledInterruptState;
	if (i == &vblank)
		vblankWanted = i->enabled && i->proc;
	IOSimpleLockUnlock(interruptLock);
	kickWorkLoop();
	return kIOReturnSuccess;
}
#endif

// MARK: - The display pipe

ReimsGraphics::Present ReimsGraphics::makePresent(UInt32 surfaceId, UInt32 transactionId,
                                                  UInt32 flags) const
{
	static_assert(__builtin_offsetof(Present, gen) == RGFX_PRESENT_SURFACE_GEN_OFFSET,
	              "the generation follows the present");
	Present p = {};
	p.present.display = displayId;
	p.present.iosurface_id = surfaceId;
	p.present.transaction_id = transactionId;
	p.present.flags = flags;
	// A surface whose GPU copy is the host's device cache carries its CPU generation, so the
	// display shows what the CPU wrote under its read-write locks too.
	p.cached = !(flags & RGFX_PRESENT_KEEP) && rgfxSurfaceCacheGeneration(surfaceId, &p.gen.cpu_gen);
	return p;
}

bool ReimsGraphics::sendPresent(const Present &p, UInt64 *seqno)
{
	const bool kept = (p.present.flags & RGFX_PRESENT_KEEP) != 0;
	// Until the boot screen is cleared, a surface's present takes the clear's seqno, written
	// before the host can answer it (handleEvent).
	UInt64 *clearsBootScreen =
	    !isHead() && !kept && p.present.iosurface_id != 0 &&
	            !__atomic_load_n(&bootScreenCleared, __ATOMIC_ACQUIRE)
	        ? &bootScreenSeqno
	        : nullptr;
	if (!tryPost(RGFX_CMD_PRESENT_SURFACE, &p,
	             p.cached ? RGFX_PRESENT_SURFACE_GEN_OFFSET + sizeof(p.gen) : sizeof(p.present),
	             seqno, clearsBootScreen))
		return false;
	if (!kept) {
		IOSimpleLockLock(interruptLock);
		pipes.shows(p.present.iosurface_id);
		IOSimpleLockUnlock(interruptLock);
	}
	return true;
}

IOReturn ReimsGraphics::postPresent(UInt32 surfaceId, UInt32 transactionId, UInt32 flags,
                                   UInt64 *seqno)
{
	// Never waits for room: the caller does, with its lock let go (waitForRoom).
	if (sendPresent(makePresent(surfaceId, transactionId, flags), seqno))
		return kIOReturnSuccess;
	return device && device->ready ? kIOReturnNoSpace : kIOReturnNotReady;
}

#if defined(__arm64e__)
IOReturn ReimsGraphics::presentOrKeep(UInt32 surfaceId, UInt32 transactionId, bool *kept)
{
	*kept = false;
	if (!device || !device->ready)
		return kIOReturnNotReady;
	const Present p = makePresent(surfaceId, transactionId, 0);
	IOSimpleLockLock(device->keptLock);
	if (!rgfxPostOrKeep(keptPresent, p, [this](const Present &m) {
		    return sendPresent(m, &mobilePresentSeqno);
	    })) {
		*kept = true;
		// An older present's answer is not this one's.
		__atomic_store_n(&mobilePresentSeqno, 0, __ATOMIC_RELEASE);
	}
	IOSimpleLockUnlock(device->keptLock);
	if (*kept)
		kickWorkLoop();
	return kIOReturnSuccess;
}
#endif

IOReturn ReimsGraphics::postDisplayColor(UInt32 transactionId, UInt32 stage, UInt32 count,
                                         const UInt8 *entries)
{
	static_assert(kRgfxColorPartMax <= kLifecycleMessageMax, "a part fits a control message");
	UInt8 *part = static_cast<UInt8 *>(IOMalloc(kRgfxColorPartMax));
	if (!part)
		return kIOReturnNoMemory;
	IOReturn r = kIOReturnSuccess;
	const UInt32 parts = rgfxColorPartCount(count);
	for (UInt32 k = 0; k < parts && r == kIOReturnSuccess; k++) {
		const UInt32 size =
		    rgfxColorPart(part, displayId, transactionId, stage, count, entries, k);
		r = post(RGFX_CMD_DISPLAY_COLOR, part, size, nullptr);
	}
	IOFree(part, kRgfxColorPartMax);
	return r;
}

bool ReimsGraphics::addPipe(OSObject *client, PipeVblankHook vblankHook, PipePresentHook presentHook)
{
	if (!client)
		return false;
	// Retained before it is published; let go again where it was held already or has no room.
	client->retain();
	IOSimpleLockLock(interruptLock);
	bool already = pipes.holds(client);
	bool held = already || pipes.add(client);
	if (held) {
		pipeVblankHook = vblankHook;
		pipePresentHook = presentHook;
	}
	IOSimpleLockUnlock(interruptLock);
	if (already || !held)
		client->release();
	return held;
}

void ReimsGraphics::removePipe(OSObject *client)
{
	bool showScanout = false;
	IOSimpleLockLock(interruptLock);
	bool held = pipes.remove(client, &showScanout);
	IOSimpleLockUnlock(interruptLock);
	if (!held)
		return;
	client->release();
	if (showScanout) {
		// The last client went with a surface shown: the scanout again, so whatever draws into
		// it next is seen, and black till then: the boot screen was cleared at the first
		// surface's present (clearBootScreen). Its answer goes to no client. It comes between no
		// transaction's colour and present (lockPresents).
		RgfxPresentSurface p = {};
		p.display = displayId;
		lockPresents();
		IOReturn r = post(RGFX_CMD_PRESENT_SURFACE, &p, sizeof(p), nullptr);
		unlockPresents();
		if (r != kIOReturnSuccess)
			IOLog("ReimsGraphics: the last display pipe client went; PRESENT_SURFACE 0 not sent: "
			      "0x%x\n", r);
	}
	kickWorkLoop();
}

void ReimsGraphics::setQueueInterrupt(OSObject *target, QueueInterruptHook hook,
                                      QueueInterruptHook filter)
{
	if (!hook)
		target = nullptr;
	if (target)
		target->retain();
	// The filter holds no reference of its own: it lets go of the old target before the
	// reference below goes.
	if (queueFilterLock) {
		IOInterruptState is = IOSimpleLockLockDisableInterrupt(queueFilterLock);
		queueFilterTarget = target;
		queueFilter = target ? filter : nullptr;
		IOSimpleLockUnlockEnableInterrupt(queueFilterLock, is);
	}
	IOSimpleLockLock(interruptLock);
	OSObject *old = queueTarget;
	queueTarget = target;
	queueHook = target ? hook : nullptr;
	IOSimpleLockUnlock(interruptLock);
	if (old)
		old->release();
}

void ReimsGraphics::setReleaseAnswer(OSObject *target, ReleaseAnswerHook hook)
{
	if (!hook)
		target = nullptr;
	if (target)
		target->retain();
	IOSimpleLockLock(interruptLock);
	OSObject *old = releaseTarget;
	releaseTarget = target;
	releaseHook = target ? hook : nullptr;
	IOSimpleLockUnlock(interruptLock);
	if (old)
		old->release();
}

IOReturn ReimsGraphics::postAnswered(UInt32 type, const void *message, UInt32 size,
                                     UInt64 *waiterSeqno)
{
	return post(type, message, size, nullptr, waiterSeqno);
}

IOReturn ReimsGraphics::postReleases(const RgfxBlockRelease *releases, UInt32 count,
                                     UInt64 *const *waiterSeqnos, UInt32 *posted)
{
	static_assert(sizeof(RgfxBlockRelease) % kMsgAlign == 0 &&
	                  sizeof(RgfxBlockRelease) <= kLifecycleMessageMax,
	              "a release is not a whole message");
	return postRun(RGFX_CMD_BLOCK_RELEASE, releases, sizeof(*releases), count, waiterSeqnos,
	               posted);
}

UInt32 ReimsGraphics::memoryRoom() const
{
	return rings ? load32(rings + RGFX_CONTROL_SUBMIT_OFFSET + kRingMemoryRoom) : 0;
}

IOReturn ReimsGraphics::postRun(UInt32 type, const void *messages, UInt32 size, UInt32 count,
                                UInt64 *const *waiterSeqnos, UInt32 *posted)
{
	*posted = 0;
	const UInt8 *bytes = static_cast<const UInt8 *>(messages);
	// Each message's type and size, the run's or, with `type` 0, its own header's.
	auto at = [&](size_t offset, UInt32 *t, UInt32 *n) {
		*t = type;
		*n = size;
		if (type == 0) {
			RgfxMsgHeader h;
			memcpy(&h, bytes + offset, sizeof(h));
			*t = h.type;
			*n = h.size;
		}
	};
	size_t length = 0;
	for (UInt32 i = 0; i < count; i++) {
		UInt32 t = 0, n = 0;
		at(length, &t, &n);
		if (n < kHeaderBytes || n % kMsgAlign || n > kLifecycleMessageMax)
			return kIOReturnBadArgument;
		length += n;
	}
	uint64_t deadline = 0;
	clock_interval_to_deadline(kPostTimeoutMs, kMillisecondScale, &deadline);
	// As many as fit, under one hold of the ring's lock and with one doorbell at most: whether
	// all are posted. `next` is where the first not yet posted lies.
	size_t next = 0;
	auto look = [&]() {
		if (*posted == count)
			return true;
		if (!ready)
			return false;
		UInt32 n = 0;
		IOSimpleLockLock(submitLock);
		while (*posted + n < count) {
			UInt32 t = 0, m = 0;
			at(next, &t, &m);
			if (!writeLocked(t, bytes + next, m, nullptr,
			                 waiterSeqnos ? waiterSeqnos[*posted + n] : nullptr))
				break;
			next += m;
			n++;
		}
		const bool bell = n && publishLocked();
		IOSimpleLockUnlock(submitLock);
		if (bell)
			ringControl();
		*posted += n;
		return *posted == count;
	};
	if (rgfxRingRoomPost([&] { return roomMark(); }, look,
	                     [&] {
		                     if (!ready)
			                     return false;
		                     askForRoom();
		                     return true;
	                     },
	                     [&](UInt64 mark) { return waitForRoom(mark, deadline); }))
		return kIOReturnSuccess;
	if (!ready)
		return kIOReturnNotReady;
	UInt32 t = 0, m = 0;
	at(next, &t, &m);
	static char site;
	if (rgfxFirstCalls(&site, t, 1))
		IOLog("ReimsGraphics: command %u: the control ring stayed full\n", t);
	return kIOReturnTimeout;
}

void ReimsGraphics::setPipeVblankEnabled(OSObject *client, bool enabled)
{
	IOSimpleLockLock(interruptLock);
	pipes.setVblank(client, enabled);
	IOSimpleLockUnlock(interruptLock);
	kickWorkLoop();
}
