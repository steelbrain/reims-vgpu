/*
 * RgfxReplyReader: the guest's end of a host-to-guest completion ring — the consumer
 * mirror of the host producer in crates/reims-vgpu-graphics/src/ring.rs (Producer) and
 * crates/reims-vgpu-graphics/src/device.rs (ControlCompletionPoster). It reads the host's
 * reply messages off the ring and dispatches each to the wrapper that is waiting on
 * it:
 *   - RGFX_EVT_CB_SUBMITTED (RgfxCbSubmitted) -> the command buffer whose submission
 *     seqno it carries, which asked for it: it is submitted, and commitAndWaitUntilSubmitted
 *     returns;
 *   - RGFX_EVT_CB_SCHEDULED (RgfxCbScheduled) -> the command buffer whose submission
 *     seqno it carries: it is scheduled, its scheduled handlers fire, a waiter wakes;
 *   - RGFX_EVT_CB_COMPLETE (RgfxCbComplete) -> the command buffer whose submission
 *     seqno it carries: its completed handlers fire, its status flips, a waiter wakes;
 *   - RGFX_EVT_PIPELINE_REFLECTION (RgfxPipelineReflection) -> the pipeline-state
 *     wrapper whose create seqno it carries: the wrapper's reflection fills;
 *   - RGFX_EVT_EVENT_SIGNALLED (RgfxEventSignalled) -> the shared-event wrapper named
 *     by its obj_id: its value mirror updates and its listeners fire. The host posts it
 *     on the completion ring of the queue whose command buffer signalled the event, ahead
 *     of that buffer's CB_COMPLETE; a queue's reader hands it to the device's
 *     (setEventsTo), where the process's shared events listen.
 * Every other message type (the control-command answers RGFX_EVT_COMPLETE / DISPLAYS /
 * VBLANK, which the control path owns) is skipped. The three reply structs' byte
 * layout is the committed wire header's; the host builders this mirrors are
 * crates/reims-vgpu/src/graphics/completion.rs (cb_complete / cb_failed) and
 * decode/mod.rs (render_reflection / compute_reflection / emit_pipeline_refused).
 *
 * ONE READER PER QUEUE. Each command queue has a completion ring of its own, which the
 * host posts its command buffers' completions on, and a reader over it; the device's
 * ringless reader takes the replies the kext hands back from the control ring (deliver).
 *
 * DRIVEN BY THE COMPLETION THREAD. The read is `pump()` (alias `drainReplies()`). The
 * process's completion thread (RgfxCompletionThread) drives each queue's reader: it
 * pumps, arms the ring (armAndCheck: `armed` set, so the host raises the vector for its
 * next completion) and sleeps in the kext until the vector shows a record for it. While
 * a reader is driven() the thread is its only consumer; an undriven one (no thread, or
 * its thread was destroyed) is pumped by the waiters in waitUntilCompleted. A command buffer's
 * handlers registered here hand its records on to its queue's completion queue
 * (RgfxCommandObjects.h, COMPLETION), so what runs on the pumping thread is short. The
 * reader is testable off the guest by feeding ring bytes and calling pump().
 *
 * STOPPED WITH THE DEVICE. Where the thread's wait ends because the kext closed the process's
 * completions (the device's stop, or the context's release), no record comes any more, and the
 * kext takes the context's window, where the ring lies, out of the process. The thread then
 * stops the reader (stop): the ring is read no more, and every command buffer still awaited
 * fails, as a GPU recovery's victim does, so no wait for one waits for good.
 *
 * THREADING. Registration (the expect / addEventListener calls) runs on the app's threads while
 * the completion thread pumps; one lock guards the registries and the consume cursor. A
 * matched handler is moved out and invoked after the lock is released, so a handler
 * may register again or release the wrapper without re-entering the lock. One consumer
 * at a time runs the handlers, so they run in ring order.
 *
 * Our own C++; depends only on the committed wire header. The handlers are supplied
 * by the ObjC++ wrappers (which capture their Metal object), so this file names no
 * Metal SPI.
 */

#ifndef RGFX_REPLY_READER_HPP_
#define RGFX_REPLY_READER_HPP_

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "RgfxCompletionThread.hpp"
#include "RgfxRingRoomEvents.hpp"
#include "reims_graphics_wire.h"

/// A pipeline create's answer: its RGFX_EVT_PIPELINE_REFLECTION record, and the mesh stages'
/// limits a made mesh render pipeline's answer carries after it
/// (RGFX_PIPELINE_REFLECTION_MESH_OFFSET), zeros where the answer carries none.
struct RgfxPipelineReply : RgfxPipelineReflection {
	RgfxMeshPipelineReflection mesh;
	/// Whether the answer carried the mesh stages' limits.
	bool hasMesh;

	/// The answer of the `size` bytes at `message`, a whole RGFX_EVT_PIPELINE_REFLECTION of at
	/// least sizeof(RgfxPipelineReflection) bytes; the limits where it holds them.
	static RgfxPipelineReply of(const void *message, uint32_t size);
};

class RgfxReplyReader {
public:
	/// A command buffer's completion handler, invoked once with the whole message.
	typedef std::function<void(const RgfxCbComplete &)> CompletionHandler;
	/// A command buffer's scheduled handler, invoked once with the whole message.
	typedef std::function<void(const RgfxCbScheduled &)> ScheduledHandler;
	/// A command buffer's submitted handler, invoked once with the whole message.
	typedef std::function<void(const RgfxCbSubmitted &)> SubmittedHandler;
	/// A pipeline create's reflection handler, invoked once with the whole message.
	typedef std::function<void(const RgfxPipelineReply &)> ReflectionHandler;
	/// A shared event's listener, invoked on every EVENT_SIGNALLED for its obj_id.
	typedef std::function<void(const RgfxEventSignalled &)> EventHandler;

	/// A reader over the completion ring whose header is at `ring_base`, with a byte
	/// ring of `data_size` bytes (a power of two) right after the header. The ring is
	/// host-to-guest: the host produces, this consumes.
	RgfxReplyReader(volatile uint8_t *ring_base, uint32_t data_size);

	/// A reader with no ring: the replies the kext hands back from the control ring
	/// (deliver), for the process's object lifecycle. pump() reads nothing.
	RgfxReplyReader();

	/// Dispatches one reply the kext handed back (a whole message): a pipeline create's
	/// RGFX_EVT_PIPELINE_REFLECTION, which arrives before its wrapper registers, so one
	/// with no handler yet is kept and handed to the expectReflection that registers for
	/// its seqno. Other types are ignored.
	void deliver(const void *message, uint32_t size);

	/// Registers `handler` for the command buffer submitted at `seqno`; fired once,
	/// when its RGFX_EVT_CB_COMPLETE arrives, then removed. A second registration for
	/// the same seqno replaces the first.
	void expectCompletion(uint64_t seqno, CompletionHandler handler);

	/// Registers `handler` for the command buffer submitted at `seqno`; fired once, when its
	/// RGFX_EVT_CB_SCHEDULED arrives, then removed. Its RGFX_EVT_CB_COMPLETE removes it unfired
	/// (the host posts no CB_SCHEDULED for a buffer it could not carry out): the completion
	/// stands for both.
	void expectScheduled(uint64_t seqno, ScheduledHandler handler);

	/// Registers `handler` for the command buffer submitted at `seqno`, which asked for its
	/// submission (RGFX_OP_SUBMITTED); fired once, when its RGFX_EVT_CB_SUBMITTED arrives, then
	/// removed. Its RGFX_EVT_CB_SCHEDULED or RGFX_EVT_CB_COMPLETE removes it unfired: the host
	/// posts CB_SUBMITTED ahead of both, and none for a buffer it could not take.
	void expectSubmitted(uint64_t seqno, SubmittedHandler handler);

	/// Removes, unfired, what expectCompletion, expectScheduled and expectSubmitted registered for
	/// `seqno`: a command buffer taken off its ring before the host saw it, whose seqno the next
	/// buffer on the ring takes (RgfxRingWriter::tryPost's `via`).
	void forget(uint64_t seqno);

	/// Registers `handler` for the pipeline created at `seqno`; fired once, when its
	/// RGFX_EVT_PIPELINE_REFLECTION arrives, then removed.
	void expectReflection(uint64_t seqno, ReflectionHandler handler);

	/// Registers `handler` for the shared event `obj_id`; fired on every
	/// RGFX_EVT_EVENT_SIGNALLED for it until removed. Returns a token for removal.
	uint64_t addEventListener(uint64_t obj_id, EventHandler handler);

	/// Removes the event listener `token` (addEventListener's return). A token that
	/// is not registered is ignored.
	void removeEventListener(uint64_t token);

	/// Hands every RGFX_EVT_EVENT_SIGNALLED this reader reads to `events` (signalled)
	/// instead of this reader's own listeners: a queue's reader, to the device's.
	/// `events` outlives this reader, as the process's device does its queues.
	void setEventsTo(RgfxReplyReader *events);

	/// Fires this reader's listeners for `msg`'s shared event, in registration order.
	void signalled(const RgfxEventSignalled &msg);

	/// Around the import of another process's shared event, from before the ask to after its
	/// listener's registration. The host signals the event's id from the import on, ahead of the
	/// listener: meanwhile a signal of an id with no listener is kept, and addEventListener hands
	/// it over, the highest where there were several, as an event's value only rises.
	void beginEventImport();
	void endEventImport();

	/// Hands each RGFX_EVT_SUBMIT_ROOM this reader reads to `room` (arrived): a queue's reader,
	/// to its submission ring's writer (RgfxRingWriter::setRoomEvents).
	void setRoomEvents(std::shared_ptr<RgfxRingRoomEvents> room);

	/// Reads every message the host has published and not yet consumed, dispatches
	/// each to its handler, and publishes the consumer count so the host sees the
	/// room freed. Returns how many messages it dispatched (pads and unmatched or
	/// skipped types do not count). Stops early, publishing what it took, on a
	/// malformed message size (a broken ring). Once stopped (stop), it reads nothing and fails
	/// every completion expected, returning how many.
	uint32_t pump();

	/// Alias for pump() (the device's boot-thread name).
	uint32_t drainReplies() { return pump(); }

	/// Arms the ring (its `armed` set to 1, so the host raises the vector with its next
	/// completion), then, after a full fence, whether the host published records this has
	/// not taken: true means pump again before sleeping. False for a ringless reader.
	/// A ring armed by an earlier call that found nothing, whose `producer` has not moved
	/// since, is armed still, as the host clears `armed` only as it publishes a record: then
	/// only `producer` is read, as the region's header is uncached memory to the guest under
	/// xnu's PAT and a store there costs more than a load (RgfxRegion.hpp).
	bool armAndCheck();

	/// Whether the ring holds, among the records not yet taken, the host's word that the command
	/// buffer submitted at `seqno` is submitted: its RGFX_EVT_CB_SUBMITTED, or the CB_SCHEDULED
	/// or CB_COMPLETE that stands for one. Reads at most kLookRecords records past the consumer
	/// count and takes none, so the ring's consumer still takes each in ring order and runs its
	/// handler. A host that answers a buffer on its doorbell's thread has posted the record
	/// before the doorbell write returns, so the thread that posted the buffer finds it here
	/// with no wake of the completion thread (RgfxCmdBuffer's rgfxPost).
	bool holdsSubmitted(uint64_t seqno);

	/// Whether the ring holds, among the records not yet taken, the host's word that the command
	/// buffer submitted at `seqno` is scheduled: its RGFX_EVT_CB_SCHEDULED, or the CB_COMPLETE
	/// that stands for one. Reads as holdsSubmitted reads.
	bool holdsScheduled(uint64_t seqno);

	/// The most records holdsSubmitted reads.
	static constexpr uint32_t kLookRecords = 64;

	/// Where the host's word that the buffer submitted at `seqno` is submitted stands, for a
	/// thread that waits for it (RgfxCmdBuffer's rgfxWaitFor): on the ring and not yet taken
	/// (holdsSubmitted), taken already (its registration is gone: its handler has run or runs
	/// on the taking thread), or still to come.
	enum SubmittedLook { kSubmittedOnRing, kSubmittedTaken, kSubmittedToCome };

	/// Where the word for `seqno` stands (SubmittedLook), the registration and the ring read
	/// under one hold of the lock, so the consumer's take falls on one side of the look.
	SubmittedLook lookSubmitted(uint64_t seqno);

	/// The kext's wait the completion thread that drives this reader sleeps in, its context, and
	/// the wake count the thread sleeps at (RgfxCompletionThread::kAwake while it does not):
	/// a thread that waits for a buffer's submission sleeps in the wait too, as the vector's
	/// filter wakes every waiter of the process, but only beside the thread asleep at the count
	/// it knows, so a record the thread takes has woken it as well
	/// (RgfxCompletionThread.hpp). Given by the thread as it adds the reader, before the
	/// reader is driven; none for a reader no thread drives.
	struct KextWait {
		RgfxCompletionThread::WaitFn wait = nullptr;
		void *context = nullptr;
		std::shared_ptr<const std::atomic<uint64_t>> asleepAt;
	};
	void setKextWait(KextWait wait)
	{
		std::lock_guard<std::mutex> guard(m_lock);
		m_kextWait = std::move(wait);
	}
	KextWait kextWait()
	{
		std::lock_guard<std::mutex> guard(m_lock);
		return m_kextWait;
	}

	/// Stops reading the ring for good: pump() and armAndCheck() touch it no more, so its
	/// block can go back to the region (the queue's end) though the completion thread still
	/// holds the reader.
	void close();

	/// The device stopped: the kext closed the process's completions (the device's stop, or the
	/// context's release), which ended the completion thread's wait. No record comes any more, and
	/// the ring may be gone from the process (the kext takes the context's window away at the
	/// release), so the ring is read no more, as after close(); and every command buffer still
	/// awaited fails: its completion handler is handed a CB_COMPLETE of status RGFX_CB_INTERNAL
	/// and error kStoppedError, in seqno order, and its scheduled and submitted handlers are let
	/// go unrun (the completion stands for them). A completion expected after the stop fails at
	/// the next pump(), which reads nothing. Its room events (setRoomEvents) stop too, so a post
	/// waiting for room on the queue's submission ring ends. Called by the completion thread
	/// (RgfxCompletionThread).
	void stop();

	/// Whether stop() was called.
	bool stopped() const { return m_stopped.load(std::memory_order_acquire); }

	/// The error a command buffer the device's stop failed carries: MTLCommandBufferErrorInternal,
	/// as a GPU recovery's victim's, the bundle's answer for work the stopped device never took.
	static constexpr uint32_t kStoppedError = 1;

	/// Whether the completion thread drives this reader (it is then the only consumer).
	void setDriven(bool driven) { m_driven.store(driven, std::memory_order_release); }
	bool driven() const { return m_driven.load(std::memory_order_acquire); }
	/// Whether the reader reads a ring (the device's lifecycle reader reads none).
	bool hasRing() const { return m_header != nullptr; }

	/// Whether a completion / scheduling / submission / reflection is still awaited for
	/// `seqno` (tests).
	bool awaitingCompletion(uint64_t seqno);
	bool awaitingScheduled(uint64_t seqno);
	bool awaitingSubmitted(uint64_t seqno);
	bool awaitingReflection(uint64_t seqno);

private:
	/// holdsSubmitted (`submitted`) or holdsScheduled: the record of `seqno` among the records not
	/// yet taken.
	bool holds(uint64_t seqno, bool submitted);

	/// holds's read of the ring, with the lock held.
	bool holdsLocked(uint64_t seqno, bool submitted);

	/// One event listener: its obj_id and its handler, kept by token.
	struct EventListener {
		uint64_t obj_id;
		EventHandler handler;
	};

	/// The handlers listening for `obj_id`, in registration order. Called with the lock held.
	std::vector<EventHandler> listenersOf(uint64_t obj_id);

	/// Once stopped: adds to `calls` each expected completion's failure (stop), in seqno order,
	/// and lets the scheduled and submitted handlers go; true. False where not stopped.
	bool failExpected(std::vector<std::function<void()>> *calls);

	volatile uint8_t *m_header;
	volatile uint8_t *m_data;
	uint32_t m_dataSize;
	uint32_t m_mask;

	std::mutex m_lock;
	uint64_t m_consumed; // the guest's count: what it has taken
	// The count at which an armAndCheck() that found nothing left the ring armed (kNotArmed:
	// none did since a record came), so the next one need not arm it again (armAndCheck).
	static constexpr uint64_t kNotArmed = ~0ull;
	uint64_t m_armedAt = kNotArmed;
	bool m_closed = false; // close() or stop(): the ring is not read again
	std::atomic<bool> m_stopped{false}; // stop(), set under m_lock
	std::atomic<bool> m_driven{false};
	KextWait m_kextWait; // setKextWait, under m_lock

	std::unordered_map<uint64_t, CompletionHandler> m_completions;
	std::unordered_map<uint64_t, ScheduledHandler> m_scheduled;
	std::unordered_map<uint64_t, SubmittedHandler> m_submitted;
	std::unordered_map<uint64_t, ReflectionHandler> m_reflections;
	std::unordered_map<uint64_t, RgfxPipelineReply> m_earlyReflections;
	std::unordered_map<uint64_t, EventListener> m_eventListeners;
	uint32_t m_eventImports = 0; // beginEventImport's under way
	std::unordered_map<uint64_t, RgfxEventSignalled> m_unheardSignals; // by obj_id, while any is
	uint64_t m_nextToken;
	RgfxReplyReader *m_eventsTo = nullptr; // setEventsTo: borrowed
	std::shared_ptr<RgfxRingRoomEvents> m_room; // setRoomEvents'

};

#endif // RGFX_REPLY_READER_HPP_
