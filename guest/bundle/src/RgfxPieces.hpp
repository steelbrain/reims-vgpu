/*
 * RgfxPieces: a command queue's command buffers whose first ops go to the host before they are
 * committed (docs/graphics-kext/design.md, "A command buffer in pieces"). Where the kext took
 * RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES, a buffer's builder (RgfxEncoder) hands on every
 * kPieceOps bytes of its op stream as a COMMAND_BUFFER_PIECE, in a region block its ring names, and
 * the host records them while the app still encodes. The commit's message then holds the ops after
 * them, and PIECES_BEFORE counts theirs. A buffer whose ops are fewer sends none, and its message
 * is what it is without the feature. Nor does one of a queue whose GPU work the app's thread does
 * not wait for (RgfxQueueWaits): nothing of the app's would come sooner.
 */

#ifndef RGFX_PIECES_HPP_
#define RGFX_PIECES_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "RgfxEncoder.hpp"
#include "reims_graphics_wire.h"

/// Whether the `n` bytes of whole ops at `ops` may go in a piece: a render encoder's framing
/// and its ops, but for the draws of an indirect command buffer's commands, which the host
/// reads as they stand at the commit. The host's own rule is
/// crates/reims-vgpu/src/graphics/decode/early.rs's.
bool rgfxPieceTakes(const uint8_t *ops, size_t n);

/// The pieces of one queue's buffers. One buffer at a time sends them, as the host records one a
/// queue; the others' ops go at their commits. Locked: a queue's buffers are encoded, committed and
/// let go of on any thread. Nothing here waits: where the ring is full or the region has no block,
/// the buffer sends no more pieces, and its commit carries the rest.
class RgfxPieces {
public:
	/// The bytes of ops a builder gathers before it sends them.
	static constexpr size_t kPieceOps = 32 * 1024;
	/// The most bytes of ops a buffer sends in pieces; the rest goes at its commit. With one buffer
	/// open at a time, half of what the host takes from a queue.
	static constexpr uint64_t kBufferOps = 8 * 1024 * 1024;
	static_assert(kBufferOps <= RGFX_PIECED_BYTES_MAX / 2, "below the host's bound");

	/// The pieces of the buffers of the queue whose submission ring `ring` is (borrowed, as a
	/// builder's), in blocks of `blocks`. `live` is whether the device still takes the ring, which
	/// nothing touches once it has stopped; `ready` has the control ring take what a piece may
	/// name, the creates held to go together, as a commit does: false where the kext refused one.
	RgfxPieces(RgfxRingWriter &ring, std::shared_ptr<RgfxMessageBlocks> blocks,
	           std::function<bool()> live, std::function<bool()> ready);
	/// Gives back the blocks no buffer took (leave).
	~RgfxPieces();
	RgfxPieces(const RgfxPieces &) = delete;
	RgfxPieces &operator=(const RgfxPieces &) = delete;

	/// Whether a buffer may send pieces from now, until ended or abandon: none of the queue's
	/// others does, and the host has every ABANDONED owed.
	bool begin();
	/// Sends the `n` bytes of whole ops at `ops`, which follow the `before` bytes `cb` sent, in a
	/// block of `held`, the buffer's until it completes, whose last one is `*filled` bytes full:
	/// whether they are on the ring. A block with no room for them is followed by another, of the
	/// `hint`, the queue's guess of a buffer's size, less what was sent.
	bool send(RgfxObjId cb, uint64_t before, const uint8_t *ops, size_t n, uint64_t hint,
	          std::vector<RgfxMessageBlock> &held, uint64_t *filled);
	/// The buffer that sent pieces is on its ring, or sent none after all.
	void ended();
	/// Buffer `cb`, which sent pieces, will not be committed: tells the host
	/// (RGFX_PIECE_ABANDONED), now or, where the ring is full, before the next pieces.
	void abandon(RgfxObjId cb);

	/// Takes `blocks`, those of a buffer that never went on the ring: the host may still have to
	/// read them, until a buffer posted after them completes (takeLeft).
	void leave(std::vector<RgfxMessageBlock> &&blocks);
	/// Adds the blocks left (leave) to `blocks`, those a buffer about to be posted gives back as it
	/// completes. One atomic load where none is.
	void takeLeft(std::vector<RgfxMessageBlock> &blocks);

private:
	/// Posts the ABANDONED of `cb`: whether it is on the ring, or never needs to be.
	bool postAbandoned(RgfxObjId cb);

	RgfxRingWriter &m_ring;
	const std::shared_ptr<RgfxMessageBlocks> m_blocks;
	const std::function<bool()> m_live;
	const std::function<bool()> m_ready;

	std::mutex m_lock;
	bool m_open = false;            // a buffer sends pieces
	std::vector<RgfxObjId> m_owed;  // the ABANDONED the full ring did not take
	std::vector<RgfxMessageBlock> m_left;
	std::atomic<bool> m_anyLeft{false};
};

/// Whether the app lately waited for the GPU work of a queue, as a game does that reads its
/// visibility queries behind their flush: only then do pieces give the app its next step sooner,
/// and each costs the thread that encodes a copy, a doorbell and the cache the host's walk beside
/// it takes: 0.05 ms a frame of 3.5 buffers (measured: an OpenGL game that waits for nothing, a
/// 26.7.2 guest on a Radeon 780M host).
///
/// It waited where, between the return of a buffer's commit and the making of the queue's next one
/// on the same thread, the host finished a buffer of the queue, the thread slept kWaitNs or more
/// and longer than it ran, and it went on within kWakeNs of the latest completion. A thread that
/// sleeps for something else goes on at any time after one: the same game slept 1 ms for the window
/// server's answer after 1 buffer in 26, with a completion inside, and half of those went on too
/// late.
class RgfxQueueWaits {
public:
	/// The shortest sleep that counts, and the most of one.
	static constexpr uint64_t kWaitNs = 100000;
	static constexpr uint64_t kMostNs = 8000000;
	/// How long a completion takes to wake the thread that waits for it, at most.
	static constexpr uint64_t kWakeNs = 200000;
	/// The least a queue's buffers wait on average for the next ones to send pieces: three times what
	/// the pieces cost a buffer. The game above waits 1.3 ms a frame of 9 buffers at its ultra
	/// settings, where its scene asks for visibility, and the sleeps that count at normal ones come
	/// to 15 us a buffer.
	static constexpr uint64_t kWorthNs = 40000;
	/// About how many buffers the average is over.
	static constexpr uint64_t kLately = 64;

	/// A thread and what its clocks read, in nanoseconds.
	struct Now {
		uint64_t thread = 0;
		uint64_t wall = 0;
		uint64_t ran = 0; // its CPU time, to the microsecond
	};
	/// The calling thread's. Its CPU time comes from thread_info, a Mach call, and not from
	/// CLOCK_THREAD_CPUTIME_ID: that clock's system call, thread_selfusage, is not on the list of
	/// macOS 11's WebContent sandbox, which kills the process at it, so no web page was drawn, nor
	/// on 13's and later ones' or the GPU process's, where it fails (RgfxFiles.hpp). thread_info is
	/// on each list of Mach calls those profiles have, and costs 0.46 us a call where the clock
	/// costs 0.10 (measured: macOS 27.0.1, an M3 Max), twice a command buffer. Where it is refused
	/// all the same, the thread counts as never asleep, and its queue sends no pieces.
	static Now now();
	/// The clock of Now's `wall`.
	static uint64_t wall();
	/// The clock of Now's `ran`, for a thread whose `wall` reads `at`.
	static uint64_t ran(uint64_t at);

	/// A buffer's commit is about to return on `at.thread`.
	void committed(const Now &at);
	/// The host finished a buffer, taken at `wall`.
	void completes(uint64_t wall);
	/// A buffer is about to be made on `thread`, whose clock reads `wall`: whether it sends pieces.
	/// `ran` answers the thread's CPU time as `wall` reads, and is called, with no lock held, only
	/// where the thread may have waited: a buffer finished since its commit returned kWaitNs or
	/// more ago. Few makes are that (a renderer goes on encoding at once), so most of a frame's
	/// buffers cost one thread_info and not two.
	bool makes(uint64_t thread, uint64_t wall, uint64_t (*ran)(uint64_t wall));
	/// The calling thread makes it now.
	bool makes();

private:
	std::mutex m_lock;
	Now m_left;                   // as the latest commit returned; thread 0 once looked at
	uint64_t m_completed = 0;     // the buffers finished
	uint64_t m_completedThen = 0; // as the latest commit returned
	uint64_t m_completedAt = 0;   // the latest's time
	uint64_t m_mean = 0;          // the waits' time a buffer, in nanoseconds
};

#endif // RGFX_PIECES_HPP_
