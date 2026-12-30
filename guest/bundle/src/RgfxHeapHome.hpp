/*
 * RgfxHeapHome: where a Shared heap's bytes lie on a device whose GPU has memory of its own (it
 * answers hasUnifiedMemory NO): in the block of the Shared pool the heap was made over, which the
 * CPU and the GPU reach, or in the GPU's own memory while nobody but the GPU reaches them.
 *
 * Why: MPSGraph places a graph's intermediates in Shared heaps from macOS 27 on (in Private ones
 * up to macOS 26), and never asks for their bytes. In the pool, every read and write of theirs by
 * a kernel crosses the PCIe link: three of an ML benchmark's workloads bound 326 GB of them, none
 * ever asked for (measured: macOS 27.3 and 26.6.2, arm64, on an RX 7900 XTX host).
 *
 * The rules:
 * - A heap is made in the pool, as ever. It goes to the GPU's memory as a command buffer is
 *   posted that names it or a buffer in it, the first one unless that may wait for the app (below),
 *   where nothing before then asked for what only the pool can give. No byte of it was written by the
 *   first, and none is copied: it reads zero there, as every new heap. By a later one, it goes once none in flight names
 *   it, with the bytes the GPU wrote.
 * - What asks (settle): a buffer's contents, its GPU address or the heap's, a texture in the heap or
 *   over a buffer in it, and an argument encoder's or an indirect command buffer's write of a buffer's
 *   identity. The heap is in the pool from then on, for good: back with its bytes, copied once the
 *   command buffers in flight that name it are done, where it had gone to the GPU's memory. So the CPU
 *   and the GPU share the bytes from the first moment the CPU may reach them, as Metal's Shared
 *   storage has it, and nothing is ever kept in step between two copies.
 * - No command buffer in flight that names a heap in the GPU's memory waits for the app, so an ask
 *   ends once they have run: one that may wait leaves the heaps it names in the pool as it is posted
 *   (enter), and settles those in the GPU's memory, so none goes back and forth: one
 *   that waits for an event not yet at its value, and any one posted while the process has such a
 *   buffer posted, on whatever queue, since the host runs it after those where both use a tracked
 *   resource. One not yet posted, as behind one enqueued and not committed, has entered nothing.
 *
 * The heap's block of the pool stays its own throughout, so an ask never lacks the room to go back.
 *
 * Header-only and free of Metal's headers, so the tests build it as the bundle does. Thread-safe.
 * Our own code.
 */
#ifndef RGFX_HEAP_HOME_HPP_
#define RGFX_HEAP_HOME_HPP_

#include <stdint.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>

class RgfxHeapHome : public std::enable_shared_from_this<RgfxHeapHome> {
public:
	/// What moves a heap. Both moves run with no lock of the home's held, and one at a time.
	class Moves {
	public:
		virtual ~Moves() = default;
		/// The heap made in the GPU's memory, all zero, or with its bytes where the GPU may have
		/// `written` some, and its buffers in it: false, with the heap in the pool as before, where
		/// it does not go there.
		virtual bool toGpu(bool written) = 0;
		/// The heap made over its block of the pool again, and its buffers in it, with the bytes
		/// it had in the GPU's memory.
		virtual void toShared() = 0;
		/// Whether no thread takes the process's completions any more, so that a wait for a
		/// command buffer would not end.
		virtual bool waitsEnded() const = 0;
	};

	/// Where a command buffer runs with the heap: in the pool for good, or, counted until its
	/// leave(), in the pool or in the GPU's memory.
	enum class Place { settled, pool, gpu };

	explicit RgfxHeapHome(Moves &moves)
	    : m_moves(&moves), m_serial(s_serials.fetch_add(1, std::memory_order_relaxed))
	{
	}

	/// Whether the heap is in the pool for good: one load.
	bool settled() const { return m_settled.load(std::memory_order_acquire); }

	/// Puts the heap in the pool for good, before what asks for its bytes or addresses goes on.
	void settle()
	{
		if (settled())
			return;
		std::unique_lock<std::mutex> hold(m_lock);
		m_wake.wait(hold, [this] { return !m_moving; });
		if (settled())
			return;
		if (m_onGpu) {
			m_moving = true;
			// Woken where the last one leaves; looked at each second for the waits' end.
			while (m_inFlight != 0 && !m_moves->waitsEnded())
				m_wake.wait_for(hold, std::chrono::seconds(1));
			hold.unlock();
			m_moves->toShared();
			hold.lock();
			m_onGpu = false;
			m_moving = false;
		}
		m_settled.store(true, std::memory_order_release);
		m_wake.notify_all();
	}

	/// The post of a command buffer that names the heap or a buffer in it, before the host can
	/// see the buffer: where the heap is while it runs. But for a settled heap, the caller owes a
	/// leave() once the host is done with it. One that `mayWait` never runs with the heap in the GPU's
	/// memory. A command buffer that names several heaps enters them in the order of their serials.
	Place enter(bool mayWait)
	{
		if (settled())
			return Place::settled;
		std::unique_lock<std::mutex> hold(m_lock);
		m_wake.wait(hold, [this] { return !m_moving; });
		if (settled())
			return Place::settled;
		if (mayWait && m_onGpu) {
			hold.unlock();
			settle();
			return Place::settled;
		}
		if (!mayWait && !m_onGpu && m_inFlight == 0) {
			m_moving = true;
			hold.unlock();
			const bool gone = m_moves->toGpu(m_written);
			hold.lock();
			m_onGpu = gone;
			m_moving = false;
			if (!gone)
				m_settled.store(true, std::memory_order_release);
			m_wake.notify_all();
			if (!gone)
				return Place::settled;
		}
		m_inFlight++;
		if (m_onGpu)
			return Place::gpu;
		m_written = true;
		return Place::pool;
	}

	/// The host is done with a command buffer that entered.
	void leave()
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (--m_inFlight == 0)
			m_wake.notify_all();
	}

	/// The heap goes: no move from here.
	void drop() { m_settled.store(true, std::memory_order_release); }

	/// Runs `make` with whether the heap is in the GPU's memory, once no move is under way, and
	/// holds off the next until it returns: the making of a buffer in the heap, which waits for
	/// nothing.
	template <typename Make> auto place(Make make) -> decltype(make(false))
	{
		std::unique_lock<std::mutex> hold(m_lock);
		m_wake.wait(hold, [this] { return !m_moving; });
		return make(m_onGpu);
	}

	/// Runs `act` with what place() and leave() take held, a move under way or not: the going of a
	/// buffer in the heap, and a move's making of the buffers again. It waits for nothing.
	template <typename Act> void locked(Act act)
	{
		std::lock_guard<std::mutex> hold(m_lock);
		act();
	}

	/// Its place in the order a command buffer enters the heaps it names.
	uint64_t serial() const { return m_serial; }

private:
	static inline std::atomic<uint64_t> s_serials{0};

	Moves *const m_moves;
	const uint64_t m_serial;
	std::atomic<bool> m_settled{false};
	std::mutex m_lock;
	// Told where a move ends, and where the last command buffer leaves.
	std::condition_variable m_wake;
	bool m_onGpu = false;
	bool m_moving = false;
	bool m_written = false;  // a command buffer ran with it in the pool; read in a move without the lock
	uint64_t m_inFlight = 0; // the command buffers entered and not left, all with it where it is
};

#endif // RGFX_HEAP_HOME_HPP_
