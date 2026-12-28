#pragma once

/**
 * What memory the guest has left for the pages of a large no-copy buffer.
 *
 * The kext wires a no-copy buffer's pages for as long as the buffer lives, and wired pages can be
 * neither compressed nor written out. So what a large one leaves unwired is what everything else
 * in the guest lives in, whoever wired the rest. Measured on macOS 26.7.2, buffers added until
 * little was left: a guest of 8 GiB ran as before with 380 MiB unwired, and with 240 MiB a new
 * process took 67 s to run; one of 16 GiB, on a busy host, ran as before with 860 MiB, and with
 * 750 MiB a new process took 5 s, with 490 MiB 15 s.
 */

#include <atomic>
#include <cstdint>
#include <mutex>

/// The room for one process's large no-copy buffers.
class RgfxWireRoom {
public:
	/// A buffer of at least this many bytes asks for its room; a smaller one is made without.
	static constexpr uint64_t kLarge = 16ull << 20;
	/// What a large buffer leaves unwired at the least.
	static constexpr uint64_t kLeast = 768ull << 20;

	/// Whether `length` more bytes may be wired, where the kernel counts `wired` bytes wired of the
	/// guest's `memory`; true takes them. The kernel answers a process that asks many times in a
	/// second an older count again (host_statistics64), so what was taken since the count last
	/// changed is added to it.
	bool take(uint64_t memory, uint64_t wired, uint64_t length)
	{
		std::lock_guard<std::mutex> guard(m_lock);
		if (wired != m_wired) {
			m_wired = wired;
			m_taken = 0;
		}
		const uint64_t held = wired + m_taken;
		if (held > memory || memory - held < kLeast || length > memory - held - kLeast)
			return false;
		m_taken += length;
		return true;
	}

private:
	std::mutex m_lock;
	uint64_t m_wired = 0;
	uint64_t m_taken = 0;
};

/// How often one process asks again for a large buffer over read-only memory that its host had no
/// memory to copy (RGFX_STATUS_NO_MEMORY). The first refused is asked again for half a second, as
/// what work on the host's GPU still holds goes back once the work is done. The program's thread
/// waits meanwhile, so no other is asked again until the host refused none for kQuiet: a program
/// that hands over hundreds hears at once of each, and one that stays near what the host has,
/// refused now and then, does not stop again and again.
class RgfxCopyAsks {
public:
	/// How many times the first refused is asked.
	static constexpr int kAsks = 6;
	/// The microseconds between two of its asks.
	static constexpr unsigned kBetween = 100000;
	/// The nanoseconds without a refusal after which the next refused is a first again.
	static constexpr uint64_t kQuiet = 10000000000ull;

	/// Whether to wait kBetween and ask again, as ask number `asks` of a buffer, 1 the first, was
	/// `refused` or not at `now`, in nanoseconds of a clock that never goes back.
	bool again(int asks, bool refused, uint64_t now)
	{
		if (!refused)
			return false;
		const uint64_t last = m_last.exchange(now, std::memory_order_relaxed);
		return asks < kAsks && (asks > 1 || last == 0 || now >= last + kQuiet);
	}

private:
	/// When the host last refused one, 0 before the first.
	std::atomic<uint64_t> m_last{0};
};
};
