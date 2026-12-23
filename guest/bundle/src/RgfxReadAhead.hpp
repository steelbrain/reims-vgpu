// RgfxReadAhead: rows of a texture read past those a getBytes: asked, for the calls after it.
//
// A getBytes: of a texture with no CPU copy to read is a blit on the device's copy queue that the
// call waits for (RgfxTexture.mm), a command buffer's round trip: 0.4 to 1.1 ms on an integrated
// GPU's host. Metal reads memory there, so WebKit's readPixels reads a picture a row at a time,
// and a page that read 256 rows back stood for 100 to 290 ms. So a read that goes on where the
// last one ended, the next rows up or down of the same texture, level, slice and columns, reads
// more rows than it was asked, 16 times as many, then 32, 64 and so on up to kMostBytes, and the
// reads after it are answered from those. Any other read reads what it was asked, one pixel or a
// whole picture.
//
// **The rows kept are the texture's as of each call.** Metal's reads what the GPU has written by
// then, however the app learned of it: a completion, a shared event's value, or a word the GPU
// wrote in a Shared buffer, which no call of the bundle's sees. So rows are kept only from a read
// at which none of the process's command buffers was committed and unfinished (m_running), and
// until the next is committed or the CPU writes a texture (m_writes): nothing the bundle could
// miss can write the texture between. What can be written another way is not read ahead
// (RgfxTexture's rgfxReadsAhead): a texture over a buffer, and one in a heap, whose bytes another
// resource may share. No other process writes a texture read here: a surface's textures have CPU
// copies of their own (RgfxIOSurface.mm), and a shared texture is Private.
//
// One run of rows is kept a device, so what is kept is bounded, and two pictures read in turns are
// read as asked. Header-only and free of Metal, so the tests drive it as the textures do.
//
// Our own code.
#ifndef RGFX_READ_AHEAD_HPP_
#define RGFX_READ_AHEAD_HPP_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

class RgfxReadAhead {
public:
	// The most bytes kept, and read in one blit beyond what was asked.
	static constexpr uint64_t kMostBytes = 1ull << 20;
	// How many times the rows asked the first read ahead takes.
	static constexpr uint64_t kFirstTimes = 16;

	// Rows `y` to `y + rows` of one image of a texture, `rowBytes` each from column `x`.
	struct Rows {
		uint64_t texture, level, slice, z, x, rowBytes;
		uint64_t y, rows;

		bool alongside(const Rows &o) const
		{
			return texture == o.texture && level == o.level && slice == o.slice && z == o.z &&
			       x == o.x && rowBytes == o.rowBytes;
		}
		bool holds(const Rows &o) const
		{
			return alongside(o) && o.y >= y && o.y + o.rows <= y + rows;
		}
	};

	// A command buffer that may write a texture is committed, before the host can see it, and is
	// done, before the app can know. The copy a read makes is told of neither. The count of those
	// running goes up before m_writes, which a read takes first, so a read that finds none running
	// has the buffer's writes behind it or finds m_writes changed after.
	void committed()
	{
		m_running.fetch_add(1, std::memory_order_seq_cst);
		m_writes.fetch_add(1, std::memory_order_seq_cst);
	}
	void done() { m_running.fetch_sub(1, std::memory_order_seq_cst); }

	// The CPU wrote a texture with no command buffer, before its call returns.
	void wrote() { m_writes.fetch_add(1, std::memory_order_seq_cst); }

	// Copies the rows `asked` to `to`, `stride` bytes apart, from the rows kept, where they hold
	// them; else, where `asked` goes on from the last read, from rows `read` reads now: it reads
	// the Rows it is given, packed, into the bytes it is given, and says whether it did. False,
	// with nothing copied, where the call is to read what it was asked itself: a read elsewhere,
	// one while a command buffer runs, one of as many bytes as are kept, and one while another
	// thread's is here, which may wait for the device. `height` is the level's rows.
	template <typename Read>
	bool take(const Rows &asked, uint64_t height, uint8_t *to, uint64_t stride, Read &&read)
	{
		std::unique_lock<std::mutex> hold(m_lock, std::try_to_lock);
		if (!hold.owns_lock())
			return false;
		const uint64_t writes = m_writes.load(std::memory_order_seq_cst);
		const bool same = writes == m_seen;
		const Rows last = m_last;
		m_last = asked;
		m_seen = writes;
		if (same && m_kept.holds(asked)) {
			copyOut(asked, to, stride);
			return true;
		}
		letGo();
		const bool down = asked.y == last.y + last.rows;
		if (!same || !asked.alongside(last) || (!down && asked.y + asked.rows != last.y)) {
			m_times = kFirstTimes;
			return false;
		}
		if (m_running.load(std::memory_order_seq_cst) != 0)
			return false;
		const uint64_t most = kMostBytes / asked.rowBytes;
		const uint64_t left = down ? height - asked.y : asked.y + asked.rows;
		// A read of `most` rows or more reads no further, so the product stays small.
		const uint64_t rows =
		    asked.rows >= most ? 0 : std::min({asked.rows * m_times, most, left});
		if (rows <= asked.rows)
			return false;
		Rows more = asked;
		more.y = down ? asked.y : asked.y + asked.rows - rows;
		more.rows = rows;
		m_bytes.resize(rows * asked.rowBytes);
		if (!read(more, m_bytes.data())) {
			letGo();
			return false;
		}
		m_kept = more;
		m_down = down;
		if (asked.rows * m_times < most)
			m_times *= 2;
		copyOut(asked, to, stride);
		return true;
	}

private:
	// Copies `asked` out of the rows kept. They go back with the last of them the run reaches, so
	// a picture read to its end leaves nothing kept.
	void copyOut(const Rows &asked, uint8_t *to, uint64_t stride)
	{
		const uint8_t *from = m_bytes.data() + (asked.y - m_kept.y) * asked.rowBytes;
		for (uint64_t r = 0; r < asked.rows; r++)
			std::memcpy(to + r * stride, from + r * asked.rowBytes, asked.rowBytes);
		if (m_down ? asked.y + asked.rows == m_kept.y + m_kept.rows : asked.y == m_kept.y)
			letGo();
	}
	void letGo()
	{
		m_kept = {};
		std::vector<uint8_t>().swap(m_bytes);
	}

	std::atomic<uint64_t> m_writes{0};
	std::atomic<uint64_t> m_running{0};
	std::mutex m_lock;
	// Under m_lock: the last read, m_writes at it, how many times its rows the next read ahead
	// takes, and the rows kept, packed, with the way their run goes.
	Rows m_last = {};
	uint64_t m_seen = 0;
	uint64_t m_times = kFirstTimes;
	bool m_down = true;
	Rows m_kept = {};
	std::vector<uint8_t> m_bytes;
};

#endif // RGFX_READ_AHEAD_HPP_
