// RgfxTextureUploads: a process's replaceRegion: blits its calls do not wait for, and what makes
// every later command buffer run after them.
//
// A texture with no CPU copy takes replaceRegion: as a blit from a staging buffer on the device's
// copy queue (RgfxTexture.mm). Metal's is a write by the CPU: the bytes are the texture's as it
// returns, whatever the texture's hazard tracking, and it waits for none of the GPU's work: the
// app finishes what uses the same texels first. So the call may return once its blit is on the
// copy queue's ring, as long as everything after it that can see the texels comes after the blit:
//
// - **A command buffer posted later**, of any queue: it names the latest upload among the buffers
//   it runs after (name), which the host has it wait for on the GPU (RGFX_OP_SURFACE_ORDER,
//   design.md "Surface order"), every texture of it, tracked or not. The commit order alone does
//   not do: the host's platform may hold a queue's third buffer while another queue's goes on.
//   Its queue's later buffers run after it, so a queue names each upload once.
// - **getBytes:, and a later upload**: blits on the same queue, in its order.
// - **A command buffer posted before**, held by an event not yet at its value: the app may signal
//   the event once replaceRegion: returned, so while the process holds such a buffer (`held`) an
//   upload is waited for (begin).
//
// begin() also refuses past kMostBytes in flight, which bounds the staging memory: that call waits
// for its blit, and with it for those before it.
//
// Header-only and free of Metal, so the shell tests drive it as the textures do.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_TEXTURE_UPLOADS_HPP_
#define RGFX_TEXTURE_UPLOADS_HPP_

#include <atomic>
#include <cstdint>
#include <mutex>

#include "RgfxReadAhead.hpp"
#include "reims_graphics_wire.h"

class RgfxTextureUploads {
public:
	// The most bytes of uploads in flight that no call waits for: one 3840 x 2160 image of four
	// bytes a texel fits.
	static constexpr uint64_t kMostBytes = 32ull << 20;

	// Whether an upload of `bytes` may be committed and not waited for. Where so it counts as in
	// flight until finished().
	bool begin(uint64_t bytes)
	{
		if (m_held.load(std::memory_order_seq_cst) != 0)
			return false;
		uint64_t was = m_bytes.load(std::memory_order_relaxed);
		do {
			if (bytes > kMostBytes || was > kMostBytes - bytes)
				return false;
		} while (!m_bytes.compare_exchange_weak(was, was + bytes, std::memory_order_relaxed));
		m_inFlight.fetch_add(1, std::memory_order_seq_cst);
		return true;
	}

	// An upload begin() let go is over: its command buffer completed, or failed, or was never
	// committed.
	void finished(uint64_t bytes)
	{
		m_bytes.fetch_sub(bytes, std::memory_order_relaxed);
		m_inFlight.fetch_sub(1, std::memory_order_seq_cst);
	}

	// Held across a commit on the copy queue: a buffer committed while another thread's is
	// enqueued and not yet ready is posted by that thread, after its own commit returned.
	std::mutex &commits() { return m_commits; }

	// The upload at `seqno` of the copy queue `queue` is on its ring. Under commits(). Ahead of
	// any later post of the thread that made it.
	void posted(uint64_t queue, uint64_t seqno)
	{
		m_queue.store(queue, std::memory_order_seq_cst);
		m_posted.store(seqno, std::memory_order_seq_cst);
	}

	// The upload a buffer of queue `own` runs after as it is posted, where one is in flight past
	// `named`, the seqno its queue named last: whether there is one. Two loads where none is.
	bool name(uint64_t own, uint64_t named, RgfxSurfaceOrderWait *wait) const
	{
		if (m_inFlight.load(std::memory_order_seq_cst) == 0)
			return false;
		const uint64_t seqno = m_posted.load(std::memory_order_seq_cst);
		const uint64_t queue = m_queue.load(std::memory_order_seq_cst);
		if (seqno <= named || queue == own)
			return false;
		*wait = {queue, seqno};
		return true;
	}

	// The process's posted buffers held by an event (RgfxCommandQueue's rgfxNoteHeld).
	void held() { m_held.fetch_add(1, std::memory_order_seq_cst); }
	void heldGone() { m_held.fetch_sub(1, std::memory_order_seq_cst); }

	// The rows getBytes: reads ahead of the calls after it, which every queue tells of its commits.
	RgfxReadAhead &readAhead() { return m_readAhead; }

private:
	std::mutex m_commits;
	std::atomic<uint64_t> m_queue{0};
	std::atomic<uint64_t> m_posted{0};
	std::atomic<uint64_t> m_bytes{0};
	std::atomic<uint32_t> m_inFlight{0};
	std::atomic<uint32_t> m_held{0};
	RgfxReadAhead m_readAhead;
};

#endif // RGFX_TEXTURE_UPLOADS_HPP_
