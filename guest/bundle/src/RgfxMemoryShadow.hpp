/*
 * RgfxMemoryShadow: the GPU's copy of app memory a no-copy buffer wraps
 * (`newBufferWithBytesNoCopy:length:options:deallocator:` over memory outside the device
 * region that the host does not use in place: read-only Managed memory, a Managed buffer's where
 * the device makes no Managed buffer over a Shared one, memory the kext or the host makes no
 * pages block of, read-only memory among it where the kext makes no read-only blocks, or writable
 * memory that shares a line with other bytes of the program's, rgfxSharesALine). The buffer lies
 * over a range of a slab of its own
 * (RgfxSlabs.hpp, RgfxBuffer.h), the block here, and `contents` stays the app's pointer, as
 * Metal's does.
 *
 * The syncs reach the app's memory through a second mapping of its pages, made with the buffer and
 * unmapped with the shadow (RgfxHeldPages). Metal's kernel side holds the pages of a no-copy
 * buffer from its make, so an app may unmap or protect the memory, or map other memory at its
 * address, while command buffers use the buffer: they go on with the pages of the make, and the
 * process reads nothing at the app's address.
 *
 * The block and the app's memory sync at two points, as the IOSurface copies do
 * (RgfxIOSurface.h):
 *   - before a commit of a command buffer that uses the buffer, from the memory: syncIn();
 *   - when a command buffer that may write it completes, as its completion is taken off the
 *     ring, on its queue's write-back queue, not behind the queue's earlier handlers, and before
 *     it reports completion, back to the memory: writeBack(). A write is a shader binding, a
 *     blit's destination, a fill, a synchronize, a render attachment of a texture over it, or a
 *     use with Write usage.
 * Each side's bytes that moved since the two last agreed go to the other, byte by byte, so a
 * CPU write and a GPU write to different bytes both stand, whatever the order of the syncs:
 * the bytes both agreed on last are kept (`m_agreed`). Where both moved the same byte, the
 * side that syncs last wins, as a data race on Metal's shared memory has no answer either.
 *
 * A read-only Managed buffer's on a device whose GPU has memory of its own syncs at no command
 * buffer (syncsAtCommits()). The host keeps a GPU copy of such a buffer, filled from the block at
 * its make and by each didModifyRange:, so the GPU reads nothing else of the block, and the
 * buffer's didModifyRange: syncs it in (RgfxBuffer.mm). A program's write with no such call never
 * reaches the GPU, as on the AMD 5300M (docs/graphics-kext/dgpu-oracle.md, Q3).
 *
 * The buffers of a queue complete in its order, but a buffer of one queue that waited by an event
 * for another's may be taken first, and the app then reads what the other wrote: so its completion
 * writes back the shadows of every buffer in flight (rgfxShadowsWriteBackInFlight), and so does a
 * shared event as its value rises, before the program can see it (RgfxSharedEvent.mm). A write-back
 * twice, or of a block the GPU still writes, does no harm: each moves what changed since the last.
 *
 * Memory the process maps read-only is never written back, and keeps no agreed copy: each
 * commit that syncs its block in writes the whole of the memory into it, with no compare, so the
 * GPU's writes to the block are dropped at the next such commit, as Metal's GPU drops writes to
 * read-only memory.
 *
 * Left as Metal's differs: a GPU write shows in the memory once the completion of its command
 * buffer is taken, or a shared event's value rises, not as it runs (a CPU that polls a word the GPU
 * writes in the middle of a command buffer sees the memory without what it wrote before, and must
 * not free it on that word); a GPU write to read-only memory shows to the work of
 * its command buffer and of those in flight with it until the next commit that uses the block;
 * and a GPU write through one buffer shows through another over the same bytes only to command
 * buffers committed once its own completed, as each buffer has a block of its own, where Metal's
 * two lie in the same pages. Counted (`stale`) where a shadow may write such bytes: at the make of
 * a writable buffer over them and at a commit that uses another shadow of them. An older buffer in
 * place over them is not looked for.
 *
 * Counted (RgfxMemoryShadow.cpp): the commits that sync in a shadow of each kind, writable and
 * read-only, the bytes the syncs went through and their time, and the completions that write
 * back, logged at the info level as the process's totals within a minute of a change.
 *
 * Free of Metal's headers, so the serializer test builds it as the bundle does. Thread-safe. Our
 * own code.
 */
#ifndef RGFX_MEMORY_SHADOW_HPP_
#define RGFX_MEMORY_SHADOW_HPP_

#include <stddef.h>
#include <stdint.h>
#include <time.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

/// The line of memory a GPU may put back whole for a write of a part of it. **Measured** by
/// metal2vulkan-runtime's `tests::line_bytes`: an Iris Xe (Mesa 26.2.6) does so for every kind of
/// write, a UHD 630 under Windows for a shader's stores; four other GPUs, AMD and NVIDIA ones among
/// them, for none.
constexpr size_t kRgfxWrittenLine = 64;

/// The longest no-copy buffer whose bytes past its end in its last line are taken for another's
/// wherever they lie (rgfxSharesALine), as its copy costs less than wiring and importing its pages.
constexpr size_t kRgfxSmallNoCopy = 64 << 10;

/// Whether a GPU's writes to [memory, memory + length) can put back bytes outside it: whether its
/// first or its last line of kRgfxWrittenLine holds bytes that are not its own. What the CPU stores
/// into those while the GPU works, as another thread that takes the next malloc block and writes
/// an object there does, is then replaced by what they held before: a guest's program found
/// malloc's own word of a free block where its new object's first word was. So writable memory of
/// that kind takes a shadow, whose block shares no line, and each write-back stores the memory's
/// own bytes alone. The bytes past the end of a buffer longer than kRgfxSmallNoCopy are its own
/// where they are the rest of a malloc block made for its length.
bool rgfxSharesALine(const void *memory, size_t length);

/// Whether the bytes past `length` in the last line of a buffer at a line's start are the rest of a
/// malloc block made for its length: `held` is malloc_size of its first byte, 0 where malloc knows
/// no block that starts there, and `made` the size malloc gives a block asked for of `length`.
constexpr bool rgfxLastLineIsItsBlocks(size_t length, size_t held, size_t made)
{
	const size_t lines = (length + kRgfxWrittenLine - 1) / kRgfxWrittenLine * kRgfxWrittenLine;
	return held == made && held >= lines;
}

/// What the process's shadows' syncs did (RgfxMemoryShadow.cpp), by kind: kWritable, the
/// shadows of memory the process maps writable, which merge both ways, and kReadOnly, those of
/// read-only memory, which a commit writes whole.
struct RgfxShadowCounts {
	static const unsigned kWritable = 0, kReadOnly = 1, kKinds = 2;
	// Commits that synced in a shadow of the kind.
	uint64_t commits[kKinds];
	// The bytes the syncs went through: a writable shadow's compared at its commits and
	// completions, a read-only one's written whole at its commits.
	uint64_t bytes[kKinds];
	// The time those syncs took.
	uint64_t ns[kKinds];
	// Completions that wrote back a writable shadow.
	uint64_t writeBacks;
	// The shadows made as their memory shares a line (rgfxSharesALine), and their bytes: those of
	// up to kRgfxSmallNoCopy, and the longer ones.
	uint64_t lines[2];
	uint64_t lineBytes[2];
	// Buffers made over bytes, and commits that use a shadow of bytes, that a command buffer in
	// flight may write through another shadow: what it writes does not show there.
	uint64_t stale;
};

/// Adds `delta` to the process's counts; logs the totals within a minute.
void rgfxShadowsNote(const RgfxShadowCounts &delta);

/// The process's counts so far.
RgfxShadowCounts rgfxShadowCounts();

/// A second mapping of the pages of [memory, memory + length), the same pages and no copy of them:
/// each mapping sees the other's writes, and this one keeps the pages, whatever the app does with
/// its own. Readable, and writable where `writable`. Not inherited by a fork's child.
///
/// Where the kernel makes none, bytes() is the app's own pointer, whose memory the app then has to
/// keep: a sync ends the process where the app has unmapped it. The process's first is logged. The
/// kernel refuses memory mapped with MAP_JIT (measured on macOS 27), the one kind known.
///
/// Measured on macOS 27, arm64 and x86-64: a CPU write by the app after the make is seen in
/// anonymous memory, touched or not, malloc's, a stack, a private file mapping, written before or
/// not, a shared one, a copy-on-write copy, after a fork and before one, and in memory that was
/// read-only at the make and made writable since. It takes 3 to 20 us, and holds the pages from
/// then on, by the kernel's object of them, touched or not. The pages' entries take 0.9 ms for 8 MiB
/// of 4 KiB pages, and the kernel counts the entered pages in the process's footprint beside the
/// app's own mapping of them, so enter() makes them at the first sync, which many buffers never
/// have; together, as a fault for each page took 2 ms.
class RgfxHeldPages {
public:
	RgfxHeldPages(const void *memory, size_t length, bool writable);
	~RgfxHeldPages();
	RgfxHeldPages(const RgfxHeldPages &) = delete;
	RgfxHeldPages &operator=(const RgfxHeldPages &) = delete;

	/// The memory's first byte.
	uint8_t *bytes() const { return m_bytes; }
	/// Whether it is a mapping of its own.
	bool held() const { return m_mapped != 0; }
	/// Before the bytes are gone through: asks for the entries of all the mapping's pages, once.
	/// The caller holds a lock against another's.
	void enter();
	/// Whether enter() ran.
	bool entered() const { return m_entered; }

private:
	uint8_t *m_bytes;
	uint64_t m_base = 0;   // the mapping's address
	uint64_t m_mapped = 0; // its bytes, whole pages; 0 for none
	bool m_entered = false;
};

class RgfxMemoryShadow {
public:
	/// The block `block` (`length` bytes) as the GPU's copy of the app's `memory`, seeded from
	/// it. `writable`: the GPU's writes go back to the memory (false for memory the process
	/// maps read-only, which keeps no agreed copy). ok() is false where the agreed copy could not
	/// be allocated. The app's own mapping is read here alone. `syncsAtCommits`: syncsAtCommits().
	RgfxMemoryShadow(const void *memory, void *block, size_t length, bool writable,
	                 bool syncsAtCommits = true)
	    : m_app(reinterpret_cast<uintptr_t>(memory)), m_pages(memory, length, writable),
	      m_memory(m_pages.bytes()),
	      m_block(static_cast<uint8_t *>(block)), m_length(length), m_writable(writable),
	      m_syncsAtCommits(syncsAtCommits),
	      m_agreed(writable ? new (std::nothrow) uint8_t[length == 0 ? 1 : length] : nullptr)
	{
		if (m_agreed != nullptr)
			std::memcpy(m_agreed.get(), memory, m_length);
		if (ok())
			std::memcpy(m_block, m_writable ? m_agreed.get() : memory, m_length);
		live().fetch_add(1, std::memory_order_relaxed);
	}
	~RgfxMemoryShadow() { live().fetch_sub(1, std::memory_order_relaxed); }

	RgfxMemoryShadow(const RgfxMemoryShadow &) = delete;
	RgfxMemoryShadow &operator=(const RgfxMemoryShadow &) = delete;

	bool ok() const { return !m_writable || m_agreed != nullptr; }
	size_t length() const { return m_length; }
	bool writable() const { return m_writable; }
	/// Whether it is of any of the program's `bytes` bytes at `memory`.
	bool of(const void *memory, size_t bytes) const
	{
		const uintptr_t at = reinterpret_cast<uintptr_t>(memory);
		return at < m_app + m_length && m_app < at + bytes;
	}
	/// Whether it is of any bytes `other` is of.
	bool overlaps(const RgfxMemoryShadow &other) const
	{
		return other.m_app < m_app + m_length && m_app < other.m_app + other.m_length;
	}
	/// Whether the command buffers that use the buffer sync it: not where the GPU reads a copy of
	/// the host's that takes the block's bytes at the make and at a didModifyRange: alone.
	bool syncsAtCommits() const { return m_syncsAtCommits; }
	/// Whether it holds the app's pages itself (RgfxHeldPages).
	bool holdsPages() const { return m_pages.held(); }
	/// Whether a sync went through the held pages yet (RgfxHeldPages::enter).
	bool pagesEntered()
	{
		std::lock_guard<std::mutex> g(m_lock);
		return m_pages.entered();
	}

	/// Memory -> block: the bytes the CPU wrote since the last sync; the whole of read-only
	/// memory, which puts back the GPU's writes to the block. `written`: for a command buffer
	/// that may write it, whose write-back is due until landed().
	void syncIn(bool written = false)
	{
		std::lock_guard<std::mutex> g(m_lock);
		m_writers += written ? 1 : 0;
		m_pages.enter();
		if (!m_writable)
			std::memcpy(m_block, m_memory, m_length);
		else if (m_agreed != nullptr)
			merge(m_memory, m_block, m_agreed.get(), m_length);
	}

	/// Block -> memory: the bytes the GPU wrote since the last sync. Nothing for read-only
	/// memory.
	void writeBack()
	{
		std::lock_guard<std::mutex> g(m_lock);
		if (m_agreed != nullptr && m_writable)
			merge(m_block, m_memory, m_agreed.get(), m_length);
	}

	/// writeBack() for a command buffer that waited for one that may have written it: nothing
	/// where each that may has landed, as the block and the memory may be gone then. Whether it
	/// went through the bytes.
	bool writeBackInFlight()
	{
		std::lock_guard<std::mutex> g(m_lock);
		if (m_writers == 0 || m_agreed == nullptr)
			return false;
		merge(m_block, m_memory, m_agreed.get(), m_length);
		return true;
	}

	/// A command buffer that may have written it (syncIn) has written it back or let go of it.
	void landed()
	{
		std::lock_guard<std::mutex> g(m_lock);
		if (m_writers != 0)
			m_writers--;
	}

	/// Whether any shadow lives in the process: the encoders look for one only then.
	static bool anyLive() { return live().load(std::memory_order_relaxed) != 0; }

private:
	static std::atomic<int64_t> &live()
	{
		static std::atomic<int64_t> count{0};
		return count;
	}

	/// We only need equality. Most chunks of the no-copy images bound by the compositor
	/// stay unchanged from frame to frame. Compare 256 bytes before reducing to one
	/// decision, so a changed chunk can still leave early. No unaligned word casts or
	/// reads past the last byte, including on the last partial chunk.
	static bool unchanged(const uint8_t *a, const uint8_t *b, size_t n)
	{
#if defined(__aarch64__) && defined(__ARM_NEON)
		while (n >= 256) {
			uint8x16_t diff[4] = {};
			for (size_t i = 0; i < 256; i += 64) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
				for (size_t j = 0; j < 4; j++) {
					const size_t off = i + j * 16;
					const auto bits = veorq_u8(vld1q_u8(a + off), vld1q_u8(b + off));
					diff[j] = vorrq_u8(diff[j], bits);
				}
			}
			const auto lo = vorrq_u8(diff[0], diff[1]);
			const auto hi = vorrq_u8(diff[2], diff[3]);
			if (vmaxvq_u8(vorrq_u8(lo, hi)) != 0)
				return false;
			a += 256;
			b += 256;
			n -= 256;
		}
#endif
		return n == 0 || std::memcmp(a, b, n) == 0;
	}

	/// Copies to `to` (and `agreed`) each byte of `from` that differs from `agreed`, storing
	/// only those, so the bytes the other side moved stay as they are.
	static void merge(const uint8_t *from, uint8_t *to, uint8_t *agreed, size_t length)
	{
		constexpr size_t kChunk = 4096;
		for (size_t base = 0; base < length; base += kChunk) {
			const size_t n = std::min(kChunk, length - base);
			if (unchanged(from + base, agreed + base, n))
				continue;
			size_t i = base;
			const size_t end = base + n;
			for (; i + 8 <= end; i += 8) {
				uint64_t f, a;
				std::memcpy(&f, from + i, 8);
				std::memcpy(&a, agreed + i, 8);
				if (f == a)
					continue;
				if (allBytesDiffer(f ^ a)) {
					std::memcpy(to + i, &f, 8);
					std::memcpy(agreed + i, &f, 8);
					continue;
				}
				for (size_t k = 0; k < 8; k++)
					copyByte(from, to, agreed, i + k);
			}
			for (; i < end; i++)
				copyByte(from, to, agreed, i);
		}
	}

	static void copyByte(const uint8_t *from, uint8_t *to, uint8_t *agreed, size_t i)
	{
		const uint8_t b = from[i];
		if (b != agreed[i]) {
			to[i] = b;
			agreed[i] = b;
		}
	}

	static bool allBytesDiffer(uint64_t x)
	{
		// A byte of x is 0 where the two agree: no zero byte (the classic haszero test).
		return ((x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull) == 0;
	}

	std::mutex m_lock;
	const uintptr_t m_app; // the app's address of the memory
	RgfxHeldPages m_pages;
	uint8_t *m_memory; // m_pages' bytes, never the app's address where they are held
	uint8_t *m_block;
	size_t m_length;
	bool m_writable;
	bool m_syncsAtCommits;
	size_t m_writers = 0; // the command buffers in flight that may write it
	std::unique_ptr<uint8_t[]> m_agreed;
};

/// A command buffer's use of a shadow, as its encoders note it (RgfxEncoder::noteShadowUse).
struct RgfxShadowUse {
	std::shared_ptr<RgfxMemoryShadow> shadow;
	bool writes;
};

/// The writable shadows the process's command buffers in flight may write, one entry for each
/// buffer that may: from its commit until it has written them back or let go of them.
struct RgfxShadowsInFlight {
	std::mutex lock; // of the list alone: held over no sync
	std::vector<std::shared_ptr<RgfxMemoryShadow>> writes;
	std::atomic<bool> any{false}; // `writes` holds some; read without the lock
	static RgfxShadowsInFlight &all()
	{
		static RgfxShadowsInFlight *a = new RgfxShadowsInFlight;
		return *a;
	}
};

/// Whether a command buffer in flight may write any of the `length` bytes at `memory` through a
/// shadow. Without a lock where none writes one.
inline bool rgfxShadowsWriteInFlight(const void *memory, size_t length)
{
	RgfxShadowsInFlight &inFlight = RgfxShadowsInFlight::all();
	if (!inFlight.any.load(std::memory_order_acquire))
		return false;
	std::lock_guard<std::mutex> g(inFlight.lock);
	return std::any_of(inFlight.writes.begin(), inFlight.writes.end(),
	                   [&](const std::shared_ptr<RgfxMemoryShadow> &shadow) {
		                   return shadow->of(memory, length);
	                   });
}

/// Lets go of `writes`, those rgfxShadowsSyncIn answered, written back or not.
inline void rgfxShadowsLetGo(std::vector<std::shared_ptr<RgfxMemoryShadow>> &writes)
{
	if (writes.empty())
		return;
	RgfxShadowsInFlight &inFlight = RgfxShadowsInFlight::all();
	{
		std::lock_guard<std::mutex> g(inFlight.lock);
		for (const std::shared_ptr<RgfxMemoryShadow> &shadow : writes) {
			const auto it = std::find(inFlight.writes.begin(), inFlight.writes.end(), shadow);
			if (it != inFlight.writes.end())
				inFlight.writes.erase(it);
		}
		inFlight.any.store(!inFlight.writes.empty(), std::memory_order_release);
	}
	for (const std::shared_ptr<RgfxMemoryShadow> &shadow : writes)
		shadow->landed();
	writes.clear();
}

/// At the completion of a command buffer that waited for an event: writes back what the GPU wrote
/// so far of the shadows of every command buffer in flight; counted.
inline void rgfxShadowsWriteBackInFlight()
{
	RgfxShadowsInFlight &inFlight = RgfxShadowsInFlight::all();
	std::vector<std::shared_ptr<RgfxMemoryShadow>> writes;
	{
		std::lock_guard<std::mutex> g(inFlight.lock);
		writes = inFlight.writes;
	}
	std::sort(writes.begin(), writes.end());
	writes.erase(std::unique(writes.begin(), writes.end()), writes.end());
	RgfxShadowCounts delta = {};
	for (const std::shared_ptr<RgfxMemoryShadow> &shadow : writes) {
		const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
		if (!shadow->writeBackInFlight())
			continue;
		delta.writeBacks = 1;
		delta.bytes[RgfxShadowCounts::kWritable] += shadow->length();
		delta.ns[RgfxShadowCounts::kWritable] += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
	}
	if (delta.writeBacks != 0)
		rgfxShadowsNote(delta);
}

/// At a commit: syncs in each shadow `uses` names, once each, and answers those the command
/// buffer may write, which its completion writes back (rgfxShadowsWriteBack); counted. They are
/// among those in flight from here.
inline std::vector<std::shared_ptr<RgfxMemoryShadow>> rgfxShadowsSyncIn(
    std::vector<RgfxShadowUse> uses)
{
	std::vector<std::shared_ptr<RgfxMemoryShadow>> writes;
	if (uses.empty())
		return writes;
	std::sort(uses.begin(), uses.end(), [](const RgfxShadowUse &a, const RgfxShadowUse &b) {
		return a.shadow.get() < b.shadow.get();
	});
	RgfxShadowCounts delta = {};
	for (size_t i = 0; i < uses.size();) {
		size_t j = i;
		bool w = false;
		for (; j < uses.size() && uses[j].shadow == uses[i].shadow; j++)
			w = w || uses[j].writes;
		const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
		uses[i].shadow->syncIn(w);
		const unsigned kind = uses[i].shadow->writable() ? RgfxShadowCounts::kWritable
		                                                 : RgfxShadowCounts::kReadOnly;
		delta.commits[kind] = 1;
		delta.bytes[kind] += uses[i].shadow->length();
		delta.ns[kind] += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
		if (w)
			writes.push_back(uses[i].shadow);
		i = j;
	}
	RgfxShadowsInFlight &inFlight = RgfxShadowsInFlight::all();
	const auto writesUnder = [&uses](const std::vector<std::shared_ptr<RgfxMemoryShadow>> &by) {
		for (const std::shared_ptr<RgfxMemoryShadow> &w : by) {
			for (const RgfxShadowUse &use : uses) {
				if (w != use.shadow && w->writable() && w->overlaps(*use.shadow))
					return true;
			}
		}
		return false;
	};
	bool stale = writesUnder(writes);
	if (!stale && inFlight.any.load(std::memory_order_acquire)) {
		std::lock_guard<std::mutex> g(inFlight.lock);
		stale = writesUnder(inFlight.writes);
	}
	delta.stale = stale ? 1 : 0;
	rgfxShadowsNote(delta);
	if (!writes.empty()) {
		std::lock_guard<std::mutex> g(inFlight.lock);
		for (const std::shared_ptr<RgfxMemoryShadow> &shadow : writes) {
			if (shadow->writable())
				inFlight.writes.push_back(shadow);
		}
		inFlight.any.store(!inFlight.writes.empty(), std::memory_order_release);
	}
	return writes;
}

/// At a completion: writes back each of `writes`, those rgfxShadowsSyncIn answered (nothing for a
/// read-only one), and lets go of them; counted.
inline void rgfxShadowsWriteBack(std::vector<std::shared_ptr<RgfxMemoryShadow>> &writes)
{
	if (writes.empty())
		return;
	RgfxShadowCounts delta = {};
	for (const std::shared_ptr<RgfxMemoryShadow> &shadow : writes) {
		if (!shadow->writable())
			continue;
		const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
		shadow->writeBack();
		delta.writeBacks = 1;
		delta.bytes[RgfxShadowCounts::kWritable] += shadow->length();
		delta.ns[RgfxShadowCounts::kWritable] += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
	}
	rgfxShadowsLetGo(writes);
	if (delta.writeBacks != 0)
		rgfxShadowsNote(delta);
}

#endif // RGFX_MEMORY_SHADOW_HPP_
