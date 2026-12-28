/*
 * RgfxObjectModel: the guest bundle's object model for the reims-graphics lane
 * (docs/graphics-kext/design.md, "Stage 3 wire protocol: the Metal-call stream",
 * Decided 6 and 7).
 *
 * Every guest Metal object the bundle wraps carries a 64-bit ObjId the guest
 * picks, unique per device; the host keeps the ObjId -> Platform-handle table.
 * The guest also picks each buffer/texture/heap GPU address and each texture
 * resource id, and the host pins them in the platform's own address space, so a
 * create needs no round trip. Host device addresses never reach the guest.
 *
 * RgfxIdSpace hands out those three number lines for one device (one guest
 * process = one context, Decided 7). Object ids are monotonic and never reuse a
 * value while the device lives: host handles are refcounted, and reuse would
 * alias a live handle. GPU addresses lie in the context's range and follow
 * Metal's rules for a pinned address (allocAddress), since the host pins them;
 * a range comes back once its object's destroy has gone to the host, and is
 * picked again only once the picks have gone round the whole range (next fit),
 * so the host has long let the old pin go. Both start at the context's bases,
 * which the accelerator kext hands out. Where the device and the kext took
 * RGFX_FEATURE_PRIVATE_BLOCKS, a Private object's address lies instead in a
 * block of addresses the host gives the context (allocPrivateAddress), its
 * buffers' and its heaps' in blocks apart: the same rules hold inside the
 * blocks. Texture resource ids are shared
 * by every process on the host's one device, whose ids end below
 * RGFX_RESOURCE_ID_LIMIT, so they come in chunks the kext hands out on demand
 * from one pool for the guest, RGFX_RESOURCE_ID_SMALL_CHUNK ids each, and an
 * id goes back to the process's chunks when its texture goes: Metal gives a
 * texture's id back as the texture goes too.
 *
 * This is our own code: it knows nothing of Apple's Metal SPI. The Metal device
 * shell (built later) allocates an ObjId per object it creates and stores it on
 * the wrapper; here we only mint the numbers.
 */

#ifndef RGFX_OBJECT_MODEL_HPP_
#define RGFX_OBJECT_MODEL_HPP_

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

#include "reims_graphics_wire.h"

/// A guest-picked object id, unique per device. 0 names no object.
typedef uint64_t RgfxObjId;

/// The id that names no object, used where a message's field is optional (a
/// device-placed texture's `heap_obj_id`, for one).
static const RgfxObjId RGFX_OBJ_NONE = 0;

/// What a Private block is taken to hold (RgfxPrivateTake::holds), which the host may give it
/// memory for: buffers alone, or anything, a heap among it, whose textures the host lays out as
/// its GPU likes them.
enum class RgfxPrivateHolds : uint32_t {
	Anything = RGFX_PRIVATE_HOLDS_ANYTHING,
	Buffers = RGFX_PRIVATE_HOLDS_BUFFERS,
};

/// The three number lines one device's context hands out: object ids, GPU
/// addresses and texture resource ids. Every method is safe to call from any
/// thread (Metal creates objects on the app's threads).
class RgfxIdSpace {
public:
	/// A source of chunks of texture resource ids: it hands `*first_id`, the
	/// first id of a chunk of RGFX_RESOURCE_ID_SMALL_CHUNK ids the process holds
	/// from now on (the accelerator kext's), or answers false where none is left.
	/// Called with `context`.
	typedef bool (*ResourceIdChunkFn)(void *context, uint64_t *first_id);

	/// A space whose GPU addresses are the `address_span` bytes from
	/// `address_base`. Object ids start at 1 (0 is [`RGFX_OBJ_NONE`]). Until a
	/// chunk source is set, resource ids come from every chunk of the pool in
	/// order, as for the device's one process.
	explicit RgfxIdSpace(uint64_t address_base = kDefaultAddressBase,
	                     uint64_t address_span = RGFX_CONTEXT_VA_SPAN);

	/// The next object id, never 0 and never reused.
	RgfxObjId allocObjId();

	/// A free texture resource id of the process's chunks: the lowest free one of
	/// the first chunk taken that has one, else the first of a new chunk from the
	/// source. 0 where the source has none left: the caller makes no texture.
	uint64_t allocResourceId();

	/// Gives texture resource id `id` back to the process's chunks, once its
	/// texture is gone. 0, and an id of no chunk the process holds, are ignored.
	void freeResourceId(uint64_t id);

	/// Where new chunks of texture resource ids come from from now on. A first id
	/// that is no chunk's of the pool, or one of a chunk the process holds, is no
	/// chunk.
	void setResourceIdSource(ResourceIdChunkFn source, void *context);

	/// The GPU address of an object of `size` bytes the host pins there, aligned up
	/// to `align` (a power of two, at least 1) and to a kAddressGranule. Each pick
	/// holds Metal's span of a pin (addressSpan): the pages its bytes touch and one
	/// guard page after them, rounded up to a granule, so no two live picks' spans
	/// meet and each starts a granule, as the host's pins must (measured on an M3
	/// Max and an M4; metal2vulkan's runtime holds pins the same). Picks go forward
	/// through the context's range and wrap round to the ranges given back behind
	/// them. 0 where no free range is left.
	uint64_t allocAddress(uint64_t size, uint64_t align);

	/// Gives the range allocAddress or allocPrivateAddress picked at `address` back,
	/// once its object's destroy has gone to the host (posted, or held to go before
	/// anything the process posts after it). An address no live pick starts at, 0
	/// included, is ignored. A Private block left with no pick is given back to the
	/// source, past the one empty block the space keeps for the next picks of each kind
	/// (RgfxPrivateHolds).
	void freeAddress(uint64_t address);

	/// A source of Private blocks (the accelerator kext's PrivateTake and
	/// PrivateGive, RGFX_FEATURE_PRIVATE_BLOCKS): `take` hands a block of at least
	/// `size` bytes for what it `holds`, its GPU address and its length, and whether every block of
	/// the host's holds anything all the same (`*mixes`, RGFX_PRIVATE_MIXES), or answers false where
	/// the host has none; `give` hands one back, once no object lies in it. Called with
	/// `context`, and never with the space's lock held.
	typedef bool (*PrivateTakeFn)(void *context, uint64_t size, RgfxPrivateHolds holds,
	                              uint64_t *gpu_address, uint64_t *length, bool *mixes);
	typedef void (*PrivateGiveFn)(void *context, uint64_t gpu_address, uint64_t length);

	/// Where Private blocks come from from now on. Called once, before any
	/// Private address is picked.
	void setPrivateBlockSource(PrivateTakeFn take, PrivateGiveFn give, void *context);

	/// Whether a Private block source is set.
	bool privateBlocks() const { return m_privateTake != nullptr; }

	/// The GPU address of a Private object of `size` bytes (a Private buffer, a heap
	/// that is not Shared, a Managed buffer's GPU copy), as allocAddress picks one,
	/// but in a Private block the context holds where a block source is set. The object is one that
	/// a block for what it `holds` takes: a heap, whose textures the host lays there, `Anything`,
	/// and a buffer `Buffers`. The blocks taken for each are apart, so no heap ever lies in a block
	/// of the buffers', which the host refuses, nor a buffer in one of the heaps', where the host
	/// needs them so. Where the last block it gave came with its word that it mixes
	/// (PrivateTakeFn), both kinds lie in the blocks for anything, that one among them, so the room
	/// a heap leaves takes buffers. The word is the last answer's: a VM resumed on another host
	/// learns it anew at its next take, and no pick made before moves. Next
	/// fit through the blocks held for it, in address order, then round from the first;
	/// where none has room, a new block of kPrivateBlockBytes. A pick whose span and
	/// alignment are more than that takes a block of their own length, which holds
	/// that pick alone and goes back at its free. With a `blockAlign`, the pick in a block
	/// lies at a multiple of it and of `align` from the block's first byte, not from
	/// 0: the host places it at that offset of the memory it gave the block, whose
	/// own address is aligned only to the host's granule (a heap, whose textures the
	/// host binds at their alignment in that memory). Where no source is set, or the
	/// source has no block, allocAddress's pick in the context's range at `align`
	/// alone (the refusal logged once). 0 where no address is left. `*elsewhere`, where asked for,
	/// is set where a source is set and the pick lies in none of its blocks: the host makes that
	/// object at an address of its own, not at the pick.
	uint64_t allocPrivateAddress(RgfxPrivateHolds holds, uint64_t size, uint64_t align,
	                             uint64_t blockAlign = 0, bool *elsewhere = nullptr);

	/// The bytes of addresses the space asks a Private block for: 16 MiB,
	/// metal2vulkan-runtime's unit (`MemoryClass::block_len`), which rt's block maker
	/// makes ahead of need, so the host answers a take of it with no allocation of
	/// the driver's in the take. A longer take is one pick's own block, which rt
	/// allocates in the take. Picks wrap round the blocks held, so a freed span is
	/// picked again once the picks have gone round the free bytes of the context's
	/// blocks, as few as one block's. An object's span is freed only after its
	/// destroy, which comes once every command buffer that names it has completed:
	/// each keeps what it names until then.
	static constexpr uint64_t kPrivateBlockBytes = uint64_t{16} << 20;

	/// The Private blocks held, and the picks in them (for the tests).
	size_t privateBlocksHeld() const;
	size_t privatePicksLive() const;

	/// The bytes a pick of `size` bytes holds from its first byte, a granule's start:
	/// the pages it touches and one guard page, rounded up to a granule (1 page and
	/// the guard for 1 byte: 32 KiB; 64 pages: 66 pages).
	static uint64_t addressSpan(uint64_t size);

	/// Metal's page on Apple silicon, and the granule a pin's first page starts.
	static constexpr uint64_t kAddressPage = 0x4000;
	static constexpr uint64_t kAddressGranule = 0x8000;

	/// Moves the object ids and GPU addresses to the process's context's ranges,
	/// which the accelerator kext hands out (its object-id base, and its GPU
	/// addresses' base and span: RGFX_CONTEXT_VA_SPAN where the kext names
	/// none), so no two processes' numbers meet on the host. Called once, before
	/// any number is minted.
	void setBases(uint64_t obj_id_base, uint64_t address_base,
	              uint64_t address_span = RGFX_CONTEXT_VA_SPAN);

	/// Where this space's GPU addresses begin by default: the guest's first, where
	/// no range the host places itself lies (RGFX_CONTEXT_VA_BASE).
	static constexpr uint64_t kDefaultAddressBase = RGFX_CONTEXT_VA_BASE;

private:
	/// The context's address range, `span` bytes from `base`, every byte free. Caller holds
	/// m_addressLock (or is the constructor).
	void resetAddresses(uint64_t base, uint64_t span);

	std::atomic<uint64_t> m_nextObjId;

	// The GPU addresses, under m_addressLock: the free ranges by start (coalesced), the live
	// picks' spans by start, and where the next pick looks first.
	mutable std::mutex m_addressLock;
	std::map<uint64_t, uint64_t> m_freeRanges;
	std::map<uint64_t, uint64_t> m_livePicks;
	uint64_t m_addressCursor = 0;
	// Whether a pick found no room, which is logged once.
	bool m_addressesFull = false;

	// The Private blocks taken for one kind of object (RgfxPrivateHolds), under m_addressLock: each
	// held block by address, its length, its live picks and whether it is one pick's own; their
	// free ranges by start, never joined across two blocks, none in a block of one pick's own; and
	// where the next pick looks first.
	struct PrivateBlock {
		uint64_t length = 0;
		uint64_t picks = 0;
		bool own = false;
	};
	struct PrivateSet {
		std::map<uint64_t, PrivateBlock> blocks;
		std::map<uint64_t, uint64_t> free;
		uint64_t cursor = 0;
		// The block `address` lies in, or the blocks' end.
		std::map<uint64_t, PrivateBlock>::iterator blockOf(uint64_t address);
	};
	// A live pick: its span, and the set whose block it lies in.
	struct PrivatePick {
		uint64_t span = 0;
		RgfxPrivateHolds holds = RgfxPrivateHolds::Anything;
	};
	PrivateSet &privateSet(RgfxPrivateHolds holds)
	{
		return holds == RgfxPrivateHolds::Buffers ? m_privateBuffers : m_privateAnything;
	}
	PrivateSet m_privateBuffers, m_privateAnything;
	// Whether the last take's answer said that the host mixes (PrivateTakeFn): a buffer's pick then
	// looks through m_privateAnything's blocks too.
	bool m_privateMixes = false;
	std::map<uint64_t, PrivatePick> m_privatePicks;
	PrivateTakeFn m_privateTake = nullptr;
	PrivateGiveFn m_privateGive = nullptr;
	void *m_privateContext = nullptr;
	// Whether a take found no block, which is logged once.
	std::atomic<bool> m_privateRefused{false};

	// The texture resource ids, under m_idsLock, by chunk (chunk k holds ids
	// 1 + k * 16 to 16 + k * 16): those the process holds, in the order taken, and
	// each one's free ids, bit i for its id 1 + k * 16 + i.
	std::mutex m_idsLock;
	std::vector<uint32_t> m_chunks;
	uint16_t m_freeIds[RGFX_RESOURCE_ID_SMALL_CHUNKS] = {};
	bool m_heldChunks[RGFX_RESOURCE_ID_SMALL_CHUNKS] = {};
	ResourceIdChunkFn m_chunkSource = nullptr;
	void *m_chunkSourceContext = nullptr;
	// With no source: the next chunk of the pool.
	uint32_t m_nextLocalChunk = 0;
};

#endif // RGFX_OBJECT_MODEL_HPP_
