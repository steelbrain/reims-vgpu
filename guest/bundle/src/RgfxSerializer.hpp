/*
 * RgfxSerializer: turns the guest's Metal resource create/destroy calls into the
 * reims-graphics wire messages and writes them onto a submission ring
 * (docs/graphics-kext/design.md, "Stage 3 wire protocol: the Metal-call stream";
 * the host decoder it mirrors is crates/reims-vgpu/src/graphics/decode.rs).
 *
 * It posts the creates of every object the device has, their modifies and writes, the questions
 * the device answers, and OBJECT_DESTROY, in the wire structs of
 * crates/reims-vgpu-graphics/src/wire.rs (reims_graphics_wire.h). The guest picks each ObjId, GPU
 * address and resource id (RgfxIdSpace); the host pins them. They go on the control ring
 * (ring 0). A command buffer's op stream is RgfxEncoder's.
 *
 * Our own code, free of Metal's headers: the Metal device shell translates each MTLDescriptor
 * into these plain fields and calls it.
 */

#ifndef RGFX_SERIALIZER_HPP_
#define RGFX_SERIALIZER_HPP_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

#include "RgfxKnownPipelines.hpp"
#include "RgfxOwedTakes.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxRingWriter.hpp"
#include "reims_graphics_wire.h"

class RgfxCaps;
class RgfxIcbSlotTable;

/// The MTLResourceOptions bits a heap or buffer create carries to the host: the CPU cache mode
/// (bits 0-3), the storage mode (4-7), the hazard tracking mode (8-9), and Metal's private bit 24,
/// which the host takes as Metal does. Any other bit is a hint from the caller to the device's
/// driver, which the bundle is, and the bundle takes none; the host's runtime refuses a buffer
/// with a bit Metal gives no meaning (measured, macOS 26.6.1 on an RTX 5080 host: the GL
/// renderer's no-copy buffers, made with bit 20, 0x100000, by GLDBufferRec::load). A buffer
/// answers its three modes alone, as the x86 Macs' do (RgfxBuffer's resourceOptions).
constexpr uint32_t kRgfxHostResourceOptions = 0xfu | (0xfu << 4) | (0x3u << 8) | (1u << 24);

/// `options` as a create carries them to the host: the bits kRgfxHostResourceOptions names.
constexpr uint32_t RgfxHostResourceOptions(uint32_t options)
{
	return options & kRgfxHostResourceOptions;
}

/// A sampler's state, as MTLSamplerDescriptor gives it. The LOD clamps are
/// floats here; the serialiser stores their bits on the wire (so it stays
/// all-integer), as RgfxSamplerCreate asks.
struct RgfxSamplerParams {
	uint32_t min_filter;
	uint32_t mag_filter;
	uint32_t mip_filter;
	uint32_t s_address_mode;
	uint32_t t_address_mode;
	uint32_t r_address_mode;
	uint32_t border_color;
	uint32_t compare_function;
	uint32_t max_anisotropy;
	float lod_min_clamp;
	float lod_max_clamp;
	uint32_t flags; // bit 0 normalized coords, bit 1 LOD average, bit 2 argument-buffer usable
	uint32_t reduction_mode; // MTLSamplerReductionMode, SAMPLER_CREATE's extension
	float lod_bias;          // lodBias, SAMPLER_CREATE's extension
};

/// SAMPLER_CREATE as the serialiser sends it: the create and its extension
/// (RGFX_SAMPLER_CREATE_EXT_OFFSET), the reduction mode and the LOD bias.
struct RgfxSamplerCreateWhole {
	RgfxSamplerCreate create;
	RgfxSamplerCreateExt ext;
};
static_assert(offsetof(RgfxSamplerCreateWhole, ext) == RGFX_SAMPLER_CREATE_EXT_OFFSET &&
                  sizeof(RgfxSamplerCreateWhole) ==
                      RGFX_SAMPLER_CREATE_EXT_OFFSET + sizeof(RgfxSamplerCreateExt),
              "SAMPLER_CREATE and its extension");

/// MANAGED_BUFFER_CREATE as the serialiser sends it: the create and the bytes of its CPU copy
/// that read zero (RGFX_MANAGED_BUFFER_ZERO_OFFSET), from `zero_from` to the length; a
/// `zero_from` of the length says nothing of them.
struct RgfxManagedBufferCreateWhole {
	RgfxManagedBufferCreate create;
	RgfxManagedBufferZero zero;
};
static_assert(offsetof(RgfxManagedBufferCreateWhole, zero) == RGFX_MANAGED_BUFFER_ZERO_OFFSET &&
                  sizeof(RgfxManagedBufferCreateWhole) ==
                      RGFX_MANAGED_BUFFER_ZERO_OFFSET + sizeof(RgfxManagedBufferZero),
              "MANAGED_BUFFER_CREATE and its zero bytes");

/// A function reference a pipeline draws from: the library it lives in, its
/// entry-point name, and the function constants that specialise it (`constants`
/// may be null when `constant_count` is 0). The name is a NUL-terminated C
/// string; the serialiser copies `strlen(entry_point)` bytes to the wire.
struct RgfxFunctionRef {
	RgfxObjId library;
	const char *entry_point;
	const RgfxFunctionConstant *constants;
	uint32_t constant_count;
};

/// One function a pipeline stage links (MTLLinkedFunctions): the function, the list
/// it is in (an RGFX_LINKED_*), the MTLFunctionOptions it was made with, for
/// RGFX_LINKED_GROUP the group's name (null otherwise), and the specializedName it was
/// made with (null for none).
struct RgfxLinkedFunctionRef {
	RgfxFunctionRef function;
	uint32_t list;
	uint32_t options;
	const char *group;
	const char *specialized_name;
};

/// One dynamic library a compute pipeline's kernel links (RgfxPipelineLibrary): dynamic library
/// `library`, preloaded where `install_name` is null, else the library that install name loads.
struct RgfxPipelineLibraryRef {
	RgfxObjId library;
	const char *install_name;
};

/// A render pipeline's descriptor, as MTLRenderPipelineDescriptor gives it. The caller sets what
/// the descriptor's own values are in `msg`, the create as it goes to the wire (its colours, of
/// which `color_attachment_count` are in use, formats, tessellation state, call stack depths and
/// RGFX_RENDER_PIPELINE_* flags), and gives what follows it apart: the functions, the vertex
/// descriptor's `layouts` and `attributes` and each stage's linked functions, which may be null
/// where their counts are 0, and `label`, which may be null. The serialiser fills the object ids,
/// every offset and length of what follows, and the flags that are the message's own.
struct RgfxRenderPipelineParams {
	RgfxRenderPipelineCreate msg;
	RgfxFunctionRef vertex;
	RgfxFunctionRef fragment;
	const char *label;
	const RgfxVertexBufferLayout *vertex_layouts;
	uint32_t vertex_layout_count;
	const RgfxVertexAttribute *vertex_attributes;
	uint32_t vertex_attribute_count;
	const RgfxLinkedFunctionRef *vertex_linked;
	uint32_t vertex_linked_count;
	const RgfxLinkedFunctionRef *fragment_linked;
	uint32_t fragment_linked_count;
	/// The descriptor's private state, sent after the head with RGFX_RENDER_PIPELINE_PRIVATE_STATE;
	/// null for none.
	const RgfxRenderPipelinePrivateState *private_state;
};

/// A mesh render pipeline's descriptor, as MTLMeshRenderPipelineDescriptor gives it, in the parts
/// RgfxRenderPipelineParams has: the object and fragment functions may name none (library 0, null
/// name). A maximum, payload length or required size of 0 leaves Metal's.
struct RgfxMeshRenderPipelineParams {
	RgfxMeshRenderPipelineCreate msg;
	RgfxFunctionRef object;
	RgfxFunctionRef mesh;
	RgfxFunctionRef fragment;
	const char *label;
	const RgfxLinkedFunctionRef *object_linked;
	uint32_t object_linked_count;
	const RgfxLinkedFunctionRef *mesh_linked;
	uint32_t mesh_linked_count;
	const RgfxLinkedFunctionRef *fragment_linked;
	uint32_t fragment_linked_count;
};

/// A compute pipeline's descriptor, in the parts RgfxRenderPipelineParams has: in `msg` its
/// RGFX_COMPUTE_PIPELINE_* flags, its limits (0 leaves Metal's) and the stage-input descriptor's
/// index type and buffer. The stage-input descriptor's `layouts` and `attributes` (their step
/// functions MTLStepFunction, their formats MTLAttributeFormat), the linked functions and the
/// dynamic libraries may be null when their counts are 0.
struct RgfxComputePipelineParams {
	RgfxComputePipelineCreate msg;
	RgfxFunctionRef function;
	const RgfxVertexBufferLayout *stage_input_layouts;
	uint32_t stage_input_layout_count;
	const RgfxVertexAttribute *stage_input_attributes;
	uint32_t stage_input_attribute_count;
	const RgfxLinkedFunctionRef *linked;
	uint32_t linked_count;
	const RgfxPipelineLibraryRef *libraries; // where the host makes dynamic libraries alone
	uint32_t library_count;
};

/// A `TEXTURE_FROM_IOSURFACE` as the bundle sends it: the struct, then the surface's facts at
/// RGFX_SURFACE_FACTS_OFFSET.
struct RgfxSurfaceTextureMessage {
	RgfxTextureFromIOSurface texture;
	RgfxSurfaceFacts facts;
};

static_assert(offsetof(RgfxSurfaceTextureMessage, facts) == RGFX_SURFACE_FACTS_OFFSET,
              "the facts follow the struct, where the host reads them");
static_assert(sizeof(RgfxSurfaceTextureMessage) % 8 == 0, "a ring message is whole words");

/// A `TEXTURE_FROM_BUFFER` as the bundle sends it where the kext took TEXTURE_CREATOR: the
/// struct, then the texture's creator at RGFX_TEXTURE_FROM_BUFFER_CREATOR_OFFSET.
struct RgfxCreatorTextureMessage {
	RgfxTextureFromBuffer texture;
	RgfxTextureFromBufferCreator creator;
};

static_assert(offsetof(RgfxCreatorTextureMessage, creator) ==
                  RGFX_TEXTURE_FROM_BUFFER_CREATOR_OFFSET,
              "the creator follows the struct, where the host reads it");
static_assert(sizeof(RgfxCreatorTextureMessage) % 8 == 0, "a ring message is whole words");

/// A `TEXTURE_DID_MODIFY_DATA` as the bundle sends it where the kext took TEXTURE_CREATOR: the
/// struct, then its cause at RGFX_TEXTURE_DID_MODIFY_DATA_CAUSE_OFFSET.
struct RgfxModifiedTextureMessage {
	RgfxTextureDidModifyData modified;
	RgfxTextureDidModifyDataCause cause;
};

static_assert(offsetof(RgfxModifiedTextureMessage, cause) ==
                  RGFX_TEXTURE_DID_MODIFY_DATA_CAUSE_OFFSET,
              "the cause follows the struct, where the host reads it");
static_assert(sizeof(RgfxModifiedTextureMessage) % 8 == 0, "a ring message is whole words");

/// What one flushIcbWrites() posted: its ICB_WRITE messages, their bytes, and how long their
/// posts took, in nanoseconds.
struct RgfxIcbFlush {
	uint32_t messages;
	uint64_t bytes;
	uint64_t nanoseconds;
};

/// What a create did. `obj_id`, `gpu_address` and `resource_id` are the values
/// the guest picked (valid whether or not the message reached the ring, so a
/// caller that retries keeps the same handle); `gpu_address`/`resource_id` are 0
/// where the create has none. `seqno` is the ring seqno when `posted`. `posted`
/// is false when the ring had no room — the caller retries the create. `status` is
/// the device's COMPLETE status for a create the device answers through the ring's
/// forward (a library's), kRgfxNoAnswer where none came back; 0 for the others.
/// A texture create with no resource id left (RgfxIdSpace::allocResourceId), or with no GPU
/// address left for one that takes an address, posts nothing and answers every field 0: the caller
/// makes no texture.
struct RgfxCreated {
	RgfxObjId obj_id;
	uint64_t gpu_address;
	uint64_t resource_id;
	uint64_t seqno;
	bool posted;
	uint32_t status;
	/// Whether `gpu_address` is no pick of the process's for this object: a Managed buffer's at its
	/// CPU copy's (createManagedBuffer, managedAtCopy), which goes back with the copy, or the
	/// host's own for a Private buffer or heap in no block (createBuffer, createHeap), which goes
	/// back to no one. Never given back through this answer (refused, releaseAddress).
	bool sharesAddress = false;
	/// A queue's (createQueue): the RGFX_QUEUE_* flags the kext granted it, 0 for none.
	uint32_t queueFlags = 0;
};

/// A rasterization rate map's descriptor (MTLRasterizationRateMapDescriptor) as RATE_MAP_CREATE
/// and RATE_MAP_RESET carry it: its screen size, its private mutability where set, and its layers
/// from index 0, each its sample counts and its samples, horizontal then vertical.
struct RgfxRateMapShape {
	struct Layer {
		uint32_t horizontal_count = 0;
		uint32_t vertical_count = 0;
		std::vector<float> samples; // horizontal_count horizontal ones, then the vertical ones
	};
	uint64_t screen_width = 0;
	uint64_t screen_height = 0;
	uint64_t screen_depth = 0;
	bool mutability_set = false;
	uint32_t mutability = 0;
	std::vector<Layer> layers;
};

/// A pipeline create's post against the process's known pipelines (RgfxKnownPipelines): where
/// the route defers answers (RgfxRingWriter::defers), the create is keyed, and one whose key is
/// known is posted without waiting for its answer.
struct RgfxPipelinePost {
	/// In: the process's known pipelines; null keys nothing, and every create waits.
	RgfxKnownPipelines *known = nullptr;
	/// Out: whether the create was keyed, and its key, under which its answer is learnt.
	bool keyed = false;
	RgfxPipelineKey key = {};
	/// Out: whether it was posted without waiting, its own answer to come later; `reflection`
	/// is then the equal create's, which the new state takes at once.
	bool deferred = false;
	RgfxPipelineReflection reflection = {};
	/// Out: whether the equal create's pipeline is compiled, shared with it; null where the create
	/// has no equal known to the process.
	RgfxPipelineCompiled compiled;
};

/// The give-backs of the process's destroys (RgfxSerializer::destroy's `after`: an object's
/// resource id and GPU address, its heap's bytes, its region and pool blocks, its pages and its
/// ICB slots), each held until the host has completed every command buffer the process
/// committed before the destroy was asked for, a failed one included. The host's runtime keeps a
/// destroyed object for the buffers committed before it, but a new object made with its resource
/// id or at its address takes that id or address at once, so a buffer still running there would
/// read the new object for the old one: what an object lay over goes to a new one only once those
/// buffers are done. A buffer committed after the destroy holds nothing back.
class RgfxRetireGate {
public:
	RgfxRetireGate() = default;
	RgfxRetireGate(const RgfxRetireGate &) = delete;
	RgfxRetireGate &operator=(const RgfxRetireGate &) = delete;

	/// A command buffer committed: its serial, from 1, in flight until completed() takes it.
	uint64_t committed();
	/// The buffer `serial` is done: the host completed it, failed it, or it went without its
	/// completion. Runs, out of the lock and in the order of their stamps, the give-backs that
	/// waited for no buffer still in flight.
	void completed(uint64_t serial);
	/// The serial of the last buffer committed, 0 where none was: a give-back stamped with it
	/// waits for every buffer committed up to it.
	uint64_t stamp() const;
	/// Runs `after` once every buffer committed up to `stamp` is done: here, where none of them
	/// is in flight or the gate is closed, else held for completed().
	void release(uint64_t stamp, std::function<void()> after);
	/// The context's end: runs every give-back held, and each one released later at once, and
	/// logs once how many waited at most.
	void close();
	/// How many give-backs wait now, and how many waited at most at once.
	size_t held() const;
	size_t peak() const;

private:
	mutable std::mutex m_lock;
	uint64_t m_last = 0;
	std::set<uint64_t> m_inFlight;
	std::multimap<uint64_t, std::function<void()>> m_held;
	size_t m_peak = 0;
	bool m_closed = false;
};

class RgfxSerializer {
public:
	/// Serialises onto `control`, picking ids from `ids`. Both outlive the
	/// serialiser. `control` is the device's ring 0.
	RgfxSerializer(RgfxRingWriter &control, RgfxIdSpace &ids);
	/// Runs the give-backs of its destroys still held for command buffers in flight
	/// (RgfxRetireGate::close): the process's context ends with it.
	~RgfxSerializer();

	// --- queues ---------------------------------------------------------------

	/// A command queue and its ring pair. The ring offsets and sizes are the
	/// caller's; the queue's own ObjId is picked here, and its scheduling
	/// priority and vector on the wire are 0, normal. `max_command_buffer_count`
	/// is the count of command buffers the queue holds made and not completed (its
	/// maxCommandBufferCount, 1 or more), which the opener hands the kext.
	RgfxCreated createQueue(uint64_t submit_offset, uint64_t complete_offset,
	                        uint32_t submit_data_size, uint32_t complete_data_size,
	                        uint32_t max_command_buffer_count);

	/// Where queues open: `open` hands the device the queue a createQueue() describes (the
	/// accelerator kext's QUEUE_CREATE), with its count, and answers whether the device took
	/// it, writing the RGFX_QUEUE_* flags the kext granted the queue to `granted` (0 for none).
	/// With one set, createQueue() posts nothing on the ring; with none, it posts the create
	/// alone, with no count and no flag, as a kext that did not take QUEUE_COUNT does. Called
	/// with `context`.
	typedef bool (*QueueOpenFn)(void *context, const RgfxQueueCreate &queue,
	                            uint32_t maxCommandBufferCount, uint32_t *granted);
	void setQueueOpener(QueueOpenFn open, void *context);

	/// Where queues close: `close` hands the device the end of the queue `obj_id` (the
	/// accelerator kext's QUEUE_DESTROY, which stops watching its completion ring and posts its
	/// destroy). With one set, destroyQueue() posts nothing on the ring. Called with `context`.
	typedef void (*QueueCloseFn)(void *context, RgfxObjId obj_id);
	void setQueueCloser(QueueCloseFn close, void *context);

	/// Ends the queue `obj_id` on the device: through the closer where one is set, else an
	/// OBJECT_DESTROY on the ring. The device takes neither of its rings after it.
	void destroyQueue(RgfxObjId obj_id);

	/// Where the device's answers to queries come from: `ask` hands the device one whole
	/// message (its header's `type` and `size` stamped) on the control ring and waits for its
	/// answer, which it copies to `reply` (at most `capacity` bytes, its length in
	/// `*reply_size`): in the bundle, the accelerator kext's submit, which stamps the seqno.
	/// False where nothing came back. Called with `context`. With none set, a query has no
	/// answer.
	typedef bool (*AskFn)(void *context, const void *message, uint32_t size, void *reply,
	                      uint32_t capacity, uint32_t *reply_size);
	void setAsker(AskFn ask, void *context);
	/// Whether a query can have an answer: an asker is set.
	bool asks() const { return m_ask != nullptr; }

	/// Where shared events cross processes (by the tokens the accelerator kext names,
	/// RgfxSharedEvent.h): `share` names the process's shared event `event` for other processes
	/// and answers its port, a send right of the caller's, 0 where it gave none; `take` makes the
	/// process's new shared event `event` of the one `port` names, a send right the caller holds,
	/// answering the event's value in `*value`, false where it made none. Called with `context`.
	/// With none set, no event crosses.
	typedef uint32_t (*EventShareFn)(void *context, RgfxObjId event);
	typedef bool (*EventTakeFn)(void *context, uint32_t port, RgfxObjId event, uint64_t *value);
	void setEventSharer(EventShareFn share, EventTakeFn take, void *context);
	/// Whether events cross processes here: a sharer is set.
	bool sharesEvents() const { return m_eventShare != nullptr; }
	/// Whether render pipeline creates carry their descriptors' private state: the host took
	/// RGFX_FEATURE_PRIVATE_RENDER_STATE. Set once, before the first create; off by default.
	void setCarriesPrivateRenderState(bool carries) { m_privateRenderState = carries; }
	bool carriesPrivateRenderState() const { return m_privateRenderState; }
	/// Whether a texture over a buffer names its creator (createTextureFromBuffer's
	/// RgfxTextureFromBufferCreator), and a TEXTURE_DID_MODIFY_DATA its cause
	/// (textureDidModifyData's RgfxTextureDidModifyDataCause), for every texture the tiled creator
	/// made: the kext took RGFX_FEATURE_EXT_TEXTURE_CREATOR (kRgfxKextFeatureTextureCreator). Set
	/// once, before the first texture; off by default, and then each message goes as before it.
	void setCarriesTextureCreator(bool carries) { m_textureCreator = carries; }
	bool carriesTextureCreator() const { return m_textureCreator; }
	/// Whether the host makes rasterization rate maps (createRateMap, resetRateMap and
	/// queryRateMap): it took RGFX_FEATURE_RATE_MAPS. Set once, before the first map; off by
	/// default.
	void setCarriesRateMaps(bool carries) { m_rateMaps = carries; }
	/// Whether render and compute pipeline creates ask for their pipeline keys
	/// (RGFX_*_PIPELINE_ANSWER_KEY) and are posted against the answers the kext keeps for every
	/// process (RgfxRingWriter::tryPostShared): the host took RGFX_FEATURE_PIPELINE_KEYS and the
	/// route shares answers. Set once, before the first create; off by default.
	void setSharesPipelines(bool shares) { m_sharesPipelines = shares; }
	/// Keeps library `obj_id`'s content key (32 bytes, RgfxLibraryKey.hpp), which the keys of the
	/// pipelines made of it name (rgfxSharedPipelineKey), until its destroy.
	void setLibraryKey(RgfxObjId obj_id, const uint8_t *key);
	/// Whether the host picks which Managed textures are two copies on a GPU that shares the CPU's
	/// memory, and says which one is (managedTexturePlace): the kext took
	/// RGFX_FEATURE_EXT_MANAGED_PLACE. Set once, before the first texture; off by default.
	void setAsksManagedPlace(bool asks) { m_asksManagedPlace = asks; }
	bool asksManagedPlace() const { return m_asksManagedPlace; }

	/// Whether the device may make a texture over bytes the CPU writes by copying them out and
	/// back, so that a write in between is lost: where the kext offers the control ring an answered
	/// route (RgfxRingWriter::answers), as it does where the device offers the hold.
	bool makesMayCopyBack() const { return m_control.answers(); }

	/// Whether a Managed buffer lies at its CPU copy's GPU address (createManagedBuffer): the
	/// host took RGFX_FEATURE_MANAGED_AT_COPY, on a GPU that shares the CPU's memory, where a
	/// Managed buffer is its bytes. Set once, before the first buffer; off by default.
	void setManagedAtCopy(bool atCopy) { m_managedAtCopy = atCopy; }
	bool managedAtCopy() const { return m_managedAtCopy; }
	/// Whether the process's buffers over its pages blocks lie at the host's address, asked where
	/// it is read (createBufferOverPagesLater, pagesBufferAddress): the host took
	/// RGFX_FEATURE_IMPORT_ADDRESSES_LATER beside IMPORT_ADDRESSES, so it answers a block before
	/// the block's view has an address. The host offers it only where its import of memory writes
	/// none of it, so where it is off, a create over the region waits for the import
	/// (regionImported). Set once, before the first buffer; off by default.
	void setPagesLater(bool later) { m_pagesLater = later; }
	bool pagesLater() const { return m_pagesLater; }
	/// Names shared event `event` for other processes: its port, 0 where none was given.
	uint32_t shareEvent(RgfxObjId event);
	/// The process's new shared event made of the one `port` names: its id in `obj_id` and the
	/// event's value in `*value`, `posted` false where none was made (the id then names nothing).
	RgfxCreated takeSharedEvent(uint32_t port, uint64_t *value);

	// --- queries --------------------------------------------------------------

	/// The size and alignment the host's device gives a texture of shape `desc` in a heap
	/// (HEAP_TEXTURE_SIZE_AND_ALIGN, under a new id that names nothing): true with them in
	/// `*size` and `*align` where the device answered, false where no answer came back or the
	/// device refused the shape. The host's device answers a shape alike each time, so each
	/// answered shape is asked once and its answer kept; a refused one is asked again.
	bool heapTextureSizeAndAlign(const RgfxTextureDescriptor &desc, uint64_t *size,
	                             uint64_t *align);

	/// ARGUMENT_LAYOUT of `count` argument descriptors, in their order, under a new id that
	/// names nothing: the device writes the layout into the `reply_length` bytes at
	/// `reply_offset`, a block of the caller's, and answers its COMPLETE. Answers its status
	/// (RGFX_STATUS_OK; RGFX_STATUS_TOO_SMALL, with the bytes needed written; a refusal), or
	/// kRgfxNoAnswer where no answer came back.
	uint32_t argumentLayoutOfDescriptors(const RgfxArgumentDescriptor *descriptors, uint32_t count,
	                                     uint64_t reply_offset, uint64_t reply_length);

	/// ARGUMENT_LAYOUT of the argument buffer function `entry_point` of library `library`
	/// takes at `buffer_index`, specialised by `constant_count` constants where there are any;
	/// answered as argumentLayoutOfDescriptors.
	uint32_t argumentLayoutOfFunction(RgfxObjId library, const char *entry_point,
	                                  const RgfxFunctionConstant *constants,
	                                  uint32_t constant_count, uint32_t buffer_index,
	                                  uint64_t reply_offset, uint64_t reply_length);

	// --- heaps ----------------------------------------------------------------

	/// A device heap of `size_bytes`. `options` is MTLResourceOptions, `heap_type`
	/// MTLHeapType. A GPU address of `size_bytes` aligned to `align` is picked, in a Private
	/// block where the process takes them, there at a multiple of kHeapAddressAlign too from
	/// the block's first byte (RgfxIdSpace::allocPrivateAddress, blockAlign). This and the
	/// two creates after it post nothing, and answer an obj_id and a gpu_address of 0, where
	/// the context's range has no room left for the address. Where the host had no block for the
	/// heap, it makes it at an address of its own or refuses it, as createBuffer's buffer.
	RgfxCreated createHeap(uint64_t size_bytes, uint32_t options, int32_t heap_type,
	                       uint64_t align = kDefaultAddressAlign);

	/// A Shared heap over the region block at `region_offset`, whose memory the process may write
	/// once this returns (regionImported).
	RgfxCreated createHeapOverHostMemory(uint64_t size_bytes, uint32_t options, int32_t heap_type,
	                                     uint64_t region_offset,
	                                     uint64_t align = kDefaultAddressAlign);

	/// As createHeapOverHostMemory, with no GPU address of the context's: the message names 0,
	/// and the host makes the heap where its device places it, which a device that keeps a pinned
	/// address only in a block it knows (metal2vulkan-runtime's, on the Linux and Windows hosts)
	/// does for any heap over the region, whatever the pick. The create asks the heap's address
	/// (PAGES_BUFFER_ADDRESS) and waits for the answer: a heap made lies at the host's address
	/// (`sharesAddress`, none to give back), its buffers at it plus their offsets. One refused, or
	/// whose address no answer gives, is no object, its id destroyed (obj_id 0, and `status` the
	/// answer's: RGFX_STATUS_REFUSED where the host refused it, kRgfxNoAnswer where none came);
	/// one the host never got is answered as it is (refused).
	RgfxCreated createHeapOverHostMemoryAtHostAddress(uint64_t size_bytes, uint32_t options,
	                                                  int32_t heap_type, uint64_t region_offset);

	/// A Shared heap over `size_bytes` of the Shared pool's block the process holds at
	/// `pool_offset` (HEAP_OVER_POOL, where the device took RGFX_FEATURE_POOL).
	RgfxCreated createHeapOverPool(uint64_t size_bytes, uint32_t options, int32_t heap_type,
	                               uint64_t pool_offset, uint64_t align = kDefaultAddressAlign);

	/// As createHeapOverPool, at `gpu_address`, the GPU address the host gave the block (where
	/// the device took RGFX_FEATURE_POOL_ADDRESSES): no pick of the process's, so its release
	/// at the heap's drop gives nothing back.
	RgfxCreated createHeapOverPoolAt(uint64_t size_bytes, uint32_t options, int32_t heap_type,
	                                 uint64_t pool_offset, uint64_t gpu_address);

	/// A heap the process holds made again under its id, `heap`, in the GPU's memory, as createHeap
	/// makes one: the host's table holds the new one in place of the old, which it lets go once no
	/// buffer lies in it (the decoder's tables, "a make over a live id"). obj_id 0, the pick given
	/// back, where no address is left for it, the device never got it, or the host refused it: the
	/// id then names no heap, for the caller to make again.
	RgfxCreated makeHeapAgain(RgfxObjId heap, uint64_t size_bytes, uint32_t options,
	                          int32_t heap_type);

	/// As createHeapOverPoolAt, made again under the id `heap` the process holds: whether the
	/// device got it.
	bool makeHeapOverPoolAgain(RgfxObjId heap, uint64_t size_bytes, uint32_t options,
	                           int32_t heap_type, uint64_t pool_offset, uint64_t gpu_address);

	/// As createBufferAtOffset, made again under the id `buffer` the process holds: whether the
	/// device got it, or gets it before anything posted after this.
	bool makeBufferAtOffsetAgain(RgfxObjId buffer, RgfxObjId heap, uint64_t offset,
	                             uint64_t length, uint32_t options);

	// --- buffers --------------------------------------------------------------

	/// A device buffer of `length` bytes at a picked GPU address, in a Private block where the
	/// process takes them (RgfxIdSpace::allocPrivateAddress). With no address left it is no
	/// object, posting and holding nothing. No one waits for it: held where the control ring
	/// batches, as createBufferAtOffset's buffer is, and `seqno` is 0. Where the host had no
	/// block for it, the host makes it at an address of its own, not at the pick, or refuses it:
	/// the create asks which (PAGES_BUFFER_ADDRESS) and waits for the answer. A buffer made lies
	/// at the host's address (`sharesAddress`), its pick given back; one refused is no object, its
	/// id destroyed and its pick given back. Where no answer comes, or from a host that answers
	/// the ask of no such buffer, it keeps its pick.
	RgfxCreated createBuffer(uint64_t length, uint32_t options,
	                         uint64_t align = kDefaultAddressAlign);

	/// A Shared buffer over the region block at `region_offset`, whose memory the process may write
	/// once this returns (regionImported).
	RgfxCreated createBufferOverHostMemory(uint64_t length, uint32_t options,
	                                       uint64_t region_offset,
	                                       uint64_t align = kDefaultAddressAlign);

	/// As createBufferOverHostMemory, over bytes an object over the region answered the app as its
	/// `contents`: the block they lie in was imported with that object, for as long as the process
	/// holds the block, so this imports nothing and waits for nothing.
	RgfxCreated createBufferOverImportedMemory(uint64_t length, uint32_t options,
	                                           uint64_t region_offset);

	/// As createBufferOverHostMemory, with no GPU address of the context's: the message names 0,
	/// and the host makes the buffer at an address of its own, which the host's own ranges keep
	/// out of the contexts' range (RGFX_CONTEXT_VA_BASE); the answer's gpu_address is 0.
	RgfxCreated createBufferOverHostMemoryAtHostAddress(uint64_t length, uint32_t options,
	                                                    uint64_t region_offset);

	/// A Shared buffer of `length` bytes over the IOSurface pages of the shared block at
	/// `block_offset`, whose part its holders map is `block_size` bytes. No GPU address: the
	/// create names none.
	RgfxCreated createBufferOverSurfacePages(uint64_t length, uint32_t options,
	                                         uint64_t block_offset, uint64_t block_size);

	/// A Shared buffer of `length` bytes at `offset` in the view of the pages block of
	/// `block_size` bytes at `block_offset` (RgfxRegion::acquirePages), `offset` the app
	/// pointer's in its first page, at a GPU address that keeps it, as Metal's no-copy buffer's
	/// address keeps its pointer's offset in its page. The answer's `gpu_address` is the address
	/// picked, given back through releaseAddress; the buffer's is that plus `offset`.
	RgfxCreated createBufferOverPages(uint64_t length, uint32_t options, uint64_t block_offset,
	                                  uint64_t block_size, uint64_t offset);

	/// createBufferOverPages at `gpu_address`, the GPU address the host gave the block's view
	/// (RGFX_FEATURE_IMPORT_ADDRESSES, RgfxRegion::Block::gpuAddress), with no pick: the
	/// answer's `gpu_address` is that address, the host's, never given back through
	/// releaseAddress, and the buffer's is that plus `offset`. No object where the address is 0
	/// or the buffer's end would wrap.
	RgfxCreated createBufferOverPagesAt(uint64_t length, uint32_t options, uint64_t block_offset,
	                                    uint64_t block_size, uint64_t offset,
	                                    uint64_t gpu_address);

	/// createBufferOverPages at the host's address (RGFX_FEATURE_IMPORT_ADDRESSES_LATER, whose
	/// block's answer carries none), with no pick: its message names `gpu_address` 0, which the
	/// host places at the block's view's address plus `offset`. The answer's `gpu_address` is 0;
	/// the buffer's is asked of the host (pagesBufferAddress). No object where the buffer's end
	/// would wrap, nor where the host refused it, as it can where it copies the pages and has no
	/// memory for the copy: asked here where the device has less left than `length` (setMemoryRoom).
	RgfxCreated createBufferOverPagesLater(uint64_t length, uint32_t options,
	                                       uint64_t block_offset, uint64_t block_size,
	                                       uint64_t offset);

	/// The GPU address of `buffer`, one the host placed (createBufferOverPagesLater), asked of the
	/// host (PAGES_BUFFER_ADDRESS), which answers once the buffer lies there. What the control ring
	/// holds is posted first, the buffer's create among it. 0 where no asker is set, the route
	/// refused a held message, no answer came, the host refused the buffer's create, or it knows no
	/// such buffer of the process's.
	uint64_t pagesBufferAddress(RgfxObjId buffer);

	/// The memory the device has left for GPU objects, as the kext's last batch told it
	/// (rgfxSubmitBatchOut): MiB, plus 1, 0 where it tells none.
	void setMemoryRoom(uint32_t told) { m_memoryRoom.store(told, std::memory_order_relaxed); }

	/// Whether the host laid the Managed texture `texture` over its CPU copy (`*over`), or keeps it
	/// in two copies, asked of the host (MANAGED_TEXTURE_PLACE), which answers once it has made the
	/// texture and waits for none of the GPU's work. What the control ring holds is posted first,
	/// the texture's create among it. False, `*over` false, where nothing was answered: no asker is
	/// set, a held message did not go, or no answer came; a later ask may be answered.
	bool managedTexturePlace(RgfxObjId texture, bool *over);

	/// A buffer at `offset` in the heap `heap`. No one waits for it: where the control ring
	/// batches (RgfxRingWriter::postLater), it is held to go with the messages around it, before
	/// anything posted after it and before any command buffer committed after it
	/// (postHeldCreates), and `seqno` is 0.
	RgfxCreated createBufferAtOffset(RgfxObjId heap, uint64_t offset, uint64_t length,
	                                 uint32_t options);

	/// A Managed buffer of `length` bytes at a GPU address picked as createBuffer's, its CPU copy
	/// the first `length` bytes of the Shared buffer `cpu_buffer` over the process's memory (`MANAGED_BUFFER_CREATE`,
	/// where the device took RGFX_FEATURE_MANAGED_BUFFER_SLABS), whose bytes from `zeroFrom` to
	/// the length read zero as it is posted (RgfxManagedBufferZero): the host's GPU copy, where
	/// it keeps one, starts with zeros there rather than the CPU copy's bytes. A `zeroFrom` of
	/// `length` or more says nothing of them (sent as `length`). The pick holds `offset` bytes
	/// more, and the buffer's address is the pick plus `offset`, as a no-copy buffer's over the
	/// app's pages keeps its pointer's offset in its page (createBufferOverPages). The answer's
	/// `gpu_address` is the address picked, given back through releaseAddress. No one waits for
	/// it: held where the control ring batches, as createBufferAtOffset's buffer is.
	///
	/// Where the host makes Managed buffers at their copies (managedAtCopy), there is no pick:
	/// the buffer's address is `copy_address`, the GPU address of `cpu_buffer`'s first byte, as
	/// its create gave it, and the answer's `gpu_address` that less `offset`, so the buffer's is
	/// still the answer's plus `offset`. The answer `sharesAddress`: the address goes back with
	/// the copy. No object where `copy_address` is 0 or less than `offset`.
	RgfxCreated createManagedBuffer(RgfxObjId cpu_buffer, uint64_t length, uint32_t options,
	                                uint64_t zeroFrom, uint64_t align = kDefaultAddressAlign,
	                                uint64_t offset = 0, uint64_t copy_address = 0);

	/// createManagedBuffer where the host makes Managed buffers at their copies (managedAtCopy) and
	/// placed `cpu_buffer` itself (createBufferOverPagesLater), whose address the process has not
	/// asked: its message names `gpu_address` 0, which the host places at the copy. The answer's
	/// `gpu_address` is 0; the buffer's is asked of the host where the app reads it
	/// (pagesBufferAddress), and until then the host knows that no one holds it, so a suspended VM
	/// can come back on a GPU whose driver gives the pages another address.
	RgfxCreated createManagedBufferLater(RgfxObjId cpu_buffer, uint64_t length, uint32_t options,
	                                     uint64_t zeroFrom);

	/// The process wrote `length` bytes at `location` of Managed buffer `buffer`'s CPU copy
	/// (`didModifyRange:`): every command buffer committed after it sees them. Held where the
	/// control ring batches, as createBufferAtOffset's buffer is, so a commit posts it first.
	/// False where the message was neither held nor posted: it waits (postWaitingWrites).
	bool bufferDidModifyRange(RgfxObjId buffer, uint64_t location, uint64_t length);

	/// The process changed the bytes texture `texture` lies over (`didModifyData`, SPI, or a
	/// `replaceRegion:` of its level 0, as `cause` says, with the texture's creator): a
	/// mipmapped texture over a buffer takes them again at its next use in a command buffer
	/// committed after it. `cause` follows the message where the kext took TEXTURE_CREATOR
	/// (carriesTextureCreator), and none otherwise. False where the message was not posted: it
	/// waits (postWaitingWrites).
	bool textureDidModifyData(RgfxObjId texture, const RgfxTextureDidModifyDataCause &cause);

	/// The identity of buffer `buffer`, a no-copy buffer the host reads in place, leaves the
	/// process's Metal with no message, by the act `kind` (RGFX_BUFFER_ESCAPED_*): a message no one
	/// waits for (postUnwaited), held or posted before anything posted after it and before any
	/// command buffer committed after it, so the host has it before any command buffer that could
	/// use the identity. False where it was neither held nor posted.
	bool bufferEscaped(RgfxObjId buffer, uint32_t kind);

	// --- textures -------------------------------------------------------------

	/// Gives a texture's resource id back as the texture goes (RgfxIdSpace::freeResourceId).
	void releaseResourceId(uint64_t resource_id);

	/// Gives the GPU address a create picked back, once the object's destroy is posted
	/// (RgfxIdSpace::freeAddress).
	void releaseAddress(uint64_t gpu_address);

	/// Whether the device never got the create `created` describes (its message went nowhere:
	/// the kext refused it, or the ring had no room), so no object of that id exists there: the
	/// caller makes none, as Metal answers nil for an object it cannot make. Gives back the GPU
	/// address and resource id it picked then, as no destroy will follow; an address it
	/// `sharesAddress` with another object stays that object's.
	bool refused(const RgfxCreated &created);

	/// A texture of shape `desc`. When `heap` is RGFX_OBJ_NONE the texture is
	/// device-placed at a picked GPU address, whose range holds `span` bytes (its
	/// allocatedSize), as a buffer's holds its length; otherwise it lies at
	/// `heap_offset` in `heap`. A resource id is picked either way. No one waits for it: held
	/// where the control ring batches, as createBufferAtOffset's buffer is. Where the device has
	/// little memory left, a device-placed one's create asks whether it was made, and one the
	/// host refused is no object, every field 0 (setMemoryRoom); so do createManagedTexture's
	/// and createSharedTexture's.
	RgfxCreated createTexture(const RgfxTextureDescriptor &desc, RgfxObjId heap = RGFX_OBJ_NONE,
	                          uint64_t heap_offset = 0, uint64_t align = kDefaultAddressAlign,
	                          uint64_t span = 1);

	/// A Managed texture of shape `desc` at a picked GPU address, whose CPU copy is the Shared
	/// buffer `cpu_buffer` over a block, of blocks `bytes_per_block` bytes and `block_width` by
	/// `block_height` texels (RgfxManagedLayout.hpp), `flags`
	/// RGFX_MANAGED_TEXTURE_LINEAR or 0, the address's range `span` bytes (its allocatedSize). A
	/// resource id is picked. No one waits for it: held where the control ring batches, as
	/// createBufferAtOffset's buffer is.
	RgfxCreated createManagedTexture(const RgfxTextureDescriptor &desc, RgfxObjId cpu_buffer,
	                                 uint32_t bytes_per_block, uint32_t block_width,
	                                 uint32_t block_height, uint32_t flags,
	                                 uint64_t align = kDefaultAddressAlign, uint64_t span = 1);

	/// The process wrote the texels of `size` at `origin` of `level` and `slice` of Managed
	/// texture `texture`'s CPU copy (`replaceRegion:`): every command buffer committed after it
	/// sees them. False where the message was not posted: it waits (postWaitingWrites).
	bool textureReplaceRegion(RgfxObjId texture, uint32_t level, uint32_t slice,
	                          const uint32_t origin[3], const uint32_t size[3]);

	/// A view of a texture (RGFX_CMD_TEXTURE_VIEW): `view`'s parent, format, flags, type, levels,
	/// slices and swizzle, with its id and resource id picked; `view`'s own are not read. No one
	/// waits for it: held where the control ring batches, as createBufferAtOffset's buffer is.
	RgfxCreated createTextureView(const RgfxTextureView &view);

	/// A texture of shape `desc` over the buffer `buffer` from `offset`, each row
	/// `bytes_per_row` apart, made by the guest's creator `creator` names, which follows the
	/// message where the kext took TEXTURE_CREATOR (carriesTextureCreator,
	/// RgfxCreatorTextureMessage), and none otherwise. A resource id is picked. `answered` (a
	/// buffer over pages a BUFFER_OVER_PAGES made) posts it through the control ring's answered
	/// route, which returns once the device made it, where the route has one
	/// (RgfxRingWriter::tryPostAnswered): `status` is then its COMPLETE's, RGFX_STATUS_OK where
	/// the device made it and RGFX_STATUS_REFUSED where it did not, or kRgfxNoAnswer where none
	/// came back. Posted unanswered, `status` stays RGFX_STATUS_OK. `asked` (any other buffer
	/// the CPU writes, a texture over which the device answers no create of) posts it as any, then
	/// asks whether the device made it (PAGES_BUFFER_ADDRESS), which it answers once it carried the
	/// create out, so this returns no sooner either: one it refused is no object, every field 0.
	/// It asks only where a make may write the buffer's bytes (makesMayCopyBack).
	RgfxCreated createTextureFromBuffer(RgfxObjId buffer, uint64_t offset, uint64_t bytes_per_row,
	                                    const RgfxTextureDescriptor &desc,
	                                    const RgfxTextureFromBufferCreator &creator,
	                                    bool answered = false, bool asked = false);

	/// A texture of shape `desc` that other processes may open by its handle
	/// (RGFX_CMD_SHARED_TEXTURE_CREATE, newSharedTextureWithDescriptor:): the host makes its
	/// storage, of the host's own address and index, and the texture a view over all of it at a
	/// picked resource id. No GPU address is picked. Posted at once, so the kext's name of it,
	/// which follows on the control ring, finds it.
	RgfxCreated createSharedTexture(const RgfxTextureDescriptor &desc, uint64_t span);

	/// An id and a resource id for a texture another process's handle opens, which the kext's
	/// import makes (SHARED_TEXTURE_IMPORT): nothing is posted, `posted` false, so refused() gives
	/// the resource id back where the import made nothing.
	RgfxCreated takeTextureIds();

	/// As createTextureFromBuffer, by newLinearTextureWithDescriptor:offset:bytesPerRow:
	/// bytesPerImage:'s form (RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER), which takes a 2D array, with
	/// the bytes between its slices the guest asked, `bytes_per_image`.
	RgfxCreated createLinearTextureFromBuffer(RgfxObjId buffer, uint64_t offset,
	                                          uint64_t bytes_per_row, uint64_t bytes_per_image,
	                                          const RgfxTextureDescriptor &desc,
	                                          bool answered = false, bool asked = false);

	/// A texture of shape `desc` over plane `plane` of the IOSurface `iosurface_id`,
	/// lying over the buffer `buffer` (this process's copy of the surface) from
	/// `offset`, each row `bytes_per_row` apart, the copy's writers (RgfxSurfaceWriters)
	/// `writers_offset` bytes into the buffer (RGFX_SURFACE_NO_WRITERS for none), the
	/// surface's `facts` after it (RgfxSurfaceTextureMessage). A resource id is picked.
	RgfxCreated createTextureFromIOSurface(RgfxObjId buffer, uint64_t offset,
	                                       uint64_t bytes_per_row, uint32_t iosurface_id,
	                                       uint32_t plane, const RgfxTextureDescriptor &desc,
	                                       uint64_t writers_offset,
	                                       const RgfxSurfaceFacts &facts);

	// --- state objects --------------------------------------------------------

	/// A sampler state. With an asker set, the device answers the create (SAMPLER_STATE):
	/// `status` is its status, and `resource_id` the sampler's gpuResourceID, the id the host's
	/// device numbers it by; `posted` is false where no answer came back. Without one the create
	/// goes on the ring unanswered, with no resource id.
	RgfxCreated createSampler(const RgfxSamplerParams &params);

	/// A rasterization rate map of `shape` (RATE_MAP_CREATE), asked of the device, whose answer,
	/// the map's state (RATE_MAP_STATE), lands in `*state`: `status` is its status, `posted`
	/// false where no answer came back. No message goes where the host makes no maps
	/// (setCarriesRateMaps), where no asker is set, or where the message is past what the kext takes
	/// of a lifecycle message (half the control ring): `status` is then kRgfxNoAnswer.
	RgfxCreated createRateMap(const RgfxRateMapShape &shape, RgfxRateMapState *state);

	/// Compiles map `map` again from `shape` (RATE_MAP_RESET, `resetUsingDescriptor:`), its new
	/// state in `*state`. The device's status, or kRgfxNoAnswer, as createRateMap.
	uint32_t resetRateMap(RgfxObjId map, const RgfxRateMapShape &shape, RgfxRateMapState *state);

	/// One of map `map`'s answers that takes an argument (RATE_MAP_QUERY, `query` an
	/// RGFX_RATE_MAP_QUERY_*, `at` its layer or offset, `buffer` a copy's buffer, `x` and `y` a
	/// coordinate), its values in `values`. The device's status, or kRgfxNoAnswer, as
	/// createRateMap; `values` is zeroed where it is not RGFX_STATUS_OK.
	uint32_t queryRateMap(RgfxObjId map, uint32_t query, uint64_t at, RgfxObjId buffer, float x,
	                      float y, uint64_t values[3]);

	/// The handle of `function` (FUNCTION_HANDLE_CREATE), one of the functions compute pipeline
	/// `pipeline` links, asked of the device, whose answer (FUNCTION_POINTER_STATE) lands in
	/// `*state`: `status` is its status (RGFX_STATUS_NOT_FOUND where the pipeline links no such
	/// function, Metal's nil), `posted` false where no answer came back. No message goes where no
	/// asker is set, or where the message is past what the kext takes of a lifecycle message:
	/// `status` is then kRgfxNoAnswer.
	RgfxCreated createFunctionHandle(RgfxObjId pipeline, const RgfxLinkedFunctionRef &function,
	                                 RgfxFunctionPointerState *state);

	/// A visible function table of `count` entries of compute pipeline `pipeline`
	/// (FUNCTION_TABLE_CREATE), asked as createFunctionHandle: the state holds the table's
	/// gpuResourceID, allocatedSize and resourceOptions.
	RgfxCreated createFunctionTable(RgfxObjId pipeline, uint64_t count,
	                                RgfxFunctionPointerState *state);

	/// Sets `count` of table `table`'s entries from `first` to the handles `handles` names (0 a
	/// nil entry) through FUNCTION_TABLE_SET messages, which the device does not answer and
	/// carries out before any command buffer the process posts after them: as many as the kext's
	/// lifecycle messages take, each of a run of the entries, posted or waiting
	/// (postWaitingWrites). False where no message holds an entry.
	bool setFunctionTable(RgfxObjId table, uint64_t first, const RgfxObjId *handles,
	                      uint64_t count);

	/// A depth/stencil state.
	RgfxCreated createDepthStencil(uint32_t depth_compare, bool depth_write_enabled,
	                               const RgfxStencilDescriptor &front,
	                               const RgfxStencilDescriptor &back);

	// --- shaders --------------------------------------------------------------

	/// A library from `byte_length` bytes of .metallib or AIR at `bytes`,
	/// forwarded unchanged, with their content key where `key` (32 bytes) is not
	/// null. `posted` is false when the message (its header plus the bytes, rounded
	/// to a multiple of 8) does not fit the ring; `status` is the device's answer.
	RgfxCreated createLibrary(const void *bytes, uint64_t byte_length,
	                          const uint8_t *key = nullptr);

	/// A dynamic library of library `library` (DYNAMIC_LIBRARY_CREATE): `status` is the
	/// device's answer (RGFX_STATUS_OK where it made it), `posted` false where the ring had no
	/// room.
	RgfxCreated createDynamicLibrary(RgfxObjId library);

	/// A LIBRARY_LOOKUP of the library whose `slice_size` bytes have the content
	/// key `key` (32 bytes), under a new id: `status` RGFX_STATUS_OK where the device
	/// holds it, and the id names it; any other where it does not, and the caller
	/// makes the library from its bytes (kRgfxNoAnswer where no answer came back).
	RgfxCreated lookupLibrary(const uint8_t *key, uint64_t slice_size);

	/// A new object id for a library streamed in chunks (postLibraryChunk), which
	/// every chunk of that library names.
	RgfxObjId allocLibraryId();

	/// One LIBRARY_FROM_REGION chunk of library `obj_id`: the `byte_length` bytes
	/// at `chunk_offset` of its `total_length`, which the caller copied to
	/// `region_offset` in the device's region. The host writes `ack_value` at
	/// `ack_offset` once it has copied them out. Returns whether the message posted
	/// (false when the ring has no room). `key` (32 bytes) is the library's content
	/// key, or null. The library's last chunk is answered once the library is made:
	/// `*out_status` (when not null) is the answer, or kRgfxNoAnswer.
	bool postLibraryChunk(RgfxObjId obj_id, uint64_t region_offset, uint64_t byte_length,
	                      uint64_t total_length, uint64_t chunk_offset, uint64_t ack_offset,
	                      uint64_t ack_value, const uint8_t *key = nullptr,
	                      uint32_t *out_status = nullptr);

	// --- pipelines ------------------------------------------------------------

	/// A render pipeline from `params`. The functions, label and vertex
	/// descriptor are packed into the message tail; the colour attachments are
	/// inline. The create is answered by the host with an RgfxPipelineReflection
	/// carrying the returned `seqno`, read off the queue's completion ring (the
	/// reply-ring reader is a later transport piece; `RgfxCreated::seqno` is the
	/// key the reply is matched by). `posted` is false when the message does not
	/// fit the ring. With `post`, the create is posted against the known pipelines
	/// (RgfxPipelinePost).
	RgfxCreated createRenderPipeline(const RgfxRenderPipelineParams &params,
	                                 RgfxPipelinePost *post = nullptr);

	/// A mesh render pipeline from `params` (RGFX_CMD_MESH_RENDER_PIPELINE_CREATE, where the
	/// host makes mesh pipelines: RGFX_FEATURE_MESH_PIPELINES), answered as createRenderPipeline
	/// is, the mesh stages' limits after the reflection. Every create waits for its answer.
	RgfxCreated createMeshRenderPipeline(const RgfxMeshRenderPipelineParams &params);

	/// A compute pipeline from `params`, answered as createRenderPipeline is.
	RgfxCreated createComputePipeline(const RgfxComputePipelineParams &params,
	                                  RgfxPipelinePost *post = nullptr);

	/// Takes the answers the route keeps for the process's deferred pipeline creates, waiting
	/// first for the one at `seqno` (RgfxRingWriter::awaitAnswer): false where it keeps none.
	bool awaitAnswer(uint64_t seqno) { return m_control.awaitAnswer(seqno); }

	// --- sync objects ---------------------------------------------------------

	/// An event.
	RgfxCreated createEvent();
	/// A fence.
	RgfxCreated createFence();
	/// A shared event starting at `initial_value`.
	RgfxCreated createSharedEvent(uint64_t initial_value);
	/// The CPU set shared event `event` to `value` (`setSignaledValue:`); the host's only rises.
	/// False where the message was not posted: it waits (postWaitingWrites).
	bool setSharedEventValue(RgfxObjId event, uint64_t value);

	// --- indirect command buffers ---------------------------------------------

	/// An indirect command buffer of the descriptor `desc` carries (its header and obj_id are
	/// stamped here, and the obj_id picked). With an asker set, the device answers the create
	/// (ICB_STATE): `status` is its status, and `resource_id` the buffer's gpuResourceID, the id
	/// the host's device numbers it by; `posted` is false where no answer came back. Without one
	/// the create goes on the ring unanswered, with no resource id.
	RgfxCreated createIcb(const RgfxIcbCreate &desc);

	/// One CPU encode into the indirect command buffer `icb`: a record of `op` (an
	/// RGFX_ICB_OP_*) on command `index` (a reset range's location), its body the `size` bytes
	/// at `body` (a multiple of 8, 0 for none). It waits with the device's other records, in
	/// call order, until flushIcbWrites() or a destroy() posts them, or until its buffer's
	/// message would pass the largest the control ring takes, when that message goes at once.
	void icbRecord(RgfxObjId icb, uint16_t op, uint32_t index, const void *body, uint16_t size);

	/// Posts every waiting write: the slots written since the last flush (ICB_SLOTS and
	/// ICB_SLOTS_IN_PAGES, their runs, RgfxIcbSlotTable.hpp), then the records (ICB_WRITE, one message for each buffer's run of
	/// records), so the device carries them out before any command buffer the process posts after
	/// this returns; those the ring refuses wait (postWaitingWrites), a refused ICB_SLOTS of
	/// several buffers as one for each. One load where none waits.
	RgfxIcbFlush flushIcbWrites();

	/// The slots `slots` were written since the last flush: they go on the list the next flush
	/// takes, once a flush cycle (as their `pending` flag turns on).
	void icbSlotsPending(RgfxIcbSlotTable *slots);

	/// Posts what `slots` were written since the last flush, now, ahead of the records that
	/// follow: their buffer turned to records (RgfxIcbSlotTable::toRecords).
	void flushIcbSlots(RgfxIcbSlotTable *slots);

	/// `slots` go, their buffer's destroy posted: off the list, and their bytes given back.
	void forgetIcbSlots(RgfxIcbSlotTable *slots);

	/// The most bytes of slots the process's buffers hold together: under a tenth of the region
	/// room an app has (about 400 MiB), so slots never starve its Shared buffers. A buffer whose
	/// slots would pass it takes records.
	static constexpr uint64_t kIcbSlotBytes = 32ull << 20;

	/// Room for `bytes` more of slots inside kIcbSlotBytes: taken, where it fits.
	bool reserveIcbSlotBytes(uint64_t bytes);
	/// Gives back `bytes` reserveIcbSlotBytes took.
	void releaseIcbSlotBytes(uint64_t bytes);

	// --- video ----------------------------------------------------------------

	/// A video session of codec `codec` (RGFX_VIDEO_CODEC_*) in direction `direction`
	/// (RGFX_VIDEO_DECODE or RGFX_VIDEO_ENCODE), which video encoders name. Not answered.
	RgfxCreated createVideoSession(uint32_t codec, uint32_t direction);

	// --- command buffers in flight ----------------------------------------------

	/// A command buffer of the process's committed, with a completion to come: its serial, which
	/// commandBufferDone() takes back once (RgfxRetireGate::committed).
	uint64_t commandBufferCommitted() { return m_retires.committed(); }

	/// The command buffers whose commitAndWaitUntilSubmitted returned before the host took them,
	/// which a note of a CPU write (bufferDidModifyRange, textureDidModifyData,
	/// textureReplaceRegion) waits for first.
	RgfxOwedTakes &owedTakes() { return m_owedTakes; }
	/// The buffer `serial` is done: completed by the host, failed, or gone without its
	/// completion. Runs the destroys' give-backs that waited for it alone.
	void commandBufferDone(uint64_t serial) { m_retires.completed(serial); }
	/// The destroys' give-backs that wait for command buffers now.
	size_t heldGiveBacks() const { return m_retires.held(); }

	// --- destroy --------------------------------------------------------------

	/// Drops the host handle for `obj_id` (an object of any kind, a queue
	/// included: the host handle table knows the kind), after the waiting ICB records, which may
	/// name it, then runs `after` (when set): what the host object lay over (its GPU address, its
	/// resource id, its heap's bytes) goes back once the host is told to drop it, and once the
	/// host has completed every command buffer the process committed before this call
	/// (RgfxRetireGate): at once where none is in flight, else at the last one's completion. Where the
	/// destroy does not reach the ring (the kext refused it, as it does where its control ring
	/// stays full), the host still holds the object: the destroy and its `after` wait, behind any
	/// destroy waiting before them, and go out at the next destroy() or postWaitingDestroys(), so
	/// nothing reuses what the object lay over until the host has dropped it. Returns whether
	/// this destroy reached the ring now.
	///
	/// Where the route batches (RgfxRingWriter::batches), the destroy is held to go with others in
	/// one call instead (RgfxRingWriter::postLater), unless `atOnce`, and `after` goes to the gate
	/// at once: whatever reuses what it gives back, a create or a block's free, is posted after
	/// the held destroys, so the host still drops the object first. A destroy the host orders other
	/// contexts' messages by goes `atOnce`: a texture over an IOSurface, which a present of the
	/// surface waits for (docs/graphics-kext/design.md, "Destroys and heap-placed buffers go
	/// together").
	bool destroy(RgfxObjId obj_id, std::function<void()> after = {}, bool atOnce = false);

	/// Posts the writes that wait (postWaitingWrites), then the destroys waiting (destroy()), in
	/// the order they were made, each one's `after` handed to the gate once it is on the ring,
	/// until one is refused again. One load each where none waits. Returns whether no write
	/// waits to be posted and no destroy waits now.
	bool postWaitingDestroys();

	/// Posts the writes into objects the device has that wait, in the order they began to, until
	/// one is refused again: the writes the ring did not take when they were made (the kext's
	/// control ring stayed full 5 s, a host that stopped reading, or the device stopped). They are
	/// a Managed buffer's range, a Managed texture's region and a texture's didModifyData (the
	/// notes that bring the CPU's bytes to the GPU's copy), an indirect command buffer's records
	/// and slots, a visible function table's entries and a shared event's value. Returns whether
	/// none waits now. One load where none waits.
	///
	/// A write waits behind those waiting before it, which go first at the next write, at a
	/// destroy, at a commit, and from a timer every kWriteRetryNs while any waits: so a shared
	/// event's value, which GPU work already posted may wait for, goes once the ring takes posts
	/// again, though the process posts nothing more. A commit posts them before its command
	/// buffer, which fails, unposted, where one still waits, as it may read what the write
	/// changes, or signal the event after it: every command buffer committed after a write sees
	/// it, or fails. A destroy waits behind them, as a write may name its object (a record's
	/// pipeline or buffer, a table's function), and drops those into its object alone, which no
	/// command buffer committed after the destroy reads. A note copies the CPU copy's bytes as
	/// they are when the host takes it, so a note equal to one waiting waits no second time. With
	/// kMaxWaitingWrites, or kMaxWaitingWriteBytes, waiting, the next is lost, and this answers
	/// false from then on: every later commit fails. So it does once the device stopped
	/// (stopWaitingWrites).
	bool postWaitingWrites();

	/// The device stopped (the kext closed the process's completions): the writes waiting go
	/// nowhere, none waits from here, the timer ends, and postWaitingWrites answers false.
	void stopWaitingWrites();

	/// The most writes that wait at once (postWaitingWrites), and their most bytes: one an app's
	/// call, each call 5 s in the kext on a stalled host behind those waiting; an ICB_WRITE is up
	/// to half the control ring.
	static constexpr size_t kMaxWaitingWrites = 4096;
	static constexpr size_t kMaxWaitingWriteBytes = size_t{16} << 20;

	/// How long the timer that posts the writes waiting waits between tries (postWaitingWrites).
	static constexpr uint64_t kWriteRetryNs = 1000000000;

	/// Posts what the control ring holds to go together (RgfxRingWriter::postLater), as a command
	/// buffer's commit does before the buffer goes on its ring, which the host reads after the
	/// control ring's messages posted before it: whether nothing but destroys stays held, so no
	/// create the buffer may name, nor a Managed buffer's range it may read. Destroys left held
	/// wait for a later post, as refused ones do. What another thread holds once the post is made
	/// is not counted (RgfxRingWriter::flushLeavesBut): the buffer cannot name it.
	bool postHeldCreates();

	/// The control ring's writer, where a command buffer's commit may hand its publish to the held
	/// messages instead of posting them first (RgfxPublishVia): the route takes it
	/// (RgfxRingWriter::publishesQueues) and nothing else goes between them, no encode into an
	/// indirect command buffer, a refused destroy nor a write waiting (flushIcbWrites,
	/// postWaitingDestroys, postWaitingWrites). Else null, and the commit posts them first
	/// (postHeldCreates).
	RgfxRingWriter *publishVia() const
	{
		return m_control.publishesQueues() && !m_icbPending.load(std::memory_order_acquire) &&
		               !m_destroysWaiting.load(std::memory_order_acquire) &&
		               !m_writes->waiting.load(std::memory_order_acquire)
		           ? &m_control
		           : nullptr;
	}

	/// The default alignment for a picked GPU address when the caller names none.
	/// The caller passes a caps-derived alignment where Metal demands one; this
	/// is a safe floor for the first slice.
	static constexpr uint64_t kDefaultAddressAlign = 256;

	/// What a device heap's GPU address is a multiple of, from its Private block's first
	/// byte (createHeap): 256 KiB, the largest image alignment measured on the hosts' GPUs (a
	/// multisample target on an RX 7900 XTX; 64 KiB on a Radeon 780M and an Iris Xe, 1 KiB on
	/// an RTX 3090). The host binds a heap's texture at the heap's offset in the block's memory
	/// plus the texture's offset, which Metal's rule aligns, and metal2vulkan-runtime refuses one
	/// whose place there is off the image's alignment; the block's memory starts at a multiple
	/// of 2 MiB there.
	static constexpr uint64_t kHeapAddressAlign = 0x40000;

private:
	RgfxRingWriter &m_control;
	RgfxIdSpace &m_ids;
	QueueOpenFn m_queueOpen = nullptr;
	void *m_queueOpenContext = nullptr;
	QueueCloseFn m_queueClose = nullptr;
	void *m_queueCloseContext = nullptr;
	AskFn m_ask = nullptr;
	void *m_askContext = nullptr;
	EventShareFn m_eventShare = nullptr;
	EventTakeFn m_eventTake = nullptr;
	bool m_privateRenderState = false;
	bool m_textureCreator = false;
	bool m_asksManagedPlace = false;
	bool m_rateMaps = false;
	bool m_managedAtCopy = false;
	bool m_pagesLater = false;
	bool m_sharesPipelines = false;
	void *m_eventContext = nullptr;

	// `created`, a Private buffer or heap whose pick lies in no block the host gave, at the address
	// the host made it at, or no object where the host refused it (createBuffer).
	RgfxCreated atHostAddress(const RgfxCreated &created);
	// `created`, or no object where the host refused it, as Metal answers where memory runs out:
	// its id destroyed, its pick and resource id given back. `*answer` is the host's
	// (askAddress), its type 0 where none came.
	RgfxCreated madeOrNone(const RgfxCreated &created, RgfxPagesAnswer *answer);
	// `created`, once the device made it where `asked` (createTextureFromBuffer's `asked`).
	RgfxCreated madeOverBytes(const RgfxCreated &created, bool asked);
	// `created`, a buffer or heap over a block of the region, once the block's memory may be
	// written. A Windows host's import of memory writes the first byte of each of its pages back as
	// it found it there, so a byte the process writes meanwhile is lost: where the host does not
	// say that its imports write nothing (setPagesLater), this waits until it has carried the create
	// out (madeOrNone). Every create that is a block's first object ends here, before its caller has
	// the object, so no caller writes too early.
	RgfxCreated regionImported(const RgfxCreated &created);
	// Posts a BUFFER_OVER_HOST_MEMORY at a pick of the process's: createBufferOverHostMemory
	// before its wait.
	RgfxCreated postBufferOverHostMemory(uint64_t length, uint32_t options, uint64_t region_offset,
	                                     uint64_t align);
	// `created`, a texture of `bytes` whose memory is its own. The host refuses one it has no
	// memory for, which it can only where the device has little left (setMemoryRoom): this asks
	// whether the texture was made (madeOrNone) once the process's textures since its last ask
	// come to more than half of that, so with 5 GiB left once in 2.5 GiB of textures, and with
	// less than a MiB at each. One of kFreshRoomBytes or more goes by what is left as it is made.
	static constexpr uint64_t kFreshRoomBytes = 16u << 20;
	RgfxCreated asTold(const RgfxCreated &created, uint64_t bytes);
	// Asks the host where the process's buffer or heap `object` lies (PAGES_BUFFER_ADDRESS), what
	// the control ring holds posted first, the object's create among it. False where no asker is
	// set, the route refused a held message or no answer came.
	bool askAddress(RgfxObjId object, RgfxPagesAnswer *answer);

	// Each keyed library's content key (setLibraryKey), by its id, under m_libraryKeysLock.
	std::mutex m_libraryKeysLock;
	std::unordered_map<RgfxObjId, RgfxLibraryContentKey> m_libraryKeys;
	// setMemoryRoom, and the bytes of the textures made since the last ask (asTold).
	std::atomic<uint32_t> m_memoryRoom{0};
	std::atomic<uint64_t> m_texturesUnasked{0};
	// Posts the pipeline create of `type`, the `head_n` bytes at `head` then `tail`, zeros to a
	// multiple of 8, into `out`: against `post`'s known pipelines, then the kext's answers of
	// every process, where it can. Nothing where the message is larger than the control ring takes.
	void postPipeline(uint32_t type, const void *head, uint32_t head_n,
	                  const std::vector<uint8_t> &tail, RgfxCreated &out, RgfxPipelinePost *post);
	// Posts the BUFFER_OVER_PAGES of `out`'s object at `out.gpu_address` plus `offset`
	// (createBufferOverPages, createBufferOverPagesAt), its posting and seqno into `out`.
	void postBufferOverPages(RgfxCreated &out, uint64_t length, uint32_t options,
	                         uint64_t block_offset, uint64_t block_size, uint64_t offset);
	// Posts the MANAGED_BUFFER_CREATE of a new id at `gpu_address` (createManagedBuffer,
	// createManagedBufferLater), its id, posting and seqno into `out`.
	void postManagedBuffer(RgfxCreated *out, RgfxObjId cpu_buffer, uint64_t length, uint32_t options,
	                       uint64_t zeroFrom, uint64_t gpu_address);

	// heapTextureSizeAndAlign's answers, by the shape's bytes, under m_sizesLock.
	typedef std::array<uint8_t, sizeof(RgfxTextureDescriptor)> SizeKey;
	struct SizeKeyHash {
		size_t operator()(const SizeKey &key) const;
	};
	struct SizeAnswer {
		uint64_t size;
		uint64_t align;
	};
	std::mutex m_sizesLock;
	std::unordered_map<SizeKey, SizeAnswer, SizeKeyHash> m_sizes;

	// The destroys the ring did not take (destroy()), in the order they were made, under
	// m_destroyLock, each posted under it so they reach the ring in that order; m_destroysWaiting
	// says whether any waits.
	struct WaitingDestroy {
		RgfxObjId obj;
		std::function<void()> after;
	};
	std::mutex m_destroyLock;
	std::atomic<bool> m_destroysWaiting{false};
	std::deque<WaitingDestroy> m_destroys;
	// The destroys' give-backs, held for the command buffers committed before each destroy.
	RgfxRetireGate m_retires;
	RgfxOwedTakes m_owedTakes;
	// Posts OBJECT_DESTROY of `obj_id`: whether it reached the ring.
	bool postDestroy(RgfxObjId obj_id);

	// A write the ring did not take (postWaitingWrites): the object it writes into, and its
	// message.
	struct WaitingWrite {
		RgfxObjId obj;
		uint32_t type;
		std::vector<uint8_t> bytes;
	};
	// The writes waiting, in the order they began to, shared with the timer that posts them,
	// which may fire once the serializer is gone: `control` is null from then. Each is posted
	// under `lock`, so a destroy's forgetWaitingWrites, under it too, comes after any write of its
	// object on its way; `waiting` says whether any waits or one was lost (`lost`); `armed`
	// whether the timer is set; `stopped` whether the device stopped.
	struct WaitingWrites {
		std::mutex lock;
		std::atomic<bool> waiting{false};
		std::deque<WaitingWrite> writes;
		size_t bytes = 0;
		bool lost = false;
		bool stopped = false;
		bool armed = false;
		RgfxRingWriter *control = nullptr;
		// Posts the writes waiting, in order, until one is refused: whether none waits and none
		// was lost. Caller holds `lock`.
		bool postLocked();
	};
	std::shared_ptr<WaitingWrites> m_writes;
	// Posts a write into object `obj` (postWaitingWrites) behind those waiting, which go first:
	// held where `unwaited` (postUnwaited), else at once. Where it is refused, or one before it
	// is refused again, it waits. Whether it was held or posted now.
	bool postWrite(RgfxObjId obj, uint32_t type, const void *message, uint32_t size,
	               bool unwaited = false);
	// postWrite's post: behind those waiting, which go first; false, posting nothing, where one
	// of them is refused again or this one is.
	bool tryWrite(uint32_t type, const void *message, uint32_t size, bool unwaited);
	// postWrite's wait: the write into `obj` waits behind those waiting, or is lost past the
	// caps, and the timer is set.
	void waitWrite(RgfxObjId obj, uint32_t type, const void *message, uint32_t size);
	// Drops the writes into `obj` that wait: its destroy goes now. One load where none waits.
	void forgetWaitingWrites(RgfxObjId obj);
	// Whether a write waits to be posted (none once one was lost and the rest went, or the device
	// stopped). One load where none waits.
	bool writesQueued();
	// Sets the timer that posts the writes waiting. Caller holds m_writes->lock.
	void armWriteRetry();
	// The timer's turn: `context` is a std::shared_ptr<WaitingWrites> it owns.
	static void retryWaitingWrites(void *context);

	// Posts `out`'s create, `msg` of `type`: whether it went, and its seqno, in `out`.
	template <typename Message> void post(uint32_t type, const Message &msg, RgfxCreated &out)
	{
		out.posted = m_control.tryPost(type, &msg, sizeof(msg), &out.seqno);
	}

	// Posts a message no one waits for that names no block (a create of one, a Managed buffer's
	// modified range): where the route batches (RgfxRingWriter::postLater), held to go with the
	// messages around it, before anything posted after it and before any command buffer
	// committed after it (postHeldCreates), `*out_seqno` left as it is; else at once, as tryPost
	// posts it. Whether it is held or posted.
	bool postUnwaited(uint32_t type, const void *message, uint32_t size, uint64_t *out_seqno);

	// Posts the create of `buffer` at `offset` in `heap`, unwaited: whether it went or is held.
	bool postBufferAtOffset(RgfxObjId buffer, RgfxObjId heap, uint64_t offset, uint64_t length,
	                        uint32_t options, uint64_t *seqno);

	// The ICB records waiting for flushIcbWrites(), under m_icbLock: one ICB_WRITE message for
	// each buffer's run of records, in the order the runs began. m_icbPending is set as a record
	// is added, and cleared only once a flush has posted them all, so a flush that finds it
	// clear has nothing to wait for, and one that finds it set waits for a flush in progress.
	struct IcbMessage {
		RgfxObjId icb;
		std::vector<uint8_t> bytes; // the RgfxIcbWrite, then the records
	};
	std::mutex m_icbLock;
	std::atomic<bool> m_icbPending{false};
	std::vector<IcbMessage> m_icbMessages;
	// The slots written since the last flush, under m_icbLock (icbSlotsPending), and the bytes
	// of slots the process's buffers hold.
	std::vector<RgfxIcbSlotTable *> m_icbSlots;
	std::atomic<uint64_t> m_icbSlotBytes{0};
	// The largest message the control ring takes: a forwarding writer's whole size, a ring's
	// half (RgfxRingWriter::fits).
	uint32_t icbMessageCap() const;
	// Posts `message` (under m_icbLock), adding to `*flush`.
	void postIcbMessage(IcbMessage &message, RgfxIcbFlush *flush);
	// Posts `runs` as messages of `type` (ICB_SLOTS of RgfxIcbSlotRun, ICB_SLOTS_IN_PAGES of
	// RgfxIcbSlotPagesRun), as few as the ring's cap allows (under m_icbLock), adding to `*flush`
	// where given.
	template <typename Run>
	void postIcbSlots(uint32_t type, const std::vector<Run> &runs, RgfxIcbFlush *flush);
	// Posts the runs of both kinds (postIcbSlots), the region's first.
	void postIcbSlots(const std::vector<RgfxIcbSlotRun> &runs,
	                  const std::vector<RgfxIcbSlotPagesRun> &pagesRuns, RgfxIcbFlush *flush);
};

#endif // RGFX_SERIALIZER_HPP_
