/*
 * RgfxVideoDriver: the bundle's side of hardware video, as AppleGVA sees a GPU vendor's video
 * driver.
 *
 * AppleGVA (the framework under VideoToolbox's hardware decoders and encoders on an x86-64
 * Mac) reads the accelerator's IODVDBundleName, the bundle's name where the host decodes video,
 * loads /Library/GPUBundles/<name>.bundle/Contents/MacOS/<name>, and calls its
 * AVD_CreateAVDAccelerator for a table of sixteen entry points. It does so in
 * VTDecoderXPCService and VTEncoderXPCService, one of each per client process.
 *
 * The driver decodes H.264 and HEVC on the host's hardware, each where the host's video caps
 * list it (RgfxVideoChannel.hpp), HEVC in the profiles they list: Main into NV12, Main 10 into
 * P010. The capability block lists a video engine and a graphics engine, each codec's decode
 * pipeline (head, decode, frame transfer) and frame processing; the entry points answer
 * AppleGVA's questions (the bitstream alignment, the frames' layout, the capability
 * parameters), hand out bitstream buffers of whole pages, open a host session per decode
 * context, and send each decode command to it as a command buffer of the session's queue, its
 * access unit copied out of AppleGVA's buffer, with the SPS and PPS written back out of
 * AppleGVA's records where they changed (RgfxVideoH264.hpp, RgfxVideoH265.hpp). A command's
 * token is answered done once its command buffer completed, which is once the picture is in
 * the output surface. The host keeps the decoded picture buffer itself, from the stream:
 * AppleGVA's commands name no references.
 *
 * AppleGVA hands this driver a session only where it picks the AMD driver for the flow: on a
 * board without an Intel GPU, or with com.apple.AppleGVA's gvaForceAMDKE set.
 *
 * Layouts AppleGVA and the driver share are named by what they hold where that is stated by
 * the calls' use; a field whose meaning nothing states yet is field_xx, xx its byte offset.
 */

#include <IOSurface/IOSurfaceRef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"
#include "RgfxVideoChannel.hpp"
#include "RgfxVideoH264.hpp"
#include "RgfxVideoH265.hpp"
#include "RgfxVideoStatus.hpp"

namespace {

// The renderer ID the kext's IOVARendererID carries: the AMD Navi family's, as an iMac20,1's
// Radeon Pro answers. AppleGVA takes the driver's own answer from the identity below.
constexpr uint32_t kRendererID = 0x1020004;

// What AVD_CreateAVDAccelerator writes for AppleGVA.
struct DriverIdentity {
	uint32_t renderer_id;
	uint32_t field_04;
	const void *capabilities; // the capability block AppleGVA reads
	uint64_t field_10;
	uint32_t field_18;
	char name[16];
};
static_assert(sizeof(DriverIdentity) == 0x2c + 4, "identity layout");

// The capability block AppleGVA walks: the engines, then the functions (one per codec and
// direction the driver runs), each a count and an array of record pointers. The records lie in
// the block too.
struct Engine {
	uint32_t type;
	char name[0x84];
	uint64_t field_88;
	uint32_t field_90;
	uint32_t field_94;
};
static_assert(sizeof(Engine) == 0x98, "engine layout");

// A format a function takes or gives: its fourcc ('rawb' for a bitstream, 'NV12' for 4:2:0
// frames).
struct Format {
	uint32_t fourcc;
	uint32_t field_04;
};

// One function: a codec and direction, or a step of a pipeline. AppleGVA looks a decoder up as a
// pipeline: a head (function 0x80), whose next record is the decode itself (function 1, its
// sub-ID the codec, a bitstream in and frames out), whose next is a frame transfer (function
// 0x10), all run by the same engine.
struct Function {
	uint32_t function_id;
	uint32_t field_04;
	uint64_t sub_id;
	uint32_t engine; // the type of the engine that runs it
	uint32_t field_14;
	uint64_t field_18;
	uint64_t field_20;
	uint32_t input_count;
	Format inputs[64];
	uint32_t output_count;
	Format outputs[64];
	const Function *next;
};
static_assert(offsetof(Function, inputs) == 0x2c, "function layout");
static_assert(offsetof(Function, output_count) == 0x22c, "function layout");
static_assert(sizeof(Function) == 0x438, "function layout");

constexpr size_t kMaxEngines = 4;
constexpr size_t kMaxFunctions = 41;

struct CapabilityBlock {
	uint32_t engine_count;
	uint32_t field_04;
	const Engine *const *engines;
	uint32_t function_count;
	uint32_t field_14;
	const Function *const *functions;
	Engine engine[kMaxEngines];
	const Engine *engine_list[kMaxEngines];
	Function function[kMaxFunctions];
	const Function *function_list[kMaxFunctions];
};

constexpr uint32_t kVideoEngine = 4;
// The engine that runs frame processing (scaling, format conversion): AppleGVA looks it up by the
// processing function's engine whenever it sets a decoder up.
constexpr uint32_t kGraphicsEngine = 1;
// What the engine and its functions can take at once, in AppleGVA's unit (pixels a second:
// AppleGVA asks 1920 x 1088 x 45 for a 1080p stream): room for any stream the host decodes. It is
// answered as 32 bits too, so it stays below 2^32.
constexpr uint64_t kEngineBudget = 0xf0000000ULL;

enum : uint32_t {
	kFunctionDecode = 1,
	kFunctionProcess = 2,
	kFunctionTransfer = 0x10,
	kFunctionEncode = 0x20,
	kFunctionPipeline = 0x80,
};
constexpr uint64_t kCodecH264 = 0x8;
constexpr uint64_t kCodecHevc = 0x800;
// An encode's sub-ID for H.264, NV12 frames in and a bitstream out, as AMD's driver lists it: under
// the encode function, 0x800 is H.264 (an HEVC encode is 0x1000), where under the decode function
// it is HEVC.
constexpr uint64_t kEncodeH264 = 0x800;
constexpr uint64_t kAnalyzeH264 = 0x40, kInteractiveH264 = 0x80, kProcessH264 = 0x800;
// An encode's sub-ID for HEVC, which the guest's HEVC encoder plug-in (AppleGVAHEVCEncoder) looks
// up through the accelerator's Intel nub, and the sub-ID of the frame statistics (the process
// function) it looks up beside it, which it makes no context of.
constexpr uint64_t kEncodeHevc = 0x1000;
constexpr uint64_t kProcessFrameStatistics = 0x1000;

Function &addFunction(CapabilityBlock &b, uint32_t function_id, uint64_t sub_id, uint32_t in,
		      std::initializer_list<uint32_t> outs, uint32_t engine = kVideoEngine)
{
	Function &f = b.function[b.function_count];
	f.function_id = function_id;
	f.sub_id = sub_id;
	f.engine = engine;
	f.field_18 = kEngineBudget;
	f.field_20 = kEngineBudget;
	f.input_count = 1;
	f.inputs[0] = {in, 1};
	for (uint32_t out : outs)
		f.outputs[f.output_count++] = {out, 1};
	b.function_list[b.function_count++] = &f;
	return f;
}

// A decoder as AppleGVA looks it up: a pipeline head, whose next is the decode of `codec`, a
// bitstream in and frames of `outs` out, whose next is a transfer of its frames.
void addDecoder(CapabilityBlock &b, uint64_t codec, std::initializer_list<uint32_t> outs)
{
	Function &head = addFunction(b, kFunctionPipeline, 1, 'rawb', {'rawb'});
	Function &decode = addFunction(b, kFunctionDecode, codec, 'rawb', outs);
	Function &transfer = addFunction(b, kFunctionTransfer, 1, 'NV12', {'NV12'});
	head.next = &decode;
	decode.next = &transfer;
}

// The host's HEVC encoder where the guest's HEVC encoder plug-in can drive it, as the kext
// publishes it (RgfxVideoCodecs.hpp's rgfxHevcEncode): Main from NV12, with a constant QP among
// its rate controls, since the plug-in's rate control picks each frame's QP, and one that codes a
// frame in place of the last (RGFX_VIDEO_ENCODE_CAP_IN_PLACE), since the plug-in codes a frame
// again where it came out over its data rate limit (encodeHevcFrame). Main 10 from P010 may be
// beside it: the kext tells the plug-in whether it is, and the plug-in asks VideoToolbox for no
// 10-bit frame where it is not (RgfxAccelerator.cpp, publishHevcEncoder). Null otherwise.
const RgfxVideoCodecCaps *hevcEncoder()
{
	const RgfxVideoCodecCaps *caps =
	    rgfx::video::hostCodec(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE);
	const RgfxVideoEncodeCaps encode = rgfx::video::encodeCaps(RGFX_VIDEO_CODEC_HEVC);
	const bool cqp = (encode.rate_controls & (1u << RGFX_VIDEO_RATE_CQP)) != 0;
	const bool inPlace = (encode.flags & RGFX_VIDEO_ENCODE_CAP_IN_PLACE) != 0;
	return caps && (caps->profiles & RGFX_VIDEO_HEVC_MAIN) &&
	               (caps->formats & RGFX_VIDEO_FORMAT_NV12) && cqp && inPlace
	           ? caps
	           : nullptr;
}

// The first Darwin release whose AppleGVA is offered the H.264 low-latency pair (kAnalyzeH264,
// kInteractiveH264, kProcessH264): 21, macOS 12, the oldest that makes such a session; its final
// pass is laid out as encodeInteractive reads it. macOS 11.7.11 refuses the session itself, with
// the pair offered (-12902), and asks for neither command. A release is keyed as the kexts key one
// (rgfxVtServesRelease in guest/kext/src/RgfxVtRoutes.hpp): by its major, never by a build, and
// each schedule checks the block's layout itself. x86-64 alone: an arm64 guest is never offered
// the pair.
#if defined(__x86_64__)
constexpr int kInteractiveFirstDarwin = 21;

// Whether Darwin release `darwinMajor` (kern.osrelease's major) is offered the low-latency pair.
bool interactiveRelease(int darwinMajor) { return darwinMajor >= kInteractiveFirstDarwin; }
#endif

// The host's H.264 encoder where the low-latency pair is offered: on an x86-64 guest of a release
// interactiveRelease takes, where the host lists H.264 of Baseline, Main or High from NV12, with
// constant QP and guest-chosen references (RGFX_VIDEO_ENCODE_CAP_INTERACTIVE); else null.
const RgfxVideoCodecCaps *interactiveEncoder()
{
#if defined(__x86_64__)
	if (interactiveRelease(rgfx::video::darwinRelease())) {
		const auto *caps = rgfx::video::hostCodec(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE);
		const auto encode = rgfx::video::encodeCaps(RGFX_VIDEO_CODEC_H264);
		if (!(encode.flags & RGFX_VIDEO_ENCODE_CAP_INTERACTIVE))
			return nullptr;
		const bool cqp = (encode.rate_controls & (1u << RGFX_VIDEO_RATE_CQP)) != 0;
		constexpr uint32_t profiles = RGFX_VIDEO_H264_BASELINE | RGFX_VIDEO_H264_MAIN |
		                              RGFX_VIDEO_H264_HIGH;
		if (caps && (caps->profiles & profiles) &&
		    (caps->formats & RGFX_VIDEO_FORMAT_NV12) && cqp)
			return caps;
	}
#endif
	return nullptr;
}

void fillCapabilities(CapabilityBlock &b)
{
	memset(&b, 0, sizeof b);
	b.engine[0].type = kVideoEngine;
	strcpy(b.engine[0].name, "video engine");
	b.engine[0].field_88 = kEngineBudget;
	b.engine[1].type = kGraphicsEngine;
	strcpy(b.engine[1].name, "graphics engine");
	b.engine[1].field_88 = kEngineBudget;
	b.engine_list[0] = &b.engine[0];
	b.engine_list[1] = &b.engine[1];
	b.engine_count = 2;
	b.engines = b.engine_list;
	// H.264 decode, where the host's hardware takes it, into NV12.
	if (rgfx::video::hostCodec(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_DECODE))
		addDecoder(b, kCodecH264, {'NV12'});
	// HEVC decode, where the host's hardware takes it: Main into NV12 (video or full range),
	// Main 10 into P010 ('x420', 'xf20').
	if (const RgfxVideoCodecCaps *hevc =
	        rgfx::video::hostCodec(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE)) {
		const bool main = (hevc->profiles & RGFX_VIDEO_HEVC_MAIN) != 0;
		const bool main10 = (hevc->profiles & RGFX_VIDEO_HEVC_MAIN_10) != 0;
		if (main && main10)
			addDecoder(b, kCodecHevc, {'NV12', 'x420', '420f', 'xf20'});
		else if (main)
			addDecoder(b, kCodecHevc, {'NV12', '420f'});
		else if (main10)
			addDecoder(b, kCodecHevc, {'x420', 'xf20'});
	}
	// H.264 encode, where the host's hardware takes it (an encoder with a rate control,
	// RgfxVideoEncodeCaps), from NV12 frames: one function, as AMD's driver lists it, with no
	// pipeline. Without it and with the pair below, macOS codes low-latency sessions here and
	// every other in its own software.
	if (rgfx::video::hostCodec(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE) &&
	    rgfx::video::encodeCaps(RGFX_VIDEO_CODEC_H264).rate_controls != 0)
		addFunction(b, kFunctionEncode, kEncodeH264, 'NV12', {'rawb'});
	if (interactiveEncoder()) {
		addFunction(b, kFunctionEncode, kAnalyzeH264, 'NV12', {'rawb'});
		addFunction(b, kFunctionEncode, kInteractiveH264, 'NV12', {'rawb'});
		// The frame processing beside them, which the driver carries none of out: without it
		// AppleGVA makes no low-latency session, though it schedules none for one. It is listed
		// from BGRA and 2vuy, never from NV12: VideoToolbox would hand it its copies and scales
		// from 420v to 420v, which it does itself, on Metal, where NV12 is not listed.
		Function &process = addFunction(b, kFunctionProcess, kProcessH264, 'BGRA', {'NV12', 'rawb'});
		process.inputs[process.input_count++] = {'2vuy', 1};
	}
	// HEVC encode, where the plug-in can drive the host's encoder (hevcEncoder), and the frame
	// statistics the plug-in looks up beside it.
	if (hevcEncoder()) {
		addFunction(b, kFunctionEncode, kEncodeHevc, 'NV12', {'rawb'});
		addFunction(b, kFunctionProcess, kProcessFrameStatistics, 'NV12', {'NV12', 'rawb'});
	}
	// Frame processing on the graphics engine.
	addFunction(b, kFunctionProcess, 0x10, 'NV12', {'NV12'}, kGraphicsEngine);
	b.functions = b.function_list;
}

// The block AppleGVA reads, filled once, as AVD_CreateAVDAccelerator is first called.
CapabilityBlock g_block;
void *g_capabilities;

// The table AVD_CreateAVDAccelerator hands out: a driver pointer, then the entry points.
struct DriverTable {
	void *driver;
	uint64_t (*entry[16])(uint64_t, uint64_t, uint64_t);
};
static_assert(sizeof(DriverTable) == 0x88, "table layout");

// What AppleGVA hands the entry points. Each entry's first argument is the driver handle
// CreateDriver wrote, its second the record below.

// CreateContexts: one context per function of a pipeline, each described so.
struct FunctionInfo {
	uint32_t function_id;
	uint32_t field_04;
	uint64_t sub_id;
	uint32_t engine;
	uint32_t field_14;
	uint32_t rate; // pixels a second the stream needs, against the engine's budget
	uint32_t field_1c;
	uint32_t width; // coded, in pixels
	uint32_t height;
	Format input;
	Format output;
	const FunctionInfo *next;
};
static_assert(sizeof(FunctionInfo) == 0x40, "function info layout");

struct ContextInfo {
	uint32_t count;
	uint32_t field_04;
	const FunctionInfo *const *functions;
	void **contexts; // out, one per function
};

struct ContextInit {
	ContextInfo *info;
	const void *capabilities; // out
};

struct ContextDelete {
	uint32_t count;
	uint32_t field_04;
	void *const *contexts;
};

// GetBitstreamBufferInfo: AppleGVA rounds its buffers' size up to the largest alignment any
// matching function answers. It reads six alignments; the driver answers each with the host
// decoder's, none 0, as AppleGVA may divide by any of them.
struct BitstreamRequirement {
	uint32_t function_id;
	uint32_t sub_id;
	uint32_t engine;
	uint32_t field_0c;
	uint32_t size;
	Format format;
	uint32_t alignment[6]; // out
};
static_assert(sizeof(BitstreamRequirement) == 0x34, "bitstream requirement layout");

// AllocateBitstreamBufferPool: the driver hands out each buffer's address, and AppleGVA writes
// the compressed data there and names it in a command by (pool, index).
struct BitstreamPool {
	uint32_t pool;
	uint32_t field_04;
	uint32_t size;
	Format format;
	uint32_t count;
	uint64_t *addresses; // out, one per buffer
};
static_assert(offsetof(BitstreamPool, addresses) == 0x18, "bitstream pool layout");

// GetPixelBufferInfo: the driver answers each plane's size, row pitch and alignment, as the host
// lands a picture. Each answer is whole, none 0, as AppleGVA may divide by any of them; a request
// the driver does not answer whole is refused, its record untouched. The answer does not lay out
// the IOSurfaces AppleGVA decodes into: CoreVideo lays them out itself, rows on 32 bytes and the
// first plane 32 bytes in. Measured on an x86-64 macOS 26.7.2 guest over an RX 550 (2026-11-21,
// walk 65786, `pixelInfoSaid` and `outputSaid`, the host answering its cached layout at
// 256): an H.264 decoder's request (function 1, sub-ID 0x8, 1920x1088 NV12, 2 planes) was answered
// pitches of 2048 bytes at an alignment of 256, and its outputs' rows were 1920 bytes, its planes
// at bytes 32 and 2088992; HEVC decoders made no request, and their 1080p outputs lay alike.
struct PixelRequirement {
	uint32_t function_id;
	uint32_t sub_id;
	uint32_t field_08;
	uint32_t field_0c;
	uint32_t width;
	uint32_t height;
	uint32_t fourcc;
	uint32_t field_1c;
	uint32_t planes;
	uint32_t field_24;
	uint32_t *widths; // out, per plane
	uint32_t *heights;
	uint32_t *pitches;
	uint32_t *alignments;
};
static_assert(offsetof(PixelRequirement, alignments) == 0x40, "pixel requirement layout");

// AllocatePixelBufferPool: buffers of the driver's for an encode, one for each record, whose
// address the driver writes where the record's `address` points. AMD's driver takes pools of
// kinds 0xe and 0x1b, one to 32 buffers of the product of the two size factors' bytes each.
struct PixelPoolRecord {
	Format format;
	uint64_t field_08;
	uint64_t field_10;
	uint64_t field_18;
	uint64_t field_20;
	uint64_t field_28;
	uint64_t *address; // out: where the buffer's address goes
};
static_assert(sizeof(PixelPoolRecord) == 0x38, "pixel pool record layout");

struct PixelPool {
	uint32_t pool;
	uint32_t field_04;
	uint32_t size_factors[2]; // a buffer's bytes are their product
	uint32_t count;
	uint32_t field_14;
	PixelPoolRecord *records;
};
static_assert(offsetof(PixelPool, records) == 0x18, "pixel pool layout");

// The pool kinds AllocatePixelBufferPool takes, AMD's driver's.
constexpr uint32_t kPixelPoolKinds[] = {0xe, 0x10, 0x1b};

// ScheduleAVDCommands: a list of commands, and a list the driver fills with a token per command,
// which AppleGVA hands back in its status queries.
struct Command {
	uint32_t function_id;
	uint32_t field_04;
	uint64_t sub_id;
	uint64_t field_10;
	void *context;
	const uint8_t *parameters; // decode: the picture's
	const void *field_28;
	const uint8_t *output; // decode: what the picture is decoded into
};
static_assert(offsetof(Command, output) == 0x30, "command layout");

struct CommandList {
	uint32_t count;
	uint32_t field_04;
	const Command *const *commands;
};

struct TokenList {
	uint32_t count;
	uint32_t field_04;
	void **tokens; // out, one per command
};

struct Query {
	void *token;
	uint32_t field_08;
	uint32_t detail;
	uint32_t status; // out: 1 done, 2 running
	uint32_t field_14;
};
static_assert(sizeof(Query) == 0x18, "query layout");

struct QueryList {
	uint32_t count;
	uint32_t field_04;
	Query *queries;
};

// Get/SetDriverParameter: a list of parameters, each an ID and its value or where it goes.
struct DriverParam {
	uint32_t id;
	uint32_t field_04;
	void *data;
};
static_assert(sizeof(DriverParam) == 0x10, "driver parameter layout");

struct DriverParamList {
	uint32_t count;
	uint32_t field_04;
	DriverParam *params;
};

enum : uint32_t {
	// Whether a function (its ID, sub-ID and engine) is listed, and its budget.
	kParamFunctionAvailable = 9,
	// Asked by the H.264 encoder as it sets a session up: answered as the decoders' limit is,
	// which it takes.
	kParam0c = 0xc,
	// The decoders' pixel-rate limit.
	kParamDecodeLimit = 0xd,
	// The capability block, current: AppleGVA asks it before it sizes a session's buffers.
	kParamCapabilities = 0xe,
};

// Get/SetContextParameter: a list of parameters, each of a function's context.
struct ContextParam {
	uint32_t function_id;
	uint32_t field_04;
	uint64_t sub_id;
	uint32_t engine;
	uint32_t field_14;
	void *context;
	uint32_t id;
	uint32_t field_24;
	void *data;
};
static_assert(sizeof(ContextParam) == 0x30, "context parameter layout");

struct ContextParamList {
	uint32_t count;
	uint32_t field_04;
	ContextParam *params;
};

// A decoder's tile parameter: what VideoToolbox's tile decoder session asks of an HEIF image's
// tiles and of the canvas it lays them in (its TileDecoderRequirements). AppleGVA starts that
// session only where max_canvas_row_bytes is not 0, and CMPhoto, above it, divides by the
// alignments: an HEIC decode died of SIGFPE in CMPhotoDecompressionContainerCreateImageForIndex
// while the parameter was answered success with nothing written (measured on the RTX 5080 host,
// 2026-11-03). So it is answered whole or refused, never success with the record as it came.
constexpr uint32_t kParamTileInfo = 0xb;

struct TileInfo {
	uint32_t width_alignment;  // TileWidthPixelAlignment
	uint32_t height_alignment; // TileHeightPixelAlignment
	uint32_t max_canvas_row_bytes;
	uint32_t min_width;
	uint32_t min_height;
	uint32_t max_width;
	uint32_t max_height;
};

// The tile parameter of the host's decoder of `codec` (RGFX_VIDEO_CODEC_*), from its caps, into
// `out`; false where the host has no such decoder. A tile is a picture the host decodes, of the
// sizes it takes (its caps' least and largest coded size). Where Core Animation draws an HEIF
// grid, CMPhoto has VideoToolbox's tile decoder lay each HEVC tile straight into one YCbCr canvas
// of the whole image, and AppleGVA names the tile's place in it in the picture's parameters
// (hevcTilePlace): the picture lands there, each plane's first byte at the alignment the host's
// textures and copy take (outputPlaneAlignment). So a tile's place is of whole chroma samples
// (2 by 2 in 4:2:0) and, across, of samples whose bytes keep that alignment in every format
// the host puts out; the canvas's row is at most the widest the host writes, its largest width
// in samples of its widest format. An H.264 picture's parameters name no place the driver knows,
// so its decoder answers a largest canvas row of 0, with which AppleGVA starts no tile decoder,
// and its tiles go through frames of their own, which VideoToolbox lays in the canvas (measured
// on the RTX 5080 host with BGRA canvases: a 4096x4096 image's 64 tiles of 512 went through four
// 512x512 frames). None of its answers is 0 but that row, as CMPhoto divides by the alignments.
bool tileInfo(uint32_t codec, TileInfo *out)
{
	const RgfxVideoCodecCaps *caps = rgfx::video::hostCodec(codec, RGFX_VIDEO_DECODE);
	if (!caps || !caps->max_size[0] || !caps->max_size[1])
		return false;
	uint32_t across = 2, widest = 1;
	for (uint32_t sampleBytes : {1u, 2u}) {
		if (!(caps->formats & (sampleBytes == 1 ? RGFX_VIDEO_FORMAT_NV12 : RGFX_VIDEO_FORMAT_P010)))
			continue;
		const uint32_t alignment = rgfx::video::outputPlaneAlignment(sampleBytes);
		if (alignment == 0 || alignment % sampleBytes != 0)
			return false;
		across = std::max(across, alignment / sampleBytes);
		widest = sampleBytes;
	}
	const uint32_t least[2] = {caps->min_size[0] ? caps->min_size[0] : 1,
	                           caps->min_size[1] ? caps->min_size[1] : 1};
	const uint32_t canvasRow = codec == RGFX_VIDEO_CODEC_HEVC ? caps->max_size[0] * widest : 0;
	*out = {across, 2, canvasRow, least[0], least[1], caps->max_size[0], caps->max_size[1]};
	return true;
}

struct FunctionAvailable {
	uint32_t function_id;
	uint32_t sub_id;
	uint32_t engine;
	uint32_t budget; // out, 0 where the function is not listed
};

int g_tableDriver; // what the table's driver pointer points at

size_t pageSize() { return (size_t)getpagesize(); }

// The value at `off` in a record AppleGVA hands the driver.
uint32_t u32At(const uint8_t *base, size_t off)
{
	uint32_t v;
	memcpy(&v, base + off, sizeof v);
	return v;
}

uint64_t u64At(const uint8_t *base, size_t off)
{
	uint64_t v;
	memcpy(&v, base + off, sizeof v);
	return v;
}

// --- the answers -----------------------------------------------------------------------------

// A context AppleGVA made for one function of a pipeline; the decode's holds the session on the
// host and the parameter sets it last sent there.
struct Driver;

// An HEVC encode context's last frame sent (Context::hevc_last): whether there is one, its
// picture's order count and its source's IOSurface ID.
struct HevcLast {
	bool sent;
	uint32_t poc;
	uint32_t source;
};

// Whether the plug-in's HEVC encode of a picture of order count `poc` from the IOSurface of ID
// `source`, a keyframe where `keyframe`, is sent in place of `last`: the same picture from the same
// source, which the plug-in codes again where a frame's access unit came out over its data rate
// limit, at a higher QP, dropping the first; each new frame has an order count of its own. Never a
// keyframe: the host codes each as an IDR picture, whose order count, 0, a new frame from the
// surface of the last may share, and a keyframe coded again is sent as a new IDR picture, which
// the stream decodes as well, its rate control counting one picture more.
bool hevcCodesAgain(const HevcLast &last, uint32_t poc, uint32_t source, bool keyframe)
{
	return !keyframe && last.sent && last.poc == poc && last.source == source;
}

// An encode context's frames' places in display order (Context::order), which the encoders above
// the driver give each picture as its order count: whether its stream sends frames in the order
// they are coded (RGFX_VIDEO_ENCODE_REORDERED), which its first frame and each keyframe decide
// (decideOrder), whether a frame was sent, its last keyframe's place and order count, the last
// frame's order count, and the highest place sent.
struct EncodeOrder {
	bool decided;
	bool reordered;
	bool sent;
	uint64_t key;
	int64_t keyCount;
	int64_t count;
	uint64_t top;
};

// The place in display order of the next frame of `order`'s stream, a keyframe where `keyframe`,
// whose order count is `count`: HEVC's whole PicOrderCntVal where `wrap` is 0, else H.264's
// pic_order_cnt_lsb, which wraps at `wrap`, taken as the count nearest the last frame's (as H.264
// derives PicOrderCntMsb). `scale` counts make a place (H.264's 2, AppleGVA writing each frame's
// count twice its place from its IDR picture's). A keyframe comes after every frame sent, the
// encoders above the driver coding each frame before a keyframe ahead of it, and another frame
// its count's distance after its keyframe, or at it where its count falls before it.
uint64_t placeOf(EncodeOrder &order, bool keyframe, uint32_t count, uint32_t wrap, uint32_t scale)
{
	int64_t c = wrap == 0 ? (int64_t)(int32_t)count : (int64_t)(count % wrap);
	if (wrap != 0 && order.sent && !keyframe) {
		const int64_t w = wrap;
		c += order.count - (((order.count % w) + w) % w);
		if (c - order.count > w / 2)
			c -= w;
		else if (order.count - c >= w / 2)
			c += w;
	}
	if (keyframe || !order.sent) {
		order.key = order.sent ? order.top + 1 : 0;
		order.keyCount = c;
	}
	order.count = c;
	const uint64_t place =
	    order.key + (uint64_t)(std::max<int64_t>(c - order.keyCount, 0) / std::max(scale, 1u));
	order.top = order.sent ? std::max(order.top, place) : place;
	order.sent = true;
	return place;
}

// The place of the next frame of `order`'s stream where its order count is not known: after
// every frame sent.
uint64_t placeAfter(EncodeOrder &order)
{
	order.top = order.sent ? order.top + 1 : 0;
	order.sent = true;
	return order.top;
}

// Decides at a keyframe of `order`'s stream, or at its first frame, whether its frames are sent in
// the order they are coded: where the host takes them so (RGFX_VIDEO_ENCODE_CAP_REORDERED) for
// `codec`, and the stream says it `reorders`. Places go on from `frames`, the frames the context
// sent before.
void decideOrder(EncodeOrder &order, uint32_t codec, bool reorders, uint64_t frames)
{
	order.decided = true;
	order.reordered =
	    reorders && (rgfx::video::encodeCaps(codec).flags & RGFX_VIDEO_ENCODE_CAP_REORDERED) != 0;
	order.sent = frames > 0;
	order.top = frames - 1;
}

struct Context {
	// The driver AppleGVA made the context on, whose bitstream buffers its pictures name.
	Driver *driver;
	uint32_t function_id;
	uint64_t sub_id;
	uint32_t width;
	uint32_t height;
	rgfx::video::Session *session;
	std::vector<uint8_t> sent;
	// Where its HEVC pictures' frame records describe their surfaces, once a picture's has shown
	// it (FrameDescription::packed), and 0 until then.
	std::atomic<uint32_t> hevc_description{0};
	// The layout its H.264 pictures' parsed SPS comes in (rgfx::video::h264::SpsLayout), once a
	// picture's has shown it, and 0 until then.
	std::atomic<uint8_t> h264_sps_layout{0};
	// Held across a schedule of its pictures (ScheduleCommands): one list of the context's at a
	// time, so they reach its session in AppleGVA's order, while other contexts' lists go on.
	std::mutex schedule{};
	// An encode context's: the frames it sent, in display order (one past the highest place sent,
	// where they are sent in the order they are coded), and whether the host failed one since its
	// last schedule, which fails its next (RgfxVideoStatus.hpp).
	uint64_t frames = 0;
	std::atomic<bool> encode_failed{false};
	// An HEVC encode context's last frame sent, which the plug-in may code again in its place
	// (hevcCodesAgain); none before its first, and after a frame the host failed.
	HevcLast hevc_last{};
	// An encode context's frames' places in display order (placeOf).
	EncodeOrder order{};
	// An HEVC encode context's source size (width << 16 | height), and whether it codes the alpha
	// layer of an HEVC-with-alpha stream (hevcAlphaLayer), both as of its last frame sent.
	std::atomic<uint32_t> hevc_size{0};
	std::atomic<bool> hevc_alpha{false};
	// Whether its first output surface's layout was logged (outputSaid).
	std::atomic<bool> output_said{false};
	// The work that carried `sent`, held until it is seen done or failed (commitPicture).
	void *sent_work = nullptr;
};

// The live sessions, whose output textures go when AppleGVA frees its frames' pool. Never
// destroyed, as the other locks and lists here: a decode's thread may run while the process exits.
std::mutex &g_sessionLock = *new std::mutex();
std::vector<Context *> &g_sessions = *new std::vector<Context *>();

// Bitstream buffers, by AppleGVA's pool type: whole pages, which a decode copies its access unit
// out of (RgfxVideoChannel.hpp).
struct BitstreamBuffers {
	uint32_t pool;
	uint32_t count;
	size_t bytes;
	uint8_t *buffers[32];
};
constexpr size_t kMaxPools = 8;

// A driver AppleGVA made (CreateDriver), one for each of its decoders, with bitstream pools of its
// own, as AMD's driver keeps them. A pool allocated again replaces its driver's pool of that type
// alone: with the pools a process's, a second decoder's pool (HEVC with alpha decodes its two
// layers in two in one process) freed the buffers the first was still writing access units in.
struct Driver {
	BitstreamBuffers pools[kMaxPools];
	// The encoder's buffers AllocatePixelBufferPool hands out, by pool kind.
	BitstreamBuffers pixelPools[kMaxPools];
};

// The live drivers, and their pools, under g_poolLock.
std::mutex &g_poolLock = *new std::mutex();
std::vector<Driver *> &g_drivers = *new std::vector<Driver *>();

// `handle` as a live driver, under g_poolLock; null where it names none.
Driver *liveDriver(uint64_t handle)
{
	for (Driver *d : g_drivers)
		if ((uint64_t)d == handle)
			return d;
	return nullptr;
}

// The buffer `driver` names by (pool, index): its bytes and their count; false where none is.
bool bitstreamBuffer(Driver *driver, uint32_t pool, uint32_t index, const uint8_t **bytes, size_t *size)
{
	std::lock_guard<std::mutex> hold(g_poolLock);
	if (!liveDriver((uint64_t)driver))
		return false;
	for (const BitstreamBuffers &b : driver->pools)
		if (b.count && b.pool == pool && index < b.count) {
			*bytes = b.buffers[index];
			*size = b.bytes;
			return true;
		}
	return false;
}

// The buffer of index `index` of the pool AppleGVA names an HEVC picture's slice segments in,
// which they name by index alone: `driver`'s pool of type 0, else the one pool it has.
bool hevcBitstreamBuffer(Driver *driver, uint32_t index, const uint8_t **bytes, size_t *size)
{
	if (bitstreamBuffer(driver, 0, index, bytes, size))
		return true;
	std::lock_guard<std::mutex> hold(g_poolLock);
	if (!liveDriver((uint64_t)driver))
		return false;
	const BitstreamBuffers *only = nullptr;
	for (const BitstreamBuffers &b : driver->pools)
		if (b.count) {
			if (only)
				return false;
			only = &b;
		}
	if (!only || index >= only->count)
		return false;
	*bytes = only->buffers[index];
	*size = only->bytes;
	return true;
}

void freePool(BitstreamBuffers &b)
{
	for (uint32_t i = 0; i < b.count; i++)
		munmap(b.buffers[i], b.bytes);
	b = {};
}

// `count` buffers of `size` bytes, in whole pages, as the pool of type `pool` among `pools`, in
// place of the one of that type; null where no pool is free or no memory is.
const BitstreamBuffers *allocatePool(BitstreamBuffers (&pools)[kMaxPools], uint32_t pool, uint64_t size,
                                     uint32_t count)
{
	BitstreamBuffers *slot = nullptr;
	for (BitstreamBuffers &b : pools)
		if (b.count && b.pool == pool)
			freePool(*(slot = &b));
	for (BitstreamBuffers &b : pools)
		if (!slot && !b.count)
			slot = &b;
	if (!slot)
		return nullptr;
	slot->pool = pool;
	slot->bytes = (size + pageSize() - 1) & ~(pageSize() - 1);
	for (uint32_t i = 0; i < count; i++) {
		void *cpu = mmap(nullptr, slot->bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
		if (cpu == MAP_FAILED) {
			freePool(*slot);
			return nullptr;
		}
		slot->buffers[slot->count++] = (uint8_t *)cpu;
	}
	return slot;
}

// Tokens of scheduled commands; AppleGVA holds a token only until its command is done. Each
// holds its work on the host, if any, until it is answered done or the slot comes round again.
struct Token {
	uint64_t seqno;
	void *work;
	// An encode's: its context, and its command's parameters, where its access unit, cursors and
	// length are published once it is done; and whether they were.
	Context *encode;
	uint8_t *parameters;
	bool published;
};
constexpr size_t kTokens = 1024;
std::mutex &g_tokenLock = *new std::mutex();
Token g_tokens[kTokens];
uint64_t g_seqno;

constexpr uint32_t kOk = 0, kUnsupported = 1, kUnsupportedFormat = 3, kBadArgument = 5,
		   kNoMemory = 7;

// The codec AppleGVA's decode function of sub-ID `sub` decodes; 0 where it is neither of ours.
uint32_t decodedCodec(uint64_t sub)
{
	return sub == kCodecH264 ? RGFX_VIDEO_CODEC_H264 : sub == kCodecHevc ? RGFX_VIDEO_CODEC_HEVC : 0;
}

// The alignment the host's decoder of AppleGVA's function sub-ID `sub` reads an access unit in
// place at (RgfxVideoCodecCaps::bitstream_alignment), the larger of the two decoders' for a
// function of neither; 1 where the host answers none.
uint32_t bitstreamAlignment(uint64_t sub)
{
	uint32_t alignment = 1;
	for (uint32_t codec : {RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC}) {
		if (decodedCodec(sub) != 0 && decodedCodec(sub) != codec)
			continue;
		const RgfxVideoCodecCaps *caps = rgfx::video::hostCodec(codec, RGFX_VIDEO_DECODE);
		if (caps && caps->bitstream_alignment > alignment)
			alignment = caps->bitstream_alignment;
	}
	return alignment;
}

// The largest frame side the driver answers a layout for, past any the host decodes, so that a
// plane's pitch and size stay within 32 bits.
constexpr uint32_t kMaxFrameSide = 16384;

// Deletes `context`: its session closed and out of the live ones.
void deleteContext(Context *context)
{
	if (context && context->session) {
		{
			std::lock_guard<std::mutex> hold(g_sessionLock);
			for (auto it = g_sessions.begin(); it != g_sessions.end(); ++it)
				if (*it == context) {
					g_sessions.erase(it);
					break;
				}
		}
		rgfx::video::closeSession(context->session);
	}
	if (context)
		rgfx::video::releaseToken(context->sent_work);
	delete context;
}

// The decode command of `c`, following a pipeline's head to it; null where there is none.
const Command *decodeCommand(const Command *c)
{
	for (int depth = 0; c && depth < 4; depth++) {
		if (c->function_id == kFunctionDecode)
			return c;
		if (c->function_id != kFunctionPipeline)
			return nullptr;
		c = (const Command *)c->output;
	}
	return nullptr;
}

// The work command of `c`: an encode, or the decode `c` leads to (decodeCommand); null where there
// is none.
const Command *workCommand(const Command *c)
{
	return c && c->function_id == kFunctionEncode ? c : decodeCommand(c);
}

// Logs, once a process, why a picture was not sent.
void notSent(std::atomic<bool> &said, const char *why)
{
	if (!said.exchange(true))
		os_log_error(rgfxLog(), "RGFX: video: a picture not sent: %{public}s", why);
}

// Logs `param`, a context parameter the driver has no value for and refuses (GetContextParameter):
// each once a process. One is known, 2, a 32-bit value: the side in pixels of the blocks macOS's
// HEVC encoder plug-in plans a QP for, which it asks as a session starts. Refused, the plug-in takes
// its own 32. Answered success with nothing written, it took what its stack held: a session that set
// no bitrate got blocks of less than 16, and planned a QP for each on the CPU, 45 ms a frame of
// 1920x1080.
void contextParamRefused(const ContextParam &param)
{
	const std::pair<uint32_t, uint64_t> kind(param.id, param.sub_id);
	// Never destroyed, as another thread may ask while the process exits.
	static std::mutex &lock = *new std::mutex;
	static auto &said = *new std::vector<std::pair<uint32_t, uint64_t>>;
	{
		std::lock_guard<std::mutex> hold(lock);
		if (said.size() >= 64 || std::find(said.begin(), said.end(), kind) != said.end())
			return;
		said.push_back(kind);
	}
	os_log(rgfxLog(),
	       "RGFX: video: context parameter 0x%x refused, which the driver has no value for: "
	       "function 0x%x, sub-ID 0x%llx",
	       param.id, param.function_id, (unsigned long long)param.sub_id);
}

// Logs command `c` (null: none), which the driver carries out nowhere: each function and sub-ID once
// a process.
void notCarriedOut(const Command *c)
{
	const std::pair<uint32_t, uint64_t> kind =
	    c ? std::pair(c->function_id, c->sub_id) : std::pair(0u, uint64_t{0});
	// Never destroyed, as another thread may schedule while the process exits.
	static std::mutex &lock = *new std::mutex;
	static auto &said = *new std::vector<std::pair<uint32_t, uint64_t>>;
	{
		std::lock_guard<std::mutex> hold(lock);
		// The kinds AppleGVA has are few; a caller that makes them up is not logged without end.
		if (said.size() >= 32 || std::find(said.begin(), said.end(), kind) != said.end())
			return;
		said.push_back(kind);
	}
	os_log_error(rgfxLog(),
	             "RGFX: video: a command the driver does not carry out: function 0x%x, sub-ID 0x%llx",
	             kind.first, (unsigned long long)kind.second);
}

// Logs the first failed video schedule and its reason.
void scheduleFailed(const char *why)
{
	static std::atomic<bool> said;
	if (!said.exchange(true))
		os_log_error(rgfxLog(), "RGFX: video: a command reported to AppleGVA as failed: %{public}s",
		             why);
}

// The surface AppleGVA decodes command `c`'s picture into.
IOSurfaceRef outputSurface(const Command *c)
{
	const uint8_t *out = (const uint8_t *)u64At(c->output, 0x20);
	return out ? (IOSurfaceRef)u64At(out, 0x10) : nullptr;
}

// Where an HEVC frame record of AppleGVA's describes its surface (hevcOutputSurface). Every
// release measured describes it with the same seven fields, in order: the surface's global id, a
// size, its width, its height, a pitch, 8 bytes and its pixel format. Where the fields start in
// the frame and how wide each is differ by release; each is read as a u32 at its start:
// - fields of 4 bytes from +0x70 on macOS 11.7.10 and 11.7.11, from +0x78 on 12.7.6 and from
//   +0x80 on 13.7.8 (measured on 11 and 12 on the RTX 5080, 2026-11-08, for 1024x1024 '420f' and
//   320x240 '420v' surfaces; on 13.7.8 on the 780M, ids 6, 7, 9 and 15 for 6016x6016 and
//   1024x1024 '420f' and 320x240 '420v' surfaces);
// - fields of 8 bytes from +0x80 on macOS 14.8.9 (measured on the RTX 5080, 2026-11-08: ids 10
//   and 33 for 3840x2160 'x420' and 320x240 '420v' surfaces);
// - fields of 8 bytes from +0x88 on macOS 15.8.2 and 26.7.2 (measured on the RTX 5080 and the
//   780M, 2026-11-08: ids 14 and 22 on 26.7.2 for 3840x2160 'x420' and 320x240 '420v'
//   surfaces; and on the RTX 5080, 2026-11-03: the id is that of the IOSurface VideoToolbox hands
//   back for the picture, 7 for picture 0, 27 for picture 1).
// So the driver finds the layout instead of listing them: every start from kDescriptionFirst to
// kDescriptionLast in steps of 4, with fields of 4 or 8 bytes, the farthest read the pixel format
// of 8-byte fields from kDescriptionLast, at +0xd0. The window starts two 8-byte steps below the
// lowest start measured (11's +0x70), for the 11 releases before 11.7.10, which no base boots. In
// the frames of every release measured, no start and width but the release's own reads the
// surface's width, height and pixel format (their words from +0x60 to +0xdc, read on each release
// above but 11.7.10).
struct FrameDescription {
	uint32_t start, fieldBytes;
	size_t field(size_t index) const { return start + index * fieldBytes; }
	size_t id() const { return field(0); }
	size_t width() const { return field(2); }
	size_t height() const { return field(3); }
	size_t format() const { return field(6); }
	// As Context::hevc_description keeps it, never 0.
	uint32_t packed() const { return start << 8 | fieldBytes; }
	static FrameDescription unpacked(uint32_t p) { return {p >> 8, p & 0xff}; }
};
constexpr uint32_t kDescriptionFirst = 0x60, kDescriptionLast = 0xa0;
constexpr uint32_t kFieldBytes[] = {4, 8};

// The frame AppleGVA's decoded-picture record names for an HEVC picture: the record pointer is at
// P+0x10 and its current frame at the record's +0x08 (`field_08`). Null where either is.
const uint8_t *hevcFrame(const uint8_t *P)
{
	const uint8_t *record = (const uint8_t *)u64At(P, 0x10);
	return record ? (const uint8_t *)u64At(record, 0x08) : nullptr;
}

// The surface description `d` of `frame` names, where it is one whose width, height and pixel
// format `d` gives: retained, or null.
IOSurfaceRef describedSurface(const uint8_t *frame, FrameDescription d)
{
	IOSurfaceRef surface = IOSurfaceLookup(u32At(frame, d.id()));
	if (!surface)
		return nullptr;
	if (IOSurfaceGetWidth(surface) == u32At(frame, d.width()) &&
	    IOSurfaceGetHeight(surface) == u32At(frame, d.height()) &&
	    IOSurfaceGetPixelFormat(surface) == u32At(frame, d.format()))
		return surface;
	CFRelease(surface);
	return nullptr;
}

// Why an HEVC picture's frame record gave no output surface.
enum class NoOutput { kNone, kMany, kNotInSessionLayout };

// The surface AppleGVA decodes an HEVC picture into. An HEVC decode command carries no output on
// the command (c->output is null and there is no following transfer command, unlike H.264); the
// output frame is named in the decode's parameters, in AppleGVA's own decoded-picture record
// (hevcFrame), which describes its surface (FrameDescription). The first picture of `context`'s
// whose frame describes a surface in exactly one layout of the search window shows the session's
// layout, which `context` keeps; a later picture's surface is the one its frame describes in that
// layout. A frame that describes none, or describes one in more than one layout, gives none, and
// *why says which. The returned surface is retained; the caller releases it.
IOSurfaceRef hevcOutputSurface(Context *context, const uint8_t *P, NoOutput *why)
{
	*why = NoOutput::kNone;
	const uint8_t *frame = hevcFrame(P);
	if (!frame)
		return nullptr;
	if (const uint32_t known = context->hevc_description.load(std::memory_order_relaxed)) {
		IOSurfaceRef surface = describedSurface(frame, FrameDescription::unpacked(known));
		if (!surface)
			*why = NoOutput::kNotInSessionLayout;
		return surface;
	}
	IOSurfaceRef only = nullptr;
	FrameDescription found = {};
	for (uint32_t bytes : kFieldBytes)
		for (uint32_t start = kDescriptionFirst; start <= kDescriptionLast; start += 4) {
			IOSurfaceRef surface = describedSurface(frame, {start, bytes});
			if (!surface)
				continue;
			if (only) {
				CFRelease(only);
				CFRelease(surface);
				*why = NoOutput::kMany;
				return nullptr;
			}
			only = surface;
			found = {start, bytes};
		}
	if (only)
		context->hevc_description.store(found.packed(), std::memory_order_relaxed);
	return only;
}

// Where in its output surface an HEVC picture lands, in luma samples: its tile's place in an HEIF
// grid's canvas, which AppleGVA names in the picture's parameters at P+0x58 (across) and P+0x5c
// (down), and (0, 0) for a frame of its own. Measured on the RTX 5080 host (2026-11-03): for the
// 12, 12, 32 and 2 tiles of 2048x1536, 2000x1400, 4096x2048 and 1024x1024 grids of 512x512 tiles
// drawn through Core Animation, each into one canvas of its image, the two read each tile's
// column and row times 512; for every picture decoded into a frame of its own, both read 0.
struct Place {
	uint32_t x, y;
};

Place hevcTilePlace(const uint8_t *P) { return {u32At(P, 0x58), u32At(P, 0x5c)}; }

// The picture's size as the SPS crops it (its conformance window, in chroma samples of 4:2:0):
// what the host's copy lands.
void hevcPictureSize(const rgfx::video::h265::Sps &sps, uint32_t *width, uint32_t *height)
{
	const bool crops = sps.conformance_window_flag;
	const uint32_t cropX = crops ? 2 * (sps.conf_win_left_offset + sps.conf_win_right_offset) : 0;
	const uint32_t cropY = crops ? 2 * (sps.conf_win_top_offset + sps.conf_win_bottom_offset) : 0;
	*width = sps.pic_width_in_luma_samples > cropX ? sps.pic_width_in_luma_samples - cropX : 0;
	*height = sps.pic_height_in_luma_samples > cropY ? sps.pic_height_in_luma_samples - cropY : 0;
}

// The part of a picture `width` by `height` that lies in a surface `surfaceWidth` by
// `surfaceHeight` from `place`, a place inside it, into `width` and `height`, in whole chroma
// samples: an odd remainder loses its last column or row. A grid's tiles are all of one size, so
// a tile of its last column or row reaches past a canvas whose size is no whole number of tiles;
// its surface's memory holds whole tiles, but its planes, and the device's copy of them
// (RgfxIOSurface.h), hold the canvas alone (measured on the RTX 5080 host: a 2000x1400 grid of
// 512x512 tiles drawn through Core Animation lands in a canvas of planes 2000x1400 and 1000x700,
// 2048 bytes a row, chroma at byte 3145728 of 4718592, the bytes of 2048x1536).
void clipToSurface(Place place, size_t surfaceWidth, size_t surfaceHeight, uint32_t *width,
                   uint32_t *height)
{
	const auto clip = [](uint32_t at, size_t side, uint32_t *size) {
		if (at + (uint64_t)*size > side)
			*size = (uint32_t)(side - at) & ~1u;
	};
	clip(place.x, surfaceWidth, width);
	clip(place.y, surfaceHeight, height);
}

// The four characters of `fourcc`, as a string.
struct FourCc {
	char text[5];
};
FourCc fourCcText(uint32_t fourcc)
{
	FourCc f = {};
	for (int i = 0; i < 4; i++) {
		const char c = (char)(fourcc >> (24 - 8 * i));
		f.text[i] = c >= 0x20 && c < 0x7f ? c : '?';
	}
	return f;
}

// Logs, once a context, how its first output surface lies, as AppleGVA's pool made it: its size
// and format, and each plane's bytes per row, first byte (from the surface's) and rows.
void outputSaid(const Context *context, IOSurfaceRef s)
{
	const size_t planes = IOSurfaceGetPlaneCount(s);
	const uint8_t *base = (const uint8_t *)IOSurfaceGetBaseAddress(s);
	size_t rowBytes[2] = {}, offsets[2] = {}, heights[2] = {};
	for (size_t p = 0; p < 2 && p < planes; p++) {
		rowBytes[p] = IOSurfaceGetBytesPerRowOfPlane(s, p);
		heights[p] = IOSurfaceGetHeightOfPlane(s, p);
		const uint8_t *at = (const uint8_t *)IOSurfaceGetBaseAddressOfPlane(s, p);
		offsets[p] = base && at >= base ? (size_t)(at - base) : 0;
	}
	os_log(rgfxLog(),
	       "RGFX: video: a context's first output surface: sub-ID 0x%llx, %zux%zu %{public}s, "
	       "%zu planes: rows of %zu and %zu bytes, at bytes %zu and %zu, %zu and %zu rows; %zu "
	       "bytes",
	       (unsigned long long)context->sub_id, IOSurfaceGetWidth(s), IOSurfaceGetHeight(s),
	       fourCcText(IOSurfaceGetPixelFormat(s)).text, planes, rowBytes[0], rowBytes[1],
	       offsets[0], offsets[1], heights[0], heights[1], IOSurfaceGetAllocSize(s));
}

// Logs, once a process for each request of its fields and answer, what AppleGVA asked
// GetPixelBufferInfo (the function and sub-ID it names, the frame's size and format) and what the
// driver answered: its status, the codec and host layout it took the request for, and on kOk each
// plane's size, pitch and alignment. Returns `status`.
uint32_t pixelInfoSaid(const PixelRequirement &r, uint32_t status, uint32_t codec,
                       const RgfxVideoOutputLayout &layout)
{
	static char site;
	uint64_t kind = 0xcbf29ce484222325ull;
	for (size_t i = 0; i < offsetof(PixelRequirement, widths); i++)
		kind = (kind ^ ((const uint8_t *)&r)[i]) * 0x100000001b3ull;
	kind = (kind ^ status) * 0x100000001b3ull;
	if (!rgfxLogFirst(&site, kind))
		return status;
	const bool ok = status == 0;
	os_log(rgfxLog(),
	       "RGFX: video: GetPixelBufferInfo: function 0x%x, sub-ID 0x%x (+0x08 0x%x, +0x0c 0x%x, "
	       "+0x1c 0x%x, +0x24 0x%x), %ux%u %{public}s, %u planes: status %u, codec %u, layout "
	       "[%u, %u] at %u; planes %ux%u and %ux%u, pitches %u and %u, alignments %u and %u",
	       r.function_id, r.sub_id, r.field_08, r.field_0c, r.field_1c, r.field_24, r.width,
	       r.height, fourCcText(r.fourcc).text, r.planes, status, codec, layout.granularity[0],
	       layout.granularity[1], layout.alignment, ok ? r.widths[0] : 0, ok ? r.heights[0] : 0,
	       ok ? r.widths[1] : 0, ok ? r.heights[1] : 0, ok ? r.pitches[0] : 0,
	       ok ? r.pitches[1] : 0, ok ? r.alignments[0] : 0, ok ? r.alignments[1] : 0);
	return status;
}

// Commits `sets` and the access unit at `bytes` on `context`'s session, into `output` at `place`
// (`width` by `height` of it there; RgfxVideoChannel.hpp), the sets sent only where they changed
// since the session's last, or where the work that carried those failed, as it may have reached no
// ring: the work on the host, or null. The host takes the sets it has again.
void *commitPicture(Context *context, std::vector<uint8_t> &sets, const uint8_t *bytes,
                    size_t size, IOSurfaceRef output, Place place = {0, 0}, uint32_t width = 0,
                    uint32_t height = 0)
{
	if (!context->output_said.exchange(true))
		outputSaid(context, output);
	if (const int status = context->sent_work ? rgfx::video::tokenStatus(context->sent_work) : 0) {
		if (status == -1)
			context->sent.clear();
		rgfx::video::releaseToken(std::exchange(context->sent_work, nullptr));
	}
	const bool changed = sets != context->sent;
	rgfx::video::Decode d = {};
	d.bytes = bytes;
	d.size = size;
	d.parameterSets = changed ? sets.data() : nullptr;
	d.parameterSetsSize = changed ? (uint32_t)sets.size() : 0;
	d.output = output;
	d.x = place.x;
	d.y = place.y;
	d.width = width;
	d.height = height;
	void *work = rgfx::video::decode(context->session, d);
	if (work && changed) {
		context->sent = std::move(sets);
		rgfx::video::releaseToken(std::exchange(context->sent_work, rgfx::video::retainToken(work)));
	}
	if (!work) {
		static std::atomic<bool> said;
		notSent(said, "no texture over its output, or no command buffer");
	}
	return work;
}

// Whether the host takes the HEVC picture whose slice segments are the `size` bytes at `au`, of
// `sps` and `pps`, by what its caps say it decodes. It refuses, saying why once a reason: its
// coded size outside the caps' least and largest; a tile column of the PPS narrower than the
// caps' narrowest (RgfxVideoDecodeCaps); or, where its first slice segment's header gives
// NumPicTotalCurr (h265::currentReferences), more current references than the caps'
// max_references. A bound the caps leave 0 refuses nothing, and a header or PPS the driver cannot
// read leaves the verdict to the host. AppleGVA's HEVC decoder hears of a refusal only as a failed
// schedule (RgfxVideoStatus.hpp), so a picture the host would refuse fails its own: its frame and
// every one after it carry kVTVideoDecoderMalfunctionErr, where a schedule that went ahead would
// deliver it and the next one undecoded.
bool hevcTaken(const rgfx::video::h265::Sps &sps, const rgfx::video::h265::Pps &pps,
               const uint8_t *au, size_t size)
{
	const RgfxVideoCodecCaps *caps = rgfx::video::hostCodec(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE);
	if (!caps)
		return true;
	const uint32_t coded[2] = {sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples};
	for (int i = 0; i < 2; i++)
		if ((caps->min_size[i] && coded[i] < caps->min_size[i]) ||
		    (caps->max_size[i] && coded[i] > caps->max_size[i])) {
			static std::atomic<bool> said;
			notSent(said, "its coded size is outside the sizes the host decodes");
			return false;
		}
	const RgfxVideoDecodeCaps bounds = rgfx::video::decodeCaps(RGFX_VIDEO_CODEC_HEVC);
	if (sps.bit_depth_luma_minus8 && !rgfx::video::main10SizeTaken(bounds, coded[0], coded[1])) {
		static std::atomic<bool> said;
		notSent(said, "the host's driver decodes 10-bit pictures of its size with wrong colours");
		return false;
	}
	uint32_t narrowest;
	if (bounds.min_tile_width && rgfx::video::h265::narrowestTileColumn(sps, pps, &narrowest) &&
	    narrowest != 0 && narrowest < bounds.min_tile_width) {
		static std::atomic<bool> said;
		notSent(said, "a tile column of its PPS is narrower than the host decodes");
		return false;
	}
	uint32_t current;
	if (caps->max_references && rgfx::video::h265::currentReferences(sps, pps, au, size, &current) &&
	    current > caps->max_references) {
		static std::atomic<bool> said;
		notSent(said, "its current reference sets hold more pictures than the host decodes");
		return false;
	}
	return true;
}

// Commits the HEVC picture `c` decodes on its context's session: its work on the host, or null
// where it could not be sent. Its slice segments lie one after another in one bitstream buffer,
// each named by a record of the picture's.
void *decodeHevcPicture(const Command *c)
{
	Context *context = (Context *)c->context;
	const uint8_t *P = c->parameters;
	if (!context || !context->session || !P) {
		static std::atomic<bool> said;
		notSent(said, "its command names no decode session or no picture record");
		return nullptr;
	}
	constexpr size_t kSliceRecord = 0x328;
	const uint32_t slices = u32At(P, 0x28);
	const uint8_t *records = (const uint8_t *)u64At(P, 0x30);
	const uint8_t *bytes;
	size_t bufferBytes;
	if (!slices || !records) {
		static std::atomic<bool> said;
		notSent(said, "its picture record holds no slice count (+0x28) or no slice records (+0x30)");
		return nullptr;
	}
	if (!hevcBitstreamBuffer(context->driver, u32At(records, 0x8), &bytes, &bufferBytes)) {
		static std::atomic<bool> said;
		notSent(said, "its first slice record names (+0x8) no bitstream buffer of the driver's");
		return nullptr;
	}
	uint64_t first = UINT64_MAX, end = 0;
	for (uint32_t i = 0; i < slices; i++) {
		const uint8_t *r = records + i * kSliceRecord;
		const uint64_t offset = u32At(r, 0x10), size = u32At(r, 0x18);
		first = offset < first ? offset : first;
		end = offset + size > end ? offset + size : end;
	}
	if (end > bufferBytes || first >= end) {
		static std::atomic<bool> said;
		notSent(said, "its slice segments are empty or run past their bitstream buffer");
		return nullptr;
	}
	std::vector<uint8_t> sets;
	const auto *sps = (const rgfx::video::h265::Sps *)u64At(P, 0x18);
	const auto *pps = (const rgfx::video::h265::Pps *)u64At(P, 0x20);
	if (!sps || !pps || !rgfx::video::h265::writeSps(*sps, sets) ||
	    !rgfx::video::h265::writePps(*pps, sets)) {
		static std::atomic<bool> said;
		notSent(said, "its parameter sets are refused");
		return nullptr;
	}
	if (!hevcTaken(*sps, *pps, bytes + first, end - first))
		return nullptr;
	NoOutput why;
	IOSurfaceRef output = hevcOutputSurface(context, P, &why);
	if (!output) {
		static_assert(kDescriptionFirst == 0x60 && kDescriptionLast == 0xa0,
		              "the lines below name the search window");
		static std::atomic<bool> none, many, session;
		if (why == NoOutput::kMany)
			notSent(many, "its frame record describes a surface in more than one layout "
			              "from +0x60 to +0xa0");
		else if (why == NoOutput::kNotInSessionLayout)
			notSent(session, "its frame record describes no surface of its own "
			                 "in its session's layout");
		else
			notSent(none, "its frame record describes no surface of its own "
			              "from +0x60 to +0xa0");
		return nullptr;
	}
	// A tile's place lies inside its canvas, of whole chroma samples, and the part of it that
	// lands there is what the SPS's conformance window crops it to, which is what the host's copy
	// lands.
	const Place place = hevcTilePlace(P);
	uint32_t width, height;
	hevcPictureSize(*sps, &width, &height);
	const uint32_t whole[2] = {width, height};
	const size_t across = IOSurfaceGetWidth(output), down = IOSurfaceGetHeight(output);
	if (place.x < across && place.y < down)
		clipToSurface(place, across, down, &width, &height);
	if (place.x % 2 || place.y % 2 || place.x >= across || place.y >= down || width == 0 ||
	    height == 0) {
		static std::atomic<bool> said;
		notSent(said, "its place lies off its output surface");
		CFRelease(output);
		return nullptr;
	}
	// The SPS sent crops the picture to that part: its window grown on the right and the bottom,
	// in chroma samples.
	if (width != whole[0] || height != whole[1]) {
		auto cropped = std::make_unique<rgfx::video::h265::Sps>(*sps);
		if (!sps->conformance_window_flag) {
			cropped->conformance_window_flag = 1;
			cropped->conf_win_left_offset = cropped->conf_win_right_offset = 0;
			cropped->conf_win_top_offset = cropped->conf_win_bottom_offset = 0;
		}
		cropped->conf_win_right_offset += (whole[0] - width) / 2;
		cropped->conf_win_bottom_offset += (whole[1] - height) / 2;
		sets.clear();
		if (!rgfx::video::h265::writeSps(*cropped, sets) ||
		    !rgfx::video::h265::writePps(*pps, sets)) {
			static std::atomic<bool> said;
			notSent(said, "its parameter sets are refused");
			CFRelease(output);
			return nullptr;
		}
	}
	void *work =
	    commitPicture(context, sets, bytes + first, end - first, output, place, width, height);
	CFRelease(output);
	return work;
}

// The SPS of an H.264 picture of `context`'s that AppleGVA decodes into a `width` x `height`
// surface, its parsed form at `record` and its PPS's seq_parameter_set_id `ppsSps`, in `sps`: read
// in the session's layout, or in the one layout it fits where the session has none yet
// (rgfx::video::h264::chooseSpsLayout), which the session then keeps. False, logged, where it fits
// no layout, more than one, or not the session's.
bool h264Sps(Context *context, const uint8_t *record, uint32_t ppsSps, uint32_t width,
             uint32_t height, rgfx::video::h264::Sps *sps)
{
	using namespace rgfx::video::h264;
	const uint8_t kept = context->h264_sps_layout.load();
	if (kept) {
		*sps = spsIn(record, (SpsLayout)kept);
		if (spsFits(*sps, ppsSps, width, height))
			return true;
		static std::atomic<bool> said;
		notSent(said, "its SPS does not describe its picture in its session's layout");
		return false;
	}
	SpsLayout layout;
	NoLayout why;
	if (chooseSpsLayout(record, ppsSps, width, height, &layout, sps, &why)) {
		context->h264_sps_layout.store((uint8_t)layout);
		return true;
	}
	static std::atomic<bool> none, many;
	if (why == NoLayout::kMany)
		notSent(many, "its SPS describes its picture in both layouts of AppleGVA's");
	else
		notSent(none, "its SPS describes its picture in no layout of AppleGVA's");
	return false;
}

// Commits the H.264 picture `c` decodes on its context's session: its work on the host, or null
// where it could not be sent.
void *decodeH264Picture(const Command *c)
{
	Context *context = (Context *)c->context;
	const uint8_t *P = c->parameters;
	if (!context || !context->session || !P || !c->output) {
		static std::atomic<bool> said;
		notSent(said, "its command names no decode session, no picture record or no output");
		return nullptr;
	}
	// The access unit: the slices, which lie one after another in one bitstream buffer.
	const uint8_t *bytes;
	size_t bufferBytes;
	const uint32_t pool = u32At(P, 0x270), index = u32At(P, 0x274), slices = u32At(P, 0x278);
	const uint8_t *entries = (const uint8_t *)u64At(P, 0x290);
	if (!slices || !entries) {
		static std::atomic<bool> said;
		notSent(said, "its picture record holds no slice count (+0x278) or no slice entries (+0x290)");
		return nullptr;
	}
	if (!bitstreamBuffer(context->driver, pool, index, &bytes, &bufferBytes)) {
		static std::atomic<bool> said;
		notSent(said, "its picture record names (+0x270, +0x274) no bitstream buffer of the driver's");
		return nullptr;
	}
	uint64_t first = UINT64_MAX, end = 0;
	for (uint32_t i = 0; i < slices; i++) {
		const uint8_t *e = (const uint8_t *)u64At(entries, i * 8);
		if (!e) {
			static std::atomic<bool> said;
			notSent(said, "one of its slice entries is null");
			return nullptr;
		}
		const uint64_t size = u32At(e, 0), offset = u32At(e, 4);
		first = offset < first ? offset : first;
		end = offset + size > end ? offset + size : end;
	}
	if (end > bufferBytes) {
		static std::atomic<bool> said;
		notSent(said, "its slices run past their bitstream buffer");
		return nullptr;
	}
	// The parameter sets, sent where they differ from the last ones.
	const uint8_t *spsRecord = (const uint8_t *)u64At(P, 0x260);
	const auto *pps = (const rgfx::video::h264::Pps *)u64At(P, 0x268);
	IOSurfaceRef output = outputSurface(c);
	if (!spsRecord || !pps || !output) {
		static std::atomic<bool> said;
		notSent(said, "its picture record holds no SPS (+0x260) or no PPS (+0x268), or its "
		              "command no output surface");
		return nullptr;
	}
	rgfx::video::h264::Sps sps;
	if (!h264Sps(context, spsRecord, pps->seq_parameter_set_id, (uint32_t)IOSurfaceGetWidth(output),
	             (uint32_t)IOSurfaceGetHeight(output), &sps))
		return nullptr;
	std::vector<uint8_t> sets;
	if (!rgfx::video::h264::writeSps(sps, sets) || !rgfx::video::h264::writePps(*pps, sps, sets)) {
		static std::atomic<bool> said;
		notSent(said, "its parameter sets are refused");
		return nullptr;
	}
	return commitPicture(context, sets, bytes + first, end - first, output);
}

// Commits the picture `c` decodes, of its context's codec.
void *decodePicture(const Command *c)
{
	const Context *context = (const Context *)c->context;
	if (!context)
		return nullptr;
	return context->sub_id == kCodecHevc ? decodeHevcPicture(c) : decodeH264Picture(c);
}

// --- encode ----------------------------------------------------------------------------------

// The host's encoder of `codec`: its caps, or null where the host lists none, or lists it with no
// rate control (RgfxVideoEncodeCaps, which reads that as none).
const RgfxVideoCodecCaps *hostEncoder(uint32_t codec)
{
	const RgfxVideoCodecCaps *caps = rgfx::video::hostCodec(codec, RGFX_VIDEO_ENCODE);
	return caps && rgfx::video::encodeCaps(codec).rate_controls != 0 ? caps : nullptr;
}

// An H.264 encode command's parameters (Command::parameters, P), as AppleGVA's encoder fills them
// for the encode function's sub-ID 0x800. Where the access unit goes: the bitstream buffer of the
// driver's it names by pool and index, which is a ring of `capacity` bytes; the access unit starts
// at `start`, and the driver writes the cursor past its last byte at `end`. Then the source frame,
// an IOSurface; AppleGVA's own records of the stream it codes: its SPS and PPS, laid out as the
// decoder's parsed ones (RgfxVideoH264.hpp), the picture's NAL header and its rate control; and
// the record the driver writes the access unit's length in.
constexpr size_t kEncodePool = 0x000, kEncodeIndex = 0x004, kEncodeCapacity = 0x008,
                 kEncodeStart = 0x00c, kEncodeEnd = 0x010, kEncodeSource = 0x020,
                 kEncodeSps = 0x2f0, kEncodePps = 0x2f8, kEncodeNal = 0x310, kEncodeRate = 0x328,
                 kEncodeLength = 0x330;
// The picture's NAL header (the record at P+0x310): its nal_ref_idc, and its nal_unit_type, 5 for
// an IDR picture.
constexpr size_t kNalRefIdc = 0x08, kNalUnitType = 0x0c;
constexpr uint32_t kNalIdr = 5;
// The picture's slice headers as AppleGVA writes them: their count at P+0x308, and at P+0x318 a
// table of where each lies, a pointer a slice header, the slice header's pic_order_cnt_lsb at
// +0x20. AppleGVA writes the order count twice the frame's place in display order from its IDR
// picture's (POC type 0).
constexpr size_t kEncodeSliceCount = 0x308, kEncodeSlices = 0x318, kSlicePocLsb = 0x20;
// AppleGVA's SPS record's VUI, which follows its vui_parameters_present_flag (RgfxVideoH264.hpp):
// its bitstream_restriction_flag at +0x3a4 and max_num_reorder_frames at +0x3bc. A stream that
// codes frames in display order says 1 and 0 there; one that may code a frame ahead of its place
// leaves the flag 0 or says more frames.
constexpr size_t kVuiBitstreamRestriction = 0x3a4, kVuiMaxNumReorderFrames = 0x3bc;
// The rate control (the record at P+0x328): its mode, 0 for a QP of AppleGVA's own a frame, and
// that QP. What the other modes and the other fields hold is not read yet. The driver forwards the
// words at +0x24 and +0x28, whose meaning nothing states, as the host's frame rate (numerator and
// denominator; a 0 in either sends none). Under mode 0 both read 0 in every frame of a 1080p
// session at 30 frames a second, with a data rate limit and without (measured on a macOS 26.7.2
// guest, RTX 3090 host, 2026-12-03), so the host gets no frame rate.
constexpr size_t kRateMode = 0x00, kRateQp = 0x10, kRateField24 = 0x24, kRateField28 = 0x28;
constexpr uint32_t kRateConstantQp = 0;
// The length record (P+0x330): the access unit's length in bits, which AppleGVA reads once the
// command is done (it takes none of 7 bits or fewer). AppleGVA's rate control reads the word at
// +0x3c, whose name nothing states: with the access unit's bits there too, it moves its QP each
// frame toward the session's average bitrate; with 0, it keeps one QP a session, and an 8 Mbit/s
// stream at 1080p came out at 6.6 Mbit/s (measured on a macOS 26.7.2 guest, Iris Xe host,
// 2026-11-16).
constexpr size_t kLengthBits = 0x6c, kLengthField3c = 0x3c;

// The SPS profile maps to one bit of the host's profile mask.
uint32_t h264Profile(uint32_t idc)
{
	return idc == 66 ? RGFX_VIDEO_H264_BASELINE
	     : idc == 77 ? RGFX_VIDEO_H264_MAIN
	     : idc == 100 ? RGFX_VIDEO_H264_HIGH
	                  : 0;
}

// The settings the host encodes the frame of command parameters `P` with, from the source
// `source` and AppleGVA's records of its stream, into `out`; false, logged once a reason, where
// they ask what the host does not encode.
bool encodeSettings(Context *context, const uint8_t *P, IOSurfaceRef source,
                    RgfxVideoEncodeSettings *out, rgfx::video::h264::Sps *spsOut)
{
	const RgfxVideoCodecCaps *caps = hostEncoder(RGFX_VIDEO_CODEC_H264);
	const uint8_t *spsRecord = (const uint8_t *)u64At(P, kEncodeSps);
	const auto *pps = (const rgfx::video::h264::Pps *)u64At(P, kEncodePps);
	const uint8_t *rate = (const uint8_t *)u64At(P, kEncodeRate);
	if (!caps || !spsRecord || !pps || !rate) {
		static std::atomic<bool> said;
		notSent(said, "its encode names no SPS (+0x2f0), no PPS (+0x2f8) or no rate control "
		              "(+0x328), or the host encodes no H.264");
		return false;
	}
	const uint32_t width = (uint32_t)IOSurfaceGetWidth(source),
	               height = (uint32_t)IOSurfaceGetHeight(source);
	rgfx::video::h264::Sps sps;
	if (!h264Sps(context, spsRecord, pps->seq_parameter_set_id, width, height, &sps))
		return false;
	const uint32_t profile = h264Profile(sps.profile_idc);
	if (!(caps->profiles & profile) || width % 2 || height % 2 ||
	    !rgfx::video::sizeTaken(caps, width, height)) {
		static std::atomic<bool> said;
		notSent(said, "its encode asks a profile or a size the host does not encode");
		return false;
	}
	RgfxVideoEncodeSettings s = {};
	s.width = width;
	s.height = height;
	s.format = RGFX_VIDEO_FORMAT_NV12;
	s.profile = profile;
	s.level = sps.level_idc;
	s.entropy = pps->entropy_coding_mode_flag ? RGFX_VIDEO_ENTROPY_CABAC : RGFX_VIDEO_ENTROPY_CAVLC;
	s.full_range = IOSurfaceGetPixelFormat(source) == '420f';
	// AppleGVA codes each frame's own keyframes (its NAL header says which): the host makes none
	// of its own.
	s.key_frame_interval = UINT32_MAX;
	s.frame_rate_num = u32At(rate, kRateField24);
	s.frame_rate_den = u32At(rate, kRateField28);
	if (s.frame_rate_num == 0 || s.frame_rate_den == 0)
		s.frame_rate_num = s.frame_rate_den = 0;
	s.quality = 50;
	const uint32_t mode = u32At(rate, kRateMode);
	if (mode != kRateConstantQp || !(rgfx::video::encodeCaps(RGFX_VIDEO_CODEC_H264).rate_controls &
	                                 (1u << RGFX_VIDEO_RATE_CQP))) {
		static std::atomic<bool> said;
		notSent(said, "its encode's rate control is of a mode the driver does not read");
		return false;
	}
	const uint32_t qp = std::min<uint32_t>(u32At(rate, kRateQp), 51);
	s.rate_control = RGFX_VIDEO_RATE_CQP;
	s.qp_i = s.qp_p = s.qp_b = qp;
	*out = s;
	*spsOut = sps;
	return true;
}

// Where the VUI follows the SPS in an SPS record of `context`'s layout.
size_t h264VuiAt(const Context *context)
{
	using rgfx::video::h264::SpsLayout;
	return context->h264_sps_layout.load() == (uint8_t)SpsLayout::kFourConstraintFlags
	           ? sizeof(rgfx::video::h264::Sps) - 8
	           : sizeof(rgfx::video::h264::Sps);
}

// Whether AppleGVA's H.264 stream of SPS record `record`, of `context`'s layout, codes frames out
// of display order (kVuiBitstreamRestriction): POC type 0, which the driver reads places from, and
// a VUI that does not say none.
bool h264Reorders(const Context *context, const uint8_t *record,
                  const rgfx::video::h264::Sps &sps)
{
	const size_t vui = h264VuiAt(context);
	const bool none = sps.vui_parameters_present_flag == 1 &&
	                  u32At(record, vui + kVuiBitstreamRestriction) == 1 &&
	                  u32At(record, vui + kVuiMaxNumReorderFrames) == 0;
	return sps.pic_order_cnt_type == 0 && !none;
}

// Logs, once a context, at its first frame, whether its H.264 frames go in the order they are
// coded (decideOrder) and what decided it: the host's answer (RGFX_VIDEO_ENCODE_CAP_REORDERED),
// and the stream's POC type, VUI, bitstream restriction and reorder frames (h264Reorders), from
// SPS record `record` of the context's layout.
void h264OrderSaid(const Context *context, const uint8_t *record,
                   const rgfx::video::h264::Sps &sps)
{
	const size_t vui = h264VuiAt(context);
	const bool cap = (rgfx::video::encodeCaps(RGFX_VIDEO_CODEC_H264).flags &
	                  RGFX_VIDEO_ENCODE_CAP_REORDERED) != 0;
	os_log(rgfxLog(),
	       "RGFX: video: an H.264 encode context's frames in coding order: %{public}s (the host "
	       "takes them so: %{public}s; POC type %u, VUI %u, bitstream restriction %u, reorder "
	       "frames %u, SPS layout %u)",
	       context->order.reordered ? "yes" : "no", cap ? "yes" : "no", sps.pic_order_cnt_type,
	       sps.vui_parameters_present_flag, u32At(record, vui + kVuiBitstreamRestriction),
	       u32At(record, vui + kVuiMaxNumReorderFrames),
	       (unsigned)context->h264_sps_layout.load());
}

// The pic_order_cnt_lsb of the first slice header of command parameters `P` (kEncodeSlices), in
// `lsb`; false where it names none.
bool h264PocLsb(const uint8_t *P, uint32_t *lsb)
{
	const uint8_t *table = (const uint8_t *)u64At(P, kEncodeSlices);
	const uint8_t *first = table ? (const uint8_t *)u64At(table, 0) : nullptr;
	if (!first || u32At(P, kEncodeSliceCount) == 0)
		return false;
	*lsb = u32At(first, kSlicePocLsb);
	return true;
}

// An HEVC encode command's parameters (Command::parameters, P), as AppleGVAHEVCEncoder's driver
// class for an Intel GPU fills them for the encode function's sub-ID 0x1000 (macOS 26.7.1's
// plug-in, booted on 26.7.2): the picture's order count (its PicOrderCntVal) at +0x4; the source
// frame, an IOSurface, at +0x10; the NAL unit type the plug-in chose for the picture, which its
// sample's sync attachments follow, at +0x33c; and the slice QP its rate control chose, at
// +0x3d8. The order count is the whole PicOrderCntVal, its most significant part kept by the
// plug-in, not the slice header's least significant bits. Where a frame's access unit comes out
// over the session's data rate limit, the plug-in codes the same frame again at a higher QP, twice
// at most, with the same order count, NAL unit type and source, and drops the first
// (hevcCodesAgain). The plug-in reads the access unit
// from the start of its bitstream pool's one buffer (pool 0), as many bytes as the word at +0x3a8
// less the one at +0x3a0, both of which it zeroes before each encode. It takes the access unit as
// Annex-B with 4-byte start codes: its VPS, SPS and PPS make the session's format description,
// and its slice segments, each start code rewritten to a 4-byte length in place, the sample; it
// drops NAL units of other types. Its own parameter sets and slice headers in the command are
// for a driver that codes under them; the host codes under its own, which the format description
// then carries.
constexpr size_t kHevcPoc = 0x004, kHevcSource = 0x010, kHevcNalType = 0x33c, kHevcBegin = 0x3a0,
                 kHevcEnd = 0x3a8, kHevcQp = 0x3d8;
// An IRAP picture's command names the plug-in's own parsed SPS at +0x320 (other pictures' name
// none): its sps_max_sub_layers_minus1 at +0x4, and its sps_max_num_reorder_pics of each sub-layer
// from +0xf3c, a word each.
constexpr size_t kHevcSps = 0x320, kHevcSpsSubLayers = 0x004, kHevcSpsReorder = 0xf3c;
// Two words the plug-in writes in each colour layer's command, 3 and 0x0101, and leaves 0 in an
// HEVC-with-alpha stream's alpha layer's (hevcAlphaLayer); what they mean is not known.
constexpr size_t kHevcField3cc = 0x3cc, kHevcField42c = 0x42c;

// Whether the plug-in's HEVC stream codes frames out of display order, as the SPS an IRAP
// picture's parameters `P` name says (kHevcSps): its highest sub-layer's reorder count above 0.
// Where they name no SPS the driver reads, the stream goes on as `order` had it: the host writes
// what it is told into the stream's own SPS, and a stream whose SPS changes under way has a second
// format description, which an app with one decoder for the stream stops at. At the first frame it
// is then a stream that may reorder, its frames taken as they come, at their places.
bool hevcReorders(const uint8_t *P, const EncodeOrder &order)
{
	const uint8_t *sps = (const uint8_t *)u64At(P, kHevcSps);
	const uint32_t top = sps ? u32At(sps, kHevcSpsSubLayers) : 7;
	if (top > 6)
		return !order.decided || order.reordered;
	return u32At(sps, kHevcSpsReorder + 4 * top) > 0;
}

// Logs, at a context's first frame and at a keyframe that changes it, whether its HEVC frames go
// in the order they are coded (decideOrder) and what decided it: the host's answer
// (RGFX_VIDEO_ENCODE_CAP_REORDERED), and the SPS command parameters `P` name (hevcReorders):
// whether they name one, its highest sub-layer and that sub-layer's reorder count; with the
// picture's NAL type and order count.
void hevcOrderSaid(const Context *context, const uint8_t *P)
{
	const uint8_t *sps = (const uint8_t *)u64At(P, kHevcSps);
	const uint32_t top = sps ? u32At(sps, kHevcSpsSubLayers) : 0;
	const bool cap = (rgfx::video::encodeCaps(RGFX_VIDEO_CODEC_HEVC).flags &
	                  RGFX_VIDEO_ENCODE_CAP_REORDERED) != 0;
	os_log(rgfxLog(),
	       "RGFX: video: an HEVC encode context's frames in coding order: %{public}s (the host "
	       "takes them so: %{public}s; SPS named %{public}s, highest sub-layer %u, its reorder "
	       "pictures %u; NAL type %u, order count %d)",
	       context->order.reordered ? "yes" : "no", cap ? "yes" : "no", sps ? "yes" : "no", top,
	       sps && top <= 6 ? u32At(sps, kHevcSpsReorder + 4 * top) : 0, u32At(P, kHevcNalType),
	       (int32_t)u32At(P, kHevcPoc));
}
constexpr uint32_t kHevcBitstreamPool = 0;

// The settings the host encodes the HEVC frame of command parameters `P` with, from its source
// `source`, into `out`: the source's size, format and range, Main from a '420v' or '420f' source
// and Main 10 from an 'x420' or 'xf20' one, and a constant QP, the one the plug-in chose for the
// picture; the plug-in's NAL types make every keyframe. False, logged once a reason, where the
// host does not encode it so.
bool encodeHevcSettings(const uint8_t *P, IOSurfaceRef source, RgfxVideoEncodeSettings *out)
{
	const RgfxVideoCodecCaps *caps = hevcEncoder();
	const OSType format = IOSurfaceGetPixelFormat(source);
	const bool deep = format == 'x420' || format == 'xf20';
	const uint32_t profile = deep ? RGFX_VIDEO_HEVC_MAIN_10 : RGFX_VIDEO_HEVC_MAIN;
	const uint32_t layout = deep ? RGFX_VIDEO_FORMAT_P010 : RGFX_VIDEO_FORMAT_NV12;
	const uint32_t width = (uint32_t)IOSurfaceGetWidth(source),
	               height = (uint32_t)IOSurfaceGetHeight(source);
	if (!caps || !(deep || format == '420v' || format == '420f') || !(caps->profiles & profile) ||
	    !(caps->formats & layout) || width % 2 || height % 2 ||
	    !rgfx::video::sizeTaken(caps, width, height)) {
		static std::atomic<bool> said;
		notSent(said, "its HEVC encode asks a format, profile or size the host does not encode");
		return false;
	}
	RgfxVideoEncodeSettings s = {};
	s.width = width;
	s.height = height;
	s.format = layout;
	s.profile = profile;
	s.full_range = format == '420f' || format == 'xf20';
	s.key_frame_interval = UINT32_MAX;
	s.quality = 50;
	s.rate_control = RGFX_VIDEO_RATE_CQP;
	s.qp_i = s.qp_p = s.qp_b = std::min<uint32_t>(u32At(P, kHevcQp), 51);
	*out = s;
	return true;
}

// Whether the HEVC encode of parameters `P` from `source` codes the alpha layer of an HEVC-with-
// alpha stream. **Measured** (macOS 26.7.3's plug-in, 2026-12-06): AVAssetWriter's HEVC with
// alpha opens two encode contexts, the colour one fed '420v' surfaces and the alpha one '420f'
// surfaces (the alpha plane as luma), and the alpha one's P+0x3cc and +0x42c are 0 where every
// colour context's seen, plain HEVC's too, holds 3 and 0x0101. (+0x3d0, 0x1b in a colour
// context's, the plug-in leaves unwritten in the alpha one's: 0 mostly, stale bytes now and then.)
bool hevcAlphaLayer(const uint8_t *P, IOSurfaceRef source)
{
	return IOSurfaceGetPixelFormat(source) == '420f' && u32At(P, kHevcField3cc) == 0 &&
	       u32At(P, kHevcField42c) == 0;
}

// Commits the HEVC encode of parameters `P` on `context`'s session: its work on the host, or null
// where it could not be sent.
void *encodeHevcFrame(Context *context, const uint8_t *P)
{
	IOSurfaceRef source = (IOSurfaceRef)u64At(P, kHevcSource);
	const uint8_t *buffer;
	size_t bytes;
	if (!source || CFGetTypeID(source) != IOSurfaceGetTypeID() ||
	    !bitstreamBuffer(context->driver, kHevcBitstreamPool, 0, &buffer, &bytes) || bytes < 8) {
		static std::atomic<bool> said;
		notSent(said, "its HEVC encode names no source surface (+0x10), or the driver has no "
		              "bitstream pool 0");
		return nullptr;
	}
	rgfx::video::Encode e = {};
	e.source = source;
	if (!encodeHevcSettings(P, source, &e.settings))
		return nullptr;
	context->hevc_size = e.settings.width << 16 | e.settings.height;
	context->hevc_alpha = hevcAlphaLayer(P, source);
	// An IRAP picture (BLA, IDR or CRA) the plug-in asks for is a keyframe; the host makes no other.
	const uint32_t nal = u32At(P, kHevcNalType);
	e.forceKeyframe = nal >= 16 && nal <= 21;
	// The plug-in's frame again, at a higher QP, is coded in place of the last one sent, of its
	// place in display order, unless it is a keyframe (hevcCodesAgain).
	const uint32_t poc = u32At(P, kHevcPoc), id = IOSurfaceGetID(source);
	e.inPlace = hevcCodesAgain(context->hevc_last, poc, id, e.forceKeyframe);
	// A stream that codes frames out of display order (hevcReorders) sends each at its place, the
	// order count after its keyframe's; another counts its frames.
	const bool first = !context->order.decided, before = context->order.reordered;
	if (e.forceKeyframe || first)
		decideOrder(context->order, RGFX_VIDEO_CODEC_HEVC, hevcReorders(P, context->order),
		            context->frames);
	if (first || context->order.reordered != before)
		hevcOrderSaid(context, P);
	if (context->order.reordered) {
		e.settings.flags |= RGFX_VIDEO_ENCODE_REORDERED;
		e.frameIndex = placeOf(context->order, e.forceKeyframe, poc, 0, 1);
	} else {
		e.frameIndex = e.inPlace ? context->frames - 1 : context->frames;
	}
	// The host's access unit is never longer than the wire's bound for its size; the start codes
	// made 4 bytes long add one a NAL unit at most, which the pool's buffer has room for.
	const uint64_t bound = (uint64_t)e.settings.width * e.settings.height *
	                           (e.settings.format == RGFX_VIDEO_FORMAT_P010 ? 2 : 1) * 3 / 2 +
	                       (1u << 20);
	e.capacity = std::min<uint64_t>(bound, bytes / 2);
	void *work = rgfx::video::encode(context->session, e);
	if (!work) {
		static std::atomic<bool> said;
		notSent(said, "a source of no format the host reads, or no command buffer");
		return nullptr;
	}
	if (context->order.reordered)
		context->frames = context->order.top + 1;
	else if (!e.inPlace)
		context->frames++;
	context->hevc_last = {true, poc, id};
	return work;
}

// Writes the Annex-B access unit `in` (`size` bytes, start codes of 3 or 4 bytes) into `out` (of
// `room` bytes) as the HEVC plug-in reads it: each VCL NAL unit, VPS, SPS and PPS after a 4-byte
// start code, its trailing zero bytes left out, and the NAL units of other types (access unit
// delimiters, SEI, filler), which the plug-in drops, left out. The bytes written; 0 where none
// fit or there is no slice segment.
uint64_t hevcAccessUnit(const uint8_t *in, uint64_t size, uint8_t *out, uint64_t room)
{
	auto startCode = [&](uint64_t i) {
		return i + 3 <= size && in[i] == 0 && in[i + 1] == 0 && in[i + 2] == 1;
	};
	uint64_t i = 0, written = 0;
	bool slices = false;
	while (i < size && !startCode(i))
		i++;
	while (i < size) {
		const uint64_t begin = i + 3;
		uint64_t end = begin;
		while (end < size && !startCode(end))
			end++;
		i = end;
		while (end > begin && in[end - 1] == 0)
			end--;
		if (end - begin < 2)
			continue;
		const uint32_t type = (in[begin] >> 1) & 0x3f;
		if (type > 34 || (type > 21 && type < 32))
			continue;
		if (written + 4 + (end - begin) > room)
			return 0;
		static const uint8_t code[4] = {0, 0, 0, 1};
		memcpy(out + written, code, 4);
		memcpy(out + written + 4, in + begin, end - begin);
		written += 4 + (end - begin);
		slices = slices || type <= 21;
	}
	return slices ? written : 0;
}

// What withAlphaVps did with an access unit: its VPS written as two layers; its VPS left as the
// host wrote it, of a form not written again, or with no room for the one written again; or no VPS
// of layer 0 in it.
enum class AlphaVps { kWritten, kOtherForm, kNoRoom, kNone };

// An HEVC-with-alpha stream's VPS. The plug-in makes the stream of two contexts' access units,
// the colour one's as layer 0 and the alpha one's as layer 1 (it rewrites their NAL units' layer
// IDs), and takes the stream's VPS from the colour one's as the host wrote it: of one layer, which
// a decoder reads as no alpha, every pixel opaque, a real Mac's too. The access unit `au` (`size`
// bytes of `room`, each NAL unit after a 4-byte start code, as hevcAccessUnit writes it) with its
// VPS written as a two-layer one (h265::alphaVps), `size` its new size; what it did, `size` left
// as it was where it holds no VPS of layer 0, its VPS has no SPS of layer 0 beside it or is of a
// form not written again, or the new one does not fit.
AlphaVps withAlphaVps(uint8_t *au, uint64_t &size, uint64_t room)
{
	struct Unit {
		uint64_t begin = 0, end = 0;
	} vps, sps;
	for (uint64_t i = 0; i + 4 + 2 <= size;) {
		const uint64_t begin = i + 4;
		uint64_t end = begin;
		while (end + 4 <= size && !(au[end] == 0 && au[end + 1] == 0 && au[end + 2] == 0 &&
		                            au[end + 3] == 1))
			end++;
		if (end + 4 > size)
			end = size;
		const uint32_t type = (au[begin] >> 1) & 0x3f;
		const uint32_t layer = (au[begin] & 1) << 5 | au[begin + 1] >> 3;
		Unit *unit = layer != 0 ? nullptr : type == 32 ? &vps : type == 33 ? &sps : nullptr;
		if (unit && unit->end == 0)
			*unit = {begin, end};
		i = end;
	}
	std::vector<uint8_t> made;
	if (vps.end == 0)
		return AlphaVps::kNone;
	if (sps.end == 0 ||
	    !rgfx::video::h265::alphaVps(au + vps.begin, vps.end - vps.begin, au + sps.begin,
	                                 sps.end - sps.begin, made))
		return AlphaVps::kOtherForm;
	// `made` is the VPS after its own start code, in place of the old one's.
	const uint64_t from = vps.begin - 4, grown = size - (vps.end - from) + made.size();
	if (grown > room)
		return AlphaVps::kNoRoom;
	memmove(au + from + made.size(), au + vps.end, size - vps.end);
	memcpy(au + from, made.data(), made.size());
	size = grown;
	return AlphaVps::kWritten;
}

// Whether HEVC encode context `c` codes the colour layer of an HEVC-with-alpha stream: it codes
// no alpha layer itself, and a live HEVC encode context of its source size codes one beside it.
// The plug-in takes the stream's VPS from the colour layer's access unit alone, so the alpha
// layer's is left as the host wrote it, and so is a lone context's, whatever hevcAlphaLayer said.
// Nothing but the size pairs the two: a plain HEVC encode of that size beside such a stream is
// taken for its colour layer too (docs/video/bugs.md, B104). The other contexts are read as of
// their last frames sent: the colour layer's first access unit finds its alpha layer because the
// plug-in sends each frame's alpha layer before its colour layer.
bool hevcWithAlpha(const Context *c)
{
	if (c->hevc_alpha)
		return false;
	const uint32_t size = c->hevc_size;
	std::lock_guard<std::mutex> hold(g_sessionLock);
	for (const Context *other : g_sessions)
		if (other != c && other->function_id == kFunctionEncode && other->sub_id == kEncodeHevc &&
		    other->hevc_alpha && other->hevc_size == size)
			return true;
	return false;
}

// Publishes the done HEVC encode of token `t` to the plug-in: its access unit at the start of the
// bitstream pool's buffer (hevcAccessUnit), and its length as the words at +0x3a0 (0) and +0x3a8.
// A frame the host did not encode, or whose access unit does not fit, publishes a length of 0,
// which the plug-in takes as no sample, and fails the context's next schedule.
void publishHevcEncoded(Token *t)
{
	uint8_t *P = t->parameters;
	RgfxVideoEncodeResult result = {};
	const uint8_t *bytes = nullptr;
	const uint8_t *buffer = nullptr;
	size_t room = 0;
	const bool done = rgfx::video::encodeResult(t->work, &result, &bytes) &&
	                  result.status == RGFX_VIDEO_ENCODE_OK && result.bitstream_size > 0 &&
	                  bitstreamBuffer(t->encode->driver, kHevcBitstreamPool, 0, &buffer, &room);
	uint64_t size =
	    done ? hevcAccessUnit(bytes, result.bitstream_size, const_cast<uint8_t *>(buffer), room) : 0;
	if (size > 0 && hevcWithAlpha(t->encode)) {
		// Logged once a process for each outcome, at the first access unit with a VPS of that
		// outcome; an access unit with no VPS logs nothing.
		const AlphaVps did = withAlphaVps(const_cast<uint8_t *>(buffer), size, room);
		static std::atomic<bool> said[3];
		static const char *const outcome[3] = {
		    "written with its alpha layer", "left of one layer: of a form not written again",
		    "left of one layer: the bitstream buffer has no room for the one written again"};
		if (did != AlphaVps::kNone && !said[(int)did].exchange(true))
			os_log(rgfxLog(), "RGFX: video: an HEVC-with-alpha stream's VPS %{public}s",
			       outcome[(int)did]);
	}
	if (size == 0) {
		t->encode->encode_failed = true;
		static std::atomic<bool> said;
		if (!said.exchange(true))
			os_log_error(rgfxLog(), "RGFX: video: an HEVC encode not delivered: host status %u, %llu bytes",
			             result.status, (unsigned long long)result.bitstream_size);
	}
	const uint64_t begin = 0;
	memcpy(P + kHevcBegin, &begin, sizeof begin);
	memcpy(P + kHevcEnd, &size, sizeof size);
}

// The macOS 26.7.3 x86-64 interactive encoder matches the whole NAL header,
// including nal_ref_idc. Keep non-reference pictures non-reference, and use
// priority 1 for every reference. The RBSP, including all slice data, is unchanged.
uint32_t interactiveAccessUnit(const uint8_t *in, size_t size, uint8_t *out, size_t room)
{
	if (!in || !out || size > UINT32_MAX || size > room)
		return 0;
	auto start = [&](size_t i) {
		return i + 3 <= size && !in[i] && !in[i + 1] && in[i + 2] == 1;
	};
	bool slice = false;
	size_t written = 0, i = 0;
	while (i < size && !start(i)) {
		if (in[i++] != 0)
			return 0;
	}
	while (i < size) {
		const size_t begin = i + 3;
		size_t end = begin;
		while (end < size && !start(end))
			end++;
		i = end;
		while (end > begin && !in[end - 1])
			end--;
		if (end <= begin + 1 || (in[begin] & 0x80))
			return 0;
		const unsigned type = in[begin] & 31;
		if (type == 6 || type == 9 || type == 12)
			continue;
		if (type != 1 && type != 5 && type != 7 && type != 8)
			return 0;
		if (type != 1 && !(in[begin] & 0x60))
			return 0;
		if ((type == 7 || type == 8) && end - begin > 252)
			return 0;
		const size_t prefix = (begin >= 4 && in[begin - 4] == 0) ? 4 : 3;
		memcpy(out + written, in + begin - prefix, prefix + end - begin);
		out[written + prefix] = (in[begin] & 0x60 ? 0x20 : 0) | type;
		written += prefix + end - begin;
		slice = slice || type == 1 || type == 5;
	}
	return slice ? (uint32_t)written : 0;
}

// The split H.264 encoder in the x86-64 25G342 guest consumes its final pass at
// Schedule's return. There is no subsequent status query for that command.
// The host does one encode, using the QP selected by the guest rate controller.
// The final pass's block is laid out as measured on macOS 26.7.3 (25G342) and found again on
// 15.8.2, 14.8.9, 13.7.8 and 12.7.6, and each block is taken as that layout only where its own
// values agree with it, checked in an order that reads no pointer of it before the block names one
// of this driver's own bitstream buffers: its pool and index (+0x20, +0x24) one of the driver's
// buffers (bitstreamBuffer, which reads no pointer of the block); +0x40 an IOSurface (CFGetTypeID)
// of a format and size the host encodes; a slice table (+0x478) of at least one slice (+0x468), a
// length (+0x488); the NAL record (+0x470) a coded slice's (nal_unit_type 1 or 5, nal_ref_idc 0 to
// 3); a QP of 0 to 51 (the first slice's +0xdf4 over the PPS's pic_init_qp); and an SPS record
// (+0x458) that h264Sps reads as that surface's picture, under the PPS (+0x460) it names, of a
// profile the host encodes. A block that fails is refused, logged once, and nothing is written into
// it; one that passes has its length written: the access unit's bytes, 0 where none is published.
constexpr size_t kLivePool = 0x20, kLiveIndex = 0x24, kLiveSource = 0x40,
                 kLiveSps = 0x458, kLivePps = 0x460, kLiveCount = 0x468,
                 kLiveNal = 0x470, kLiveSlices = 0x478, kLiveLength = 0x488,
                 kLiveSliceQpDelta = 0xdf4;

bool encodeInteractive(Context *context, const uint8_t *p)
{
	if (!p || !context->session || context->function_id != kFunctionEncode)
		return false;
	const auto *caps = interactiveEncoder();
	const uint32_t pool = u32At(p, kLivePool), index = u32At(p, kLiveIndex);
	const uint8_t *ring = nullptr;
	size_t capacity = 0;
	if (!caps || !bitstreamBuffer(context->driver, pool, index, &ring, &capacity) || !capacity) {
		static std::atomic<bool> said;
		notSent(said, "its final pass names no bitstream buffer of the driver's (+0x20, +0x24)");
		return false;
	}
	auto source = (IOSurfaceRef)u64At(p, kLiveSource);
	auto sps = (const uint8_t *)u64At(p, kLiveSps);
	auto pps = (const rgfx::video::h264::Pps *)u64At(p, kLivePps);
	auto nal = (const uint8_t *)u64At(p, kLiveNal);
	auto slices = (const uint8_t *)u64At(p, kLiveSlices);
	auto length = (uint32_t *)u64At(p, kLiveLength);
	if (!source || CFGetTypeID(source) != IOSurfaceGetTypeID() || !sps || !pps || !nal ||
	    !slices || !u32At(p, kLiveCount) || !length) {
		static std::atomic<bool> said;
		notSent(said, "its final pass names no source surface (+0x40), SPS, PPS, NAL record or "
		              "slice table (+0x458 to +0x478), or length (+0x488)");
		return false;
	}
	auto slice = (const uint8_t *)u64At(slices, 0);
	const uint32_t width = (uint32_t)IOSurfaceGetWidth(source);
	const uint32_t height = (uint32_t)IOSurfaceGetHeight(source);
	const uint32_t format = IOSurfaceGetPixelFormat(source);
	const uint32_t nalType = u32At(nal, kNalUnitType);
	const int64_t qp =
	    slice ? 26LL + pps->pic_init_qp_minus26 + (int32_t)u32At(slice, kLiveSliceQpDelta) : -1;
	rgfx::video::h264::Sps parsed = {};
	if (!slice || (format != '420v' && format != '420f') || (width | height) % 2 ||
	    !rgfx::video::sizeTaken(caps, width, height) || (nalType != 1 && nalType != kNalIdr) ||
	    u32At(nal, kNalRefIdc) > 3 || qp < 0 || qp > 51 || pps->entropy_coding_mode_flag > 1 ||
	    !h264Sps(context, sps, pps->seq_parameter_set_id, width, height, &parsed) ||
	    !(caps->profiles & h264Profile(parsed.profile_idc))) {
		static std::atomic<bool> said;
		notSent(said, "its final pass is not of the layout measured on macOS 12 to 26: no slice, or "
		              "a source, NAL record, QP or SPS of no picture the host encodes");
		return false;
	}
	// The block is of the layout measured: its length is AppleGVA's, 0 until an access unit is
	// published in its buffer.
	const uint32_t zero = 0;
	memcpy(length, &zero, sizeof zero);
	const uint32_t profile = h264Profile(parsed.profile_idc);
	rgfx::video::Encode e = {};
	e.source = source;
	e.settings.width = width;
	e.settings.height = height;
	e.settings.format = RGFX_VIDEO_FORMAT_NV12;
	e.settings.profile = profile;
	e.settings.level = parsed.level_idc;
	// Baseline never uses CABAC. Main and High follow the requested PPS.
	e.settings.entropy = profile != RGFX_VIDEO_H264_BASELINE && pps->entropy_coding_mode_flag
	                         ? RGFX_VIDEO_ENTROPY_CABAC
	                         : RGFX_VIDEO_ENTROPY_CAVLC;
	e.settings.full_range = format == '420f';
	e.settings.key_frame_interval = UINT32_MAX;
	e.settings.rate_control = RGFX_VIDEO_RATE_CQP;
	e.settings.qp_i = e.settings.qp_p = e.settings.qp_b = (uint32_t)qp;
	e.settings.quality = 50;
	e.forceKeyframe = u32At(nal, kNalUnitType) == kNalIdr;
	// The NAL record gives nal_ref_idc just before nal_unit_type. The host
	// codes a disposable P picture against the last reference, in one session.
	e.settings.flags = RGFX_VIDEO_ENCODE_INTERACTIVE;
	if (!e.forceKeyframe && u32At(nal, kNalRefIdc) == 0)
		e.settings.flags |= RGFX_VIDEO_ENCODE_NON_REFERENCE;
	e.frameIndex = context->frames;
	e.capacity = capacity;
	void *work = rgfx::video::encode(context->session, e);
	if (!work)
		return false;
	++context->frames;
	RgfxVideoEncodeResult result = {};
	const uint8_t *bytes = nullptr;
	uint32_t size = 0;
	if (rgfx::video::waitToken(work) == 1 && rgfx::video::encodeResult(work, &result, &bytes) &&
	    result.status == RGFX_VIDEO_ENCODE_OK && result.bitstream_size <= capacity &&
	    result.frame_index == e.frameIndex) {
		// The output pool may have been retired while the host was encoding.
		std::lock_guard<std::mutex> hold(g_poolLock);
		if (Driver *driver = liveDriver((uint64_t)context->driver))
			for (const auto &b : driver->pools)
				if (b.pool == pool && index < b.count && b.buffers[index] == ring) {
					size = interactiveAccessUnit(bytes, result.bitstream_size,
					                            b.buffers[index], b.bytes);
					break;
				}
	}
	rgfx::video::releaseToken(work);
	memcpy(length, &size, sizeof size);
	return size != 0;
}

// Commits the encode command `c`'s frame on its context's session: its work on the host, or null
// where it could not be sent.
void *encodeFrame(const Command *c)
{
	Context *context = (Context *)c->context;
	const uint8_t *P = c->parameters;
	if (!context || !context->session || context->function_id != kFunctionEncode || !P) {
		static std::atomic<bool> said;
		notSent(said, "its encode command names no encode session or no parameters");
		return nullptr;
	}
	if (context->sub_id == kEncodeHevc)
		return encodeHevcFrame(context, P);
	IOSurfaceRef source = (IOSurfaceRef)u64At(P, kEncodeSource);
	const uint8_t *nal = (const uint8_t *)u64At(P, kEncodeNal);
	const uint32_t capacity = u32At(P, kEncodeCapacity);
	const uint8_t *ring;
	size_t ringBytes;
	if (!source || CFGetTypeID(source) != IOSurfaceGetTypeID() || !nal || capacity < 2 ||
	    !bitstreamBuffer(context->driver, u32At(P, kEncodePool), u32At(P, kEncodeIndex), &ring,
	                     &ringBytes) ||
	    capacity > ringBytes || u32At(P, kEncodeStart) >= capacity) {
		static std::atomic<bool> said;
		notSent(said, "its encode names no source surface (+0x20), no NAL header (+0x310), or "
		              "no bitstream ring of the driver's (+0x0 to +0xc)");
		return nullptr;
	}
	rgfx::video::Encode e = {};
	e.source = source;
	rgfx::video::h264::Sps sps;
	if (!encodeSettings(context, P, source, &e.settings, &sps))
		return nullptr;
	e.forceKeyframe = u32At(nal, kNalUnitType) == kNalIdr;
	// A stream that codes frames out of display order (h264Reorders) sends each at its place, from
	// its slice header's order count (h264PocLsb); another counts its frames.
	const uint8_t *record = (const uint8_t *)u64At(P, kEncodeSps);
	const bool first = !context->order.decided;
	if (e.forceKeyframe || first)
		decideOrder(context->order, RGFX_VIDEO_CODEC_H264, h264Reorders(context, record, sps),
		            context->frames);
	if (first)
		h264OrderSaid(context, record, sps);
	uint32_t lsb = 0;
	if (context->order.reordered) {
		e.settings.flags |= RGFX_VIDEO_ENCODE_REORDERED;
		const uint32_t wrap = 1u << (std::min(sps.log2_max_pic_order_cnt_lsb_minus4, 12u) + 4);
		// A picture whose slice headers it does not name comes after every frame sent.
		e.frameIndex = h264PocLsb(P, &lsb)
		                   ? placeOf(context->order, e.forceKeyframe, lsb, wrap, 2)
		                   : placeAfter(context->order);
	} else {
		e.frameIndex = context->frames;
	}
	// The ring holds the access unit; it never fills, as its cursors would then meet.
	e.capacity = capacity - 1;
	void *work = rgfx::video::encode(context->session, e);
	if (!work) {
		static std::atomic<bool> said;
		notSent(said, "a source of no format the host reads, or no command buffer");
		return nullptr;
	}
	context->frames = context->order.reordered ? context->order.top + 1 : context->frames + 1;
	return work;
}

// Publishes the done encode of token `t` to AppleGVA: its access unit written in the bitstream
// ring at the command's start, wrapping at the ring's end, the end cursor past it, and its length
// in bits. A frame the host did not encode, or whose access unit is not fit to publish, leaves the
// end at the start and a length of 0, which AppleGVA takes as no access unit, and fails the
// context's next schedule. The length record's +0x3c takes the bits as well, for AppleGVA's rate
// control (kLengthField3c). Once a token, under g_tokenLock.
void publishEncoded(Token *t)
{
	if (t->published)
		return;
	t->published = true;
	if (t->encode->sub_id == kEncodeHevc) {
		publishHevcEncoded(t);
		return;
	}
	uint8_t *P = t->parameters;
	uint8_t *length = (uint8_t *)u64At(P, kEncodeLength);
	const uint32_t capacity = u32At(P, kEncodeCapacity), start = u32At(P, kEncodeStart);
	RgfxVideoEncodeResult result = {};
	const uint8_t *bytes = nullptr;
	const uint8_t *ring = nullptr;
	size_t ringBytes = 0;
	const bool done = rgfx::video::encodeResult(t->work, &result, &bytes) &&
	                  result.status == RGFX_VIDEO_ENCODE_OK && result.bitstream_size > 0 &&
	                  result.bitstream_size < capacity && start < capacity && length &&
	                  bitstreamBuffer(t->encode->driver, u32At(P, kEncodePool), u32At(P, kEncodeIndex),
	                                  &ring, &ringBytes) &&
	                  capacity <= ringBytes;
	const uint32_t size = done ? (uint32_t)result.bitstream_size : 0;
	if (done) {
		uint8_t *to = const_cast<uint8_t *>(ring);
		const uint32_t first = std::min(size, capacity - start);
		memcpy(to + start, bytes, first);
		memcpy(to, bytes + first, size - first);
	} else {
		t->encode->encode_failed = true;
		static std::atomic<bool> said;
		if (!said.exchange(true))
			os_log_error(rgfxLog(), "RGFX: video: an encode not delivered: host status %u, %llu bytes",
			             result.status, (unsigned long long)result.bitstream_size);
	}
	const uint32_t end = (uint32_t)(((uint64_t)start + size) % capacity), bits = size * 8;
	memcpy(P + kEncodeEnd, &end, sizeof end);
	if (length) {
		memcpy(length + kLengthBits, &bits, sizeof bits);
		memcpy(length + kLengthField3c, &bits, sizeof bits);
	}
}

uint64_t answer(int entry, uint64_t a0, uint64_t a1, uint64_t a2)
{
	switch (entry) {
	case 0: { // CreateDriver
		if (!a0)
			return kBadArgument;
		Driver *driver = new Driver{};
		std::lock_guard<std::mutex> hold(g_poolLock);
		g_drivers.push_back(driver);
		*(void **)a0 = driver;
		return kOk;
	}
	case 2: { // CreateContexts
		ContextInit *ci = (ContextInit *)a1;
		if (!ci || !ci->info || (ci->info->count && (!ci->info->functions || !ci->info->contexts)))
			return kBadArgument;
		// The contexts made before the refused one go with their sessions, which leave the live
		// ones.
		const auto refuse = [ci](uint32_t made, Context *refused) {
			for (uint32_t i = 0; i < made; i++) {
				deleteContext((Context *)ci->info->contexts[i]);
				ci->info->contexts[i] = nullptr;
			}
			delete refused;
			return kUnsupported;
		};
		for (uint32_t i = 0; i < ci->info->count; i++) {
			const FunctionInfo *fi = ci->info->functions[i];
			Context *context = fi ? new Context{(Driver *)a0, fi->function_id, fi->sub_id,
							    fi->width, fi->height, nullptr, {}}
					      : nullptr;
			const bool encode = context && fi->function_id == kFunctionEncode &&
			                    fi->sub_id != kAnalyzeH264;
			const uint32_t codec = encode ? ((fi->sub_id == kEncodeH264 || fi->sub_id == kInteractiveH264)
			                                     ? RGFX_VIDEO_CODEC_H264
			                                 : fi->sub_id == kEncodeHevc ? RGFX_VIDEO_CODEC_HEVC
			                                                             : 0)
			                       : context && fi->function_id == kFunctionDecode
			                           ? decodedCodec(fi->sub_id)
			                           : 0;
			if (encode) {
				// An encode of a coded size the host does not encode is refused here, where
				// VideoToolbox hears of it at its session's create.
				// An HEVC encode takes the host's encoder only where the plug-in can drive it
				// (hevcEncoder).
				const RgfxVideoCodecCaps *caps = fi->sub_id == kInteractiveH264 ? interactiveEncoder()
				                                 : codec == RGFX_VIDEO_CODEC_HEVC ? hevcEncoder()
				                                 : codec                       ? hostEncoder(codec)
				                                                               : nullptr;
				const bool sized = caps && rgfx::video::sizeTaken(caps, fi->width, fi->height);
				if (sized)
					context->session = rgfx::video::openSession(codec, RGFX_VIDEO_ENCODE);
				if (!context->session) {
					static std::atomic<bool> said;
					if (!said.exchange(true))
						os_log_error(rgfxLog(),
						             "RGFX: video: an %{public}s encode of %ux%u refused at its "
						             "create: %{public}s",
						             codec == RGFX_VIDEO_CODEC_HEVC ? "HEVC" : "H.264", fi->width,
						             fi->height,
						             !caps    ? "the host has no encoder the driver drives"
						             : !sized ? "the host encodes no picture of its size"
						                      : "no session opened");
					return refuse(i, context);
				}
				std::lock_guard<std::mutex> hold(g_sessionLock);
				g_sessions.push_back(context);
			} else if (codec != 0) {
				// A stream of a coded size the host does not decode is refused here, where
				// VideoToolbox hears of it and turns to its software decoder: AppleGVA's H.264
				// decoder hears of no failure later, and its HEVC decoder hears of one only as
				// a failed frame and every frame after it (RgfxVideoStatus.hpp).
				if (!rgfx::video::sizeTaken(rgfx::video::hostCodec(codec, RGFX_VIDEO_DECODE),
				                            fi->width, fi->height)) {
					static std::atomic<bool> said[2];
					const bool hevc = codec == RGFX_VIDEO_CODEC_HEVC;
					if (!said[hevc].exchange(true))
						os_log_error(rgfxLog(),
						             "RGFX: video: an %s decode of %ux%u refused at its create: "
						             "the host decodes no picture of its coded size",
						             hevc ? "HEVC" : "H.264", fi->width, fi->height);
				} else if (codec == RGFX_VIDEO_CODEC_HEVC &&
				           rgfx::video::main10Output(fi->output.fourcc) &&
				           !rgfx::video::main10SizeTaken(rgfx::video::decodeCaps(codec), fi->width,
				                                         fi->height)) {
					// A stream that changes to such a size comes here too: VideoToolbox makes a
					// session anew for its new format.
					static std::atomic<bool> said;
					if (!said.exchange(true))
						os_log_error(rgfxLog(),
						             "RGFX: video: a 10-bit HEVC decode of %ux%u refused at its "
						             "create: the host's driver decodes pictures of its size with "
						             "wrong colours",
						             fi->width, fi->height);
				} else {
					context->session = rgfx::video::openSession(codec, RGFX_VIDEO_DECODE);
				}
				if (!context->session) {
					return refuse(i, context);
				}
				std::lock_guard<std::mutex> hold(g_sessionLock);
				g_sessions.push_back(context);
			}
			ci->info->contexts[i] = context;
		}
		ci->capabilities = g_capabilities;
		return kOk;
	}
	case 3: { // DeleteContexts
		const ContextDelete *cd = (const ContextDelete *)a1;
		if (!cd)
			return kBadArgument;
		for (uint32_t i = 0; i < cd->count; i++)
			deleteContext((Context *)cd->contexts[i]);
		return kOk;
	}
	case 4: { // GetBitstreamBufferInfo
		BitstreamRequirement *r = (BitstreamRequirement *)a1;
		if (!r)
			return kBadArgument;
		// An encode's buffers are written by the driver alone: AMD's driver answers 8 bytes.
		const uint32_t alignment =
		    r->function_id == kFunctionEncode ? 8 : bitstreamAlignment(r->sub_id);
		for (uint32_t &a : r->alignment)
			a = alignment;
		return kOk;
	}
	case 5: { // AllocateBitstreamBufferPool
		BitstreamPool *p = (BitstreamPool *)a1;
		if (!p || !p->addresses || p->count == 0 || p->count > 32 || p->size == 0)
			return kBadArgument;
		std::lock_guard<std::mutex> hold(g_poolLock);
		Driver *driver = liveDriver(a0);
		if (!driver)
			return kBadArgument;
		const BitstreamBuffers *made = allocatePool(driver->pools, p->pool, p->size, p->count);
		if (!made)
			return kNoMemory;
		for (uint32_t i = 0; i < p->count; i++)
			p->addresses[i] = (uint64_t)made->buffers[i];
		return kOk;
	}
	case 6: { // FreeBitstreamBufferPool
		std::lock_guard<std::mutex> hold(g_poolLock);
		Driver *driver = liveDriver(a0);
		if (!driver)
			return kBadArgument;
		for (BitstreamBuffers &b : driver->pools)
			if (b.count && b.pool == (uint32_t)a1)
				freePool(b);
		return kOk;
	}
	case 7: { // GetPixelBufferInfo
		PixelRequirement *r = (PixelRequirement *)a1;
		if (!r || !r->widths || !r->heights || !r->pitches || !r->alignments)
			return kBadArgument;
		// Where the host decodes the codec in place (outputLayout), what the decode writes: the
		// coded picture's whole rows and columns, in the host's units, at its planes' alignment,
		// as AMD's driver on a Mac answers (rows of whole macroblocks, at 256 bytes): the planes'
		// rows those, the frame's width as it is, and AppleGVA extends the planes below the
		// frame by the rows past it.
		const uint32_t codec = r->function_id == kFunctionEncode ? 0 : decodedCodec(r->sub_id);
		const RgfxVideoOutputLayout layout = rgfx::video::outputLayout(codec);
		// Two planes, of a byte a sample (NV12) or two (P010).
		uint32_t sampleBytes;
		switch (r->fourcc) {
		case 'NV12':
		case '420v':
		case '420f':
			sampleBytes = 1;
			break;
		case 'x420':
		case 'xf20':
			sampleBytes = 2;
			break;
		default:
			return pixelInfoSaid(*r, kUnsupportedFormat, codec, layout);
		}
		if (r->planes != 2)
			return pixelInfoSaid(*r, kUnsupportedFormat, codec, layout);
		if (r->width == 0 || r->height == 0 || r->width > kMaxFrameSide || r->height > kMaxFrameSide)
			return pixelInfoSaid(*r, kBadArgument, codec, layout);
		// What the host's copy writes, a picture's crop at each plane's origin (a frame's; a tile
		// in a canvas lands at its place, hevcTilePlace): luma of the frame's size, chroma of
		// half, in whole pairs; each plane's first byte and pitch at the alignment its texture and
		// the copy take, one pitch for both planes.
		uint32_t alignment = rgfx::video::outputPlaneAlignment(sampleBytes);
		if (alignment == 0)
			return pixelInfoSaid(*r, kUnsupported, codec, layout);
		uint32_t codedWidth = r->width, codedHeight = r->height;
		if (layout.granularity[0] != 0 && layout.granularity[1] != 0 && layout.alignment != 0) {
			const auto roundUp = [](uint32_t v, uint32_t unit) { return (v + unit - 1) / unit * unit; };
			codedWidth = roundUp(r->width, layout.granularity[0]);
			codedHeight = roundUp(r->height, layout.granularity[1]);
			// A multiple of both: the textures' and the host's.
			alignment = std::lcm(alignment, layout.alignment);
		}
		const uint32_t chromaWidth = (r->width + 1) / 2, chromaHeight = (codedHeight + 1) / 2;
		const uint32_t codedChroma = (codedWidth + 1) / 2;
		const uint32_t row = codedWidth * sampleBytes > codedChroma * 2 * sampleBytes
		                         ? codedWidth * sampleBytes
		                         : codedChroma * 2 * sampleBytes;
		const uint32_t pitch = (row + alignment - 1) / alignment * alignment;
		r->widths[0] = r->width;
		r->heights[0] = codedHeight;
		r->widths[1] = chromaWidth;
		r->heights[1] = chromaHeight;
		for (int p = 0; p < 2; p++) {
			r->pitches[p] = pitch;
			r->alignments[p] = alignment;
		}
		return pixelInfoSaid(*r, kOk, codec, layout);
	}
	case 9: { // FreePixelBufferPool: the frames go, so do the textures over them
		{
			std::lock_guard<std::mutex> hold(g_poolLock);
			if (Driver *driver = liveDriver(a0))
				for (BitstreamBuffers &b : driver->pixelPools)
					if (b.count && b.pool == (uint32_t)a1)
						freePool(b);
		}
		std::lock_guard<std::mutex> hold(g_sessionLock);
		for (Context *context : g_sessions)
			rgfx::video::forgetOutputs(context->session);
		return kOk;
	}
	case 10: { // ScheduleCommands
		const CommandList *cl = (const CommandList *)a1;
		TokenList *tl = (TokenList *)a2;
		if (!cl || !tl || cl->count != tl->count || !tl->tokens)
			return kBadArgument;
		// The work of the list's HEVC decodes, held for the schedule to wait on its verdict
		// (RgfxVideoStatus.hpp).
		std::vector<void *> verdicts;
		bool sent = true, hostFailed = false;
		{
			// One list of a context's at a time, so its pictures reach its session in AppleGVA's
			// order: the schedule locks of the contexts the list names, taken in their order in
			// memory. Another context's list goes on meanwhile, as a picture's work here can take
			// milliseconds (the first textures over a new output surface wait for the host).
			std::vector<Context *> contexts;
			for (uint32_t i = 0; i < cl->count; i++) {
				const Command *decode = workCommand(cl->commands[i]);
				Context *context = decode ? (Context *)decode->context : nullptr;
				if (context &&
				    std::find(contexts.begin(), contexts.end(), context) == contexts.end())
					contexts.push_back(context);
			}
			std::sort(contexts.begin(), contexts.end(), std::less<Context *>());
			std::vector<std::unique_lock<std::mutex>> holds;
			holds.reserve(contexts.size());
			for (Context *context : contexts)
				holds.emplace_back(context->schedule);
			for (uint32_t i = 0; i < cl->count && sent; i++) {
				const Command *decode = workCommand(cl->commands[i]);
				// A command the driver carries out nowhere fails its schedule: answered done, its
				// caller would take a surface nothing was written into for its result.
				if (!decode)
					notCarriedOut(cl->commands[i]);
				Context *context = decode ? (Context *)decode->context : nullptr;
				const bool encode = decode && decode->function_id == kFunctionEncode;
				// An encode the host failed since this context's last schedule fails this one
				// (publishEncoded).
				const bool failed = encode && context && context->encode_failed.exchange(false);
				hostFailed = hostFailed || failed;
				// The host holds no frame of this context's to code again in place.
				if (failed)
					context->hevc_last = {};
				// Analysis has no separate host work. AppleGVA consumes the second
				// pass before returning to its caller, without querying its token.
				const bool split = encode && context && (context->sub_id == kAnalyzeH264 ||
				                                          context->sub_id == kInteractiveH264);
				if (split && !failed) {
					sent = decode->sub_id == context->sub_id &&
					       (context->sub_id == kAnalyzeH264 || encodeInteractive(context, decode->parameters));
					if (!sent)
						break;
				}
				void *work = !decode || failed || split ? nullptr
				             : encode          ? encodeFrame(decode)
				                               : decodePicture(decode);
				{
					std::lock_guard<std::mutex> tokens(g_tokenLock);
					const uint64_t n = g_seqno++;
					Token *t = &g_tokens[n % kTokens];
					rgfx::video::releaseToken(t->work);
					*t = {n, work, encode && work ? context : nullptr,
					      encode && work ? const_cast<uint8_t *>(decode->parameters) : nullptr, false};
					tl->tokens[i] = t;
				}
				sent = work || failed || split;
				if (work && context && !encode &&
				    rgfx::video::waitsForHost(context->sub_id == kCodecHevc))
					verdicts.push_back(rgfx::video::retainToken(work));
			}
		}
		// Out of the lock, so other sessions' pictures go to the host meanwhile.
		for (void *work : verdicts) {
			hostFailed = rgfx::video::waitToken(work) == -1 || hostFailed;
			rgfx::video::releaseToken(work);
		}
		if (rgfx::video::scheduleFails(sent, hostFailed)) {
			scheduleFailed(sent ? "the host failed its picture" : "the driver could not send it");
			return rgfx::video::kNotSent;
		}
		return kOk;
	}
	case 11: { // QueryCommandStatus
		QueryList *ql = (QueryList *)a1;
		if (!ql || !ql->queries)
			return kBadArgument;
		for (uint32_t i = 0; i < ql->count; i++) {
			Query &q = ql->queries[i];
			Token *t = (Token *)q.token;
			if (!t)
				return kBadArgument;
			// A query of an encode with its detail set waits for it, out of the lock.
			void *wait = nullptr;
			{
				std::lock_guard<std::mutex> hold(g_tokenLock);
				if (t->encode && q.detail && t->work && rgfx::video::tokenStatus(t->work) == 0)
					wait = rgfx::video::retainToken(t->work);
			}
			if (wait) {
				rgfx::video::waitToken(wait);
				rgfx::video::releaseToken(wait);
			}
			std::lock_guard<std::mutex> hold(g_tokenLock);
			const int status = t->work ? rgfx::video::tokenStatus(t->work) : 1;
			if (status != 0) {
				// A done encode's access unit reaches AppleGVA's ring before it hears it is done.
				if (t->encode && t->work)
					publishEncoded(t);
				rgfx::video::releaseToken(t->work);
				t->work = nullptr;
			}
			q.status = rgfx::video::queryStatus(status);
			q.field_14 = 0;
		}
		return kOk;
	}
	case 8: { // AllocatePixelBufferPool: an encoder's buffers, one a record
		const PixelPool *p = (const PixelPool *)a1;
		if (!p || !p->records || p->count == 0 || p->count > 32 ||
		    std::find(std::begin(kPixelPoolKinds), std::end(kPixelPoolKinds), p->pool) ==
		        std::end(kPixelPoolKinds))
			return kBadArgument;
		const uint64_t asked = (uint64_t)p->size_factors[0] * p->size_factors[1];
		if (p->pool == 0x10 && (p->count > 4 || asked > (64ull << 20) || !interactiveEncoder()))
			return kBadArgument;
		if (asked == 0 || asked > (1ull << 32))
			return kBadArgument;
		for (uint32_t i = 0; i < p->count; i++)
			if (!p->records[i].address)
				return kBadArgument;
		std::lock_guard<std::mutex> hold(g_poolLock);
		Driver *driver = liveDriver(a0);
		if (!driver)
			return kBadArgument;
		const BitstreamBuffers *made = allocatePool(driver->pixelPools, p->pool, asked, p->count);
		if (!made)
			return kNoMemory;
		for (uint32_t i = 0; i < p->count; i++)
			*p->records[i].address = (uint64_t)made->buffers[i];
		return kOk;
	}
	case 15: { // GetDriverParameter
		DriverParamList *l = (DriverParamList *)a1;
		if (!l || !l->params)
			return kBadArgument;
		for (uint32_t i = 0; i < l->count; i++) {
			DriverParam &param = l->params[i];
			if (param.id == kParamCapabilities) {
				param.data = g_capabilities;
			} else if (param.id == kParamFunctionAvailable && param.data) {
				FunctionAvailable *fa = (FunctionAvailable *)param.data;
				const CapabilityBlock *b = (const CapabilityBlock *)g_capabilities;
				fa->budget = 0;
				for (uint32_t f = 0; f < b->function_count; f++)
					if (b->function[f].function_id == fa->function_id &&
					    b->function[f].sub_id == fa->sub_id && b->function[f].engine == fa->engine)
						fa->budget = (uint32_t)b->function[f].field_18;
				if (!fa->budget)
					return kUnsupported;
			} else if ((param.id == kParamDecodeLimit || param.id == kParam0c) && param.data) {
				*(uint32_t *)param.data = (uint32_t)(kEngineBudget / 0x5a000 * 0x5a000);
			} else {
				return kUnsupported;
			}
		}
		return kOk;
	}
	case 13: { // GetContextParameter
		ContextParamList *l = (ContextParamList *)a1;
		if (!l || !l->params)
			return kBadArgument;
		for (uint32_t i = 0; i < l->count; i++) {
			ContextParam &param = l->params[i];
			// A parameter the driver writes nothing for is refused: answered success, its asker
			// takes its own memory for the value (contextParamRefused).
			if (param.id != kParamTileInfo) {
				contextParamRefused(param);
				return kUnsupported;
			}
			const uint32_t codec = decodedCodec(param.sub_id);
			// The tile parameter is refused where the driver cannot write it whole: not a
			// decoder's, no record, or no decoder of the codec on the host (no device of ours in
			// the process, or caps without it).
			TileInfo tile;
			if (param.function_id != kFunctionDecode || !param.data || !codec ||
			    !tileInfo(codec, &tile))
				return kUnsupported;
			*(TileInfo *)param.data = tile;
		}
		return kOk;
	}
	case 1: { // DeleteDriver: its pools go with it
		std::lock_guard<std::mutex> hold(g_poolLock);
		Driver *driver = liveDriver(a0);
		if (!driver)
			return kBadArgument;
		for (BitstreamBuffers &b : driver->pools)
			if (b.count)
				freePool(b);
		for (BitstreamBuffers &b : driver->pixelPools)
			if (b.count)
				freePool(b);
		g_drivers.erase(std::find(g_drivers.begin(), g_drivers.end(), driver));
		delete driver;
		return kOk;
	}
	default: // Set{Context,Driver}Parameter: answered success
		return kOk;
	}
}

template <int N>
uint64_t entryPoint(uint64_t a0, uint64_t a1, uint64_t a2)
{
	return answer(N, a0, a1, a2);
}

template <int... N>
struct Entries {
	static void fill(DriverTable &t) { ((t.entry[N] = &entryPoint<N>), ...); }
};

DriverTable g_table;

} // namespace

extern "C" __attribute__((visibility("default"))) int
AVD_CreateAVDAccelerator(void **out, const void *params, void *identity)
{
	if (!out || !params || !identity)
		return 5;
	Entries<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15>::fill(g_table);
	g_table.driver = &g_tableDriver;
	DriverIdentity id = {};
	id.renderer_id = kRendererID;
	static std::once_flag filled;
	std::call_once(filled, [] {
		fillCapabilities(g_block);
		g_capabilities = &g_block;
	});
	id.capabilities = g_capabilities;
	id.field_10 = 1;
	memcpy(id.name, "RgfxVideo      ", 16);
	memcpy(identity, &id, offsetof(DriverIdentity, name) + sizeof id.name);
	*out = &g_table;
	return 0;
}

extern "C" __attribute__((visibility("default"))) int AVD_DestroyAVDAccelerator(void *table)
{
	return 0;
}
