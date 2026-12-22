/*
 * RgfxVideoChannel: the video driver's way to the host (RgfxVideoDriver.cpp), through the
 * process's Metal device, the bundle's own (RgfxMetalDevice+Video.mm).
 *
 * The driver runs in VideoToolbox's decoder and encoder services, where Metal's default device
 * is ours. A session is a video session on the host and a command queue of its own; each
 * picture is a command buffer of one video encoder on that queue, so it completes, names the
 * surface it writes and holds that surface's CPU locks as any command buffer does. Each access
 * unit is copied into the next of the session's own bitstream buffers, Shared buffers of the
 * device that the host reads in place: AppleGVA writes the next access unit into the same
 * buffer of its pool as soon as a picture is scheduled, without waiting for the decode that
 * reads it. The output surfaces are reached through textures over their planes, made once per
 * surface and place a picture lands at in it.
 *
 * An encode is a command buffer of the session's queue too: the host reads the source surface
 * through textures over its planes, in place, and writes the access unit and its result into a
 * Shared buffer of the session's, which goes back to the session once the driver lets go of the
 * encode's token.
 *
 * Plain C++, so the driver's AppleGVA side stays C++; every handle is opaque.
 */

#ifndef RGFX_VIDEO_CHANNEL_HPP_
#define RGFX_VIDEO_CHANNEL_HPP_

#include <IOSurface/IOSurfaceRef.h>
#include <cstddef>
#include <cstdint>

#include "reims_graphics_wire.h"

namespace rgfx::video {

/// The host's answers for `codec` (RGFX_VIDEO_CODEC_*) in `direction` (RGFX_VIDEO_DECODE or
/// RGFX_VIDEO_ENCODE), from the process's device: null where the process has no device of ours
/// or the host's hardware lacks the codec.
const RgfxVideoCodecCaps *hostCodec(uint32_t codec, uint32_t direction);

/// What the host's decoder of `codec` refuses beyond its caps (RgfxVideoCaps::decode): the
/// narrowest HEVC tile column it decodes. All zero where it names no bound, the process has no
/// device of ours, or the host lacks the codec.
RgfxVideoDecodeCaps decodeCaps(uint32_t codec);

/// The least alignment, in bytes, of the first byte and the row pitch of each plane of an output
/// surface of samples of `sampleBytes` bytes (1: NV12, 2: P010): the larger of the alignment the
/// process's device takes for a linear texture of each plane's format, as the textures the decode
/// lands through are, and the 4 bytes of the host's copy into the planes. 0 where the process has
/// no device of ours, or for another sample size.
uint32_t outputPlaneAlignment(uint32_t sampleBytes);

/// How the host lands a decode of `codec` in place, in an output surface's planes
/// (RgfxVideoCaps::layouts): the granularity it writes whole coded rows and columns in, and the
/// alignment of the planes it writes so. All zero where the host lands the codec's pictures by a
/// copy of their crop alone, the layout is past what a surface takes, or the process has no device
/// of ours.
RgfxVideoOutputLayout outputLayout(uint32_t codec);

/// The Darwin major release of the kernel the process runs on, kern.osrelease's first number (25
/// is macOS 26): 0 where it cannot be read. Read once a process. The video driver keys the
/// low-latency H.264 pair by it on x86-64, and the device's name for MPS (RgfxMpsCaller.hpp).
int darwinRelease();

/// What the host's encoder of `codec` takes beyond its caps (RgfxVideoCaps::encode): its rate
/// controls and B pictures. All zero where the process has no device of ours or the host has no
/// such encoder.
RgfxVideoEncodeCaps encodeCaps(uint32_t codec);

/// A session on the host, its queue, and the textures it made over output surfaces.
struct Session;

/// A session of `codec` in `direction`; null where the host has no such codec.
Session *openSession(uint32_t codec, uint32_t direction);

/// Ends `session` (null: nothing): its textures go, and the host drops it once its command
/// buffers are done.
void closeSession(Session *session);

/// Lets go of the textures `session` made over output surfaces, so the surfaces can go.
void forgetOutputs(Session *session);

/// One access unit to decode, of its session's codec: its slices' NAL units in Annex-B form,
/// `size` bytes at `bytes`, after the parameter sets at `parameterSets` where they changed
/// (H.264's SPS and PPS, HEVC's SPS and PPS; `parameterSetsSize` bytes, 0 for none), into the
/// two-plane surface `output`: NV12's ('420v', '420f'), or, for HEVC of 10 bits, P010's ('x420',
/// 'xf20'). The call copies the bytes: the caller may write them again once it returns.
///
/// The picture lands at `x`, `y` in `output` (luma samples from its top left; chroma at half of
/// each), `width` by `height` of it, its crop: at (0, 0) for a frame of its own, through
/// textures over the whole planes; at its place for an HEIF grid's tile in its canvas, through
/// textures of its crop there, which lies inside the planes. A place off (0, 0) is of even
/// samples, and each plane's first byte there is at the alignment outputPlaneAlignment answers.
/// For a frame of its own, the op names the rows the surface's planes hold (output_rows), which
/// the host may decode the whole coded picture into in place (outputLayout).
struct Decode {
	const uint8_t *bytes;
	size_t size;
	const uint8_t *parameterSets;
	uint32_t parameterSetsSize;
	IOSurfaceRef output;
	uint32_t x, y, width, height;
};

/// Commits the decode on `session`'s queue: a token for its completion, null where it was not
/// encoded (a surface of no format the codec lands in, a surface no texture lies over, or no
/// command buffer).
void *decode(Session *session, const Decode &decode);

/// One frame to encode on its session, of its codec: the two-plane surface `source`, NV12's
/// ('420v', '420f'), its whole planes, the settings' size; the `settings` in force from it on,
/// which the call sends the host where they differ from the last it sent the session (the
/// first's always); its place in display order, `frameIndex`; whether it must be a keyframe; and
/// whether it is coded in place of the session's last frame, whose access unit the guest drops
/// (`RGFX_VIDEO_ENCODE_IN_PLACE`, `frameIndex` the last one's). The access unit takes at most
/// `capacity` bytes.
struct Encode {
	IOSurfaceRef source;
	RgfxVideoEncodeSettings settings;
	uint64_t frameIndex;
	bool forceKeyframe;
	uint64_t capacity;
	bool inPlace;
};

/// Commits the encode on `session`'s queue: a token for its completion, null where it was not
/// encoded (a source of no format the host reads, no texture over it, no buffer for its access
/// unit, or no command buffer).
void *encode(Session *session, const Encode &encode);

/// What came of the encode `token` names, once it is done (tokenStatus 1): the host's result in
/// `result`, and its access unit's bytes, `result->bitstream_size` of them where it says
/// RGFX_VIDEO_ENCODE_OK, at `*bytes`, which stay until the token is let go. False where the
/// token is no encode's or is not done.
bool encodeResult(void *token, RgfxVideoEncodeResult *result, const uint8_t **bytes);

/// Where the work `token` names is: 0 running, 1 done, -1 failed.
int tokenStatus(void *token);

/// Waits until the work `token` names is done, and says how it went: 1 done, -1 failed.
int waitToken(void *token);

/// Holds `token` once more, until a releaseToken of it: `token` (null: nothing).
void *retainToken(void *token);

/// Lets go of `token` (null: nothing).
void releaseToken(void *token);

} // namespace rgfx::video

#endif
