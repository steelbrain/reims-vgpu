/*
 * RgfxLibraryStream: a library too large for one ring message, streamed to the host in chunks
 * (RGFX_CMD_LIBRARY_FROM_REGION) through a staging window of the device region.
 *
 * THE WINDOW. One block of the region: a page of ack slots (one a cache line), then a chunk block
 * for each chunk the library takes, up to kRgfxStagingBlocks used in turn, so the copy of one
 * chunk overlaps the host's copy-out of those before it, and the host still has chunks to copy
 * while the stream sleeps for an ack. The host writes a block's ack slot once it has copied its
 * chunk out, and the block is written again only then. The window is made for one stream, sized
 * to its library: chunks of the library split evenly into as few chunks of at most
 * kRgfxStagingChunkMax as hold it, each a whole number of pages, so a window is never more than
 * the library and five pages. It goes back to the region once the host has copied out every
 * chunk, so a process holds no window between streams.
 *
 * Where the region has no room for that window, one of two blocks is asked for, then smaller
 * chunks, down to a page each, so a library is streamed while any room for a window of two pages
 * and an ack page is left; only then is it refused.
 *
 * Streams are serialised in the process, so it holds at most one window at a time.
 *
 * A block is written again only once the host has copied its chunk out, which it does once the
 * context's lane takes the chunk, behind what the context posted before it, a pipeline's compile
 * among it: so the stream waits for each ack with no deadline, as the kext waits for the last
 * chunk's answer (RgfxAnswerWait.hpp), sleeping between looks (rgfxStreamIdleSleep). The wait
 * ends at the ack, at the device's stop, as the kext's waits do (rgfxStreamsStop: no ack comes
 * then, and the window is kept, never given out again), or with the process.
 *
 * What the small window changes (macOS 26.7.2 on a Radeon 780M host, 38 and 100 MiB libraries never
 * seen before, five boots, medians, windows as large as the library against four chunks): the
 * longest zeroing of a block went from 57 to 217 ms to 1 to 3 ms, and a library of 38 MiB took
 * 67 ms for 70, of 100 MiB 169 ms for 158, and with the host busy 174 ms for 263. Two chunks in
 * place of four took 28 % longer for 14 MiB with the guest's CPUs busy.
 *
 * No window is kept for the next stream: what a window costs is small beside the stream
 * (measured on the RTX 5080 host, 42 apps and 7 WebGL and WebGPU pages open, 75 processes with a
 * context: 52 streams in 10 processes, at most 12 in one; a window's take from the kext 69 us at
 * the median and 374 us at most, its give 26 us and 345 us, 6.1 ms in all against the streams'
 * 1.6 s, the host's compiles in them). That boot refused no region block, where the window each
 * process kept for its life had held 576 of the region's 731 MiB outside WindowServer's reserve,
 * and refused blocks from 41 processes on.
 *
 * Our own code; depends only on the committed wire header.
 */

#ifndef RGFX_LIBRARY_STREAM_HPP_
#define RGFX_LIBRARY_STREAM_HPP_

#include <cstdint>

#include "RgfxObjectModel.hpp"

class RgfxRegion;
class RgfxSerializer;

/// A page: the ack slots' block and the unit every chunk is a multiple of.
constexpr uint64_t kRgfxStagingPage = 0x1000;
/// The most bytes one chunk carries: 2 MiB, so no window is more than 8 MiB and its ack page. The
/// kext zeroes a window before the process has it, and the host makes each page of the region's as
/// it is first touched, which the stream waits for: with windows as large as their library, up to
/// 64 MiB, 14 to 54 MiB of the region were first touched in a boot, in 1.5 to 265 ms (30 boots of
/// macOS 11 to 26 on a Radeon 780M and an RTX 3090 host).
constexpr uint64_t kRgfxStagingChunkMax = 2ull << 20;
/// The most chunk blocks a window holds.
constexpr uint32_t kRgfxStagingBlocks = 4;

/// A staging window's shape: its chunks' size, how many chunk blocks it holds (1 to
/// kRgfxStagingBlocks), and its bytes, the ack page with them.
struct RgfxStagingShape {
	uint64_t chunk;
	uint32_t blocks;
	uint64_t bytes;
};

/// The shape of the window that streams `length` bytes (more than 0) in chunks of at most
/// `chunkMax` bytes (a multiple of a page, at least one): as few chunks as hold the library,
/// split evenly and rounded up to whole pages, and a block for each, up to `blocksMax`.
RgfxStagingShape rgfxStagingShape(uint64_t length, uint64_t chunkMax, uint32_t blocksMax);

/// What a stream asks for in turn where the region refuses the window before, from
/// kRgfxStagingBlocks chunks of kRgfxStagingChunkMax: two blocks, then of chunks each a quarter of
/// the ones before, down to a page. `*chunkMax` and `*blocksMax` become the next; false after the
/// last.
bool rgfxStagingSmaller(uint64_t *chunkMax, uint32_t *blocksMax);

/// What a stream does between looks for a block's ack (above): `looks` is how many looks found
/// no ack yet, from 1, for this block's chunk. It answers whether the stream looks again: false
/// once the device has stopped, where no ack comes.
using RgfxStreamIdle = bool (*)(void *context, uint64_t looks);

/// The microseconds rgfxStreamIdleSleep sleeps after look `looks`: 200 for the first 50 looks
/// (10 ms, most acks), then 1000 for 200 more, then 5000, however long the host's compile takes.
uint64_t rgfxStreamIdleUs(uint64_t looks);

/// The default idle: sleeps rgfxStreamIdleUs(looks) microseconds, then answers false once the
/// device has stopped (rgfxStreamsStopped).
bool rgfxStreamIdleSleep(void *context, uint64_t looks);

/// The device stopped: the kext closed the process's completions, which ends the completion
/// thread's wait (rgfxKextWaitCompletions), at the device's stop or the context's release. No ack
/// comes any more, so every stream's wait for one ends, and every later one's at once.
void rgfxStreamsStop();

/// Whether rgfxStreamsStop was called.
bool rgfxStreamsStopped();

/// Streams the `length` bytes at `bytes` to the host as one library, through a window of
/// `region` made for it: each chunk copied into the next block once the host has copied out what
/// it last held, then posted, carrying the content key where `key` (32 bytes) is not null. The
/// last chunk's answer is `*outStatus`, and the library's id `*outObjId`. Each wait for an ack has
/// no deadline, `idle(idleContext, looks)` called between its looks, and ends where it answers
/// false (the device stopped). The window goes back once every chunk posted is copied out, which
/// the host's acks say, so nothing the host may still read is given out again; a stream whose
/// wait ended unacked keeps it. False where the region has room for no window, where the host
/// did not take a chunk, or where a wait for an ack ended unacked.
bool rgfxStreamLibrary(RgfxRegion &region, RgfxSerializer &ser, const uint8_t *bytes,
                       uint64_t length, const uint8_t *key, RgfxObjId *outObjId,
                       uint32_t *outStatus, RgfxStreamIdle idle = rgfxStreamIdleSleep,
                       void *idleContext = nullptr);

#endif // RGFX_LIBRARY_STREAM_HPP_
