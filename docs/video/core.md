# Core

`crates/reims-vgpu-video`'s `core` module (`src/core.rs`) is what the host's video arms
share, independent of the host, the driver and QEMU. It links nothing of the library's: the
library hands it a runtime instead. Each module's doc says what it holds; this file is the
overview.

## The runtime and the locks

- **`runtime`**: the threads and the clock the video code runs on, a `Runtime` of four calls
  (a thread's start, the monotonic clock's time, one timed wait, one sleep). The library's is its
  platform's (reims-vgpu's `video/runtime.rs`, `PlatformRuntime`): a thread is a worker of the
  platform's, named as the video code asks and marked as the library's, so that a panic on it ends
  the process at once, and every bound is kept on the platform's monotonic clock, which a test
  makes virtual. `StdRuntime` is std's threads and clock, for the examples; the hardware
  tests of both arms run on it with an exit gate of their own (`vaapi::gated`), as the host's
  runtime has one. A `Bell` is the one place the video code waits on a condition variable with a
  deadline. A poll's pause (`poll_until`, below) is the runtime's sleep (`sleep_until`), on the
  library's runtime the platform clock's, not a timed wait: on Windows `parking_lot`'s timed wait
  rounds its timeout up to whole milliseconds, and a poll's first 50 ms pause 100 µs at a time.
- **`sync`**: the locks, `parking_lot`'s, the types `reims_vgpu_vulkan::core::sync` re-exports.

## A guest surface's memory

- **`surfaces`**: a guest surface's layout (`SurfaceLayout`, `PlaneLayout`); **`fourcc`** the
  four-character codes that name its pixel format.
- **`device_memory`**: a surface's memory as a device reaches it, for an arm whose GPU writes
  a decoded picture into the guest's pages itself.
  - `DeviceMemory` gives the pages as a dma-buf of byte ranges (`dma_buf_of`), for a GPU that
    imports one (VA-API), or as one contiguous view in the host's address space, for the CPU
    (`host_view`) or for a GPU that registers host memory (`pinnable_view`, for CUDA's
    `cuMemHostRegister`). Each is the same pages the guest reads. The reims-graphics device's
    planes answer it over the library's own view of the guest's RAM (reims-vgpu's `PlanePages`,
    in `graphics/decode/video.rs`).
  - `MemoryIdentity` names one mapping of the pages: the same for every hold on it, and never
    the same for another mapping, so that an import kept by it is never used for pages mapped
    since. `MemoryLife` goes with the mapping, and tells what kept something by its identity.
  - `DeviceImports` keeps an arm's imports by identity and a variant of the arm's own, made
    once for each and dropped on a thread of the runtime's as soon as the mapping goes.
  - `GuestTarget` is a surface's layout checked against its memory, so that a device told to
    write its planes writes nowhere else.

## Bounded waits

**`device_wait`**: no driver's blocking wait has a bound of its own (NVDEC's map, NVENC's lock,
CUDA's synchronous copy, VA-API's sync), so each backend asks the driver's own non-blocking
question until the work is done or `DEVICE_WAIT` (5 s) has passed (`poll_until`). Past it, the
work fails as the backend's malfunction, and the decoder or encoder fails each later call at
once. What the device may still write is kept until it is done: the backend's memory and
handle, an import of a guest buffer the device writes itself among them, go to `Lingering`,
whose thread asks each kept work's question every `LINGER_POLL` (100 ms) and drops it the round
after the device is done, or later: a landing that failed puts the drops off until it has cleared
its planes and told the guest (`Lingering::put_off`), as they can hold up the driver's calls on
other threads. Work a device never finishes is kept until the process ends, since freeing it
would hand memory the device may still write back to the allocator or to the guest. A caller
whose landing waits for the work it kept (`KeptMark`, `Lingering::holds_since`) waits only for
work that may write memory it was lent (`Unfinished::writes_lent`, `true` unless the work's doc
says why not): work that writes the backend's own memory alone is kept and not waited for, at
most `UNHELD_MOST` (2) at once, each a leak until its device is done; one past them is waited
for as any ([bugs.md](bugs.md), D38).

## What a backend answers

**`backend`**: the pixel formats a backend writes (`PixelFormat`), whether its device wrote a
picture into a guest surface itself (`DeviceWrite`, `Declined` with why where it took the CPU's
copy instead), and why it could not do what it was asked (`BackendError`: unsupported, bad
data, a skipped leading picture, or the backend's malfunction).
