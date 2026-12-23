# The API

This is the library's API, as a host uses it:
- the C API (`crates/reims-vgpu-c`), whose header cbindgen generates from the crate;
- the Rust API it wraps (`crates/reims-vgpu`).

Its objects are three devices:
- the reims-graphics device (PCI 1234:5247), the GPU our guest drivers (`guest/`) drive. QEMU's
  `reims-graphics-pci` (`vendor/qemu/hw/display/reims-graphics-pci.c`) is its host, in C
  ([qemu.md](qemu.md), "The reims-graphics device"). The device's wire protocol, what the guest
  sees, is [graphics-kext/design.md](graphics-kext/design.md);
- the Wi-Fi chip model (`rvg_wireless_device_*`), a PCIe Wi-Fi chip for the guest's own Wi-Fi
  driver, which binds it but does not yet start it, with the chip's firmware side answered by the
  library (`crates/reims-vgpu-wireless`). QEMU's `reims-wlan-pci`
  (`vendor/qemu/hw/net/reims-wlan-pci.c`) is its host;
- the Bluetooth controller model (`rvg_bluetooth_device_*`), a controller behind a serial port
  that the guest's own Bluetooth stack drives over H4, with the controller's answers given by the
  library (`crates/reims-vgpu-wireless`'s `bluetooth` module). Where the host gives
  `bytes_waiting` and the Bluetooth sharing arbiter runs (`crates/reims-vgpu-bt-arbiter`), the
  model links to it, and the guest's LE reaches the host's own adapter through it. QEMU's
  `reims-bt-uart` (`vendor/qemu/hw/char/reims-bt-uart.c`), the serial port and its ACPI nodes,
  is its host.

The header, `crates/reims-vgpu-c/include/reims_vgpu.h`, is the reference. Sections 1 and 5 state
the rules, and the header repeats each rule where it applies. The C API has no Objective-C types,
dispatch queues or blocks, and takes no Metal object from the host. Callbacks arrive on the
library's threads, and a window's on the window's thread: the process's main thread on macOS, the
library's `reims-vgpu.ui` on Linux and Windows.

## 1. Principles

### The layers

| layer | crate | what it is |
|---|---|---|
| core | `reims-vgpu-vulkan`'s `core` | the platform traits, the runtime (threads, queues, holds), raises and deaths, the display's present pipeline, guest memory and the fake platform the tests run on |
| platform | `reims-vgpu-vulkan` | core's `Platform`: `RtPlatform`, over metal2vulkan-runtime, on the host's Vulkan driver on Linux and Windows, and on macOS on Mesa's KosmicKrisp |
| window | `reims-vgpu-window` | a display's own window (AppKit's or SDL3's on macOS, SDL3's on Linux and Windows), its input and the host's screens; it knows nothing of devices |
| device | `reims-vgpu-graphics` | the wire: the records, rings and registers the guest and the host share, and the C header the guest's kexts and the option ROM compile |
| Wi-Fi device | `reims-vgpu-wireless` | the Wi-Fi chip model: its registers, its RAM, the rings it shares with the guest's driver and its firmware side's answers; it has no threads and no Rust API layer, and the C API wraps it directly |
| Bluetooth device | `reims-vgpu-wireless`'s `bluetooth` | the Bluetooth controller model: the H4 line's framing and the controller's answers to the commands on it, and its link to the Bluetooth sharing arbiter, whose thread is its one thread and calls its one callback, `bytes_waiting`; it has no Rust API layer, and the C API wraps it directly |
| Rust API | `reims-vgpu` | the graphics device over the platform: its rings, decoder, display and window, and owned Rust types for its config and callbacks |
| C API | `reims-vgpu-c` | a thin FFI layer over the Rust API; cbindgen writes `include/reims_vgpu.h` from it |

The C layer converts and forwards; it decides nothing. Every callback it builds calls the host's
function synchronously, on the thread its caller calls it on: the device's threads for the
device's callbacks, and the window crate's thread for a window's. So the order and the threads of
every call to the host are the device's, and a window's are the window's.

### Objects

| object | made by | released by | its end |
|---|---|---|---|
| `RvgGraphicsDevice` | `rvg_graphics_device_create` | `rvg_graphics_device_release` | its windows close and its threads end at its release, waited for by nothing but the release of the process's last device ("The process's exit"); its region stays mapped until both threads and the window's GPU work have let it go |
| `RvgDisplayFrame` | `rvg_graphics_device_display_frame_at` | `rvg_display_frame_release` | its pixels' memory goes to the display's next frame, or is freed where the device is gone. It may outlive its device, but it holds the GPU device, so the host releases it before the release of the process's last graphics device, which waits for it as for that device's objects |
| `RvgWirelessDevice` | `rvg_wireless_device_create` | `rvg_wireless_device_release` | it has no threads: the release ends it, and its table's `destroy` runs on the releasing thread before the release returns |
| `RvgBluetoothDevice` | `rvg_bluetooth_device_create` | `rvg_bluetooth_device_release` | the release lets its link to the arbiter go and waits for the link's thread, which ends at once, then runs its table's `destroy` on the releasing thread before it returns |

- **One reference.** The host owns exactly one reference to a device; there is no retain.
- **NULL.** A release of NULL does nothing. Elsewhere a NULL handle is `RVG_ERR_INVALID_ARGUMENT`
  where the function returns an `RvgStatus`, and ends the process where it does not.
- **A refusal's reason.** `rvg_graphics_device_quiesce` and the three `rvg_graphics_device_snapshot_*`
  calls that answer a status take a `why` of `why_length` bytes, which a refusal fills with its
  reason in words, for the host to show its user, and any other answer with the empty string: UTF-8
  with its NUL, cut to the room and to `RVG_WHY_LENGTH`, 1024 bytes. It is for people, not to be
  parsed: its words change between builds. It names nothing the guest does (no app, file or label),
  only counts, kinds, numbers and addresses. NULL takes none.
- **Configs are borrowed** for the call, and everything they point to: the library copies what it
  keeps. There are no descriptor objects and no setters.

### Configs and `struct_size`

Every struct the host fills in, and every struct the library hands out, starts with
`uint32_t struct_size` (`crates/reims-vgpu-c/src/sized.rs`).

- **A struct the host writes:**
  - `struct_size` below the struct's size is `RVG_ERR_INVALID_ARGUMENT`;
  - a `struct_size` above the library's is accepted when every byte past the library's size is
    zero, and is `RVG_ERR_UNSUPPORTED` otherwise. A host built against a newer header then works
    with an older library as long as it leaves the new fields at zero.
  - `RvgWindowCallbacks` is at its first version. `RvgWindowConfig` is at its second: it added
    `ratio_width` and `ratio_height`, the shape the window keeps, in the first version's padding
    after `mode_height`, so its size is unchanged, and a host built before them, which zeroes the
    struct, has windows that resize freely. A ratio whose step is more than
    `RVG_WINDOW_RATIO_STEP_MAX` (256) pixels either way is `RVG_ERR_INVALID_ARGUMENT` at
    `rvg_graphics_device_create`.
    `RvgGraphicsDeviceConfig` is at its tenth: the second added `guest_arch`, and a host built
    before it, whose `struct_size` ends before that field, serves an x86-64 guest; the third added
    `doorbell_pages`, and a host built before it maps no doorbell pages; the fourth added
    `display_count` and `display_windows`, and a host built before it makes a device of one
    display; the fifth added `pool_physical_address` and `pool_physical_length`, and a host built
    before it has no pool; the sixth added `pool_host_memory`, and a host built before it has a
    pool of the GPU's own memory; the seventh added `headless_mode_width` and
    `headless_mode_height`, and a device without a window from a host built before it offers
    1920 x 1080; the eighth added `headless_modes`, and a device without a window from a host
    built before it offers every display the same mode; the ninth added `connected_displays`,
    and a host built before it makes a device whose displays are plugged in throughout; the tenth
    added `loads_snapshot`, in the ninth's padding after `connected_displays`, so its size is
    unchanged, and a host built before it, which zeroes the struct, makes a device that loads no
    snapshot with GPU memory in it. `RvgGraphicsCallbacks` is at its sixth: the second added
    `route_doorbell`, and a host built before it routes no doorbell; the third added
    `route_doorbell_page`, and a host built before it routes none on a doorbell page; the fourth
    added `cursor_glyph_at`, `cursor_show_at` and `cursor_move_at`, and a host built before it is
    told the cursor of display 0 alone; the fifth added `pool_add` and `pool_remove`; the sixth
    added `scanout_written`, and a host built before it is asked nothing, so its display's window
    draws the scanout again at each refresh, at most 60 times a second. A struct that
    grows keeps its first version's size as the least it accepts, and reads the later fields of a
    host built before them as zero.
- **A struct the library writes** (`RvgCursorGlyph`, `RvgWindowScroll`): the host reads a field
  only if `struct_size` covers it.
- **Zero is every field's default**, and a NULL table is a table with every callback absent.
- **Plain data needs no size**: `RvgMemoryMap`, `RvgMemoryRange`, `RvgMemoryRangeFile` and
  `RvgDisplayCoord` are fixed. `RvgMemoryRangeFile.flags`, 0 today, has room for more.

### Status codes

Functions that can fail return `RvgStatus` (a `uint32_t`); `rvg_status_message` gives a static
description, and "unknown status" for a value the library does not define. A host treats an
unknown status as a failure.

| value | name | when |
|---|---|---|
| 0 | `RVG_OK` | |
| 1 | `RVG_ERR_INVALID_ARGUMENT` | a NULL handle, config or out-pointer where one is needed; a `struct_size` too small; a memory map whose ranges are NULL but counted, overlap, or run past the address space; a refused memory file; a `guest_arch` that is none of `RVG_GUEST_ARCH_*`; a `doorbell_pages` other than 0 or 1; a `display_count` past `RVG_GRAPHICS_DISPLAYS_MAX`, or `display_windows` not given exactly where `window` is (one for each display from 1), or holding NULL; a pool range not in whole 2 MiB, past the address space, overlapping the memory map, or given without `pool_add` and `pool_remove`; a `pool_host_memory` other than 0 or 1, or 1 with a pool on a platform that makes no pool blocks of host memory (macOS, Windows); a doorbell that is not open, or a second one; `read_display`'s destination missing or too short; `read_display_at`'s display at or past the device's count; a pool call on a device without a pool, an address the device asked no add at or a second `pool_added` of one piece; a `loads_snapshot` other than 0 or 1; a `connected_displays` without bit 0, with a bit at or past the count, on a device of one display or an arm64 guest's; a window config whose ratio steps by more than `RVG_WINDOW_RATIO_STEP_MAX` pixels either way; `set_display_connected` on a device without a connected state, of a display at or past the count, of display 0 out, with a `connected` other than 0 or 1, or plugging a display in while the guest has not taken `DISPLAY_CONNECT`; a NULL `write` or `read` of a snapshot's save or load, bytes that are no snapshot this library reads, or a snapshot of another GPU, driver or build or of a VM made otherwise |
| 2 | `RVG_ERR_UNSUPPORTED` | a larger `struct_size` with non-zero bytes the library does not know |
| 3 | `RVG_ERR_METAL` | the platform refused the display's texture, its draw or its copy (`rvg_graphics_device_read_display`, `rvg_graphics_device_read_display_at`, `rvg_graphics_device_display_frame_at`) |
| 4 | `RVG_ERR_GPU` | the call's GPU work ended with an error, a save's read or a load's write of the GPU's memory among it |
| 5 | `RVG_ERR_HOST_RESOURCES` | the host refused the device's region (its memory), a pipe or a thread, or has no GPU device the library can use: none, or one its Vulkan driver refused; or, with `pool_host_memory` 1 and a pool, the GPU refused host memory as a dma-buf (NVIDIA's driver, or a Linux host without udmabuf); or the device cannot be stopped for a save now, the guest holds what no load could make again, `write` took no more, or a load's memory is not given again at its addresses (`rvg_graphics_device_quiesce`, `rvg_graphics_device_snapshot_check`, `rvg_graphics_device_snapshot_save`, `rvg_graphics_device_snapshot_load`, each with its reason in `why`) |

`rvg_graphics_device_create` reads, in order, the config, its callbacks, its window config and the
window's callbacks, each display window's config and callbacks from display 1 on (where the
window is given and the count is one the device takes), then the memory map and the files behind
its ranges. The struct checks
(`INVALID_ARGUMENT`, `UNSUPPORTED`) come first and touch nothing. The files are refused when given
without a map, then, range by range from the first, for an `fd` below -1, for `flags` other than 0,
and, for an `fd` of 0 or more, for a file `fstat` cannot read, a file holding fewer than `offset`
plus the range's length bytes, and an `offset` that is not a multiple of the host's page size. Each
refusal logs a line saying which, and no file is duplicated until every entry has passed.

The memory map's host memory stays mapped, and is not unmapped, mapped anew or discarded, until
the process exits, past the device's release: the host GPU's runtime frees the device's imports of
the guest's pages (an app's no-copy memory, the heaps over its pages) on a thread of its own once
no GPU work uses them, which can be after the release returns, and Vulkan leaves undefined an
import whose memory is unmapped under it. QEMU keeps the guest's RAM mapped until it exits (the
machine holds its memory backend), and the VMs reims-ctl makes neither discard nor replace the
guest's RAM while they run: they have no balloon, free page reporting, virtio-mem or memory
hot-unplug, and their RAM is a shared mapping, which KSM does not merge.

### Thread safety

- Every function may be called from any thread, on the same handle from several threads at once,
  the vCPU's included. A handle must not be used during or after its release.
- **Calling back.** `rvg_graphics_device_mmio_write_taking` and `rvg_graphics_device_doorbell_write`
  call `raise_interrupt` on the calling thread, for a doorbell they answer there, and
  `rvg_graphics_device_mmio_write_taking` and `rvg_graphics_device_reset` call `route_doorbell`
  and `route_doorbell_page` there to drop the routes a reset ends, and
  `rvg_graphics_device_mmio_write_taking` calls `route_doorbell_page` there to drop the routes
  on a doorbell page of its old context's queues, where a `DOORBELL_PAGE_BIND` write binds it to
  another context (section 5). `rvg_graphics_device_quiesce` and
  `rvg_graphics_device_snapshot_save` may call `raise_interrupt` on the calling thread, for an
  answer they post as they take what the guest has published, and
  `rvg_graphics_device_snapshot_load` calls `pool_add` there for each pool piece it takes again,
  and `route_doorbell` and `route_doorbell_page` for each command queue it makes again
  (section 4). A refused create runs its
  tables' destroys, and the release runs the window table's and, where it drops the last of its
  closures, the device table's ("Callback tables and their destroys"); no other function calls
  back.
- **Waiting.** No function waits for the display thread or the main thread, and none but the release
  of the process's last graphics device, `rvg_quiesce_for_exit`, a reset (below),
  `rvg_graphics_device_quiesce` and `rvg_graphics_device_snapshot_save` waits for the
  device's threads: the release waits for them at most 5 s, the quiesce at most its bound ("The
  process's exit"), a reset for its queue walks within 30 s, and the device's quiesce and save
  for the guest's work under way to end, at most 5 s, then refused (section 4). A STATUS write of 0
  and `rvg_graphics_device_reset` wait for the command the device's control thread is taking, and for a
  take of a queue's ring or a post onto one under way, none of which waits for anything of the
  host's. Then they wait, within 30 s, for each walk of a queue's command buffer begun before them
  to end, its work committed, on the device's threads, which call back nothing but
  `raise_interrupt`; and until every command buffer committed to the host's GPU before them has
  completed and run its completed handlers, on the platform's threads, so none of the guest's work
  from before the reset writes the guest's memory after it, as a GPU's reset stops its DMA: while
  that work completes, each command buffer within 30 s of the one before (or of that wait's start),
  and 10 min at most in all, a pipeline compile's helper's time cap. They wait within 30 s for the
  decoder's locks those waits take, which the library may hold around a `raise_interrupt`: so no
  `raise_interrupt` may wait for a lock the host holds around them (section 5, "The locks around
  `raise_interrupt`"). Waiting 2 s on for the GPU, they say so on stderr ("The reset's lines"). A
  walk still running after 30 s, a GPU that completes none of that work for 30 s or runs it past
  10 min, or one of those locks still held after 30 s, is one no driver recovered, and the process
  ends ("Deaths"). Called inside `raise_interrupt`, they wait for none of that work, which may then
  write the guest's memory after they return, the one case without that wait: the raise's thread may
  hold those locks, and the work it raises for began before the reset and ends only once they
  return. QEMU's `raise_interrupt` does neither. `rvg_graphics_device_read_display`,
  `_read_display_at` and `_display_frame_at` wait for their own draw on the GPU, on a queue of its
  own, and one of them runs at a time for each display.

### What may be called inside a callback

| inside | may call |
|---|---|
| `raise_interrupt` | `rvg_status_message` and the `rvg_graphics_device_*` functions, except the release of its own device |
| `route_doorbell`, `route_doorbell_page` | nothing |
| `cursor_glyph`, `cursor_show`, `cursor_move` and their `_at` forms | every function: the library never waits for the display thread |
| a window callback (`pointer`, `wheel`, `key`, `close`, `scroll`) | every function; it must not block (section 5) |
| a `destroy` | nothing |

### Deaths

The process ends at the operation, with a line on stderr (`reims-vgpu: fatal: <what died>`) and
then `abort()`, for:
- a NULL handle to a function that returns no status;
- anything a host callback throws (`ffi::host_call` runs each call inside a catch);
- a panic under an export: the library's panic hook ends the process before anything unwinds;
- a guest command the platform cannot carry out as Metal does, where Metal ends the process: a
  raise of Metal's that nothing catches, the platform's own raises where Metal's call raises
  among them, or a raw value the platform has no form for (the Vulkan crate's `answer`,
  [accuracy-ledger.md](accuracy-ledger.md)). What the platform has not built, or what rt refuses,
  is answered as Metal's call answers where it fails, and counted, never a death;
- a reset (a STATUS write of 0 or `rvg_graphics_device_reset`) whose GPU work committed before it
  completes none of its command buffers for 30 s, or runs past 10 min in all, whose queue walks
  begun before it have not ended within 30 s, or that has not taken the decoder's locks its waits
  take within 30 s: a GPU no driver recovered, since the drivers end hung work well within that as
  a lost device, whose command buffers the platform then completes, failed ("Thread safety",
  "Waiting"). One command buffer that runs longer than 30 s on a driver that never ends it is a
  stuck GPU to the reset ([known-issues.md](known-issues.md)).

Every export is `extern "C"`: nothing unwinds out of one into the host
(`crates/reims-vgpu-c/src/ffi.rs`).

### The process's exit

A device's create registers an exit handler of the library's, once the GPU's driver is loaded,
and the library registers it again as its work goes on (`reims_vgpu_vulkan::exit_gate`). As the
process exits (`exit`, or the end of `main`), the handler waits for the library's work in progress
on other threads than the exiting one, at most 2 s, or 60 s while a pipeline compile is among it,
and then the exit goes on. Work that would begin once it ran, on the library's threads or in a
call of the host's on another thread, parks that thread for good instead, so no work of the
library's runs beside the GPU driver's destructors. A call on the exiting thread, from a later exit
handler, runs as before. The host does nothing for it: QEMU's quit waits for it.

The library keeps the GPU device it opens for the process, with what it makes of it for itself,
while any graphics device lives, and a device created after another was released runs on the same
one. The release of the process's last graphics device lets go of it
(`RtPlatform::let_go_of_device`): it waits, at most 5 s, for that device's threads, its objects and
their GPU work to let go of the GPU device, so that nothing beyond the platform holds it; then runs
rt's `Device::quiesce`, with what is left of the 5 s, drops its last handle, which tears it down on
the releasing thread before the release returns, and waits for rt's gauges of it to read zero. A
device whose quiesce answered false is kept to the exit, since its drop would wait with no deadline.
So no GPU device is live as the process exits: on NVIDIA's proprietary driver an exit with one live
can end with `SIGSEGV` inside the driver's own exit handler, which tears its SPIR-V compiler down
while a worker thread of the driver's still runs in it (on an RTX 3090, 6 of 80 exits right after
the device's check of textures over host pages, none with the device let go of first). A device
callback still running holds that wait up: one that waits for a lock the host holds around the
release, for the whole 5 s. Past them the library keeps its GPU device for the process, as it does
while a device lives, and logs a warning saying what still held it. A device created after the
let-go runs on a new GPU device, whose numbering starts again. QEMU releases its device as it quits,
once the VM stopped for good (its `vm_shutdown`), with the BQL let go for the release alone; a VM
whose shutdown action pauses it keeps its device to the exit, and so does a quit while a read of its
display (`rvg_graphics_device_display_frame_at`) still waits for its draw on the GPU 5 s into the
teardown.

A host quiesces the library as its last call before it exits: `rvg_quiesce_for_exit`, on the thread
that then exits. It takes no handle, since the GPU devices are the process's. Its answer is whether
the host may then call `exit`. It closes the exit gate ahead of the exit, as the handler would, so
that each thread of the library's parks for good at its next step, and waits for the steps in
progress on other threads. Then, where a GPU device is still live (a device kept to the exit, or one
a let-go could not tear down), the runtime's `Device::quiesce` stops its threads: what is ready is
submitted and the rest ends unrun, the GPU completes what was submitted, and the runtime's threads
end. Every wait ends within the call's bound, and nothing is freed. It answers true where the steps
ended in time and the library holds no GPU device the exit could meet: none was opened in the
process, or the release of the last graphics device let go of it. It answers false otherwise,
quiesced or not, and where a step outlasted the wait, since metal2vulkan-runtime supports an `exit`
with a device live on no device (its README, "Quiesce and exit"): on an RTX 3090 (620.70.06), 3 of 9
power-offs that called `exit` after the quiesce stopped everything in time ended with `SIGSEGV` in a
thread of the driver's own while its exit handler waited on a lock. On false the library writes its
degradation counts then, as the exit gate's handler would, and the host runs its own exit work and
ends with `_exit`, running no exit handler, the runtime's and the driver's included. A second call
on the same thread answers at once, with the first answer; after it, a call on any other thread
parks that thread for good, and rt refuses GPU work asked for on this one (`rt-refused-quiesced` in
the degradation counts). After a true answer the exit gate's handler still runs at the exit, and
writes the counts.

QEMU calls it, with a bound of 5 s, at the end of its cleanup (`qemu_cleanup`, through a notifier of
its own run there, `qemu_add_cleanup_notifier`), on every quit that reaches it: a device released at
the VM's stop, and a device kept by a read of a display. The notifier first releases each device
whose VM was not running at the quit (a VM paused or stopped before it, a shutdown action that
pauses), so that its quiesce answers true too. That runs before `exit` itself, so before every exit
handler. It lets the BQL go
around the call, as around the release. On a false answer it runs what `exit` would run of QEMU's
own: its exit notifiers (usb-host's return of host devices to their drivers, a tap's down script,
the pidfile's removal), the terminal's restore where a chardev took stdio, and the flush of the C
library's streams; then it ends with `_exit` and the cleanup's status. It does not run the simple
trace backend's flush, record and replay's finish or the plugins' exit callbacks, which QEMU as
reims-ctl runs it does not use. An `exit` that skips the cleanup (a refused realize of a later
device, a failed incoming migration) reaches a handler registered as the device is made, after the
driver loaded. No release let go of the GPU device then, and the runtime supports no quiesce inside
an exit handler, so the handler calls none: it runs the same exit work and ends with
`_exit(EXIT_FAILURE)`, and the library writes no degradation counts. After the cleanup's true
answer it does nothing. QEMU's trace event `reims_graphics_end` names each end through `_exit`.

### The time on each line

Every line the library writes on stderr starts with its time and a space: the host's wall clock
in UTC, to the microsecond, `2026-12-14T20:32:06.123456Z ` (the Vulkan crate's `core::logging`,
`write_stderr`). QEMU's `-msg timestamp=on`, which reims-ctl's starts pass, puts the same form
before QEMU's own lines (GLib's, which leaves out the fraction at a whole second), so the two
interleave in one log and set beside the host's own records of the same moments, such as the
display driver resets of a Windows host that `reims-ctl report` collects. The lines this section
names are shown without their time. A hook that takes the library's log lines in place of stderr
(core's `logging::set_hook`) gets a line's level, target and message, with no time. The time is a
diagnostic, and always on.

### The degradation counts

The library writes its counts on stderr, one line of every degradation it counted since the process
began and one of every measure of its work after it ([conventions.md](conventions.md), "Each
degradation is logged once per boot, then counted"), at each reset of a device and at the process's exit, again as they change (on a thread of
its own, which the process's first device starts, which lives as long as the process, and which
looks once a minute: lines that hold a new kind are written at the next look, ones whose counts alone
grew ten minutes after the last; so the log of a host killed or crashed has every kind counted up to
a minute before, with a count at most ten minutes old), and when the host asks:
`rvg_write_counts`, on any thread, writes them before it returns, where they changed since the
library last wrote them. It takes no handle, since the counts are the process's, and waits for no
thread of the library's. QEMU calls it, under the BQL, when its device's `x-write-counts` property
is set to true over QMP, which `reims-ctl report` does on a running VM before it zips QEMU's log, so
the zip has the counts as of the report. Each call also writes the library's build line,
`reims-vgpu: build <commit> on metal2vulkan <commit>`, and, where the call before it was 2 to 60 s
earlier, the pacing line of the span between them ([conventions.md](conventions.md), "The pacing
line"), for which it reads each of the process's threads' CPU time; `reims-ctl report` calls it
twice, 10 s apart.

### The GPU's line

Where the host's user's selection variables (`MESA_VK_DEVICE_SELECT` and its kin, which reims-ctl
sets for a VM whose GPU is picked) name a GPU and none names one the library can use, the library
opens the one it would with none of them set and warns, once as it chooses:
`not the GPU asked for: <vendor:device or pci-address> was not found, so the VM runs on <name>`
(`reims-vgpu-vulkan`'s `device_choice`). reims-ctl's start, `show` and the interface's details read
it in QEMU's log and say which GPU the VM is on.

### The window's lines

Each display's window writes one line on stderr, in one write, once it is known whether it shows,
and another where it stops after that (`reims-vgpu-window`'s `told`):
- `reims-vgpu: window shown: display <n>` at its first frame presented. On Wayland a window is
  mapped only once a frame is presented to it, so a window without this line never appeared;
- `reims-vgpu: no window: display <n>'s window stays empty: <why>` where it draws no more before
  a frame: its swapchain was not made, or ended again and again, or the GPU's device was lost;
- `reims-vgpu: window stopped: display <n>: <why>; it keeps its last frame, and the VM runs on`
  where it draws no more after its first frame: the GPU's device was lost, or its swapchain ended
  again and again;
- `reims-vgpu: no window: display <n>'s window has not opened yet: it opens once a screen is on;
  if a screen is on and it does not, this GPU may not show a window on this desktop` where SDL's
  opening of the window has not returned 10 s after it began: SDL waits for the window system to
  show the window with no bound of its own (KWin shows no X window while every screen is off), and
  the library's UI thread with it, so the window's later work, and every other display's, waits
  too, until it opens. At the process's exit the quiesce waits its 5 s for that opening, then the
  exit goes on;
- `reims-vgpu: no window: display <n>'s window could not open: SDL could not make it: <SDL's
  error>` where SDL refused to make the window: its opening returns at once, and no line follows
  that it has not opened.

And on Linux, where the GPU presents to none of the session's window systems (the Wayland
compositor, and the X server where it does not present to the compositor; each asked once, before
the first window opens, of a window made for the question and never shown, as the swapchain asks
of a window's surface), no window opens, and the process writes
`reims-vgpu: no window: this GPU cannot show a window on this desktop: ...` once
(`reims-vgpu-window`'s `winsys`). Where the session has neither a Wayland compositor nor an X
server, no window opens either, and the process writes
`reims-vgpu: no window: there is no desktop here to show a window on: ...` once: SDL's own pick
there, its KMS/DRM driver, would open a window that stays empty. On Linux and Windows, where SDL's own
start of its video fails, no window opens, and the process writes
`reims-vgpu: no window: SDL's video did not start, so no window opens: <SDL's error>` once; no
window's line follows that it has not opened. On Linux, where the Wayland compositor ends under the
windows, the VM runs on without them, and the process writes `reims-vgpu: no window: the desktop
this VM's window was on has ended; ...` once. Where the GPU does not present to the compositor's
window, each no-window line ends with `; the desktop is drawn on DRM node <major>:<minor>`, the GPU
the compositor composites on as its dma-buf feedback names it, which can show a window there. Where
the GPU presents to the compositor, SDL picks the window system as it does on its own (Wayland, or
XWayland where the compositor has no fifo-v1); where it does not, the windows open through X11.
These lines are written whatever `REIMS_VGPU_LOG` says. reims-ctl's start reads them from QEMU's
log, and says a VM's window is open only after the first; while the VM runs on, its `show` and its
pane say where the window stopped or its desktop ended, and what brings the picture back.

### The guest drivers' lines

The library writes a line on stderr, in one write and whatever `REIMS_VGPU_LOG` says, where the
guest's graphics drivers are of another build than the host, so the desktop runs without Metal
(`crates/reims-vgpu/src/graphics/guest_drivers.rs`; how the device tells is
[graphics-kext/design.md](graphics-kext/design.md), "The guest's bundle, told to the host"):
- `reims-vgpu: guest drivers left: <why>` where the guest's graphics driver read the device's wire
  version and left the device: the guest's kexts are of another build. Once a reset of the
  device, 60 s after the read.
- `reims-vgpu: guest bundle not used: <why>` where the guest's accelerator, of the host's build,
  found a Metal bundle of another build, or none, as WindowServer opened the display, with what
  RgfxGate's install pass did (its failed write's errno by name). Once a boot; none in the
  installer or Recovery, which draw without Metal on every host.
- `reims-vgpu: guest bundle used: <why>` where a later boot of the same run found the host's
  bundle after a `guest bundle not used` line: the guest's restart let RgfxGate replace it.

A guest whose kexts and bundle are the host's build gets none of them. reims-ctl reads them from
QEMU's log, and says what to do in its start's output, its `show` and its pane.

### The reset's lines

A reset (a STATUS write of 0 or `rvg_graphics_device_reset`) that still waits 2 s on for the GPU
work committed before it ("Waiting", section 1) writes a line on stderr, in one write and whatever
`REIMS_VGPU_LOG` says, and another once it has waited that work out:
- `reims-vgpu: reset waiting: for the GPU work committed before it, <n> command buffers, 2 s on`;
- `reims-vgpu: reset waited: <s> s for the GPU work committed before it`.

QEMU holds the BQL around the reset, so the guest is held meanwhile. reims-ctl's interface reads
the lines from QEMU's log, and says while a VM's reset waits for the GPU. A reset that ends the
process writes its fatal line in place of the second (section 1, "Deaths").

### The stop request

`rvg_graphics_device_request_stop` asks the guest to shut down, where its driver took the wire's
`STOP_REQUEST` since the device's last reset: it answers 1, and the device posts the request to
the guest once, at display 0's next refresh after the driver's start; otherwise it answers 0 and
posts nothing (the option ROM, a kext built before the bit, the arm64e kext). The x86-64 kext
then has a launchd job of the guest's run macOS's own `/sbin/shutdown -h now`
(docs/graphics-kext/design.md, "The stop request"). A reset before the post drops the request,
so none reaches the guest's next boot. QEMU calls it for its device's `x-stop-request` property,
a write-only boolean whose set to true fails where the call answers 0; `reims-ctl stop` sets it
beside the power button, a third of its timeout in.

### The guest's clock after a sleep

`rvg_graphics_device_resumed` tells the guest that time passed which its clock may not have
counted: the host slept, or the VM was stopped and runs again. Where the guest's driver took the
wire's `RESUMED` and has started, which the x86-64 kext does, the guest's kernel then sets its wall
clock forward to the machine's (docs/graphics-kext/design.md, "The resume"); elsewhere nothing
happens. A guest whose clock is right keeps it. QEMU calls it at the host's wake and at each run
after a stop, and not for a load, which tells the guest itself.

### The guest's Shared pool

A host names the guest physical addresses it can give the guest's Shared pool
(`pool_physical_address`, `pool_physical_length`), 2 MiB-aligned and with no RAM under them, 0 and 0
for none. The device takes from their start as many as the memory heaps of its GPU device hold,
every heap summed, at most the guest's RAM that `memory_map` holds (the heaps alone without one),
rounded up to 2 MiB: each block is host-visible memory, the host's RAM on every GPU, which a driver
may hand out past what the host can spare (on an RTX 2080, 23.7 GiB to an 8 GiB guest with no
refusal, until the host's OOM killer ended the VM), so past the guest's RAM a take of the pool is
refused, where a Mac would page (docs/accuracy-ledger.md, "The guest's host-memory bound"). Its Shared blocks come from
the heap of the first memory
type with `HOST_VISIBLE` and `HOST_CACHED` that a buffer of the device's usage can use, the first
with `HOST_COHERENT` too where there is one, but a heap's size is how the driver accounts for
memory, not the most it allocates: on an AMD
APU, RADV splits the memory the GPU can use into that type's heap, a third of it (5.52 of 16.57 GiB
on a 780M, measured 11-18 with `vulkaninfo`), and a device-local heap over the same memory, and the
runtime takes Shared blocks until the driver refuses one. The bound is the heaps' sizes, not
`VK_EXT_memory_budget`'s budgets: the range is address space the guest keeps for the VM's life, a
budget moves with what other processes hold, and RAM is bounded at each block's take. Where the
heaps hold more than the addresses given, the range stops at their end and the device logs a warning
once; where the GPU answers no heap, the guest has no pool. The device logs the range it took, the
addresses it was given, the heaps' total and the guest's RAM once, at its creation; a device with
no pool, whether
it was given no addresses, its GPU answers no heap or a Windows host has an arm64 guest, logs one
warning there instead, which says why (`pool: the guest has no Shared pool: ...`).
`rvg_graphics_device_pool_range` answers the range it took, 0 and 0 for none, and the host reserves
that before the guest's firmware runs. `pool_host_memory` is a fact of the host's, which the host
finds by asking its hypervisor and sets from nothing else (no option or setting of the VM's): 1
where the hypervisor takes no cacheable mapping of the GPU's own memory as guest memory. Each of the
device's pool blocks is then ordinary memory of the library's own, on Linux a memfd it maps shared,
which the GPU imports as a dma-buf, and which `pool_add` hands the host to map as it maps the
guest's RAM. Linux's KVM on arm64 is such a hypervisor where the VM does not answer
`KVM_CAP_ARM_CACHEABLE_PFNMAP_SUPPORTED`: it takes a cacheable `VM_PFNMAP` mapping, as a GPU
driver's mapping of its own memory is, as a memory slot only where the CPU has stage-2 forced
write-back and `CACHE_DIC`, and refuses it elsewhere (an M1 Pro under Fedora Asahi Remix 45,
measured 2026-11-24 by the contributor who built this form), and QEMU sets 1 there alone; HVF, TCG,
WHPX and KVM on x86-64 never do. The device's start imports one such block and gives it back: where
the GPU refuses host memory as a dma-buf (NVIDIA's driver, by the runtime's rule for dma-bufs, or a
Linux host without udmabuf), the create refuses with `RVG_ERR_HOST_RESOURCES` and one warning
(`pool: the host's hypervisor maps no cached GPU memory into the guest, and the GPU refused host
memory in its place (...)`), and never maps the GPU's own memory, which the hypervisor would
refuse; on macOS and Windows, which make no such blocks, it refuses the 1 with
`RVG_ERR_INVALID_ARGUMENT`. The start line names the form the pool's blocks took (`...; its blocks
are the GPU's own memory`, or `host memory the GPU imports as dma-bufs, ...`), and each take of host
memory refused later is counted (`pool-host-memory-refused`). The host then maps
the device's blocks there as the pool grows
(`pool_add`, answered by `rvg_graphics_device_pool_added`) and unmaps them as the device gives them
back to its block source (`pool_remove`, answered by `rvg_graphics_device_pool_removed`). The device
gives a block back, and the source may then free it, only once no thread of its own holds it and the
host said its piece is out of the guest's address space and no thread of the host's touches it; a
block the source hands out again is mapped anew. Before the release the host takes out every piece
it added and says so for each, as QEMU's teardown does; the release then waits for the device's own
holds and frees every block before it returns, so none is freed by a driver's exit handler (on
NVIDIA's driver, which unmaps its memory inside `exit()`, a thread still reading a block then
faults). QEMU gives the device the addresses past the RAM and the PCI host bridge's default 64-bit
window, up to three quarters of the guest's physical address space and, under KVM and WHPX, at most
to the end of the host's, and at realize, once the device is made, raises fw_cfg
`etc/reserved-memory-end` past the range it took, rounded up to 1 GiB, so OVMF's 64-bit window goes
above it, maps each piece as a RAM region of its own (an add is a pure add), and under WHPX runs
the hypervisor's map outside its BQL (`whpx_map_ahead`).

On the arm64 guests' machine, `vmapple`, which has no fw_cfg and places nothing past its RAM, QEMU
gives the device the addresses from the end of the RAM, rounded up to 1 GiB, to the end of the
guest's physical address space (40 bits under HVF where the host gives 40), in whole GiB, and
reserves nothing.

### Displays plugged in and out

A device made with `connected_displays` (x86-64 guests, two displays or more) has a connected
state, which the host changes while it runs with `rvg_graphics_device_set_display_connected`:
QEMU's `connected` property of `reims-graphics-pci`, a mask, whose set changes it display by
display. A guest whose driver takes the wire's `DISPLAY_CONNECT` sees every display from its
start, each connected or not, and is told each change; one that does not sees display 0 alone
(docs/graphics-kext/design.md, "Multiple displays"). A plug while the guest has not taken the
bit, before its driver starts or with a driver that does not take display changes, is refused
and opens no window; QEMU's read-only `display-changes` property answers whether the guest has
taken it, and `reims-ctl displays` reads it before a plug. Display 0's window opens at the
device's creation, and those of the other displays plugged in at the guest's take of the bit,
inside the write that takes it, so a guest that never takes it shows display 0's window alone.

Displays 1 and up scan out in BAR 5 (`RVG_GRAPHICS_PCI_BAR_SCANOUTS`), 256 MiB of memory right
past the region's (`rvg_graphics_device_scanouts`), which the host gives the device at its
creation and maps into the BAR only while `rvg_graphics_device_scanouts_open` answers 1. The
library opens the scanouts as the guest's `DRIVER_FEATURES_EXT` write that takes the bit returns,
and closes them as its write without the bit, a `STATUS` write of 0 or a reset returns. QEMU
reads the answer after each of those calls, on the vCPU's thread, and maps or unmaps the BAR's
memory there, taking the BQL for it, so the mapping is in place before the guest's write
retires, and a guest that never takes the bit never has BAR 5 mapped. The memory is not given
back at a close: on Windows it is reserved at the creation and committed at the first open (a
failed commit leaves the bit untaken, and the guest drives display 0 alone), and on Linux it is
the region's memfd, touched on demand; either stays to the device's release, so a vCPU that
reaches the old mapping between a close and its unmap reads memory still the device's.

### The scanout's watch

A display's window draws the guest's scanout again at a refresh only where the host's dirty log
of the scanout's pages says the guest wrote them since it last drew the scanout, and at most 60
times a second whatever the refresh rate: the device asks
`scanout_written` with the scanout's BAR (`RVG_GRAPHICS_PCI_BAR_REGION`, or
`RVG_GRAPHICS_PCI_BAR_SCANOUTS` for display 1 and up on a device with a connected state), offset
and length at each refresh while the window shows the scanout. The guest's scanout shows there
at boot, until the guest's accelerator first presents (the firmware's and the kernel's
framebuffer), and for the whole session where WindowServer composites in software (x86-64
Recovery and the installer, a boot before the guest's bundle is installed);
without the log the window would read the whole scanout at every refresh, 29.7 MB at 3648 x
2038, which on a discrete GPU is a copy of the scanout into its own memory each time.
- **A watch runs only while the window shows the scanout.** The first ask starts it, and the host
  its log, and answers true; the device ends it (`length` 0) once the window shows a presented
  surface, the display's panel goes off or the guest blanks its scanout, and the host stops its
  log there, so an accelerated desktop's refreshes keep none. A display with no window keeps no
  watch. The host ends every watch as it releases the device.
- **True where the host cannot tell.** A host whose hypervisor tracks no writes (QEMU under WHPX,
  whose log marks every page written) answers true at every ask, and its window draws the
  scanout at every refresh up to 60 times a second (below), as a host without the function does
  (a table built before it, whose `struct_size` ends before it): on a discrete GPU at 3840 x
  2160, about 2 GB a second of copies until the guest's first present, where a 240 Hz screen's
  refreshes made about 7.6 GB a second of them before. False is only a log that saw no write.
- **At most 60 redraws a second.** A refresh draws the scanout again only where no refresh of its
  sixtieth of a second, on the clock the display's `VBLANK`s are stamped on, drew it: a screen at
  or above 60 Hz draws a scanout written at every refresh 60 times a second, one below it at
  every refresh. The device still asks at every refresh, and a write it found in a sixtieth that
  drew stays owed to the next, so the write shows at most a sixtieth late and none is lost. A
  guest that writes its scanout faster than that before its first present (an installer or
  Recovery that WindowServer composites in software, on a screen above 60 Hz) is shown 60 times
  a second on every host. The guest sees none of it: its frames, its `VBLANK`s, their counts and
  their stamps are as before (`reims-vgpu-graphics`'s `device::tests::redraws`).
- **The refresh thread, non-blocking.** The display's refresh thread asks, with no lock of the
  library's held, and posts the display's `VBLANK` after it, so the answer must come at once. QEMU
  reads its log under the BQL on its main loop: the callback answers with what the main loop's
  last take found, and queues the next take, so a write shows one refresh later than a log taken
  in the call would show it.
- **QEMU's log.** `reims-graphics-pci` keeps `DIRTY_MEMORY_VGA` logging on a BAR's memory
  (`memory_region_set_log`) while a watch over it runs, and takes the log of each BAR once a take,
  over every watched span there (`memory_region_snapshot_and_clear_dirty`, which clears 64 target
  pages around the range it is given), as QEMU's VGA does, in whole pages of the host's size (HVF
  write-protects the cleared range and asserts on any other). A span counts as written at the
  take after it is new, after the log starts and after the BAR moves or is mapped, where the log
  may have missed a write (HVF maps a new range writable). Each log's stop logs one line per BAR:
  how long it ran, its takes, the host pages they found written, and the BAR's page count, which
  bounds what the log's start costs under HVF. The stop reads nothing of the log: a walk of the
  BAR's bitmap there held the main loop 1.5 ms on the 1 GiB BAR 2 as the desktop's first presented
  surface showed (measured under KVM). While a watch runs,
  KVM write-protects each page the take cleared, and the guest's next write to it faults once in
  the kernel; HVF write-protects all of the BAR at the start and exits to QEMU at the first write
  of each page, then again at a written scanout page after each take; TCG takes the first store
  to each such page through its slow path.

## 2. The C header

The header has every function, type, callback typedef and constant, with the thread and
ordering rules on each callback and each function. Its preamble states the rules for handles,
configs, callbacks and deaths. The C API's tests compile it as C11, as C++17 and, on macOS, as
Objective-C.

| group | items |
|---|---|
| constants | the status codes; the PCI facts (`RVG_GRAPHICS_PCI_VENDOR_ID` 0x1234, `_DEVICE_ID` 0x5247, `_CLASS` 0x380, `RVG_GRAPHICS_PCI_BAR_REGISTERS` 0, `RVG_GRAPHICS_REGISTERS_SIZE` 4096, `RVG_GRAPHICS_MSIX_OFFSET` 2048, `RVG_GRAPHICS_MSIX_VECTORS` 1, `RVG_GRAPHICS_PCI_BAR_REGION` 2, `RVG_GRAPHICS_PCI_BAR_DOORBELLS` 4, `RVG_GRAPHICS_DOORBELLS_SIZE` 4 MiB, `RVG_GRAPHICS_DOORBELL_PAGE_SIZE` 16 KiB, `RVG_GRAPHICS_DOORBELL_PAGES` 256); `RVG_GRAPHICS_DISPLAYS_MAX` 4; the doorbell (`RVG_GRAPHICS_REG_DOORBELL`, `RVG_GRAPHICS_DOORBELL_CONTROL`, and `RVG_GRAPHICS_DOORBELL_ROUTES` 128, the most queues' doorbells routed at once); `RVG_GRAPHICS_ALLOCATIONS_OFFSET`; `RVG_GUEST_ARCH_X86_64` 0 and `RVG_GUEST_ARCH_ARM64` 1; `RVG_WINDOW_BUTTON_*`, `RVG_WINDOW_SCROLL_PHASE_*`, `RVG_WINDOW_SCROLL_MOMENTUM_*`; `RVG_WINDOW_RATIO_STEP_MAX` 256 |
| status | `rvg_status_message` |
| the process's exit | `rvg_quiesce_for_exit` |
| the process's degradation counts | `rvg_write_counts` |
| the Wi-Fi device | `RVG_WIRELESS_PCI_VENDOR_ID` 0x14e4, `RVG_WIRELESS_PCI_CLASS` 0x28000, `RVG_WIRELESS_PCI_BAR_REGISTERS` 0, `RVG_WIRELESS_REGISTERS_SIZE` 32 KiB, `RVG_WIRELESS_PCI_BAR_MEMORY` 2, `RVG_WIRELESS_MEMORY_SIZE` 4 MiB, `RVG_WIRELESS_CONFIG_WINDOW_A` 0x80 and `_B` 0x70, `RVG_WIRELESS_CONFIG_METHOD_ARGC` 0xe8, `_ARGS` 0xec, `_RET` 0xf8, `_NAME` 0xfc and `_MAX_ARGS` 3; `RvgWirelessDeviceConfig`, `RvgWirelessCallbacks` and its function types; `rvg_wireless_device_create`, `_release`, `_mmio_read`, `_mmio_write`, `_config_write`, `_reset`, `_write_counts` |
| the Bluetooth device | `RVG_BLUETOOTH_PCI_VENDOR_ID` 0x8086, `_PCI_DEVICE_ID` 0x6a8, `_PCI_CLASS` 0x78000, `RVG_BLUETOOTH_CONFIG_METHOD_ARGC` 0xe8, `_ARGS` 0xec, `_RET` 0xf8, `_NAME` 0xfc and `_MAX_ARGS` 3, `RVG_BLUETOOTH_MAX_PENDING` 64 KiB; `RvgBluetoothDeviceConfig`, `RvgBluetoothCallbacks`, `RvgBluetoothBytesWaitingFn`; `rvg_bluetooth_device_create`, `_release`, `_write`, `_read`, `_pending`, `_config_write`, `_reset`, `_write_counts` |
| the device | `RvgGraphicsDeviceConfig`, `RvgGuestArch`, `RvgGraphicsCallbacks` and its function types, `RvgCursorGlyph`, `RvgDisplayCoord`, `RvgDisplayFrame`, `RvgMemoryMap`, `RvgMemoryRange`, `RvgMemoryRangeFile`; `rvg_graphics_device_create`, `_release`, `_region`, `_mmio_read`, `_mmio_write_taking`, `_doorbell_write`, `_set_doorbell`, `_reset`, `_read_display`, `_cursor_position`, `_read_display_at`, `_display_frame_at`, `_cursor_position_at`, `_pool_added`, `_pool_removed`, `_pool_range`, `_scanouts`, `_scanouts_open`, `_set_display_connected`; `rvg_display_frame_release` |
| its windows | `RvgWindowConfig`, `RvgWindowCallbacks`, `RvgWindowPointerFn`, `RvgWindowWheelFn`, `RvgWindowKeyFn`, `RvgWindowCloseFn`, `RvgWindowScrollFn`, `RvgWindowScroll`; no function of their own: `RvgGraphicsDeviceConfig.window` carries display 0's, and `display_windows` those of displays 1 and up |

### Windows forms

Two items take the host's OS handles, and Windows has its own form of each, under
`#if defined(_WIN32)`. Linux and macOS keep theirs, under `#if !defined(_WIN32)`. cbindgen's
`[defines]` maps the crate's `cfg(windows)` to `_WIN32`.
- **`RvgMemoryRangeFile`** names a section where Linux and macOS name a file:
  `{void *handle; uint32_t flags; uint64_t offset;}`, 24 bytes, NULL for a range with none. The
  range's host memory is a view of the pagefile-backed section `handle` names, from `offset`. The
  create checks that a view the library may write maps the range's bytes from `offset`
  (`MapViewOfFile` with `FILE_MAP_WRITE`, unmapped at once), where Linux and macOS check the
  file's size with `fstat`. It then duplicates the handle (`DuplicateHandle`).
- **`rvg_graphics_device_set_doorbell(device, void *event)`** takes an event's handle where Linux
  and macOS take a file. On Windows, QEMU's `EventNotifier` is a manual-reset event, and its memory
  core sets it for a write that matches a `memory_region_add_eventfd`, since only KVM matches
  those in the kernel. The device duplicates the handle, waits for the event, and resets it when
  it wakes.
- **The route functions** (`route_doorbell`, `route_doorbell_page`) keep their form. A device on
  Windows calls neither: with no kernel `ioeventfd` on the host, it makes no bell to route a
  queue's doorbell into.

### Settings and the environment

Everything a host can set that shapes what the library does, beside the guest's own input:
- **The config**: the device's callbacks, how many displays it has (1 to 4), each display's window
  (its callbacks and the mode it opens at), or with no window the mode its displays offer
  (`headless_mode_width` and `_height`, or each display's own in `headless_modes`, at 60 Hz: no
  host screen shows them to set the rate),
  the guest's RAM with the files behind it, through which the GPU reaches an app's no-copy memory
  in the guest's own pages and, on a host GPU that shares the CPU's memory, set the device's
  `recommendedMaxWorkingSetSize` (three quarters of that RAM, at most the host GPU's answer), and the guest's architecture,
  which the device's `isFramebufferReadSupported` follows: the host GPU's answer for an arm64
  guest, no for an x86-64 one. Zero is every field's default (section 1): an x86-64 guest.
- **Cargo features**, for a host that builds the library: `macos-sdl` (on by default) builds
  SDL3's window into the macOS library ([development.md](development.md)).
- **The environment.** The library reads these once per process; an unset or unparsable value is
  the default.

  | variable | what it does |
  |---|---|
  | `REIMS_VGPU_LOG` | the library's log lines to stderr, filtered by a level and `target=level` pairs (core's `logging`); unset, nowhere |
  | `REIMS_VGPU_WINDOW_SCREENS`, `_BORDERLESS` | a window's screen, whose refresh rate is the rate of the mode its display offers, and its style (`reims-vgpu-window`) |
  | `REIMS_VGPU_WINDOW_REFRESH_RATE` | a refresh rate in hertz, above 0 and at most 1000, such as `60` or `59.94`: every window's display offers the guest each of its sizes at that one rate alone, titled or borderless, lowered to its screen's rate where that is lower, with a warning in the log; unset, the screen's rates as above (`reims-vgpu-window`). A headless display stays at 60 Hz |
  | `REIMS_VGPU_WINDOW_IMPL` | macOS: `sdl` opens SDL3's window in place of AppKit's, in a build with `macos-sdl` |
  | `MESA_VK_DEVICE_SELECT`, `DRI_PRIME`, `VK_LOADER_DEVICE_SELECT` | the Vulkan platform: which of the host's GPUs the library opens: the one the first variable to name a usable GPU names, by its IDs or its PCI address (the Vulkan crate's `device_choice`, which says what it opens where none names one). Mesa's device-select layer and the Vulkan loader read them too |
  | `REIMS_VGPU_STRICT` | the Vulkan platform: `1` ends the process where the host runs out of memory, mappings, files or commit charge, where by default the platform answers as Metal's call answers when memory runs out (the Vulkan crate's `answer`) |
  | `REIMS_VGPU_TRACE` | the Vulkan platform, a diagnostic for profiling: a timeline of the device's work, a line per event, written to the file it names (core's `trace`) |
  | `REIMS_VGPU_RECORD` | the Vulkan platform, a diagnostic for replay: every call core makes of the platform, the guest's presents as the display shows them, each device's identity as the stream first names it and again at the start of each later segment (`m2v.deviceIdentity` on the device, answering its `name` and `hasUnifiedMemory`), the host memory each command buffer reaches as it changes, the bytes a no-copy `Managed` buffer's create copies into the device's own copy where the device keeps two (its `hasUnifiedMemory` NO), each no-copy buffer's escape as the guest first notes it (`m2v.bufferEscaped` on the buffer, `[kind]`, the note's `RGFX_BUFFER_ESCAPED_*` act, after the memory writes of each command buffer committed before the note and before those of each committed after it, where a player stops, typed, at a later write that holds an address in the buffer), and each acquire of what another API wrote into a buffer's exported memory (`m2v.externalWriteDone` on the buffer, no arguments, as the call returns: the host's video once a picture is in a surface's device cache, before the session's signal that lets a command buffer read it), and each exported surface the host's video lands its pictures in, as the replay format's (`m2v.newExportedSurface` on the device, `[handle, pitchMultiple, startMultiple, planes]`, its result the surface; `m2v.surfacePlane` on the surface for each plane's texture, `[plane]`; `m2v.exportSurface` on the surface at each export; `m2v.surfaceWritesDone` on the surface at each picture landed, `[planes]` nil, the stream holding none of its bytes; and the surface's `release`), written as a replay stream (metal2vulkan's format version 2) into the directory it names, the libraries and those bytes into a `blobs` directory beside it, and its counts every few seconds into `<pid>.stats.txt`, which names the recorder's build first: the commit the library was built from (`recorder_commit`, which `cargo xtask dist` stamps, else `unknown`), the device's own display library, which the stream records as `newLibraryWithSource:options:error:` on the device with no arguments, by the hex of its SHA-256 and its length (`display_library`), and a `recorder_fix` line for each change to what a stream holds that it carries (the crate's `recorder`). The stream holds the guest's data: it stays on the host that made it |
  | `REIMS_VGPU_REFUSED_AIR_DIR` | the Vulkan platform, a diagnostic: for each pipeline state the translator refused, and each the runtime refused as reading what a draw or a dispatch does not supply yet, the metallib of each of its stages' functions and of each function they link, once per library, a line naming the creator, the functions and the refusal, and a record of the state's function-constant values, linked functions and descriptor fields; and the bytes of each library refused at its create, once, with a line naming their length and the refusal; written into `air-<pid>` in the directory it names (`rt_platform::diag`). It holds the guest's data: it stays on the host that made it, and is never written to the log |

  These change what the guest or host observes: `REIMS_VGPU_STRICT`; the GPU selection
  variables, as the GPU they pick answers the device's every query; `REIMS_VGPU_WINDOW_SCREENS`,
  as its screen's rate is the offered mode's; `REIMS_VGPU_WINDOW_BORDERLESS`, as a borderless
  window's display offers the rates the screen it fills lists below its own; and
  `REIMS_VGPU_WINDOW_REFRESH_RATE`, as a display then offers that one rate alone.

### cbindgen

`crates/reims-vgpu-c/cbindgen.toml`: language C, `c99` doc style, `cpp_compat`,
`sort_by = "None"`, `parse_deps = false`; its `header` preamble states the rules; functions come in
the order cbindgen parses them, the order of `lib.rs`'s public modules. On the Rust side the codes
are `pub type RvgStatus = u32` and `pub const` items, so a host's out-of-range value is never a
Rust enum; the handle is a Rust struct cbindgen emits as opaque; the configs are `#[repr(C)]`.

## 3. The Rust API (`reims-vgpu`)

`reims-vgpu` is the device; the C API wraps it one to one. Its rustdoc is the reference:
- `GraphicsDevice<P = DefaultPlatform>`, made by `GraphicsDevice::new(GraphicsConfig)` on the
  default platform (`RtPlatform`, over metal2vulkan-runtime) or `with_platform`, so its
  forwarding is unit-tested on core's fake platform;
- `GraphicsConfig`: `GraphicsCallbacks` (closures, `Arc<dyn Fn … + Send + Sync>`, each optional),
  an optional `WindowConfig`, the display count and the windows of displays 1 and up, an optional
  `MemoryMap` with its `MemoryFile`s, and the guest's `GuestArch` (`X86_64`, the default, or
  `Arm64`); `GraphicsDevice::read_display_at`, `display_frame_at` (whose `DisplayFrame` holds the
  frame's memory) and `cursor_position_at` name a display, and
  `display_count` answers how many there are;
- `Error`: `InvalidArgument`, `Metal`, `Gpu`, `HostResources`, the C API's statuses but
  `UNSUPPORTED`, which only the C layer's struct checks give;
- the host video types (`GraphicsVideo`, `PlanePages`, `VideoDecode`, `VideoPlane`), through which
  the device's video decodes reach the host's decoders ([video/](video/)).

Every public method runs as an entry (`crates/reims-vgpu/src/entry.rs`): an autorelease pool and a
holder of its own, so what the call held or Metal autoreleased on the host's thread goes before it
returns. The library logs through the `log` crate; a Rust host installs its own logger.

## 4. The functions

| function | calls back | may block on |
|---|---|---|
| `rvg_status_message` | never | nothing |
| `rvg_graphics_device_create` | a refusal's destroys | nothing of the host's |
| `rvg_graphics_device_release` | the window table's `destroy`, on the calling thread unless a window callback runs then; the device table's where it drops the last of its closures, as for a table with no functions | a `pool_add` or `pool_remove` the pool's thread began before the release closed the pool, at its start; the other threads end and the destroy runs afterwards, but the release of the process's last device waits at most 5 s for its threads, its objects and their GPU work ("The process's exit") |
| `rvg_quiesce_for_exit` | never | the library's calls in progress on other threads, and the GPU's work, until its bound |
| `rvg_write_counts` | never | nothing |
| `rvg_graphics_device_region` | never | nothing |
| `rvg_graphics_device_mmio_read` | never | nothing |
| `rvg_graphics_device_mmio_write_taking` | `raise_interrupt`, for a doorbell answered on the calling thread; `route_doorbell` and `route_doorbell_page`, dropping routes, for a STATUS write of 0, and `route_doorbell_page`, dropping a page's routes, for a `DOORBELL_PAGE_BIND` write that binds the page to another context | a STATUS write of 0: the command the control thread is taking, then the queue walks begun before it (30 s at most), the GPU work committed before it, while it completes (each command buffer within 30 s of the one before, 10 min at most), and the decoder's locks those waits take (30 s at most), past which the process ends; inside `raise_interrupt` none of that, so that work may write the guest's memory after it returns (section 1, "Waiting"); a `DOORBELL_PAGE_BIND` write: the queues' table, held elsewhere |
| `rvg_graphics_device_doorbell_write` | `raise_interrupt`, for a doorbell answered on the calling thread | the queues' table, held elsewhere |
| `rvg_graphics_device_set_doorbell` | never | nothing |
| `rvg_graphics_device_reset` | `route_doorbell` and `route_doorbell_page`, dropping routes | the command the control thread is taking, and a ring's take or post under way; then the queue walks begun before it (30 s at most), the GPU work committed before it, while it completes (each command buffer within 30 s of the one before, 10 min at most), and the decoder's locks those waits take (30 s at most), past which the process ends; inside `raise_interrupt`, the one reset without that wait, none of that, so that work may write the guest's memory after it returns, and QEMU's `raise_interrupt` never resets the device (section 1, "Waiting"). QEMU calls it in its reset of the device, under the BQL, so that is the BQL's hold: the time the queue walks begun before the reset take to end and the GPU takes to finish what the guest committed before it, and, on a GPU no driver recovered, 30 s with none of it completing at worst; 10 min at most while it completes. 30 s is past every driver's watchdog: amdgpu ends a job at 2 s (`lockup_timeout`'s default), and i915's last resort, its heartbeat's reset of the engine, comes at most 25 s after work hangs (a pulse at the next 2.5 s tick, raised one level a tick to the highest three ticks later, then twice the engine's 7.5 s preempt timeout, read from `intel_engine_heartbeat.c`) |
| `rvg_graphics_device_request_stop` | never | nothing |
| `rvg_graphics_device_resumed` | `raise_interrupt`, on the calling thread | nothing |
| `rvg_graphics_device_read_display` | never | its draw on the GPU |
| `rvg_graphics_device_cursor_position` | never | nothing |
| `rvg_graphics_device_read_display_at` | never | its draw on the GPU |
| `rvg_graphics_device_display_frame_at` | never | its draw on the GPU; nothing where the display still shows the host's frame, but another read of that display under way |
| `rvg_display_frame_release` | never | nothing |
| `rvg_graphics_device_cursor_position_at` | never | nothing |
| `rvg_graphics_device_pool_added` | never | nothing |
| `rvg_graphics_device_pool_removed` | never | nothing |
| `rvg_graphics_device_pool_range` | never | nothing |
| `rvg_graphics_device_scanouts` | never | nothing |
| `rvg_graphics_device_scanouts_open` | never | nothing |
| `rvg_graphics_device_set_display_connected` | never | nothing: a window it opens or closes does so on the windows' own thread |
| `rvg_graphics_device_snapshot_check` | never | the locks of the state it reads: the guest's contexts' object tables, the surface views', the Shared pool's and the Private blocks' |
| `rvg_graphics_device_quiesce` | `raise_interrupt`, on the calling thread, for an answer it posts as it takes what the guest has published | the guest's work under way on the device's threads, and room on the completion rings for what it posts, 5 s at most, then refused; the Shared pool's takes, 5 s at most, then refused; the compiles and the device's workers, until they end; the GPU's work, 5 s at most, then refused; the answers and completions the device still owes the guest, 1 s at most, then refused; the surface caches' writes into the guest's memory, until they end, then the GPU's work and the rings' room again |
| `rvg_graphics_device_unquiesce` | never | nothing |
| `rvg_graphics_device_snapshot_save` | as `rvg_graphics_device_quiesce`, then `write` for the snapshot's bytes, on the calling thread | as `rvg_graphics_device_quiesce`, then the Private blocks' takes, 5 s at most, then refused, and the GPU's reads of the blocks' bytes and values |
| `rvg_graphics_device_snapshot_load` | `read` for the snapshot's bytes, `pool_add`, on the calling thread, for each pool piece it takes again, and `route_doorbell` and `route_doorbell_page` there, routing the command queues it makes again | the GPU's work, 5 s at most, then refused |
| `rvg_wireless_device_create` | a refusal's destroy | nothing |
| `rvg_wireless_device_release` | the table's `destroy`, on the calling thread | nothing |
| `rvg_wireless_device_mmio_read` | never | the device's lock |
| `rvg_wireless_device_mmio_write` | `dma_read`, `dma_write` and `set_interrupt`, on the calling thread: a doorbell write's ring work, a write of the chip's RAM that frees room for the completions waiting for it, and any write that changes the interrupt's level run there | the device's lock, and the host's callbacks |
| `rvg_wireless_device_config_write` | never | the device's lock |
| `rvg_wireless_device_reset` | `set_interrupt`, on the calling thread, where the interrupt was asserted | the device's lock, and the host's callback |
| `rvg_wireless_device_write_counts` | never | the device's lock |
| `rvg_bluetooth_device_create` | a refusal's destroy | the connect to the arbiter's socket, where the host gives `bytes_waiting`: at once, or as long as the arbiter's listen queue is full |
| `rvg_bluetooth_device_release` | the table's `destroy`, on the calling thread | the device's lock, and the link's thread, which ends once its link is shut |
| `rvg_bluetooth_device_write` | never | the device's lock; while linked, the arbiter's taking of the guest's packets, 1 s at most, past which the link is let go and the device answers alone |
| `rvg_bluetooth_device_read` | never | the device's lock |
| `rvg_bluetooth_device_pending` | never | the device's lock |
| `rvg_bluetooth_device_config_write` | never | the device's lock; a call of BTRS lets the link go, waits for its thread with the lock let go, and links again, as the create does |
| `rvg_bluetooth_device_reset` | never | the device's lock; it lets the link go, waits for its thread with the lock let go, and links again, as the create does |
| `rvg_bluetooth_device_write_counts` | never | the device's lock |

## 5. Callbacks and threads

### Where each callback arrives

| callback | thread | serialized with | order |
|---|---|---|---|
| `raise_interrupt` | the thread that posts the event it raises for: the device's control thread, `reims-vgpu.graphics-control`; one of ring 0's threads, `reims-vgpu.graphics-ring0-<i>`, which carry out a guest process's control messages, its presents and a block's pages and downloads, each on its lane; a display's refresh thread, `reims-vgpu.graphics-refresh` (display 0's) and, on a device of several displays, `reims-vgpu.graphics-refresh-<i>`; a command queue's service thread, `reims-vgpu.graphics-queue-<id>`, or one of its lane's threads, which walk and commit its command buffers, `reims-vgpu.graphics-lane-<id>`; a pipeline compile's thread, `reims-vgpu.graphics-compile-<n>`; a thread that makes IOSurfaces' and pages blocks' views, `reims-vgpu.graphics-surfaces-<i>`, and, for a pages block's view made after its answer, `reims-vgpu.graphics-views-<i>`; a thread that makes indirect command buffers, `reims-vgpu.icb-create-<i>`; a thread that lets go of a closed process's objects and answers its close, `reims-vgpu.graphics-closes-<i>`; a thread that moves a staged copy of a surface's device cache into its pages and answers what waited for it, `reims-vgpu.graphics-into-pages-<i>`; the thread that paces releases' copies of their surfaces' device caches into their pages, which answers a `BLOCK_RELEASE` as its turn comes, `reims-vgpu.graphics-release-pace`; the thread that tries again the `EVENT_SIGNALLED` to a shared event's other holders that their rings had no room for, `reims-vgpu.graphics-shared-events`; a take worker of the guest's Shared pool or of its Private blocks, which answers a `POOL_TAKE` or a `PRIVATE_TAKE`, `reims-vgpu.graphics-pool-take` and `reims-vgpu.graphics-private-take`; the windows' UI thread, which tells the guest of the host's pointer and scrolling (`POINTER_OVER`, `POINTER_MOTION` and `SCROLL`): on macOS the process's main thread, on Linux and Windows `reims-vgpu.ui`; a video session's picture landing thread, which posts a decode's completion as the decode is done, `reims-vgpu.graphics-video-land`; or the platform's thread that runs a command buffer's scheduled or completed handler; or the host's own, inside `rvg_graphics_device_mmio_write_taking`, `rvg_graphics_device_doorbell_write`, `rvg_graphics_device_quiesce` or `rvg_graphics_device_snapshot_save`. Never inside another call of the host's | nothing: they may call at once | each after the completion ring's message it raises for is published |
| `route_doorbell`, `route_doorbell_page` (the route of a queue whose process has a doorbell page, at that page's doorbell in BAR 4) | routing a queue, the queue's own thread, `reims-vgpu.graphics-queue-<id>`, once the host has the queue's create, or the host's own inside `rvg_graphics_device_snapshot_load`, for the queues it makes again; dropping a route, one of ring 0's threads, `reims-vgpu.graphics-ring0-<i>`, or the control thread, `reims-vgpu.graphics-control`, as a command queue is made, destroyed or its process closed, or the queue's own thread, for the route it asked for where its queue ended or its page was bound to another context meanwhile; each with no lock of the library's held that a function the host calls waits for, where it may wait for a lock the host holds while it calls the device (QEMU's BQL), since no function the host calls under it waits for a thread inside the callback but the release of the process's last device, `rvg_graphics_device_quiesce` and `rvg_graphics_device_snapshot_save`, each at most 5 s, the quiesce and the save then refused (section 4); dropping a route, also the host's own inside `rvg_graphics_device_mmio_write_taking` (a STATUS write of 0, or a `DOORBELL_PAGE_BIND` write that binds a page to another context) or `rvg_graphics_device_reset`, where it must not wait for a lock the host holds around that call | nothing: they may call at once | a queue's route once the host has its create, before or after the create is answered; its drop once its queue has ended and before its destroy or its process's close is answered, and before the reset or the bind that ended it returns but for a route the queue's thread asked for then and the host took after, which that thread drops once the host has taken it; a dropped route takes no write once the call returns |
| `cursor_glyph`, `cursor_show`, `cursor_move` (display 0's), and `cursor_glyph_at`, `cursor_show_at`, `cursor_move_at` (each display's from 1, named) | the display thread: one serial worker for the whole process (after 5 s idle it exits, and the next callback starts a new one) | every display callback of the process: one at a time | the order the device's control thread took the guest's cursor and display power commands, of every display, and its resets |
| `pool_add` | the device's pool thread, `reims-vgpu.graphics-pool`, with no lock of the library's held; never inside a call of the host's but `rvg_graphics_device_snapshot_load`, which calls it on the calling thread for each piece it takes again; it must not wait for a lock the host holds while it calls the device (QEMU queues the add for its main loop) | one at a time | the order the device places the pieces, each before its `pool_remove`; not called once the release has closed the pool, at its start; a call the pool thread began before that may still be running, and the release waits for it; the host answers each with `rvg_graphics_device_pool_added` once the guest's address space has it |
| `pool_remove` | the device's pool thread, `reims-vgpu.graphics-pool`, before it gives the piece's block back to its block source, with no lock of the library's held; never inside a call of the host's; it must not wait for a lock the host holds while it calls the device | nothing | once a piece, after its `pool_add`; not called once the release has closed the pool, at its start; a call the pool thread began before that may still be running, and the release waits for it; the host answers with `rvg_graphics_device_pool_removed` once the piece is out of the guest's address space and no thread of its own touches it, and the device gives the block back, which the source may free, only then |
| `scanout_written` | a display's refresh thread, `reims-vgpu.graphics-refresh` (display 0's) and `reims-vgpu.graphics-refresh-<i>` (display i's from 1), at a refresh while the display's window shows its scanout, with no lock of the library's held; never inside a call of the host's; it must not block, since the display's `VBLANK` follows it (QEMU answers from its main loop's last take of the log, and queues the next) | nothing: the displays' threads may call at once, each for its own display | one ask a refresh, each watch's asks after its start and before its end (`length` 0); none once the release has ended the device's threads ("The scanout's watch", section 1) |
| `write`, `read` (a snapshot's, `RvgSnapshotWriteFn` and `RvgSnapshotReadFn`) | the host's own, inside `rvg_graphics_device_snapshot_save` and `rvg_graphics_device_snapshot_load`, with no lock of the library's held that a callback waits for; they may block | the call | the snapshot's bytes from the first to the last; none after one that returned false |
| a window's `pointer`, `wheel`, `key`, `close`, `scroll` | on macOS the process's main thread, where AppKit runs; on Linux and Windows the library's thread `reims-vgpu.ui`; never inside a call of the host's | every window callback of the process: one at a time | the order the events arrived; `wheel` and `scroll` are not called for scrolling the guest's own devices take (an x86-64 guest whose kext has its mouse up, from its start to its next reset), which the device sends the guest instead, at 10 points a line where the window reports lines (Linux, Windows) |
| `bytes_waiting` (the Bluetooth device's) | the device's link thread, `reims-vgpu.bluetooth-arbiter`, while the device is linked to the Bluetooth sharing arbiter, after it queued bytes from the arbiter for the guest; never inside a call of the host's, and with no lock of the library's held that a function of the device takes. It calls none of the device's functions, and waits for no lock the host holds while it calls them: the device's power-on (`rvg_bluetooth_device_reset`, and a call of BTRS through `rvg_bluetooth_device_config_write`) and its release wait for the link's thread. QEMU's schedules a bottom half, which reads the bytes on its main loop, and calls nothing else | nothing: one link's thread at a time per device | after the bytes it tells of are queued; none once the release has let the link go |
| `dma_read`, `dma_write`, `set_interrupt` (the Wi-Fi device's) | the host's own thread, inside `rvg_wireless_device_mmio_write`, and for `set_interrupt` also inside `rvg_wireless_device_reset`, with the device's lock held: in QEMU the vCPU thread that wrote the register, under the BQL, and for a reset the thread that resets the machine, under the BQL. The device has no thread of its own, so they never arrive outside those calls. They must not call any `rvg_wireless_device_*` function of the same device | the device's lock: one at a time per device | the order of the guest's ring items and doorbells; each completion's `dma_write` before the `set_interrupt` that tells the guest of it |
| `destroy` (each table) | the Wi-Fi device's and the Bluetooth device's: inside their release, on the releasing thread, the Bluetooth device's after its link's thread ended, or in a refused create; the graphics device's: once its threads have ended, after their last callback, possibly on one of them after the release has returned; the window's: once the release has closed the window, on the releasing thread or, while a window callback runs, the window's thread once it returns; either, on the caller's thread, in a refused create | nothing | once, after every call of its table |

Threads are named `reims-vgpu.<role>`: those above, `reims-vgpu.display` (the display thread),
`reims-vgpu.window` (a window's drawing thread), `reims-vgpu.ui` (on Linux and Windows, the thread
every window's events and callbacks run on), and `reims-vgpu.graphics-video-<i>`,
`reims-vgpu.graphics-let-go-<i>`, `reims-vgpu.graphics-event-waits` and
`reims-vgpu.graphics-tables-let-go` (a graphics device's), and `reims-vgpu.graphics-load`, on which
`rvg_graphics_device_snapshot_load` makes the guest's objects and compiles its pipelines while the
calling thread, whose stack may be small, waits. The names are diagnostics, not contract.
Each of them that may call a driver has 8 MiB of stack (core's `DRIVER_STACK`), as has every queue's
worker, the display thread among them.

### The locks around `raise_interrupt`

The device's callbacks may wait for a lock the host holds while it calls the device (QEMU's BQL): no
function of the device waits for its threads, but the release of the process's last device, which
waits for them at most 5 s (section 1, "The process's exit"), and `rvg_graphics_device_quiesce`
and `rvg_graphics_device_snapshot_save`, which wait at most 5 s for the guest's work under way on
them, then refuse (section 4), so a callback that waits for a lock the host holds around those
two holds the quiesce or the save up to its bound and has it refused; and
the library calls them with no
lock held that one of its functions waits for, directly or through a thread of the library's. The
exception is `raise_interrupt` on every thread, around a STATUS write of 0 and
`rvg_graphics_device_reset`: they wait for the platform's threads that run command buffers'
completed handlers, and take the decoder's locks below, which the library may hold around a raise
(section 1, "Waiting"), so `raise_interrupt` must not wait for a lock the host holds around them.
QEMU's waits for none: it writes the vector's irqfd, or takes the vector's `msi_lock`, which the
vector's mask and unmask hold under the BQL and which waits for nothing else, for WHPX's request, or
schedules a bottom half (`reims_graphics_pci_raise_interrupt_cb`). `raise_interrupt` may run under
these:
- a command queue's claim on its next message, on the queue's service thread and inside
  `rvg_graphics_device_mmio_write_taking`;
- there, at a command buffer's `CB_SUBMITTED` answered on the calling thread, the decoder's
  contexts' lock, the buffer's context's table read, its queue's answer slot and the reset gate
  read;
- the decoder's lock, with the download's answer slot, at a `SURFACE_DOWNLOAD` answered at once;
- a command buffer's `CB_SUBMITTED` latch, wherever that is posted;
- on a picture landing thread, the run of the video processing that copies a decoded picture into
  its output's device caches, at the decode's completion posted as the decode is done;
- the presents' queue, at a present answered at once with no window.

No function of the device takes any of them, but a STATUS write of 0 and
`rvg_graphics_device_reset`, whose wait for the GPU work takes the decoder's contexts' lock, each
context's table read and the decoder's lock (its device caches'), each within 30 s; made inside
`raise_interrupt` they take none, as they wait for no GPU work there. `_mmio_write_taking` only
tries the claim and the decoder's locks. Besides the resets' above, the exception is
`raise_interrupt` inside `rvg_graphics_device_mmio_write_taking`, on the calling thread: it must not
wait for a lock the host holds while it calls that function. A control-ring download answered there
raises with no lock of the library's held. `rvg_graphics_device_read_display` and
`_display_frame_at` take none of them either: the host may call them holding its lock, though QEMU
calls `_display_frame_at` on a thread of its pool, so the GPU time is not spent under the BQL. QEMU
releases a frame under the BQL.

### The display thread

The cursor callbacks run on one serial executor per process (core's `SerialQueue`), made at the
first device whose host takes the cursor; a device drops its handle at the end of its
threads. Jobs run in the order they were queued, across devices. The library never waits for the
display thread, and its drop joins nothing, so a display callback may block, for example on QEMU's
BQL, and may call any function; the next display callback waits behind it.

### The main thread

A window's callbacks run one at a time across every window of the process, in the order the events
arrived, and never inside a call of the host's: on macOS on the process's main thread, where AppKit
runs, and on Linux and Windows on the library's own thread `reims-vgpu.ui`. On Linux and Windows
nothing of the library runs on or waits for the process's main thread, and what follows about the
run loop and the application is macOS's.
- **They must not block.** Until one returns, no window of the process takes input or redraws its
  frame. The main thread is the host's too: QEMU parks it in its run loop, and a callback that waits
  for something that thread would do never returns. QEMU's queue their event for its BQL and return.
- **The library never waits for the main thread.** A host may create its device on the main thread,
  before that thread runs its run loop, so a create or a release that waited for it would hang. A
  window opens once the main thread runs its run loop, and a release closes it without waiting.
- **What the library runs there.** Each window's opening, its mode and cursor changes, and its
  close are blocks the library posts to the main run loop, `CFRunLoopPerformBlock` in its common
  modes then `CFRunLoopWakeUp`, and they run in the order posted: under a plain `CFRunLoopRun`,
  under `[NSApp run]`, and while a window is resized live or a menu is open. The library never uses
  the main dispatch queue. The application's start is posted at the first window's attach, alone;
  when the host has made no `NSApplication`, it makes the library's own and calls `[NSApp run]`
  (`crates/reims-vgpu-window/src/native/macos/main_thread.rs`).
- **A main thread that never runs its run loop** opens no window. What was posted to it stays
  queued, never run and never released; it holds the window at most weakly, so the release still
  ends the window and runs its table's `destroy`.

### Callback tables and their destroys

Each table has one `destroy`, which runs when the last closure built from it goes
(`crates/reims-vgpu-c/src/table.rs`): for a table with functions, at the end of the object, where
the device drops the last of its closures; for one with none, at the host's release. The create
reads the config, its callbacks, the window config and the window's callbacks before either table
is the library's: a `struct_size` refusal of any of the four runs neither `destroy`, and every later
refusal runs both before it returns, the window's first. The release closes the window before it
lets the device go, so the window table's `destroy` runs first.

### Blocking and re-entry

- A device callback may block on the host's lock, as above; `raise_interrupt` inside
  `rvg_graphics_device_mmio_write_taking` or `rvg_graphics_device_doorbell_write` must not wait for
  a lock the host holds around that call.
  One that waits for a lock the host holds around the release of the process's last device holds
  that release up for 5 s, and the GPU device then stays for the process (section 1).
- A window callback must not block at all ("The main thread", above).
- No device callback may release its own device (the header's "May call").

## 6. Keeping the API whole

- **The header.** `cargo xtask header` regenerates `include/reims_vgpu.h` with cbindgen 0.29.4, and
  `--check`, part of `cargo xtask check`, fails when the committed header differs from cbindgen's
  output. A different cbindgen version is reported, not compared. The C API's
  `header_has_no_drift` test runs the same comparison when cbindgen 0.29.4 is installed.
- **The exports** (`tests/exports.rs`): every export is
  `#[unsafe(no_mangle)] pub [unsafe] extern "C" fn rvg_…` whose whole body is one call of
  `ffi::export`; no other function or function-pointer type of the product code has a C ABI, except
  the host's callback types, which are `extern "C-unwind"` for `ffi::host_call`'s catch; the header
  declares exactly the exports, and the dylib exports every one.
- **The C harness** (`tests/c_harness.rs`) builds `tests/c/harness.c` against the committed header
  with `-std=c11 -Wall -Wextra -Werror -pedantic`, links it to the crate's dylib and runs it, and
  checks that the header compiles alone as C++17 and, on macOS, as Objective-C.
- **QEMU** calls the API from `vendor/qemu/hw/display/reims-graphics-pci.c`, in the same repository:
  a change to the API lands with QEMU's side of it, and a boot checks them together ([qemu.md](qemu.md)).
