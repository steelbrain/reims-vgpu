# The API

This is the library's API, as a host uses it:
- the C API (`crates/reims-vgpu-c`), whose header cbindgen generates from the crate;
- the Rust API it wraps (`crates/reims-vgpu`).

Its objects are three devices:
- the reims-graphics device (PCI 1234:5247), the GPU our guest drivers (`guest/`) drive. QEMU's
  `reims-graphics-pci` (`vendor/qemu/hw/display/reims-graphics-pci.c`) is its host, in C
  ([qemu.md](qemu.md), "The reims-graphics device"). The device's wire protocol, what the guest
  sees, is [graphics-kext/design.md](graphics-kext/design.md);
- the Wi-Fi station (`rvg_station_*`), the host side of the reims-wlan device, whose guest driver
  is this repository's own kext (`guest/wlan`): it answers the guest's scans, joins and leaves on
  a radio (`crates/reims-vgpu-wireless`'s `station` module), a Linux host's own through its
  NetworkManager, a Windows host's through its Native Wifi API, or one with made-up networks.
  QEMU's `reims-wlan` (`vendor/qemu/hw/net/reims-wlan.c`) is its host: it works the device's rings,
  and carries the frames on its own network backend;
- AWDL (`rvg_awdl_*`), Apple's direct Wi-Fi link, which AirDrop goes over: the host side of the
  reims-wlan device's second part. The guest's macOS runs the link, and this carries out what it
  asks of its Wi-Fi card (`crates/reims-vgpu-wireless`'s `awdl` module, over
  `crates/reims-vgpu-awdl`) on a radio that a service on the host has: a Linux host's own Wi-Fi card
  (`crates/reims-vgpu-awdl-radio`), or for tests a made-up air, which guests share over its socket.
  QEMU's `reims-wlan` is its host too, and passes the guest's frames to it rather than to a network
  backend. A frame it has no room for stays in the guest's ring until its next `wake`, so a full
  link holds the guest's TCP back and loses nothing;
- the Bluetooth controller model (`rvg_bluetooth_device_*`), the controller of a USB Bluetooth
  adapter that the guest's own Bluetooth stack drives, with the controller's answers given by the
  library (`crates/reims-vgpu-wireless`'s `bluetooth` module). Where the host gives
  `bytes_waiting` and the Bluetooth sharing arbiter runs (`crates/reims-vgpu-bt-arbiter`), the
  model links to it, and the guest's Bluetooth reaches the host's own adapter through it. QEMU's
  `usb-reims-bt` (`vendor/qemu/hw/usb/dev-reims-bt.c`), the adapter's USB side, is its host.

The header, `crates/reims-vgpu-c/include/reims_vgpu.h`, is the C API's specification: each
function's comment says what it does, refuses, waits for and calls back, and each callback's type
the thread it arrives on, its order and what it may call. A host is compiled against it, and `cargo
xtask header --check` holds it equal to the code. This page has what no one comment holds: the rules
that go across them, the lines the library writes, and its settings. The C API has no Objective-C
types, dispatch queues or blocks, and takes no Metal object from the host.

## 1. Principles

### The layers

| layer | crate | what it is |
|---|---|---|
| core | `reims-vgpu-vulkan`'s `core` | the platform traits, the runtime (threads, queues, holds), raises and deaths, the display's present pipeline, guest memory and the fake platform the tests run on |
| platform | `reims-vgpu-vulkan` | core's `Platform`: `RtPlatform`, over metal2vulkan-runtime, on the host's Vulkan driver on Linux and Windows, and on macOS on Mesa's KosmicKrisp |
| window | `reims-vgpu-window` | a display's own window (AppKit's on macOS, SDL3's on Linux and Windows), its input and the host's screens; it knows nothing of devices |
| device | `reims-vgpu-graphics` | the wire: the records, rings and registers the guest and the host share, and the C header the guest's kexts and the option ROM compile |
| Wi-Fi station | `reims-vgpu-wireless`'s `station` | the host side of the reims-wlan device: its wire, and the C headers its guest driver and QEMU compile, what the guest and the host's radio agree on, and the radio; one thread of the station's waits for the end of a leave's hold ("The guest's Wi-Fi and the host's"), the made-up radio has one, and the host's (`station::network_manager`, Linux) two, one of which reads the system bus; it has no Rust API layer, and the C API wraps it directly |
| Bluetooth device | `reims-vgpu-wireless`'s `bluetooth` | the Bluetooth controller model: the framing of the guest's H4 packets and the controller's answers to the commands among them, and its link to the Bluetooth sharing arbiter; its threads are the link's and the one that ends the inquiries it runs itself, and each calls its one callback, `bytes_waiting`; it has no Rust API layer, and the C API wraps it directly |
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
| `RvgStation` | `rvg_station_create` | `rvg_station_release` | the release waits for a `wake` under way; its own thread and its radio's end by themselves, and call nothing of the host's again |
| `RvgAwdl` | `rvg_awdl_create` | `rvg_awdl_release` | it goes off the air, and the release waits for a `wake` under way; its threads end by themselves, and call nothing of the host's again |
| `RvgBluetoothDevice` | `rvg_bluetooth_device_create` | `rvg_bluetooth_device_release` | the release lets its link to the arbiter go and waits for its threads, which end at once |

- **One reference.** The host owns exactly one reference to a device; there is no retain.
- **NULL.** A release of NULL does nothing. Elsewhere a NULL handle is `RVG_ERR_INVALID_ARGUMENT`
  where the function returns an `RvgStatus`, and ends the process where it does not.
- **A refusal's reason.** `rvg_graphics_device_quiesce` and the three
  `rvg_graphics_device_snapshot_*` calls that answer a status take a `why` of `why_length` bytes,
  which a refusal fills with its reason in words, for the host to show its user, and any other
  answer with the empty string: UTF-8 with its NUL, cut to the room and to `RVG_WHY_LENGTH`, 1024
  bytes. It is for people, not to be parsed: its words change between builds. It names nothing the
  guest does (no app, file or label), only counts, kinds, numbers and addresses. NULL takes none.
- **Configs are borrowed** for the call, and everything they point to: the library copies what it
  keeps. There are no descriptor objects and no setters.

### Configs and `struct_size`

Every struct the host fills in, and every struct the library hands out, starts with
`uint32_t struct_size` (`crates/reims-vgpu-c/src/sized.rs`).

- **A struct the host writes:** a `struct_size` that is not the library's is
  `RVG_ERR_INVALID_ARGUMENT`. The API's one host, QEMU, is built with the header of the library it
  links, from the same tree, so there are no older versions of a struct to read.
- **A window's ratio** whose step is more than `RVG_WINDOW_RATIO_STEP_MAX` (256) pixels either way
  is `RVG_ERR_INVALID_ARGUMENT` at `rvg_graphics_device_create`.
- **A struct the library writes** (`RvgCursorGlyph`, `RvgWindowScroll`) carries its size too.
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
| 1 | `RVG_ERR_INVALID_ARGUMENT` | a NULL handle, config or out-pointer where one is needed, a `struct_size` other than the library's, or a value outside the range its field's or function's comment gives; a snapshot that is none, or is of another GPU, driver, build or VM |
| 3 | `RVG_ERR_METAL` | the platform refused the display's texture or buffer, its draw or its copy (`rvg_graphics_device_display_frame_at`) |
| 4 | `RVG_ERR_GPU` | the call's GPU work ended with an error |
| 5 | `RVG_ERR_HOST_RESOURCES` | the host refused the memory, a pipe, a thread, a GPU device or an import the call needs; or a save, a load or their quiesce is refused for now, with its reason in `why` |

`rvg_graphics_device_create` reads, in order, the config, its callbacks, its window config and the
window's callbacks, each display window's config and callbacks from display 1 on (where the
window is given and the count is one the device takes), then the memory map and the files behind
its ranges. The struct checks
(`INVALID_ARGUMENT`) come first and touch nothing. The files are refused when given
without a map, then, range by range from the first, for an `fd` below -1, for `flags` other than 0,
and, for an `fd` of 0 or more, for a file `fstat` cannot read, a file holding fewer than `offset`
plus the range's length bytes, and an `offset` that is not a multiple of the host's page size. Each
refusal logs a line saying which, and no file is duplicated until every entry has passed.

The memory map's host memory stays mapped, and is not unmapped, mapped anew or discarded, until
the process exits, past the device's release: the host GPU's runtime frees the device's imports of
the guest's pages (an app's no-copy memory) on a thread of its own once
no GPU work uses them, which can be after the release returns, and Vulkan leaves undefined an
import whose memory is unmapped under it. QEMU keeps the guest's RAM mapped until it exits (the
machine holds its memory backend), and the VMs reims-ctl makes neither discard nor replace the
guest's RAM while they run: they have no balloon, free page reporting, virtio-mem or memory
hot-unplug, and their RAM is a shared mapping, which KSM does not merge.

### Thread safety

- Every function may be called from any thread, on the same handle from several threads at once,
  the vCPU's included. A handle must not be used during or after its release.
- **Calling back.** A function that calls a callback on the calling thread says so in its comment;
  no other function does.
- **Waiting.** No function waits for the display thread or the main thread. Five wait for a
  graphics device's threads:
  - the release of the process's last graphics device, at most 5 s, and `rvg_quiesce_for_exit`, at
    most its bound ("The process's exit");
  - `rvg_graphics_device_quiesce` and `rvg_graphics_device_snapshot_save`, for the guest's work
    under way, at most 5 s, and its compiles, at most 10 s, then refused;
  - a reset, a STATUS write of 0 or `rvg_graphics_device_reset`. It waits for the queue walks begun
    before it and for every command buffer committed to the host's GPU before it, so none of the
    guest's work from before the reset writes the guest's memory after it, as a GPU's reset stops
    its DMA: 30 s for the walks and for the decoder's locks, and for the GPU's work 30 s with none
    of it completing, 10 min at most in all, a pipeline compile's helper's time cap. Past those the
    process ends ("Deaths"). Its waits take locks the library may hold around a `raise_interrupt`,
    so no `raise_interrupt` may wait for a lock the host holds around a reset (section 5, "The locks
    around `raise_interrupt`"). Called inside `raise_interrupt` it waits for none of it, the one
    reset without that wait. The header's comment of `rvg_graphics_device_reset` has it whole.

### What may be called inside a callback

| inside | may call |
|---|---|
| `raise_interrupt` | `rvg_status_message` and the `rvg_graphics_device_*` functions, except the release of its own device |
| `route_doorbell`, `guest_sets_clock` | nothing |
| `cursor_glyph`, `cursor_show`, `cursor_move` | every function: the library never waits for the display thread |
| a window callback (`pointer`, `key`, `close`, `scroll`, `resume`) | every function; it must not block (section 5) |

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
- a reset whose waits ran out ("Waiting"): a GPU no driver recovered, since the drivers end hung
  work well within that as a lost device, whose command buffers the platform then completes, failed.
  One command buffer that runs longer than 30 s on a driver that never ends it is a stuck GPU to the
  reset ([known-issues.md](known-issues.md));
- the machine's reset (`rvg_graphics_device_reset`) of a device whose GPU is lost: the guest would
  start again with nothing to draw it, and nothing of it runs at that moment.

Every export is `extern "C"`: nothing unwinds out of one into the host
(`crates/reims-vgpu-c/src/ffi.rs`).

### The process's exit

No GPU device may be live as the process exits, and no thread of the library's may be in the GPU's
driver then. On NVIDIA's proprietary driver an exit with a device live can end with `SIGSEGV` inside
the driver's own exit handler, which tears its SPIR-V compiler down while a worker thread of the
driver's still runs in it: on an RTX 3090, 6 of 80 exits right after the device's check of textures
over host pages, none with the device let go of first. metal2vulkan-runtime supports an `exit` with
a device live on no device (its README, "Quiesce and exit"). So the release of the process's last
graphics device lets go of the GPU device, and a host's last call before it exits is
`rvg_quiesce_for_exit`, which answers whether it may call `exit` or ends with `_exit`; the header's
comments of the two say what each waits for. What QEMU does with them is [qemu.md](qemu.md),
"QEMU's quit".

A device's create also registers an exit handler of the library's
(`reims_vgpu_vulkan::exit_gate`). As the process exits, it waits for the library's work in progress
on other threads than the exiting one, at most 2 s, or 60 s while a pipeline compile is among it.
Work that would begin once it ran parks its thread for good instead, so none runs beside the GPU
driver's destructors. The host does nothing for it.

A create refused once the GPU device is open lets go of it the same way as the last release, where
no graphics device lives, as the host has no device to release and QEMU then exits.

### Who writes the lines

A thread of the library's (`reims-vgpu.log`) writes every line on stderr, in the order the lines
were given to it, so no thread of the host's or the guest's ever waits for the file stderr is
(the Vulkan crate's `core::logging`, `writer`). Up to 10 MiB of lines wait in memory; past 8 MiB
debug and trace lines are left out first, and a line says how many were. The library's own ends of
the process (a death, a panic), its hook at `exit` and an `rvg_quiesce_for_exit` that answers false
write what waits before they go on, for 2 s at most. A lost device's report is written before the
thread that gives it goes on. In a DLL on Windows the hook runs once the system ended the process's
other threads, and the thread that is left writes what waits itself, waiting for nothing. A process
that ends in any other way, by a signal or by an `abort` or `_exit` of the host's, loses the lines
that wait then.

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
degradation is logged once per boot, then counted"), at each reset of a device and at the process's
exit, again as they change (on a thread of its own, which the process's first device starts, which
lives as long as the process, and which looks once a minute: lines that hold a new kind are written
at the next look, ones whose counts alone grew ten minutes after the last; so the log of a host
killed or crashed has every kind counted up to a minute before, with a count at most ten minutes
old; the look also writes a line of the frames each window showed late since the look before, where one
was 50 ms late or many were a little, as `rvg_quiesce_for_exit` does), and when the host asks:
`rvg_write_counts`, on any thread, gives them to the log's writer before it returns, where they
changed since the library last wrote them, and the writer's thread puts them on stderr then, so the
caller waits for no disk. It takes no handle, since the counts are the process's, and waits for no
thread of the library's. QEMU calls it, under the BQL, when its device's `x-write-counts` property
is set to true over QMP, which `reims-ctl report` does on a running VM before it zips QEMU's log, so
the zip has the counts as of the report. Each call also writes the library's build line,
`reims-vgpu: build <commit> on metal2vulkan <commit>`, the lines of each window's late frames
([conventions.md](conventions.md), "The late frames"), and, where the call before it was 2 to 60 s
earlier, the pacing line of the span between them ([conventions.md](conventions.md), "The pacing
line"), for which it reads each of the process's threads' CPU time; `reims-ctl report` calls it
twice, 10 s apart.

### The GPU check

`rvg_check_gpu` tells whether the host's GPU and its driver answer right: some thirty small pieces
of work whose every answer is known, on the platform a device runs on and the GPU the library picks
for the process. SPIR-V of our own that loops over a load after its own store, kernels with atomics,
threadgroup memory, two dispatches in order and a store after branches, a noisy and a flat picture
in each kind of texture, a photo-sized picture written as a buffer and read as the texture over it,
and the other way round, draws with depth, blending and a resolve, half-precision arithmetic of the
kinds an app icon's drawing is made of, H.264 and HEVC streams of ours through the video decoder a
VM takes, each picture read back in every way a guest reads one, and a surface through the display's
own draw. It writes the library's build, the GPU and its driver, its memory's heaps and types, then
a line a check, on stdout:

```
compute-atomics: right (2 ms)
texture-bc7: wrong: noise, tiled, copied out: 3 of 16384 words, first at 512: expected 0xff201008, got 0x00000000; right: noise, tiled, in a kernel (11 ms)
draw-reads-its-target: not run: the pipeline of add_fragment was refused (0 ms)
```

`texture-over-imported-buffer` only says what it finds, for whoever looks into a wrong
`texture-over-large-buffer`, and counts neither as right nor as wrong. A check's name is written
before the check runs, so one that crashes the process or hangs is the last name there. No check
starts once the ones before it took 60 s, and the first to lose the device ends the run. The
photo-sized picture's takes 447 MiB of the GPU's memory for its time, and doesn't run where the
process may hold less than twice that. The checks are in `reims-vgpu`'s `graphics::gpu_check`. A
host calls it in a process of its own, with a limit on its time: QEMU does for
`-object reims-gpu-check,id=check`, before it makes a machine, and exits (0 where every check that
ran was right, else 1). `reims-ctl report` runs the VM's QEMU so and puts what it wrote into the
zip's gpu-check.txt.

### The GPU's line

As the library chooses its GPU it says so once, at info (`reims_vgpu_vulkan::device_choice`):
`the library's GPU is Vulkan device <n>, <name>: <why>`. reims-ctl has it logged with a VM's logs
off too, and `show` and the interfaces' details name that GPU where a VM's is automatic.

Where the host's user's selection variables (`MESA_VK_DEVICE_SELECT` and its kin, which reims-ctl
sets for a VM whose GPU is picked) name a GPU and none names one the library can use, the library
opens the one it would with none of them set and warns, once as it chooses:
`not the GPU asked for: <vendor:device or pci-address> was not found, so the VM runs on <name>`
(`reims-vgpu-vulkan`'s `device_choice`). Where the device it opens is a CPU implementation, by the
type Vulkan reports, it warns once:
`drawing on the CPU, which is very slow: the VM runs on <name>`. reims-ctl's start, `show` and the
interface's details read both in QEMU's log and say which GPU the VM is on, or that it is on none.

Where the helper process that compiles a large kernel finds another graphics driver than the one the
library has loaded, as after an update of the driver under a running VM, the compile fails and the
library warns, once a boot: `the graphics driver on this computer seems to have been updated while
the VM ran, so heavy GPU work in it fails: shut the VM down and start it again`. reims-ctl's `show`,
interface and report tell it while the VM runs.

### The window's lines

Each display's window writes one line on stderr, in one write, once it is known whether it shows,
and another where it stops after that (`reims-vgpu-window`'s `told`):
- `reims-vgpu: window shown: display <n>` at its first frame presented. On Wayland a window is
  mapped only once a frame is presented to it, so a window without this line never appeared;
- `reims-vgpu: no window: display <n>'s window stays empty: <why>` where it draws no more before
  a frame: its swapchain was not made, or ended again and again, or the GPU's device was lost;
- `reims-vgpu: window stopped: display <n>: <why>; it keeps its last frame, and the VM runs on`
  where it draws no more after its first frame: the GPU's device was lost;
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
the first window opens, of a window made for the question and never shown, as the swapchain asks of
a window's surface), no window opens, and the process writes `reims-vgpu: no window: this GPU cannot
show a window on this desktop: ...` once (`reims-vgpu-window`'s `winsys`). Where the session has
neither a Wayland compositor nor an X server, no window opens either, and the process writes
`reims-vgpu: no window: there is no desktop here to show a window on: ...` once: SDL's own pick
there, its KMS/DRM driver, would open a window that stays empty. On Linux and Windows, where SDL's
own start of its video fails, no window opens, and the process writes `reims-vgpu: no window: SDL's
video did not start, so no window opens: <SDL's error>` once; no window's line follows that it has
not opened. On Linux, where the Wayland compositor ends under the windows, the VM runs on without
them, and the process writes `reims-vgpu: no window: the desktop this VM's window was on has ended;
...` once. Where the GPU does not present to the compositor's window, each no-window line ends with
`; the desktop is drawn on DRM node <major>:<minor>`, the GPU the compositor composites on as its
dma-buf feedback names it, which can show a window there. Where the GPU presents to the compositor,
the windows open through Wayland, or where it can show each frame in turn alone, or the compositor
draws no title bars, through SDL's own pick (Wayland, or XWayland where the compositor has no
fifo-v1); where it does not, the windows open through X11. These lines are written whatever
`REIMS_VGPU_LOG` says. reims-ctl's start reads them from QEMU's log, and says a VM's window is open
only after the first; while the VM runs on, its `show` and its pane say where the window stopped or
its desktop ended, and what brings the picture back. For a VM without a window they say that the GPU
was lost, from the platform's own line of it (`...: every command buffer fails from here on, ...`).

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

Two more say whether macOS's clock was set, each time the VM comes back from a suspend or a stop, or
the host from its sleep ([graphics-kext/design.md](graphics-kext/design.md), "The resume"):
- `reims-vgpu: guest clock set: <why>` where the guest's graphics driver had macOS's kernel set it;
- `reims-vgpu: guest clock not set: <why>` where it found no way to, so the clock may be behind.

A guest whose kexts and bundle are the host's build gets none of the first three. reims-ctl reads
them from QEMU's log, and says what to do in its start's output, its `show` and its pane.

### The reset's lines

A reset (a STATUS write of 0 or `rvg_graphics_device_reset`) that still waits 2 s on for the GPU
work committed before it ("Waiting", section 1) writes a line on stderr, in one write and whatever
`REIMS_VGPU_LOG` says, and another once it has waited that work out:
- `reims-vgpu: reset waiting: for the GPU work committed before it, <n> command buffers, 2 s on`;
- `reims-vgpu: reset waited: <s> s for the GPU work committed before it`.

QEMU holds the BQL around the reset, so the guest is held meanwhile. reims-ctl's interface reads
the lines from QEMU's log, and says while a VM's reset waits for the GPU. A reset that ends the
process writes its fatal line in place of the second (section 1, "Deaths").

### The guest's Wi-Fi and the host's

The Wi-Fi station's guest shares the one connection the host's radio has. The guest is told of it as
its Wi-Fi comes on and at each change, whoever made it, and a join of the guest's is the host's: the
host stays on that network after the guest turned its Wi-Fi off or the VM ended. While the host
has a connection it made itself, a request to join another network fails with
`RWL_JOIN_FAILED_OTHER`. A request for the current network still succeeds and leaves it with the host.

A join is over for the guest once the network has let the host in, while the host may still wait for
its own address: the guest has its address from the VM's network at once, and reaches the internet
once the host does. A Linux host that gets no address there leaves the network after NetworkManager's
45 s, and the guest is told that the link ended. Until a connection to that network stands once, or
the guest leaves a network, a later join of it is told only once the host has an address.

macOS leaves a network where a person disconnects from it, but may do so as it sleeps, shuts down or
changes networks too. What `rvg_station_request` does with a leave goes by whose the connection is:

- where the host made it, the guest alone loses sight of it, until its Wi-Fi comes on again, it joins
  that network or the host's connection changes;
- where the guest joined the network, the host's connection ends too, 2 s later: the guest's Wi-Fi
  going off, a join or `rvg_station_reset` within that time keeps it. The host then stays off every
  network until somebody joins one;
- while a join of the guest's runs, that join alone ends, and the host goes back to the connection it
  had before.

The 2 s end as the host takes events: the station calls `wake` then, where no event may wait, and
the next `rvg_station_next_event` ends the connection. So the host takes events at each `wake`, and
only while the VM runs. A VM that was paused at that time gets the 2 s again once it runs, and in the
10 s after a guest took no event for 30 s, as one that was paused, a leave only takes the connection
out of its sight: macOS leaves a network by itself where it heard nothing of the link for 60 s.

The guest's driver says once a boot whether it knows the guest's macOS and has started
(`RWL_REG_DRIVER`), and QEMU passes that on with `rvg_station_driver`. It is a line in the log, by
which reims-ctl says why a VM has no Wi-Fi, and changes nothing else. A reset of the machine takes the
word back: QEMU passes on 0.

### The guest's Shared pool

The header's `pool_physical_address`, `pool_host_memory`, `pool_add` and `pool_remove` say how a
host gives the pool its addresses and maps its blocks, and [qemu.md](qemu.md), "The guest's Shared
pool", what QEMU does. The range the device takes is as many bytes as its GPU's memory heaps hold,
every heap summed, at most the guest's RAM:
- **The heaps' sizes, every heap.** Shared blocks come from the heap of the first memory type with
  `HOST_VISIBLE` and `HOST_CACHED` that a buffer of the device's usage can use, but a heap's size is
  how the driver accounts for memory, not the most it allocates: RADV splits the memory an APU's GPU
  can use into that type's heap, a third of it (5.52 of 16.57 GiB on a 780M, measured with
  `vulkaninfo`), and a device-local heap over the same memory, and the runtime takes Shared blocks
  until the driver refuses one.
- **Not `VK_EXT_memory_budget`'s budgets.** The range is address space the guest keeps for the VM's
  life, and a budget moves with what other processes hold; RAM is bounded at each block's take.
- **At most the guest's RAM.** A driver may hand out host-visible memory past what the host can
  spare (docs/accuracy-ledger.md, "The guest's host-memory bound").

The device logs the range, the addresses it was given, the heaps' total, the guest's RAM and the
form of its blocks once, at its creation. One with no pool logs a warning there instead that says
why (`pool: the guest has no Shared pool: ...`). A later take of host memory the GPU refuses is
counted (`pool-host-memory-refused`).

### The scanout's watch

A display's window draws the guest's scanout again at a refresh only where the host's dirty log says
the guest wrote it since it last drew, and at most 60 times a second (`scanout_written`, whose
comment in the header says when a watch runs and what the host answers). The scanout shows at boot
until the guest's accelerator first presents, and for the whole session where WindowServer
composites in software (x86-64 Recovery and the installer). Without the log the window would read
all of it at every refresh, 29.7 MB at 3648 x 2038, which on a discrete GPU is a copy into its own
memory each time. A host that cannot tell answers true at every ask. The 60 a second bound what that
costs: at 3840 x 2160 about 2 GB a second, where a 240 Hz screen's refreshes made about 7.6 GB. A
write found in a sixtieth of a second that drew already stays owed to the next, so it shows at most
a sixtieth late. The guest sees none of it (`reims-vgpu-graphics`'s `device::tests::redraws`). How
QEMU keeps the log is [qemu.md](qemu.md), "BAR 2".

### Holding the guest

An app gives the GPU memory of its own, as a buffer made with no copy. On a Windows host and on a
Mac that memory goes to the GPU by its pointer, and two steps on the way write bytes of it back as
they found them: Windows' kernel, the first byte of each page as the driver imports it, and on a GPU
that shares the CPU's memory the runtime, a texture's bytes as it lays the texture over them. A write
of the app's in between would be lost. So the library asks the host to stop the guest's vCPUs
meanwhile (`guest_hold`, whose comment in the header says when, on which threads and what it may wait
for), once for each import and once for each texture. The guest runs as long between two holds as the
one before lasted, up to 16 ms, unless a hold's turn has not come within 50 ms. Its clocks show a
short hold, and QEMU's accelerator can have them leave out one from 50 ms on (`vcpu-gate.h`).
The holds, their time and the longest are counted (`guest-holds`, `guest-held-us`,
`guest-held-most-us`, and `guest-held-long` for those over 4 ms, `guest-holds-most-a-second` and
`guest-held-most-a-second-us` for the second with the most;
`crates/reims-vgpu-vulkan/src/guest_hold.rs`).

On a host that gives no `guest_hold` (QEMU under KVM and TCG) the guest runs on, and each such step
is counted, the first with a line in the log (`guest-not-held`). Where one answers false for 300 ms
(`guest-holds-refused`), an import on Windows is a copy instead, which writes nothing back; a
texture is laid over memory already imported with the guest running, counted as above. QEMU lets the
guest run on where a vCPU waited too long for a hold's end, 5 s for an x86-64 guest and 90 ms on a
Mac, and its answer at that end says so: a write may be lost by then, which nothing can find
afterwards, and it is counted and logged (`guest-holds-ran-out`). On Linux the import itself writes
nothing back, and memory that goes to the GPU as a dma-buf has nothing written back by the texture's
make either.

## 2. The C header

The C API's tests compile the header as C11, as C++17 and, on macOS, as Objective-C.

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
  and macOS take a file.
- **The route function** (`route_doorbell`) keeps its form. A device on Windows never calls it: with
  no kernel `ioeventfd` on the host, it makes no bell to route a queue's doorbell into.

### Settings and the environment

Everything a host can set that shapes what the library does, beside the guest's own input:
- **The config**: the device's callbacks, how many displays it has (1 to 4), each display's window
  (its callbacks and the mode it opens at), or with no window the mode its displays offer
  (`headless_mode_width` and `_height`, or each display's own in `headless_modes`, at 60 Hz: no host
  screen shows them to set the rate. A host that shows them in windows of its own sets another
  mode and rate while the device runs, `rvg_graphics_device_set_headless_mode` and
  `rvg_graphics_device_set_headless_refresh`), the guest's RAM with the files behind it, through
  which the GPU reaches an app's no-copy memory in the guest's own pages and, on a host GPU that
  shares the CPU's memory, set the device's `recommendedMaxWorkingSetSize` (three quarters of that
  RAM, at most the host GPU's answer), the guest's architecture, which the device's
  `isFramebufferReadSupported` follows: the host GPU's answer for an arm64 guest, no for an x86-64
  one, and the memory the device's region lies in (`region_memory`), for a host that cannot map the
  library's into the guest. Zero is every field's default (section 1): an x86-64 guest, and a
  region the library makes.
- **The environment.** The library reads these once per process; an unset or unparsable value is
  the default.

  | variable | what it does |
  |---|---|
  | `REIMS_VGPU_LOG` | the library's log lines to stderr, filtered by a level and `target=level` pairs (core's `logging`); unset, nowhere |
  | `REIMS_VGPU_WINDOW_SCREENS`, `_BORDERLESS` | a window's screen, whose refresh rate is the rate of the mode its display offers, and its style (`reims-vgpu-window`) |
  | `REIMS_VGPU_WINDOW_REFRESH_RATE` | a refresh rate in hertz, above 0 and at most 1000, such as `60` or `59.94`: every window's display offers the guest each of its sizes at that one rate alone, titled or borderless, lowered to its screen's rate where that is lower, with a warning in the log; unset, the screen's rates as above (`reims-vgpu-window`). A headless display is at 60 Hz until the host sets it another rate |
  | `REIMS_VGPU_WINDOW_HOST_DRAG_URL`, `_TOKEN` | the live host-drag endpoint of a window on a Windows host, an X server or a Wayland compositor: the literal loopback URL `http://127.0.0.1:<port>/<path>` where its own drop target, OLE's, XDND's or `wl_data_device`'s, reports enter (with the dragged host paths), over, leave and drop as JSON, and the bearer token those reports carry, or none. An answer other than 2xx to an enter refuses the drag, and the host shows that the files cannot drop there. The host is told of a copy as the files drop, without a wait for the launcher; the drop's answer names the effect (`copy`, `move`, `link` or `none`), which goes to the log alone. On an X server the window speaks XDND 5, and with sources of version 3 up, and asks for `text/uri-list` as the drag comes over it: the local, absolute `file://` paths alone, and a drag of none or of more than 64 is refused. On Wayland the window accepts `text/uri-list` and copy actions on its own `wl_data_device` and reads it at enter over a pipe while the drag is held: the local, absolute `file://` paths alone, and a drag of none or of more than 64 is refused. Where the compositor gives a drag to the client's first data device alone, which is SDL's (KWin before Plasma 6.7), the endpoint hears of it only as it drops, an enter and the drop at once. Any other URL leaves it off; unset, off, and a window takes no files, as on macOS (`reims-vgpu-window`) |
  | `REIMS_VGPU_WINDOW_DRAG_OUT_DIR` | a hook for launchers on a Windows host, an X server or a Wayland compositor: the full path of a directory where a launcher stages files and folders that are being dragged in the guest and writes a request, for the window to hand them to the host's own drag as the guest's reaches an edge of its desktop. The drag is a copy, on Windows OLE's (`CF_HDROP`), on an X server XDND's (`text/uri-list`) and on Wayland a `wl_data_source` (`text/uri-list`) started from the window's surface with the left pointer press serial, its events arriving over later UI passes. A folder goes out whole with its tree, no links, at most 64 top-level items and 4096 entries, 16 GiB together. The format is `crates/reims-vgpu-window/src/drag_out.rs`'s. Nothing in this repository writes requests, QEMU and reims-ctl included, so without a launcher that does the variable does nothing. Whatever can write to the directory can have its files dragged out; on Windows every regular file is marked as from the internet. A target may still read them after `dropped`, so a launcher keeps them a while. Unset, or on macOS, off; on a compositor with no `wl_data_device_manager` of version 3 a request is answered `cancelled` (`reims-vgpu-window`) |
  | `REIMS_VGPU_BLUETOOTH_SETS` | read as each Bluetooth device is made: `1` says that its guest uses LE Extended Advertising's advertising sets (`reims-vgpu-wireless`'s `sharing`): the sharing service tells such a guest alone that the host's adapter has them. reims-ctl sets it where it gave the guest's macOS the boot argument that has it use them, and only there: with one and not the other macOS neither advertises nor scans over LE, or does as without both |
  | `MESA_VK_DEVICE_SELECT`, `DRI_PRIME`, `VK_LOADER_DEVICE_SELECT` | the Vulkan platform: which of the host's GPUs the library opens: the one the first variable to name a usable GPU names, by its IDs or its PCI address (the Vulkan crate's `device_choice`, which says what it opens where none names one). Mesa's device-select layer and the Vulkan loader read them too |
  | `REIMS_VGPU_TRACE` | the Vulkan platform, a diagnostic for profiling: a timeline of the device's work, a line per event, written to the file it names (core's `trace`) |
  | `REIMS_VGPU_RECORD` | the Vulkan platform, a diagnostic for replay: every call core makes of the platform, the guest's presents as the display shows them, each device's identity as the stream first names it and again at the start of each later segment (`m2v.deviceIdentity` on the device, answering its `name` and `hasUnifiedMemory`), the host memory each command buffer reaches as it changes, the bytes a no-copy `Managed` buffer's create copies into the device's own copy where the device keeps two (its `hasUnifiedMemory` NO), each buffer's escape at its make (`m2v.bufferEscaped` on the buffer, `[0]`, a read of its `gpuAddress`, where a player stops, typed, at a later write that holds an address in the buffer), and each acquire of what another API wrote into a buffer's exported memory (`m2v.externalWriteDone` on the buffer, no arguments, as the call returns: the host's video once a picture is in a surface's device cache, before the session's signal that lets a command buffer read it), and each exported surface the host's video lands its pictures in, as the replay format's (`m2v.newExportedSurface` on the device, `[handle, pitchMultiple, startMultiple, planes]`, its result the surface; `m2v.surfacePlane` on the surface for each plane's texture, `[plane]`; `m2v.exportSurface` on the surface at each export; `m2v.surfaceWritesDone` on the surface at each picture landed, `[planes]` nil, the stream holding none of its bytes; and the surface's `release`), written as a replay stream (metal2vulkan's format version 2) into the directory it names, the libraries and those bytes into a `blobs` directory beside it, and its counts every few seconds into `<pid>.stats.txt`, which names the recorder's build first: the commit the library was built from (`recorder_commit`, which `cargo xtask dist` stamps, else `unknown`), the device's own display library, which the stream records as `newLibraryWithSource:options:error:` on the device with no arguments, by the hex of its SHA-256 and its length (`display_library`), and a `recorder_fix` line for each change to what a stream holds that it carries (the crate's `recorder`). The stream holds the guest's data: it stays on the host that made it |
  | `REIMS_VGPU_REFUSED_AIR_DIR` | the Vulkan platform, a diagnostic: for each pipeline state the translator refused, and each the runtime refused as reading what a draw or a dispatch does not supply yet, the metallib of each of its stages' functions and of each function they link, once per library, a line naming the creator, the functions and the refusal, and a record of the state's function-constant values, linked functions and descriptor fields; and the bytes of each library refused at its create, once, with a line naming their length and the refusal; written into `air-<pid>` in the directory it names (`rt_platform::diag`). It holds the guest's data: it stays on the host that made it, and is never written to the log |

  These change what the guest or host observes: the GPU selection
  variables, as the GPU they pick answers the device's every query; `REIMS_VGPU_WINDOW_SCREENS`,
  as its screen's rate is the offered mode's; `REIMS_VGPU_WINDOW_BORDERLESS`, as a borderless
  window's display offers the rates the screen it fills lists below its own;
  `REIMS_VGPU_WINDOW_REFRESH_RATE`, as a display then offers that one rate alone;
  `REIMS_VGPU_WINDOW_DRAG_OUT_DIR`, as the guest gets Escape and its button's up where the host's
  drag takes its own over; and `REIMS_VGPU_BLUETOOTH_SETS`, as above.

### cbindgen

`crates/reims-vgpu-c/cbindgen.toml`: language C, `c99` doc style, `cpp_compat`,
`sort_by = "None"`, `parse_deps = false`; its `header` preamble states the rules; functions come in
the order cbindgen parses them, the order of `lib.rs`'s public modules. On the Rust side the codes
are `pub type RvgStatus = u32` and `pub const` items, so a host's out-of-range value is never a
Rust enum; the handle is a Rust struct cbindgen emits as opaque; the configs are `#[repr(C)]`.

### Shared clipboard

Zero in `RvgGraphicsDeviceConfig.clipboard_disabled` allows sharing. One
disables it. `rvg_graphics_device_set_clipboard_enabled` takes 0 to disable
sharing or 1 to enable it for all windows of a device.
`rvg_graphics_device_clipboard_enabled` reports this policy independently
of keyboard focus and guest capability. The host applies the current
setting before resuming a VM. The snapshot carries no clipboard policy.

## 3. The Rust API (`reims-vgpu`)

`reims-vgpu` is the device; the C API wraps it one to one. Its rustdoc is the reference:
- `GraphicsDevice<P = DefaultPlatform>`, made by `GraphicsDevice::new(GraphicsConfig)` on the
  default platform (`RtPlatform`, over metal2vulkan-runtime) or `with_platform`, so its
  forwarding is unit-tested on core's fake platform;
- `GraphicsConfig`: `GraphicsCallbacks` (closures, `Arc<dyn Fn … + Send + Sync>`, each optional),
  an optional `WindowConfig`, the display count and the windows of displays 1 and up, an optional
  `MemoryMap` with its `MemoryFile`s, and the guest's `GuestArch` (`X86_64`, the default, or
  `Arm64`); `GraphicsDevice::display_frame_at` (whose `DisplayFrame` holds the frame's memory) and
  `cursor_position` name a display, and `display_count` answers how many there are;
- `Error`: `InvalidArgument`, `Metal`, `Gpu`, `HostResources`, the C API's statuses;
- the host video types (`GraphicsVideo`, `PlanePages`, `VideoDecode`, `VideoPlane`), through which
  the device's video decodes reach the host's decoders ([video/](video/)).

Every public method runs as an entry (`crates/reims-vgpu/src/entry.rs`): an autorelease pool of its
own, so what Metal autoreleased on the host's thread goes before it returns. The library logs
through the `log` crate; a Rust host installs its own logger.

## 4. The functions

Each function's comment in the header says what it calls back, on which thread, and what it waits
for.

## 5. Callbacks and threads

### Where each callback arrives

Each callback type's comment in the header names the threads it arrives on, what it is serialized
with and what it may call. Across the callbacks:
- the cursor's callbacks of every device come one at a time, on the display thread, and every
  window's one at a time, on the window's thread; the others may come at once.

Threads are named `reims-vgpu.<role>`: those the header names, `reims-vgpu.display` (the display
thread), `reims-vgpu.window` (a window's drawing thread), `reims-vgpu.ui` (on Linux and Windows, the
thread every window's events and callbacks run on), `reims-vgpu.awake` (which watches for the end of
a video the guest plays, while a window is open), `reims-vgpu.station-made-up`,
`reims-vgpu.station-network-manager` and `reims-vgpu.station-native-wifi` (the Wi-Fi station's
radio), `reims-vgpu.station-wlan-act` (which has Windows connect for it), `reims-vgpu.station-bus` (which
reads the system bus for it), `reims-vgpu.station-clock` (which
calls the station's `wake` as a leave's hold ends, and answers a scan or a join the radio leaves
open), `reims-vgpu.awdl` (which waits for AWDL's next frame's time) and
`reims-vgpu.awdl-radio` (which asks its service for the radio and reads what that heard), and
`reims-vgpu.graphics-video-<i>`, `reims-vgpu.graphics-let-go-<i>` and
`reims-vgpu.graphics-tables-let-go` (a graphics device's), and `reims-vgpu.graphics-load`, on which
`rvg_graphics_device_snapshot_load` makes the guest's objects and compiles its pipelines while the
calling thread, whose stack may be small, waits. Clipboard workers use
`reims-vgpu.clipboard`, with `reims-vgpu.clipboard-io` for Windows clipboard I/O
and Mac image conversion. The Linux selection service is `reims-vgpu.selection`.
The names are diagnostics, not contract. Each of
them that may call a driver has 8 MiB of stack (core's `DRIVER_STACK`), as has every queue's worker,
the display thread among them.

### The locks around `raise_interrupt`

The device's callbacks may wait for a lock the host holds while it calls the device (QEMU's BQL): no
function of the device waits for its threads, but the release of the process's last device, which
waits for them at most 5 s (section 1, "The process's exit"), and `rvg_graphics_device_quiesce`
and `rvg_graphics_device_snapshot_save`, which wait at most 5 s for the guest's work under way on
them, then refuse, so a callback that waits for a lock the host holds around those
two holds the quiesce or the save up to its bound and has it refused; and
the library calls them with no
lock held that one of its functions waits for, directly or through a thread of the library's. The
exception is `raise_interrupt` on every thread, around a STATUS write of 0 and
`rvg_graphics_device_reset`: they wait for the platform's threads that run command buffers'
completed handlers, and take the decoder's locks below, which the library may hold around a raise
(section 1, "Waiting"), so `raise_interrupt` must not wait for a lock the host holds around them.
QEMU's waits for none: it writes the vector's irqfd, or takes the vector's `msi_lock`, which the
vector's mask and unmask hold under the BQL and which waits for nothing else, for WHPX's request or
HVF's, or schedules a bottom half (`reims_graphics_pci_raise_interrupt_cb`). `raise_interrupt` may
run under these:
- a command queue's claim on its next message, on the queue's service thread and inside
  `rvg_graphics_device_mmio_write_taking`;
- there, at a command buffer's `CB_SUBMITTED` answered on the calling thread, the decoder's
  contexts' lock, the buffer's context's table read, its queue's answer slot and the reset gate
  read;
- the decoder's lock, with the download's answer slot, at a `SURFACE_DOWNLOAD` answered at once;
- a command buffer's `CB_SUBMITTED` latch, wherever that is posted;
- on a picture landing thread, its session's turn to land a picture, and the run of the video
  processing that copies a decoded picture into its output's device caches, at the decode's
  completion posted as the decode is done;
- the presents' queue, at a present answered at once with no window.

No function of the device takes any of them, but a STATUS write of 0 and
`rvg_graphics_device_reset`, whose wait for the GPU work takes the decoder's contexts' lock, each
context's table read and the decoder's lock (its device caches'), each within 30 s; made inside
`raise_interrupt` they take none, as they wait for no GPU work there. `_mmio_write_taking` only
tries the claim and the decoder's locks. Besides the resets' above, the exception is
`raise_interrupt` inside `rvg_graphics_device_mmio_write_taking`, on the calling thread: it must not
wait for a lock the host holds while it calls that function. A control-ring download answered there
raises with no lock of the library's held. `rvg_graphics_device_display_frame_at`
takes none of them either: the host may call it holding its lock, though QEMU calls it on a thread
of its pool, so the GPU time is not spent under the BQL. QEMU releases a frame under the BQL.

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
  ends the window.

### A table's `ctx`

Nothing tells the host that a table's last callback has run. The graphics device's threads end
after its release has returned, but for the process's last device, whose release waits for them at
most 5 s, and a window's callback already running as the release closes the window goes on after
it. So the host keeps the `ctx` of both tables usable to the process's exit, as QEMU does, whose
device is not hotpluggable. The Wi-Fi station's callbacks and the Bluetooth device's end before
their release returns.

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
  a change to the API lands with QEMU's side of it, and a boot checks them together
  ([qemu.md](qemu.md)).
