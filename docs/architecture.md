# reims-vgpu: architecture

This is how `libreims_vgpu` is built: its crates, what each part owns, its threads and locks, how
it fails, where it meets Apple's frameworks and the Vulkan runtime, and the interfaces the host
reaches it through.

The library is the host side of the reims-graphics device (PCI 1234:5247), the GPU our own guest
drivers (`guest/`) drive in x86-64 macOS guests. The guest's Metal bundle serialises its Metal
calls onto the device's rings, and the library carries them out on the host's GPU, over
metal2vulkan-runtime, a Metal-shaped runtime on Vulkan: on the host's Vulkan driver on Linux and
Windows, and on Mesa's KosmicKrisp on a Mac. The device's wire protocol and what the guest sees are
[graphics-kext/design.md](graphics-kext/design.md); its C API is [api.md](api.md).

What crosses the API, and the wire, is the contract, and the rest is free: AGENTS.md, "The
contract", lists both. Much of the structure below is there because the contract fixes it; each
such place says what fixes it, and section 16 collects them.

Where the rest is:
- `README.md`: what the project is; [development.md](development.md): how the repository is laid
  out, with every page of `docs/` and what it holds;
- `crates/reims-vgpu-window/features.md`: what the device's window does for the person at the host;
- module `//!` docs: each area's ordering contracts and the odd behaviours it keeps, each naming its
  test, and the platform facts the area relies on.

Code comments that cite a decision (`D17`) or a section (`architecture 13.2`) cite this document.

## Contents

1. Decisions
2. Workspace and crates
3. Core's modules
4. The platform boundary
5. (retired)
6. Outcomes: expected, raise, death
7. Concurrency
8. Containers
9. The reims-graphics device
10. The Rust API (`reims-vgpu`)
11. The C API (`reims-vgpu-c`), the dist tree and the option ROM
12. QEMU
13. Tests
14. Diagnostics
15. Guest memory, lifetimes and drop order
16. What the contract keeps
17. Conventions

---

## 1. Decisions

The decisions code cites by number, each in force as written here. A number missing from the
table is retired and not reused.

| # | decision | why |
|---|---|---|
| D1 | One Cargo workspace at the repository root: the library's crates (`reims-vgpu-vulkan`, `-window`, `reims-vgpu-graphics`, `reims-vgpu`, `-c`), the host's video (`reims-vgpu-video`, with `reims-vgpu-video-conformance` in it), the host side of the guest's Wi-Fi and Bluetooth with its direct Wi-Fi link, and the Bluetooth arbiter (`reims-vgpu-wireless`, `reims-vgpu-awdl`, `reims-vgpu-awdl-radio`, `reims-vgpu-bt-arbiter`), and `xtask`. `reims-vgpu-vulkan` is the library's `Platform`, `RtPlatform`, over `metal2vulkan-runtime`, a Metal-shaped API on Vulkan: on Linux and Windows on the host's Vulkan driver, and on macOS on Mesa's KosmicKrisp; its module `core` is what the platform and the device share (2.1, 2.2). | Each crate does one job the others cannot without breaking a rule below. |
| D2 | Modules by area and responsibility, not one file per Objective-C class. | The code is Rust; the contract binds behaviour, not file shape. |
| D3 | Core is generic over one `P: Platform` whose associated types name every Metal object kind. `dyn` only for the host's callbacks, the display executor and the OS services. | A handle flows into another Metal call (a texture into an encoder) with its kind checked at compile time. |
| D4 | One typed platform method per Metal method the library calls, and one enum variant per encoder and ICB command (`BlitCmd`, `ComputeCmd`, `RenderCmd`, `IcbRenderCmd`, `IcbComputeCmd`), with no table of ops between the caller and Metal. The platform's dispatch is one exhaustive `match` per command family, and it names each call by its selector and raise policy (4.3, 4.6). A call whose position the guest or host observes (a creation, release or retain, an aliasing setter, a command, a call with raw guest values) is sent where the caller makes it; a getter or device query is not ordered. | A send per guest operation, in order, with raw guest values: Metal's results, aborts and numbering follow the calls a process makes. |
| D5 | A descriptor the library only fills in and hands to a creator is a value (`platform/values.rs`), which the platform applies to a fresh Metal descriptor inside the creator, sending its setters in the order the value's type states. A descriptor Metal checks when it is set (the texture descriptor's pixel format, the rate map's layers) stays a Metal object behind a handle (4.3). | Metal folds some properties and aliases others, so the platform sends the raw values to a real descriptor in a fixed order rather than model them; an object stays where Metal's check at the setter is observable. |
| D6 | Handles are not `Clone`. Another reference is `.clone_ref()`; `Drop` is the release. | An IOSurface's retain count is visible, so no retain is taken that the count would show. |
| D7 | The raise channel is a value (`Raise`, `RaiseResult`), `Err` at the send that raised, which its caller handles or ends the process with (6.2). There is no real `NSException` throw per raise. | The runtime's two-phase unwinder: with no handler, phase 1 fails and the process ends before any cleanup. Which frames handle a raise is fixed by the code's paths, so each caller knows it. |
| D8 | Three outcome channels, never converted into one another: expected failures, raises, deaths (6). | The contract observes each separately: a refusal or error, a fault the guest is told of, a process death. |
| D9 | `panic = "unwind"` in every profile. The API's singleton installs a panic hook that aborts before unwinding. A death is `abort()`. | objc2's `exception::catch` needs unwind; an unintended panic still dies at its op with no side effects (6.5). |
| D14 | Containers are std's, each named by the order it gives (8). | Nothing depends on a hash table's order. |
| D16 | Queues, threads, locks, condition variables and signals are ours (7.1). A lock keeps the scope, and a race the outcome, that decides what crosses the API. No runtime lock-order checker. | A checker that panics would turn the hangs the API shows into deaths. |
| D17 | One platform instance per process (`RtPlatform`), a singleton in production (`reims-vgpu/src/singleton.rs`). | Process-wide where the platform holds one state per process (its devices by registry ID, its compiled shaders); every test hermetic. |
| D18 | The guest's RAM is reached only through the host's mapping of it, by copies and the platform's imports; there is never a Rust reference into guest memory (15.1). | The guest writes concurrently; a Rust reference into memory another writer changes is undefined behaviour. |
| D19 | Integer widths and wrap points are visible: std's `wrapping_*`, `overflowing_*`, `checked_*`, `From`/`TryFrom`, and `num::` for the few with odd semantics (17.4). | Widths and wrap points are behaviour. |
| D22 | Values drop where Rust's scoping puts them. Each unit of work (a command, an API entry) pushes a real pool (`work::Pool`) for what KosmicKrisp and Foundation autorelease on a Mac (7.4). | What they autorelease must be drained; the host's callbacks and IOSurface counts are observable, the lifetime of the library's own values is not. |
| D24 | The display's present shaders are the library's own, in Metal Shading Language (`reims-vgpu-vulkan/src/gpu/shaders.metal`), which the Vulkan platform loads as the metallib its build makes of that source, once per device (4.7). | No shader of Apple's is read at run time or committed. |
| D27 | The C API: prefix `rvg_`; an opaque handle; one config struct per object, headed by `struct_size`; one callback table per object, with one `ctx` (the window's from its own config); a status from every call that can fail; no Objective-C types, dispatch queues or blocks; a cbindgen header (11). | A C host calls it with nothing of Objective-C, as QEMU's `reims-graphics-pci` does. |
| D29 | QEMU's `reims-graphics-pci` is C on the C API, and links the library statically through pkg-config (12). | |
| D32 | arm64 only, for every Rust binary built for macOS (`aarch64-apple-darwin`); on Linux, `x86_64-unknown-linux-gnu`; on Windows, `x86_64-pc-windows-gnullvm`. | rustc's arm64e target has no pointer authentication, and its binaries crash before `main` (`rust-toolchain.toml` has the measurement). |
| D33 | A path no guest or host input reaches stays unreached: it is not brought to life. | |
| D34 | Nothing with a `Drop` is live in a frame an Objective-C exception can unwind: a Metal call runs in a closure that borrows its receiver and arguments (a `Retained` result exists only once the method has returned), and a foreign boundary's body runs in an inner function (4.6). | A foreign unwind runs landing pads; a value dropped there is a release at a point the code never chose (`reims-vgpu-vulkan/src/os/macos/msg.rs`). |
| D35 | Every Objective-C call catches its own exception where it starts: a call into AppKit or Foundation runs in the macOS message layer (`reims-vgpu-vulkan/src/os/macos/msg.rs`), and a call into host code under `host_call` (6.7). No Rust unwind handler sits below the library's Rust code that sends Objective-C messages either: the queues' workers and the device's threads are pthreads the platform starts (`Threads`) with an `extern "C-unwind"` start routine. Every `rvg_` function is `extern "C"` (6.5). | An exception out of a call ends the process at that call, before any frame of the library's unwinds (D34), whatever the caller holds. |
| D36 | objc2's debug checks are on in dev builds; release has none. | The checks panic on a message to nil, a missing method and an encoding the runtime disagrees with; the tests that send to real Metal check every send they make. |
| D41 | Platform types follow the runtime's encodings: the tile dispatch's render target array index is `u32`. | The runtime's `method_getTypeEncoding` gives the type. |
| D43 | Core denies `unsafe_code` at its root; the modules of 17.3 allow it. | `forbid` cannot be lowered per module. |
| D44 | One module style: `foo.rs` beside `foo/` (`clippy::mod_module_files`). `reims-vgpu-c` is a `cdylib`, `staticlib` and `rlib`. | The `rlib` lets tests link the C API. |
| D46 | A line goes through the `log` crate's macros under its module's path, on the caller's thread (14). | Diagnostics are outside the contract, so a line needs no fixed site or text. Formatting is paid only by a line a logger takes. |
| D47 | The library is a plain library: `cargo xtask dist` writes a static library, the header and a pkg-config package, `reims-vgpu.pc` (11.3). | A host links it the way it links its other dependencies; QEMU links the archive, so its binary needs no rpath. |
| D49 | The device's cursor callbacks run on one display thread per process, a core `SerialQueue`, in the order the device queued them; every other callback runs synchronously on the thread the device calls it on (10; api.md section 5). | The API has no dispatch queues or blocks, and a host's console takes the cursor in one order. |
| D50 | `core::testkit` (the fake platform, its models and harnesses) is compiled only under `cfg(any(test, feature = "testkit"))`, and only dev-dependencies turn the `testkit` feature on, never a default; `cargo xtask testkit` checks both (13.1). | No product build can name the fake platform or a test harness. |
| D51 | The device's window is the library's: a crate of its own, `reims-vgpu-window`, between the platform and the API, which knows nothing of devices (2.2). A device created with a window config gets an AppKit window on macOS, into whose `CAMetalLayer` drawable the guest's scanout is drawn on the GPU, and whose input goes to the host's window callbacks; on Linux an SDL3 window, into whose Vulkan swapchain's image the scanout is drawn the same way. **Threads:** the window's AppKit side and callbacks run on the process's main thread, one at a time across every window, and must not block; the library reaches that thread only through blocks it posts to the main run loop, the application's start alone, and never waits for it. On Linux they run on a UI thread of the library's own, `reims-vgpu.ui`, and the main thread is never used (7.3). Each window draws on a render thread of its own, which nothing joins. **Size:** the window keeps the size the person gives it, and the device offers the guest first the window's size in pixels (its width rounded down to a multiple of 16, so a BGRA8 row of the mode's width starts and ends on a 64-byte line, and its height to even), then the smaller modes of its ratio at a Mac's steps, every one at the refresh rate of the host screen it is on (the one it opens on, until the window system says it is on another); at a smaller mode the window keeps its size and draws the guest's frame scaled to fill it. What the window does for the person at the host is `features.md`'s register. | A host may create its device on the main thread before that thread runs its run loop, so a create or release that waited for the main thread would hang (the window crate's `native/macos/main_thread.rs`). |

Retired with Apple's paravirtualized device and its protocol: D10 to D13, D15, D20, D21, D23,
D26, D28, D40 and D48.

---

## 2. Workspace and crates

### 2.1 Layout

[AGENTS.md](../AGENTS.md), "Where things are", says where each part of the repository is, and
[development.md](development.md), "Crates", what each crate does. `cargo xtask dist` writes
`target/dist-vulkan` (11.3, D47): the static library, the header and `reims-vgpu.pc`. The library
compiles its own shaders (D24), and reads no preferences domain and no entitlement: the device's
options are its config's fields.

### 2.2 Crate graph

```
metal2vulkan-runtime, metal2vulkan  <-  reims-vgpu-vulkan  <-  reims-vgpu-window  <-  reims-vgpu
reims-vgpu-graphics, reims-vgpu-video  <-  reims-vgpu  <-  reims-vgpu-c  <-  QEMU
```

- **The Vulkan platform** (`reims-vgpu-vulkan`) is the library's `Platform`, `RtPlatform`
  (`rt_platform`), over `metal2vulkan-runtime`, the Metal-shaped API on Vulkan of metal2vulkan (with
  `metal2vulkan`'s Metal types), at the commit of its public repository `Cargo.toml` names. It
  picks one GPU of the host's (`device_choice`) and makes one rt device on it for the process. On
  a Mac it runs on Mesa's KosmicKrisp, `libvulkan_kosmickrisp.dylib` beside the executable or in
  its `../lib` (`os/macos/rt_driver.rs`), since rt's floor refuses MoltenVK. Its OS services are
  its own: on macOS over the system's (`os/macos/`: Mach VM, the clock, threads, the
  autorelease pool, and the message layer, 4.6); on Linux `os/linux/` (a host VM over `mmap` of
  the guest RAM's files, and dma-bufs of host memory lent to the device); on Windows
  `os/windows/` (a host VM over views of pagefile-backed sections). It compiles the library's
  shaders (4.7). Pieces are built one by one: a call that reaches one not built yet, or that rt
  refuses, answers as Metal's call answers where it fails, counted, and is never a death
  (`rt_platform/unbuilt.rs`, [accuracy-ledger.md](accuracy-ledger.md)). It dies where Metal
  would.
- **Core** (`reims_vgpu_vulkan::core`) uses `parking_lot`, `zerocopy` and `log`, and nothing else
  of the Vulkan crate: the crate's platform implements core's traits, and core is generic over
  them. The crate's `testkit` feature exposes `core::testkit` outside the crate's own unit tests;
  only dev-dependencies enable it, and `cargo xtask check` checks that (D50).
- **The window** (`reims-vgpu-window`) is the device's own window (D51), and knows nothing of
  devices. Its pure logic is unit-tested with no AppKit or SDL: `geometry` (the image's rectangle
  in the window, the pointer's position in the guest's mode, the buttons), `keymap` (key codes to
  USB usages, by position), `keys` (modifiers and held keys), `grab` (when the window holds the
  keyboard's grab, the release and full-screen chords, the title that names the first, and where
  the pointer is sent), `game` and `beyond` (when the host's pointer is held, for a game or a
  drag past the image's edge), `scroll` (wheel and trackpad deltas to notches, and smooth with
  their gestures' phases), `policy` (the modes and density offered for a host screen) and `env` (the
  `REIMS_VGPU_WINDOW_*` variables). `handle.rs` is the `Window` the device holds, `Send` and `Sync`
  with no AppKit object in it; `present.rs` is `FrameSink`, the trait it draws through, and the
  presenter every OS's render threads draw through.
  - **On macOS** (`native/macos/`) the AppKit side runs on the main thread (7.3), its state in
    statics only that thread reaches (`main_thread::MainOnly`): `main_thread.rs` posts work to the
    main run loop in order, and the application's start, alone; `app.rs` is the application, its
    `sendEvent:`, the menu, the activity against App Nap, Quit, and the screens' changes;
    `shell.rs` the `NSWindow` and its delegate; `view.rs` the layer-hosting content view over a
    `CAMetalLayer`; `input.rs` the events to the host's callbacks, deciding over plain values;
    `cursor.rs` the guest's glyph as an `NSCursor`; `render.rs` the render thread.
  - **On Windows** the window is SDL3's as on Linux, below, with what only Windows has in
    `native/windows.rs`.
  - **On Linux** the window is SDL3's (`native/sdl_thread/`, with SDL's shared shell and cursor in
    `sdl/` and what only Linux has in `native/linux.rs`), on Wayland or X11, built from SDL's
    pinned source release with its video subsystem alone and linked statically (`sdl3-sys`), and
    drawn through Vulkan on rt's device, the process's one. SDL runs on the library's thread
    `reims-vgpu.ui` (7.3). SDL leaves a driver or option out, with no error, where the build host
    lacks its headers, so a Linux build fails where the SDL it links lacks a piece the window
    needs (its X11 and Wayland drivers, Xcursor, XInput2, XRandR, libdecor and Vulkan support),
    naming each: the crate's build script reads SDL's build configuration (`build.rs`,
    `build/sdl_config.rs`).
  - It holds two `#[link]`s of its own: Carbon's (`KBGetLayoutType` and `LMGetKbdType`, for the
    ISO keyboard check) and AppKit's (the `NSApp` global). SkyLight's hot-key functions are looked
    up with `dlsym`, since the package's link line cannot name a private framework.
  - **Exceptions and panics** (D35, 6.5). Every send to AppKit, Foundation, QuartzCore or Metal
    runs in the Vulkan crate's macOS message layer (`reims_vgpu_vulkan::os::msg`), nearly all
    through `msg::get`, so an exception ends
    the process at its send. An event passed on to AppKit and `setPresentationOptions:` catch
    theirs (`msg::catch`) and go on. Every `define_class!` method and every block posted to the
    main thread starts with `work::enter_ours`, which marks the thread as the library's, so a panic
    there aborts before it unwinds into AppKit.
- **The device** (`reims-vgpu-graphics`) is the wire and the device's transport (9), with no platform:
  `reims-vgpu` drives the platform from what it carries.
- **The API** (`reims-vgpu`) is where the device meets the platform: its types are generic over an
  `ApiPlatform`, the OS's default platform by default, so its unit tests run its forwarding on the
  fake platform (10).
- **The C API** (`reims-vgpu-c`) forwards to the API and adds no behaviour (11).

### 2.3 Profiles

| profile | what | notes |
|---|---|---|
| `release` | the product | no overflow checks (wrapping is explicit where the guest's values wrap, D19), thin LTO, `debug = "line-tables-only"` |
| `dev` | tests | overflow checks on, so an unannotated arithmetic slip dies in tests; line tables alone, which keep a backtrace's files and lines at a fraction of full debuginfo's build time |
| `debugging` | a debugger session's build | `dev` with full debuginfo, dependencies' too |

Every profile has `panic = "unwind"` (D9), which objc2's `exception::catch` needs. It is not a way
to survive a panic: `reims-vgpu`'s singleton installs a hook that aborts before anything unwinds.

objc2's debug assertions are on in `dev` alone (D36): they panic on a message to nil, a missing
method and an encoding the runtime disagrees with. objc2's `exception` feature is always on, and
`catch-all` never. Every macOS binary is `aarch64-apple-darwin`, the Linux library
`x86_64-unknown-linux-gnu` and the Windows one `x86_64-pc-windows-gnullvm` (D32). `cargo xtask dist`
builds the library for macOS 11.0, rustc's default, so the C that objc2's exception helper compiles
is built for it too.

---

## 3. Core's modules

`crates/reims-vgpu-vulkan/src/core/`, below its root `core.rs`, one file per module beside its
directory (D44). Each module's `//!` doc holds its ordering contracts and the odd behaviours it
keeps, each naming its test.

| module | what it owns |
|---|---|
| `raise`, `raise/{death,refusals}` | the raise channel, deaths, refusal scopes (6) |
| `logging` | the library's `log` logger: silent by default, stderr with `REIMS_VGPU_LOG` (14) |
| `trace` | the Vulkan platform's timeline of the device's work, with `REIMS_VGPU_TRACE` |
| `num` | integer operations std has no single spelling for (17.4) |
| `collections` | the fixed hasher of the maps keyed by the guest's IDs (8) |
| `rt` | `SerialQueue`, `Pool`, named threads (7) |
| `sync` | `parking_lot` re-exports (7) |
| `platform`, `platform/*` | the `Platform` trait, handle traits, the command enums, descriptor values, device caps, `HostRange`, the OS services (4) |
| `host` | the host's opaque values |
| `memory` | the guest's RAM as the host maps it (`MemoryMap`), mappings of it, and its descriptor reads |
| `testkit` | (tests only) the fake platform, harnesses and models (13.2) |

`pub(crate)` is the default; stateful types have no `pub` fields except where a sibling area
reaches them directly.

---

## 4. The platform boundary

### 4.1 Shape

`platform.rs` defines `Platform`, with one associated type per Metal object kind the library
touches (device, queues, command buffers, the three encoders, buffers, textures, heaps, state
objects, pipelines, libraries, events, ICBs and their commands, rate maps, descriptors) and the OS
services (4.5). Two implementations: `reims_vgpu_vulkan::RtPlatform` and the testkit's
`FakePlatform`. There is no table of ops
between them and their callers: each Metal method the library calls is a typed method (4.3).

- **`Handle`**: every object handle. `clone_ref()` is a retain, `Drop` a release, `id()` its
  `ObjId` (the object's pointer, for identity checks). No `Clone` (D6).
- **Nil** is `Option<H>`; a message to nil is written with std's combinators.
- **Host memory**: the few methods that take a host pointer (`new_buffer_over_host_memory`,
  `replace_region`, `set_contents`, the texture fills) take a `HostRange<'_>`, whose one
  constructor is `unsafe` and is called where the caller proves the range stays mapped (17.3).

### 4.2 Conventions every method follows

- A method returns what Metal's does: a raise is fatal at the send (4.6). Those whose raise a
  caller answers return `RaiseResult<T>`: a command buffer's commits and cuts, its encoded wait,
  and a heap texture's size and alignment.
- An object argument the caller can pass as nil is `Option<&P::X>`; one it never passes as nil is
  `&P::X`.
- Integer widths are the runtime's encodings (D41). Raw guest values reach Metal unvalidated.
- A call that makes a texture, a view, a sampler, a pipeline state or a command queue takes an
  `Owner`: the program of the guest's context that asked, or the host. In Metal an argument
  buffer's handles name what its own process made, and the runtime compiles a shader that reads
  textures through handles for the kinds that live in its program: two-plane ones, swizzled texture
  buffers and others take code of their own. So a context's program is made at its first create and
  dropped at its close (`decode/tables.rs`, `ContextProgram`), a context's texture over a surface's
  or a shared texture's storage is a view made for that context, and the storage, as all the host
  makes for itself, is made for nobody (`rt_platform/program.rs`). The forms without an owner are
  the tests' alone. The message fuzz checks after each case that what a context's table holds is
  its program's (`decode/owners.rs`).
- Creators keep one method each, because each differs in `+1` or `+0`, nil, `NSError` or raise.
- Only calls made straight-line with nothing fallible between are grouped into one (a sub-object
  chain such as `colorAttachments[i].loadAction`, a run of pure getters). Nothing is grouped across
  a lookup, a guest read, a log, a lock or a raise.

### 4.3 Commands, values and caps

Each Metal method the library calls is one typed method of a platform trait, sent where its caller
calls it.
- **Encoder and ICB commands** are `BlitCmd`, `ComputeCmd`, `RenderCmd`, `IcbRenderCmd` and
  `IcbComputeCmd`: `encoder.encode(on, cmd)` (the ICB commands' `encode(cmd)`) sends exactly one
  selector per variant, the one `cmd.selector()` names.
- **Device capabilities** are one `DeviceCaps` (`platform/caps.rs`): every query is sent once per
  device, and the platform keeps the answers by registry ID.
- **A descriptor the library only fills in** is a value (`platform/values.rs`: buffer, heap,
  sampler, depth-stencil, ICB, the compute and render passes, the render and compute pipelines, and
  the texture and rate map values a made descriptor starts from). Each type's doc states the order
  its setters are sent in, which the Vulkan platform (`rt_platform`) and the fake follow. The
  storage properties that alias one another (`resourceOptions`, `storageMode`, `hazardTrackingMode`)
  are an ordered `OptionSet` list, applied in the order they were recorded.
- **A descriptor the library keeps** is a Metal object (`platform/descriptor.rs`, D5): the texture
  descriptor, and the rate map descriptor and its layers.

### 4.4 Families

| file | traits |
|---|---|
| `platform/device.rs` | `GpuDevice`: queries and creators |
| `platform/command.rs` | `CommandQueue`, `CommandBuffer` (commit, handlers, status and error) |
| `platform/blit.rs`, `compute.rs`, `render.rs` | the three encoders and `ResourceRef` |
| `platform/resource.rs` | `GpuResource`, `Buffer`, `Texture`, `Heap`, state objects, pipelines, `Library` |
| `platform/descriptor.rs` | the descriptors the library keeps as Metal objects |
| `platform/values.rs` | the descriptor values and the render pass's `*Set`s |
| `platform/caps.rs` | `DeviceCaps` |
| `platform/icb.rs` | indirect command buffers and their commands |
| `platform/rate_map.rs` | rasterization rate maps |
| `platform/event.rs` | events and shared events |
| `platform/types.rs` | value types (`MtlSize`, `MtlRegion`, pixel formats, enums) |

### 4.5 OS services

`platform/os/`: `clock` (monotonic and wall time, `wait_until`), `threads` (the threads the library
runs on), `vm` (allocate, remap, protect, deallocate). The Vulkan crate implements each over the
system: macOS's on macOS, Linux's on Linux, Windows' on Windows; the testkit models each (13.2).

### 4.6 The answer layer and the macOS message layer

The Vulkan platform answers each of core's calls as Metal's call answers. Where rt refuses a call,
or the call reaches a piece not built yet, the answer is Metal's where its call fails (a nil, an
`NSError`, zeros), counted under `rt-refused-<kind>` or `rt-unbuilt-<piece>`, its kind's first
logged (`rt_platform/unbuilt.rs`). Where Metal raises, the platform raises (`Raise::platform`) for
the caller to catch. The answer layer (`answer.rs`) holds what the platform's pieces share: the
counts by code that the two counts lines carry, the answers where the host runs out of
memory (deaths in the crate's own tests), and the deaths that name a selector, where
Metal ends the process or the platform has no form for a raw value the guest sends
([accuracy-ledger.md](accuracy-ledger.md)).

On macOS the Objective-C sends the library makes itself (the window's AppKit side) run in the
message layer, `os/macos/msg.rs` of the Vulkan crate, named by their selector:
`msg::get(sel, || call)` for a call whose raise dies at the call (a getter, a property setter, a C
function), and `msg::catch(sel, || call)` for one whose exception is the caller's to decide. The
call runs inside objc2's `exception::catch`, so an exception stops at the call before any Rust
frame unwinds, and the closure borrows its receiver and arguments and owns nothing with a `Drop`
(D34).

### 4.7 The library's shaders

`crates/reims-vgpu-vulkan/src/gpu/shaders.metal` holds the library's own shaders, in Metal Shading
Language: the display's present functions (`displayPresentVertex`, `displayPresentFragment`), the
display pipe's colour (`displayPipeColorFragment`, `displayPipeLutFragment`), and both for a frame
drawn at under half its size (`displayPresentAverageFragment`,
`displayPipeColorAverageFragment`). What each computes is written beside it in the source.
`gpu_check.metal` beside it holds the GPU check's kernels and draws ([api.md](api.md), "The GPU
check"), whose library is made only for the check.

`cargo xtask metallibs` compiles both, and the Vulkan crate's other `.metal` sources, with
Apple's tools on a Mac into `crates/reims-vgpu-vulkan/metallibs`, which a build copies
(development.md); one on a Mac compiles its own where a source changed since (`build.rs`).
`gpu/shaders.rs` holds the metallib (`METALLIB`), which the platform's libraries
(`rt_platform/library.rs`) read as the library core asks for with
`newLibraryWithSource:options:error:`, once per device, and every later ask answers the same
library.

---

## 5. (retired)

Isolated guest tasks went with Apple's paravirtualized device.

---

## 6. Outcomes: expected, raise, death

### 6.1 Three channels

Never converted into one another, with no `From` between them (D8):
- **Expected failure**: `Option` or `Result` with an error enum per operation, where the API
  answers a refusal, an error or a status.
- **Raise**: `RaiseResult<T> = Result<T, Raise>`, an exception as a value, which a catch turns into
  a fault the guest is told of, a status or a reply.
- **Death**: `fatal(id)`, one stderr line and `abort()`.

### 6.2 Raises

`raise.rs`:
- `Raise { id: RaiseId, detail, origin }`. `RaiseId`'s `Display` is a dotted id: `Platform` is a
  raise at a send, whose origin names the op, and `Memory` one for want of memory. `Raise::new` is
  pure.
- **A raise is `Err(r)`** at the send that raised. A caller with no handler ends the process with it
  (`no_catch`, `r.fatal()`), at the send's site: of what ran between, only the send's own locals
  are dropped, which tell the guest nothing.
- **A callout starts with no handler**: a queue's block, a thread's body, a Metal completion
  handler and a drop. A raise there with no handler of its own ends the process (an exception
  never unwinds out of a callout).
- **A handler** is a frame that takes a raise's `Err`: it ends it (`hold.land(r)`), turns it into a
  fault, a status or a reply, or passes it on with `?`. The device's decoder runs under a live
  handler: a platform raise comes out of a command for the decoder to fault the guest's command
  buffer with (9).
- **The cost of a raise** is nothing the API shows: there is no real `NSException` per raise (D7).

### 6.3 Raises inside Metal

Decided at the call by the platform (4.6), where Metal's call raises; an Objective-C send of the
library's own is caught at the send by the macOS message layer. No Objective-C raise of the
library's crosses foreign frames (D34).

### 6.4 Deaths

A death is the one fatal path, `raise::death::fatal(id)`: one line on stderr,
`reims-vgpu: fatal: <what died>`, written in one write, then `abort()`. No `Drop` runs and nothing
unwinds, so the process ends at the guest op that caused it and nothing after it reaches the host
or the guest. `fatal!` and `fatal_unless!` are its macro forms; an uncaught raise (`Raise::fatal`)
adds its origin and detail to the line. Where the process dies is the contract; the message and the
signal are diagnostics.

`DeathId` (`raise/death.rs`) names what died: one variant per area, wrapping the area's
`DeathKind`; `Raised` (a raise nothing may catch); `Platform` (a platform call that ends the
process, among them the answer layer's deaths that name a selector, 4.6); and
`HostRaised` (6.7).

In tests (`cfg(any(test, feature = "testkit"))`) with capture on, `fatal` records the death's
`DeathSite` in the test's `DeathSlot` and panics with a `Death` payload (`testkit::capture`);
a test of a real death runs its own test binary again and turns capture off there.
`DeathSite` and its `DeathKind` class are that test identity only: production never computes them.

### 6.5 Panics

A panic is a bug, never control flow, and it ends the process as a death does: one line
(`reims-vgpu: panic: …`), then `abort()`, before anything unwinds, so no drop runs first and no
panic of the library's reaches the host's frames. Inside a refusal scope (the device's ops,
`raise::refusals`) it is refused as a death there is: the line is written, the panic unwinds to the
scope, and the op is refused, logged as a bug; under the test capture it is the test's failure. The
API's singleton (`reims-vgpu/src/singleton.rs`) installs a chained panic hook that does this when
the panicking thread is running the library's code (a worker running one of the library's blocks,
one of the device's threads, a Metal completion handler or buffer deallocator, a public entry
point, or a C export, each marked by `work::enter_ours` or, for its life, `work::become_ours`; or one of
the runtime's threads that serve the device, told by their names), and leaves any other panic, the
host's own, to the host's hook (D9). Every C export is `extern "C"` and runs its body in `ffi::export`
(`reims-vgpu-c/src/ffi.rs`), which installs the hook and marks the thread first. `panic = "unwind"`
stays because objc2's `exception::catch` needs it.

### 6.6 Values left undropped

The Vulkan platform's drop leaves the device and the instances of a let-go that ran past its bound
undropped, kept to the exit: their drops would wait with no deadline, or come ahead of the teardown
(`RtPlatform`'s `Drop`). The guest's Shared pool leaves a source of blocks undropped where a hold or
a keep of a block outlasted the release's bound (`Pool::give_all_back`), so the source gives back no
block still held or imported.

### 6.7 Host calls

Every call into the host's own code runs inside the OS's catch (`ffi::host_call`,
`reims-vgpu-c/src/ffi.rs`, over `ffi/catch/{macos,linux}.rs`): objc2's `exception::catch` on macOS,
std's `catch_unwind` on Linux and Windows. It surrounds each function of `RvgGraphicsCallbacks`
and of `RvgWindowCallbacks`. Anything the host throws ends the process
at the call: on macOS an Objective-C throw is `DeathId::HostRaised`; on Linux and Windows a Rust
unwind that reaches the catch is `HostRaised`, and a foreign one (a C++ throw) cannot be caught, so
std ends the process where it reaches the catch's frame. The callback types stay
`extern "C-unwind"`, which both catches need.

---

## 7. Concurrency

### 7.1 Primitives

| primitive | what it is | kept |
|---|---|---|
| serial queues (`reims-vgpu.display`, the display thread, among them) | `work::SerialQueue`: a `VecDeque` of blocks under a `Mutex`, run by a worker thread of the queue's own (7.3, "Threads that stand ready"; else `Threads::spawn`), which ends after 5 s idle or once the last handle is gone | blocks run one at a time in submission order. The worker is woken only when it has work, and after the lock is released |
| mutexes and condition variables | `parking_lot::{Mutex, Condvar, ReentrantMutex}` | each mutex guards its own fields and nothing more; every timed wait goes through `Clock::wait_until` |
| weak references | `std::sync::Weak` | fails to upgrade once teardown starts |
| Metal completion handlers | `Box<dyn FnOnce + Send>` run on Metal's thread | a foreign thread: with no handler, holding none of the committer's locks |
| the display thread | `reims_vgpu::platform`'s one `SerialQueue` per process (D49) | the device's cursor jobs run on it one at a time, in the order the device queued them; the library never waits for it (api.md section 5) |

Which thread runs a block, and the threads' names, are not part of the contract: what crosses the
API, and its order, is, and the header names the thread each callback arrives on.

### 7.2 Locks around the host's callbacks

The device calls `raise_interrupt` with no lock held that one of its functions waits for, directly
or through a thread of the library's, so a host may take its own lock (QEMU's BQL) in it; api.md
section 5, "The locks around `raise_interrupt`", lists the locks of the library's it may run under.

### 7.3 Threads

- **The device's threads** (9): its control thread (`reims-vgpu.graphics-control`), ring 0's lanes
  (`reims-vgpu.graphics-ring0-<i>`), its refresh thread (`reims-vgpu.graphics-refresh`), a service
  thread and lane threads per command queue (`reims-vgpu.graphics-queue-<id>`,
  `reims-vgpu.graphics-lane-<id>`), and its pools: pipeline compiles
  (`reims-vgpu.graphics-compile-<n>`), surface and pages-block views
  (`reims-vgpu.graphics-surfaces-<i>`), pages blocks' views made after their answers
  (`reims-vgpu.graphics-views-<i>`), surfaces' device caches let go of
  (`reims-vgpu.graphics-let-go-<i>`), ICB creation (`reims-vgpu.icb-create-<i>`), a closed
  process's releases (`reims-vgpu.graphics-closes-<i>`), staged copies of surfaces' caches into
  their pages (`reims-vgpu.graphics-into-pages-<i>`), the pieces those copies keep, made ahead
  (`reims-vgpu.graphics-staging-pieces-<i>`), large surfaces' images made ahead
  (`reims-vgpu.graphics-images-ahead-<i>`, let go of where no surface took them by
  `reims-vgpu.graphics-images-ahead-age`), the video caches' spare surfaces made ahead on
  Windows (`reims-vgpu.graphics-drawn-spares-<i>`) and video
  (`reims-vgpu.graphics-video-<i>`), and
  the thread a decoder's state is let go of on where the walk of its tables at the device's loss
  held it last (`reims-vgpu.graphics-tables-let-go`, `graphics::decode`'s `TableWalk::each`). How
  long a pool keeps an idle thread is `reims-vgpu-graphics`'s `keep`. The guest's Shared pool
  has two threads of its own (15.1): its taker (`reims-vgpu.graphics-pool-ahead`), which takes
  the blocks of its own asks for more pool, and its thread (`reims-vgpu.graphics-pool`), which
  places the blocks, has the host map them and gives them back.
- A worker per serial queue while it has work (it ends after 5 s idle), the process's display
  thread among them.
- **Threads that stand ready** (`work::standby`). A thread's birth can wait for the disk: std gives
  each thread a thread-local variable with a destructor, and glibc keeps such a destructor under the
  lock a `dlopen` holds while it reads its library. So work a guest may wait for is never what starts
  a thread, as long as one of 32 (`reims-vgpu.idle`) stands parked: `standby::start` hands it over, the
  thread takes the work's name and ends with it, and a keeper (`reims-vgpu.keep`) starts the next in
  its place. They live from the device's make, before its driver is loaded, to the last device's end.
  The lanes, takes, helpers, queues' service threads and video sessions' threads above are such
  threads. What starts with the device, and work nothing waits for, starts a thread of its own and
  says why it may (`singleton::spawn_unwaited`).
- **Thread-local variables.** A destructor's registration takes the same lock at a thread's first use
  of the variable. Each thread of the library's registers those of parking_lot's and std's as it
  starts, and each of the host's and the runtime's as it first enters the library
  (`work::thread`'s `register_thread_locals`). The library's own have none (`xtask`'s
  `lint::thread_locals`).
- Metal's completion threads, and the host's own threads inside a call that may call back (both
  foreign).
- The process's main thread, the host's, where the window's AppKit side runs (D51). The library
  reaches it only by posting blocks to the main run loop
  (`reims-vgpu-window/src/native/macos/main_thread.rs`: `CFRunLoopPerformBlock` in the common
  modes, then `CFRunLoopWakeUp`), which run in the order posted. The first window's attach posts
  the application's start, alone; what is posted before the application has launched is held in
  the library, and runs in order once it has. The library never waits for the main thread, and
  never posts to the main dispatch queue (`main_thread.rs`'s doc has the measurement).
- A render thread per window (`reims-vgpu.window`, 8 MiB, started by the platform), from the
  window's attach. It waits on the window's surface for a new frame, a new layout or the window
  showing again, and draws only while the window is at least partly visible: into the swapchain's
  next image, through the window's sink (10). The image is its pacing. The thread ends at the
  window's end, and nothing joins it.
- On Windows, a thread per window whose frames go through Direct3D (`reims-vgpu.window-ahead`,
  8 MiB), from the first frame its render thread draws ahead of its turn, as it does where the
  guest keeps the GPU full. It waits for each such frame's draw to end and for its turn, and shows
  it. It ends with the window's presenter, which joins it.
- One thread while the guest plays a video and a window is open (`reims-vgpu.awake`): it has the
  thread the windows are on look whether the host's screen is to stay on, sleeps until the last
  decode is 10 s old, and has it look again (`reims-vgpu-window/src/awake.rs`).
- On Linux, in place of the main thread, the library's UI thread (`reims-vgpu.ui`, 8 MiB), started
  with the first window or the first look at the host's screens, where SDL's video is initialized
  and every SDL call but a render thread's Vulkan surface is made: the window's opening, changes and
  end, its input and the host's window callbacks, one at a time. The process's main thread is never
  used or waited for. The render thread presents on the one queue the runtime submits all its work
  on, under the lock every submission of the runtime takes, on every device. Nothing presents on
  another queue: a present on a second queue of the family the runtime submits on lost the device
  on GTX 10-series cards ([lessons.md](lessons.md)).
- On Linux with glibc, the heap's trim thread (`reims-vgpu.heap-trim`, 256 KiB, started by the
  platform). It starts at the first pipeline make of 250 ms or more, and never ends. After such a
  make it hands back to Linux the heap that the make's translation left free, one trim at a time
  (`reims-vgpu-vulkan/src/os/linux/heap_trim.rs`).
- On Linux, a thread that copies the code and constants of the program and of the GPU's driver into
  memory of the process's own and puts the copies in their place (`reims-vgpu.code`, 256 KiB,
  started with the process's first graphics device), so Linux drops none of their pages while
  another program keeps the disk busy (`reims-vgpu-vulkan/src/os/linux/code.rs`). Where the
  process has code mapped writable, as with NVIDIA's driver loaded, it makes the driver's pages the
  process's own where they lie. It ends then. Two seconds after a pipeline's compile a thread of
  this name does the same for the pages in use of each other library that something ran since the
  device was made, the driver's compiler among them, and ends. The guest's first video session on an NVIDIA GPU
  starts another such thread for the driver's CUDA and decoder libraries, and does not wait for it.

No thread of the library's that runs Rust code sending Objective-C messages has a Rust unwind
handler at its base (D35): the platform starts them as pthreads (`reims-vgpu-vulkan/src/os/macos/threads.rs`).

### 7.4 Autorelease pools and release points

Values drop where Rust's scoping puts them. There is no pool emulation for the library's own
values. One thing remains, for what the system's frameworks and the driver autorelease.

- **Real pools** (`rt/pool.rs`). A `Pool` pushes the platform's real pool around a unit of work and
  pops it at the unit's end, so that what KosmicKrisp and Foundation autorelease inside it on a Mac
  is freed there: a command of the device's decoder, an API entry (`reims_vgpu::entry::run`), a
  window's draw. The library's threads keep a last-resort pool for what is autoreleased on them
  outside any unit. On Linux and Windows, where no Objective-C runs, both do nothing.

### 7.5 Clocks

`Deadline::{Mono, Wall}` (`platform/os/clock.rs`), each wait on a fixed clock. `Clock::wait_until`
waits in awake time and reads the answer on the deadline's own clock. Nothing calls `Instant::now`
or `SystemTime::now` outside the clock (`clippy.toml` disallows them).

---

## 8. Containers

The maps the decoder keys by the guest's IDs are std's with a fixed hasher (`collections`'
`KeyBuild`), so their order, and what a drop of one releases first, is the same in every run. Drain
APIs return values, so callers choose their drop points inside or outside their locks.

---

## 9. The reims-graphics device

[graphics-kext/design.md](graphics-kext/design.md) is the device's design and wire protocol. In the
code:
- **`reims-vgpu-graphics`** is the wire and the transport, with no platform: `wire` (the registers, the
  region's layout, the rings, the control commands and events, which cbindgen writes into
  `include/reims_graphics_wire.h` for the guest's kexts and the option ROM), `ops` (the command
  buffer op stream the guest's bundle serialises), `icb` (the CPU's encodes into an indirect
  command buffer), `ring` (the host's two ends of a ring), `control` (the control commands),
  `display` (the display's modes, scanout and cursor), `region` (the region's memory, BAR 2), and
  `Device`: the registers (BAR 0), the control ring's thread and the display's refresh thread, over
  the host's callbacks.
- **`reims-vgpu`'s `graphics`** is the device as the host's process runs it, over the platform:
  `GraphicsDevice` (10); `decode/`, the Metal-call decoder, which reads the guest's serialised
  Metal calls off a command queue's ring and drives the platform, keeping an `obj_id` → handle
  table for each guest process (a create inserts the new handle, a destroy drops it); `present`,
  `sink` and `read`, the display pipe's presents, the window's draw of the scanout or a presented
  IOSurface, and the host's read-back; `color`, the display pipe's colour; `compile`, the pipeline
  compiles; `completion`, the completion ring's events and the interrupt; `device_info`, what the
  guest is told of the GPU; and the host video arms (`nvidia` and `vaapi`, over
  `video_host`, and `videotoolbox`, one of which `video_choice` picks; [video/](video/)); and
  `gpu_check`, which checks for a report that the host's GPU answers right, on the same platform and
  video arm.
- **The decoder runs under a live raise handler**: a platform raise comes out of a command for the
  decoder to fault the guest's command buffer with, and an op-stream reference the host cannot
  honour faults it the same way, except one to an object whose create the host refused, whose uses
  are dropped (`decode/refused.rs`).
- **The window's draw** imports the region's pages under the scanout as a no-copy buffer on the
  platform and draws the scanout from it into each drawable by a render pass, on the GPU, with no
  copy on the CPU and none into the drawable (`sink.rs`); the buffer's deallocator holds the
  region, so it stays mapped until the GPU has let the buffer go, after the device and the window.
  On a Windows host, whose imports write bytes of their pages back as they found them, the pages
  are imported before `SET_SCANOUT` is answered, and the buffer is a range of that import.
- **The Metal bundle's signature** is marked a platform binary's by RgfxGate on arm64 macOS 14.0 to
  14.3.1, for its exact hashes in its own folder: those releases' dyld loads no other arm64e image.

### 9.1 The guest's Wi-Fi kext

`guest/wlan` is ReimsWlan, a macOS guest's driver of the reims-wlan device: QEMU's
`hw/net/reims-wlan.c`, over `reims-vgpu-wireless`'s `station`, which defines the wire. The host
scans and joins; the kext turns macOS's requests into the device's and the device's events into the
messages an adapter's firmware causes.
- **Two classes**: `ReimsWlan`, the controller, an `IO80211Controller`, and `ReimsWlanInterface`,
  its one station interface, an `IO80211InfraProtocol`. `src/abi` declares Apple's classes, which no
  SDK header does, and `src/RwlnPayloads.hpp` the layouts of the requests and messages.
- **A kext for each release.** macOS 15's Wi-Fi classes have other sizes and slots than 26's, and 15
  has 190 requests for 26's 199, which a class derived from them has compiled in. `RWLN_MACOS`
  chooses the release at the build: `ReimsWlan.kext` is for macOS 26 (from Darwin 25.0.0) and
  `ReimsWlan15.kext`, with a bundle ID of its own, for macOS 15 (Darwin 24.6.0, 15.7's and 15.8's,
  to 24.99.99). `ReimsWlan14.kext`, `ReimsWlan13.kext`, `ReimsWlan12.kext` and `ReimsWlan11.kext`
  are for macOS 14 to 11, each from the Darwin of its release's last versions. An arm64 guest has
  macOS 26's, 15's and 14's, built for arm64e, and `ReimsWlan27.kext` for macOS 27 (Darwin 27.3.0),
  which runs on no x86-64 Mac: Ambrosia places all on any macOS, so each must link on every one, and
  Graft keeps each off the others.
- **The card's address on macOS 27** is the one `/chosen` names in the device tree, `mac-address-wifi0`,
  which RgfxGate writes there from the VM's ECID whether the VM has the card or not
  ([qemu.md](qemu.md)), so macOS knows one address of its Wi-Fi alone. The driver tells the device of
  it (`RwlnAddress.hpp`). On the older releases the card keeps the address QEMU gives it: macOS keeps a
  network port's settings by its address, and an existing VM would show a second port.
- **AWDL**, the direct link between Apple devices that AirDrop uses, is in a second kext for each
  of these releases on x86-64, `ReimsWlanAwdl.kext` for macOS 26 and `ReimsWlan15Awdl.kext` to
  `ReimsWlan11Awdl.kext` for the others: the same driver with an interface more, `awdl0`
  (`ReimsWlanAwdl.cpp`), over the device's second side, which has registers and rings of its own.
  macOS 13 and older hand its frames over as buffers and not through rings of their own
  (`ReimsWlanAwdlEthernet.cpp`). There the driver itself brings the link up, and macOS sends nothing
  to anyone near until the driver has said that it is on its list. macOS 14 and later plan the link's
  windows for data only while the driver tells of frames sent to one peer (`countSent`), and leave
  most of them empty else. The device says whether the host
  has AWDL and on which channels; where it has none, macOS is told of none. Graft binds a kext as a
  whole, so what only AWDL takes from macOS is in these: where Graft refuses one, the plain kext of
  that macOS, which comes after it with a lower score, takes the device. reims-ctl
  puts them in a VM's OpenCore image at the first start that gives the VM AirDrop, and leaves them
  there once the host has no AirDrop for it, so that an image is not made again each time a card or
  the service comes or goes: the kext then drives the card for Wi-Fi alone, with no `awdl0`. The
  arm64e set has one, for macOS 26.6, whose classes are x86-64's with other slot numbers. reims-ctl
  makes an arm64 VM's bundle for each start, and places it there right before the plain ones where
  the start gives the VM the link: with a card and a service that can do it, and with both the
  host's Wi-Fi and its Bluetooth, which macOS wants for AirDrop.
- **macOS 14 and older have no Wi-Fi core.** The driver keeps what a scan heard (`RwlnHeard.hpp`),
  answers what network is joined and how a join ended, and tells of its end itself
  (`RwlnPayloads14.hpp`). macOS asks for a scan in parts, a few channels each; the host's radio
  scans all of them once, and that scan answers the parts that follow within 5 s.
- **macOS 13 and older have another kind of driver**, a network driver as IOKit has them, with
  frames in mbufs (`ReimsWlanEthernet.cpp`, an `IO80211Controller` and an `IO80211Interface`), in
  the family `IO80211FamilyLegacy`, on macOS 11 the one family there is. Its requests come by number
  with a block of the caller's, often on the caller's stack and shorter than a later release's. So
  the kext answers in a block of its own and copies as much as `RwlnBlocks.hpp` has for the number,
  and refuses every number that is not there. It tells macOS that the adapter is there once a
  second, for a minute at most, until macOS has set its power. The family asks the driver whether it
  is to do the WPA handshake itself; the kext says no, as the host's station does it.
- **An arm64 kernel checks each call** through a class's table by a number made of the method's name
  and class, so a declaration with another name than the kernel's own panics at its first call, where
  an x86-64 guest runs. `make -C guest/wlan kernel-check` holds an arm64e build to a table of one
  release's numbers and class sizes (guest/tools/kc-signing.py says how).
- **6 GHz is for macOS 26.** `ReimsWlan.kext` names the band's channels to macOS, and says so to the
  device as it turns the radio on (`RWL_POWER_SIX`). For a kext that does not, the host's side tells
  of an access point on 6 GHz as one on 5 GHz: the one the host is on, and any whose network is heard
  on no other band.
- **macOS 15 is told of the host's network otherwise.** To have macOS ask for the host's link, the
  kext tells the family of the network and then asks it to join. macOS 26 keeps a scan's result at
  any time. macOS 15 drops one while no scan runs, so there it is told of as a network heard outside
  a scan, 0.1 s before the request, which waits for a scan that runs.
- **It loads dormant**, for Graft to bind to the guest's Wi-Fi family with SIP on, and starts on the
  builds `src/RwlnBuild.hpp` lists. A build is listed once a guest has run on it: macOS 26.6.1,
  26.7.2 and 26.7.5, each through a login, joins, a person's disconnect, Wi-Fi off and on, and a
  wake; macOS 15.8.2, 14.8.9, 13.7.8, 12.7.6 and 11.7.11 through the same, and 15.7.9 through a
  login, a join, and Wi-Fi off and on; and 26.6.2 through the same as 26.7.2 but for the wake, and
  an AirDrop transfer each way; and 15.8.5 through a login, a join, a person's disconnect and an
  AirDrop transfer each way, and 14.8.10, whose kernel is 14.8.9's, through the same but for AirDrop, by
  which it only received, all of these on made-up networks and with no real radio; and
  arm64 macOS 26.6.2 through a login, joins, Wi-Fi off and on, and a restart, and 14.6.1 through a
  login, joins, and Wi-Fi off and on, on made-up networks too. One that lies between two of those is
  listed without a run where its Wi-Fi is the same as theirs in all that the kext uses: macOS 15.8,
  15.8.1, 15.8.3, 15.8.4, 26.7, 26.7.1, 26.7.3 and 26.7.4. On another one, Graft refuses it by
  name where a class has another size or slot count, or its unanswered requests are in another order
  than in Apple's own Wi-Fi driver, whose classes `src/graft.json` names as siblings. Where all of
  that is the same the kext refuses by itself, as neither can tell that a request's data is laid out
  the same: the kernel's version is then on the device in the registry, as `ReimsWlanUnknownKernel`.
  The guest then has its wired card.
- **The list is reims-ctl's too.** The comments in `src/RwlnBuild.hpp` name each kernel's macOS
  releases, and reims-ctl's build reads them (`crates/reims-ctl/src/wlan_builds.rs`), so it tells a
  user of no other releases than the kexts start on.
- **On a build that is not listed the kext looks before it refuses** (`src/RwlnTypes.hpp`; for macOS
  14 to 26 on x86-64, the kext without AWDL). Apple's kexts have a record of each type they
  allocate, with its name, its size and which of its eight-byte fields are pointers, and
  `src/RwlnBuild.hpp` has a sum over those of `IO80211Family` and `IOSkywalkFamily`. It reads the
  running ones, inside the segments their headers name, and compares. `RWL_REG_DRIVER` takes what it
  found as a small number, once a boot, and 1 from a kext that starts; QEMU passes it to the library,
  which logs it, and `reims-ctl report` tells it in a sentence. The sums themselves are in the
  registry, as `ReimsWlanTypes`. The kext starts none the more: no type's record says what a
  request's block means, and most of those blocks have no record or one with their size alone.
- **What a new build of Apple's has changed so far** (**read** from the kernel collections of macOS
  14.8.9 and 14.8.10, 15.7.9 to 15.8.5, and 26.6.2 to 26.7.5): within a release all the records are
  the same. Of the Wi-Fi family's functions none differ in the two of 14, two do from 15.8.2 to
  15.8.5 and from 26.7.2 to 26.7.5 (`bpfTapInput` and `updateCountryCodeProperty`), and dozens from
  26.6.2 to 26.7.2, nearly all of Wi-Fi Aware and none of a join. macOS 15.8 and 15.8.1 differ from
  the builds before and after them in seven, all of Wi-Fi Aware, which the kext never lets macOS
  start. Between releases dozens of records differ:
  from 14 to 15 there are 74 changed, 6 gone and 123 new, from 15 to 26 67 changed, 1 gone and 4
  new. So a new build of a release we have is likely to need only its place in the list. It gets
  that after a comparison of the records and of the code, and after boots, unless it lies between
  two that have booted.
- **One gate**: the family's work queue's. Its timers, and with them each pass over the device's
  rings, run on a kernel thread that holds the gate and is not the queue's own, where the family
  panics on a change of the link.
  The network controller's command gate is moved to the same queue (`shareGate`): on another loop
  the two gates wait for each other as Wi-Fi is turned off with AWDL on.
- **The link is the host's** (`src/RwlnLink.hpp`). Joined from the guest, macOS is told of it as the
  join's answer. One the host has by itself is told only once macOS has asked to join it, which the
  kext has it do through the family (`takeLink`), with no password asked and none saved. Where the
  host moves to another access point of the same network, the link stays: to macOS the access point
  it joined is on another channel now (**measured** on made-up networks alone, macOS 15 and 26). No
  leave takes a link of the host's own out of the guest, a person's disconnect among them, as
  nothing tells it from macOS's own leaves: the link is back 0.5 s later, and later for each
  further leave in a row, up to 30 s, until one has stood for 30 s. Wi-Fi turned off in the guest
  keeps it away. Only a connection made by the guest can be replaced or ended by the guest,
  as macOS also asks to join other networks by itself. On macOS 14 and older, an end macOS
  asked for is told with 802.11's reason 8. With any other, airportd takes the link for lost
  and leaves whatever network it is on by then (`rwlnLinkReason`).
- **`RWL_REG_LINK`** says whether macOS has the link. QEMU keeps the wired card's link down only
  while it is 1, so a guest whose Wi-Fi does not start keeps its wired network.
- **What it counts** is in the registry, on `ReimsWlanInterface`: states, counts and the last event
  it refused, and never a name, an address or a key.

---

## 10. The Rust API (`reims-vgpu`)

The Rust API is owned Rust types over the device, which the C API wraps one to one; api.md section
3 lists them.
- **Objects.** `GraphicsDevice`, made from one `GraphicsConfig` whose callbacks are closures. A
  create answers a `Result`, whose `Error` names what refused it. The last drop of a device is its
  end: its window closes and its threads end, waited for by nothing.
- **Generic over the platform.** The types are generic over an `ApiPlatform` (core's `Platform`,
  plus the process's instance), the OS's default platform by default, so the unit tests run the
  API's forwarding on the fake platform, which gets a fixed screen and no sink, so its windows
  never open.
- **The display thread.** The device's cursor callbacks run on the process's display thread
  (`platform.rs`, D49): one `SerialQueue` made at the process's first device whose host takes the
  cursor.
- **The host's battery.** Each device on the process's platform has a thread (`reims-vgpu.battery`,
  `battery.rs`) that reads the host's battery and tells the device of each change, which tells the
  guest ([graphics-kext/design.md](graphics-kext/design.md), "The host's battery"). It sleeps
  between its reads, and ends with the device, waited for by nothing.
- **The process's platform.** `singleton.rs` makes the one platform on first use: it installs the
  panic hook (6.5), then the stderr logger if `REIMS_VGPU_LOG` asks for it (14). The platform is
  `RtPlatform`, an `ApiPlatform` (`platform/rt.rs`).
- **Entries.** Every public method, and every release of a handle, runs inside `entry::run`: the
  thread is marked as the library's (6.5), and a real pool is open (7.4), so what was autoreleased
  on the thread is released before it returns.
- **The window** (`window.rs`, D51). A `WindowConfig` makes the device's `Window` (the window
  crate's), which keeps its size: the device offers the guest the window's size in pixels, its
  width rounded down to a multiple of 16 and its height to even, as its first mode, then the
  smaller modes of its ratio, and on a screen above 1x one larger mode, 4/3 of its width
  (`reims-vgpu-graphics`' `display::offered_modes`), and tells the guest when the person resizes
  it. At a smaller or the larger mode the window's draw scales the frame to fill it
  (`graphics/sink.rs`, "Sizes"). Once the device exists the window gets
  its sink. `graphics/rt_window.rs`'s sink (`RtScanoutSink`) makes a presenter over a swapchain
  of the window's surface (on macOS one of its `CAMetalLayer`) on rt's device
  (`rt_platform/swapchain.rs`), which draws into the swapchain's next image, commits, and presents
  the image on rt's presenting queue, the one queue rt submits all its work on, once the command
  buffer is scheduled. On Windows, where the GPU's Vulkan driver copies a swapchain's frames into
  the window for the desktop to draw once more, the presenter shows them through a Direct3D 11
  swapchain over the window (`rt_platform/direct_window.rs`) on a screen of 60 Hz or less, and
  through Vulkan's on a faster one (`rt_platform/screen_rate.rs`); the driver is asked which it
  does by two small windows beside the screens as the first sink is made.
  The guest's cursor is the host's cursor over the image, shown while the guest shows its cursor.
- There is no host-object layer: no Metal device, dispatch queue or Objective-C type crosses the
  API as a config, handle or callback a host passes.

---

## 11. The C API (`reims-vgpu-c`), the dist tree and the option ROM

### 11.1 Conventions

The header's comments are the C API's specification; docs/api.md holds the rules across them.
- Prefix `rvg_`. Every function is `extern "C"`, and its body runs in `ffi::export` (6.5);
  `tests/exports.rs` checks both, and that the shared library exports every function of the header.
- The handle is opaque (`handle.rs`). A release of NULL does nothing; any other NULL handle is
  `RVG_ERR_INVALID_ARGUMENT` where the function answers a status, and a death where it does not.
- Every struct the host writes starts with `uint32_t struct_size` (`sized.rs`): a size that is not
  the library's is refused.
- Each object's callbacks are one table with one `ctx` (`table.rs`), and each window's another
  (`window.rs`).
- The release of the process's last device lets go of the GPU devices the platform keeps
  (`GraphicsDevice::let_go_of_gpu`, `RtPlatform::let_go_of_device`), after a wait of at most 5 s
  for that device's threads, objects and GPU work, so that no runtime device is live as the
  process exits ([api.md](api.md), "The process's exit").
- A call that can fail answers an `RvgStatus` (`status.rs`), a plain `u32`, and
  `rvg_status_message` describes each.
- Every call of a host function runs in `ffi::host_call` (6.7).
- The exports are written over `Plat`: `RtPlatform`, and the testkit's `FakePlatform` in the
  crate's unit tests, which then run the product's code.

### 11.2 The header

`include/reims_vgpu.h` is cbindgen's output: `cargo xtask header` writes it, and `--check` fails
when the committed header differs. QEMU's `reims-graphics-pci` and the C harness are compiled
against it.

### 11.3 The dist tree

`cargo xtask dist` (D47) builds `reims-vgpu-c` on the Vulkan platform and writes
`target/dist-vulkan`:

```
include/reims_vgpu.h                   the committed header
lib/libreims_vgpu.a                    the staticlib
lib/pkgconfig/reims-vgpu.pc            the package
share/doc/reims-vgpu/                  the license: LICENSE and LICENSES/, as in the repository
```

`reims-vgpu.pc` takes its prefix from its own path, so the tree can move. Its `Libs.private` lists
the frameworks and libraries a static link of the archive needs. A host that reads the package once,
as meson does at configure, must read it again when it changes (`make qemu` does; lessons.md).
`CARGO_TARGET_DIR` moves the tree with the rest of the build. `dist` builds the crate as a
`staticlib` alone: beside the `rlib` of its manifest Cargo leaves out the release profile's `lto`.
It writes `Libs.private` as rustc prints it for the archive.

On Linux the archive bundles SDL3, which draws the window there (2.2), so it is installed as one
object (`ld -r` of the built archive's members) whose only global symbols are the C API's `rvg_*`
functions, every other made local (`objcopy --keep-global-symbols`): a host that links its own SDL
beside it, as QEMU's `-display sdl` does, keeps its own. `dist` fails where the archive installed
defines any other global.

On macOS the archive is installed the same way: one object (`ld -r -exported_symbols_list`) whose
only globals are the C API's functions, with Rust's standard library in it and no SDL
(`xtask/src/dist/macos.rs`).

On Windows `dist` runs in MSYS2's CLANG64 environment and builds for `x86_64-pc-windows-gnullvm`,
the MinGW target whose archive QEMU's Windows build links (qemu.md, "Windows hosts"). COFF has no
relocatable link that keeps the objects' COMDAT sections (lld makes none, and GNU `ld -r` leaves
symbols lld refuses), so the archive's objects stay as built and `llvm-objcopy --redefine-syms`
gives every global they define but the C API's functions the suffix `.rvg` (`SDL_Init.rvg`), with
its `__imp_` name: a host's own SDL, or any C name, never binds to them, and `dist` fails where the
objects define another global. rustc's raw-dylib import members, named after their DLL, stay as they
were (`xtask/src/dist/windows.rs`).

### 11.4 The option ROM

`firmware/` is the reims-graphics device's EFI option ROM: an x86-64 UEFI boot-service driver in C,
which an x86-64 guest's firmware runs. reims-ctl carries the prebuilt ROM,
`firmware/prebuilt/ReimsGraphics.rom`, and names it as the device's `romfile`; QEMU's device has no
default ROM.

```
Makefile                     clang and lld: the image, then the ROM; prebuilt and prebuilt-check
prebuilt.sh                  writes prebuilt/ReimsGraphics.toml, the record of the ROM's sources
prebuilt/                    ReimsGraphics.rom and its record
src/ReimsGraphics.c          the entry point, the driver binding and the control ring
src/ReimsGraphicsOutput.c    the Graphics Output Protocol
src/ReimsGraphicsName.c      the driver's and the controller's names
src/ReimsGraphicsMode.h      the size of the one mode it offers, which a test runs on the host
src/ReimsGraphics.h          the driver's private data, over the wire's header
src/Uefi.h                   the part of the UEFI specification the driver uses
src/ReimsGraphicsRom.S, src/OptionRom.S   the ROM around the image: the 0x55AA header and the PCIR structure
```

**What the driver does.** `Start` resets the device, adopts the control rings' counters, asks the
device for its displays and offers one mode: the preferred mode of the first connected display, or
1920 × 1080 when there is none. A display smaller than 640 × 480 either way, such as a window tiled
464 × 1054, gets the smallest mode of its shape that is not, 640 × 1454, which the window shows
scaled down (`ReimsGraphicsMode.h`): EDK2's text console centres 80 columns by 25 rows on any mode,
and drawing a line on a smaller one stops the firmware with a fault. The guest's kext offers the
window's own size again once it starts. The framebuffer is the region's memory from
`RGFX_ALLOCATIONS_OFFSET`, and `SetMode` points the display at it with `SET_SCANOUT`. Firmware
takes no interrupts: a command polls the completion ring for its answer. The registers, rings and
commands are the wire's, from `crates/reims-vgpu-graphics/include/reims_graphics_wire.h`.

**The build.** `firmware/Makefile` compiles the C freestanding for `x86_64-unknown-windows`, whose
default calling convention is the Microsoft x64 one UEFI uses, at `-Os` with `-Werror`; `lld-link`
links it as an EFI boot-service driver, and the assembly lays the ROM header and a PCIR structure
around the image. The bytes are the compiler's: Xcode's clang and a Linux host's build different
ones from the same sources. So `make -C firmware prebuilt` rewrites the committed ROM on a Mac with
its record, `prebuilt/ReimsGraphics.toml` (the sha256 of each file it was built from and the
compilers), and `make -C firmware prebuilt-check`, which `cargo xtask check` and reims-ctl's tests
run, fails where a file the record names has changed. Of the wire header the record takes only the
definitions whose names the ROM's sources hold, and those that these use, so a new op of the wire
needs no new ROM. `prebuilt.sh` finds them in the sources, both as it writes the record and as it
checks it.

**Its conventions.** The C follows EDK2's style and the UEFI specification's names (`EFI_STATUS`,
`gBS`, `IN` and `OUT`), not the Rust conventions of section 17. `Uefi.h` declares only what the
driver calls, and keeps every table's offsets by declaring the services it does not call as opaque
pointers.

### 11.5 The driver module for Ambrosia

`firmware/ambrosia/` is the device's driver module for Ambrosia, the boot firmware of arm64 macOS
guests on QEMU's `vmapple` machine: what the option ROM is to an x86-64 guest's firmware. Ambrosia
loads the module from its configuration bundle, whose `config.plist` names it (`Graphics` >
`Driver`), and calls its entry point once, before it reads the guest's disks. On the framebuffer the
module returns it draws the Apple logo, read from the guest's disk, or its log where the boot stops
or the disk keeps no logo, and it hands the framebuffer to the kernel in the boot arguments, whose
console draws there in turn. The interface is revision 2 of Ambrosia's graphics driver interface,
which `AmbrosiaGraphics.h` declares; Ambrosia's own repository documents it. Revision 2 adds only
the framebuffer's `Displays`, how many displays the device drives, which revision 1 kept zero; the
module runs on Ambrosia's revision 1 too, as before, and sets the word only where Ambrosia gives
revision 2 or later.

```
Makefile                 clang and lld: the module, build/ReimsGraphics.elf, and a bundle that starts it,
                         build/ReimsGraphics.cpio (make bundle); our configuration's bundle,
                         build/Config.cpio (make config-bundle); the guest probes (make guest-tools)
ReimsGraphicsModule.c    the entry point: the device's BARs, its control ring and its mode
AmbrosiaGraphics.h       Ambrosia's graphics driver interface, revision 2
config.plist             the bundle's configuration: the module, and the vtables of IOMobileFramebufferLegacy
                         and its superclasses, IOMobileFramebufferService and IOMobileFramebuffer, whose
                         slots' pointer-authentication discriminators Ambrosia reads from the Boot KC and
                         hands over, for Graft to sign the arm64e display's vtable with
                         (Kernel > ExportVtableDiscriminators); and the kernel patch that refuses Intel
                         programs, which would panic a VM's kernel (Kernel > Patch; the file says why)
tools/stage-config.py    our configuration: config.plist with a Kernel > Add entry for Graft and each
                         of our two kexts, after checking each is an arm64e kext with its identifier,
                         and the displays' nodes in the device tree (Graphics > DisplayNode)
check-boot.sh            boots an arm64 guest with a bundle and checks the boot (docs/qemu.md,
                         "arm64 guests: the boot check of our configuration")
```

**What the module does.** It finds the device on bus 0, gives BAR 0 an address at the start of the
PCIe window Ambrosia names and BAR 2 the first address after it aligned to its size, where the
guest's kernel keeps them, and turns memory decoding on. Then it does what the option ROM's `Start`
and `SetMode` do: it resets the device, adopts the control rings' counters, asks for the displays,
takes the preferred mode of the first connected display, or 1920 × 1080, with rows a multiple of 256
bytes (a small display's as it is, since Ambrosia's console draws at any size), and points the
display at the region's memory from `RGFX_ALLOCATIONS_OFFSET` with `SET_SCANOUT`, polling the
completion ring for each answer. That memory is the framebuffer it returns. It turns on neither bus
mastering nor MSI-X, and leaves the scanout set, for the kernel.
It returns 1 where bus 0 has no device, and 2, saying why in Ambrosia's log, where the device can't
be driven; Ambrosia then boots with no console but the UART.

**Its displays.** Where Ambrosia gives revision 2 or later and the device offers `MULTI_DISPLAY`
(a device of two displays or more), the module takes the feature between the reset and
`DRIVER_READY`, as the kexts write their features, so the `DISPLAYS` answer lists every display.
It returns their count, at most four, in the framebuffer's `Displays`, and fits its mode to display
0's scanout room, the span's share of each display rounded down to `RGFX_SCANOUT_ROOM_ALIGN`, as
the host splits it; its log line ends `, N displays`. The console stays display 0's. Under
revision 1, or on a device of one display, it takes no feature and sets no count, as before.

**The display's node.** IOMobileFramebuffer.framework finds an arm64 guest's displays by counting
the children of `IODeviceTree:/arm-io` whose `device_type` is `display-subsystem`, once in a process,
and waits up to 30 seconds for as many IOMobileFramebuffer services as it counted; a count of 0
leaves the process with no display. Our kexts are in the auxiliary kernel collection, whose kexts
the kernel registers after WindowServer has counted, so the node must be in the device tree before
the kernel starts. (Ambrosia's `Early`, which our configuration sets, has the kernel register them
before user space, so WindowServer's wait doesn't run out:
[graphics-kext/design.md](graphics-kext/design.md), "Displays that come after WindowServer's wait".
A firmware without it is served by the node.) Our
configuration's `Graphics` > `DisplayNode`, the list `reims-display0` to `reims-display3`, has
Ambrosia 0.1.3 or later add `/arm-io/reims-display<i>` with only a `name` and that `device_type`
for each display the module reports (one, display 0's, under Ambrosia's interface revision 1), and
ReimsGraphics uses each node as its display's, attaching one of its own for display 0 only where
none was placed. No personality matches the node: ReimsGraphics matches the PCI device, as
Graft's activation gate requires. The module's bundle alone (`make bundle`) gives no node, since
nothing would publish the service a process waits for.

**The build.** The module is an ELF64 aarch64 static PIE, the format Ambrosia loads: clang compiles
the C freestanding for `aarch64-unknown-none-elf`, position-independent and with strict alignment,
and `ld.lld -pie --no-dynamic-linker -z text` links it with no `PT_INTERP`, no relocations but
`R_AARCH64_RELATIVE` ones, and the entry point as its `e_entry`. The PCIe window is device memory
to the module, so it reads and writes the rings 8 bytes at a time with plain loads and stores
ordered by `dmb sy`, where the option ROM uses acquire and release atomics. Its C follows the option
ROM's style, on `stdint.h`'s types, since it has no UEFI.

---

## 12. QEMU

`vendor/qemu`'s `reims-graphics-pci` (`hw/display/reims-graphics-pci.c`) is plain C on the C API,
the device's transport: BAR 0 is the library's registers with the MSI-X table, BAR 2 the library's
region, and the control ring's doorbell an `ioeventfd` the library's control thread polls, so
ringing it never runs the library on the vCPU. So is a command queue's plain doorbell where the
library routes it (`route_doorbell`; [graphics-kext/design.md](graphics-kext/design.md), "Routed
doorbells"): an `ioeventfd` matching the ring's id signals the eventfd the queue's thread polls. Meson finds the library as
`dependency('reims-vgpu', method: 'pkg-config', static: true)`, the package `cargo xtask dist`
writes (11.3), so `libreims_vgpu.a` is part of QEMU's binary. Under `-display none` the library
opens the device's window; the console shows what the display shows, its surface the memory of a
frame `rvg_graphics_device_display_frame_at` gave on a thread of the device's pool, and takes the
guest's cursor from the cursor callbacks. [qemu.md](qemu.md), "The reims-graphics device", describes it, its
configure lines (`make qemu`), the VM boot method and the results.

---

## 13. Tests

The codebase is its own reference: its unit tests record what it does, and a change passes
everything its predecessor passed. [testing.md](testing.md) says how the code is tested.

### 13.1 `cargo xtask check`

Before a branch merges: the paths' check (every path `git ls-files` lists, the reims-ctl and
reims-restore workspaces' among them, checks out on Windows, with no device name Windows keeps, such
as `aux.rs`, no character it refuses, no name ending in a dot or a space and no two paths that
differ only by case), the testkit manifest check (D50), the check that no value with
a `Drop` is built where a call may not take it (`xtask/src/eager.rs`), `header --check` (11.2),
the prebuilt records' checks (the option ROM's and the guest's kext set's), `cargo fmt --check`,
`clippy -D warnings` over every target with every feature, and `cargo nextest run --workspace
--no-fail-fast` (each test in its own process, in the order `.config/nextest.toml` sets), with the
testkits, which the crates' dev-dependencies turn on. On a Mac and on Linux the check also runs
clippy for the Linux targets that are not the host's own, of `x86_64-unknown-linux-gnu` and
`aarch64-unknown-linux-gnu`, which type-checks every Linux file with SDL left unbuilt (C's `char` is
signed on the first and unsigned on the second), and for `x86_64-pc-windows-gnullvm`, the Windows
the library ships for, which type-checks every Windows file the same way.

With `--since REV`, clippy and the tests take only the crates the changes since REV reach
([development.md](development.md), "Build and test"), and the rest runs as it does without.

### 13.2 The testkit

`core::testkit`, under `cfg(any(test, feature = "testkit"))`:
- **`FakePlatform`**: every platform trait over small object models, logging each call whose
  position is observable (4.3) and scripted by `Faults` (nil, error, raise or crash at the nth call
  of a selector on a class). A scripted raise is decided by the send's `Policy`
  (`testkit/script.rs`), as the platform decides the same call (4.6). A free call answers from
  the model and is not logged.
  Its models keep what the contract sees: fresh numbering, and command buffers retaining what they
  reference until completion.
- **Memory**: `GuestRam`, a VM model with remap aliasing and maximum protection, `VirtualClock`
  with both deadlines.
- **Threads**: `FakeThreads` (std threads, recorded).
- **Harnesses**: `capture` (`catch_death`, `expect_death`, `expect_hang`), and `child`, which re-runs
  one test in a child process to read what it writes on stderr; `logs`, a capture of the `log`
  crate's lines.

Tests assert what the guest and host observe: guest bytes, MMIO reads, interrupts, host calls in
order, outcomes, object creation and release order, and the ordered Metal calls
in the fake's log. They never assert internal field values, and assert a log line only where the
line is the point of the test (14).

### 13.3 The real platform

The Vulkan crate's tests run its platform on an rt device of the host's GPU, strict
(`answer::strict`), the one the platform picks (`device_choice`). On a Mac it is over Mesa's
KosmicKrisp (`os/macos/rt_driver.rs`), which `cargo xtask check` links in `../lib` of each test
binary's directory, as rt's floor refuses MoltenVK. No test reads answers recorded from Metal.

### 13.5 The C API's harness

- **The C harness**: `tests/c_harness.rs` builds `tests/c/harness.c` as C11 against the committed
  header, links it to the crate's shared library and runs it, and checks that the header compiles
  alone as C++17 and, on macOS, as Objective-C.
- **The exports**: `tests/exports.rs` (11.1).

13.4, 13.6 and 13.7 are retired: the loom models, the behaviour-lock suite and the smoke went with
Apple's paravirtualized device.

---

## 14. Diagnostics

- **A line**: `log::error!`, `warn!`, `info!` or `debug!`, under its module's path as its target,
  formatted on the caller's thread and, for stderr, written by the log's own
  (`reims-vgpu.log`, `core/logging/writer.rs`): no thread waits for the file stderr is. A host's
  hook is called on the caller's thread. Warn is guest or host input refused and handled, error a
  failure the host's operator should see, info lifecycle, and debug detail.
- **Its arguments** are evaluated only when a logger takes the line. A value a line shows whose read
  has an effect (guest memory, which can die; a question to Metal) is read before the line,
  unconditionally and in the same order, so the process does the same with logging on or off.
- **Where lines go** is `logging.rs`'s: the host's own `log` logger, or with `REIMS_VGPU_LOG` the
  library's, to stderr.
- **What waits is bounded and written at the end.** Past 8 MiB waiting, debug and trace lines are
  left out first, and one line counts them. A death, a panic of the library's, the exit and a
  quiesce that has the host end with `_exit` write what waits before they go on, for 2 s at most.
  A signal's death loses what waits. In a DLL on Windows,
  whose exit handlers run once the system ended the other threads, the thread that is left writes
  it and waits for nothing (`os/windows/exit.rs`).
- **Once per kind.** The library's logger writes a warn or error line, and an info line that names
  a `kind`, once per kind: its call site and the class of the cause it names
  (`kind:% = error`), the later ones at debug and counted. Its count of them, and the degradation
  counts (`answer::write_counts`), are written at each device reset and at the exit
  (docs/conventions.md). A line on a per-event path is debug or trace.
- **Tests** that are about a line read it through `testkit::logs::capture`, which relies on
  nextest's one process per test.
- **A fault on Windows** (an access violation, an illegal instruction, a stack overflow, and the
  other exceptions that end a process no handler takes them in) writes its lines on stderr before
  any frame's handler sees it: `reims-vgpu: exception <code> at <module>+0x<offset> (…)`, the
  callers the modules' unwind tables name, and the thread's name (`reims-vgpu/src/faults.rs`, a
  vectored exception handler the panic hook's install adds, 6.5). It takes nothing, so the process
  goes on or ends as it would have, and each site writes its lines once per process. Where
  Windows Error Reporting writes nothing, the exit status is otherwise all a fault leaves.

Kept: every read a line's arguments did, before the line. Free (diagnostics): the text, targets and
levels of lines.

---

## 15. Guest memory, lifetimes and drop order

### 15.1 Guest memory

The guest's RAM is the host's memory map (`memory::MemoryMap`, from the config's `RvgMemoryMap`),
with the files behind its ranges. The library reaches it only through the host's mapping, by copies
and through the platform's imports of it (on Linux, views of the guest's pages mapped from their
files, and dma-bufs of them, `reims-vgpu-vulkan/src/os/linux`), never through a Rust reference
(D18). The device's own memory is its region, BAR 2, which the library maps, or the host gives
(`RvgGraphicsDeviceConfig`'s `region_memory`), and the guest maps write-back.

The guest's Shared pool (`pool.rs`, api.md "The guest's Shared pool") is a range of guest physical
addresses with no RAM under it. The host names the addresses it can give in the config, and the
device takes as many as its GPU device's memory heaps hold, every heap summed, at most the guest's
RAM that the config's memory map holds (`pool_range` in `graphics.rs`, `PoolConfig::sized`, the
sum from `GpuDevice::memory_heaps_total`), which the host then reserves (`rvg_graphics_device_pool_range`). The pool's taker takes Shared blocks from its
block source for the pool's own asks, and a take that fits no piece takes a block of its own length
on its context's take worker, so only that take waits for the source's allocation. The pool's thread
places each block, the takes' first, at the range's lowest free 2 MiB-aligned address, carves a
take's block for it at its piece's first byte, and has the host map it there (`pool_add`), while the
take's worker zeroes the carve; a piece is found only once the host says it is in (`pool_added`).
The source is rt's blocks (`pool::RtBlocks`, the platform's `ApiPlatform::block_source`), each known
to its device while handed out; the testkit's platform gives `HostBlocks`, the
process's own memory, in the same shape (`take_block`, `release_block`). The one exception to "GPU
memory is the runtime's" (docs/conventions.md) is here: where the host says its hypervisor takes no
cacheable mapping of the GPU's own memory as guest memory (`pool_host_memory`, which QEMU sets under
Linux's KVM on arm64 without `KVM_CAP_ARM_CACHEABLE_PFNMAP_SUPPORTED`, from that query alone), the
source is `pool::HostMemoryBlocks`: memfds of the library's own that rt imports as dma-bufs, its
existing import, which the host maps into the guest as it maps the guest's RAM. The device's start
imports one and gives it back, and is refused (`RVG_ERR_HOST_RESOURCES`) with one line where the GPU
refuses it; it never falls back to the GPU's own memory, which that hypervisor refuses. The start
line names the form taken (`graphics.rs`, `PoolMemory`). Its known gap is [qemu.md](qemu.md)'s,
"arm64 guests". A piece the pool asks for
itself is one of metal2vulkan-runtime's units, 16 MiB (`BLOCK_LEN`, read from rt), and a take longer
than a unit has a piece of its own length. A piece's length is its block's, the source's rounding of
the length asked (rt's 64 KiB, or the GPU's `bufferImageGranularity` where larger), and need not be whole 2 MiB: pieces start 2 MiB-aligned (`PIECE_ALIGN`),
and carves stay on 64 KiB. The pool keeps 64 MiB of empty pieces as headroom
(`HEADROOM`), from the guest driver's take of `POOL` on (`Host::pool_taken`), so the guest's first
takes find them. While the guest presents, a use of one has a block made only below 32 MiB
(`DRAWING_HEADROOM`) and the rest at its first half second with no present, as a driver's allocation
may hold the display's submits. The pool gives a piece above them that stays empty past `RELEASE_DELAY` back to the
source, which keeps it ready or frees it. While the guest draws, those pieces stay until its first
half second with no present and no commit, or 5 minutes, as a driver's free may hold a frame's
submits (`pool.rs`, "While the guest draws"). Before a block goes back the pool takes its piece out of
the lookups, asks the host to remove it (`pool_remove`) once the device's holds on it are gone, and
gives the block back once the host says it is out (`pool_removed`), its thread waiting for neither
meanwhile, so the source may free any block it gets back at once: no guest access and no thread
touches it. A block taken again is placed and mapped anew. The device's drop closes the pool after
its windows: the pool's threads end, the pool waits for every hold, gives every block back and lets
go of the source, which frees them; the host has removed every piece before the release (QEMU at its
teardown), so the pool asks it nothing then.

### 15.3 Drop order is explicit

A type whose fields' drops have effects in an order the API shows has an explicit `Drop` that takes
them in that order: the graphics device closes its pool, then its windows, before the device ends
(`reims-vgpu/src/graphics.rs`). Field
declaration order is never relied on. The same holds for locals whose drop reaches the host or the
guest (7.4): each is a named `drop` or a binding that outlives the call, never a temporary's end.

### 15.5 A VM's suspend

`reims-ctl suspend` has QEMU migrate the VM to a socket, packs what it writes into files on every
core (`crates/reims-ctl/src/suspend/packed.rs`) and ends QEMU, and the next start unpacks them into
another one (`crates/reims-ctl/src/suspend.rs`). QEMU gives the guest's memory over up to eight
channels, one a CPU of the VM, each in a file of its own and all packed by the same threads, one a
CPU thread of the host, and the devices' state over its first stream. One from before 2026-12-29
gives all of it over that stream, and so does an arm64 VM's, as no save of one over channels has
been tried. The guest goes on at the instruction it stopped at, so all it holds of the GPU has to be
there again: its objects by their ids, and every GPU address it was given. The library keeps what
that takes only where the platform's blocks can be taken again at their addresses in another process.

- **Kept while the guest runs:** each object's entry holds the create message that made it and its
  parents' records (`graphics/decode/record.rs`), and drops them with the object. An import whose
  addresses the guest holds is made in whole granules, so that a later process can place it again
  (`reims-vgpu-vulkan/src/rt_platform/buffer.rs`, "An address taken again").
- **The save** (`graphics/snapshot.rs`, `VgpuSnapshot`): the device quiesced and the GPU's work ended;
  the rings, the display and the objects' records; the capture of every block and import, which is
  what the driver needs to give an address again; then the blocks' bytes and the textures' contents.
  The finished save is then read as a load would carry it out, and refused where that would fail.
  Where the driver gives no import back at its address (Mesa's for Intel), a buffer over one is made
  again at another, and the save is refused while something of the guest's may hold the old one
  (`graphics/decode/imports.rs`). A shader that was bound the buffer may hold it only where its
  code can keep an address it is given: the save asks the runtime that of each pipeline state the
  buffer was bound with (`graphics/decode/escape.rs`).
- **The rings meanwhile.** The host writes the guest's RAM, the rings' pages among it, before it asks
  for the device's state, which counts the rings. So nothing goes onto a completion ring between the
  quiesce and the end of the save: an event is owed instead (`Shared::post_event` in
  `reims-vgpu-graphics`). The distance the person moves the pointer or scrolls in that time is
  dropped as the device goes on; the buttons as they were left, and a gesture's beginning and end,
  reach the guest then.
- **An open video** is saved as the part of its stream that the next pictures predict from, which its
  decode session keeps as it decodes (`reims-vgpu-video`'s `codec/kept.rs`), and not as the
  hardware's pictures. The session made again hands them to its decoder before its next picture
  (`graphics/video_host.rs`, "A session saved"). An encode session refuses the save.
- **A session of VideoToolbox's paravirtual path** (an arm64 guest's video, and AV1 in an x86-64
  macOS 14 guest) lives on a thread of its own, which has the guest's messages in turn. As the guest
  stops, each decoder's session stands still: it ends the message in hand without waiting for the
  guest, and a frame whose buffer the guest had not lent is carried out from its start later. The save
  writes the session with its stream since the last key picture, and the load makes it again under the
  guest's UUID (`reims-vgpu-video`'s `paravirt/decoder.rs`, "A save of the VM"). An encoder's session
  refuses the save.
- **An indirect command buffer** is saved as its block's bytes and what the CPU set of its commands
  that no byte holds: each one's own pipeline state, its draw's primitive type, its strides and its
  barrier (`reims-vgpu-vulkan/src/rt_platform/icb.rs`, "What no record holds"). A load sets these
  again ahead of the bytes.
- **The load** goes into a device that has made nothing on the GPU yet (`loads_snapshot`). It takes
  every block and import at its address first, then makes the objects in the order they were first
  made, checks what each answers against what the guest read of the first one, and gives the bytes
  back. A load that fails returns what it took, and the guest does not run.
- **What the guest says once.** The guest goes on where it stopped, so a command its driver sends as
  it starts, or as something of it changes, is not sent again: the devices it scrolls with, that it
  reports its hidden cursor's places, its displays' places in its desktop, its cursor, the cursor's
  colour chain and the refresh rate it set. The device's snapshot holds each
  (`reims-vgpu-graphics`'s `snapshot.rs`). The device's state is taken apart by name for it, so a new
  field does not compile until it is kept or let go of there, and
  `every_command_s_state_survives_a_load` fails for a command of the wire with no line of its own.
  What it told of its Metal bundle, and that its driver left the device, the host is told again as
  the VM is loaded, as reims-ctl reads both from the log of the QEMU that runs.
- **The windows across it.** While the device is quiesced a window's close tells the host nothing: it
  says that the VM is being saved (`reims-vgpu-window`'s `close.rs`). A load opens each window at the
  size the guest was last told of its display, so a window the person resized comes back at its size.
  The guest is told of no other modes until the window has drawn, and then only where they differ
  from those it knew.
- **Nothing ends the VM by accident meanwhile.** QEMU holds a shutdown until the migration has ended
  ([qemu.md](qemu.md)), a stop of reims-ctl waits for the save, and a forced one gives it up.
- **The same GPU, driver and build alone:** the replay identity (`pool/replay_identity.rs`) goes in the
  save's header, and a load compares it before it takes anything. reims-ctl keeps the QEMU a VM was
  suspended on with its state, so an update of the library does not end the way back.
- **Refused in words:** every reason is a sentence for the user (`refused.rs`, `Refused`), which QEMU
  passes on as its migration's error, and the VM runs on. What refuses a save is a driver that gives
  no block again at its address, a video encode session, VideoToolbox's paravirtual path's among them,
  a decode session whose stream has run past its bound (64 MiB) since the last picture a decoder can
  start at, an object in memory its app gave back since, a command of an indirect command buffer that
  draws with a pipeline state its app has let go of, and work the guest still waits for.

15.2 and 15.4 are retired with the paravirtualized device's two-tier lifetimes and device state.

---

## 16. What the contract keeps

Where the contract leaves the code free, it is plain Rust. The mechanisms below exist because what
crosses the API, or the platform under it, forces them.

| mechanism | where | forced by |
|---|---|---|
| a real autorelease pool around each unit of work, and a last-resort one on the library's threads | `rt/pool.rs`, `rt/queue.rs`, `reims-vgpu/src/entry.rs`, `reims-vgpu-vulkan/src/os/macos.rs` | KosmicKrisp and Foundation: what they autorelease must go at the unit's end, as a host in C has no pool of its own |
| a raise as a value, and `no_catch` where no frame handles it | `raise.rs`, `reims-vgpu/src/entry.rs` | where a run dies: a raise no frame handles ends the process at the send that raised (6.2) |
| every Objective-C call inside a catch: the message layer around AppKit, `host_call` around every host call | `reims-vgpu-vulkan/src/os/macos/msg.rs`, `reims-vgpu-c/src/ffi.rs` | an exception out of Metal, Foundation or host code ends the process at the call (D35, 6.7) |
| one typed call per Metal method, each ordered call where its caller makes it, with raw guest values; descriptor values applied to real descriptors in a stated order | `platform/`, `reims-vgpu-vulkan/src/rt_platform/` | Metal's results, aborts and numbering (resource indices, GPU addresses) follow the calls a process makes (D4, D5) |
| one display thread per process for the cursor callbacks | `reims-vgpu/src/platform.rs` | the order of the cursor callbacks across devices (D49) |
| a window that closes at the device's release first, and waits for nothing, the main thread included | `reims-vgpu/src/window.rs`, `reims-vgpu-window/src/handle.rs` | a host whose main thread creates the device before it runs its run loop (D51) |
| `extern "C"` exports, each inside `ffi::export`, and the library's panic hook | `reims-vgpu-c/src/ffi.rs`, `singleton.rs` | the header: nothing unwinds into the caller, and a panic of the library's ends the process before any drop (6.5) |

---

## 17. Conventions

Names (17.1) and odd behaviours (17.2) are [conventions.md](conventions.md)'s. Here is what core's
lints hold its code to, which code cites by these numbers.

### 17.3 `unsafe`

Core denies `unsafe_code` at its root (D43). It is allowed, with a `// SAFETY:` comment per block
(`clippy::undocumented_unsafe_blocks`), only in:
- `platform/host_range.rs`: `HostRange`'s constructor;
- the testkit (`clock.rs`, `guest_ram.rs`, and `child.rs`, which sets a child's core limit before it
  runs).

The Vulkan crate, the window crate, the API and the C API use `unsafe` at their
FFI edges and where they make a no-copy buffer over memory they hold mapped.

### 17.4 Lints and integers

Core denies `indexing_slicing`, `unwrap_used`, `expect_used`, `panic`, `unreachable`,
`disallowed_types`, `disallowed_methods` and `mod_module_files` everywhere, and `as_conversions`,
the lossy casts, `integer_division_remainder_used` and `undocumented_unsafe_blocks` outside tests.
Arithmetic uses std's explicit forms; `num.rs` holds the rest: wrapping alignment, the lossless
`usize` conversions, and the integer results the guest sees, each a named rule that says why it is
kept. It alone may use `as` throughout; elsewhere a cast stands under an `#[expect]` of its own,
with its reason.
