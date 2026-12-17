# The dGPU oracle probes

Small Metal programs of our own that measure what a real Mac GPU does where Metal's documented
contract leaves room: when CPU and GPU writes meet, what render passes keep, what the device
orders on its own, its timing, its errors and its answers. Run them on an Intel Mac with an AMD
discrete GPU and an Intel iGPU (the x86-64 guest's frame of reference), and on an Apple-silicon
Mac where it shows the gap. What they found is in
[docs/graphics-kext/dgpu-oracle.md](../../../../docs/graphics-kext/dgpu-oracle.md).

| probe | answers |
|---|---|
| `oracle_iosurface` | when a texture over an IOSurface sees CPU writes, and when the surface's pages see GPU writes, with and without `IOSurfaceLock`, in one process and across two; the cost of each sync; with FORMAT `420v` or `x420`, the same of the textures a VideoToolbox encoder reads over its source's two planes (a CVPixelBuffer's), written by the CPU in this process or another (`source`), and the cost of their reads (`srctiming`) |
| `oracle_storage` | Managed buffers and textures with and without `didModifyRange:` / `synchronizeResource:`; Shared textures; linear textures over Shared and Managed buffers, their `replaceRegion:` and `didModifyData` among them, and the offsets and pitches each form of a texture over a buffer takes; no-copy Managed buffers; argument encoders writing Shared and Managed argument buffers; Shared buffers written while the GPU runs |
| `oracle_passes` | what load and store actions (`DontCare`, `Clear`) leave in color, depth, stencil and MSAA attachments; memoryless textures, framebuffer fetch, raster order groups and tile pipelines |
| `oracle_cmdbuf` | the order the device keeps for tracked and untracked resources, fences, barriers and command buffers; scheduled and completed timing, handler threads and order, GPU times (one long buffer's among them), asynchronous pipeline creators; when the CPU sees a shared event's signal from the middle of a buffer; when the command-buffer SPI `encodeSignalEventScheduled:value:` signals its event, and with which value and order against the buffer's other signals and waits (`schedsig`); what `encodeSignalEvent:value:` and `encodeWaitForEvent:value:` do with an encoder of the buffer open (`evsig_open_*`, `evwait_open_*`), and the buffer's other calls with one open: a commit, an enqueue, a second encoder, a handler added, a debug group pushed, and an encoder let go without its end (`open_*`) |
| `oracle_caps` | limits, feature answers (public and the SPI getters core reads) and per-pixel-format answers |
| `oracle_errors` | the errors and refusals for purged resources, oversized creates, oversubscribed memory and a GPU timeout |
| `oracle_source` | what a runtime source compile makes (`newLibraryWithSource:options:error:`): the library, its bytes (a `.metallib` of AIR) and its errors, through the device's public selector, its Metal base class's, and that class's compiler-task form, which reaches Metal's compiler service without the device's `compiler` |
| `oracle_surftex` | which textures `newTextureWithDescriptor:iosurface:plane:` makes over a surface's plane, answers nil for, or ends the process at, by the descriptor's type, size, depth, array length, levels, samples, format, usage, storage and swizzle and the surface's OSType and planes; its fourth and fifth rounds ask what an Apple GPU answers otherwise (its own compressed formats, cubes over a plane, two-plane textures of odd sizes); its aliasing cases (`--alias N`) what one command buffer's second encoder reads through one texture over a plane of what its first wrote through another, and what each reads and leaves past the plane's texels |
| `oracle_texdesc` | which texture descriptors the device's `newTextureWithDescriptor:`, a Private heap's and a Shared buffer's `newTextureWithDescriptor:offset:bytesPerRow:` make, answer nil for, or end the process at, by the descriptor alone: its type, size, depth, array length, levels, samples, format, usage and storage; with `--texbuf`, texture buffers of 1- to 16-byte formats at each of those creators: fixed widths, over a buffer that holds them and one of 4096 bytes, then the largest width made and the largest that does not end the process; with `--tbread`, one filled and read back by kernels |
| `oracle_nilbind` | what a command buffer does with nil where an object belongs: a draw or dispatch reading a texture, sampler or buffer bound nil or never bound, a texture written bound nil, a render pass with a nil attachment, a pipeline state set nil, a blit from or to nil and a use of nil |
| `oracle_ycbcr` | what a two-plane Y'CbCr texture (`MTLPixelFormat` 500) over plane 0 of a 420v or 420f surface reads, by the surface's `kIOSurfaceYCbCrMatrix` (709, 601 or none, set by CoreVideo or on the surface), or whether Metal refuses it |
| `oracle_ca_ycbcr` | which matrix CoreAnimation (a CARenderer drawing the surface as a layer's contents into a texture of the device) and VideoToolbox (`VTPixelTransferSession` to 32BGRA) convert an `x420` or `420v` surface by, tagged 709, 601 or untagged |
| `oracle_sampler` | what a sampler's `lodBias` and `reductionMode` do to its samples, by the LOD's source (`level()`, `gradient2d()`, a fragment's implicit LOD) and the mip filter, and the device's SPI answers about them |
| `oracle_order` | when a command buffer that runs after another queue's or another process's pending access to the same IOSurface is answered submitted (`commitAndWaitUntilSubmitted`), scheduled and completed, and whether the GPU ran it after that access |
| `oracle_backlog` | whether a second process's read of an IOSurface waits out the writing process's queue of work ahead of the write, whether it also waits for buffers that queue commits after the write, and whether a writer committed by a plain `commit` is ordered, each against control rounds in which the read has nothing to wait for |
| `oracle_prio` | which of the command-queue SPI's priority setters (`setGPUPriority:`, `setBackgroundGPUPriority:` and their offset forms) a queue answers and what its getters read back after each, and whether a second process's short compute buffer, committed while a queue of long compute buffers runs, starts beside the running buffer, between buffers or behind them all, with that queue unmarked, marked as a background service marks its queues, and with the short buffer's queue marked as WindowServer marks its own |
| `oracle_complete` | what a texture's and a buffer's resource SPI `isComplete`, `isWriteComplete` and `waitUntilComplete` answer while a command buffer that renders to, writes, blits into or only reads it is in flight, right after its commit and once it is scheduled, before its commit, and for a resource only another queue's buffer runs beside; and whether a command buffer of a second queue (empty, a blit, a synchronize of the texture the first writes, a compute dispatch) completes before the first queue's earlier one |
| `oracle_names` | the words Metal gives where a function is made with a constant value of another type, for every `MTLDataType` (a bfloat constant's among them), and what a binary archive answers for a mesh pipeline added to it, with no mesh function and with one |
| `oracle_mesh` | what a mesh render pipeline answers for each descriptor shape an app sets (object functions, the maxima, the payload, required sizes, no fragment or no mesh function, functions of another stage, archive misses, indirect command buffer support), what each mesh draw form draws, and the mesh commands of indirect command buffers |
| `oracle_spi_members` | which members of each Metal protocol and its SPI counterpart (`MTLLibrarySPI` for `MTLLibrary`, ...) the device's own objects answer (`respondsToSelector:`), for each kind of object the guest bundle makes: the verdicts `tests/protocol_members.txt` gives as `%spi-both`, `%spi-neither` and `%spi-differ`, and the class that answers each; with `answers`, what a fresh object answers to each getter that does not act (run it once: a getter that asserts ends the process, and is listed in the tool) |
| `oracle_bundle` | what the device answers where the guest bundle answered otherwise: buffers' `allocatedSize` (plain, heap and no-copy), event creators with options, binary archives over Metal's and other fat files and a pipeline's hit there, `newFunctionWithDescriptor:` failing on an archive miss, each function stage's TYPE tag and type, a dynamic library's type and install name, `minLOD`, `bufferClass`, heap sizes by `allowGPUOptimizedContents`, the libraries of a function array or a package, textures' `gpuAddress` and `virtualAddress` by storage, shape, heap, buffer, view and IOSurface (`texaddr`) and what a CPU write at a texture's `virtualAddress` shows to `getBytes:` (`texmem`), what a no-copy buffer over read-only memory, anonymous or a file, does with GPU writes (`nocopy.ro`) and how many copies a writable no-copy Managed buffer keeps (`nocopy.copies`), `minimumLinearTextureAlignmentForPixelFormat:` for one raw value (`linalign.N`), depth/stencil states in argument buffers and encoders made from a buffer binding or with their reflection, the IOSurface SPI (`copyIOSurfaceSharedTextureProperties:`, `newBufferWithIOSurface:`), a shared event's port and coding, which slices of a binary archive Metal reads, a Shared heap (`heap.shared`), buffers and textures of options holding bit 17, 18 or 19, and whether buffers answer the tiled and linear texture SPI (`tiled.responds`) |
| `oracle_events` | a shared event made in one process and used in another: its Mach port (`eventPort`) and handle, the events made back from either, their coding (keyed and NSXPC), and the value, listeners and waits two holders share, in one process and across two; it runs the same on the guest's device |
| `oracle_ratemap` | what a rasterization rate map answers and draws: the layer counts the device supports, its maps' and descriptors' classes and members, a map's answers and parameter data, a triangle drawn through one, decoded in the shader, and which calls end the process |
| `oracle_reflection` | the reflection a render, mesh or compute pipeline is made with (`reflection:` and the completion handlers' argument), by options, over `oracle_reflection.metallib`: every getter of its bindings, built-in arguments, types and struct members, recursively, and with `ORACLE_IVARS` set their instance variables, then the reflection classes' members (shared with `../pipeline_reflection_check.mm` through `oracle_walk.h`) |
| `oracle_urls` | what each call of a device, a library and a binary archive that takes a URL answers for each form of URL: nil, a path of no scheme, a file URL, another scheme's URL of a path, a URL of no path, the file there and not: the object made, the error, whether a write left a file, or how the process ended |
| `oracle_residency` | what a residency set (`MTLResidencySet`) answers: whether the device makes one, its classes and members, its count, contents and size after each add, remove and commit of buffers, textures and heaps, its residency requests, what holds what (a set its allocations, a queue and a command buffer their sets), a queue's, a command buffer's and the encoders' residency calls, a `CAMetalLayer`'s set, and the calls on bad inputs, each in a child process |
| `oracle_rows` | the bytes per row, plane offsets and sizes IOSurface works out for a surface made with none named, by OSType and size, and the alignments it answers (`IOSurfaceGetPropertyAlignment`, `IOSurfaceAlignProperty`); the rows and plane offsets CoreVideo gives an IOSurface-backed pixel buffer; the device's linear and IOSurface texture alignments |
| `oracle_overlap` | which function constant values Metal refuses where they put two present arguments of one argument table (buffers, constant and argument buffers, threadgroup memory, textures and texture arrays, samplers) at overlapping locations, by predicate, use and index, a kernel's, a vertex function's and a fragment function's, at which call (by values set by index, name or range, a copy, a descriptor, a copy of it, a specialized name, each completion handler form) and with which error |
| `oracle_profile` | what Metal's base device (`_MTLDevice`) answers under each feature profile asked: its getters of no argument, `supportsFamily:`, `supportsFeatureSet:` and its feature queries' answers, from a subclass that answers `featureProfile` alone, with no GPU driver object made |
| `oracle_readonly` | what each GPU and CPU write into read-only memory does (a no-copy buffer or a heap made with `MTLResourceOptions` bit 24, or over pages the process maps read-only, against a writable control): a render pass's stores and resolves of every action into it, colour, depth and stencil, by the descriptor and late; a draw's, a kernel's and a blit's texture writes; the CPU's `replaceRegion:`; an indirect command buffer made with the bit, its command the CPU's or a kernel's, executed; the command buffer's status and error, the pages after it, and whether the queue runs on and its second fault revokes it; `oracle_readonly.sh DEVICE` runs every shape |
| `oracle_failways` | what a command buffer does that its GPU fails two ways at once: a render pass storing into read-only memory (bit 24) beside encoders made under protection options (`setProtectionOptions:`, 2 and 0x10, before, after and around the pass, and set after every encoder), against each alone and a writable control: its status, error and each encoder's state, which encoders ran, which signals fired, and whether the queue runs on; `oracle_failways.sh DEVICE` runs every shape |
| `oracle_threads` | what a compute pipeline's threadgroup fields make, each step a first compile in a child process of its own: `requiredThreadsPerThreadgroup` alone, against the kernel's `[[max_total_threads_per_threadgroup(n)]]`, the device's limit and the descriptor's `maxTotalThreadsPerThreadgroup`, beside `threadGroupSizeIsMultipleOfThreadExecutionWidth`, through each creator and after the kernel compiled once; `maxTotalThreadsPerThreadgroup` against the kernel's and the device's; macOS 27's `forwardProgressUsage`, `contentionRelief` and `optimizeForPersistentKernel`; what each made pipeline answers |
| `oracle_twinwrites` | what a kernel's `write()`, directly or through an argument buffer, a fragment function's `write()`, and a render pass's clear and store, store into both planes of a two-plane surface (`444v`, `x444`, `420v`) through a texture of 503, 507, their `_sRGB` twins 523 and 527, or 500 over plane 0, for eight known colours; `oracle_twinwrites.sh DEVICE` runs every 4:4:4 format and write |
| `oracle_surfresolve` | what a 4x colour attachment's resolve into a texture over an IOSurface does where the formats differ (`BGRA8Unorm` or its `_sRGB` twin into `RGBA16Float`, `BGR10_XR` or `BGR10_XR_sRGB`), by `MultisampleResolve` and `StoreAndMultisampleResolve`: over a surface without planes and over plane 0 and plane 1 of a `420v` surface, Shared, Managed and Private, against a texture of its own and a resolve of the same format; whether the texture keeps its bytes, and what the samples hold after; `oracle_surfresolve.sh DEVICE` runs every case |
| `oracle_archtype` | what the device answers to `targetDeviceArchitecture` (its class, members and values), and what Metal's archive and dynamic library readers (`archiveTypeAtURL:device:error:`, `dynamicLibraryTypeAtURL:device:error:`, which MTLAssetUpgraderD asks of each `.metallib` of an installed app for each device) answer for the files named and for an archive and a dynamic library the device serializes itself, each read in a child process |
| `oracle_waits` | whether `waitUntilCompleted` and `waitUntilScheduled` return before, while or after a command buffer's completed and scheduled handlers run, whether a handler that blocks holds them, and whether a later buffer of the queue, with a handler or none, waits for an earlier buffer's handler that blocks; commit to wait on an idle GPU with and without a handler |
| `oracle_locks` | whether Metal takes a lock an app can hold on an object it hands the app: each step holds `@synchronized` on a command buffer across its commit and `waitUntilCompleted` (with a completed handler and without, and with one that takes the same lock, the app's own deadlock, where Metal's wait never returns), on a queue while another thread makes, encodes, commits and waits for a buffer of it, on a function while another thread makes a compute pipeline from it and reads its `bitCodeHash`, and on the device while another thread makes a queue and a buffer and copies a Shared texture's bytes in and out; each step runs in a child that must end within 10 s |
| `oracle_pastlen` | what a texture over a buffer does with texels past the buffer's length: which such textures each creator makes, by buffer kind (by length, by bytes, Managed, Private, a heap's, no-copy at a page's start and short of its end), length and form (a texture buffer, with and without rows' padding past its texels, a 2D texture by the public form and the linear SPI, a linear 2D array), each bound found by bisection (`limits`); and, for one it makes, what a kernel's `read()` and `write()`, a blit each way, `getBytes:` and `replaceRegion:` read and write past the length, each in a process of its own, against neighbour buffers whose words name their bytes (`paths`) |
| `oracle_aliasbuf` | whether Metal orders a GPU write through one no-copy buffer before a read through another over the same pages: a slow kernel's write through A, then a read through B by the next compute encoder, a blit, or the next command buffer of the queue, tracked and Untracked, against one buffer for both; how many runs read every write |
| `oracle_allocsize` | what the device's `currentAllocatedSize` counts: the change each object makes to it while it lives and once it is freed, by kind (buffers of each storage mode, by length, by bytes and no-copy; textures, a view, a texture over a buffer and one over an IOSurface; Automatic and Placement heaps and what is made in them; indirect command buffers; a visible function table; samplers, depth/stencil states, events, fences, queues, pipelines and a command buffer's run), beside the object's own `allocatedSize` or heap size |
| `oracle_fnreflect` | what a library's functions answer of their own reflection (`vertexAttributes`, `stageInputAttributes`, `functionConstantsDictionary`, the library's `reflectionForFunctionWithName:`), for stage inputs of every attribute type, attributes under function constants and functions specialised by them, libraries built for macOS 26 and for macOS 11, made from a URL, from bytes and from source; and what render, mesh and compute pipeline states answer of themselves (every property of their protocols, `allocatedSize` among them, and `imageblockMemoryLengthForDimensions:`) |
| `oracle_depth` | how many command buffers one queue keeps uncompleted in front of a busy GPU: where `-commandBuffer` blocks (the queue's `maxCommandBufferCount`, asked 32 and the default), whether `commit` or `commitAndWaitUntilSubmitted` blocks before that, and how long after each commit its scheduled handler runs |
| `oracle_aborts` | what Metal answers where the guest bundle answers nil or refuses, and Metal may end the process instead: the buffer's linear texture SPI at more than one level, a 2D texture over a buffer of rows shorter than its texels' bytes by the public form and the linear SPI, a compute pipeline of a kernel made by name that declares a function constant, required or optional, and one linking a visible function made so, a texture view with a lowest level of detail (`minLOD`, macOS 27), and the format-only view of a linear 2D array's every slice, each against a control it makes |
| `oracle_gldepth` | what Apple's OpenGL renderer over Metal asks of Metal for its command queues, and how many of its command buffers it keeps uncompleted in front of a busy GPU, off screen (an FBO), by hooking the device's queue creators and the queues' command-buffer creators; one heavy draw a `glFlush`, and eight draws a `glFlush` each after a `glBufferSubData` |

Each probe picks its device by a substring of its name from `MTLCopyAllDevices` (`AMD`,
`Intel`, `Apple`). It never calls `MTLCreateSystemDefaultDevice`, which switches a dual-GPU
MacBook's display to its discrete GPU. A case that may end the process (Metal's validation
asserts on some creates) runs in a child process of its own, and the line says how it died.
The header of each `.m` lists its cases and the meaning of every column.

## Beside the probes: gameload

`../gameload` is a load, not a probe: a game-shaped frame of our own, rendered offscreen for a fixed
number of frames, which prints each frame's CPU, wait, frame-to-frame and GPU times in ms and their
p50, p90 and mean. A frame holds what AAA Metal ports make: textures and a buffer placed in a
placement heap and uploaded each frame, transient textures from an automatic heap made aliasable as
they are done with, render targets placed in a heap, a 4x MSAA scene with depth resolved and
composited through an sRGB view, a UI pass into a BGRA view, an indirect command buffer of draws a
kernel encodes, a compute indirect command buffer of concurrent dispatches a kernel encodes (their
sum checked by the CPU every frame), 4000 CPU draws and 1000 shadow draws over argument buffers,
compute post-processing and a blit stream with a read-back. Each of its nine shapes (`heap`,
`rtheap`, `targets`, `views`, `icb`, `cicb`, `draws`, `post`, `blit`) turns off with
`--off NAME,...`, so a run with one off measures that shape's share; `gameload.m`'s header lists
every option and line.
`make -C guest/bundle/tools/gameload` builds one universal binary (arm64 and x86_64),
`guest/bundle/build/gameload`, which runs on an Apple-silicon Mac, an Intel Mac and both guests.
The measured runs were these. Each of the first four ran once with every shape on and then once
with each shape off (`--off heap`, `--off rtheap`, and so on), the native ones each in a potluck job
holding the GPU it measures; the last ran once:

```sh
caffeinate -s ./gameload -d Apple -f 1500 -w 150 -q             # the M3 Max (--gpu m3max --ram 2)
caffeinate -s ./gameload -d AMD -f 600 -w 60 -q                 # the oracle's 5300M (--gpu 5300m --ram 1)
caffeinate -s ./gameload -d Intel -f 600 -w 60 -q               # the oracle's 630 (--gpu 630 --ram 1)
~/walk/gl/gameload -f 300 -w 30                                 # a guest, in its GUI session
~/walk/gl/gameload -f 300 -w 30 -b                              # a guest, the ICB inheriting no buffers
```

## Build

On a Mac with Xcode's toolchain, never on the oracle:

```sh
guest/bundle/tools/oracle/build.sh /tmp/rgk-oracle/x86 x86_64   # for an Intel Mac
guest/bundle/tools/oracle/build.sh /tmp/rgk-oracle/arm arm64     # for an Apple-silicon Mac
```

Each probe that runs shaders loads `oracle.metallib` from its own directory, so copy it along.

## Run

On the oracle, in a potluck job that holds the GPU it measures (`--ram 1 --gpu 5300m`, or
`--gpu 630` for the Intel GPU), keeping the machine awake:

```sh
caffeinate -s ./oracle_iosurface AMD single
caffeinate -s ./oracle_iosurface Intel timing 3840 2400
caffeinate -s ./oracle_iosurface AMD source 1920 1080 ro shared 420v
caffeinate -s ./oracle_storage AMD
```

On an Apple-silicon Mac of this repository, in a potluck job holding its GPU (`--gpu apple`):
`/tmp/rgk-oracle/arm/oracle_passes Apple`.

`oracle_iosurface` also takes a script of its own steps in place of a scenario name (the steps
are listed in its header). `oracle_errors DEVICE timeout SECONDS` runs one long kernel to meet
the GPU's watchdog (about 16 s on the Intel 630, 20 s on the 5300M): run it only on a GPU that
does not drive a display. The other kernels stay near a second.
