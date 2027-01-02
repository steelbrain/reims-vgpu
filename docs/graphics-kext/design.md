# reims-graphics: design

All three stages below ship. "Decided" holds what the design rests on, "Stage 2
wire protocol" the transport and the display, and "Stage 3 wire protocol" the
Metal calls. The research's notes, with sources and measured, read or inferred
tags, are kept outside the repository.

## Goal

Our own GPU device for macOS guests, with our own guest kext and Metal GPU
bundle, our own protocol, and our own QEMU device and host side. It has its
own PCI vendor:device ID, so Apple's paravirt kext never matches it, and it
serves x86-64 guests through OpenCore and arm64 guests from macOS 14 on
Ambrosia (Decided 13). Resources are stored and rendered in host GPU memory.
The guest names them by handle, and the guest CPU reaches GPU memory only
where Metal gives it a pointer.

It is engineered for maximum performance from the first version, without
cheating: every result a guest observes is Metal's, and no fast path trades
correctness.

It was built in stages, which the sections are named after:
1. Research and probes, ending in this document.
2. The kext, unaccelerated: the device, the transport and the display.
3. Acceleration through the library's platform (metal2vulkan's runtime on
   Vulkan).

## Decided

1. **Device identity.** The device has its own PCI vendor:device ID, so
   Apple's paravirt kext never matches it. It is the library's one device:
   arm64 guests from macOS 14 take its arm64e set on Ambrosia (Decided 13).
2. **The cut: Metal-level calls.** The guest bundle streams Metal's calls,
   and the host decodes them into the library's `Platform`, which
   metal2vulkan's runtime implements on every host. A Vulkan-level cut would
   put the Metal-to-Vulkan runtime, its shader translator and its caches in
   every guest process, and translate on the guest's vCPUs.
   - Measured on one AMD host (XDC 2023): API forwarding (virgl, Venus,
     gfxstream) runs at 37-73% of bare metal, and DRM native context at
     64-98.5%. Native context wins by its mechanics, which this protocol
     keeps: the guest picks GPU addresses and sequence numbers itself,
     replies sit in shared memory, and mappings are made once.
   - In the Apple lane, copies are the cost and decoding is not: a 4K Finder
     drag moves 182-938 MB a frame to the GPU, while the decode threads use
     about 4% of a CPU.
3. **Queues and rings.** Each `MTLCommandQueue` gets one submission ring and
   one completion ring, created when the guest makes the queue. Thousands are
   allowed.
   - Encoders stream as they end, and at a size threshold inside a long
     encoder, so the host lowers encoder N while the guest encodes N+1.
     Commit is a small message.
   - No VM exit per submit. The host polls a busy ring, and the guest rings
     the doorbell (an `ioeventfd`) only after the host has marked the ring
     idle.
   - Each ring is decoded on its own host worker, so one queue's work never
     blocks another's. Single consumers are what limited the measured cases:
     virgl decodes every GL context on one host thread, and a global lock left
     gfxstream's GPU 8% busy (143 fps against 800 on Venus).
   - Native GPUs have one graphics engine, a few compute and copy engines,
     and far more queues than engines. RADV and ANV expose one graphics
     queue and NVIDIA 16, so on AMD and Intel the graphics work of every guest
     queue meets on one host queue, as native apps' work does.
   - Every queue's work, WindowServer's among them, goes to the runtime's one
     GPU queue in submission order, and no queue priority reaches Vulkan: the
     bundle sends 0 for every queue ("Rings", below), and a queue the kext asks
     unshared is made as any other ("WindowServer's queues are flagged",
     below).
   - Completion records (seqno, status, Metal's error and the failing
     encoders' info, GPU times) go in the queue's completion ring.
   - An interrupt fires only when the guest armed one, on several MSI-X
     vectors spread over the guest's CPUs.
   - Presents are never batched. Every command buffer completes exactly, with
     no grouping.
4. **Memory model.** VRAM is the primary allocation. `hasUnifiedMemory`
   follows the host GPU.
   - On a discrete GPU it is false:
     - Private buffers and all textures live in VRAM and are never mapped
       into the guest.
     - Managed resources are two copies: the VRAM copy, which is primary, and
       a host-cached CPU copy the guest maps.
       - `didModifyRange:` copies the named range to VRAM, before any command
         of the next submission, or the whole of a buffer of at most 64 KiB
         whose VRAM copy no command may have written, as an AMD Mac does
         (dgpu-oracle.md, Q2).
       - `synchronizeResource:` copies VRAM back to the CPU copy inside the
         blit encoder.
       - A range message is ordered before every later commit of its
         context, on any queue, as Metal promises.
       - Managed textures get two copies too: a linear CPU copy the guest
         maps, beside the VRAM image. `replaceRegion:` and `getBytes:` are
         then guest memcpys plus a region message, with no round trip.
     - Shared buffers are host-cached system memory mapped into the guest,
       which the GPU reads over PCIe (measured on a 3090: CPU reads 45 GB/s
       there, against 0.01 GB/s from resizable-BAR VRAM), whatever their
       CPU cache mode.
     - A texture made over a Shared buffer shares the buffer's system memory,
       and the GPU samples it there, as Apple documents for discrete GPUs:
       no VRAM copy and no dirty log (owner, 2026-10-30).
   - On an integrated GPU (Apple silicon, AMD and Intel iGPUs) it is true,
     with one copy of each resource.
   - The host allocates every block, and the guest sub-allocates buffers
     inside blocks, so creating a block is the only memory call that waits
     for the host. A block mapped into the guest is a dedicated, page-aligned
     host allocation.
5. **The guest maps host memory only.** VRAM is reached by the host alone.
   - What crosses the API (draws, uploads, `didModifyRange:` ranges and
     readbacks) reaches VRAM by the host's own GPU copies.
   - The guest maps memory only where Metal gives the app a pointer:
     `contents` of Shared and Managed buffers, and IOSurfaces the CPU locks.
     That memory is the runtime's Shared blocks: host-cached system memory
     the host's driver allocates, which QEMU maps into the device's pool
     range a block at a time (`crates/reims-vgpu/src/pool.rs`), and which the
     host GPU reads in place. The queues' rings, command buffers' bodies and
     libraries' staging chunks lie in the device's region (BAR 2) instead.
     Where the device offers no pool, Shared buffers and heaps lie in the
     region ("The Shared pool").
   - A Linux host needs Linux 7.2 or later, under any accelerator: before
     7.2 a udmabuf over large pages is malformed, and an AMD GPU's import of
     the guest's RAM is bound to the wrong pages ([qemu.md](../qemu.md),
     "Linux hosts: guest RAM's pages and the kernel's release"). reims-ctl
     refuses a start on an older kernel (`MIN_LINUX` in
     `crates/reims-ctl/src/runtime.rs`), and QEMU's device its realize. The
     floor holds KVM's own for this memory too: before 6.13, KVM maps a page
     of a driver's mapping only where it can take a reference on the page,
     which the tail pages of the higher-order pages that the drivers on TTM
     (amdgpu among them) allocate lack, so the guest's first write to them
     stops its vCPU ("kvm run failed Bad address"; read from Linux 6.12's
     `hva_to_pfn_remapped` and `ttm_pool_alloc_page`).
   - Real discrete Macs keep Shared in system memory, so this is Metal's
     discrete model.
   - IOSurfaces are the one place the host reaches guest RAM: where the
     device has `RGFX_FEATURE_SURFACE_PAGES`, the host reads and writes a
     surface's own guest pages (Decided 14, "The pages"), through the guest
     RAM's map QEMU gives it.
   - VRAM mapped into the guest was considered and dropped. It needs
     resizable BAR, and is good for guest writes only:
     measured on amdgpu, CPU reads from VRAM run at 15 MiB/s with memcpy,
     against about 10 GiB/s for writes. It was built and measured for the
     vertices an OpenGL game streams, and dropped again: the CPU's writes
     cost what the GPU's reads saved (docs/lessons.md, "The platform and the
     runtime").
   - The BAR is one host memory region that the device reserves at start and
     registers with KVM once. Its blocks are ranges inside it, so making or
     freeing one never changes the VM's memory map. The pool's blocks do not
     lie in it: each piece of the pool is a RAM region of its own, which QEMU
     adds to the VM's memory map on its main loop as the pool grows and
     removes as the pool gives the piece back (`crates/reims-vgpu/src/pool.rs`,
     "The Shared pool"), and a block carved from a piece already mapped
     changes nothing. The BAR is ordinary
     cached memory on the host, and the guest maps it write-back where the
     kext asks for write-back. xnu's x86-64 pmap gives every page it does
     not manage, and the region is no RAM of the guest's, PAT entry 2 for
     any ask but write-combined (it sets PCD), and xnu's PAT holds UC-
     there. An AMD host's nested paging and Windows' hypervisor (WHP) apply
     the guest's memory type, where KVM on an Intel host ignores it for
     RAM-backed pages. So the x86-64 kext sets entry 2 to write-back on
     every CPU at its start, entry 6 left write-combining as xnu sets it,
     and again at each wake (`guest/kext/src/RgfxPat.hpp`, which lists what
     else entry 2 covers: device registers the host traps, where no memory
     type reaches a device, and RAM a driver asks uncached). xnu writes the
     PAT again only at a CPU's start and at a wake, and keeps a PAT whose
     entry 6 is write-combining; a CPU taken offline and back online keeps
     its PAT under KVM and WHP. Measured on 26.7.2 guests through entry 2:
     43-46 GB/s for stores and loads on AMD KVM (the Radeon 780M host) and
     16.5/8.8 GB/s on WHP (the UHD 630 Mac mini) with the rewrite, against
     78-202 MB/s without it; Intel KVM runs at write-back speed either way.
     The rewrite takes 10.7-22.6 us a CPU. A write-combined ask takes, since
     the region's descriptor is physically contiguous and xnu's fault path
     maps such an object's pages in its own mode (read from the public xnu
     source: vm_fault's `pmap_map_block_addr`). With entry 2 UC-, measured
     on the Radeon 780M host, the guest's stores there ran at 13 MB/s and
     its loads at 8 to 180 MB/s, against 5.6 to 123 GB/s in its own RAM, and
     uncached loads cost 79-138 ns against 2-4 ns cached. So what a
     process's CPU touches most lies out of the region: its Shared and
     Managed buffers' slabs and its upload chunks in the pool's blocks
     ("Managed storage"), and its indirect command buffers' slots in the
     process's own pages (`ICB_SLOTS_IN_PAGES`);
     and what the process only writes takes a write-combined part of its
     block, which the kext maps so (a submission ring's data, command
     buffers' bodies and a library's staging chunks; the bundle's
     `RgfxRegion.hpp`): measured on the 780M host, draws.10k's encode took
     9.2-9.5 ms with everything in the region, 7.7 ms with the slabs and
     chunks in the process's pages, and 1.05-1.3 ms with those parts
     write-combined as well. The kext maps those parts from a descriptor of
     the region of their own: a mapping's cache mode is set on its
     descriptor's one VM object, for every page of it, so asked of the
     region's own descriptor it would hold for every region page faulted
     after it, and each later write-back ask would walk the object's pages
     to take it back (`RgfxAccelerator::copyWriteCombinedRegion`).
     The kext writes ring 0's submit data the same way on x86-64: the
     data's whole 4 KiB pages past its header's, through a write-combined
     map of a descriptor of their own, the header's page in the rings'
     write-back map (`RgfxControlRing.hpp`). A write-combined store is
     ordered with no later store, so the kext fences its stores (SFENCE)
     before it stores
     the producer: the host never sees the producer before the data it
     covers. arm64 maps no write-combined part, and its release store of the
     producer orders the data's stores before it. `control_ring_test` holds
     both orders, under each architecture's rules. Measured in Geekbench's
     Metal Super Resolution on the 780M host, a SubmitBatch call, the
     creates and destroys a commit posts there, took 33.6 us p50 (59.4 p90)
     with the data uncached and 31.3 us (58.2) write-combined, so the data's
     stores are a small part of it (15.2 us p50 on the Iris Xe host, whose
     EPT ignores the guest's memory type). The kext's kdebug stamps split the
     call (33.3 us p50 in the same benchmark): 16.1 us went to the look-up of
     the framebuffer, which every post made, 5.5 us to ring 0's doorbell
     write, an exit to the host, 4.7 us to the system call's entry and 3.4 us
     to its return, and 1.0 us to the data's stores. The look-up is the
     guest kernel's own code, 1.6-1.8 times slower on the 780M host than on
     the Iris Xe; the exits, entry and return cost the same on both hosts
     when warm, and grow after an idle. The kext now keeps the framebuffer
     it found started, and a commit behind held messages publishes its
     buffer in the same call ("A commit behind held messages is one call"),
     so the call now goes to the exits: 18.9 us p50 in the same benchmark
     (entry 4.6, ring 0's doorbell 5.4, the queue's doorbell 4.1 where the
     host's queue thread sleeps, return 3.3, the kext's own work about 3),
     and the benchmark's own doorbell calls fell from 763 to 166. A commit
     behind held messages, timed in the guest, took 17.4-18.0 us p50 before
     and 8.7-9.6 us after on the 780M host, and 15.1-15.2 us before and
     8.8-9.0 us after on the Iris Xe (11-14).
   - The region is memory of QEMU's process, and the host side runs in that
     process. On Linux it is a shared mapping of a memfd of the library's
     (`reims-vgpu-vulkan`'s `RegionMemory`): RADV refuses a pointer to a
     memfd's or any shared mapping (measured on the 780M and the RX 7900 XTX),
     and imports dma-bufs of each block's pages instead, which cost a
     submission the same at any size, where amdgpu walks every page of every
     pointer import in each submission; NVIDIA imports it by pointer. On macOS
     it is private anonymous memory.
   - Blocks are few and large, each imported into Vulkan once, and the guest
     sub-allocates buffers inside them. RADV lists every import in every
     submission, and an import costs 17-43 us plus about 16 us per MiB of
     fresh pages.
6. **Addresses and IDs.** The guest bundle picks every `gpuAddress` and
   `gpuResourceID`, and the host pins them in metal2vulkan's own Metal
   address space. Creating a buffer then needs no round trip, and argument
   buffers need no patching. Where a shader that has only a texture's ID would
   misread it by the index the host pins, the ID holds a word above it, which
   the bundle computes from the texture's format, swizzle and surface as
   metal2vulkan does (`guest/bundle/src/RgfxTextureWord.hpp`). A pin lies where the guest picked it while a
   block the host knows holds its range and is the process's own: a Private
   block the process took, which the host names to the platform, or the block
   whose mapping holds a no-copy buffer's bytes. Any other is made at the
   driver's own device address, which the guest's GPU work then sees in place
   of its pick, counted, so no process's object is a range of another's
   block, whatever address it picked (`reims-vgpu-vulkan`'s
   `rt_platform::buffer`, "A pinned address").
7. **Contexts.** Every guest process that opens the device is a context, with
   its own resources, queues, and slices of the address and ID spaces.
   Sharing across contexts (IOSurfaces, shared events, shared textures) is
   explicit, by a global name.
8. **Shaders.** AIR crosses once, named by its SHA-256, with each pipeline's
   descriptor and function constants. The host takes no keys or reflection
   from the guest, and answers once translation finishes, without waiting
   for the driver's compile.
   - The bundle resolves a function's constant values as Metal does, against
     the constants the library's own bytes declare (each function's `CNST`
     table): a value set at a constant's index (by index or by range) wins,
     else the one set under its name; values for constants the function does
     not declare are ignored; a value of another type than its constant's
     fails the function with Metal's error; a required constant with no value
     reads 0, and an optional one stays undefined. Each pipeline create
     carries one record per constant given a value, by index, with up to 32
     bytes (a `long4`). A function made with no values builds no pipeline:
     Metal asserts there, and the bundle refuses it.
9. **Synchronization.** The bundle sends Metal's own semantics exactly:
   tracking modes, resource usage, `useResource`/`useHeap`, memory barriers,
   fences and events. The host derives the Vulkan barriers. Shared-event
   values sit on a page the guest reads, so `signaledValue` needs no round
   trip.
10. **Device answers.** One versioned blob at device open holds every answer
   the guest reads, taken from the host GPU, and the bundle caches it.
   - The device shows the host GPU's real name, and claims the Apple GPU
     families the host platform claims, with every family and feature set
     those contain, as an Apple-silicon Mac of that generation answers. It
     invents no family of its own (owner, 2026-10-31).
   - An Apple family is claimed only up to the highest one whose rows in
     Apple's Metal Feature Set Tables the lane fully carries, and only where
     the platform claims it too; the iOS feature sets of a family not
     claimed answer no with it (2026-10-31). Apple1 answers as Apple2, as
     Metal does: the tables' first Apple column is Apple2.
   - No Apple family is claimed until the lane carries every piece of
     Apple7's rows and of the families' before it (2026-11-01). A Mac's GPU
     answers no Apple family (Intel, AMD) or Apple1 to Apple7 at least
     (Apple silicon), and the guest's frameworks choose their paths from
     those answers together. With Apple1 and Apple2 answered yes and Apple3
     no, RenderBox made its passes' extra attachments memoryless and used
     them in a way Metal fails: every command buffer it drew an app icon in
     failed with `MTLCommandBufferErrorInvalidResource`, and the Dock's icons
     were blank (an x86-64 macOS 26 guest). With no Apple family, as an
     Intel or AMD Mac answers, they draw.
   - Today the lane carries Apple1's to Apple3's pieces: argument encoders,
     placement in `Automatic` heaps with the heap texture size, programmable
     sample positions, texture views and Metal IO queues (the IO queues are
     Metal's own over the bundle's device, with nothing on the wire),
     indirect command buffers and binary archives. The wire carries an
     indirect command buffer's render and compute commands, with the memory
     barriers of a compute one's; the Vulkan platform makes buffers of draws
     alone, and the guest gets nil for one of dispatches. Of the later
     families' pieces it carries mesh shading and rasterization rate maps,
     each where the platform makes them. It still claims no Apple family:
     the families stay at none until it carries every piece up to Apple7's,
     and the first it lacks are Apple4's tile pipelines and imageblocks.
     Each family's pieces are listed in `device_info.rs` (`APPLE_PIECES`,
     the carried ones in `WIRED`), and the claim rises to Apple7 when the
     last of its pieces lands, then family by family.
   - Two readers of Metal's own table of formats are told more in an arm64
     guest: WindowServer, that the XR10 formats exist, and Metal Performance
     Shaders, that kernels write the 8-bit sRGB ones, where the host stores
     them. The table asks a device for its families alone, so the bundle's
     `supportsFamily:` answers by who reads the table, for those formats
     (`RgfxMetalDevice.mm`, `RgfxFormatTable.hpp`). Each is told only what the
     host does, and no other question of an Apple family is answered yes but
     those of the next item.
   - In an arm64 guest Godot's Metal renderer, and no other program, is told
     Apple1 to Apple5, the families of Apple's own virtual Mac
     (`RgfxGodotCaller.hpp`, 2027-01-01). It starts on no device short of
     Apple4, and of what other programs turn to at those families it uses
     nothing the device gets wrong or refuses: it reads no colour attachment
     in a fragment function and makes no tile pipeline. It goes when every
     program of an arm64 guest is answered those families.
   - Mac1, Mac2, Common1 to Common3 and Metal3 keep the platform's answer for
     now, though their rows need some of the same pieces: argument encoders
     for Mac1, Mac2 and Metal3, and the heaps, sample positions and IO
     queues for each of them.
   - `architecture.name` is the host platform's: Metal's own on a Mac, and
     on the Vulkan platform `vulkan_` with the GPU's PCI vendor and device
     IDs and its driver's `pipelineCacheUUID`. The name keys binary archives,
     so it stays one GPU's from boot to boot and changes where compiled
     pipelines would (another GPU, driver or driver build). It names no Apple
     GPU, and ends in `_g00x`: programs read an Apple GPU's generation from
     the two characters before the last, and get 0.
   - Binary archives are the bundle's own (`RgfxBinaryArchive`): no compiled
     code crosses the wire, so an archive keeps the keys Metal looks each
     function's compile up by, per architecture, and writes them to a file of
     its own format. Its answers and errors are Metal's, measured on the M3
     Max (guest/bundle/tools/archive_probe.m), including the miss of
     `MTLPipelineOptionFailOnBinaryArchiveMiss`. Apple frameworks that load
     one at start (IconRendering, RenderBox) get a working archive, not the
     base class's, which needs a target architecture the device has none of.
   - Where the lane's own device can do less than the host GPU, it answers
     no (Metal4, ray tracing, function pointers and dynamic libraries in
     render pipelines, and the rest). One table in `crates/reims-vgpu/src/graphics/device_info.rs`
     lists each such answer with what it waits on.
   - The guest's architecture, which the host names in the device's config
     (`guest_arch`, from QEMU's target), decides one answer:
     `isFramebufferReadSupported` is the host GPU's for an arm64 guest, as
     an Apple silicon Mac answers yes, and no for an x86-64 guest, as an AMD
     Mac answers (an Intel UHD 630 answers yes). CoreAnimation in an arm64
     guest blends its generic shader against a destination it reads by
     framebuffer fetch, which it compiles in by this answer: with no, the
     menu bar drew black (2026-11-09).
11. **Stage 2 lays the final transport.** The rings, doorbells, interrupts,
    contexts and the display path are the final ones from stage 2 on, and
    stage 3 adds commands to them. The stage 2 display scans out host memory
    with no copy on its way to the host window.
12. **The stage 2 guest stack.** The kext subclasses `IOFramebuffer` on our
    PCI device. It implements the required methods (modes, pixel format,
    aperture, cursor, vblank and connect interrupts, display info), and
    matches with a probe score above Apple's generic IONDRV driver, which
    matches any display-class device. WindowServer composites in software
    with no Metal device: x86-64 macOS 26.5.2, 26.6.1 and 26.7.1 reach the
    desktop that way ("Software compositor activated"; measured).
13. **Loading: through OpenCore, bound by Graft.** OpenCore injects kexts
    into the Boot kernel collection and links them only against
    Boot-collection symbols, but a display kext uses IOGraphicsFamily and
    AppleGraphicsDeviceControl, which are in the System collection. So
    ReimsGraphics is built with Graft's consumer rules
    (`guest/graft/sdk/consumer.mk`): its System-collection imports point at
    placeholders inside the kext, and it carries a manifest
    (`__DATA,__graft`) of every imported site and of the library classes it
    derives from, with no System-collection `OSBundleLibraries`. Its
    personalities stay, each gated by an `IOPropertyMatch` requiring
    `ai.aneesiqbal.ReimsGraphics.graft-bound` on its provider, and the
    manifest carries each personality's provider matching (its
    `IOProviderClass` and `IOPCIPrimaryMatch`: the 1234:5247 device).
    The personalities hold those and the keys that name the driver
    (`IOClass`, `CFBundleIdentifier`, `IOProbeScore`, `IOMatchCategory`)
    alone: the accelerator sets its driver keys on its registry entry in
    `start` ("Stage 3 accelerator kext").
    OpenCore links that dormant kext in the Boot collection. Graft
    (`guest/graft`, a copy of Graft's release build) starts from its own
    kext start and finds ReimsGraphics among the placed kexts by its
    manifest. Once the libraries are registered, it checks each parent
    class's size and vtable against the running library, resolves each site
    by name, writes the sites and vtables, then sets the gate property on
    each nub a personality's provider matching matches, the 1234:5247 nub,
    and registers the nub again. The registry root's
    `GraftClient.ai.aneesiqbal.ReimsGraphics` reads `bound: imports and
    vtables committed; waiting for a provider of personality <names> to
    open the gate` once the sites and vtables are written while no such nub
    is published yet, and `bound: imports and vtables committed; activation
    gate open on a provider of personality <name>` once the property is set
    on one. Until then the passive property match fails,
    so IOKit does not even construct ReimsGraphics' classes, whose parent
    constructors run through the sites (an `IOResourceMatch` would hold
    back only `start()`). On a missing symbol or a layout that
    differs, Graft declines ReimsGraphics by name in its log and in the
    registry root's `GraftClient.ai.aneesiqbal.ReimsGraphics`, and the
    guest boots on. The image carries the set `make -C guest set` builds,
    in this order: Graft.kext, ReimsGraphics.kext and RgfxGate.kext, and
    the drivers of the Wi-Fi device where the VM has one, a kext for each
    macOS: ReimsWlan.kext for macOS 26, then ReimsWlan15.kext to
    ReimsWlan11.kext. The image build has ReimsWlanAwdl.kext and
    ReimsWlan15Awdl.kext too, each before its macOS's plain one, for a VM
    whose host offers AWDL. An arm64 VM's Ambrosia bundle has the arm64e
    set's in the same order, with ReimsWlan.kext, ReimsWlan27.kext,
    ReimsWlan15.kext and ReimsWlan14.kext all for the Wi-Fi device: each starts on its own macOS
    alone.
    OpenCore injects it from Darwin 20 (macOS 11), the releases whose
    x86-64 matrix row passes in full (`MIN_KERNEL` in
    guest/tools/prebuilt.py); a release joins once its row passes.
    Nothing of the guest OS is patched or hooked beyond what Graft does for
    these two.
    - Iterating: patch a copy of a VM's OpenCore image directly
      (scripts/internal/opencore-add-kexts.sh). No rebuild inside the guest.
      Graft reads the sites from the kext's own manifest, so a new
      ReimsGraphics binds without a new Graft. Swap in the kext
      `make -C guest/kext` builds: that build stages it dormant with its
      manifest. A kext built without Graft's rules carries personalities
      and System-collection libraries, which OpenCore refuses.
    - Checking: `make -C guest set-check` links the set into a release's
      Boot collection with OpenCore's own linker, in user space, and checks
      with Graft's `graft-kext check-prelinked`, built from the SDK's
      sources, that the manifest and every site survive it.
    - Shipping: the repository carries the set prebuilt in guest/prebuilt,
      with its Kernel > Add entries in `set.toml` and the record of its
      sources in `sources.toml` (`make -C guest prebuilt`;
      `make -C guest prebuilt-check` fails when they differ from the tree).
      reims-ctl adds the set to an image, since a Linux host cannot build it.
    - Arm64 guests: the same sources build for arm64e (`ARCH_NAME=arm64e`)
      into a second set, guest/prebuilt-arm64e (`make -C guest
      prebuilt-arm64e`), for the arm64 guests from macOS 14 that Ambrosia
      boots (arm64 macOS 11 to 13 are not supported for now: 13.6 offers
      the device no MSI, and the kexts have no INTx path); Ambrosia's config bundle adds it to the guest's kernel
      collection (docs/qemu.md, "arm64 guests"). An arm64 kernel collection
      has no AppleGraphicsDeviceControl and no IOAcceleratorFamily2, so the
      arm64e kext has a Graft declaration and an Info.plist of its own
      (src/graft-arm64e.json, src/Info-arm64e.plist): IOFramebuffer and
      IOAccelerator from IOGraphicsFamily, and no device control. The set
      starts with Graft's arm64e build, Graft-arm64e.kext from guest/graft,
      which starts each library the arm64e manifest declares,
      IOMobileGraphicsFamily among them, before it binds against it.
    - The arm64 display (owner, 2026-11-08): an arm64 WindowServer drives no
      IOFramebuffer (measured on 27.0.1 with SIP on: a bound IOFramebuffer
      consumer got no user client, and the system had no
      IOFramebufferUserClient with WindowServer up), so the arm64e display
      is an IOMobileFramebuffer: a subclass of IOMobileFramebufferLegacy,
      as Apple's own paravirtual display, AppleParavirtDisplay, is on every
      release from 13 to 27. Its vtable grows release by release (Legacy's
      has 445 slots on 13.6 and 484 on 27.0.1), so Graft builds the
      subclass's vtable from the live parent at bind time and places its
      overrides by method. The front end (ReimsGraphicsMobile.cpp)
      publishes the display as the paravirtual display does: its
      attributes, and its modes as IOAVFamily's timing and colour elements,
      a timing for each mode the device lists and one 8-bit colour mode.
      WindowServer sets one of them by its colour and timing IDs
      (set_digital_out_mode), which the device then shows by `SET_SCANOUT`,
      as x86-64's setDisplayMode does. The display is external and
      plugged in from its start (`hotPlug_notify`), as the paravirtual
      display's are: WindowServer reads an external display's modes, and
      sets one, at its start and at each hot-plug notice, and asks for an
      internal display's notices only on 27 (QuartzCore's AccelServer and
      IOMFBDisplay). The display starts in its preferred mode
      (start_hardware), which WindowServer then sets.
    - The arm64 display's cursor and mode changes, as the paravirtual
      display has them: a swap's layer 1 is the display's cursor
      (RgfxMobileCursor.hpp), and the display publishes `CursorPlane`. A
      swap that gives layer 1 sets the device's cursor from its surface's
      image (`SET_CURSOR`, through the cursor's slot) and moves it
      (`MOVE_CURSOR`, the swap's place plus the hot spot), or hides it
      where the layer has no surface; a surface with no image is shown as
      the swap's in place of layer 0's. A change of the device's modes
      (`DISPLAY_CHANGED`, as a resize of the host's window makes one)
      publishes the display's attributes and modes again, shows the new
      preferred mode where the device no longer lists the one shown, and
      tells WindowServer through the class's hot-plug notice
      (`hotPlug_notify`) and `kIOMessageServicePropertyChange`. The notice
      says the display is unplugged and plugged in again, each once
      WindowServer has taken the one before, which it does as it asks
      `get_digital_out_state`, and told again where it has not
      (`RgfxPlugNotices`): told of both at once, a busy WindowServer kept
      the display and the mode an app had set. One of several displays at
      the same scale stays plugged in, so that the displays keep their
      places (`rgfxMobileChangesLive`).
    - The arm64 display's colour. WindowServer sets its accessibility
      matrix with each swap until the call succeeds
      (`swap_set_color_matrix`, function 2), and the display shows it as
      the device's `DISPLAY_COLOR` matrix stage, applied to the surface's
      encoded values (RgfxMobileColor.hpp). WindowServer also sets an ICC
      chain by `set_block`: per layer, a Src2XYZ curve and matrix and an
      XYZ2Blend matrix and curve; for the display, after the layers are
      blended, a Blend2XYZ curve and matrix and an XYZ2Device matrix and
      curve; and tone map, user gamma and black point stages between. The
      blocks' numbers are the release's: 26.6.2 and 14.6.1 number each
      block one below 27.0.1 (matrix 0x32 and curve 0x33, against 0x33 and
      0x34), 14.6.1's curve block is 0x248 bytes where the others' are
      0x290, and its curve stages from Blend2XYZ on sit one lower. The
      display reads each block in its release's numbering, by the kernel's
      major version, for the releases measured, and refuses every block of
      another release and every location not measured on its own. The
      class answers every block `kIOReturnUnsupported`, and WindowServer
      logs "Failed to set ICC matrix" or "curve" for each refused block of
      the four colour-space locations. In every burst measured on 27.0.1
      (three at login, and one after each switch of the display's profile
      to Generic RGB, to Display P3 and back), layer 0's half and the
      display's half are each the identity: WindowServer composites in the
      profile's own space. The display applies no chain to layer 0 or the
      display's half. It takes a block there only where the chain the block
      leaves is the identity, and so is what the display shows. The halves
      are judged as pairs, because
      WindowServer sends each half's first block before its second: the
      first is held, and the second is taken where it inverts the first
      (matrices' product, and curves' composition at 1025 inputs, within
      2^-14). The cursor's layer 1 is the exception: its standard-sRGB
      source is not what the display's blend space inverts (0.0024 off at
      login, from the published white, and 0.25 to 0.35 after a switch to
      Generic RGB or Display P3, whose curve differs from sRGB's too), so
      where the host took `CURSOR_COLOR` the display takes each block of
      layer 1's chain it reads, and the host converts the cursor's image
      through it ("The cursor's colour"); where it did not, layer 1 is
      judged as the others are. User gamma, the curve an app sets over the
      display with CGSetDisplayTransferByFormula or ByTable, comes a block
      a channel: a formula as a Type2, a table as 1024 floats in the
      caller's memory (measured on 27.0.1). The display takes it where the
      host took `DISPLAY_COLOR`, and sends it as the last colour stage, 256
      values a channel, with a present that keeps the surface shown:
      WindowServer draws nothing for a curve, so its next frame may be a
      minute away (measured on 27.3). The straight line, which it sends
      where no app set a curve, turns the stage off. The
      display refuses the rest, as the class does (RgfxMobileICC.hpp). So
      a login logs no "Failed to set ICC" line where it logged 32 before
      (one, the cursor's matrix, on a host without `CURSOR_COLOR`), and the
      host's colour stages stay off: the accessibility matrix stays alone
      in the matrix stage.
14. **IOSurfaces follow the discrete model.** IOSurface.kext allocates
    surfaces in guest RAM, CAMetalLayer drawables and window backing stores
    included. The accelerator gets a per-surface device cache with a sync
    callback when the CPU locks the surface. So a surface's guest pages are
    its CPU copy, and its GPU copy lives in VRAM as the device cache, synced
    at the points IOSurface and the bundle define: CPU lock and unlock, and
    the GPU's use of a CPU-written surface. Surfaces the CPU never touches
    are never copied. A surface the GPU renders and the CPU locks is two
    copies synced at lock and unlock, as Managed textures are. A texture over
    host memory (over a Shared buffer, or a CPU-locked surface) follows
    metal2vulkan's host-page rules: in place where only sampled, otherwise a
    shadow copy that is announced.
    - **The pages:** where the device has `RGFX_FEATURE_SURFACE_PAGES` and the
      host's linear textures can lie over every plane (the base is a page's,
      each plane's offset from it and its rows are multiples of the host's
      linear texture alignment, or of 16 bytes where every surface is cached,
      every plane lies in the allocation), the bundle asks the kext for the
      surface's shared block in place. The kext wires the surface's whole
      allocation (on x86-64 the kernel gives its pages in ascending runs of a
      clump, 16 KiB at the stock clump size and 64 KiB under the `clump_size=16`
      that new OpenCore images set, on macOS 15 and 26 through RgfxGate's
      free-page order route: "Free-page order (x86-64)", below), writes its page
      runs into the block past the part the processes map, and hands them to the
      host (`SURFACE_PAGES`, answered). The block holds only the header and the
      writers. Each process's buffer over it is one `BUFFER_OVER_SURFACE_PAGES`,
      and each texture lies over its plane's own offset and rows in that buffer.
      What the buffer holds is the host's device cache of the surface, on the
      Vulkan platform for every such block ("The device cache" and "Every
      surface cached", below). Where a block has no cache, it is the pages
      themselves, which the host maps as one view: the GPU and every CPU then
      use the same bytes, and nothing is copied or synced. The
      kext takes a plane in place of up to 4 GiB of whole pages, past 256 MiB as
      below it: its block's span and the runs past it, at most 16 MiB of runs,
      fit 512 MiB together (`guest/kext/src/RgfxSurfaceBlockShape.hpp`). Where
      every surface is cached ("Every surface cached", below), the host keeps
      such a plane only within its device's `maxBufferLength`, its device cache
      being one buffer of the plane's size: on a Radeon 780M (RADV, Mesa
      26.2.6), whose answer is 2 GiB, a 2 GiB plane went in place and the
      texture over each plane of 2.15 to 4 GiB was nil (measured 2026-12-02). A
      copy block holds a plane of at most 256 MiB, so a larger surface that does
      not go in place takes a block of its process's own, where the region has
      room. A surface whose layout misses the host's alignment, a device without
      the feature, or pages the host refuses (not whole pages of guest RAM, or a
      view it cannot map) keep the copy below; so does every other holder of
      that surface, since the kext gives a surface's blocks in one mode.
    - **The copy:** a surface's GPU copy is one region block, holding every
      plane in plane order, that every process holding the surface shares
      (the kext's, found by plane 0's pages; "Processes name only their
      own"), so one process's GPU writes reach another's GPU with no copy, and
      a texture over one plane that reads another (a two-plane YCbCr texture
      over plane 0 would read plane 1's chroma; the bundle ends the process
      at one, as the x86 Macs do, dgpu-oracle.md Q13) finds both in one
      buffer. In
      either mode, its `TEXTURE_FROM_IOSURFACE` carries the surface's facts
      (`RgfxSurfaceFacts`: OSType, planes, size, plane 1's place, YCbCr
      matrix), which the host's surface creator reads as Metal reads the
      surface. The copy syncs from the pages before
      a commit where the surface's seed moved since any holder synced it, and
      back to the pages, with no lock of the surface, at the completion of
      each command buffer that writes it. The block's header holds the seed
      every holder agrees on (`guest/bundle/src/RgfxIOSurface.h`).
    - **A surface with no CPU address** is one macOS lets no CPU see. In an
      arm64 macOS 27.3 guest, WindowServer draws the whole screen into one while
      a protected video is on it (measured with TV's trailers, 2027-01-02), and
      ends itself where the device answers no texture over it. The device
      protects nothing it shows, so it takes such a surface and shows none of it
      (`RgfxHiddenSurfaceTexture`, `guest/bundle/src/RgfxIOSurface.h`). Each
      texture over it lies over a Private buffer that the process's textures
      over the surface share, in no surface's name (`iosurface_id` 0). A render
      pass draws to a texture of its own instead, which nothing else reads. The
      host knows the surface's id by a third texture, black and never written,
      so the display, a screenshot of the VM and its suspend picture show black
      until macOS presents another surface. The video driver decodes into no
      such surface and encodes from none, and the processes share nothing
      through one.
    - **CPU locks** wait for the GPU's pending writes, as Metal's do on the
      x86-64 Macs (measured on a MacBook Pro's AMD Radeon Pro 5300M and Intel
      UHD 630 under macOS 26.7, `guest/bundle/tools/lock_probe.m`). Where the
      Macs measured agree, their answer is the contract and is kept exactly;
      where they differ, the docs promise neither answer and the cheapest one
      within them is taken:
      - a read-only or read-write lock of a surface, in any process, returns
        once every buffer that writes the surface has finished and its
        results are in the pages. The AMD, the Intel and the M3 Max agree:
        contract, kept exactly;
      - a pending buffer that only reads the surface holds no lock on the
        AMD and the Intel, and an x86-64 guest does the same. The M3 Max's
        read-write lock waits for it, an AvoidSync one too, and so does an
        arm64 guest's: the arm64e kext takes the readers the surface's block
        names once the writes are done, and waits until the device has
        completed them. A buffer behind an event not signalled yet holds no
        lock on the M3 Max, and the bundle names one only once it is
        scheduled. The wait ends after 250 ms at most, in case a read waits
        for the locking thread all the same, and that read holds no later
        lock (`guest/kext/src/RgfxSurfaceReads.hpp`). A buffer
        writes a surface it draws to, a blit writes to, it uses with Write
        usage, or binds where a draw's or dispatch's function declares a
        `write` or `read_write` texture: the bundle reads each entry point's
        arguments from the AIR metadata of its bitcode in the `.metallib`
        (`guest/bundle/src/RgfxAirArguments.hpp`), since the host gives no
        binding reflection. Those declared under function constants are the
        function's whatever the constants' values. Where the arguments do
        not read (a binding of a kind the reader does not know among them),
        or a written texture's binding index is an expression of function
        constants, a bound texture counts as written where its usage has
        ShaderWrite or is unknown. A surface used without Write usage counts
        as written at a draw or dispatch whose function's arguments do not
        read or whose argument buffer may write a texture: Metal takes
        useResource's usage for the app's promise, but a discrete Mac's
        driver lands a write the promise left out. Narrowing may only drop a
        write the function cannot make. The same rule decides the copy's
        write-back: a buffer writes a copy back to the pages only where it
        writes the surface, never for a surface it only reads;
      - the committer's own lock waits from the buffer's submission on. At
        the commit itself the AMD's returns at once, a race. Loose: ours
        waits from the commit on;
      - a read of the pages with no lock after the buffer completes sees the
        GPU's pixels on ours and stale ones on the AMD and the Intel. The
        docs ask for a lock before the CPU reads, so either holds.

      The kext drives IOSurface's
      device caches as those Macs' drivers do (measured with fbt on the AMD's
      IOAcceleratorFamily2 and the guest's IOGPU; the kext's
      `RgfxIOSurfaceKPI.hpp`). At the first write a process names of a
      surface's shared block, the kext looks the surface up by the
      IOSurfaceID the process gives and takes it only where its memory holds
      the block's first page, makes its device cache for the accelerator with
      the kext's control function, and keeps both with the block. Each write
      named marks the cache current, which moves the surface's seed once, as
      Metal's submission does, and has IOSurface call the control function in
      every CPU lock of the surface: op 2 waits while a write is pending, and
      op 3 releases the reference IOSurface took on the cache for the lock,
      or for a purgeable change (ops 6 and 7), as the AMD's driver does. A
      write retires at the bundle's retire call after the buffer's completion
      and write-back, or, for a surface drawn in place, once the queue's
      completion ring's `completed_seqno` reaches the buffer, whichever comes
      first. A lock waits with no deadline until the device has completed
      every pending write's buffer, however long the host takes, a compile
      the buffer waits behind among it, as Metal's lock waits for the GPU's
      writes; then it waits 2 s at most for the bundle's retire, so a
      process that locks a surface on the thread that would retire its own
      writes goes on, with an "RGFX: WARN" line
      (`guest/kext/src/RgfxAcceleratorLocks.cpp`, `rgfxLockGivesUp`). The
      device's stop and the locking thread's abort end the wait.
    - **The device cache:** every host that maps the surfaces' pages has
      `RGFX_FEATURE_SURFACE_CACHE`, within a budget on any GPU (*Device
      caches on a GPU that shares the CPU's memory*, below), and a block the
      kext marks cached (`RGFX_SURFACE_PAGES_CACHED`) gets a device cache on
      the host: a Private buffer of the surface's bytes, which every buffer
      over the block is, and an image of its own for each shape of texture
      the guest makes over the surface, filled from the pages and copied back
      into them; a texture over the surface is a view of its shape's image,
      or lies over the buffer where it takes no shape. A write through one
      shape is copied, at its encoder's end, into the plane's other shapes, so
      the next encoder reads it through any texture over the plane
      (`decode::surface_cache::shapes`; dgpu-oracle.md Q37). The
      block's `SURFACE_PAGES` carries the surface's `RgfxSurfacePagesLayout`
      where the bundle gave it, a deferred block's too, and the cache's copies
      into the pages then take the surface's texels alone, each plane's rows,
      so the bytes beside them stay as the guest's CPU wrote them. The
      answer is that of a message with no layout. Each
      command buffer names the cached surfaces it uses
      (`RGFX_OP_SURFACE_USE`), on the arm64 device those committed to a
      residency set it uses or its queue holds among them (named as read, a
      set carrying no usage: a shader's write to a cached surface the buffer
      reaches only through a set is not downloaded at the CPU's next lock,
      where Metal on an Apple GPU shows it; naming every member as written
      would download each at every lock), with the kext's count of the
      surface's read-write locks when it was committed; the host fills the cache from
      the pages before the first buffer of a newer count, on its own transfer
      queue, after every buffer that used the cache before. A new cache is
      made as zeros and owes its first fill from the pages, as of the count in
      the block's header then, which the first thing that reads it makes: a
      named use, a present, a buffer of render, compute or blit work in the
      process that made the block's first buffer, and a buffer over the block
      in any other, so a texture that a buffer reaches through an argument
      buffer with no `useResource:` (which no `RGFX_OP_SURFACE_USE` names)
      reads the pages. A buffer of decodes alone that writes the whole of both
      planes of a new two-plane 4:2:0 surface (a decoder's new output) takes
      the fill as met instead: its picture lands over the zeros, and the
      cache's copies into the pages copy those planes' rows alone from then
      on, so the pages' other bytes (CoreVideo's header) stay as the CPU wrote
      them; a decode that answers no picture makes the fill. A block named
      again over the same pages is filled again, as of the count then. The
      count moves at a read-write lock, and IOSurface calls no control
      function at its unlock, so a fill made while a CPU holds the lock (a
      buffer's committed then, or one the host makes at that count for its
      own reasons: the first fill a block owes, a block named again) holds
      the pages as they were mid-write. Where the kext took
      `RGFX_FEATURE_SURFACE_REFILL`, each count has a refill record in the
      block's header (the bundle's `RgfxSurfaceHeader`, which the kext's count
      shares; the kext's `RgfxSurfaceRefill.hpp`): the kext writes it as it
      caches the block and at each read-write lock, before the count, with the
      surface's unlock seed then, which the lock's unlock moves (the kext
      moves the count inside the lock, before IOSurface moves its lock seed).
      A commit that names a count whose record is not settled reads the
      surface's lock and unlock seeds from the kext
      (`kRgfxAccelMethodSurfaceSeeds`); while the unlock seed is the
      record's, the lock held or being taken, it asks nothing, and the first
      commit once it has moved past it, in any process, carries
      `RGFX_SURFACE_USE_REFILL` and settles the record. The host then fills the
      cache again at the count it holds, unless a buffer that may write it was
      committed since the cache was last copied into the pages, whose write a
      fill would lose: it keeps the cache, as without the flag. Both are
      counted, the bundle's in its surface copies' summary and the host's in
      the caches' (`reims-vgpu`'s `surface_cache.rs`, "Refill"). The pages
      are written from the cache only at `SURFACE_DOWNLOAD`, which the kext asks
      at a CPU lock that follows a GPU write, and at the block's
      `BLOCK_RELEASE`, and only where a buffer that may write the surface was
      committed since the last copy (`reims-vgpu`'s
      `graphics/decode/surface_cache.rs`). No device of the host writes a
      cached surface's pages: a video device's frame goes into the cache, or,
      in a CPU lend, under the read-write lock the kext took for it, which
      moves the count.
      Each choice, by what real GPUs show (M3, AMD and Intel Macs):
      - *Contract, where all agree:* a CPU lock after a GPU write sees it,
        and a GPU use after a read-write lock sees the CPU's writes; the
        seed moves at a read-write lock (not at its unlock), not at a
        read-only one, and by one at a GPU write's commit (the kext's).
      - *Loose, where they diverge, the cheapest chosen:* a CPU write without
        a read-write lock reaches the GPU only at the next fill, as on a GPU
        of its own memory (the M3 sees it at once); a command buffer
        committed before a CPU write and still running reads what it read,
        since a fill waits for it; a buffer committed while a CPU holds the
        surface locked for writing reads the pages as they were then, and the
        CPU's writes after it reach the first buffer committed after the
        unlock that names the surface (the refill, above), whatever filled the
        cache while the lock was held; a buffer of an
        older count taken after a fill of a newer one (two queues' buffers
        committed apart and taken in the other order) reads the newer bytes;
        a download of a cache nothing
        wrote since its last copy copies nothing; a decoder's new output whose
        picture fails to land (its copy into the caches among the causes:
        the runtime made no blit encoder for it, docs/video/devices.md), or
        lands short of its planes, reads zeros where the picture did not write,
        where the pages would give their bytes
        (Metal leaves a failed decode's output undefined, and a new surface's
        texels are the kernel's zero-filled pages unless its client wrote them
        under a lock, which moves the count and has the decode's use fill the
        cache); and a host whose GPU shares
        the CPU's memory keeps no cache of a surface past its caches'
        budget, which lies in place as above (below).
      - *Which surfaces are cached:* the guest's choice, and the host's
        invalidation. The bundle asks every block in place cached, of any
        planes and format, as a GPU of its own memory keeps a copy of each
        surface it uses: the windows, layers and drawables the guest's
        compositors and apps draw, and video frames, which the GPU writes as
        a decode's output or a conversion's destination. Measured on the RTX
        5080: VideoToolbox's 10-to-8-bit conversion of a 1080p frame into a
        420v surface not cached takes 4.8 ms of the GPU, its writes crossing
        the bus into the pages. The outputs of the bundle's own video driver
        ask no cache where the host lands no picture in one (no
        `RGFX_VIDEO_CAPS_OUTPUT_CACHED`, item 16), its decode writing their
        pages: their textures ask under `RgfxAskUncachedScope`. A host
        whose hardware video lands pictures in device caches says the flag
        wherever the kext makes them, of every surface (`SURFACE_CACHE`, on
        every host), where the outputs then ask with their layout as any
        other surface does. Correctness
        does not rest on that choice:
        a surface a host-side device writes (the M2 scaler, the VideoToolbox
        decoder) may be cached all the same, and the host invalidates the
        cache of a block whose pages such a device wrote, so the next
        `SURFACE_USE` fills it from the pages and a download copies nothing.
        The device says `RGFX_FEATURE_SURFACE_CACHE` only with that
        invalidation in place.
      - *The guest's side:* the kext makes a cached block's IOSurface device
        cache with the block, and its control function, at op 2 of a CPU
        lock once the GPU's writes are done, asks `SURFACE_DOWNLOAD` where
        the GPU wrote the surface since the pages last took the cache, and
        waits for the answer, one lock of a surface asking at a time. One the
        host refuses, its GPU out of memory for the copy, is asked again for
        2 s from the first refusal, as the cache still holds the picture and
        the pages don't; once a lock gave up, the next ask theirs once until
        one is answered OK. A read-write lock then moves the surface's CPU generation, the count
        the kext writes into the block's header for the processes. IOSurface
        calls op 2 at every read-write lock of a surface with a device cache,
        current or not, and at a read-only lock only where a GPU write made
        the cache current (`RgfxIOSurfaceKPI.hpp`), so the count misses no
        read-write lock and a read-only lock after a GPU write downloads.
        Once the block's last holder lets it go, the block sleeps rather
        than going: dormant, it keeps the host's cache, its generation and
        its watch of device writes, the kext keeping the surface and its
        device cache retained and the surface's memory wired, so its
        IOSurfaceID and its cache are no other surface's meanwhile. The next
        ask of the surface, which IOSurface answers with the same device
        cache, holds the block again (`BLOCK_SHARE` with no `SURFACE_PAGES`),
        and the cache is used again rather than made and filled anew, as a
        GPU of its own memory keeps a surface's copy past the textures over
        it: in a window drag 98% of the blocks asked were such a surface's,
        most back within 100 ms. A dormant block is let go on the release
        thread, never in IOSurface's call: at op 5 (a client of the surface
        going, or the surface made nonvolatile after empty); at op 7 to
        empty, and a surface made empty while held does not sleep; at its
        sleep where the surface has no client left, its last gone while the
        block was held (IOSurface's client count, read once there); past
        1024 dormant blocks or an eighth of the guest's memory in their
        surfaces' wired bytes, and where the table or the region has no room
        for a new block, those of surfaces made volatile first (IOSurfaceRef.h
        lets a volatile surface's contents go), then the oldest; where an
        ask of the pages names another cache or the other mode; and once it
        has slept 10 s (`kRgfxDormantAgeMs`), the host's age for a shape no
        texture references, on a timer armed for the next block's age, and
        for none while no block sleeps. Made
        nonvolatile again (op 6, or op 7), a surface is neither volatile nor
        empty for this. A let-go block's `BLOCK_RELEASE` copies the cache
        into the pages where a buffer wrote it since the last copy, and a
        lock waits for the answer. Of the blocks let go for their age, one
        whose release copies is in flight at a time, the next let go at its
        answer, so the dormant blocks a close leaves, which age together,
        copy one after another rather than as one burst of releases beside
        the frames; one that copies nothing goes at once. The surface's next
        ask then takes a new block over its pages, which hold its bytes. The
        host makes the releases' copies one at
        a time, each once the last has landed and as long again as it held
        the GPU has passed, or 2 s after its ask at most, so a burst of
        let-gos leaves the GPU to other work, the host's NVDEC among it,
        between them (`reims-vgpu`'s `surface_cache.rs`, "Releases' pace").
        The kext releases the device cache, then
        the surface, then unwires the memory. Where the surface has no
        client left as the release is posted, the release says so
        (`RGFX_BLOCK_RELEASE_NO_CLIENT`), and the host copies all the same,
        counting it: a mach port or an XPC object holds a surface with no
        client, and a process that looks the surface up from one reads its
        pages (a Dock icon showed another app's icon, the bytes its pages
        held before the GPU drew it, while the host dropped such a cache
        uncopied). The kext logs the dormant
        blocks' count and the let-gos by cause. Op 6, which IOSurface calls
        as a surface turns nonvolatile again, is answered as the AMD's driver
        does (a byte set to 0xff), so IOSurface answers the old state
        volatile, after volatile and after empty alike, the contents kept,
        which IOSurfaceRef.h's old states allow. A present of a cached
        surface carries its generation. In the
        bundle, a commit names each cached surface its buffer binds,
        attaches, blits or declares it uses, with the generation the header
        holds and whether the buffer writes it, before the first encoder;
        and a texture's own CPU access (`getBytes`, `replaceRegion`) locks
        the surface as a CPU access does (`guest/kext/src/RgfxSurfaceCaches.hpp`,
        `guest/bundle/src/RgfxIOSurface.h`).
      - *Deferred pages:* a fresh surface only the GPU touches has no guest
        pages until a CPU lock needs them, as on a GPU of its own memory (the
        AMD 5300M's footprint grew 0 KiB from a 3840x2054 surface's first GPU
        use). Where the kext took `RGFX_FEATURE_SURFACE_DEFERRED`, and no
        IOSurface mapper device (`IOSurfaceParavirtMapperService`) is matched, a
        cacheable ask in place of a surface that reads fresh (its seed 0, none
        of its pages resident, compressed or paged out) defers its block: the
        kext makes the device cache and sets its control function first, then
        reads the seed and the pages' counts under a read-only `lockSurface`,
        which waits out any lock calling the control functions, so a read-write
        lock either moved the seed before the read or calls the control function
        after it (`RgfxIOSurfaceKPI.hpp`). A page a writer that takes no lock
        dirtied is resident, or, compressed or paged out since, counted so, and
        holds bytes the cache's zeros would lose. The kext counts only a surface
        whose memory is a buffer the kernel allocated
        (`IOBufferMemoryDescriptor`, anonymous memory, never a client's own,
        which may be a file's). It counts them on every kernel the same way: it
        maps the memory read-only into the kernel's map for the count (IOKit
        puts a pageable buffer's kernel mapping inside one of its pageable maps,
        a submap of the kernel's, which the kext finds through
        `IOIteratePageableMaps`), and `mach_vm_region`'s
        `VM_REGION_EXTENDED_INFO` walks the mapping's regions, which count each
        page resident or compressed or paged out (`pages_swapped_out`;
        **measured** on 11.7.11 against each page's disposition, with the pages
        in the compressor and on swap). `mach_vm_region` and `kernel_map` are
        strong imports from `com.apple.kpi.unsupported`, which every release
        kernel checked exports (x86-64 11.7.10 to 26.7.2, arm64 13 to 26). The
        regions must be the mapping exactly, none a pager's: a region past it, a
        gap, or one with nothing to count refuses the count. A surface not
        counted is never fresh, so its block's pages are named at its ask
        (`guest/kext/src/RgfxAcceleratorLocks.cpp`). Found fresh, its
        `SURFACE_PAGES` carries `DEFERRED` and no runs, the block keeping room
        for one run a page of the whole allocation, every plane's; the host
        makes the cache as zeros. Not fresh, or refused, the kext names the
        pages at once, as for any block. A surface no CPU lock touched may still
        have a few pages resident, written by a process that takes no lock:
        **measured** on the 780M, VTDecoderXPCService writes page 0 of each new
        decoder output before the first decode (all 208 of a 4K HEVC session's
        in Safari, macOS 26, the other pages never resident), so a test of no
        page resident named each one's 12 MiB at once, wired and filled with
        zeros (5 to 7 ms of the guest's each). Where the kext took
        `RGFX_FEATURE_SURFACE_DEFERRED_CARRY` and counts 1 to 16 pages resident,
        it answers a cacheable ask that offers it with a request for a list
        (`kRgfxReturnListResident`), making no block: the bundle asks again, and
        lists after the layout the surface's resident pages it finds in its
        mapping (`mach_vm_page_range_query`), 16 at most. An empty surface is
        not looked at: the look goes through every page, about 0.2 ms for each
        4 MiB, and the kernel's count takes 10 us. **Measured** on the 780M,
        macOS 26.7.2: with a look at each process's first ask, a Chess window
        resized at 3840 by 2160, whose every new surface is empty, spent 23 % of
        the app's main thread's running time in it. The kext defers a surface
        fresh but for them: under the same read, the fresh test's own verdict on
        its counts with as many pages resident as listed and none compressed or
        paged out (so where nothing is counted nothing is carried), the listed
        runs wired with `kIODirectionPrepareNoFault`, and the counts read again
        after the wire the same, so a listed page not resident either fails the
        wire or, faulted in, raises the count, and a page written or compressed
        meanwhile shows too (**measured** on a macOS 26.7.2 guest: such a wire
        fails, `kIOReturnNoResources`, faulting nothing in;
        `guest/kext/src/RgfxDeferCarry.hpp`). Its `SURFACE_PAGES` then carries
        `DEFERRED` with runs: the surface's bytes in order, each carried page at
        its guest address, every other run `RGFX_PAGE_RUN_ZEROS`. The host makes
        the cache of zeros and copies the carried pages into it as a new cache's
        first fill, after the zeros: before what reads the cache next, or never
        where a decode writes the planes whole first. The kext keeps the carried
        pages wired until the block's pages are named or its release is
        answered, and lets them go at a refusal; any other read, a wire refused
        or a page faulted in names the pages at once, as before. A deferred
        block is found by its surface, never by pages, and its holders wire
        none. Its first read-write lock, or a read-only one after a GPU write,
        wires the pages and names them (`ATTACH`) before it goes on, one lock at
        a time, under no lock of the contexts'; a read-only lock of a surface
        the GPU never wrote names none, a fresh page reading as the zeros the
        cache holds. A dormant deferred block stays at a client's going (op 5)
        while others are left. Its release names its pages first where the GPU
        wrote it and the surface is retained past the kext's own three
        references (the table's, the device cache's, and the release thread's),
        so the release copies the cache into them; else nothing reads them.
        Deferred blocks fit the host's budget (`DEFERRED_BUDGET_LO` and `_HI`),
        held and dormant, and dormant ones are let go past the smaller of half
        of it and an eighth of the guest's memory, the cap of the other dormant
        blocks' wired bytes, the oldest first
        (`guest/kext/src/RgfxSurfaceBlocks.hpp`), and once they have slept 10 s,
        as every dormant block is. Only the host's cache holds a dormant
        deferred block's bytes, so the guest's cap and the age bound what the
        host keeps for surfaces no process holds, and how long. Half the budget
        alone is sized by the host GPU's memory and left the count of 1024 to
        bind: after the browser closed, the dormant blocks' caches held 3,862
        MiB of images on the host, on an 8 GiB arm64 guest (**measured**, macOS
        27.0.1 on an M3 Max).
    - **Device caches on a GPU that shares the CPU's memory:** such a host
      offers `SURFACE_CACHE`, `SURFACE_DEFERRED` and `SURFACE_DEFERRED_CARRY`,
      as a GPU of its own memory does, so the kext caches every surface it asks
      cached and defers the fresh ones. A Mac on an Intel GPU, whose GPU shares
      the CPU's memory, does the same: it keeps a GPU copy of each IOSurface the
      GPU uses, in the GPU's own tiled layout, made with the first texture over
      it, and copies it into the pages at a CPU lock after a GPU write, so a
      surface both drawn and locked costs twice its bytes (**measured** on a
      MacBook Pro's UHD 630 under macOS 26.7.1: a 4K read-only lock after a GPU
      write took 2.2 ms warm and 6.7 ms clocked down, and the GPU's fills of the
      copy ran at 1.0 to 1.8 times those of a Private texture, where ours over
      the guest's pages on the Iris Xe run at 4.1 times). On the Iris, 96.5% of
      Launchpad's GPU writes land in three compositor surfaces the CPU never
      locks, which a cache keeps in the GPU's memory. The caches fit one budget
      together, deferred or not, on any GPU, a share of the GPU's memory budget
      as the platform answers it, read again while the VM runs. They are host
      RAM beside the guest's pages here, and the budget is half of it, twice the
      deferred blocks' (a quarter held a WebGL page's surfaces in place on a
      Radeon 780M with an 8 GiB guest, at 1385 MiB, and its frames fell from
      33.0 to 24.6 a second; unbounded, the caches held 1762 MiB at most). On a
      GPU of its own memory they are that memory, beside everything else the
      runtime places there for the guest, and the budget is two thirds of it:
      unbounded on a 4 GiB Radeon RX 550, the caches were the most of what QEMU
      asked of the card when it asked for more than the card has (a browser's 3D
      page and a video), and two thirds lies under what they hold that no budget
      can trim there (`reims-vgpu`'s `graphics.rs`, `cache_budget`). Every cached
      block keeps its cache past it, and the budget trims the shapes no texture
      references, least recently used first (`reims-vgpu`'s
      `decode/surface_cache.rs`, "Within a budget"); a deferral past the
      deferred blocks' own is refused, and the kext names its pages. The
      device's summary of its caches counts the blocks past the budget and the
      most bytes the caches held.

      Feature bits 29 and 30, the ask's flag (bit 4 of a `SURFACE_PAGES`'
      flags) and the answer's status, 7, belonged to a mode no host offers any
      more and are not given again; a host answers an ask
      `RGFX_STATUS_INVALID_ARGUMENT`.
      The guest lays its surfaces' rows out as the GPU's images take them
      in place: where the host's GPU aligns a linear image's rows to more
      than IOSurface's 64 bytes (256 on RADV), the host says so in the
      device info's `linear_row_alignment`, and the kext has IOSurface align
      the bytes per row and the plane offsets it works out for a surface to
      it, at the accelerator's start, as a GPU's accelerator does
      (`IOSurfaceRoot::updateLimits`; `guest/kext/src/RgfxSurfaceRows.hpp`),
      since the GPU's linear image of a plane starts at such an offset too.
      IOSurfaceGetPropertyAlignment answers both to the processes that work
      out their own. A client that places its planes or rows itself keeps
      them (CoreVideo's first plane 32 bytes into its surface, its rows at
      its own alignment, measured in a macOS 26.7.2 guest whose IOSurface
      answered 256): a device cache of the surface places that plane where
      the GPU's images may start (above), and a texture over it in the
      pages that the GPU's linear images cannot hold is the runtime's
      shadow. Macs answer 64 bytes there (Intel) and 128 (the M3),
      and an Intel Mac's GPUs answer 256 for
      `minimumLinearTextureAlignmentForPixelFormat:`, so rows at 256 bytes
      lie inside what Macs do. A host whose GPU has memory of its own
      answers its GPU's alignment as well (the runtime's
      `minimumLinearTextureAlignmentForPixelFormat:` of BGRA8: 256 on RADV,
      discrete or not, and 128 on the RTX 3090 and RTX 2080, docs/lessons.md):
      a texture over a surface's pages takes the GPU's own linear image
      there only where its rows lie at the GPU's pitch, and otherwise is the
      runtime's shadow; a device cache of a surface whose layout the kext
      gives lays the planes' rows at the GPU's pitch (*The device cache*,
      above), so a texture over it takes the GPU's image whatever the
      surface's pitch.
      At the same start the kext lowers the largest surface IOSurface
      answers to `IOSurfaceGetPropertyMaximum`, as a Mac's GPU accelerators
      do: as wide and as tall as the device's 2D textures (the device
      info's `max_texture_width_2d` and `max_texture_height_2d`, which the
      bundle answers to Metal: 16384 on our device), and 16 bytes a pixel
      of that width a row, the largest pixel a texture over a surface has
      (`guest/kext/src/RgfxSurfaceLimits.hpp`). Macs answer 16384 wide and
      tall (the Intel and AMD Mac with 131072 bytes a row, the M3 with
      32768). Left at IOSurface's own INT_MAX, Safari 16.6 under macOS 13
      drew no tiles of a page that scrolls only vertically at 1x
      (**measured**, 13.7.8; docs/lessons.md).
    - **Why every surface is cached on a GPU of its own memory** (measured
      2026-11-13, one walk of the desktop's apps, Safari and Maps per GPU,
      with the device caches and with every surface in place first). In
      place, the GPU reads the layers it composites from guest RAM at each
      present, changed or not: 100 to 560 MB a present over an NVIDIA GPU's
      link, where the caches' walk carried 1 to 44 MB. What that costs is
      the link's rate:
      - RTX 5080 laptop, PCIe 5.0 x16: 6% fewer presents, and 7.8 ms of GPU
        time a present for 2.6;
      - RX 7900 XTX, PCIe 4.0 x16: level;
      - RTX 3090, PCIe 3.0 x4: 74% fewer presents, 109 ms of GPU time a
        present for 19.9.

      The presented surfaces alone in place cost as much on the 3090:
      WindowServer blends its frame in several passes, loads as well as
      writes, so about 169 MB crossed a present, and the walk's presents
      fell from 4324 to 1735.
    - **What a window costs on another GPU than the compositor's.** Each
      image presented crosses the link once (`graphics/rt_window.rs`, "The
      compositor's GPU"): 29.75 MB for a 3648 x 2039 window, 16.4 ms of a
      PCIe 3.0 x4 link, from any of the 3090's queue families alike. On the
      GPU that drives the screen nothing crosses.

15. **The stage 3 stack is IOGPUFamily.** x86-64 macOS 26 carries IOGPUFamily
    and IOGPU.framework, and the x86-64 port runs Metal compositing on them:
    WindowServer composites with Metal through an IOSurface display pipe on
    IOGPU that the driver provides. Ours serves that pipe, and the bundle's
    Metal device subclasses IOGPU.framework's `IOGPUMetalDevice`. The kext's
    `RgfxAccelerator` subclasses `IOAccelerator`, the base the SDK and the KDK
    have, as IOGPU's kernel classes and their user clients are Apple's own.

16. **Hardware video is AppleGVA's vendor driver, in our bundle.** On an
    x86-64 Mac, VideoToolbox's hardware decoders and encoders run in
    VTDecoderXPCService and VTEncoderXPCService, one of each per client
    process, through AppleGVA. AppleGVA reads the accelerator's
    `IOVARendererID` and `IODVDBundleName`, loads
    `/Library/GPUBundles/<name>.bundle/Contents/MacOS/<name>`, and calls its
    `AVD_CreateAVDAccelerator` for the driver's identity, its capability block
    and a table of sixteen entry points (sessions, bitstream and pixel buffer
    pools, command scheduling and status, parameters). Both services allow
    the bundle: their library validation is off, and their sandboxes read
    `/Library/GPUBundles` and open IOAccelerator user clients. A video
    plug-in of our own in `/Library/Video/Plug-Ins` is no way in: CoreMedia
    lists only Apple-signed plug-ins.
    - **Identity:** where the host's caps list a decoder (H.264 or HEVC),
      the accelerator's registry entry names the bundle, `reims-graphics`, as
      the video driver, with `IOVARendererID` 0x1020004, the AMD Navi
      family's, and `IOGVACodec` (`publishVideoCodecs`, before it
      registers); the bundle exports the two entry points beside its Metal
      device (`guest/bundle/src/RgfxVideoDriver.cpp`). On a host that decodes
      nothing, one with no video arm, it names no video driver: with the
      three keys VideoToolbox answered `VTIsHardwareDecodeSupported` true for
      H.264 and listed AppleGVA's H.264 encoder as hardware, though no
      session requiring hardware could be made (−12913 to decode, −12903 to
      encode); without them it answers false and lists no hardware encoder,
      and sessions requiring hardware fail as on a Mac without it (−12906,
      −12908) (**measured**, macOS 26.7.2 guest, Windows host with a UHD
      630, 2026-11-16). The arm64e kext names none on any host, nor HEVC
      decode or H.264 encode: the route is x86-64's, and with the keys an
      arm64 guest answered hardware HEVC decode true while a session
      requiring it failed −17692 and none reached the host (**measured**,
      arm64 macOS 14.6.1 guest, VA-API host, 2026-11-16). Arm64 macOS 26
      lists Apple's own AVE encoders as hardware whatever the kext
      publishes, and a session requiring a hardware encoder fails −12903
      there (**measured**, arm64 macOS 26 guest under TCG, 780M host,
      2026-11-16). AppleGVA drives an AMD driver
      through high-level commands (picture parameters and slice data;
      rate-control settings), which map onto the host's VA-API, NVDEC and
      NVENC, or VideoToolbox. The driver decodes
      H.264 and HEVC, each where the host's caps list it; HEVC in the profiles
      they list (Main into NV12, Main 10 into P010). It encodes H.264 where
      the caps list an H.264 encoder with a rate control, and the accelerator
      then publishes `IOGVAH264EncodeCapabilities`, with the ratings of an AMD
      Mac's (`VTRating` 350, `VTQualityRating` 50 on a Radeon Pro 5300M's,
      macOS 26.7.1): AppleGVA's `h264.gva` is listed as hardware, and a
      session requiring hardware is made and encodes on the host's encoder.
      Those ratings do not rank it: VideoToolbox lists `h264.gva` at 400
      whatever they say and its own software encoder at 200, so a session that
      names no encoder gets `h264.gva` too (**measured**, macOS 26.7.2 and
      11.7.11 guests, Iris Xe host, 2026-12-24). On a host that decodes and
      encodes no H.264 it publishes `IOGVAEncoderRestricted` in their place
      (`rgfxHidesH264Encoder`), with which VideoToolbox keeps `h264.gva` off
      its list; without it the encoder was listed there, and no session that
      required it could be made (**measured**, macOS 26.7.2 guest, RTX 3090
      host with its NVENC library hidden, 2026-12-17). It encodes HEVC Main,
      and Main 10 where the host has it too, where the caps list an HEVC
      encoder with a constant QP, through the HEVC encoder plug-in's Intel
      route ("HEVC encode takes the plug-in's Intel route", below).
    - **Routing:** AppleGVA hands a session to the AMD driver only on the
      Macs without an Intel GPU, or where `com.apple.AppleGVA`'s
      `gvaForceAMDKE` is set; elsewhere, an iMac20,1 among them, it looks for
      an Intel GPU and gives up without one. RgfxGate's install thread keeps
      the key set at every boot, after the bundle step
      (`guest/rgfxgate/src/RgfxGatePrefs.cpp`), in two files:
      `/Library/Preferences/com.apple.AppleGVA.plist`, and on x86-64 the
      global domain's for every user,
      `/Library/Preferences/.GlobalPreferences.plist`. In each, a key already
      true leaves the file untouched, an absent file gets a fresh XML plist
      of the key alone, an XML plist gets the key with every other byte kept,
      a binary one, as cfprefsd writes it (`defaults delete` leaves an empty
      one), gets the key with every other object's bytes kept, and an
      unreadable one is left and logged. An arm64 guest keeps the key in the
      AppleGVA file alone, as before: AppleGVA's AMD flow, the key's one
      reader, is x86-64's, and the arm64e shared cache of macOS 27.0.1 holds
      no image with the key's name.
      AppleGVA reads it from the next service start (measured on the guest,
      macOS 26.6.1). The global domain is for the processes that run AppleGVA
      in a sandbox of their own: Safari's H.264 decodes in WebKit's GPU
      process, not in VTDecoderXPCService, and that process's sandbox denies
      it `com.apple.AppleGVA.plist` (the kernel logs `deny(1) file-read-data`)
      while it reads the global domains. With the key in the AppleGVA file
      alone, AppleGVA there found no Intel GPU and every H.264 video in Safari
      decoded in software; with the key in the global domain the same
      process's sessions reached the driver (measured on the guest, macOS
      26.6.1, a 4K60 H.264 clip on the RTX 5080: NVDEC decoded all 980 of its
      pictures). Safari's HEVC decodes in VTDecoderXPCService either way.
    - **The GPU sits in a slot.** An x86-64 guest's `MTLDevice.location` is
      `MTLDeviceLocationSlot` (`lane_location` in
      `crates/reims-vgpu/src/graphics/device_info.rs`), as the device is a PCI
      card there. AppleGVA's H.264 encoder refuses 2vuy pictures, before it
      asks the driver, and yet lists 2vuy among what it takes, but where the
      Mac's board has no GPU beside AMD's (the iMac Pro's and the 2019 Mac
      Pro's) or the session names its GPU. VideoToolbox names it for a GPU in
      a slot or an external one alone (**read** in macOS 26.7.2's AppleGVA and
      VideoToolbox, 2026-12-24). With the device "built in", as it answered
      before, an app's 2vuy pictures reached AppleGVA and each failed with
      −12912; in a slot VideoToolbox converts them first. 2vuy is what
      AVFoundation gives an app that takes a webcam's frames and names no
      format (**measured**, macOS 26.7.2 guest, a USB webcam of MJPEG and
      YUY2, 2026-12-24). A low-latency session's formats are a fixed list in
      VideoToolbox, 420v, 420f and 2vuy whatever the location, so a 2vuy
      picture still fails there (−12902, **measured** on the same guest). A
      session that names its GPU codes in display order too, whatever its
      `AllowFrameReordering` says: AppleGVA's H.264 encoder then plans no B
      pictures, as on the iMac Pro and the 2019 Mac Pro. On a Radeon 780M and
      an RX 7900 XTX that gave 0.2 dB less to 1.3 dB more at a bitrate, and
      0.5 dB less for a fast film of 1280x720 at 1.5 Mbit/s. On an RTX 5080
      it gave film 0.23 dB less to 0.03 dB more, at up to 1.3% fewer bytes,
      and a desktop with text 1.6 to 3.7 dB more (**measured**, macOS 26.7.2
      guest, against "built in", 2026-12-24). On a host that
      encodes no ordinary H.264, as a Linux one whose Mesa was built without
      it, the device stays "built in" (`place_built_in`): macOS codes those
      sessions in its own software, which takes 2vuy as it is. A Windows host
      without NVENC tries its encoder as the device opens and may not know yet:
      there the device sits in a slot unless the trial has found no encoder
      by then (`GraphicsVideo::on_later_codec`). A host that answered
      low-latency H.264 alone, as such a Windows one did until its encoder took
      ordinary sessions, had macOS's encoder process, VTEncoderXPCService, end
      at each ordinary session the driver refused: malloc stopped it at a free
      of AppleGVA's own that was not valid. macOS then coded the session in its
      software and lost no picture, but left a crash report each time, 8 of
      them in a run with the device "built in" and 19 in the same run in a
      slot. A session AppleGVA refuses by the size the caps list, of 7680x4320,
      8192x8192 or 48x48, leaves none (**measured**, macOS 26.7.2 guest, Radeon
      780M host, 2026-12-24). An arm64 guest's
      device keeps "built in", as Metal gives a location to Intel Macs' GPUs
      alone.
    - **The GPU is named GFX0.** AppleGVA's video routing finds the GPU by
      the name real AMD Macs give its PCI device, `GFX0`. HEVC needs it: the
      accelerator names its IOPCIDevice provider `GFX0` in `start`, before
      `registerService`, and without that name `VTDecompressionSessionCreate`
      refuses every HEVC stream with −12913 and the driver is never called.
      H.264 decodes either way, and the `IOGVACodec` string makes no
      difference (measured on an RTX 5080 Laptop, 2026-11-03: three boots with the
      provider's default name refused HEVC with −12913; a fourth that changed
      only the provider's name to `GFX0` decoded every frame, H.264 still
      working). Where a device already carries the name (a renamer such as
      WhateverGreen, or a second GPU), the name is left as it was and that is
      logged, so two are never published
      (`guest/kext/src/RgfxAccelerator.cpp`, `nameProviderForVideo`).
    - **macOS 11 keeps small H.264 pictures off the hardware.** AppleGVA's
      H.264 decoder on 11 declines a picture of at most 480×320 pixels
      (153,600) where the session plays video (AppleGVA
      108.7.2). Its session create fails with
      −12913 (`kVTVideoDecoderNotAvailableNowErr`), which
      `VTIsHardwareDecodeSupported` still counts as supported. AppleGVA logs
      why only with its debug preference set. From 12 the floor is 64×64
      (AppleGVA logs "Playback Usage, resolution constrains: 64x64"). A Mac
      on 11 declines the same streams, so nothing of the device answers it,
      and a check of 11's hardware H.264 decodes a larger picture. Measured
      on the 780M host, 2026-11-08: on 11.7.11, 320×240 and 480×320 failed
      their create and 496×320's succeeded; on 12.7.6 all three decoded.
    - **Capabilities are the host's:** the block lists the engines and, per
      codec and direction, a function record (its ID, sub-ID, input format
      `rawb` for a bitstream or `NV12` for frames, and output formats), from
      what the host's video hardware answers (`RgfxVideoCaps` in the device
      info; docs/video/devices.md). A codec the host lacks is not listed, so VideoToolbox falls back
      to software, as on a Mac without it.
    - **The wire:** a video session is an object of the device's
      (`VIDEO_SESSION_CREATE`), with a command queue of the driver's; each
      picture is a command buffer of that queue holding one video encoder,
      whose op (`RGFX_OP_VIDEO_DECODE_H264` or `RGFX_OP_VIDEO_DECODE_H265`,
      the 0x4xxx group) names the bitstream buffer and range, the parameter
      sets where they changed (H.264's SPS and PPS; HEVC's SPS and PPS, the
      host making the VPS from the SPS), and textures over the output
      surface's two planes. The host decodes on its video hardware
      and has the command buffer wait for the decode on the session's shared
      event, so the buffer completes, and AppleGVA's token is answered done,
      once the picture is in the surface. For HEVC the driver writes the
      parameter sets from AppleGVA's parsed form, as for H.264
      (`guest/bundle/src/RgfxVideoH265.cpp`): each short-term reference
      picture set by its pictures, each scaling list and, where the stream's
      random access skips a leading picture, no output for it. AppleGVA
      holds a set the SPS predicts from another by its pictures as well,
      derived, so the driver writes every set by its pictures, a predicted
      one too (measured on the guest with a stream of 25 sets in its SPS, 22
      of them predicted).
    - **An encode takes the same path.** AppleGVA's H.264 encoder sends one
      encode command a frame (function 0x20, sub-ID 0x800), naming the source
      IOSurface, its own SPS and PPS records (laid out as the decoder's
      parsed ones), the picture's NAL header, its rate control (mode 0, a QP
      of AppleGVA's own a frame) and a bitstream buffer of the driver's,
      which it uses as a ring. The driver sends a command buffer of the
      session's queue holding one video encoder, whose op
      (`RGFX_OP_VIDEO_ENCODE_H264`) names textures over the source's two
      planes and a Shared buffer the host writes the access unit and its
      result into, with the session's settings where they changed. When
      AppleGVA asks the command's status and it is done, the driver copies
      the access unit into the ring at AppleGVA's start cursor, wrapping at
      its capacity, then writes the end cursor and the access unit's length
      in bits, which AppleGVA reads to take it out
      (`guest/bundle/src/RgfxVideoDriver.cpp`). The same bits go in the
      length record's word at +0x3c, which AppleGVA's rate control reads:
      with 0 there it keeps one QP a session, and an 8 Mbit/s stream at
      1080p came out at 6.6 Mbit/s; with the bits it moves its QP each
      frame toward the session's average bitrate (**measured**, macOS 26.7.2
      guest, Iris Xe host, 2026-11-16). AppleGVA schedules a frame
      only once it has the last one's status, so one frame is in flight.
    - **Frames in coding order.** Where a session allows frame reordering,
      AppleGVA's H.264 encoder, on a GPU that is in no slot ("The GPU sits in
      a slot", above), and the HEVC plug-in code one B picture
      between two references: each sends the later reference first, then the
      frame shown before it (places `0 2 1 4 3 ...`). Each command carries the
      picture's order count: H.264's in the first slice header it names
      (`kEncodeSlices`, a table of pointers to them, and the header's
      `pic_order_cnt_lsb`, twice the frame's place from its IDR picture's),
      HEVC's whole PicOrderCntVal (`kHevcPoc`). The first frames of a session
      read `0 4 2 8 6 ...` and `0 2 1 4 3 ...` (**measured**, macOS 26.7.2
      guest, screen recording and `VTCompressionSession`, 2026-12-04). Whether a
      stream reorders shows in its SPS at each keyframe: H.264's record's VUI
      (`h264Reorders`: POC type 0, and no `bitstream_restriction_flag` or a
      `max_num_reorder_frames` above 0), and the plug-in's own SPS, which an
      IRAP picture's command names (`hevcReorders`: its highest sub-layer's
      `sps_max_num_reorder_pics` above 0; a command that names none leaves the
      stream as it was, and at its first frame as one that may reorder, since
      the host's SPS says the same and a changed one is a second format
      description in the app's stream). Where the stream
      reorders and the host takes frames so
      (`RGFX_VIDEO_ENCODE_CAP_REORDERED`), the driver sends each frame with
      `RGFX_VIDEO_ENCODE_REORDERED` and its place in display order as its
      `frame_index` (`placeOf`): a keyframe after every frame sent, another
      frame its order count's distance after its keyframe's. The host codes
      each frame at its place ([video/devices.md](../video/devices.md), "An
      encode"), so the stream's order counts put the frames back in display
      order. Sent as they came, counted up, the host coded each pair's later
      frame first in display order, and a screen recording made with
      reordering allowed played each pair of frames swapped. A stream that
      codes in display order, and every stream to a host without the flag,
      counts its frames up as before.
    - **Low-latency H.264 as a pair.** With low-latency rate control
      (`EnableLowLatencyRateControl`), AppleGVA's H.264 encoder codes each
      frame as two encode commands where the driver lists them: an analysis
      pass (sub-ID 0x40) and a final pass (0x80). It reads the final pass's
      access unit as that command's schedule returns, and asks no status of
      it (**cited**: pull request 285, measured there on an x86-64 macOS
      26.7.3 guest, 25G342). AppleGVA makes no such session without a
      process function (0x800) beside them, which the driver lists, but not
      from NV12, as it processes no frames
      ([video/devices.md](../video/devices.md), "An encode").
      The driver lists the three on an x86-64 guest of Darwin 21 (macOS 12) or
      later, as macOS 11 makes no such session whatever is listed, keyed by
      the release's major as the kexts key a release, never by a build
      (`interactiveRelease`), where the host's H.264 entry lists NV12,
      constant QP and `RGFX_VIDEO_ENCODE_CAP_INTERACTIVE`. The analysis pass
      sends nothing. The final pass's block is checked at each schedule before
      any of it is taken, its own bitstream buffer first, as
      [video/devices.md](../video/devices.md) ("An encode") lists; a block
      that fails is logged once and left as AppleGVA wrote it. One that passes
      is sent as one encode of the session, with
      `RGFX_VIDEO_ENCODE_INTERACTIVE`, the block's QP and entropy mode, and
      `RGFX_VIDEO_ENCODE_NON_REFERENCE` where its `nal_ref_idc` is 0, and the
      driver writes the access unit's length into the block when the encode is
      done, before the schedule returns (`encodeInteractive`,
      `guest/bundle/src/RgfxVideoDriver.cpp`).
    - **HEVC encode takes the plug-in's Intel route.** AppleGVA's HEVC encoder
      plug-in (`hevc.gva`) drives no AMD driver. On an x86-64 Mac it finds its
      GPU encoder by name: the last service named `IntelAccelerator` whose
      `IOGVACodec` names an Intel generation, with `IOGVAHEVCEncode` and
      `IOVARendererID` on it; VideoToolbox lists that encoder with the
      capabilities its `IOGVAHEVCEncodeCapabilities` carries. With no such
      service, a session requiring hardware failed −12903, one naming our GPU
      too (**measured**, macOS 26.7.2 guest, RX 7900 XTX host). So where the
      caps list an HEVC encoder of Main from NV12 with a constant QP among its
      rate controls, which codes a frame in place of the last
      (`RGFX_VIDEO_ENCODE_CAP_IN_PLACE`, below; `rgfxHevcEncode`), the
      accelerator, once registered, attaches a plain `IOService` named
      `IntelAccelerator` to IOResources (`publishHevcEncoder`,
      `guest/kext/src/RgfxAccelerator.cpp`): `IOGVACodec` "Gen9", our
      `IOVARendererID` and the encoder's level. Where the host encodes Main 10
      from P010 too, `IOGVAHEVCEncode` is "2", with Main and Main 10, rated as
      the H.264 encoder; elsewhere it is "1", with Main alone, rated after
      VideoToolbox's software encoder ("Main alone", below). It carries no
      `IODVDBundleName`, which AppleGVA's own loader looks for, and no Metal
      device or framebuffer hangs off it.
      - **It is no child of the accelerator.** VideoToolbox lists the encoder
        once for each GPU it finds `IOGVAHEVCEncode` on or below: naming no GPU
        for the service named `IntelAccelerator`, and naming the GPU, by its
        registry ID, for one in a slot. The plug-in looks for an Intel GPU only
        in a session that names none; one that names a GPU gets its AMD route,
        which our driver does not serve. VideoToolbox goes through the GPUs in
        the order of a dictionary keyed by registry IDs, which change at each
        boot (**read** in macOS 26.7.2's VideoToolbox and the plug-in). With the
        nub below the accelerator, two boots of fourteen listed the entry that
        names the GPU first, and in those HEVC ran in software and a session
        that required the hardware failed −12903 (**measured**, macOS 26.7.2
        guests, Radeon 780M, 2026-12-24).
      - **Main alone.** On a host that encodes Main and no Main 10, a session
        that requires the hardware encodes on it, at 8 bits, and every other
        one stays in VideoToolbox's software, at the depth it asks for. Rated
        first, the encoder would take the others too, and 10-bit encodes that
        software does would fail or come out at 8 bits.
        `IOGVAHEVCEncode` tells the plug-in the depths, as a number: Apple's
        Intel kexts publish "2" on a GPU of 8 and 10 bits (Kaby Lake and Ice
        Lake) and "1" on one of 8 bits alone (Skylake, whose nub lists Main
        alone; macOS 11.7.11 has its kext, 14.8.9 and 26.7.2 do not). Under 2
        the plug-in asks VideoToolbox for `420v` and `420f` frames alone, and
        refuses a session's Main 10 with −12900 (`kVTPropertyNotSupportedErr`;
        read in the plug-ins of those three releases, which agree).
        VideoToolbox passes over an encoder for a profile its nub does not list
        only where the caller names the profile at the create
        (`RequiredPropertySupport`, a key no public header has); any other
        session is made on the encoder rated highest. **Measured**, macOS 26.7.2
        guests, 2026-12-24: an RX 550, which encodes Main alone, with "1", rated
        350 as the H.264 encoder and rated −1; and a Radeon 780M, with "2":

        | 1280x720 | "1", rated 350 | "1", rated −1 | "2", rated 350 |
        |---|---|---|---|
        | `420v` | hardware | software | hardware |
        | `420v`, hardware required | hardware | hardware | hardware |
        | `x420`, Main 10 set after the create | −12900, then 8 bits | software, 10 bits | hardware, 10 bits |
        | `x420`, no profile set | 8 bits, no error | software, 10 bits | hardware, 10 bits |
        | `x420`, Main 10 named at the create | software, 10 bits | software, 10 bits | hardware, 10 bits |
        | `x420`, hardware required, Main 10 set | −12900, then 8 bits | −12900, then 8 bits | hardware, 10 bits |
        | `AVAssetWriter`, `x420`, Main 10 | fails | 10 bits | 10 bits |
        | `AVAssetWriter`, `x420`, no profile | 8 bits, no error | 10 bits | 10 bits |

        The value has to agree with the profiles: a nub of Main alone with "2"
        takes 10-bit sessions the host cannot encode, and no frame of one comes
        out (**measured**, macOS 26.7.2 guests: an RX 550 host, 2026-12-03; an
        Iris Xe host whose driver refused 10 bits, 2026-12-24, potluck job
        120541). The create, each frame's encode call and
        `VTCompressionSessionCompleteFrames` answer success with no callback
        made; one of −12912 (`kVTVideoEncoderMalfunctionErr`) for each frame
        comes as the app invalidates the session, whichever way the driver
        fails the frame. The driver cannot refuse such a session at its create
        either, which gets the same record for both depths and names NV12.
      - **HLG frames have to name their transfer function.** For a Main 10
        session of HLG, an app's own with `HDRMetadataInsertionMode` Auto or an
        `AVAssetWriter`'s, VideoToolbox measures each frame in the app's
        process before the plug-in gets it, and refuses one that carries no HLG
        nor PQ as `kCVImageBufferTransferFunctionKey`: every callback says
        −12902 (`kVTParameterErr`), an `AVAssetWriter` fails with it, and the
        guest's log has `VTHDRImageStatisticsGenerationSession` "signalled
        err=-12902 at <>:765". Our driver is not asked. The same frames tagged
        HLG are encoded on the hardware at 10 bits, and exports of an HLG clip
        too; the software encoder takes both (**measured**, macOS 26.7.2 guest,
        Radeon 780M host, 2026-12-24).
      - **The driver path is a link to the bundle.** The plug-in loads the
        driver the generation names, `AppleIntelSKLGraphicsVADriver.bundle`,
        from `/Library/GPUBundles` before `/System/Library/Extensions`, and
        macOS ships none in `/Library/GPUBundles`. RgfxGate's install pass
        keeps the driver's executable path there a hard link to the
        bundle's executable at every boot, made again whenever the
        executable is a new file, as each install writes it
        (`guest/rgfxgate/src/rgfx_alias.h`, tested on real files by
        `tests/alias_test.cpp`; x86-64 only). One inode, so the link
        carries the executable's signature and rootless tag, and dyld maps
        one image whichever path a process loads it by.
      - **The commands.** The plug-in calls the bundle's entry points as its
        Intel driver: one encode command a frame (function 0x20, sub-ID
        0x1000) whose parameters name the source IOSurface (`+0x10`), the
        NAL unit type the plug-in chose for the picture (`+0x33c`) and the
        slice QP its rate control chose (`+0x3d8`), beside its own VPS,
        SPS, PPS and slice headers, which are for a driver that codes under
        them. The driver sends `RGFX_OP_VIDEO_ENCODE_H265` at that QP as a
        constant QP, an IRAP type (BLA, IDR, CRA) forcing a keyframe, Main
        from a `420v` or `420f` source and Main 10 of P010 from an `x420` or
        `xf20` one; the host codes under its own parameter sets. Once the command is done,
        the driver writes the access unit at the start of the plug-in's
        bitstream buffer (pool 0), each VCL NAL unit, VPS, SPS and PPS after
        a 4-byte start code and the other NAL units left out, and its length
        as the words at `+0x3a0` (0) and `+0x3a8`; the plug-in makes the
        session's format description from that VPS, SPS and PPS, and each
        sample from the slice segments. A failed frame publishes a length of
        0 and fails the context's next schedule, as H.264's does.
      - **HEVC with alpha: the colour layer's VPS is written as one of two
        layers.** AVAssetWriter's HEVC with alpha
        (`AVVideoCodecTypeHEVCWithAlpha`) codes a stream on two of the
        plug-in's encode contexts, both of the stream's size: the colour
        layer's, fed `420v` surfaces, and the alpha layer's, fed `420f`
        surfaces whose luma is the alpha plane. The plug-in sends each
        frame's alpha layer, then its colour layer, makes the stream of the
        two contexts' access units, the colour one's as layer 0 and the alpha
        one's as layer 1, and takes the stream's VPS from the colour one's
        alone (**measured**, a macOS 26.7.3 guest's plug-in, 2026-12-06). A
        host's encoder writes a VPS of one layer, which declares no
        auxiliary layer, and a decoder shows such a stream with every pixel
        opaque (**measured**, VideoToolbox on an Apple-silicon Mac, macOS
        27.2.1).
        The driver tells the two contexts apart (`RgfxVideoDriver.cpp`). An
        HEVC encode context codes an alpha layer where its last frame's
        source is `420f` and the words at `+0x3cc` and `+0x42c` of that
        frame's command are both 0 (`hevcAlphaLayer`). The plug-in writes 3
        and 0x0101 there in every colour layer's command seen, and in plain
        HEVC's of either range; what the words mean is unknown. A context
        codes a colour layer where it codes no alpha layer and another live
        HEVC encode context, whose last frame's source was of the same size,
        does (`hevcWithAlpha`). Nothing else pairs the two: a plain HEVC
        encode of that size, run while such a stream is coded, is taken for
        its colour layer too, and its VPS is written with an alpha layer its
        stream does not carry ([docs/video/bugs.md](../video/bugs.md),
        B104).
        A context's size and whether it codes an alpha layer are set as each
        of its frames is sent, in the plug-in's schedule of it, and its
        access units are published later, when the plug-in asks for them. So
        the colour layer's first access unit, which carries the VPS, finds
        the alpha layer's context marked, as the plug-in sends the alpha
        layer's first frame before the colour layer's. A colour layer's
        access unit published before its alpha layer's first frame was sent
        would keep the host's VPS of one layer.
        A colour layer's access unit is published with its VPS written again
        (`withAlphaVps`, and `h265::alphaVps` in `RgfxVideoH265.cpp`): two
        layers, the second an auxiliary picture layer of AuxId 1 (alpha)
        that depends on no layer and is the one output layer of a layer set
        of its own, with the SPS's representation format (size, chroma
        format, bit depths, conformance window) and the VPS's own DPB size.
        The SPS, PPS and slice segments stay as the host wrote them. From
        the SPS and the single-layer form of the VPS of a stream Apple's
        encoder wrote, `h265::alphaVps` writes that stream's VPS byte for
        byte (`checkAlphaVps`, `guest/bundle/tests/video_h265_tests.cpp`).
        An access unit with no VPS, a VPS of another form (more than one
        layer or layer set, sub-layers, HRD parameters, an extension) and a
        VPS whose SPS does not parse are published as the host wrote them,
        and so is an access unit whose VPS written again would not fit the
        bitstream buffer. A process logs the first colour layer's access
        unit of each outcome that holds a VPS: its VPS written again, of a
        form not written again, or with no room for the one written again.
        On Linux hosts, a macOS 26.7.2 guest's HEVC-with-alpha clip (the
        sweep tool's `video.hevcalpha`, `guest/bundle/tools/sweep`: 30
        frames of 640x360) read back with its alpha through
        AVAssetImageGenerator and AVAssetReader, at a mean difference of
        0.61 on VA-API (a Radeon 780M) and 0.59 on NVENC (an RTX 3090),
        where the case allows 6 (**measured**, 2026-12-06).
      - **A frame coded again is coded in place.** Where a frame's access unit
        comes out over the session's data rate limit
        (`kVTCompressionPropertyKey_DataRateLimits`), the plug-in codes the same
        frame again at a QP 3 higher, twice at most, and drops the first;
        nothing of the limit reaches the driver. Sent as a new frame, the retry
        was coded on the host after the dropped one and predicted from it: at a
        limit of 1 Mbit a second at 1080p, each session's 5 retries, all of P
        pictures, left gaps in the stream's order counts, and VideoToolbox
        decoded 134 and 149 of 300 frames back, failing the rest −17694
        (**measured**, Main and Main 10, RX 7900 XTX host; H.264's encoder made
        no retry there, and its 300 frames decoded). The command carries no
        frame counter, so the driver takes a command of a P picture whose order
        count (the whole PicOrderCntVal, `+0x4`, not the slice header's least
        significant bits) and source surface are the last frame's as the retry
        (`hevcCodesAgain`), and sends it with `RGFX_VIDEO_ENCODE_IN_PLACE` and
        the last frame's index; the host codes it from the references the last
        one was coded from, with its order count
        ([video/devices.md](../video/devices.md), "An encode"). A keyframe is
        never sent in place: the host codes each as an IDR picture, whose order
        count, 0, a new keyframe from the last one's surface shares, and a
        keyframe coded again is sent as a new IDR picture, which the stream
        decodes as well, the host's rate control counting one picture more. A
        frame after one the host failed is never coded in place. The host's
        sessions for the plug-in have no B pictures (the driver sends none), and
        a host refuses a frame in place in a session of B pictures, failing it.
        The nub stands only where the host codes in place: an NVENC host whose
        driver refuses it gets none (`checked_in_place`). Sent in place, at the
        same limit the plug-in coded 2 to 30 frames of a session again: no gap
        in the order counts, all 300 frames decoded back, and the most bytes in
        a second 1.7% to 3.0% over the limit (**measured**, Main and Main 10, RX
        7900 XTX, RTX 3090, Iris Xe; [video/bugs.md](../video/bugs.md) B100).
      - **What the driver does not take.** The plug-in writes a QP for each
        32×32 CTU before each frame (pool 27, one 32-bit value a CTU, within a
        few steps of the frame's QP); the host codes the frame's QP alone. It
        asks the driver for those blocks' side as a session starts
        (GetContextParameter 2, a 32-bit count of pixels), and the driver
        refuses the question, as it does every context parameter it has no
        value for, whereupon the plug-in takes 32. Answered success with
        nothing written, it took what its stack held: a session that set no bit
        rate planned blocks of under 16 pixels on the CPU, and made 18 frames a
        second at 1080p (**measured**, macOS 26.7.2, Radeon 780M). The frame
        statistics record the plug-in hands the driver (`+0x3b8`) is not
        supplied: it stays as the plug-in zeroes it. Of its values, the
        plug-in's rate control reads one, a measure of the picture's complexity
        per 16×16 block, which neither VA-API nor NVENC reports; with none, it
        chooses each QP from the bits the frames before came to, and lands a
        session's average bit rate within 6% of the one asked on two of the
        three GPUs below. The record's per-CTU statistics steer only the QP
        map, which the host does not take.
      - The route is macOS 26.7.1's plug-in's, booted on 26.7.2. On an Iris Xe
        host, a session requiring hardware was made on `hevc.gva`, and its 10
        frames at 1080p were coded on iHD, with the keyframes where the session
        asked for them.
      - **What a session gets** (**measured**, macOS 26.7.2 guest, 1080p,
        300 frames at 8 Mbit/s, each decoded back by VideoToolbox and
        compared with its source; the host's own encoder, ffmpeg's NVENC at
        P4 or its VA-API encoder as it comes, on the same frames at the
        guest's bit rate):

        | GPU | Main: bit rate, luma | Main 10: bit rate, luma | host's own luma, Main / Main 10 |
        |---|---|---|---|
        | RX 7900 XTX | 105.1%, 45.02 dB | 104.8%, 45.17 dB | 45.19 / 45.63 dB |
        | Iris Xe | 103.5%, 48.04 dB | 98.1%, 48.86 dB | 47.92 / 49.35 dB |
        | RTX 3090 | 100.7%, 44.81 dB | 106.1%, 45.06 dB | 45.76 / 46.60 dB |

        NVENC's own Main 10 encode of the same frames at 8 Mbit/s came to 104.6%
        (the 3090's 106.1% is [video/bugs.md](../video/bugs.md) B97). Main 10
        sessions whose frames came from the session's pool taken once and kept,
        or from the app's own 8-bit buffers, decoded back as the pool's did (30
        frames, as ffmpeg decodes them: 45.09 dB of luma on the XTX, 48.97 on
        the Iris Xe, 45.03 on the 3090). A session of a size the host does not
        encode, 64×64 or 128×96, was made on the guest's software encoder
        (`hevc.vcp`), as before. With frames coded in place, the same sessions'
        streams came out byte for byte the same on the XTX and the 3090, and on
        the Iris Xe but for 205 bytes of one.
      - **A keyframe every frame comes to 4 to 5 times the asked rate, as on a
        real Intel Mac** (**measured**, `MaxKeyFrameInterval` 1, 1080p, 30
        distinct frames from one reused source buffer at 8 Mbit/s). The plug-in
        lowers its QP frame after frame, its slices' QPs falling from 20 to 13,
        so each frame comes out larger than the one before: 411.5% of the asked
        on the Iris Xe, 427.8% on the RTX 3090 and 496.8% on the RX 7900 XTX,
        every frame decoding back. A real Intel Mac's `hevc.gva` (a 2019 MacBook
        Pro, macOS 26.7.1) came to 571.8% in the same test, with the same QPs
        frame for frame. The host's own encoders, given the same frames with a
        keyframe every frame, came to 99.6% to 122.3%.
      - **VideoToolbox replaces a session's pixel buffer pool.** On `hevc.gva`,
        the pool `VTCompressionSessionGetPixelBufferPool` answered before the
        encoder started is replaced when it starts: at the third frame of a Main
        10 session, by another pool of `420v`, on a real Intel Mac (macOS
        26.7.1) as on ours, and at the first frame of a Main session on ours. An
        app that keeps the first pool without retaining it reads freed memory
        from then on; one that takes the pool again for each frame, or retains
        it, does not.
      - **Speed** (**measured**, Iris Xe, the host's whole machine): at 1080p,
        94 to 118 frames a second, where the guest's software encoder made 3.2
        to 3.3; at 8192×4320, 10.3 and 10.8, where software made 0.5 (B98). Per
        8K frame, of 93 to 97 ms, the host's GPU wrote the encoder's input in
        12.4 to 12.7 ms and the app copied into its buffers in 8.5 to 10.9 ms;
        the rest is the host's encode and the guest's round trip. Those 30 8K
        frames at 60 Mbit/s came to 118% of the rate asked and 44.87 dB of luma,
        where software's came to 91% and 48.12 dB (B99).
    - **The HEVC output surface is named in the parameters, not on the
      command.** An H.264 decode arrives as a pipeline whose transfer command
      carries the output surface; an HEVC decode is a bare decode command with
      no output on it and no transfer command. AppleGVA names the output frame
      in its own decoded-picture record instead: the record pointer at the
      parameters' `+0x10`, its current frame at the record's `+0x08`, and in
      that frame a description of its surface: the global IOSurface id, a
      size, the width, the height, a pitch, 8 bytes, then the pixel format.
      Where the fields start and how wide each is differ by release: fields
      of 4 bytes from the frame's `+0x70` on macOS 11.7.10 and 11.7.11, from
      `+0x78` on 12.7.6 and from `+0x80` on 13.7.8; fields of 8 bytes from
      `+0x80` on 14.8.9 and from `+0x88` on 15.8.2 and 26.7.2 (measured on
      the guest with the RTX 5080, and 13.7.8 and 26.7.2 with the 780M; on
      26 the id is that of the IOSurface VideoToolbox hands back for the
      picture, 7 for picture 0 and 27 for picture 1, and an IDR with no
      references resolves there too). So the driver searches for the
      layout rather than listing them: every start from `+0x60` to `+0xa0`
      in steps of 4, with fields of 4 or 8 bytes, where the id names a live
      surface whose width, height and pixel format the description gives.
      The window starts two 8-byte steps below 11's `+0x70`, for the 11
      releases before 11.7.10, which no base boots; in the frames of every
      release measured, no start and width in it but the release's own
      reads the surface's width, height and pixel format.
      The first picture of a session whose frame describes its surface in
      exactly one layout shows the session's layout, which the session keeps;
      a picture whose frame describes no surface, or one in more than one
      layout, or none in its session's layout, is refused before it reaches
      the host (`guest/bundle/src/RgfxVideoDriver.cpp`, `hevcOutputSurface`).
    - **A decode the driver cannot complete is a decode error, never a silent
      success.** AppleGVA reports a decode error only when scheduling the
      command fails: a schedule that answers 5 reaches the client as
      `kVTVideoDecoderMalfunctionErr` (-12911). It takes every query of a
      decode for its completion, reading neither its status nor its error
      word (macOS 26.7.1), and a detail word, a
      failed query call, and the statuses 0 and 3 alike deliver the picture
      as decoded (measured on the guest with the RTX 5080). So a command the
      driver cannot resolve or send (no output surface, refused parameter
      sets, no command buffer) fails its own schedule, and logs one line. The
      schedule of an HEVC picture the driver sent waits for the host's
      verdict on it, out of the lock that orders the sessions' pictures, and
      fails where the host failed it: AppleGVA reports the error from that
      picture on, and no frame of it reaches the client
      (`guest/bundle/src/RgfxVideoStatus.hpp`, `waitsForHost` and
      `scheduleFails`). AppleGVA's H.264 decoder reports no failure, neither
      a failed schedule nor any query answer tried, and a picture whose
      schedule failed is not decoded at all (measured on the guest with the
      RTX 5080, 2026-11-07); its pipelines schedule their commands one at a
      time and keep no decode's result. So an H.264
      schedule waits for no verdict, and an H.264 picture the host fails
      reaches the client as decoded ([D25](../video/bugs.md)). What the
      driver can tell before a picture, the coded size AppleGVA gives each
      context it asks for, it checks at the create: a size outside the
      host's H.264 decode entry fails `CreateContexts` with kUnsupported,
      AppleGVA fails the session's create, and VideoToolbox decodes in
      software (`sizeTaken`, `guest/bundle/src/RgfxVideoStatus.hpp`). An HEVC
      decode is checked there the same way, and one of a 10-bit stream also
      against the sizes the host's driver decodes wrong (`main10SizeTaken`):
      the create's output format is 'x420' for a 10-bit stream and 'NV12' for
      an 8-bit one, whatever format the client asks its frames in (measured,
      macOS 11.7.11 and 26.7.2, 2026-12-25), and VideoToolbox makes a session
      anew for a stream that changes size (measured, macOS 26.7.2). The host
      reports a failure as the
      picture's command buffer failing: an op it cannot carry out faults the
      buffer, and a picture it took but could not land (its planes refused,
      or a decode the hardware failed once it ran) still signals the
      session's event, so the buffer completes, failed with Metal's internal
      error (`crates/reims-vgpu/src/graphics/decode/video.rs`, `Landed`).
    - **Bitstreams:** AppleGVA asks for one bitstream buffer and writes the
      next access unit into it as soon as a picture is scheduled, without
      waiting for the decode that reads it. The driver copies each access
      unit, from its first 3-byte start code and padded with zeros to the
      host's `bitstream_alignment`, into the next of its session's eight
      Shared buffers, which the host's decode reads in place. That copy of
      the compressed data is the only one.
    - **Pictures:** AppleGVA's commands name no references, and AppleGVA
      reuses an output surface whatever the stream still references, so the
      host keeps the decoded picture buffer in images of its own, from the
      stream's slice headers. Where the device decodes only into its DPB
      pictures (`DPB_AND_OUTPUT_COINCIDE`, as the RTX 5080's decoder), each
      picture then takes one GPU copy from its DPB image into the output
      surface's planes, and nothing else copies a frame on the GPU.
      AppleGVA's surfaces lie in place (§14, measured on the guest with the
      RTX 5080). On a GPU of its own memory, the host says
      `RGFX_VIDEO_CAPS_OUTPUT_CACHED` in the video caps, each output
      surface's block is cached as every surface's is (item 14, *Which
      surfaces are cached*; without the flag the driver asks them uncached),
      and the copy writes the surface's device cache, within the GPU's
      memory, on the queue the runtime reserves for the decoders (family 0
      on the RTX 5080), which no runtime work runs on, so the copy waits for
      its decode on the GPU and holds no guest work behind it.
      The guest's GPU work then reads the picture where it landed, and it
      crosses the bus only at a CPU lock, as the cache's download. Measured
      on the RTX 5080: a 4K picture lands in 100 us of the GPU, where the
      copy into the pages took 3.5 ms across a link idled down by a load
      of decodes alone; a CPU lock downloads it in 1 to 5 ms. Where the GPU
      shares the CPU's memory, the copy writes the surface's pages, on the
      decode queue.
17. **An arm64 guest's hardware video is VideoToolbox's paravirtual path,
    over the arm64e kext.** AppleGVA's vendor-driver route is x86-64's
    (item 16). An arm64 guest's VideoToolbox has the path Apple's VMs use
    instead: where VideoToolboxParavirtualizationSupport finds a service of
    class `AppleVideoToolboxParavirtualizationDriver` and opens it, the
    guest's VideoToolbox counts itself as running in a guest, asks the host
    for its decoders and encoders, and registers each one the host lists as
    `paravirtualized:<ID>`, hardware-accelerated; its own
    `ParavirtualizedVideoDecoder` and `ParavirtualizedVideoEncoder` then run
    each session as messages to the host (macOS 27.0.1
    on arm64). Apple's VMs carry those
    messages over a virtio device of their own; ours carry them over the
    device's rings, and `reims_vgpu_video::paravirt` reads and writes them
    on the host.
    - **The guest's side is the arm64e kext's.** The x86-64 kext carries
      the same service, for AV1, which AppleGVA lacks: the host lists an
      x86-64 guest its AV1 decoder alone, where it has one (`vt_lists` in
      `graphics.rs`), and the kext publishes the service on macOS 14 alone
      (`rgfxVtServesRelease`). Everything else of an x86-64 guest's hardware
      video stays item 16's: macOS 14's VideoToolbox keeps AppleGVA's
      decoders and encoders beside the paravirtual one, where macOS 26's
      drops AppleGVA's H.264 in each program that opens the service
      ([devices.md](../video/devices.md), "VideoToolbox's paravirtual path on
      x86-64 guests"). Where the guest took
      `RGFX_FEATURE_VT_MESSAGES` and the caps list a decoder, display 0's
      framebuffer publishes a service of that class (`RgfxVtService.hpp`),
      whose user client answers
      the framework's five selectors as Apple's kext of that class does
      (`AppleVideoToolboxParavirtualization.kext` 15.0.0, in
      macOS 27.2.1's arm64e VMs): 0 sizes the message buffer
      (at most 10 MiB) and answers its capacity and the user addresses of
      the buffer and of the host-message queue, an IOSharedDataQueue the
      kext maps into the process; 1 and 2 register and deregister a 16-byte
      session UUID for the client; 3 sends the buffer's first `length`
      bytes, lending the host the IOSurfaces of up to five IDs, and answers
      the host's status for it, as its output and as its return (a surface
      the client's task cannot see answers `kVTParameterErr`, posting
      nothing); 4 moves the host messages kept while the queue was full
      into it. The notification port is type
      0. Apple's kext of that class binds only to Apple's VM device
      (106b:1a03), which no VM of ours has, so it never loads beside ours.
    - **The wire:** `VT_MESSAGE` on ring 0 carries one message: its length, the
      guest RAM runs of the client's message buffer that hold it, and each
      IOSurface it lends as a record (`RgfxVtSurface`: the kext's name for the
      lend, the surface's ID, pixel format, size and planes) and the runs of its
      pages. A command on ring 0 is at most 16 KiB, about 1,000 runs: a surface
      whose pages make more (a large frame's, its pages scattered: a 4K frame of
      10-bit samples is about 1,500 pages of 16 KiB) sends the runs of its run
      table instead (`RGFX_VT_SURFACE_RUN_TABLE`), wired memory of the kext's
      that lists its runs in order, which the host reads as it takes the message
      and the kext frees as it lets go of the lend (measured: a 4K Main 10
      stream's hardware decode on arm64 macOS 15.6.1 under TCG on a 780M host
      failed every frame -12902 while the kext refused such lends, and matched
      the software decode with a run table of 1,520 runs, 2026-11-16). It waits
      for no command buffer and no buffer waits for it. The host reads the
      message from guest RAM, hands it to its session layer, and answers
      `VT_STATUS` with the status VideoToolbox's host side would return. A
      message from the host (a reply, a request, an emitted frame; 16 KiB at
      most, the framework's dequeue buffer) goes into the VideoToolbox ring, a 2
      MiB ring of the device's at region offset 0x20000, and a 24-byte `VT_RING`
      on the control completion ring carries the ring's count through it; the
      kext takes the ring's messages through that count as it takes the event,
      so each keeps its place among the control ring's events. Where the guest
      did not take `VT_RING`, or the ring has no room for the message, it comes
      as a `VT_MESSAGE` event on the control completion ring, its bytes inline.
      The kext gives it to every client that registered its UUID, and a `Bye!`
      to every client with each UUID written in, as Apple's kext does.
    - **The host's messages keep off the control completion ring.** An encode's
      frame at 1080p and 8 Mbit/s is two or more messages of 16 KiB, and two of
      them do not fit that ring's 32 KiB at once: while the messages went there,
      an encode filled it about once a frame (`control-ring-full` and
      `control-ring-post-waited` about 590 times in a boot's encode bench, arm64
      26.6.2 under TCG), and a full ring holds back the display's `VBLANK`s and
      the presents' answers. The VideoToolbox ring holds 127 such messages, and
      the session waits for the guest only at a frame's last, so a frame of up
      to about 2 MiB goes in at once. The ring is the device's memory, in the
      room between the control completion ring's span and the guest's
      allocations, which the kexts map with the control rings: the kext wires
      nothing of the guest's RAM for it, and there is nothing to free at the
      service's stop or the kext's unload. A message that finds it full goes
      onto the control completion ring (`vt-ring-full`, once a spell). A
      deregistration of a UUID the client registered sends the host `-uui` for
      it, and so does a client's close for each UUID it holds, as Apple's kext
      does. The host closes the session of a `-uui`, a `-dec`, `-enc` or `-mep`,
      each session at an `-all`, and the one a create of its UUID replaces
      (`paravirt::Host`): its requests waiting for the guest end at once, it
      sends nothing more but the `rels` of what it was lent, and its thread
      carries out no message past the one in hand. The device's release ends
      each session as the device's reset does.
    - **A lent surface is the host's until its `rels`.** The kext holds
      each surface it lends, retained and its memory wired, from the send
      until the host's `rels` names its lend (a `VT_MESSAGE` event of the
      box alone: its size, `rels`, then each lend, big-endian), whatever
      becomes of the client; the service's stop lets go of every lend. It
      holds 64 at most, and refuses a message that lends past them, so a
      lend the host never gives back costs the guest's video a place until
      the guest's reboot. The host lets go of a message's surfaces at once
      where no session takes the message, of a decoder's output once it has
      emitted the frame written into its pages, and of all a session the
      guest closed was lent once its message in hand is done, its encoder
      gone first. The kext finds a `rels`' lends by their names alone, with
      no client or UUID asked, so one that comes after the client is gone
      gives them back, on every kext since the service lent its first. At
      the device's reset the host ends every session as `-all` does, but
      with no `rels`, as the kext that starts next numbers its lends from
      the start again, and the reset returns only once each one's message
      in hand has ended (`paravirt::Host::end_sessions`), that of one the
      guest closed just before among them, so nothing of a session writes
      the rebooted guest's memory; one that has not ended within the
      reset's bound ends the process, as GPU work that outlives it does.
    - **The answers are the host's arms'.** `decs` lists one decoder for each
      codec the caps decode, `dcap` its profiles and level from the caps' entry;
      a codec the host lacks is not listed, so VideoToolbox decodes it in
      software as on a Mac without it. AV1 is listed with no entry in the caps,
      which carry what an x86-64 guest's AppleGVA reads, and AppleGVA decodes no
      AV1: where the arm's own query lists AV1's Main profile, `decs` lists
      `av01`, `dcap` profile 0 at level 19 (6.3, the top level an M3's own AV1
      decoder lists), and a stream of another profile is refused at its
      session's start, as no output format holds its frames whole
      ([devices.md](../video/devices.md), "AV1 on arm64 guests"). A create of a
      listed decoder starts a decoder session (`reims_vgpu_video::paravirt`'s
      `decoder`), whose pictures the host's video arm decodes and lands in the
      surface the guest lent for each (`crates/reims-vgpu/src/graphics/vt.rs`;
      on VA-API, written there by the driver's video processing where it takes
      the surface's layout, on NVDEC by the GPU into the surface's pages
      registered with CUDA, else copied by the CPU). A decoder session also
      starts a tile session (`dsts`), as CMPhoto's `VTTileDecompressionSession`
      asks of a HEIC image's grid, where the arm lands a part of a picture (on
      VA-API and on NVDEC: the picture's crop narrowed to the tile's region,
      written as a whole picture is): each tile (`dtil`) lands in the surface it
      lends, emitted (`TDem`) before its reply. An arm that lands no parts
      answers `kVTUnimplementedErr`, and VideoToolbox decodes the image in
      software. So does a tile session on a stream whose pictures the host
      decodes none of, and a decoder session's `dsta` on one is refused with
      `kVTVideoDecoderUnsupportedDataFormatErr`: the arms decode 4:2:0 pictures,
      of 8 bits, or 10 in HEVC, in the profiles and tools the codec's
      `check_supported` takes, at the coded sizes the arm's own query of its
      decoder lists (NVDEC's caps of the codec at the stream's chroma format and
      depth; the VA driver's decoder of the stream's profile, from its surfaces'
      least size up to the least of its config's and its surfaces' largest;
      [devices.md](../video/devices.md), "A stream outside the host decoder's
      sizes"), and NVDEC and VA-API also HEVC's range extensions, 4:2:0, 4:2:2
      and 4:4:4 at 8, 10 and 12 bits, where the arm's own query lists a decoder
      of the stream: NVDEC's caps for its chroma format, depth and size, or the
      VA driver's decoder of the stream's range extensions profile with the
      render targets and surfaces it needs at that size (iHD's). Each picture
      lands in the format the guest's own software decoder gives the stream,
      which `TDsr` names (`PixelFormat::of`: '420v', 'x420' and 'tv20' at 8, 10
      and 12 bits of 4:2:0, '422v', 'x422' and 'tv22' of 4:2:2, '444v', 'x444'
      and 'tv44' of 4:4:4, and their full-range forms): NVDEC's 4:2:0 and 4:2:2
      (NV16, P216) and VA-API's P012 by a copy, as Main 10's; NVDEC's three
      4:4:4 planes interleaved by the runtime device's GPU at 8 bits where CUDA
      imports the device's exportable buffers, else by the CPU; VA-API's XYUV
      split by the runtime device's GPU where the display's import check passed
      XYUV, else by the CPU, and its other packed surfaces (YUY2, Y210, Y212,
      Y410, Y412) split by the CPU, each picture the CPU converts counted
      (`video-pictures-cpu-converted`; `graphics::nvidia`'s,
      `graphics::gather`'s, `graphics::vaapi`'s and `graphics::vaapi::xyuv`'s
      module docs, and [devices.md](../video/devices.md), "HEVC's range
      extensions on arm64 guests"). A stream the codec refuses (monochrome, a
      HEIC image's alpha item, a depth past 12 bits, screen content coding), or
      one the arm declines (a stream of a coded size outside its decoder's, as
      HEVC under NVDEC's 144x144; a range extensions stream on a VA driver
      without its decoder, radeonsi's, or on an NVIDIA GPU whose caps lack it,
      as the RTX 3090's lack HEVC 4:2:2: the arm's `guest_declines`), is then
      refused at the session's start, not at each tile or frame, and every tile
      a session takes lands in the format its `TDsr` names. The refusal's
      warning names the stream and why: the codec's refusal or the arm's
      decline, its codec, its profile (HEVC's `general_profile_idc`, H.264's
      `profile_idc`, AV1's `seq_profile`), its `chroma_format_idc`, its luma and
      chroma bit depths and its coded size, written for the first stream of each
      codec, profile, chroma format and depths in a boot, and counted for the
      rest. On arm64 macOS 26.6.2 under TCG on a 780M host (2026-11-21), sips's
      decodes of a 356x356 4:4:4 thumbnail and of a 512x512 picture's monochrome
      alpha item each start a tile session that is refused so; VideoToolbox
      decodes them in software, within 2/255 of the M3's own decode of each
      file, where a tile session that took them left sips no picture. Measured
      on an M3 Max on macOS 27.0.1: CMPhoto decodes Mac Blue, 6016x6016, as 36
      tiles of 1024x1024, each whole into a 1024x1024 `420f` buffer of its own,
      asynchronous, and Apple's hardware decoder answers each synchronously.
      `encs` lists one encoder for each codec the arm encodes the guest's frames
      of (on VA-API and on NVENC, each codec it encodes a profile of), by the ID
      of Apple's hardware encoder of the codec
      (`com.apple.videotoolbox.videoencoder.ave.avc`, `.ave.hevc`): the guest's
      VideoToolbox registers each entry as `paravirtualized:<ID>`, and its own
      two paravirtual encoders, the hardware encoders its apps get, open the one
      of Apple's ID and fail (`kVTInvalidSessionErr`) where the host lists none.
      A create of a listed encoder, by that ID or by none, starts an encoder
      session (`paravirt`'s `encoder`): the arm encodes each source frame from
      the surface the guest lent for it, copied by the GPU from a buffer over
      its pages into an input surface of the encoder's (on NVENC, into memory
      CUDA imported, which NVENC registers as input; else read through the
      host's view of the pages), and the session emits the samples, asking the
      guest for the stream's format description first (`Efds`), then lets go of
      the surface. `meps` lists no processor; a create of an encoder not listed
      is answered with a refusal in its reply's `,err`, as for a codec the host
      lacks. A host with no arm offers no caps and the kext publishes no
      service: the guest's VideoToolbox is then not a guest's.
    - **VP9 is this route's alone.** Its caps entry is codec 3
      (`RGFX_VIDEO_CODEC_VP9`), with `RGFX_VIDEO_VP9_PROFILE_0` (4:2:0 at 8
      bits) and `RGFX_VIDEO_VP9_PROFILE_2` (4:2:0 at 10) as the arm decodes
      them, and its level as `vpcC` numbers it, ten times VP9's: 62, level 6.2,
      the top one, as the arms answer no level. Apple numbers its own levels so:
      the M3's AV1 decoder answers `VTMaxDecodeLevel` 63 for level 6.3, and
      lists no capabilities of VP9's, whose decoder is supplemental (read from
      AppleAVD's registry on the M3, macOS 27.0.1). The x86-64 kexts read no
      entry past HEVC's, so an older guest skips it and a newer one on an older
      host finds none, and the device makes no session of codec 3. `decs` lists
      VP9's decoder as `reims-vgpu-video.videodecoder.vp9`, `dcap` its two
      profiles as 0 and 2; `encs` lists no VP9 encoder. A session's samples come
      one container sample a `dfrm`, a superframe whole, hidden altref frames
      inside it (measured: libvpx's streams on arm64 macOS 26.6.2 under TCG on
      an RX 7900 XTX host, 2026-11-27), and `dsta` carries the stream's `vpcC`.
      The host splits each superframe by its index and decodes every frame,
      after checking each size against the bytes it holds
      (`reims_vgpu_video::codec::vp9`). `dsta` refuses with
      `kVTVideoDecoderUnsupportedDataFormatErr` a stream the arm declines (a
      profile, chroma format, depth or size its driver lacks) and one of 4:4:0
      or VP9's RGB colour space, and arm64 macOS then has no VP9 decoder for it
      (devices.md, "Which hardware"). The guest's VideoToolbox, on macOS 14.6.1
      as on 26.6.2, lists the decoder once a process registers VP9, and hands it
      every VP9 stream, though `dcap` names profiles 0 and 2 alone (measured
      under TCG, 2026-11-27). So a host whose driver decodes profiles 1 and 3,
      or 12 bits, takes them with no change to the wire (devices.md, "VP9's
      profiles 1 and 3 on arm64 guests").
    - **The host offers `VT_MESSAGES` where its arm lands decodes in the guest's
      surfaces**: on VA-API and on NVDEC, each where it decodes H.264 or HEVC.
      The arm64e kext publishes the service on macOS 14 and later
      (`rgfxVtServesRelease`), every arm64 release it loads on: macOS 14's and
      15's VideoToolbox run the host's sessions as 26's does (measured: arm64
      macOS 14.6.1 and 15.6.1 guests under TCG on a 780M host decoded and
      encoded H.264 and HEVC to the checks 26.6.2 passes, 2026-11-16).
    - **A lend locks the surface first.** Before it lends a surface, the
      kext takes a read-write CPU lock of it and lets it go, as a process
      would: what the GPU wrote of it is in its pages, its seed moves, and
      a device cache of it is filled from its pages at its next use, after
      the host's picture is there. Nothing uses the surface on the GPU while
      VideoToolbox holds it lent.
    - **An encoder's source stays where the GPU wrote it.** Where the host
      offers `VT_SOURCE_CACHES` (feature bit 81), as it does where it lists an
      encoder, the kext takes no lock of a surface an `efrm` lends whose device
      cache holds the GPU's last writes of it. It waits for those writes as the
      lock would, and names the cache's block after the message's surfaces. The
      host copies the frame within the GPU's memory, out of the images of its
      planes, into a buffer laid out as the surface, which its encoder reads as
      it reads the pages (`graphics/vt_stage.rs`). The lock took a frame three
      times across the bus of a GPU with memory of its own: out into the
      pages, back for the encoder, and back again into the cache, whose
      generation the lock moved, at the surface's next use. A cache the host
      can't read the frame in, such as one none of whose images holds a plane
      whole, is answered `RGFX_VT_STATUS_PAGES_FIRST` with nothing of the
      message carried out: the kext then locks the surface and sends the
      message again, naming none.

## Stage 2 wire protocol

Stage 2 builds the device, the transport and an unaccelerated display. The
transport is final: stage 3 adds rings per command queue and commands, in the
same formats. All values are little-endian.

**PCI.** Class 0x0380 (display controller, other), vendor:device ID
`1234:5247`.
Apple's paravirt kext matches only `106b:eeee`. In the guest's registry the
kext states the class an x86 Mac's GPU states, 0x030000, as the PCI device's
`class-code`, which software that lists the Mac's GPUs reads
(`guest/kext/src/RgfxPciClass.hpp`); configuration space keeps 0x0380.

**BAR0: registers**, 4 KiB of MMIO, 32-bit accesses. The MSI-X table and PBA
sit in BAR0 from 0x800.

| offset | name | access | meaning |
|---|---|---|---|
| 0x000 | `MAGIC` | RO | 0x58464752 ("RGFX") |
| 0x004 | `VERSION` | RO | the wire's version, `RGFX_VERSION` (below) |
| 0x008 | `FEATURES_LO` | RO | feature bits 0-31 the host offers ("Negotiated features", below); the device info's `features_lo` holds its low byte for the processes |
| 0x00c | `FEATURES_HI` | RO | feature bits 32-63 |
| 0x010 | `STATUS` | RW | writing 0 resets the device; the guest writes 1 (driver ready) once it has read the rings' headers |
| 0x014 | `REGION_SIZE_LO` | RO | BAR2's size, low 32 bits |
| 0x018 | `REGION_SIZE_HI` | RO | BAR2's size, high 32 bits |
| 0x020 | `DOORBELL` | WO | writing a ring's id wakes its consumer (an `ioeventfd`); under `DOORBELL_ASKS` bit 0 set asks for the answer at the doorbell |
| 0x024 | `DRIVER_FEATURES_LO` | RW | feature bits 0-31 the guest's driver takes; reads back the ones the host took ("Negotiated features", below) |
| 0x028 | `DRIVER_FEATURES_HI` | RW | feature bits 32-63, likewise |
| 0x02c | | | given no meaning: it reads 0 and a write is ignored |
| 0x030 | `DEFERRED_BUDGET_LO` | RO | under `SURFACE_DEFERRED`, the bytes of the host GPU's memory deferred blocks' device caches may hold, low 32 bits: a quarter of the device-local heap's budget, the same for the device's life; 0 without the feature |
| 0x034 | `DEFERRED_BUDGET_HI` | RO | its high 32 bits |
| 0x038 | `HOST_TIME_LO` | RO | under `HOST_TIME`, the host's monotonic clock at the read in ns, low 32 bits, at the rate the guest's clock runs ("Refresh times"): the clock `VBLANK`s are stamped on; nothing is latched, so the guest reads `HI`, `LO`, `HI` and takes the second `HI` where `LO` is below 2^31, else the first; 0 where the guest did not take the feature |
| 0x03c | `HOST_TIME_HI` | RO | its high 32 bits |
| 0x040 | `DOORBELL_PAGE_BIND` | WO | under `DOORBELL_PAGES`, binds doorbell page `value & 0xff` of BAR4 to context `value >> 8`, or unbinds it for context 0 ("BAR4: the doorbell pages", below); a reset unbinds every page; reads 0 |
| 0x054 | `GUEST_BUNDLE` | WO | what the accelerator found of its Metal bundle as WindowServer opened the display, once a boot ("The guest's bundle, told to the host", below); reads 0, and a host that does not know it ignores the write |
| 0x058 | `FEATURES_EXT` | RO | feature bits 64-95 the host offers ("Negotiated features", below); a write is ignored |
| 0x05c | `DRIVER_FEATURES_EXT` | RW | the bits 64-95 the guest's driver took of those `FEATURES_EXT` offers that are taken ("Negotiated features", below); a write while `STATUS` is 1 is ignored, a reset clears it, and a read answers the bits taken |
| 0x060 | `GUEST_CLOCK` | WO | whether the kext set the guest's clock at the last `RESUMED`: 1 where it did, 2 where it found no way to; and 3, once a start, from an arm64 kext that sets it at each one ("The resume", below); reads 0, and a host that does not know it ignores the write |

**BAR0 as memory.** A host whose hypervisor maps no device of its process's
into the guest, as VMware's, has no BAR0 whose accesses it could take. There
the guest's `IOPCIDevice` is published by the host's own kext, with the
property `RgfxRegisterMailbox`, and its BAR0 is a page of the guest's RAM:
the kext's two drivers make each register access a request in that page,
which the host carries out and answers (`guest/kext/src/RgfxRegisterMailbox.hpp`
has the page's layout and protocol). No such host is in this repository, and
QEMU's device has no such property: the drivers ask for it once as they start,
and then reach the registers themselves (`rgfxDeviceRead32`,
`guest/kext/src/RgfxDeviceBars.hpp`).

**The wire's version.** `VERSION` reads `RGFX_VERSION`
(`crates/reims-vgpu-graphics/src/wire.rs`), the version of the wire the host
speaks. The kext's framebuffer and accelerator, and the option ROM, each
accept only the version they were built with. They read it right after
`MAGIC`, before anything else of the device, and on any other version they
leave the device and say why, naming both versions: the kext in the kernel
log, the ROM on the firmware's console where it has one.

The bundle maps the region and speaks the messages too, so it must be of the
kext's version, and it says which it is: its package carries an empty
`Contents/Resources/wire-version-N`, N the `RGFX_VERSION` it was built with,
under its signature. The kext registers its accelerator only for a bundle
carrying the marker of its own version ("Registration waits for the bundle",
below); for any other it says so in the kernel log and stays unregistered,
so WindowServer composites in software, as with no bundle. The bundle does
not check the version itself: a bundle that declined to make a device under
a registered accelerator would leave WindowServer aborting, as with no
bundle at all.

Leaving the device means writing nothing to its registers or its region.
The framebuffer's start resets the device (`STATUS` 0) only once every check
that needs no command has passed, and resets it again on the way out only if
it did so. With the kext refused, or failed after its reset, the OS drives
the display through the firmware's framebuffer, which the host shows through
the scanout the firmware set up: a reset keeps the scanout (Reset, below).

Every change a guest built before it would misread moves `RGFX_VERSION` on by
one, in the same commit:
- a register's offset, width or meaning: the size table below pins each
  register of BAR0 to its offset too, one `RGFX_WIRE_REGISTER` row a register,
  which the same tests check;
- an offset or a size in the region: the control rings, the device info, the
  scanout's room, the blocks' room, the cursor;
- a message's or an op's number, layout or meaning, a ring's format, or a
  status the guest acts on;
- a record's size: `crates/reims-vgpu-graphics/include/reims_graphics_wire_sizes.h`
  pins every record of the header to its size at the version, and the wire
  crate's tests (`tests/wire_sizes.rs`) and the guest's
  (`guest/kext/tests/wire_sizes_test.cpp`, for x86-64 and arm64e) fail where
  one differs, or where the table's version is not `RGFX_VERSION`. A record
  that must carry more under the same version takes a record of its own after
  it, under a feature the guest takes, as `MANAGED_BUFFER_CREATE`'s
  `RgfxManagedBufferZero` does.

A change that no guest built before it can misread leaves it: a new feature
bit (`FEATURES_LO`, `FEATURES_HI`), or a new message or op that older guests
never send. A version number is never used twice. The host speaks one version,
and a host and a guest of that version from different builds meet through the
features they negotiate (below).

The size table begins at version 3 (2026-12-02): three records had changed size
under version 2, one of them misread by WindowServer's bundle at every boot.

So an updated host meets an older guest as a guest of another version. Kexts
of an older version leave the device: macOS drives the display through the
firmware's framebuffer, at the mode the option ROM set, and WindowServer
composites in software. Kexts of the host's version over an older bundle on
disk register no accelerator for it; RgfxGate replaces the bundle on that
boot, before the accelerator registers ("RgfxGate's install pass comes
first", below), so the boot comes up accelerated, and where its pass fails
WindowServer composites in software, whether or not the old bundle is of the
same wire version. The guest never runs a bundle of another build.

**The guest's bundle, told to the host.** Each of those ends shows on the
host, once a boot, so the host can tell its user why the desktop runs without
Metal:
- Kexts of another version leave the device at `VERSION`. Every kext since
  the version check (2026-11-01) reads `MAGIC` and `VERSION` first, and on a
  version of another build reads `VERSION` once more for its log line and
  writes nothing; a kext of the host's version reads `REGION_SIZE_HI` right
  after (`guest/kext/tests/start_order_test.cpp` holds that order in
  `ReimsGraphics::start` and `RgfxAccelerator::start`). The option ROM reads
  `VERSION` before it resets the device. So a read of `VERSION` while the
  device is started (`STATUS` 1, which the option ROM or Ambrosia's module
  left), with no other register read or written in the 60 s after it, is a
  driver that left the device at its version check; the host says so once a
  reset (`Host::guest_driver_left`).
- `GUEST_BUNDLE` (0x054, WO) is the accelerator's word on its bundle, written
  once a boot as WindowServer's first connection settles the registration
  (`RgfxAccelerator::settleBundle`): in bits 0 to 7 what it found,
  `RGFX_GUEST_BUNDLE_OURS` (registered), `_OTHER_VERSION`, `_ABSENT`,
  `_GATE_BUSY` (RgfxGate's pass had not ended) or `_NOT_ADMITTED` (a bundle of
  the kext's wire version that RgfxGate's pass did not leave as its own); in
  bits 8 to 15 the version another bundle's marker names (`wire-version-1` to
  `-15`), 0 where none; in bits 16 to 23 RgfxGate's pass, an `RGFX_GATE_*`,
  from the number RgfxGate publishes on IOResources as `RgfxGateInstallResult`
  once its pass has ended (`RGFX_GATE_UNTOLD` where it published
  `RgfxGateInstallDone` and no result, as an RgfxGate built before it does);
  in bits 24 to 31 the `errno` of RgfxGate's failed write or rename, 0 for
  none. The host says so once a boot where the bundle is not ours, but in the
  installer and Recovery, where RgfxGate installs nothing
  (`RGFX_GATE_SKIPPED`); and where a later boot of the same run finds its own
  again (`Host::guest_bundle`; the lines are [api.md](../api.md), "The guest
  drivers' lines").

`GUEST_BUNDLE` leaves the version where it is. No register of an earlier
version sat at 0x054, a guest acts on nothing of it, and every host so far
ignores a write at an offset it does not know (`Device::mmio_write`'s last
arm): a guest built after it writes it to a host built before it for nothing,
and a guest built before it never writes it, so a host built after it then
says nothing of the bundle. The size table names it at version 3.

`FEATURES_EXT` (0x058, RO) leaves the version where it is too. No register of
an earlier version sat at 0x058, and every host so far reads 0 at an offset it
does not know (`Device::mmio_read`), so a guest built after it reads no offer
from a host built before it, and a guest built before it never reads it and
sends none of the messages its bits name. QEMU's `reims-graphics-pci` passes
every read below the MSI-X table (`RVG_GRAPHICS_MSIX_OFFSET`, 0x800) to the
library, 0x058 among them. The size table names it at version 3.

`DRIVER_FEATURES_EXT` (0x05c, RW) leaves it there too, for the same reasons: no
register sat at 0x05c, a host before it reads 0 there and ignores a write, and
a guest before it never writes it and takes nothing of bits 64-95. Its event,
`SURFACE_HOLD_LOWERED`, goes only to a guest that took `SURFACE_HOLD`. The
size table names both at version 3.

**Negotiated features.** A change lands as a feature bit, and moves `VERSION`
only where no negotiation can carry it.
- The host offers its bits in `FEATURES_LO` and `FEATURES_HI`. Bits 0-2
  (`SURFACE_PAGES`, `SURFACE_CACHE`, `CB_SUBMITTED`) need no answer: the host
  acts on them as it offers them.
- From bit 3, the host acts on a bit only where the guest's driver took it.
  The framebuffer kext writes `DRIVER_FEATURES_LO` and `_HI` after `STATUS` 0
  and before `STATUS` 1, in `ReimsGraphics::start`, with the bits it and its
  bundle carry out, masked by the offer (`RgfxFeatures.hpp`). It reads back the
  bits the host took: those written that the host offers and knows. It logs
  the three words, and sets them on its service as `RgfxFeaturesOffered`,
  `RgfxFeaturesWanted` and `RgfxFeaturesTaken`, which `ioreg` reads at any
  time after the kernel's message buffer has let go of the line.
- The host ignores a write while `STATUS` is 1, and a reset (the guest's
  `STATUS` 0 or the host's) clears the set. A guest that never writes it (the
  option ROM, a kext built before the registers) gets the wire as it was, and
  a host built before them reads them as 0, so its guest takes nothing.
- Bits 64-95 are `FEATURES_EXT`'s. Each but those `DRIVER_FEATURES_EXT`
  (0x05c) takes is used with no take: a guest that sees one may send the
  messages it names, and the host carries out nothing else for a guest that
  does, so a guest that never reads the register, or a host before it that
  reads 0 there, keeps the wire as it was. A taken one is written into
  `DRIVER_FEATURES_EXT` with `DRIVER_FEATURES_LO` and `_HI`, before `STATUS`
  1, and read back; the kext logs and sets on its service
  `RgfxFeaturesExtOffered` and `RgfxFeaturesExtTaken`. A host before the
  register reads 0 there and ignores the write, so its guest takes nothing.
  The words at bits 0 to 63 are full; of `FEATURES_EXT`'s 32 bits, 15 to 31 are
  free. Bit 65, its bit 1, is retired and never reused: hosts built before the
  hold word left the block's header offered the hold there, with the word at
  the header's byte 8, and kexts built before it take it. No host offers it now
  and a write of it takes nothing, so an older kext on this host, or this kext
  on an older host, takes no hold. The others, 64 and 66 to 74, end the list
  below.
- **The surface hold.** A host whose GPU shares the CPU's memory may make an
  image in place over guest pages it imports by their pointer (metal2vulkan's
  runtime does, over a host-memory import on a device of one memory) by
  copying the bytes under the image out and back around the image's first
  layout move, so a CPU write of those bytes between the two copies is lost.
  The host offers `SURFACE_HOLD` there, where the GPU's driver takes a page of
  the guest's RAM or of the device's region by its address, which the host asks
  as it makes the device: RADV takes neither, as both are shared mappings of
  files, so every import on a Radeon is a dma-buf, over which a make copies
  nothing. The host makes such an image over a cached surface's pages only for a
  guest that took it; the x86-64 and arm64e kexts take it. Where taken:
  - A cached surface's block (`RGFX_SURFACE_PAGES_CACHED`) holds a 32-bit hold
    word in its own part, which no process maps: every block in place keeps a
    page past the span its holders map and before its runs, its hold page
    (`RGFX_SURFACE_HOLD_ROOM`, 4 KiB), and the word is its first `u32`, at
    region offset `runs_offset - RGFX_SURFACE_HOLD_ROOM`, where the host finds
    it (`hold_word_at`). The kext maps the page with the header and stores 0
    into the word as it caches the block. So only the kext and the host write
    it: no process holding the surface can raise it and hold another's locks. A
    cached block whose word would lie in its first `RGFX_SURFACE_HOLD_ROOM`
    bytes, where its header lies, has none: counted (`rt-shape-hold-no-word`),
    and its makes that copy are declined `no-lock-hold`; our kexts lay out none.
    The page costs the region 4 KiB a block in place on x86-64 and 0 or 16 KiB
    on arm64, where blocks are whole 16 KiB pages. Around the span, the host
    raises the word (`RGFX_SURFACE_HOLD_RAISED`), and after a full fence reads
    the surface's CPU generation at byte 16 and its refill record at byte 24:
    where the generation moved since the host decided on the make, or the
    record is that generation's and not settled, or a newer one's, the host
    lowers the word and makes nothing in place, the shape taking the host's own
    image until a later begin moves it. The record tells of a lock that passed
    the word before it was raised and is held still, writing the pages, though
    the generation reads settled: one held as the kext cached the block, which
    moved no generation, and one of two held at once, the other's unlock seen
    by a use's `RGFX_SURFACE_USE_REFILL`. The host reads the record as it
    decides on such a make too, before it imports the pages for it. It holds the
    word the same way while it makes that import, a span of its own, as an
    import by pointer may write bytes of the pages back as it found them (on a
    Windows host the first byte of each page, measured). Once the
    bytes are back it stores 0, and where a lock waited, posts
    `SURFACE_HOLD_LOWERED` (0x413, the block's offset) on ring 0's completion
    ring, whose vector wakes the lock. A read-write CPU lock (the device cache's
    op 2) stores the new generation, and after a full fence reads the word:
    while it is raised, it sets `RGFX_SURFACE_HOLD_WAITED` beside it and sleeps,
    until the device's next vector or 1 ms (`RgfxSurfaceHold.hpp`). So either
    the host reads the lock's generation, or the lock goes on once the bytes are
    back. A read-only lock waits for nothing. A lock's wait also ends, the word
    still raised, where the device stops or resets (its stop wakes every
    sleeping lock, which finds it answering no more) or the lock's thread is
    aborted (`rgfxHoldSleep`). The host lowers the word on every exit of a make
    whose span it opened: rt's `after`, or, where the make fails or unwinds past
    it, the fence's own drop (`HoldFence`). So a lock waits as long as the
    host's span lasts, with no bound of its own: a lock that went on with the
    word raised would lose its writes to the span's copy back, and no process
    can hold the word up, as only the kext and the host write it. A lock's wait
    is not bounded by the host. The longest span seen over a guest's walk on a
    Linux host's Iris Xe was 57.9 ms (**measured**; its cause not yet split),
    which is what one walk showed, not a limit. The host also keeps its own
    writers of the pages out of the span: a make refuses (`busy`) where a
    command buffer that uses the cache is begun and not finished or committed
    and not ended, a copy into the pages or a fill out of them is in flight, the
    pages lack a write the cache holds (one that ended since the make was
    decided, which a download inside the span would copy into them), or the
    block was named again over other pages since the make was decided. A begin
    that uses the block and a `SURFACE_PAGES` that names its pages again wait
    for the span's end (100 ms and 10 s at most), and the answer of the block's
    `BLOCK_RELEASE` comes only after it, however long it takes, with no thread
    waiting: at the answer of either of the last two the guest takes the pages
    back.
  - A `TEXTURE_FROM_BUFFER` or `LINEAR_TEXTURE_FROM_BUFFER` over a buffer a
    `BUFFER_OVER_PAGES` made (the host's refusal of it among them) is answered
    by a `COMPLETE` once carried out: `OK` where the texture was made, and
    `REFUSED` where it was not (the platform refused it, or the message was
    malformed or faulted), for which the bundle's create answers nil, as
    Metal answers a texture it does not make, and posts the id's
    `OBJECT_DESTROY`. The bundle posts such a create through the kext's Submit
    with `kRgfxSubmitAnswered`, which waits for the answer and hands its
    `COMPLETE` back unread, so the creating thread writes the buffer only after
    the make. Every such create is answered,
    whether or not its pages' import goes by their pointer, the kind of import
    a make copies out and back: the host answers a pages block before it
    imports its pages (`IMPORT_ADDRESSES_LATER`), and on Linux the import alone
    finds which kind it is. The kext posts such a create as an ask of its
    context, which the context's close waits for, so the create goes onto the
    ring before the context's `CONTEXT_CLOSE`: the host answers it from the
    context's objects, and past the close would find no buffer to answer it
    by, the creating thread then waiting until its process ends.
    A texture over any other buffer whose bytes the CPU writes, a Managed one
    over pages and a Shared or Managed one over the region among them, is not
    answered, though its make may copy the bytes the same: the bundle posts it
    as any and asks for the texture behind it (`PAGES_BUFFER_ADDRESS`), which
    the host answers once it carried the create out, `REFUSED` where it made
    nothing. A Managed texture, which the host may lay over its CPU copy, is
    asked its place (`MANAGED_TEXTURE_PLACE`) before the first `replaceRegion:`
    writes the copy. So the thread that writes the bytes waits for the make
    first, on any host that answers creates over pages. A texture buffer's make
    copies nothing, and nothing is asked of it.
  The hold leaves a write to the pages inside the span by a guest thread
  holding no read-write lock, or by another thread during an answered create,
  and a write by anything but the guest's CPUs (another device's DMA): such
  a write is lost there, where a Mac keeps it. A guest that does not take the
  hold gets no image made so over a cached surface's pages (refused
  `no-lock-hold`: up front where every import of the pages is by pointer, as
  on a Mac host; on Linux once a make over the block's import would copy) and
  no answered create.
- A feature with a mode per queue rides `QUEUE_CREATE`'s tail,
  `RgfxQueueCreateFlags` (`flags`, `RGFX_QUEUE_*`, and
  `max_command_buffer_count`) after its 56 bytes. The kext sends the tail only
  with a flag set. A flag whose feature the guest did not take, or that the
  host does not carry out, refuses the create (`INVALID_ARGUMENT`), and so does
  `RGFX_QUEUE_COUNT` (flag 4, `QUEUE_COUNT`) with a count of 0.
- New ops and messages are decoded wherever the host offers their bit, as
  `RGFX_OP_SUBMITTED` is.
- The accelerator answers its processes' `Features` call (selector 3) with
  three words: the device's, which they work by (bits 0-2 as offered, and from
  bit 3 the bits taken), the kext's own, and the kext's selector map (below,
  "The accelerator's user client"). `QueueCreate` (0x103) takes a seventh
  input, the flags the process wants, and answers a second output, the flags
  granted: those whose feature the device's word holds. A kext whose map is
  not the bundle's, one of the map before it (whose `Features` was 0x10f)
  among them, and a sandbox that refuses the call, leave the process with no
  Metal device, logged: the bundle works by no guess at the words.
- **Each bit's rule is told once**, in its constant's doc in `wire.rs`
  (`RGFX_FEATURE_*`, and `RGFX_FEATURE_EXT_*` for bits 64 up): the messages,
  flags and ops it carries, what it means nothing without, which hosts offer
  it, and what a guest that did not take it gets. A message's fields and
  answers are its command's and struct's docs there, and an op's are in
  `ops.rs`. The list below gives each bit's name, and only what those docs do
  not say: which section here describes it, what the kext and the bundle do
  with it, and what was measured. The kext takes every bit but those said
  otherwise.
- Bits 3, 5 and 7 are `QUIET_SCHEDULED`, `QUEUE_BARRIER` and
  `PAGES_BUFFERS`. Bits 4, 6 and 8 had names that no host offered, and none
  of the three is given again.
  - `QUIET_SCHEDULED` (`ring.rs`'s module doc): both kexts grant its queue
    flag. The bundle asks it for each queue where the word also holds
    `SCHEDULED_ASK`, writes `RGFX_OP_SCHEDULED_WANTED` before a buffer's ask
    for its submission where the buffer has a scheduled handler or waiter at
    its commit (a present's handler among them), posts `SCHEDULED_ASK` for
    every thread that waits for a quiet buffer's scheduling, and reads a
    committed buffer's status as Scheduled where its record is on the ring not
    yet taken (`RgfxCommandQueue`'s `quiet`).
  - `QUEUE_BARRIER`: in a pass skipped whole the op is dropped with the pass.
    The bundle writes the op at each call, a parallel pass's own after its
    begin and a sub-encoder's in its segment. A snapshot whose guest took a
    feature the loading device does not offer, as one built before it, is
    refused at the load, the device as it was.
  - `PAGES_BUFFERS`: a process's no-copy buffers lie over its own pages, wired
    by the kext in a pages block (selector 4, "The accelerator's user client").
- Bit 9, `IMPORT_ADDRESSES_LATER`: "Import addresses", below.
- Bit 10 is reserved for a pipeline's warm-up.
- Bit 11, `SURFACE_ORDER`: "Surface order", below.
- Bit 12, `INDIRECT_COMMAND_BUFFERS`, and bit 17, `ICB_SLOTS`.
- Bit 13, `UNSHARED_QUEUES`: "WindowServer's queues are flagged", below. Its
  queue flag is `1 << 3`; `1 << 2` is reserved.
- Bits 14 and 15 are reserved: a version 3 host once offered them.
- Bit 16, `SUBMIT_ROOM`: the waiting producer looks again one interrupt after
  the host's take, not at a sleep's end. A display's state whose poster may
  not sleep (an arm64 swap's `PRESENT_SURFACE`, posted in the display class's
  gate, and each `MOVE_CURSOR`) waits so without a thread: the kext keeps the
  newest one of each display that found ring 0 full, and its work loop posts it
  at the record (`RgfxKeptPosts.hpp`). So waits a mode's `SET_DISPLAY_RATE` the
  host never answered, which the kext sends again.
- Bit 18, `COMMIT_ORDER`: "Commit order", below.
- Bit 19, `SURFACE_DEFERRED`: Decided 14, *Deferred pages*.
- Bit 20, `HOST_TIME`: "Refresh times", below. The kext measures the two
  clocks' offset rather than infer it from the `VBLANK`s' delivery.
- Bits 21 and 22, `MANAGED_TEXTURE_SLABS` and `MANAGED_BUFFER_SLABS`: "Managed
  storage", below.
- Bit 23, `SMALL_ID_CHUNKS`: "Texture resource ids", below.
- Bit 24, `DISPLAY_COLOR`: "The display's colour", below.
- Bit 25, `MESH_PIPELINES`: no mesh pipeline supports indirect command buffers.
  The bundle ends the process at one that asks, as the x86 Macs' Metal does
  (dgpu-oracle.md, Q22), so no indirect command carries a mesh draw.
- Bit 26, `SHARED_EVENT_NAMES`: "Shared events across processes", below.
- Bit 27, `OPENCL_MODE`: Metal links the kernel behind three buffers of its own
  (the global offsets and dimension count at 0, then 1 and 2) with its
  arguments at their indices plus three. The bundle makes a kernel's function
  of OpenCL mode (`newFunctionWithPluginData:bitcodeType:2`) only where the
  kext carries the bit. The device always has it: the runtime links the kernel
  as Metal does, whose compute pipeline descriptors answer
  `setOpenCLModeEnabled:` (an M3 Max on macOS 27, an AMD 5300M and an Intel 630
  on macOS 26.7.1).
- Bit 28, `PRIVATE_RENDER_STATE`: the bundle reads the record's properties by
  key from every render pipeline descriptor where the kext took the bit. The
  renderer does alpha test, two-sided colour and the point sprite origin in its
  shaders, not in this state. The Vulkan platform always takes the state,
  filling metal2vulkan's `PrivateRenderState`.

  The guest's renderer sets the same properties on our device. This was measured
  over gl_cases' 48 cases in arm64 macOS 27.0.1 (the M3 Max under HVF) and in
  x86-64 macOS 26.7.2 (an Iris Xe). Each case ran in a process of its own, with
  every setter the renderer sends a render pipeline descriptor, its colour
  attachments and our render encoder traced. At each create, the descriptor's
  properties that differ from a new descriptor's were logged.
  - On both architectures, every pipeline gets `openGLModeEnabled` 1,
    `sampleMask` `0xffffffff`, `sampleCoverage` 1, `sampleCoverageInvert` 0,
    `logicOperationEnabled` 0 with `logicOperation` 2, and
    `depthStencilWriteDisabled` (1 where the pipeline writes no depth or
    stencil).
  - GL's XOR gives `logicOperationEnabled` 1 and `logicOperation` 10. GL's
    sample coverage of 0.5 and sample mask of 3 give `sampleCoverage` 0.5 and
    `sampleMask` 3.
  - The renderer also sets `twoSideEnabled`, `pointCoordLowerLeft`,
    `pointSizeOutputVS` and `needsCustomBorderColorSamplers`, always to 0,
    including in the two-sided colour and lower-left point sprite cases. The
    record does not carry these four. metal2vulkan measured that they change
    nothing Metal draws, at any value it tried.
  - The renderer never sets `alphaTestEnabled`, `alphaTestFunction`,
    `clipDistanceEnableMask`, either depth-compare clamp mask,
    `pointSmoothEnabled`, `vertexAmplificationMode` or
    `explicitVisibilityGroupID`. It never calls `setAlphaTestReferenceValue:`
    or `setPointSize:` on the encoder.
  - So every property the renderer sets to something other than Metal's
    default is in the record.

  On a host whose Vulkan device lacks `logicOp`, metal2vulkan refuses a pipeline of any logic operation other than copy or
  no-op. The renderer then asks for the same pipeline for its software vertex
  and fragment fallbacks, each create answers nil, and the draw is lost
  (gl_cases' logicop case in arm64 27.0.1 on the M3 Max, over MoltenVK, which
  the runtime no longer takes). x86 guests draw the
  case right on the 780M (RADV), the 3090 (NVIDIA) and the Iris Xe (ANV),
  whose devices have `logicOp`.
- Bits 29 and 30 were for asking which surfaces need a device cache: Decided
  14, "Device caches on a GPU that shares the CPU's memory". No host offers
  them, and neither number is given again.
- Bit 31, `UNCHANGING_PAGES`: "Unchanging pages", under "No-copy buffers". The
  kext carries it to the bundle, which names such blocks to the kext
  (`PagesBlock`'s third input: `kRgfxPagesUnchanging`, `kRgfxPagesCopyOnWrite`,
  and the why from bit 8, where the kext sets `UnchangingPages`, and
  `kRgfxPagesSoleHolder` where it sets `SoleHolderPages`).
- Bit 32, `SURFACE_DEFERRED_CARRY`: Decided 14, *Deferred pages*. The bundle
  lists the resident pages after the layout of its 0x109 call where the kext
  asks for them, and the kext proves them under its read of the surface.
- Bit 33, `SCHEDULED_ASK`: "Scheduled", below. The bundle posts it from
  `waitUntilScheduled` on the rings it writes itself, so the kext takes the bit
  with nothing of its own to do.
- Bit 34, `PAGES_16K`: a Mac host can map guest RAM for its GPU only in whole
  pages of its own, 16 KiB. The arm64 kext writes `DRIVER_FEATURES_HI` with
  `PAGES_16K` first, reads the offer again, and then writes both halves as
  before; until the take, `DEFERRED_BUDGET_LO` and `_HI` read 0 as the features
  over guest RAM do, and a write that lets the bit go lets them go. An x86-64
  kext never takes it, so on a Mac an x86-64 guest's surfaces are copied into
  the region. The device info's `features_lo` and `linear_row_alignment` stay
  as a host that maps no guest RAM writes them, as the info is written before
  any guest takes the bit.
- Bit 35, `DISPLAY_SCALE`: "The display's density", below. The scale is in
  120ths of a pixel a point (120 at 1x, 240 at 2x, 252 at KDE's 2.1; 0 while no
  window has drawn the display), and a change of it alone is a change of the
  display's mode, told with `DISPLAY_CHANGED`.
- Bit 36, `TEXTURE_DID_MODIFY_DATA`: a tiled texture (the platform's tiled
  form, bit 71 below) is a copy of the buffer's bytes, taken at its first use,
  as the x86 Macs' (dgpu-oracle.md, Q11): a CPU write of the bytes with no call
  reaches none of it, and a GPU write into it stays in it, so the bundle's
  `getBytes:` of level 0, which reads the buffer, does not show it. The bundle
  makes one over a Shared buffer, and over a Managed one where its device
  answers `hasUnifiedMemory`, as the Intel 630 does, and the platform makes it
  over those buffers alone. The runtime's tiled form makes the levels past the
  first at each take: a filterable format's by its blits' linear filter, an
  integer format's each the bottom-right texel of the 2x2 above it and
  `RGB9E5Float`'s zero, where the two x86 Macs make those their own ways
  (counted under rt's `Buffer::TILED_LEVELS_NOTE`). A block-compressed, depth
  or stencil format is nil at any level count, as Metal's validation ends the
  make (counted, `rt-tiled-refused-compressed`, `rt-tiled-refused-depth` and
  `rt-tiled-refused-stencil`). A format whose levels the runtime's blits do not
  make on the host's GPU, or a shape it makes none over a buffer of, is the
  platform's own take of level 0 alone, taken at its first use and again after
  the message, its later levels not made, where both x86 Macs make every level,
  counted (`rt-tiled-levels-gap`). Its `getBytes:` of a level past the first is
  a blit from the platform's level (`rt-tiled-level-reads` bounds how often), as
  the 630's reads its copy. The host carries the message out as a range message
  ("Range messages", below).
- Bit 37, `DISPLAY_POWER`: "The display's sleep", below. The x86-64 kext takes
  it.
- Bit 38, `RATE_MAPS`: the platform compiles each map, so its answers and its
  parameter data are the platform's, and it writes a copy of the data where the
  buffer's contents lie before it answers. A host offers it where the device
  info's `largest_rasterization_rate_map_layer_count` is one or more
  (`device_info::makes_rate_maps`); a bundle on a host that did not offer it
  makes no map and supports no layer count. rt makes no rate map and answers 0,
  so a host on rt does not offer it.
- Bit 39, `FUNCTION_POINTERS`: a message naming a state still being compiled
  waits for it. A set is carried out before any command buffer the process
  posts after it, so a dispatch encoded before a set and committed after it
  calls the entry set. An argument buffer holds a table by its
  `gpuResourceID`, which the kernel reads with or without `useResource:`.
  Render stages carry no function pointers. A bundle on a host that did not
  offer it makes no handle or table, and answers NO to
  `supportsFunctionPointers`.
- Bit 40, `DYNAMIC_LIBRARIES`: Metal reads the file each install name names
  when it creates the pipeline, for a library made from a file alone. The
  bundle reads them in the guest's process, each name the kernel's library, its
  linked functions' libraries and these dynamic libraries name, and refuses the
  pipeline as the AMD Radeon Pro 5300M does where one loads nothing or a
  library made of bytes or source names one, so the host links only what the
  guest sent and reads no file of its own. Render stages carry no dynamic
  libraries. A bundle on a host that did not offer it makes no dynamic library,
  and refuses a pipeline whose kernel's libraries name an install name.
- Bit 41, `PIPELINE_KEYS`: the kext keeps keyed answers for every process's
  equal creates ("Known pipeline creates"). The device holds a library under
  its content key where it checked the key against the library's bytes: one
  bound by `LIBRARY_LOOKUP`, or made of bytes sent with their key and kept in
  the library cache.
- Bit 42, `ICB_SLOTS_IN_PAGES`: a guest's kernel maps the region's blocks
  uncached on an AMD host under xnu's PAT (write-back once the kext sets the
  PAT's entry 2: "The BAR is one host memory region"). The host reads the slots
  in the guest's RAM for a block of one run, and in the block's view for one of
  more. The bundle takes a chunked pages block of the kext's for each buffer's
  slots, its table's bytes rounded up to whole 64 KiB chunks, and a block of
  the region where the kext gives none or the host did not offer the bit; the
  block goes back after the buffer's destroy.
- Bit 43, `DOORBELL_ASKS`: "The answer at the doorbell" and "Routed doorbells".
  A host offers it where it routes doorbells: on Linux, where its host gives
  the library's `route_doorbell` (QEMU's KVM ioeventfds); a Mac host (QEMU
  under HVF or TCG) does not offer it
  (`doorbell_asks_is_offered_only_where_the_host_routes_doorbells_on_linux`).
  The bundle sets the bit where the device's word holds it; where it does not,
  every doorbell write may be answered, as before the bit.
- Bit 44, `GUEST_TIMES`, a diagnostic that means nothing without `HOST_TIME`:
  "Guest times", below.
- Bit 45, `READ_ONLY_PAGES`: the kext wires such a block for reading alone
  (`kIODirectionOut`), and one on a host without the bit refuses read-only
  memory, which the bundle then copies ("No-copy buffers"). The platform's drop
  of a GPU's writes is accuracy-ledger.md's `read-only-pages-written`.
- Bit 46, `DOORBELL_PAGES`: "BAR4: the doorbell pages". QEMU's
  `reims-graphics-pci` maps BAR4 and hands the device its writes through the C
  API's `rvg_graphics_device_doorbell_write`. Every host offers it. Without the
  take, every doorbell is on `DOORBELL` as before the bit: the device ignores
  `DOORBELL_PAGE_BIND` and drops every write to BAR4
  (`without_doorbell_pages_the_doorbells_are_the_register_s`).
- Bit 47 is reserved: a version 3 host once offered it.
- Bit 48, `MULTI_DISPLAY`: "Multiple displays", below.
- Bit 49, `POINTER_OVER`: "The pointer across displays", below. Both kexts take
  it, the arm64e kext with `MULTI_DISPLAY` alone (where the firmware placed a
  node for display 1 too); the firmware drivers do not.
- Bit 50, `DISPLAY_BOUNDS`: "A drag across displays", below. Taken as bit 49
  is.
- Bit 51, `POINTER_MOTION`: "A pointer for games", below. It is offered on a
  device of one display as of several. Both kexts take it; the firmware drivers
  do not.
- Bit 52, `VT_MESSAGES`: item 17 of "Decided". The device refuses a
  `VT_MESSAGE` of a guest that did not take it as one it could not read
  (`RGFX_VT_STATUS_MALFORMED`). For one it cannot read from a guest that took
  it, it first sends a `rels` of the nonzero lends the message's struct names,
  so the kext, which holds each lend of a message it posted until a `rels`
  names it, gets them back. The host offers it where it lists the guest a
  decoder: to an arm64 guest where its video arm lands VideoToolbox's decodes in
  the guest's surfaces, to an x86-64 guest only where it decodes AV1 too
  (`vt_lists`). Both kexts take it where it is offered, and publish the service
  only then, the x86-64 kext on macOS 14 alone; the firmware drivers do not take
  it.
- Bit 53, `UPLOADS_WRITTEN`: the buffer waits at the gate for no range message
  on ring 0. A record of an object that is no Managed buffer, or of bytes past
  one, is dropped (logged once), as a range message the host refuses is, and
  the buffer runs, the same whether or not it was answered at its doorbell.
- Bit 54, `VT_RING`: item 17 of "Decided". The ring's records are as the
  `VT_MESSAGE` event's, with pads to the ring's end, and the guest stores the
  count it took to the ring's `consumer`. A ring found broken is treated as one
  with no room: its message goes as an event, after the `VT_RING`s of the
  messages before it.
- Bit 55, `CURSOR_COLOR`: "The cursor's colour", below.
- Bits 56 to 63 are each told in a section below: `BUFFER_ESCAPED` ("A buffer's
  escaped identity"), `POOL` and `POOL_ADDRESSES` ("The Shared pool"),
  `SURFACE_REFILL` (Decided 14, "The device cache"), `PRIVATE_BLOCKS` ("Private
  blocks"), `IMPORT_ADDRESSES` ("Import addresses"), `SURFACE_CACHE_EVERY`
  ("Every surface cached") and `MANAGED_AT_COPY` ("Managed buffers at their
  copies").
- Bit 64, `SHARED_TEXTURE_NAMES`: "Shared textures across processes", below.
  The accelerator reads the register at each `Features` call and each export
  and import, sets its own feature bit 1 << 21 `SharedTextures` only where the
  bit is offered, and refuses both calls where it is not; the bundle makes no
  shared texture without the kext's bit.
- Bit 66, `SURFACE_HOLD`: "The surface hold", above.
- Bit 67, `DISPLAY_RATE`, and bit 68, `DISPLAY_CONNECT`: "Display" and
  "Displays plugged in and out", below.
- Bit 69, `STOP_REQUEST`: "The stop request", below.
- Bit 70, `QUEUE_COUNT`: "Command buffers in flight", below.
- Bit 71, `TEXTURE_CREATOR`: each record is read by the message's size: a
  message of its struct alone carries none, one past it by less than the record
  is malformed, as is a creator or cause the host does not know, or a public or
  surface texture of more than one level. The record's creator picks the
  platform's form: a texture the tiled creator made, of one level too, is the
  platform's tiled form (bit 36, above); a public or surface one is its public
  form, which reads the bytes as they lie; one with no record is tiled where it
  has more than one level, which the tiled creator alone makes, and public
  otherwise. The storage mode, the flag and a cause change nothing of how
  their message is carried out. The kext passes it to the bundle as its feature
  bit 1 << 25 `TextureCreator`.
- Bit 72, `RESUMED`: "The resume", below.
- Bit 73 is reserved: a version 3 host once offered it.
- Bit 74, `MANAGED_PLACE`: "Managed storage", below. The kexts pass it to the
  bundle as their feature bit 1 << 28 `ManagedPlace`.
- Bit 75, `PIPELINE_AWAIT`: "When an asynchronous create's handler is called",
  below.
- Bit 76, `MANAGED_OWN_COPY`: "Managed storage", below. The kexts take it where
  they take `MANAGED_PLACE`, whose feature bit tells the bundle of both.
- Bit 77, `COMMAND_BUFFER_PIECES`: "A command buffer in pieces", below. The
  kexts pass it to the bundle as their feature bit 1 << 30
  `CommandBufferPieces`.
- Bit 78, `RENDER_BARRIER_RESOURCES`: the kexts pass it to the bundle as their
  feature bit 1 << 31 `BarrierResources`. Without it the bundle sends a render
  encoder's `memoryBarrierWithResources:` as a barrier of the resources' kinds,
  with the render targets named for any texture. The host refuses a draw behind
  a barrier over what its own pass renders where it reads that through an image
  the pass's end copies into the planes, so by kinds alone it would refuse one
  whose barrier is over another texture.
- Bit 79, `PAGES_NO_MEMORY`: "The host's memory for its copies", below. The
  kexts use it with no word to the bundle.
- Bit 80, `MESSAGE_IN_BLOCK`: "Messages in blocks", below. The kexts pass it to
  the bundle as their feature bit 1 << 36 `MessageInBlock`.
- Bit 81, `VT_SOURCE_CACHES`: item 17 of "Decided". The kexts use it with no
  word to the bundle.
- Bit 82, `BATTERY`: "The host's battery", below.

**BAR2: the region.** A 64-bit prefetchable BAR over host memory (1 GiB),
mapped write-back by the guest. The device places the control rings at fixed
offsets; the guest places everything else. Its pages are committed on the host
as they are first touched, and the host imports for the GPU only what it reads:
the scanout's pages, and each block a `*_OVER_HOST_MEMORY` names.

1 GiB is the largest size an x86-64 macOS guest takes (measured on macOS 26,
q35, OVMF):
- macOS's PCI configurator lays the bus out again at boot. It places every
  64-bit prefetchable BAR below 4 GiB, never in the host bridge's 64-bit window,
  and it misreads a 4 GiB BAR as an I/O BAR.
- Below 4 GiB the window ends at 0xE000_0000, so a 2 GiB BAR cannot fit.
- A 1 GiB BAR needs the window to start at or below 0x4000_0000. q35 keeps
  2 GiB of the guest's RAM below 4 GiB when the guest has more than that, and
  then the BAR gets no address: the kext finds no BAR2 and IONDRVFramebuffer
  keeps the display.

So the host starts QEMU with `-machine q35,...,max-ram-below-4g=1G` wherever
the device is present. QEMU then keeps 1 GiB of RAM below 4 GiB and puts the
rest above, which leaves the guest's memory size unchanged, and the BAR lands
at 0x4000_0000. The device stays on `pcie.0`: a root port does not help.

| offset | size | what |
|---|---|---|
| 0x00000 | 64 KiB | control submission ring, id 0 (the kexts to host) |
| 0x10000 | 64 KiB | control completion ring (host to kext), MSI-X vector 0; the device info at 0x18100 |
| 0x20000 | 2 MiB + 256 | the VideoToolbox ring (host to the arm64e kext, `VT_RING`), never armed |
| 0x400000 | 128 MiB | the framebuffer's scanout (`RGFX_SCANOUT_SPAN`) |
| 0x8400000 | to the cursor | the accelerator kext's blocks: every process's queue rings, command buffers' bodies and libraries' staging chunks, surfaces' blocks, and Shared buffers and heaps where the device offers no Shared pool |
| end − 256 KiB | 256 KiB | the framebuffer's cursor image |

The control ring is the kexts' alone: the framebuffer's display commands, and
the object lifecycle the accelerator posts for the Metal processes, under the
framebuffer's ring lock. Every other ring is one command queue's own ring pair,
in a block the accelerator kext handed to the queue's process, so each ring
keeps a single producer and a single consumer however many processes run
Metal.

**BAR4: the doorbell pages.** A 32-bit, non-prefetchable memory BAR of 4 MiB:
256 pages of 16 KiB, the largest page a guest maps (an arm64 guest's), so a
process's mapping of one page reaches no other. QEMU's `reims-graphics-pci`
always has it. Every read answers 0, and
a page holds no register: a process that writes its page can wake its own
queues and nothing else, never reset or reconfigure the device.

- **Binding.** The kext binds a free page to a context as the context opens,
  with a write to `DOORBELL_PAGE_BIND` (the page in bits 0 to 7, the context
  from bit 8, so a context of 2^24 or more gets none), which the device takes
  before the write returns, and then maps the page into the context's
  process, uncached (`guest/kext/src/RgfxDoorbellPages.hpp`). The context's
  close unmaps it, then unbinds it (context 0), then gives it back. Pages are
  taken round-robin, so a page given back is the last the next contexts take.
  A busy desktop held 74 contexts ("Contexts", below); a context past the 256,
  or whose page the kext could not map, has none, and its process rings
  through the kext's `Doorbell` call, as before the pages.
- **A page's write.** A 32-bit write at a bound page's first byte of a ring's
  id, with `RGFX_DOORBELL_ASKS` as `DOORBELL` takes it, is that context's own
  `DOORBELL`: it wakes the ring where it is one of the context's command
  queues' rings, and an asking write is answered at the doorbell as there.
  Every other write is dropped and counted, logged once per kind: at an
  unbound page or another offset of a page (`unbound`), or of ring 0 or a
  ring of another context's queue (`foreign`). A ring of no queue is ignored,
  as at `DOORBELL`
  (`a_doorbell_page_wakes_only_the_rings_of_the_context_it_is_bound_to`). A
  reset unbinds every page (`a_reset_unbinds_every_doorbell_page`).
- **Routes.** Where the guest took `DOORBELL_PAGES`, a queue whose context has
  a page is routed on the page's doorbell, not `DOORBELL` (the C API's
  `route_doorbell`, which names the page): QEMU registers its ioeventfd at the
  page's first byte, matching the ring's id ("Routed doorbells", below). A
  queue whose context has none is routed on `DOORBELL` as before
  (`a_queue_is_routed_on_its_context_s_doorbell_page`). The kext's own publish
  of a queue's ring ("A commit behind held messages is one call") rings at the
  context's page too, so its write meets the route. A page bound to another
  context drops every route on it of its old context's queues, so the host
  wakes no ring at a page but its context's
  (`a_page_bound_again_drops_the_routes_of_its_old_context`); the kext unbinds
  a page only once its process's mapping is gone, and its context's queues are
  closed with it.
- **Security.** The host trusts nothing a process writes but the ring's id:
  the context is the page's, bound by the kext. A process maps only its own
  page, and wakes, and asks the answer of, only its own context's queues, as
  through the kext's `Doorbell` call, which writes any ring's id the process
  names (ring 0's and other processes' included) and so allows more. The one
  reach past a context: a process that makes an alias of its page's mapping
  (`mach_vm_remap`) keeps it past its context's close, as the kext cannot
  take an alias down, and its writes there reach the page's next context.
  Their bound is what a page's write does: a wake of a ring of that
  context's queues, which takes only what the context's process published
  on it, and an asking write's answer, which goes into that context's own
  completion ring. Never more than the `Doorbell` call allows any process
  today. A storm of writes at a page costs the writing process a VM exit
  each, as a storm of `Doorbell` calls does.

**Contexts.** Each process that opens the accelerator's user client gets a
context from the kext: a number `c` below 2^24, in turn from 1 and round again
(its object ids are `c << 40` and up; `guest/kext/src/RgfxContextNumbers.hpp`),
given to another process only once its `CONTEXT_CLOSE` is answered OK and its
user client freed, so nothing of the old context reaches the device after the
new one's first message (a close never answered keeps it for good; every number
held refuses the open as no free units do), and a range of GPU addresses, held
until its close, from
which its bundle picks every buffer's, heap's and texture's address
(`guest/kext/src/RgfxContextSlots.hpp`). The guest's addresses are
`[2^46, 2^47)` (`RGFX_CONTEXT_VA_BASE` to `RGFX_CONTEXT_VA_END`), which the
host's own ranges do not reach on a GPU, in 1024 units of 64 GiB
(`RGFX_CONTEXT_VA_UNIT`); a context holds an aligned run of units: one, unless
the device's `maxBufferLength` is more than 32 GiB, and then the least power of
two that holds twice it (at most 32), so a buffer of `maxBufferLength` always
fits. The kext reads `maxBufferLength` from the device info at the first open.
A CPU device is a known limit: its device addresses are the host process's own,
and lavapipe puts buffers of the host's inside the range
(`reims_vgpu_vulkan::rt_platform::buffer`, "A pinned address").
`OpenContext` answers the range's span sixth (kext feature `ContextSpan`); a
bundle that asks for five values picks through `RGFX_CONTEXT_VA_SPAN`, 2 TiB,
and gets an aligned run of 32 units. Runs go round-robin, so a run given back is
the last one the next contexts take, and the last 32 units free go to
WindowServer alone, as the blocks' and queues' reserves do. The host knows none
of this: it pins each address as given. A unit is sized from a desktop with 42
apps and 7 WebGL and WebGPU pages (measured on the RTX 5080 host): 74 processes
held a context, and the furthest one's picks went into its range was 1.5 GiB.
Past the last run, `OpenContext` answers `kIOReturnNoResources`, and the bundle
answers no device in that process (`initWithAcceleratorPort:` answers nil),
which every Metal client handles; a device whose every create answers nil stops
the frameworks that make their first objects at its open. The kext hands out its
region blocks (first fit, page granular). The process hands each create and
destroy of its
objects (ids in its range) to the kext by a user-client call; the kext posts it
on the control ring and, for a pipeline create, hands the reflection back once
the host answers it. A queue's `QUEUE_CREATE` goes the same way, its rings
checked to lie in the process's blocks, and is answered once the host has the
rings. At the process's close or death the kext destroys its queues, then
closes its context (`CONTEXT_CLOSE`: the host takes its objects out of its
tables, and its pages blocks' views once each of its `SURFACE_PAGES` still being
carried out has made its own, as a thread killed in its wait for one leaves the
block with no release; it lets go of them on a worker of its own,
`reims-vgpu.graphics-closes-<n>`, and answers once it has and the context's
command buffers have finished),
then, on that answer only, frees its chunks of resource ids, its blocks and its
slot of GPU addresses. A command
buffer is decoded once the host has carried out every control-ring message of
its context's published before its queue's thread took it, and has taken every
message before those.

**A buffer's wait on ring 0.** A buffer names only its own context's objects and
spans in blocks its context holds, so on ring 0 it waits for its own context's
messages alone: a message about an object, whose id carries the context's bits
(the kext takes no other id from a process), or one the kext posts for a context
(`CONTEXT_CLOSE` to `SURFACE_PAGES`), which names it. What is another process's
reaches a buffer only through a message of the buffer's own context: a surface
through the `BLOCK_SHARE` the kext posts after the surface's `SURFACE_PAGES` was
answered and before the process learns of the block, a texture through
`SHARED_TEXTURE_IMPORT`, an event through `SHARED_EVENT_IMPORT`.

A display command and a `SURFACE_DOWNLOAD` hold up no buffer: none reads what
they make. A present waits for the writers the guest's record of its surface
names, whatever the host has taken: the device tells the host of a queue before
it answers its create, so the present knows a queue created just before. Every
buffer waits for a message of any other type, which the host refuses. How:
`reims_vgpu_graphics`'s `device::backlog`, and `device::gate` for how a waiting
queue is woken.

**Ring 0's lanes.** The control thread takes ring 0 in ring order and carries
out only the display commands itself. It hands the rest, in ring order, to lanes
that run at once, each carrying its messages out one at a time and posting their
answers:
- a context's messages to that context's lane;
- every `PRESENT_SURFACE`, with its `DISPLAY_COLOR`, to its display's presents'
  lane, so a present that waits holds up no other display's;
- every `SURFACE_PAGES` and `SURFACE_DOWNLOAD` to the lane of the block it
  names, whichever process posted it, so a block's pages handed over from
  another process's CPU lock, and the download or release posted right after
  them, keep their order without waiting for the maker's lane.

So one process's slow message (a heap over pages took up to 4.25 s in a boot on
an RTX 5080 host) holds up only that process's later messages and command
buffers.

A message waits for another lane only where it reads what that lane's earlier
messages change, and only for messages published before it: a present for the
textures over its surface; a shared block's release for each other context that
held it, on the block's lane, so its own context goes on; a grant in the
scanout's span for the contexts it takes the span from; a chunk of resource ids
for the close of the context that held them; a buffer over a block's pages, and
the block's release, for the block's lane; a `SURFACE_PAGES` for the release of
a cached block whose runs share a page with its own. A context's first message
waits for no close: the kext gives a closed context's number, addresses, blocks
and ids to no one before the close is answered. A close is answered once its
worker (`reims-vgpu.graphics-closes-<n>`) has let go of the context's objects,
but holds up no message that waits for it that long.

Each wait is for a message published earlier, and every lane with a message has
a thread, so the waits end. What the guest can tell apart from one thread:
answers to different processes come in another order than their messages, which
the kext matches by seqno; and two processes' messages that no answer orders are
carried out in either order, as the processes' own posts race. A process that
waited for an answer finds its message carried out. A reset drops the messages a
lane has not begun, and is told to the host once those begun have returned.

A queue's thread that waits for its context's lane carries out the lane's next
job itself where that is a `BUFFER_AT_OFFSET` or an `OBJECT_DESTROY` of no
queue: the creates and destroys the bundle posts ahead of each commit ("Destroys
and creates no one waits for go together").

How: `reims_vgpu_graphics`'s `device::lanes`, which gives each edge's reason,
every message that names a block and what orders it, and the lanes' threads.
`lanes_keep_every_order_over_random_interleavings` holds the orders.

**The surface and ICB workers.** A lane hands what it would wait long for, and
the guest learns of only through an answer or a later message, to a worker of
the host's: a `SURFACE_PAGES`, whose view of a 3840x2400 layer took 9000
mappings (16 to 478 ms on an RTX 5080 Laptop host), a pages block's
`BUFFER_OVER_PAGES` that makes or follows such a view, the let-go of a released
block's views and device cache and of a buffer over a view at its destroy, and
an `ICB_CREATE`. A worker runs the jobs of one key one at a time, in the order
they were handed over, and different keys' at once, on at most four threads. The
surface worker's key is the block, the ICB worker's the process, so a block's
slow view holds up only that block's later jobs. The control thread hands the
`SURFACE_PAGES` of a pages block of 64 KiB and 16 runs at most to an idle thread
of the surface worker's itself, where no earlier message is left that it would
wait for and that takes no wait; else it goes to the block's lane. A pages
block's view made after its answer (`IMPORT_ADDRESSES_LATER`) and the let-go of
views each have a worker of their own, so other blocks' `SURFACE_PAGES` do not
wait behind them.

What the guest can tell apart from one thread: two `BUFFER_OVER_PAGES` of one
process on different blocks are made in either order, which no answer orders,
and the process's later messages wait for both; and a release's answer is held
where the views waiting to go pass a bound (256 jobs, 1 GiB of guest pages),
which the kext bounds in turn, as it keeps at most 256 releases unanswered. A
`SURFACE_PAGES` of a released block's offset still comes after its let-go, as
the kext gives the block back only at the release's answer.

How: `reims-vgpu`'s `graphics::decode::worker` (the workers and their keys) and
`graphics::decode::views_let_go` (the bound, the cache's age and the order).

**WindowServer's reserve.** The blocks have no per-process cap: Metal on a Mac
refuses an allocation only when memory runs out, never because another process
holds much, so neither does the kext. The one process whose refusal would stall
every other is the compositor. So the last 160 MiB of the blocks' room and the
last 4096 of the table's 16384 entries go only to WindowServer's blocks
(`RgfxBlockTable`'s reserve). WindowServer takes the first gap from the start
like any process, and reaches into the reserve only once the rest is full; any
other process is refused at the reserve's edge, as at the region's end. Of the
watched rings, the last 64 are WindowServer's alone in the same way, past room
for one process's 2048 queues beside as many of the others'
(`RgfxQueueLimits.hpp`). The kext logs the most WindowServer's blocks and queues
came to, which is what the reserve is sized from: on an RTX 5080 host at the
display's 3840x2400 mode, WindowServer held 134 MiB at most, at login, and 118
to 126 MiB in 110 to 366 blocks as five apps opened, with 2 queues (measured).
With some 70 processes open its blocks came to 1358 and 169.7 MiB, past the
reserve's 160 (measured), most of the bytes its no-copy buffers' copies and its
Managed textures' CPU copies. Those lie in the Shared pool now, as its Managed
buffers' CPU copies and its encoders' upload chunks do ("Managed storage"), so
what WindowServer keeps in the region is its rings, its command buffers' bodies
and its surfaces' blocks. The entries hold three times the 1358 blocks. Four
displays of 3840 × 2160 took WindowServer's blocks to 20360 KiB and 460 blocks
at most (measured; "Multiple displays", X5).

The kext knows WindowServer's client by two tests at its open: the opening
process is named `WindowServer`, and it holds the entitlement
`com.apple.private.graphics-restart-no-kill`
(`IOUserClient::copyClientEntitlement`). WindowServer holds that entitlement on
macOS 26.7.1 and 27 (`com.apple.WindowServer`,
a platform binary). With SIP on, AMFI refuses any `com.apple.private`
entitlement to a binary Apple did not sign. So a process that only takes
WindowServer's name fails the second test. The direct tests, the process's
signing identifier and its platform-binary status (`cs_identity_get`,
`csproc_get_platform_binary`), are in `com.apple.kpi.private`, which a kext
outside Apple's namespace cannot link. Resolving them at run time through the
loader is not worth its risk.

**WindowServer's queues are flagged.** The accelerator flags every queue
WindowServer's process creates `RGFX_QUEUE_UNSHARED` in its `QUEUE_CREATE`'s
tail, where the host offered `UNSHARED_QUEUES` and the framebuffer took it
(`rgfxQueueFlagsSent`, `RgfxFeatures.hpp`). It decides from its own test of
the client's task at the open (above), never from what the process asks:
`QueueCreate`'s seventh input never grants the flag. The flag asks for a GPU
queue no other command queue shares, and the host has none to give: the
runtime submits every command queue's work to its one GPU queue, a `VkQueue`
it makes at priority 1.0, with no global priority. So the host takes the flag
and makes such a queue as any other. Its buffers wait behind every buffer
submitted before them, as any queue's do ("A command buffer in parts"), and
no queue priority reaches Vulkan (dgpu-oracle.md, Q50). A host with a GPU
queue to spare for the compositor's would find WindowServer's by the flag.

**Reset.** A reset leaves the device as one just made, as a device's function
reset does: `STATUS` 0, which the framebuffer writes at its start, and QEMU's
reset of the device, which a reboot inside one QEMU run makes. Every command
queue ends, no block is any process's, and the host drops every object of
every context, as each one's close does, with no answer owed. The blocks'
surface views and device caches go too, uncopied, since their pages are the
rebooted guest's again, and so do the library cache, the presents waiting and
the pipelines compiling. Nothing begun before the reset reaches the guest
after it. The reset returns only once every command buffer the host committed
to its GPU before it has completed and run its completed handlers, so none of
the guest's work from before the reset writes the guest's memory after it, as
a GPU's reset stops its DMA; a surface's copy into its pages whose bytes the
host's CPU was still to move moves none, and one on its way ends first; a GPU still running that work 30 s on is one no
driver recovered, and the process ends there (docs/api.md section 1,
"Waiting"). The guest then finds what a new device gives it: the ids it picks
free from 1 again, every texture resource id and GPU address free (a range a
buffer of the guest's before the reset still held would refuse the rebooted
WindowServer's pin of it), a library lookup that misses, and VBLANK counts
from 0. What the guest wrote in the region stays.

The display keeps its scanout across a reset, as a GPU's display engine goes on
scanning out across a reset of its driver: the host's window shows what the
guest writes there until the guest sets another scanout or blanks it. The kext's
start resets the device to take it, and where the start fails after that (the
device lists no usable display, or `IOFramebuffer`'s start fails) it resets it
again on the way out; the OS then draws into the firmware's framebuffer, which
the firmware's scanout, kept through both resets, still shows.

**Texture resource ids.** Every process's textures share the host's one
device, whose texture ids end below 16381: Metal ends the process for a texture
placed at 16381 or more (measured on an M4 and an M3 Max), and metal2vulkan
imitates that. So ids are not split by slot. The kext keeps one pool for the
guest, the ids 1 to 16320, in 1020 chunks of 16 (chunk `k` holds `1 + 16k` to
`16 + 16k`), and hands a process a chunk when it asks (user-client selector
0x106), posting the grant (`RESOURCE_ID_SMALL_CHUNK`: context, chunk) on the
control ring before it returns, so the host has it before any create naming its
ids. A process that makes a texture holds a chunk until its close, so 1020 of
them run at once, about as many as the 1024 contexts the GPU addresses hold (a
busy desktop held 74, "Contexts").
The host reserves the pool's ids on its device as it makes the graphics device,
its first call on the device (`reserve_guest_texture_ids`,
`crates/reims-vgpu/src/graphics.rs`). The Vulkan platform is told the ids before
the device is made and reserves them as the device's first call, before its own
probes: on Linux, a GPU whose imports of views need their pages mapped from
their files makes a command queue as its device is made, where its driver's
fold verdict is not kept yet (a cold cache, a new driver or kernel). Metal hands
the id of a texture placed at one out again to plain allocation, so without it
the guest's textures would share ids with the host's own (the window's
drawables, the cursor), and a texture placed past the table a fresh device has
corrupts Metal's heap (placements from 10000 up
crashed some runs). The reservation keeps the ids from plain allocation and grows
the table to hold them (measured on an M3 Max, macOS 27; metal2vulkan imitates
both). Metal takes one only before the device's first texture, and once the device
has a queue it hands the pool's first range out twice, so the host checks it with
a few plain textures and logs an error where one takes a guest id. Were the
paravirt lane's device in the same process, on the same GPU, the graphics lane's
reservation would win: it is made as the device is, before any guest runs, while
the paravirt lane reserves its placed objects as each task starts, and Metal takes only
a type's first reservation. That would not make the two safe together: both lanes'
guests place textures in the device's one table, at ids each picks alone. So a
process runs one lane's device on a GPU, and today a VM has one lane or the other.
The bundle keeps each chunk's free ids in one 16-bit mask, takes the lowest
free id of the first chunk taken that has one, asks for a chunk only when all of its are
in use, and gives an id back as its texture goes, after the texture's destroy
(below), so a later create with the id follows the destroy on ring 0.
The host names an IOSurface by every live texture over its plane 0, and shows
the latest. A present holds its own reference to the texture it shows, so a
destroy after the present leaves the window's frame drawable. A process keeps its chunks
until its close. With every chunk held, a texture create answers nil, as Metal
answers a texture it cannot make. The host carries out a texture create only
where its id lies in a chunk of its own context (by the object id's context);
any other id, 0 and the limit's included, is refused before any platform call,
as a refused create is: unanswered, and an id of its own context then stands
for a refused object, whose uses are dropped ("Guest input the host refuses").
Sampler states and pipeline states take no guest-picked ids (the host numbers
them), and the bundle makes no indirect command buffers, so textures are the
only kind with chunks.

**Objects go with their wrappers.** Every host object the bundle makes goes
from the host as the app lets its wrapper go. A buffer, heap, texture, sampler,
depth-stencil state, render or compute pipeline, library, event, fence or shared
event posts its `OBJECT_DESTROY` from its dealloc. Samplers and depth-stencil
states are made once a descriptor: the device answers an equal descriptor,
label included, with the object it made, as the M3 Max's Metal does, and keeps
the last 64 of each kind it made after the app lets them go, so an app that
makes one every frame pays one create (`guest/bundle/src/RgfxStateCache.h`).
A queue ends through the kext
(user-client selector 0x104), which stops watching its completion ring and
posts the destroy. Command buffers ride their queues' own rings, so a destroy
must not reach the host before a buffer that names the object. A command buffer
keeps every object its encoders name, from the encode until its completion
handlers have run, or until it goes uncommitted, as Metal's with retained
references keeps what it encodes. One made with unretained references keeps them
too, though it answers `retainedReferences` NO, since the host must not drop an
object before a buffer that names it runs. A buffer whose completion never comes
holds back only what it names. Objects are released in the order they go. What an object lay over goes back only after its destroy: a Shared buffer's
or heap's region block, an IOSurface plane's block, a queue's ring blocks (its
completion ring read no more first), and a texture's resource id. The block's
`BLOCK_RELEASE` then finds nothing of the object on the host. What a destroy
gives back (an object's resource id and GPU address, its heap's bytes, its
region and pool blocks, its pages and its ICB slots) also waits until the host
has completed every command buffer the process committed before the object was
let go, a failed one included (`RgfxRetireGate`,
`guest/bundle/src/RgfxSerializer.hpp`). The host keeps a destroyed object for
the buffers committed before its destroy, but a new object made with its
resource id or at its address takes them at once, so a buffer still running
there would read the new object for the old one. A buffer committed after the
object was let go holds nothing back, and the serialiser's end, the context's,
runs whatever still waits. A resource placed
in a heap keeps the heap alive (its `heap`), a command buffer keeps its queue,
and a function keeps its library. So a pipeline made from a function whose
library the app let go names a library the host still holds. The host makes the
pipeline from the library before the library's destroy, and the pipeline needs
it no more.

**Destroys and creates no one waits for go together.** Each call into the kext
costs the guest its trip through the kernel, and a post that finds the host's
control thread asleep a doorbell's exit too: 14 us a destroy in a Vision request
on the RTX 3090 host (9 to 10 us without the doorbell), 3415 destroys and 68 to
70 ms a process, in runs of about 70 an app lets go back to back, and 12 to 15
us a `BUFFER_AT_OFFSET`, the buffer a heap places (each small buffer of a slab),
3079 and 40 to 48 ms a process, between them; and on the RX 7900 XTX host 8 to
13 us each of a Vision process's 276 `TEXTURE_CREATE`s, 82 `TEXTURE_VIEW`s, 46
`MANAGED_TEXTURE_CREATE`s, 204 `MANAGED_BUFFER_CREATE`s and 204
`BUFFER_DID_MODIFY_RANGE`s, 8.8 ms a process; and a `BUFFER_CREATE`, a Private
buffer the device makes at the GPU address the bundle picked, a call for each
buffer. So where the kext carries `SubmitBatch` (selector 5), the bundle holds
each of these messages, none of which anyone waits for or which names a block
(`RgfxSerializer::postUnwaited`, `RgfxRingWriter::postLater`), and posts what it
holds in one call, at most 4096 bytes (170 destroys, 85 Private buffers, 73
heap-placed ones, 39 textures), before anything else the process posts or asks
of the kext (every `IOConnectCall` of the device's goes through `rgfxKextConn`,
which posts the held first) and before any command buffer it commits (the host
reads a command buffer after the control ring's messages posted before it), once
the held fill a call, or 1 ms after the first held. The kext checks each as
`Submit` checks one, all before it posts any, puts the runs on the ring under
one hold of its lock with one doorbell at most, ends a queue's as `Submit` does,
after the messages before it, and follows a buffer made for a context that
closed since its check with its destroy, as `Submit` does. What an object lay
over goes to `RgfxRetireGate` as its destroy is held, as it did once its destroy
was posted: whatever takes it again, a create over the bytes or with the id, or
a block's free, is posted after the destroy, so the host has dropped the object
first, and every answer the guest reads (a heap's `usedSize`, a new object's GPU
address and resource id) is the one a posted destroy would give. A texture over
an IOSurface goes at once, made and destroyed: a present of the surface, by any
process, shows the newest live texture the host names it by, and waits for its
create and its destroy. The host names a surface by no view of its texture, so a
view's create and destroy are held as any other texture's. The creates that name
a block (`BUFFER_OVER_PAGES`, `BUFFER_OVER_SURFACE_PAGES`), which the block's
lane orders, go at once too. Where the kext stops taking them (its ring stayed
full 5 s, or the device stopped), the rest stay held, first: the process's next
post retries them, under its own post's bound, and is refused only where they are
refused again, as the full ring refuses it; a commit that finds a buffer still held
fails the command buffer, unposted, with `MTLCommandBufferErrorInternal`, as a
GPU recovery's victim fails, as the buffer may name it; so does any message held
but a destroy, each of the kinds above (a create the buffer may name, a Managed
range it may read). Two answers differ from an unbatched post's then, and only
then: an object held when the kext stopped taking them was answered as made,
where its refused post answered nil (as Metal makes objects on a GPU that is
gone, and fails the work at commit), and its refusal reaches the app at the next
post, refused in that call, or the next commit, failed, never later; and what
the held destroys lay over has gone back, which a guest reading a heap's
`usedSize` through a 5 s stall of the control ring sees lower than it did. A
Private buffer that finds no GPU address left is still no object at its make
(nil, as Metal answers one it cannot place): the bundle decides that before it
holds anything. A process that ends without its control writer's end (killed, or
exiting without running destructors) leaves what it holds unposted: the held
creates' objects were never made on the host, the context's close drops the rest
of its objects, and no command buffer of the process is left to name them.

**A write the kext did not take waits.** The writes into objects the device
has are a Managed texture's region (`replaceRegion:`, `TEXTURE_REPLACE_REGION`),
a texture's `didModifyData` (`TEXTURE_DID_MODIFY_DATA`), an indirect command
buffer's records and slots (`ICB_WRITE`, `ICB_SLOTS`, `ICB_SLOTS_IN_PAGES`), a
visible function table's entries (`FUNCTION_TABLE_SET`) and a shared event's
value (`setSignaledValue:`, `SHARED_EVENT_SET_VALUE`). They are posted at once,
never held. A Managed buffer's range (`didModifyRange:`) is also such a write;
it is held as above, or posted at once where the kext has no `SubmitBatch`.

The kext refuses a post once its control ring has stayed full for 5 s, or once
the device has stopped. A write it refuses, or a range the held messages would
not fit with, waits in the bundle (`RgfxSerializer::postWaitingWrites`). The
writes wait in one queue, in the order they were made. They are posted before
the next write, before a destroy, at each commit, and from a timer once a
second (`kWriteRetryNs`) while any waits. The timer means a shared event's
value still reaches the host once its ring is read again, even if the process
posts nothing more, so GPU work already posted that waits for the value is
released. While a write waits, a commit fails its command buffer, unposted,
with `MTLCommandBufferErrorInternal`, as for a buffer behind a held range. So
every command buffer committed after a write sees it, or fails. That includes a
command buffer that signals the event after a CPU set of its value. One that
signals an event, behind a write or a held message, puts its event waits and
signals alone on its ring and fails as the host completes them, so what waits
for the event runs; a shared event's value only rises, so a set that goes later
takes nothing back.

A destroy waits behind the waiting writes and is never held, because a record
or a table entry may name its object. It drops the waiting writes into its own
object, since no command buffer committed after it reads that object. A refused
`ICB_SLOTS` covering several buffers waits as one message for each buffer, so a
buffer's destroy drops only its own runs; the slots' block goes back after the
destroy. A note (a range, a region or a `didModifyData`) has the host copy the
CPU copy's bytes as they are when it takes the message, so a note equal to one
already waiting is not queued again.

At most 4096 writes and 16 MiB wait at once (`kMaxWaitingWrites`,
`kMaxWaitingWriteBytes`). On a stalled host each is an app's call that spent 5 s
in the kext behind the ones before it, and an `ICB_WRITE` is up to half the
control ring. A write past either cap is lost, and every command buffer
committed after it fails with `MTLCommandBufferErrorInternal`; destroys still
go. At the device's stop, which ends the completion wait, the waiting writes are
dropped, the timer ends and nothing more is posted, and every command buffer
committed after the stop fails the same way (as all do then, "The device's
stop"). A write is never dropped while later work runs.

**A commit behind held messages is one call.** A command buffer committed while
the control ring holds messages (above) made two kext calls: the held went in a
`SubmitBatch`, and the bundle then published the buffer on its queue's ring and,
where the host's queue thread slept, rang its doorbell through the kext. Where
the kext takes it (1 << 11 `QueuePublish`), the bundle writes the buffer on its
ring and fences its stores, but leaves the producer, and hands the queue, the
new producer and the doorbell's flags (whether the host answers the buffer at
the doorbell, and whether that doorbell names `RGFX_DOORBELL_ASKS`) to the
`SubmitBatch` that posts the held (`RgfxRingWriter::tryPost`'s `via`,
`RgfxSerializer::publishVia`). Once every held message is posted, the kext
stores the producer, fences, reads `consumer_idle` and rings the queue's
doorbell as the bundle would (`RgfxQueuePublish.hpp`), so the host sees what it
saw before: the held on ring 0, then the buffer on its queue's ring. The kext
keeps a kernel mapping of each queue's ring header for it, made at the queue's
create while the ring's block is pinned, and let go at the queue's destroy, at
the free of the block the ring lies in and at the context's close, before the
blocks go, so it never writes a ring the process no longer holds; a queue past
its first 64, or a ring outside the process's own blocks, has its buffers
published by the bundle. A commit with nothing held, or behind an encode into an
indirect command buffer or a refused destroy waiting, goes as before. Where the
kext leaves a held message other than a destroy unposted, it publishes nothing,
and the bundle takes the buffer off its ring unseen (its seqno the next
buffer's, its completion's handlers dropped) and fails it as above; with only
destroys left, the bundle publishes the buffer itself. The buffer's posted time
(`GUEST_TIMES`) is stamped before the call, not just before the producer moves.
A buffer that writes surfaces, at most six and all in place, hands them over
with its publish, its seqno and two words each, and the kext names them (selector
0x10c's naming, "CPU locks") once it has published the buffer, so its commit
makes no call for them.

**A waiter looks for its answer.** A lifecycle message the kext waits for
(`postLifecycle`: a heap texture's size, a library's lookup, a surface's pages)
is answered within tens of microseconds of its post, 60 to 110 us for a
surface's pages on the RTX 3090 host; the answer then waited for the interrupt,
the work loop's wake and the waiter's, about 25 us more. So the waiter looks for
it for at most 150 us (`RgfxAnswerLook.hpp`) before it sleeps: where the control
completion ring holds a record the work loop has not taken, it takes the ring in
the work loop's gate, as the work loop does, and else pauses the CPU. It never
waits for the gate: where another thread holds it, the waiter pauses and looks
again, so a holder that waits for a lock the waiter's caller holds waits at most
the look's 150 us, and the waiter then sleeps as before; the asks that wait with
no deadline (below) are posted holding no lock the work loop takes. The rest of
the work loop's service follows at the interrupt the record raised. A record
taken before the host's look at the ring's `armed` raises none (the host finds
every record taken and arms the ring again), so where the take handled a record
other than the waiter's own answer, it kicks the work loop for that service
(`rgfxTakeKicks`, `RgfxPassWanted.hpp`, `pass_wanted_test`). Only a thread whose
call waits for an answer looks, and only that long; a later answer wakes it as
before.

**How a waiter waits.** The host answers a process's asks on the asking
context's lane, behind what the context posted before them, a pipeline's
compile among it, which takes seconds cold and longer on a slow host. So the
kext waits for them with no deadline, as Metal's own calls wait for the GPU's
driver (`RgfxAnswerWait.hpp`): a create or a query a process submits, a take of
its deferred creates' answers, a shared event's name or import, a queue's
create, a surface's `SURFACE_PAGES` and `SURFACE_DOWNLOAD`, a CPU lock's wait
for its surface's writes and the host's copies, and a new block's wait for its
surface's write-back. The bundle's library stream waits for each chunk's ack
with no deadline too (`RgfxLibraryStream.hpp`). Such a wait sleeps
`THREAD_INTERRUPTIBLE` and ends only at the answer, at the device's stop
(`quiesce` wakes every waiter, each finding the device stopped), or at the
thread's abort, a SIGKILL, a signal whose default action ends the process, or
its exit; a caught signal never ends it. A create whose wait the abort ended
has its destroy posted behind it, which cancels its compile on the host
(`RgfxSubmitGate.hpp`). What the guest sees is that a call behind a slow
compile waits for it: a lock or a present of a surface the compiling process
draws, its queue's create, its next create. A CPU lock's waits run inside
IOSurface's sync of the surface (op 2 of the kext's control function,
`RgfxAcceleratorLocks.cpp`), which the surface's other locks wait for
meanwhile: the wait for its writes' buffers, for its download's answer, and
for another lock's download, a deferred block's naming or the block's release.
Each ends at the device's stop and at the locking thread's abort, and only
the bundle's retire, once the device has completed the writes' buffers, has a
bound (2 s). The host's own time is left unbounded there on purpose: a bound
would let the lock go on over pages that do not yet hold the GPU's writes or
the host's copy. A pool or Private block's take
waits with no deadline too, `THREAD_UNINT`, as its context's close waits for
it. The asks that keep a deadline wait on no compile: the control ring's room
(5 s: the host's reader takes messages off the ring behind no compile), the
display's commands (5 s), a
context's close (10 s, after which it is parked, not dropped), the display
pipe's (5 s, WindowServer's, a transaction not sent being sent again with its
next frame), an arm64 guest's video sends (10 s), and a new block's wait for
the region's room (100 ms, after which the process makes a copy).

The kext's 96 lifecycle waiters are split by kind, each kind taking only its
own, so asks that wait with no deadline never take the waiters WindowServer's
asks need: 32 for the pipelines' creates, and the function handle and table
creates that wait for one, all answered behind a compile; 32 for the other
creates and queries the processes submit and their shared events' names and
imports, which a burst of cold pipelines in one process then never holds up in
another; 16 for the surfaces' `SURFACE_PAGES` and `SURFACE_DOWNLOAD`, any
process's, WindowServer's for its own surfaces and at its CPU locks among them;
and 16 for the device's own asks, a queue's create, a context's close, a pool or
Private take and an arm64 guest's video sends (`rgfxWaiterKind`). A thread that
finds its kind's waiters taken waits for one in its ask's mode. The display's
commands have 8 waiters of their own.

**Rings.** A 256-byte header, then a byte ring whose size is a power of two
(64 KiB minus the header for the control rings). Each header field sits in its
own 64-byte line:

| offset | field | written by |
|---|---|---|
| 0x00 | `producer`: u64, free-running byte count | producer |
| 0x08 | `completed_seqno`: u64, on a queue's completion ring the seqno of the last command buffer that finished OK, 0 before one has | host (queue completion rings) |
| 0x10 | `producer_waiting`: u32, 1 while a guest producer waits for a submission ring's room (`SUBMIT_ROOM`) | guest 1; host 0 |
| 0x18 | `guest_clock_offset_ns`: i64, on ring 0 where the guest took `GUEST_TIMES`, the guest's clock less the host's | guest (ring 0) |
| 0x20 | `guest_clock_bound_ns`: u32, how far that offset may be off; 0 while the guest holds none, stored after it with release | guest (ring 0) |
| 0x40 | `consumer`: u64, free-running byte count | consumer |
| 0x80 | `consumer_idle`: u32, 1 (`RGFX_CONSUMER_ASLEEP`) while the consumer sleeps, 2 (`RGFX_CONSUMER_WALKING`) while a queue's consumer walks a command buffer | consumer |
| 0x84 | `memory_room`: u32, on ring 0's submission ring the MiB the host has left for the guest's GPU objects, plus 1; 0 for no limit, and before the first write | host (ring 0) |
| 0xc0 | `armed`: u32, 1 when the guest wants an interrupt | guest (completion rings) |

- A message starts with `type: u32`, `size: u32` (bytes including this
  16-byte header, a multiple of 8) and `seqno: u64`. The guest numbers its
  commands from 1, per ring. A message never wraps: type 0 pads to the
  ring's end.
- Doorbell. The producer writes the message, publishes `producer` (release),
  then issues a full fence and reads `consumer_idle`. If it reads 1, it writes
  the ring's id to `DOORBELL`; if it reads 2, it does so only for a command
  buffer whose last op asks for its `CB_SUBMITTED`, which the host may answer
  inside the write. Under `DOORBELL_ASKS` that buffer's write carries
  `RGFX_DOORBELL_ASKS` with the id, and every other write the id alone. Before sleeping, the consumer sets `consumer_idle` to 1,
  issues a full fence and reads `producer` again, so no wake is lost. It
  clears `consumer_idle` when it wakes. A queue's consumer sets it to 2 while
  it walks a buffer on its own thread, after which it takes the ring again
  with no doorbell. A producer that rings only on 1 rings for nothing on 2,
  and its asking buffer is answered at that take.
- Interrupts. The host publishes a completion, issues a full fence and reads
  `armed`. If it reads 1, it clears it and raises the ring's vector. The guest
  sets `armed` after draining, issues a full fence and checks `producer`
  again.
- The re-arm. A consumer already awake (the completion thread after a
  buffer's `CB_SCHEDULED`) can take a record between the host's publish and
  its clear, and arm again: the clear then takes an arm made after the take,
  and its vector comes for a record already taken, so the thread sleeps with
  `armed` 0 and the host raises nothing for the next record. So where the
  clear reads 1, the host reads `consumer` too, and where the guest has taken
  every record published, sets `armed` back to 1 and raises nothing
  (`ring.rs`, `rearm_or_raise`). The guest stores `consumer` before it arms,
  so a clear that read its arm sees its take, and only the host writes 0, so
  the 1 undoes nothing of the guest's. The fix is the host's alone: no kext or
  bundle changes, and ring 0's completion ring takes it too.
- The completion thread's arm, once. The header is uncached memory to the
  guest on an AMD host under xnu's PAT (write-back once the kext sets the
  PAT's entry 2: "The BAR is one host memory region"), so the completion
  thread writes it only where something changed
  (`RgfxReplyReader::armAndCheck`): a ring its last arm found empty, from
  which it has taken nothing since, it does not arm again
  while `producer` reads as it did then, as the host clears `armed` only in a
  post, after its publish; and a pump that took nothing leaves `consumer` as
  it was.
  `ring/interleavings.rs` walks every interleaving of the host's post, the
  kext's look and the completion thread's take, arm, arm skipped and sleep (up
  to 3 records and 2 vectors for something else): none leaves a record
  untaken or the thread asleep unarmed. The kext's take of ring 0's
  completion ring, at each interrupt of the control vector, which every
  queue's completions share, and at a waiter's look, keeps the same rule
  (`ReimsGraphics::takeCompletions`, `RgfxCompletionArm.hpp`): it arms only
  where it took records since its last arm or that arm found records behind
  it, and stores `consumer` only where it moved; `completion_arm_test` walks
  every interleaving of the host's post against its take. A wake index the
  host only reads (virtio's `used_event`) was weighed and declined: it would
  change a ring's format in the host, the kext and the bundle, and the
  re-arm closes the race without one.

**Control commands** (guest to host, ring 0) are the `RGFX_CMD_*` of `wire.rs`,
each with its message's struct, which gives its fields and its answer: a
`COMPLETE` with the command's `seqno` and a status (0 for success), the reply
named, or nothing. The display's are `GET_DISPLAYS` (answered by `DISPLAYS`),
`SET_SCANOUT`, `SET_DISPLAY_RATE`, `SET_VBLANK` and `SET_DISPLAY_POWER`; the
cursor's `SET_CURSOR`, `MOVE_CURSOR` and `CURSOR_COLOR`; and `DISPLAY_BOUNDS`,
`SCROLL_DEVICES` and `HIDDEN_PLACES` tell the host of the guest's desktop and
its pointers.

Scanout pixels are 32-bit BGRA8 (`kIO32BGRAPixelFormat`), the one format in
stage 2.

**Events** (host to guest, the control completion ring) are its `RGFX_EVT_*`,
likewise: `COMPLETE` and `DISPLAYS` answer a command; `DISPLAY_CHANGED` has the
guest ask `GET_DISPLAYS` again; `VBLANK` comes while the guest has it on; and
each of the rest goes only to a guest that took its bit or named the device it
is for: `POINTER_OVER` ("The pointer across displays"), `POINTER_MOTION` and
`POINTER_LOOK` ("A pointer for games"), `SCROLL` and `SCROLL_STEP`
("Scrolling"), `TOUCHES` ("The guest's trackpad"), `STOP_REQUEST`, `RESUMED`
and `BATTERY` ("The host's battery").

**Display.** The first mode offered, which the guest prefers, is the host
window's size, its width rounded down to a multiple of 16 pixels and its height
to even, at its screen's refresh rate. 16 BGRA8 pixels are a 64-byte line of the GPU's memory: a guest surface
of the mode's width over the guest's RAM, as the desktop's are, starts and ends
each row on a line, which Intel's Vulkan driver needs to draw it in place (the
window crate's `geometry`). After it come the smaller modes of its ratio at a
Mac's steps, at the same rate: 7/8, 47/60, 3/4, 2/3, 1/2 and 3/8 of its width,
rounded down to a multiple of 16, each with the first mode's ratio of that
width rounded down to even, none below 800 × 600, and only those whose scanout
fits the display's room (`crates/reims-vgpu-graphics/src/display.rs`,
`offered_modes`). For a guest that took `DISPLAY_RATE` (bit 67), where the
display's screen lists other rates at its size (a borderless window's screen),
every size comes again at each of them, in the
same order, highest rate first, as a Mac lists a screen's rates for each of
its sizes: only rates below the screen's own, which the host's screen keeps
running at, each more than 0.5 Hz from the screen's and from the others, since
the kexts take a listed rate within 500 mHz of another for the same mode; of
two closer than that, the one nearer the screen's rate is kept (60 Hz rather
than 59.94 below 120). Every size takes the same rates, as many as 24 modes of
the first size and the smaller ones leave room for: two besides the screen's
where seven sizes fit, three where six do. Where the host sets the display one
rate (`Screen::fixed_rate`: a VM's refresh rate, which
reaches a window's display as `REIMS_VGPU_WINDOW_REFRESH_RATE`), such a guest's
display offers every size at that rate alone, in place of the screen's rate and
its other rates, and at the screen's rate where the set one is above it; the
host only lists other modes, and nothing the kexts send or take changes. After each
`SET_SCANOUT` of a mode such a guest sends `SET_DISPLAY_RATE` with the mode's
rate, and the host runs the display's refreshes at it, its `VBLANK`s and the
presents it answers at them among them, while the display offers a mode at
that rate, and at the screen's rate otherwise: from the refresh that finds the
rate gone from the modes offered, and after a reset. The host's screen keeps its
own rate, so a rate that does not divide it judders: the window shows its frames
for uneven counts of the screen's refreshes (two or three each at 50 Hz on a
120 Hz screen). Four of the
steps, 7/8, 3/4, 1/2 and 3/8, are those of the modes of its own ratio a Mac's
built-in panel lists below its native one: CoreGraphics lists a MacBook Pro
16-inch's (2019, macOS 26.7.1) 3072 × 1920 panel at 2688 × 1680,
2304 × 1440, 1536 × 960, 1440 × 900, 1280 × 800 and 1152 × 720 below it,
beside a 1650 × 1050 of another ratio, and 800 × 600 is the smallest it takes
for the desktop (840 × 524 and 640 × 480 not; measured 2026-12-02). Its 15/32
and 5/12 are left out as near twins of 1/2. The other two, 47/60 and 2/3, are
the steps of the 3008 × 1692 and 2560 × 1440 a Mac lists for an external
3840 × 2160 screen, taken from a user's report and from what is known of that
list, not read on a Mac of ours. A 3840 × 2160 window is offered 3360 × 1890,
3008 × 1692, 2880 × 1620, 2560 × 1440, 1920 × 1080 and 1440 × 810 after its
own. On a screen above 1x (a scale above 120 120ths, the kexts' own rule for a
mode they offer HiDPI, `RgfxMode::hiDpi`), a guest that took `DISPLAY_SCALE` is
offered one larger mode after all of those, at each of their rates in the same
order: 4/3 of the first mode's width, rounded down to a multiple of 16, with
the first mode's ratio of that width rounded down to even, where its scanout
fits the display's room; the 24 modes that bound the rates don't count it, and
the kexts take 64 a display (`LARGER_MODE_STEP`, `offered_modes`). The kexts
offer it HiDPI, at half its pixels each way, so a 3840 × 2160 window offers 5120 × 2880, "looks like
2560 × 1440": the backing a Mac draws that mode at for an external
3840 × 2160 screen, scaled down to the panel (from the owner's issue list,
item 196; not read on a Mac of ours). macOS lists no 1x copy of it: on
3840 × 2160 windows, CoreGraphics' list with its low-resolution modes has no
5120 × 2880 on macOS 26.7.2 (x86-64) or 26.6.2 (arm64), and Displays' "Show
all resolutions" on the x86-64 guest adds only 2560 × 1440, 1920 × 1080 and
1440 × 810 at low resolution (measured 12-04). On a screen of scale S from 1.1
to under 2 a second larger mode follows it at the same rates, 2/S of the first
mode's width rounded the same way, within the same room
(`SCALE_MODE_FLOOR_120THS`, `larger_modes`): at half its pixels each way the
guest's desktop is as many points as the host's, so a 1920 × 1200 screen at 1.25
offers 3072 × 1920, "looks like 1536 × 960", beside 2560 × 1600, "looks like
1280 × 800". It is left out where it is within a step of the 4/3 mode's width
(at 1.5 it is that mode) or of the first's. Measured 12-22 on macOS 26.7.2 and
11.7.11 (x86-64), in a full window on a 1920 × 1200 screen at 1.25 listing 165,
120, 60 and 50 Hz: 32 modes offered, both larger ones listed HiDPI at all four
rates, the start at 1920 × 1200 and 165 Hz; and on a 2560 × 1440 one at 1.25
listing 144 and 60 Hz, where the scale's mode is 4096 pixels wide, the start at
2560 × 1440 and 144 Hz. Where the screen goes to 1.5 while the scale's mode is
set, the mode leaves the list and the guest goes to its first mode. Every mode
before them keeps its place, and with it the ID the kexts give it, and the first
stays the default. The 4/3 mode's scanout, 56.25 MiB at 5120 × 2880, fits the room of one
display (128 MiB) or of two (64 MiB), not of three or four. The display
record's mode count is the mode records that follow it. The guest is told each
change of the modes offered (`DISPLAY_CHANGED`): of the first mode, which the
smaller modes and the larger ones follow, of the screen's scale, or of the
screen's other rates; the
kexts name the first mode the display's native and default one, and its EDID
and attributes keep the first mode's size at every mode, so the display is as
dense at a smaller mode. At a smaller mode or a larger one the window keeps
its size, and its draw scales the frame to fill it: the host draws what the
display shows by
one rule, a copy where the frame (the scanout, or a presented surface) is the
size of its place in the window, and otherwise a draw of the display's present
shaders that samples it over the place, filtering linearly, or where the frame
is drawn at under half its size averages it over each of the window's pixels; the scanout is
sampled through a texture over its pixels in the pages' import below, in
place. A mode whose height is less than two rows from the window's ratio fills
the window, and the pointer maps through the image as at any mode
(`reims-vgpu`'s `graphics/sink.rs`, "Sizes"; the window crate's `geometry`).
At the first mode the draw is the copy it was. While the window shows no
presented surface, the host presents the scanout buffer to the display's
window at a refresh only where its dirty log of the scanout's pages says the
guest wrote them since it last drew the scanout (`scanout_written`,
docs/api.md, "The scanout's watch"), at most 60 times a second, and at every
refresh up to that on a host that cannot tell; an
accelerated desktop keeps no log (owner, 2026-12-09). The GPU reads the buffer
in place: the host
pages under the scanout are imported at its first draw, and again only when
the guest moves the scanout or changes its size, so no copy is made on the way
to the window, and no other page of the region is pinned for it. While vblank is
enabled, the host sends `VBLANK` at each refresh of the window's screen. A
`VBLANK` the control completion ring has no room for is dropped, and the next
carries the count, which numbers the ticks of the display's grid ("Refresh
times"); the host counts each dropped one (`vblank-dropped`), each spell of that
ring with no room (`control-ring-full`), and each post onto it
that waited for room (`control-ring-post-waited`) in its degradation counts,
and logs the first of each kind. An answer the host gives off the control
thread waits for no room on it: a present's at its refresh, a close's or a
block release's as the last command buffer it waits for completes (on the
platform's thread that sees it, which holds up every queue's completions
while it waits), a download's as its copy lands. One the ring has no room
for, or that finds answers handed over before it, is handed to the control
thread, which posts them in their order ahead of its own answers; a `VBLANK`
that finds answers handed over is dropped, as one that finds no room is.

**A mode's rate in an x86-64 guest.** The x86-64 framebuffer answers each mode's
rate in its mode information and its detailed timing, and x86-64 macOS still
lists every mode at 0 Hz (`CGDisplayModeGetRefreshRate`, and System
Information's display with no rate) where all of them run between 57.5 and 62.5
Hz. CoreDisplay, building a display's modes from the framebuffer's, takes the
display as one of no rate unless one of its valid modes is interlaced, a
television's, or at a rate that is not 0 and lies outside that range; it then
gives every mode the rate 0, and records the display's `IOFB0Hz` in the
framebuffer's `IOFBConfig`. So a guest on a 60 Hz host screen reads 0 Hz, as the
rule has any display whose modes all run near 60 Hz read, an Intel Mac's 60
Hz-only panel among them, and a guest on a screen of any rate outside the range
reads that rate. A Mac whose panel also offers other rates lists each mode's: a
MacBook Pro 16-inch's (2019, macOS 26.7.1) at 60, 59.94, 50, 48 and 47.95 Hz.
Measured on an x86-64 26.7.2 guest: at the host's 60 Hz, 0 Hz on all seven modes
with the Apple timing ID the framebuffer gives and with none (whose `IOFBConfig`
holds `IOFB0Hz` beside modes of 59.9996 Hz); with a scratch framebuffer that
gave every mode 120 Hz on the same host, no `IOFB0Hz`, 120 Hz on all seven and
System Information's "@ 120.00Hz". A titled window's display lists its screen's
rate alone, so on a 60 Hz screen the 0 stays: CVDisplayLink's nominal period
still comes from the framebuffer's pixel clock and count (`rgfxModeTiming`), a
little over the host's rate, so an app that cuts it to whole frames reads 60 and
not 59, and the display pipe's refresh times from the host's `VBLANK`s
(`RgfxVblankClock.hpp`). A borderless window's display lists its screen's lower
rates as well (`DISPLAY_RATE`, "Display", above), and a mode's rate reads as
listed wherever one of them lies outside the range: on a 120 Hz screen, no
`IOFB0Hz`, and every size at 120 and at 60 Hz. The arm64e framebuffer's modes,
IOMobileFramebuffer's timing elements, list at the host's rate.

**A large fast display's first start in an x86-64 guest.** x86-64 macOS starts a
display its disk has not seen on no mode of 3840 pixels or more either way at
120 Hz or more while the display offers it another to start on, though the kext
names the screen's size and rate the default and native mode (measured at 120
and 180 Hz; the rates between 60 and 120 were not). With every mode flagged
safe, a 3840 x 2160 display on a host screen at 1.5x that listed 180 and 60 Hz
started at 60 Hz, at 2560 x 1440 HiDPI, on macOS 11.7.11, 15.8.2 and 26.7.2, and
one whose window's rates changed to 180, 144 and 120 Hz went to 3360 x 1890 at
1x on 26.7.2 and left 3840 x 2160 at 1x off macOS's list. A display of 2560 x
1440 that listed 180 and 60 Hz started at 180. The link's speed is not what
decides: 3360 x 1890 at 180 Hz takes more pixels a second than 3840 x 2160 at
120.

So where a mode at the preferred one's rate is 3840 pixels or more either way
and faster than 60 Hz, the kext flags safe only the modes at that rate of the
preferred one's size, or of a larger size that shows the desktop as many points
wide as the host's screen does, where that screen is at 1.5x or more (5120 x
2880 on a 3840 x 2160 screen at 1.5x, 4384 x 2466 at 1.75x), and answers the
others valid alone (`RgfxDisplayModes::starts`, `ReimsGraphics::modeFlags`). At
2x the preferred size is that one, and the larger is only listed: flagged safe
too, macOS started on it at 120 Hz, a desktop of 2560 x 1440 points where the
host shows 1920 x 1080. Below 1.5x the size of the host's points takes more than
1.78 times the screen's pixels, 6144 x 3456 at 1.25x 2.56 times, so there too
the preferred size alone is safe and the person picks a larger one. macOS then
starts on one of the safe ones and lists every mode: the 180 and 60 Hz display
above started at 180 Hz at 2560 x 1440 HiDPI on all three releases, with its 30
modes as before. On 26.7.2 the 180, 144 and 120 Hz one ran 2560 x 1440 HiDPI at
180, and one of 120 Hz alone started at 120 with 3840 x 2160 at 1x listed. A
mode the person sets, at 60 Hz on the three releases or a smaller size on
26.7.2, stays over a restart, and on 26.7.2 over the display's sleep.

Other marks do not do it (scratch kexts, macOS 26.7.2). Taking the safe flag
from the default size's 60 Hz mode alone started the guest on the next size
down, at 60 Hz. Marking the other modes valid for mirroring or for AirPlay
started it at 180, but left 4 of the 30 modes listed.

**The cursor's colour.** An arm64 WindowServer gives each layer a colour
chain of its own (item 13): the layer's source curve and matrix to XYZ
(`Src2XYZ`), then XYZ's matrix and curve to the blend space (`XYZ2Blend`), the
space the layers are blended in. Layer 0's chain is the identity, and the
cursor's, layer 1, is not: its image is standard sRGB, and its blend space the
display's profile's. Where the guest took `CURSOR_COLOR`, it sends the
cursor's chain as WindowServer set it, the floats as their bits, and the host
converts each cursor image through it before the host's screen is handed the
image (`crates/reims-vgpu-graphics/src/display/cursor_color.rs`), so the
host's cursor, QEMU's console and the window's drawn cursor all show it
converted. Each pixel's straight colour goes through the source's curves
channel by channel, the two matrices, and the blend space's curves, is
clamped to [0, 1] and rounded to 8 bits; its alpha is kept. A new chain
converts the last image again; `on` 0 turns the chain off, and so does a
reset. The arm64e kext posts the chain at the first swap after it changed,
before that swap's cursor, as a display engine latches a layer's colour
stages with the flip, and posts it off until the chain is whole (no `Src2XYZ`
comes for layer 1 before the cursor's first image) and where the chain is the
identity within its own precision (2^-14), so an identity costs the host
nothing. The measured chains keep black and white exact; after a switch of the
profile to Display P3, sRGB's red shows as (234, 51, 35).

**The display's density.** Where the guest took `DISPLAY_SCALE`, the host
tells it the scale of the screen its window was last drawn on, and the kext
gives the OS the display's density from it, 110 pixels per inch a point
(`guest/kext/src/RgfxDisplayIdentity.hpp`): 110 at 1x, 220 at 2x, 231 at
2.1, and 110 before the window first draws. The x86-64 kext puts it in each
mode's size in millimetres and in the EDID's size, which is a 1920 × 1080
display's at that density whatever the window's size, and the arm64 kext in
`DisplayAttributes`' size and the dot pitch. The modes are valid for HiDPI
(`kDisplayModeValidForHiResFlag`, on x86-64) only on a screen above 1x, at
any size whose pixels halve exactly. arm64's WindowServer follows the
published size (measured): it runs at 1x on a 1x screen and HiDPI above 1x
at every size. x86-64 macOS starts a display HiDPI on a default mode of at
least 3840 × 2160, from 3800 pixels wide where its EDID is 32 inches across
or more, and, where the display is built in, on a default mode of at least
2048 × 1536 at more than 160 pixels per inch (macOS 26.7.2's
CoreDisplay). The x86-64 framebuffer says its display is built in
(`kIOConnectionBuiltIn`, as a Mac's own panel is), and its EDID is at most
20 inches across, so on a screen at 1.5x or more (above 160 pixels per inch)
the guest runs HiDPI at every window size from 2048 × 1536, at 1x below
that, and on a screen at 1.45x or less at 1x up to 3840 × 2160 (measured on
26.7.2 at 2.1 and at 1, and on 11.7.11 to 15.8.2 at 2.1). Before, with no
connection flags and the EDID at the window's size, it started at 1x on
every window from 2400 to 3648 pixels wide at 330 ppi, and HiDPI on a 3888
pixels wide one on a 1x screen (measured). The EDID names the window's size
in a text descriptor and in its product number, so each window size is a
display of its own to the guest, which keeps a mode chosen for it. The
product number is what decides: x86-64 WindowServer keeps the mode a login
began with, or the one chosen in Displays since, and sets it again a second
after the display changes, where a display of the same product lists it.
While every size had one product, a guest started at 1920 × 1080 went back to
that mode from 2560 × 1440 and 3840 × 2160, and a serial for each size did
not end it (measured on 26.7.2; `rgfxDisplayEdidProduct`). WindowServer
keeps a mode while the framebuffer lists it valid: with an EDID that stayed
the same across sizes it kept its old mode through every resize, and it
restored a mode chosen at one size to a display resized to another
(measured; [lessons](../lessons.md)). The framebuffer lists the mode set
until another is set, for a WindowServer that reads it mid-change
(`RgfxDisplayModes.hpp`), and answers it never shown and not valid once the
device no longer shows it.

**Refresh times.** The host stamps each `VBLANK` with its refresh's time on
the display's grid, a period after the one before, on its monotonic clock, and
its count numbers the grid's ticks. Where the host's refresh thread is held past
a tick, its next refresh comes at the grid's last tick before the thread woke,
with no burst of the ticks it passed, and the count moves on by each of them
(`Shared::refresh_ticks` in `reims-vgpu-graphics`). The count moves at
every refresh, `VBLANK` on or off, and the next `VBLANK` carries the count of
one dropped for want of room. A tick before the guest enabled `VBLANK` counts
without sending an event, even if the refresh thread woke for it after the
enable. Repeating the enable keeps the first request's time. The count stands
while an unplugged display's refreshes wait for its wake, after which the
display's grid starts again, and while the device is quiesced for a save,
which raises no `VBLANK`. Between those, two
`VBLANK`s at one rate lie as many periods apart as their counts, and the kext
takes the display's period from the two (`RgfxVblankClock.hpp`). The host's
monotonic clock runs at the counter's own rate, as the guest's does (an x86-64
guest's `mach_absolute_time` counts its TSC, an arm64 guest's counter is the
host's):
`CLOCK_MONOTONIC_RAW` on Linux and macOS, whose `CLOCK_MONOTONIC` NTP
disciplines (+45.1 ppm on one Ryzen 7 7840HS host, -30.1 ppm on another,
+3.9 ppm on the M3 Max, measured 2026-11-15), and the performance counter on
Windows, whose frequency nothing changes (`reims-vgpu-graphics`'s `clock`). So
the kext's offset of the two clocks holds between its readings, whatever the
host's NTP does. It
answers a `PRESENT_SURFACE` in the refresh that shows its surface, right after
that refresh's `VBLANK`: the first refresh after the command buffers that write
the surface have finished, whether or not the host's window has drawn it yet. The
window may draw it earlier, its draw queued on the GPU behind those buffers
(`present.rs`, "Drawn behind its writers"); the answer waits for their end all
the same.
An answer frees the surfaces of the presents before it, never its own, so the
host holds it while the window's draw of one of those may still be passed by
the guest's next write of it. Where every write of the surface is work on the
runtime's queue (a texture over a block's device cache or one of its shapes,
whose cache the host's video did not make), the hold ends once the draw is
scheduled: the runtime submits every command queue's work, the window's and
the guest's, to its one Vulkan queue in commit order, so a write the guest
commits after the answer runs after the draw (`DrawnPresents::after` in
`crates/reims-vgpu/src/graphics.rs`, pinned by `reims-vgpu-vulkan`'s
`work_committed_after_a_scheduling_runs_after_it_on_vulkan`). Otherwise (the
surface's pages or the bundle's copy, which the guest's CPU writes, or a cache
of the host's video) it ends once the draw has finished. The surface's block
waits for the draw to finish either way (`BLOCK_RELEASE`, below). The kext
maps each `VBLANK`'s
host time into the guest's `mach_absolute_time` by the clocks' offset
(`guest/kext/src/RgfxVblankClock.hpp`): it reads the host's clock at a
`VBLANK`, `HOST_TIME_LO` between two reads of its own, and maps by the reading
whose round trip bounds the offset closest, that bound widening by 50 ppm of
the reading's age. Each read of a register is an exit to the host, so it reads
only once the bound has widened past 10 us, some seven times a second, or the
held reading puts a refresh where it cannot be. (Inferred from the `VBLANK`s' delivery alone, the offset
moved with it: under Safari's 1080p60 playback the display link's times sat 38
to 76 us rms off a straight line, measured, against 0 idle.) A
display pipe transaction completes with the time of the refresh it was
answered in (or the answer's own time where no `VBLANK` came within a period),
and a display pipe VBL request is answered once, at the next refresh, with that
refresh's time and the next one's.

An arm64 guest has its `VBLANK`s on while swaps come, and off while its picture
stands still, when nothing in it waits for one. The framebuffer's class keeps
the refreshes' count, time and period from its vblank note and tells nobody of
them: it sends them to its vsync clients as a swap completes, and never at a
refresh (read in every size of the class from macOS 14.0 to 27.3, whose own
paravirtual display makes no such note at all). WindowServer paces itself and
the display links it feeds by a timer of its own, lined up with the swaps'
presentation times (read, 27.0.1). So the kext turns them on right before a
swap's present, on the ring ahead of it, and off 12 refreshes after the last
swap's answer, long enough that an animation of 10 frames a second at 120 Hz
turns none off between two frames (`guest/kext/src/RgfxVblankRest.hpp`). The
first swap after a rest has its refresh's `VBLANK` before its answer; where a
host with no window answers sooner, its time is the refresh of the grid, which
goes on through the rest, that the answer came in. The kext forgets the class's
last vblank as they stop, or the class would take the rest for the display's
period.
**Measured** on macOS 26 under HVF, at 60 Hz with no host window: the device's
interrupts at rest go from 60 a second to under 1, and a frame that comes alone,
an animation and the cursor are shown when they were with the `VBLANK`s always on.

**The display's colour.** A Mac's display pipe applies colour stages to what it
shows: plane 0's gamma table (selector 5), the pipe's gamma table before its
colour matrix (6), the matrix, which rides the transaction at 0xb0 with dirty
bit 0x40, and the pipe's gamma table after the matrix (7). CGDisplayFade, Night
Shift and ColorSync's calibration set them; WindowServer's boot fade is a run
of transactions about 16 to 30 ms apart that each set only selector 7's table,
with no surface. CoreDisplay sends tables only to a plane that has gamma, from
the device control's answer to request 2 of attribute 0x711; a display whose
answer names no plane gets "Attempting to get capabilities from plane with no
gamma" and its fades drawn into WindowServer's own frames, whose last showed
34% of the fade out and 71% of the fade in on car 13's boot (B4). The device
control answers as macOS 26.7.1's AMD Radeon framebuffer does: plane 0 takes
tables of type 0x10 (8 bits a channel to CoreDisplay) and 256 entries, values
0.0 to 1.0 (read; `guest/kext/src/RgfxGammaCapability.hpp`,
`tests/gamma_capability_test.cpp`). The kext decodes the tables as macOS 26's IOAcceleratorFamily2
does and stages each for the transaction begun (read;
`guest/kext/src/RgfxPipeColor.hpp`, `tests/pipe_color_test.cpp`); the submit
sends them, and the matrix where it is dirty, as `DISPLAY_COLOR` parts of at
most 256 entries before the transaction's `PRESENT_SURFACE`, with no other pipe
client's post between them (the framebuffer's presents lock: IOPresentment opens
several clients, and any may submit), and a transaction
with no surface that sets a colour as a present that keeps the surface shown
(`RGFX_PRESENT_KEEP`), which completes the transaction when the host answers
it, at the refresh that shows the colour, as a surface's present does. The host
stages the parts on the display's presents' lane and the present it accepts next applies
them, with the frame it shows; each stage keeps its table until a transaction
sets it again, and the device's reset turns them all off, though it keeps the
scanout: kept, a reset in the middle of a fade would leave the window black,
with no transaction left to undo it. An identity matrix and a post-gamma table
that is the linear ramp to 16 bits, which a fade ends on, turn their stage off.
While any stage is on, the window draws the display through them
(`crates/reims-vgpu/src/graphics/color.rs`, `sink.rs`), each table interpolated
linearly between its entries (how a Mac's display engine samples between them
is not measured). A colour with no matrix is drawn through a table of every
input value, which the colour's own pass draws once per colour from a ramp, so
each frame costs a lookup per channel and the bytes stay the pass's. Selectors
10 and 11 (the pipe's linearization before the matrix and its gamma after it,
in IOPresentment's configuration format), 12 (a surface copy) and 13 (triage)
stay refused: no WindowServer seen calls them, and IOPresentment sends 11 only
for a gamma entry of the configuration type (1), which the AMD adds as a second
entry where its display path has it and the device control does not answer.

**The display's sleep.** A Mac's display goes dark when the OS puts it to
sleep (Energy Saver's timer, `pmset displaysleepnow`), and lights with the
desktop at its wake. Where the guest took `DISPLAY_POWER`, the kext sends
`SET_DISPLAY_POWER` with `on` 0 as the guest's display sleeps and 1 as it
wakes (`guest/kext/src/RgfxDisplayPower.hpp`). The x86-64 framebuffer stays
out of power management, so it hears of the sleep from the OS's display
wrangler (`IODisplayWrangler`), whose power messages its general interest
takes: the panel goes dark as the wrangler goes below its dimmed state (3),
and lights as it is dimmed or on again. An arm64 guest has no display
wrangler, and the arm64e framebuffer does not take `DISPLAY_POWER`, so its
panel stays lit through the display's sleep. The host's panel follows, as a
monitor's does: while it is off, the display's window and the host's reads of
the display (`rvg_graphics_device_display_frame_at`, QEMU's console) show black,
and the host is told the guest's cursor does not show (`cursor_show`). Nothing
else changes: the guest's scanout and presents are taken and answered as with
the panel on, `VBLANK`s go on, and modes and the cursor's image stay, so the
guest's compositor runs as before and the first frame after the wake shows
what the guest shows then. The device's reset turns the panel on. The host
code is `reims_vgpu_graphics`'s `control.rs` (the command) and
`crates/reims-vgpu/src/graphics/sink.rs` ("The panel").

**The display pipe's notification words.** The kext answers a pipe client with
asynchronous results whose words IOAccelerator's notification callbacks read
(`guest/kext/src/RgfxDisplayPipeUserClient.cpp`, `completeLocked` and `sendVbl`,
which build them with `RgfxPipeNotifications.hpp`; `tests/user_client_words_test.cpp`
pins them).
A transaction's completion holds the transaction's cookie in word 0, its id in
the high half of word 1 (the low half 0), the time it was shown in word 3, and,
where it has nine words or more, the action 1 in word 8, the rest 0. Its word
count is the one the client's IOAccelerator expects, which differs by release,
so the kext picks it for each pipe client at the client's first submit
(`rgfxPipeCompletionCount`):
- 8 for a client that submits 0x108-byte transactions, as macOS 11.7.11's
  WindowServer does: the 0x118-byte layout without its last 16 bytes, which
  12.7.6's and 26's WindowServers send as zeros. The kext reads it as 0x118
  bytes with zeros past its end;
- for a client that submits 0x118-byte transactions, 11 where
  IOAcceleratorFamily2 exports
  `IOAccelMemoryMap::getAssignedGPUVirtualAddressLength() const`, and 9 where it
  does not. The kernel collections of macOS 13.7.8 to 26.7.2 export it, and
  those of 11.7.10 to 12.7.6 do not (read). ReimsGraphics references the symbol
  weakly, through its `OSBundleLibraries` and its Graft declaration
  (`guest/kext/src/graft.json`, where the family is verified through its class
  IOAccelMemoryMap, which the KCs of 11.7.11 to 26.7.2 define), never calls
  it, and reads at its start whether its binder resolved it
  (`ReimsGraphics::assignedLengthExported`).

Each count was measured by booting the kext with the others: with any other
count, WindowServer aborts at its first completion (on 11.7.11 its crash report
names a failed assertion in IOAccelerator's transaction callback that the
argument count equals its notification's), and with its own it completes every
transaction: 8 on 11.7.11, 9 on 12.7.6, 11 on 13.7.8, 14.8.9, 15.7.9 and 26.
The callback reads a completion as follows:
- it refuses any other word count;
- it takes word 0 as the completion block the client registered with the
  transaction, so a completion with no cookie is not sent (a null word 0 ends the
  client: WindowServer aborted there when the kext notified its cookie-less
  shutdown frames, `RgfxPipeTransactions.hpp`);
- it records word 1's high half as the last transaction completed;
- in the extended mode IOPresentment uses (it registers its handler with
  `IOAccelDisplayPipeTransactionSetCompletionHandlerExt`, the one completion setter
  it imports, on an Intel Mac under macOS 26.7.1 and on the M3 under 27), it accepts
  action 4 or one with a bit of 0xb set, and hands the block word 1's low half,
  words 2 to 7 and words 9 and 10.

A VBL request's answer is 6 words: the request's callback and refcon, then the
refresh's time and the next refresh's, each split over two words, low half first.
These are the reader's layouts (measured 11-03 from the callbacks' code, read as
the guest's frameworks run it, for diagnosis only), and the completion's words
are the ones Apple's own paravirtual display kext sends. WindowServer completes
every transaction through them on the lane.

The bundle presents a drawable when its
command buffer is scheduled, as Metal does (`guest/bundle/src/RgfxCommandObjects.mm`);
what an app then sees of it, its presented handlers, `presentedTime` and
`nextDrawable`'s pacing, `guest/bundle/tools/present_probe.m` measures on a
guest and on a Mac alike.

**Boot display.** The device's option ROM gives firmware a GOP framebuffer in
BAR2, and the kext takes the display over when it starts. At its start, before
IOFramebuffer moves the console onto it, `ReimsGraphics` records the boot
framebuffer the platform expert's console info names as its
`RgfxBootFramebuffer` property (`Answered`, `Address`, `Width`, `Height`,
`RowBytes`, `Depth`; `guest/kext/src/RgfxBootConsole.hpp`), so a boot's check
reads whether the firmware gave the OS a framebuffer from the registry, long
after the kernel's message ring has wrapped: `ioreg -r -c ReimsGraphics -l |
grep RgfxBootFramebuffer`. A boot with no GOP mode has an `Address` of 0.

**The boot picture through a mode set.** The firmware's framebuffer is the
scanout's head, in the size the display had as the firmware started. The first
mode of an x86-64 guest is set as WindowServer opens the framebuffer
(`enableController`), and has the size the display has by then: another one
where the window was resized or maximized meanwhile. The display would then read
the logo and progress bar with rows of another length, as stripes, until the
first frame of the desktop: IOFramebuffer draws nothing over a black boot's
picture (read from IOGraphics' open source). So a mode with other rows moves the
picture (`guest/kext/src/RgfxBootPicture.hpp`): the kext copies it out of the
scanout, at the size and place the window showed it at (its rule for a boot mode,
reims-vgpu-window's `geometry::fit`), blanks the scanout, sends `SET_SCANOUT`,
and copies the picture back. The display reads the picture, black, and the
picture again. So does a mode WindowServer sets before it draws. Nothing else
draws meanwhile, as IOFramebuffer has the kernel's console let go of the screen
before the open, and gives it the new rows after. So a verbose boot's text is
whole up to its last line, and the kernel writes none after the open (filmed on
macOS 26.7.2); a panic's message in the few seconds from there to WindowServer's
first frame was not seen. The first present of a surface ends this: the picture
under it is blanked (`clearBootScreen`). The option ROM can't follow the window
instead: macOS takes its one mode and framebuffer before the kernel starts.

An arm64 guest's display starts, and sets its mode, long before WindowServer,
and no one takes the screen from the kernel's console then, whose rows stay the
boot arguments'. Its kext moves nothing: while the display shows the boot screen
it keeps a mode with other rows to itself (`holdScanout`), so picture and
console stay whole, and sends the `SET_SCANOUT` once the display shows a surface
(`clearBootScreen`). Nothing but that console draws in an arm64 guest's scanout:
WindowServer's frames are its swaps' surfaces, on the accelerator and in software
alike, so a guest that shows none needs no other rows.

WindowServer asks an arm64 guest's display, as it starts, for the surface it
shows (`get_displayed_surface`, layer 0). At its first start since the boot it
does not read the display's own configuration until later, and begins in the
first mode of its list that has the timing set. The list goes up by width, so at
1920x1080 that is 960x540 at 2x. But where the surface is as large as the right
mode's pixels it takes that mode at once, and shows the surface until the login
window does (read from SkyLight and QuartzCore of macOS 27.0.1). The class knows
only its swaps' surfaces, and answers that there is none: WindowServer's own
boot screen was then drawn at 2x, twice as large, for some seconds of each boot.
So until the display first shows a surface, the kext answers with the boot
screen, copied to a surface of the mode's size (`copyBootSurface`). macOS 14
still draws its boot screen at 2x at a display's very first start: it sets no
mode then where it has none saved for the display (measured on 14.6.1). And
where the user chose a size of other pixels than the display starts with, the
surface isn't as large as the chosen mode, and WindowServer begins at 2x as
before (measured on 27.3).

**QEMU's console.** `reims-graphics-pci`'s QEMU console carries the window's
input, and shows what the display shows: at each of its updates the device asks
the library for the display's frame (`rvg_graphics_device_display_frame_at`), the
scanout or the presented IOSurface through the display's colour, drawn as the
window draws it into a texture of the display's mode, so QEMU's own displays and
a QMP `screendump` see what the guest shows (docs/qemu.md, "The reims-graphics
device").

## Multiple displays

Status: the host's side and both kexts are built (the owner's decision
of 2026-11-15: several displays on this device, each in a window of its own,
on x86-64 macOS 11 to 26 and arm64 macOS from 14). The wire's definitions are
in `wire.rs` (`RGFX_FEATURE_MULTI_DISPLAY`, `RGFX_DISPLAYS_MAX`,
`RGFX_SCANOUT_ROOM_ALIGN`, `RGFX_SCANOUT_STRIDE_ALIGN`); a host of two
displays or more offers the feature, the x86-64 kext takes it, and the arm64e
kext takes it where the firmware placed a node for each display, which our
configuration asks of Ambrosia 0.1.3 or later (A1); reims-ctl sets the count.
The pointer crossing and a drag across displays from Linux's windows are built
on x86-64 (`POINTER_OVER` and `DISPLAY_BOUNDS`, below) and on arm64 (A3).

**A device of one display is what it was.** A device has 1 to
`RGFX_DISPLAYS_MAX` (4) displays, 1 by default, fixed when it is made. With
one, everything the guest and the host observe stays as before this section:
the registers (`FEATURES_HI` offers no new bit), every message and event,
`DISPLAYS` with display 0 alone, the scanout's room and the modes offered, the
C API's results and callbacks, QEMU's one console and its properties, the
window and its register (`crates/reims-vgpu-window/features.md`), and the
option ROM's bytes. Each lane holds that line with the tests that hold it
today, unchanged, and with a one-display boot that logs the feature words a
boot before the change logged (`RgfxFeaturesOffered`, `RgfxFeaturesWanted`,
`RgfxFeaturesTaken`).

**How the guest learns the count.** By `MULTI_DISPLAY` (feature bit 48,
`FEATURES_HI` bit 16), which the host offers only on a device of two displays
or more. A guest that takes it, as it takes any bit ("Negotiated features"),
is answered `DISPLAYS` with every display, ids 0 to count − 1, each connected
(each connected or not where it took `DISPLAY_CONNECT` too, below), and gets
each display's events. One that does not (the option ROM, Ambrosia's
module under Ambrosia's interface revision 1, a kext built before the bit, the
arm64e kext where the firmware placed display 0's node alone) is answered
display 0 alone, as by a device of one display: its
commands for another display are refused `NO_DISPLAY`, as now, and the host
sends it no `VBLANK` or `DISPLAY_CHANGED` of another display, since today's
framebuffer reads neither event's display (`ReimsGraphics.cpp`, the completion
ring's service). No register is added: the kext reads `DISPLAYS` in its start,
before it registers a framebuffer, which is the first point the count is
needed. A reset clears the take, as it clears every bit's.

**Displays plugged in and out (`DISPLAY_CONNECT`, x86-64 guests).** On an
arm64 guest, and on a device made without a connected state, the count is
fixed and every display is connected from the device's start to its end: an
arm64 guest's processes count their displays once each, from device-tree nodes
the firmware placed before the kernel started ("The arm64e kext", below), so a
display added later reaches no running WindowServer. A device made with a
connected state (the C API's `connected_displays`, QEMU's `connected`
property, a mask of the displays plugged in; reims-ctl gives every x86-64 VM
on reims-vgpu four displays, its own count of them plugged in at the start)
offers `FEATURES_EXT` bit 4, `DISPLAY_CONNECT`, and the host plugs its
displays 1 to 3 in and out while it runs (`rvg_graphics_device_set_display_connected`,
`reims-ctl displays NAME --connect N`, `--disconnect N`). Display 0 is always
plugged in.
- **What the guest sees.** A guest that takes the bit beside
  `MULTI_DISPLAY` is answered `DISPLAYS` with every display from its start,
  each `connected` 1 or 0, a display unplugged keeping the modes it was last
  told. A plug or an unplug is told with a `DISPLAY_CHANGED` of the display at
  its next refresh, after which `GET_DISPLAYS` answers the new state; the
  x86-64 kext reports the change as a connection change of that display's
  framebuffer, and WindowServer adds or drops the display. A command naming a
  display unplugged is carried out as for one plugged in, since the guest may
  send it before it learns of the change, but a display unplugged raises no
  `VBLANK`, whatever `SET_VBLANK` set, as a panel that is not there has no
  vblank, and is refreshed only to tell its change and to answer its presents:
  its refresh thread then waits with no timer until a plug or a present of the
  display wakes it. A guest that does not take the bit
  (a kext built before it, the option ROM, the arm64e kext, which never takes
  it) sees display 0 alone, as on a device of one display.
- **The scanouts' BAR.** Display 0's scanout room is the whole of
  `RGFX_SCANOUT_SPAN`, as on a device of one display, so the accelerator's
  blocks keep their room, and displays 1 to 3 scan out in a BAR of their own,
  BAR 5: 256 MiB, 32-bit and prefetchable, three rooms of `RGFX_SCANOUTS_ROOM`
  (85.3 MiB: 6016 × 3384 fits, 7680 × 4320 does not), named in every message by
  region offset `RGFX_SCANOUTS_OFFSET` (1 GiB) on. No room depends on which
  displays are plugged in. x86-64 macOS 11.7.11 and 26.7.2 under OVMF place
  the BAR at 0x8000_0000, beside BAR 2 (measured on a Linux host with an RTX
  3090). The host maps the BAR's memory only from the guest's take of the bit
  to its write without it or a reset, so a guest that never takes the bit
  never has memory there; the x86-64 kext takes the bit only where BAR 5 maps
  the whole span, and touches the BAR only after the take. The memory stays
  the device's from the first take to its end: on Windows it is committed at
  the take, and on Linux each page is backed as the guest first writes it.
  The kext writes a display's room only once the display was plugged in (its
  zeros for a new WindowServer included, `RgfxRoomWrites`), so a display
  never plugged in costs no host memory, and one that was plugged in keeps
  about 85 MiB of host memory until the VM stops. Measured on macOS 26.7.2 on
  a Linux host with an RTX 3090: none of the 256 MiB backed with one display
  plugged in, across a logout too; one room, 85.3 MiB, after a logout with
  display 1 plugged in, and no more after it was unplugged and another
  logout.
- **Snapshots.** A device snapshot (a VM's suspend) carries which displays are
  plugged in, and BAR 5's bytes from the first time one after display 0 was
  plugged in while the guest held BAR 5, as its room may hold the guest's
  writes. A load plugs each display in or out as it was, whatever the VM was
  started with, opens BAR 5 where the guest held it and opens the windows of
  the displays plugged in. It refuses a snapshot of a device with another
  count of displays, or whose displays have a connected state where this one's
  have none. A device made to load one (`loads_snapshot`) takes no GPU memory,
  opens no window and draws no read before the load has taken every block of
  the guest's again: some drivers (Intel's) pick the addresses of all of them
  from one range, so anything taken first may lie at one the guest holds.
- **The controllers.** IOGraphics makes one controller of the framebuffers that
  publish one `IOFBDependentID`. Without the bit, every display's framebuffer is
  the device's controller's, at its display's index. A kext that took the bit
  makes each display's framebuffer a controller of its own (its own registry ID
  at index 0), so that a plug or an unplug of one display leaves the others'
  `IODisplayConnect` as it was (`RgfxDisplayTable.hpp`, `rgfxDependentOf`).
  With one controller, display 0's `IODisplayConnect` was made anew at each
  plug and unplug of display 1, and display 0's flips stopped for 1.1 to 1.2 s
  each time (measured on macOS 26.7.2 on a Linux host with an RTX 3090).
- **The other displays at a plug.** Plugging a display in or out pauses the
  other displays for about 1.2 s: display 0's frames stopped for 1.13 to
  1.21 s on macOS 26.7.2 and 1.11 to 1.17 s on macOS 11.7.11, with no black
  frame and no mode change (measured on a Linux host with an RTX 3090).
  WindowServer sends display 0 no frame in that time: its log shows it
  waiting 1 s after the connection change, then reconfiguring its displays,
  and display 0's frames come again as the reconfiguration ends. Each frame the
  device was sent around the pause was shown within a few milliseconds.
- **The windows.** A window opens only for a display plugged in: display 0's
  at the VM's start, and each other's at the guest's take of the bit, not at
  the start, so a guest whose kext never takes it (one built before it) shows
  display 0's window alone. A plug opens the display's window as the take
  would. A plug while the guest has not taken the bit, before its kext starts
  or with a kext from before it, is refused and opens no window, as the guest
  would not see the display: QEMU's `connected` set fails, its read-only
  `display-changes` property answers whether the guest has taken the bit, and
  `reims-ctl displays` reads it first and says why in one line. An unplug
  closes the window without asking anything, and the windows stay open across
  a restart of the guest (`crates/reims-vgpu-window/features.md`).
- **A known cosmetic difference.** macOS takes every display of the device for
  a built-in one: System Settings' Displays names each "Built-in Display", and
  System Information lists each with Connection Type Internal (seen on macOS
  26.7.2; System Information's line on 11.7.11 too). Marking displays 1 to 3
  external is a later item.
- **macOS 11's windows at an unplug.** Where the windows on a display go when
  it is unplugged is measured on macOS 26.7.2 alone, where they moved to
  display 0 and back at the replug; on macOS 11 it is not measured.

**Messages name their display.** Each display message carries the display's
id already: `SET_SCANOUT`, `SET_CURSOR`, `MOVE_CURSOR`, `SET_VBLANK`,
`SET_DISPLAY_POWER`, `SET_DISPLAY_RATE`, `PRESENT_SURFACE`, `DISPLAY_COLOR`,
`DISPLAY_CHANGED` and `VBLANK`. Display 0 keeps today's encoding exactly, and display i's id is i, so
no layout changes and `VERSION` stays 2. An id at or past the count is
refused `NO_DISPLAY` (a `DISPLAY_COLOR` dropped and logged, as now). Each
display has its own:
- **scanout**, in a room of its own (below);
- **modes**: those today's rule ("Display", above) gives, from its own
  window: first the window's pixels, the width rounded down to a multiple of 16
  and the height to even, at the refresh rate of the window's screen, with that
  screen's scale where the guest took `DISPLAY_SCALE`, then its smaller modes.
  A resize of window i, or its move to a screen of another scale, sends
  `DISPLAY_CHANGED` of display i. Without windows every display offers
  1920 × 1080 at 60 Hz first;
- **`VBLANK`s**, while the guest has them on for it, at each refresh of its
  window's screen, or at the rate the guest set for it (`SET_DISPLAY_RATE`), stamped on a grid of its own, their count numbering its ticks from 0 at a reset ("Refresh times");
  one dropped for want of room counts as `vblank-dropped`, as now;
- **presents and colour**: `PRESENT_SURFACE` and `DISPLAY_COLOR` of display i
  show and colour display i alone, and a present is answered at the refresh of
  display i that shows it. A block's release waits until no display reads a
  surface's texture over the block: a display that shows a cached surface's
  texture over it shows a copy of its own in its place, made once the block's
  writers have finished, until the guest's next present, and the release is
  answered once the copy shows and the texture over the block is let go of;
  an uncached surface's is read until the display's next present;
- **cursor**: `SET_CURSOR` and `MOVE_CURSOR` of display i set and move display
  i's (its image below);
- **panel**: `SET_DISPLAY_POWER` of display i turns display i's panel off and
  on;
- across a reset, as display 0 now: its scanout kept, its cursor image gone,
  its panel on.

**The scanout's rooms.** The scanout's room, `RGFX_SCANOUT_SPAN` (128 MiB) at
`RGFX_ALLOCATIONS_OFFSET`, is split evenly among the displays: each room is
`RGFX_SCANOUT_SPAN / count` rounded down to a multiple of
`RGFX_SCANOUT_ROOM_ALIGN` (64 KiB), display i's from
`RGFX_ALLOCATIONS_OFFSET + i × room`. That is 128 MiB for one display, 64 MiB
each for two, 0x2aa_0000 bytes (42.6 MiB) each for three and 32 MiB each for
four. The host refuses (`INVALID_ARGUMENT`) a display's `SET_SCANOUT` outside
its own room. Nothing else of the region moves: the accelerator's blocks start
at `RGFX_CONTEXT_ALLOCATIONS_OFFSET`, and a `BLOCK_GRANT` of a scanout, which
the device takes and our kext never sends, lies in the span, as now. Growing the
span with the count was weighed and declined: each display would take 128 MiB of
the blocks' room, about 892 MiB of the 1 GiB region with one display and 508 MiB
with four, whose last 160 MiB is WindowServer's reserve ("WindowServer's
reserve", above). On a device of more than one display the host offers each
display only modes whose rows, `width × 4` bytes rounded up to
`RGFX_SCANOUT_STRIDE_ALIGN` (256, the kexts' and the option ROM's row
alignment), fit its room `height` times: a window too large for its room is
offered first the largest mode of the window's ratio that fits, in the same
steps of 16 and 2, which the window draws as it draws any mode of other pixels
(the window crate's `geometry`), and its smaller modes follow that one. So four
displays take up to 3840 × 2160 each (31.6 MiB of 32), and two up to 5120 × 2880
each (56.3 MiB of 64). With one display the host offers what it offers today.
The option ROM and Ambrosia's module scan out display 0 at
`RGFX_ALLOCATIONS_OFFSET` in display 0's preferred mode, which the host's sizing
keeps inside display 0's room. The module, where it takes the bit (A1), also
fits its mode to display 0's share of the span, as the host splits it.

**One cursor slot.** The region keeps one cursor slot (`RGFX_CURSOR_SPAN` at
its end). The host copies a `SET_CURSOR`'s image out of the region before it
answers (`control.rs`, `set_cursor`), so the kexts set every display's image
through the one slot in turn (`RgfxCursorSlot.hpp`): it is taken from the write
into it to the command's answer, which the work loop takes. The display class
sets an image in its gate, which every swap needs, so nothing waits there for the
answer or for the ring's room. An image that finds the slot taken is kept in its
framebuffer, the newest alone, and the work loop's next pass sends it, a display
at a time in turn. A slot whose answer has not come after 5 s takes the next
image all the same. A refusal comes too late for the caller: it is logged, once a
status, and on arm64 the next swap sets the image again; IOFramebuffer draws no
cursor in software in its place.

**Interrupts.** Every display's events go on the control completion ring,
MSI-X vector 0, as now: `RGFX_MSIX_VECTORS` stays 1. Four displays at 120 Hz
send 480 `VBLANK`s a second there.

**The C API.** What is a display's names it:
- `RvgGraphicsDeviceConfig`: `display_count` (0 and 1 are one display; 2 to
  `RVG_GRAPHICS_DISPLAYS_MAX`; any other value `RVG_ERR_INVALID_ARGUMENT`), and
  `display_windows`, the window configs of displays 1 to count − 1, given
  exactly where `window` is;
- `RvgGraphicsCallbacks`: `cursor_glyph(ctx, display, glyph)`,
  `cursor_show(ctx, display, show)` and `cursor_move(ctx, display)`, called on
  the display thread, in order with every display callback;
- `rvg_graphics_device_display_frame_at(device, display, ...)` and
  `rvg_graphics_device_cursor_position(device, display)`; a display at or past
  the count is `RVG_ERR_INVALID_ARGUMENT`, and (0, 0) for the position;
- `RVG_GRAPHICS_DISPLAYS_MAX`, 4. The header gives the threads.

The Rust API mirrors it. Inside the library each display gets what display 0
has now: its `Screen` (`reims-vgpu-graphics`' `display.rs`), its
`DisplayState` and refresh grid (`device.rs`), and its window
(`WindowScreen`), presented surface, present queue, colour, read-back and
host cursor (`crates/reims-vgpu/src/graphics.rs` and `graphics/`);
`Host::present_surface`, `present_keep`, `display_color` and `refreshed` take
the display. Which threads run the displays' refreshes is free (AGENTS.md,
"What is free").

**QEMU.** `reims-graphics-pci` takes `displays`, 1 to 4 and 1 by default
(realize refuses others), makes a graphic console per display
(`qemu_graphic_console_create` with head i), shows the frames of
`rvg_graphics_device_display_frame_at` for display i on console i and gives it
display i's cursor, and
under `-display none` has the library open a window per display whose input
goes to console i. `resolution` is every window's first size, or a
comma-separated list of each display's (`2560x1440,,1920x1080` on QEMU's
line), and QMP's `screendump` with head i saves display i. With `displays` 1 nothing of QEMU's
changes.

**The pointer across displays.** Each window's pointer goes to its display's
console, in that display's pixels, and keys from every window reach the one
keyboard. A VM has one USB tablet, which reports a position in its range with
no display in it. The guest scales it over the display its cursor is on (X1,
below), so a pointer over display i's window reaches the guest's display i
once the guest's cursor is there. The device moves it there with the event
`POINTER_OVER` (0x104, `RgfxPointerOver`: display, x, y in the display's
pixels of its mode, and the buttons held):
- **The host's side.** Each window's pointer callback, on a device of two
  displays or more, first tells the device the pointer is over the window's
  display at the event's point with its buttons
  (`reims_vgpu_graphics::PointerLink::pointer_at`, wired in
  `crates/reims-vgpu/src/window.rs`), then hands the event to the host, which
  moves the tablet. So the event is in the completion ring before the tablet's
  report of the same position is queued. The device sends it where the guest
  took `POINTER_OVER` and `MULTI_DISPLAY`, the guest's cursor shows on another
  display (the display of its latest `MOVE_CURSOR` with `visible` set, display 0
  from a reset), and the guest was not already told this display while the
  cursor is on that one: once per crossing, and again only after the cursor has
  shown on another display or the pointer has been over the cursor's display
  again. A crossing the guest did not carry out is over then: kept, it left
  every later crossing onto its display untold, the tablet putting the cursor at
  the pointer's spot of the display it stayed on (15.6.1 under TCG). A crossing
  that finds the ring held, full or behind answers handed over is posted at the
  next refresh of any display, unless the pointer is over the cursor's display
  again by then. One thread at a time posts it, the window's or a refresh's, so
  the guest is told once. A reset forgets it all.
- **The image over an edge.** On an arm64 guest a cursor near the edge between
  two displays shows on both: WindowServer gives each display the part of the
  image on it, and the display not holding the hot spot a part whose hot spot is
  held to the image's column (or row) at that edge. The device takes such a
  `MOVE_CURSOR` as where the cursor is only while the display the cursor is on
  hides it, or where that display shows the image's edge too and a crossing told
  the guest the pointer is over this one (`Shared::cursor_shown_on`); taken as a
  move of the cursor, it kept the next crossing from being told.
- **The crossing's hold.** Until the guest's cursor shows on the new display,
  the tablet would scale a position over the display the cursor left, and a
  position sent then lands at its mirror there. So once a crossing is told, the
  window's positions for that display are held (`pointer_at` answers false, and
  the window does not hand them to the host) until the guest's `MOVE_CURSOR`
  shows its cursor on that display, for at most `CROSSING_HOLD_NS`, a second. A
  position whose buttons changed always goes on: no click or release is held or
  lost. A game's lock, which drives the guest's mouse instead ("A pointer for
  games"), is not held.
- **A crossing no cursor shows.** macOS hides the cursor on every display for as
  long as it records or shares the screen ("A pointer for games", the hidden
  cursor's place), so no `MOVE_CURSOR` shows where a `POINTER_OVER` took it. For
  a guest that reports its hidden cursor's places (the x86-64 kext), while it
  hides the cursor on every display in a hide that is no game's, a crossing is
  carried out once its `POINTER_OVER` is posted (`Pointer::crossed_hidden`). A
  game's hide, and a guest that reports no hidden places (the arm64e kext), keep
  the hold until the cursor shows, or the second.
- **With no window's pointer.** A host's program that moves the tablet itself, as
  `reims-ctl click` does over QMP, has the cursor brought to a display first
  (`Device::bring_cursor`, QEMU's `cursor-display` property): the guest is sent
  a `POINTER_OVER` of the display's middle at each ask, and the program sends
  the tablet's position once `Device::cursor_display` names that display.
- **The x86-64 kext.** On the event, display 0's framebuffer takes the
  display's mode and its rectangle in WindowServer's global space (the
  second of the two rectangles its framebuffer's `getBoundingRect` points
  to, the one IOHIDSystem keeps as the display's desktop rectangle:
  `RgfxDisplayBounds.hpp`), places the
  pixel in that rectangle, scaled from the mode's pixels to the rectangle's
  size, and on a thread call posts IOHIDSystem's own move there:
  `IOHIDSystem::extPostEvent` with `kIOHIDSetCursorPosition`, a mouse-moved,
  or the drag of the button held (left, then right, then any other), so a
  move told while a button is held stays a drag: one after the guest moved
  its cursor to another display during a drag in a window, say
  (`ReimsGraphicsPointer.cpp`, `RgfxPointerOver.hpp`). The kext links IOHIDFamily, where IOHIDSystem
  lives on 11 to 26.
- **The arm64e kext.** The same move, IOHIDSystem's own post, which arm64's
  WindowServer follows as x86-64's does (A3, below). But no framebuffer holds
  its display's rectangle on arm64, so the kext learns where WindowServer placed
  each display from its own moves: it starts from a guess, WindowServer's
  arrangement of new displays (side by side in their order, tops at 0), and each
  post's landing, the `MOVE_CURSOR` that shows the cursor on the display aimed
  at, confirms or corrects the rectangle the post was placed by. A crossing
  posts at most four times, first by the rectangle held, then beside each other
  display in turn, until the cursor lands on its display; past that the cursor
  stays where it is, counted in `RgfxCrossingsMissed`. Each confirmed rectangle
  is told to the host in `DISPLAY_BOUNDS`, as the x86-64 kext tells its own ("A
  drag across displays", below). What is no landing, a landing that comes late,
  and how a place is learned: `guest/kext/src/RgfxDisplayPlaces.hpp`.
- **Compatibility.** The device sends `POINTER_OVER` only to a guest that
  took its own feature bit, `POINTER_OVER` (49), not to every taker of
  `MULTI_DISPLAY`: a kext built before this event, and the firmware drivers,
  take `MULTI_DISPLAY` without it (or will), and are never sent it. Each would drop it in any case: the kext's completion ring
  service passes over an event type it does not know (`handleEvent`'s
  default), and the option ROM's and Ambrosia's module's waits pass over every
  event but the answer they wait for.
- **A drag across displays.** A drag that begins over a window's image is
  sent to the guest past the image's edge, held at the edge
  (features.md, "Pointer"). On a Mac with two displays, a window
  dragged past the edge where the displays meet goes on onto the other one.
  The host's two windows may sit anywhere on its desktop, on one screen or
  two, in any order, so the host cannot hand the pointer from one window to
  the other by where they lie: what decides is the guest's arrangement
  (System Settings, Displays, Arrange). And Wayland lets no client warp the
  pointer into another window or know where its windows lie, so the drag
  cannot move the host's pointer across either. The drag goes on in the
  guest's desktop instead:
  - **The guest's arrangement.** The x86-64 kext, where it took
    `DISPLAY_BOUNDS`, `POINTER_OVER` and `MULTI_DISPLAY`, posts
    `DISPLAY_BOUNDS` (9, `RgfxDisplayBounds`) with each driven display's
    rectangle in WindowServer's global space (the second rectangle its
    framebuffer's `getBoundingRect` points to, the display's
    `CGDisplayBounds` in points: at 1x as lane ptrcross measured, and on a
    HiDPI display as the crossing below measured), after each move of the
    cursor, for each display
    whose rectangle differs from the one last told (`RgfxDisplayBounds.hpp`,
    `ReimsGraphics::tellBounds`), and forgets them at each start. So a
    rearrangement reaches the host with the cursor's next move. The arm64e
    kext posts the rectangles its own moves of the cursor confirmed, after
    each move where one changed ("The arm64e kext", above). The device
    keeps the latest of each display until a reset; it drops a rectangle of
    no area or of a display the guest does not see.
  - **Leaving the image.** The window, in a drag (a button the guest was told is
    down), with its pointer moving toward an image edge and within 32 points of
    it (`beyond::REACH`), asks the device whether a display meets the display's
    edge there: a point half a pixel past it lies in another display's rectangle
    (`PointerLink::adjoins`). Not at the edge alone: KWin keeps a confined
    pointer where it was when a move would take it out of the region, so a push
    stops short of the edge by up to a move's length (measured on KWin at a
    scale of 1.9: a mouse pushed left at about 5 points a move stopped 2.6
    points short of the edge and stayed there, and a pointer that had to come
    within a point of the edge never left). Where one does, the pointer leaves:
    the window locks the host's pointer where it is (SDL's relative mode: on
    Wayland the compositor's `zwp_locked_pointer_v1`, its motion from
    `zwp_relative_pointer_v1`, at the desktop's own acceleration,
    `SDL_MOUSE_RELATIVE_SYSTEM_SCALE`), and each motion, scaled to the display's
    pixels, moves the pointer in the guest's desktop from where it left
    (`PointerLink::away_moved`), points per pixel by the display's rectangle
    over its scanout, so the guest's cursor crosses at the edge itself.
  - **Where it lands.** A point the rectangle of a display holds goes onto
    that display; one no rectangle holds slides along the edge it met where
    the move across or down alone lands on another display, else is held at
    the display's own edge, as a Mac holds its cursor where no display meets
    it (`device/desktop.rs`). Each position goes to its display's own window,
    which tells the device and hands it to the host as its own pointer's
    (`Window::pointer_from_beyond`, the bridge in
    `crates/reims-vgpu/src/window.rs`): the crossing and its hold are the
    window's own pointer's, the buttons held make the kext's move a drag, and
    that window draws the guest's cursor, as no pointer of its own moves it.
  - **Coming back.** A position back on the window's own display, out of
    reach of the shared edge, ends it: the window lets the host's pointer go at the
    guest's cursor's place in its image, and the pointer is the window's
    again. The drag's last button up lets the host's pointer go where it
    is, moved nowhere, and the guest's cursor stays where the drag left it
    (`Hold::Free`, `Beyond::dropped`). The release chord (Ctrl+Alt+Super,
    Ctrl+Alt+Win on Windows), losing the keyboard or the window's end let
    the host's pointer go where it was held. Buttons
    pressed and released while away go to the display the pointer is on.
  - **Compatibility.** A guest that did not take `DISPLAY_BOUNDS` (a kext
    built before it), or told no rectangles (the arm64e kext before the
    cursor went to the display past the edge), keeps the pointer held at the
    image's edge, as before; so does a compositor that
    refuses the lock. The macOS window keeps it so too: the logic is the
    window crate's, free of the OS (`beyond.rs`), and the SDL window on Linux
    and Windows drives it; on macOS a drag stays on its display
    (features.md). A device of one display offers no bit and sends nothing
    new.
  - **What QEMU sees.** Nothing new: each position is window k's pointer
    callback, which QEMU scales over console k by the width and height it
    gives, and the buttons are the one tablet's.
  - **Walked** on x86-64 macOS 26.7.2, 15.8.2 and 11.7.11 at two displays, with
    KWin on Wayland at a scale of 2.1, and on 26.6.1 at a scale of 1.9. A Finder
    window's title bar, pressed in display 0's window and pushed with a mouse
    past the edge display 1 meets, went onto display 1, the cursor and the
    window, and back again, both with display 1 right of display 0 and,
    rearranged in the guest, left of it. The uncaptured crossings landed where
    the pointer was, and the guest's cursor showed on the new display 126 to 744
    us after its `POINTER_OVER` (medians 267 to 358 us a walk), well inside the
    hold.

**The windows.** One window per display, as the window crate already makes
them (`Window::new(config, port, title(port))`, `screens::screen_for_port`):
display i's is port i's, titled "Reims vGPU (port i)", opened on host screen i
or the main screen (`REIMS_VGPU_WINDOW_SCREENS` picks), and cascaded where two
share a screen. In features.md:
- each window keeps the entries of "The picture", "Matching the host's
  screen", "Borderless", "Pointer", "Keyboard", "The keyboard and the
  pointer", "Scrolling" and "Cursor" for its own display ("Pointer"'s first
  entry, the guest's pointer under the host's, waits on X1 for displays 1 and
  up). The pointer moves from one display's window into another's freely; a
  drag stays on its own window's image, held at the edge, but on Linux and
  Windows one pushed past an edge where the guest placed another display goes
  on there ("A drag across displays");
- "The VM is an app", the switches and "Leaving" (closing any window powers the
  VM off) are the process's;
- the entries written for several windows were never walked with a second
  display driven, since apple-gfx's guests drove port 0 alone (docs/qemu.md):
  one window per guest display, the port in the title, display i on screen i,
  the cascade, the screens changing, and on Linux the cursor set only by the
  window the pointer is in (`manual (a VM with two displays)`);
- new entries, in a commit of their own: each window offers its display its
  own mode, rate and scale; a window whose display the guest does not drive
  shows black; and the pointer's, which `POINTER_OVER` gives each window
  (features.md, "Pointer").

**The x86-64 kext.** `ReimsGraphics` stays the device's driver and display
0's IOFramebuffer. Where it took `MULTI_DISPLAY` and `DISPLAYS` lists more
displays, its start makes an IOFramebuffer of the kext's for each display from
1 (a head), attached to the PCI device as display 0's is and registered after
it, each with:
- its own connection, mode list (`RgfxDisplayModes.hpp`), timings, EDID (its
  serial is the display's already, `rgfxDisplaySerial`), cursor, vblank and
  connect interrupts, and server connection's scanout owner;
- `IOFBDependentID` display 0's registry ID and `IOFBDependentIndex` i, as
  IOGraphics groups one GPU's framebuffers, `IOAccelTypes` the one
  accelerator, and `IOAccelIndex` i, the display's pipe of it, as a Mac's GPU
  numbers its framebuffers (measured on a MacBook Pro 2019 on macOS 26.7.1:
  its Radeon Pro 5300M's five framebuffers have `IOAccelIndex` 0 to 4, each
  its `IOFBDependentIndex`; with `IOAccelIndex` 0 on both, a guest's
  `system_profiler` listed one display);
- its aperture and VRAM range in display i's room (`scanoutLimit` per
  display);
- its commands posted on display 0's control ring under its lock, naming
  display i; the work loop hands display i's `VBLANK` and `DISPLAY_CHANGED` to
  framebuffer i.
The device control (`RgfxDeviceControl`, the AGDC) lists every display's
framebuffer in its attribute 0x980 and answers 0x925, 0x711 and 0x986 for each
display by its index (`RgfxAgdcDisplays.hpp`): IOPresentment builds a
framebuffer's display pipe only where 0x980 lists it, and CoreDisplay shows
nothing on a framebuffer without one (macOS 26.7.1;
measured on 26.7.2: with display 0
alone listed, display 1 stayed black, WindowServer logging "Unable to find
display pipe for IOFB service"). With one display the control answers as it did
before (`tests/agdc_displays_test.cpp`). Each display pipe client works on the
framebuffer whose index IOPresentment associates it with, the framebuffer's
index in 0x980's list (X3). `DisplayPortCount` is the count where the bit was
taken (X4). The x86-64 build carries the bit (`kRgfxCarriedFeatures`) only once
all of this lands, and the arm64e build once its own lane lands.

**The arm64e kext.** `ReimsGraphics` stays display 0's IOMobileFramebuffer, on
`/arm-io/reims-display0`, and each display i from 1 gets a head of the same
class, as on x86-64, attached to the PCI device and started by display 0's
start: an IOMobileFramebuffer service of its own on the node
`/arm-io/reims-display<i>` the firmware placed, with its own attributes
(`IOMFBUUID` and `DisplayAttributes` carry the display's serial), timings, swaps
(layer 0 its surface, layer 1 its cursor, `RgfxMobileCursor.hpp`), `VBLANK`s and
republished modes (`ReimsGraphicsMobile.cpp`). The kext takes the bit only where
the firmware placed a node for display 1 as well as display 0
(`RgfxFeatures.hpp`), and only displays with a node get a framebuffer
(`rgfxFramebuffersOf`), since a process expects a service for each node it
counts and the nodes are counted before the kext loads (A2). With display 0's
node alone the kext writes the feature word it wrote before the bit and drives
display 0 alone. The services register together (A2): the class's start
registers its service as it ends, so the arm64e class overrides
`registerService` (a Graft synthesized override, `graft-arm64e.json`), and
display 0's start holds each display's registration while it starts the heads,
then registers them back to back, display 0's first (`RgfxRegisterHold.hpp`). A
head that fails to start, or a hold past 10 seconds, ends the hold at once, so
display 0's service always registers; with one display nothing is held. Back to
back is not enough on its own: each registration matches on a thread of its own,
so a process can read the first service and find no other before the second's
notification comes (arm64 15.6.1 under TCG: its WindowServer took one of two
services and gave up on the other after its one batch). So the release registers
the services on a thread call and opens a window until each has matched or 5
seconds have passed. In the window a process's read of a key the framework reads
of each service it takes before it asks for the next (`dfr`, `AppleTV` and
`external`) waits until the next display's service has matched, so it is in the
process's batch by the time the process asks for it. The arm64e class overrides
`copyProperty(const char *)` for it, the overload a process's property read asks
first (14.6.1 and 27.0.1). The kernel's own reads never wait, nor does a read of
any other key; the hold and the window together end well inside the process's 30
seconds. The window opens only where heads started, at two displays or more.

The window also keeps the displays' order. A process's notification hands it the
services waiting for it last first (27.0.1), and the first service a process
takes is its main display, the one with the menu bar and the Dock, at the left.
With both services waiting, an arm64 15.6.1 guest took display 1's first in one
of two boots. So the release registers one display at a time: the next display's
service registers only once a process has read one of those keys of the one
before, or the window's deadline has passed. A process waiting for the services
then finds them one at a time, in display order, and display 0 is its main
display, as on x86-64.

The window rests on the order in which WindowServer reads those keys: of each
service it takes, before it asks for the next. That order holds for
27.0.1's framework; for 14.6.1's it is not established, beyond what
WindowServer logs. A release
whose framework reads none of the three keys before it asks for the next
service gets nothing from the window: it can take fewer services than it
counted nodes in its one batch, and then drives those displays and leaves the
others black. It never hangs, as each read waits only until the window's
deadline, and the hold and the window end inside the 30 seconds. So a new
release's boot at two displays checks the desktop on every head, and that
display 0 is the main display.

*Displays that come after WindowServer's wait.* The 30 seconds run from
WindowServer's start, not from the kext's. macOS registers the kexts of the
auxiliary collection, ours among them, only once its `kernelmanagerd` asks for
them, after checks of its own, and under TCG those can take longer than the
wait: in an arm64 14.6.1 boot whose log was read they took 49 seconds, and the
collection was added 5 seconds after WindowServer had logged `Timeout: expect: 2
current: 0` and gone on without a display. Under HVF the same checks took 1.6
seconds. A WindowServer that gave up takes no display that comes later, so the
guest ran on with its displays black. One display has the same limit as two.

The GPU has such a limit as well. In a 26.6.2 boot under TCG whose
WindowServer had given up on the displays, it then logged `Metal device
initially absent.`, and 30 seconds later `No suitable Metal devices present
after 30 seconds.`, and ended itself (SIGABRT) half a minute after that, about
the time the kexts came. launchd started it again. A login that macOS had begun
by itself is lost when WindowServer goes under it, whichever way it goes, and
the guest then stands at the login window.

So reims-ctl has Ambrosia (0.1.6 or later) mark our three kexts `Early`: it
names them in the kernel collection's list of kexts, and the kernel
registers them with its own, before user space, from where it has mapped the
auxiliary collection already. The displays' services and the accelerator are
then there before WindowServer starts. The three go together: the accelerator
settles for the boot as WindowServer opens a display, and waits only 5 seconds
for RgfxGate's pass, so a display that came early with RgfxGate late would
leave the guest without its GPU. The Wi-Fi card's drivers keep their place.

An early start also keeps Graft clear of the memory it reads. On arm64 the
kernel frees its collection's `__LINKEDIT`, which holds the symbol names Graft
copies, before it starts any kext (`OSKextRemoveKextBootstrap`, before
`StartIOKitMatching`: read in XNU 10063.141.1, 11417.140.69 and 12377.121.6,
macOS 14's, 15's and 26's). The pages stay mapped, and the kernel takes them
last of all its free ones, so the names stand until the guest has used up its
other memory. A kext that starts after user space can lose them: Graft then
refuses to start, `_IOLog` missing, and the guest has no graphics driver.
Early, it starts while the kernel matches its own drivers, with nearly all of
the memory unused: 0.13 s after the kernel's first line and before the first
process, in six starts of 27.3 under HVF, where without `Early` it started 1.4
to 1.7 s after WindowServer in three.

Where the kexts do come late, the kext gives WindowServer a second start
(`RgfxLateDisplays.hpp`, arm64e alone). Before any display's service
registers, display 0's start notes the process named WindowServer that already
runs, and 31 seconds after the registrations it looks once: a wait begun
before them is over by then. It ends the noted process, which launchd starts
again, only where no process has a display's service open and the noted one has
opened the accelerator. A WindowServer that has its displays opens them
before the accelerator (14.6.1: by 0.3 seconds), so one with the
accelerator alone has given up on them; and the accelerator's client is where
the process is known to be macOS's own, by its name and an entitlement only
Apple grants. Where the noted process has opened neither yet, the kext looks
again every 5 seconds, for two minutes. A WindowServer that starts after the
registrations finds the services and is never ended, and at most one is ended
a boot, with one line in the kernel's log. The signal is `proc_signal`, of the
kernel's public interface.

What the user gets is the login window in place of a black screen. In a 14.6.1
boot under TCG at two displays the kext started 72 seconds after QEMU and ended
WindowServer about 31 seconds after its displays had registered; both displays
drew from 156 seconds on, and pointer and keyboard worked once the password was
typed. Under HVF, 14.6.1 at two displays and 27.0.1 at one had their displays
from the start, and nothing was ended.

That second start loses the automatic login, which is why it is no longer what
an emulated guest relies on: that login
had begun under the first WindowServer, the second one exited by itself as
loginwindow went on with it, and loginwindow then logged the session out and
started afresh. Someone who used that boot through screen sharing alone in its
first half minute loses the apps they had open: the kext has no public way to
tell a session in use from one nobody sees. The new WindowServer takes the
services as they are, not in the window's order, so at two displays display 1
was the main one in both such boots seen.

**The option ROM** drives display 0 alone, unchanged: it takes no feature, so
it sees one display, and its GOP framebuffer lies in display 0's room. Its
bytes do not change. Displays 1 and up show black until the kext drives them.
Ambrosia's module likewise brings up display 0 alone; under Ambrosia's
interface revision 2 it takes the bit only to count the displays for
Ambrosia's nodes (A1).

**reims-ctl.** A VM's `[display]` takes `count`, 1 to 4, saved only above 1,
so a one-display VM's file is unchanged. It is the key reims-ctl saved for
apple-gfx's display ports (1 to 8), which it reads past since apple-gfx was
dropped (`crates/reims-ctl/src/vm.rs`, `apple_gfx_s_settings_are_read_past`):
such a VM's count comes back, one above 4 read as 4. The QEMU command gives
`reims-graphics-pci` `displays=N` only above 1, as it gives `resolution` only
where it is not the device's own, since a QEMU built before the property
refuses it. `borderless` is every window's, and `resolution` one size for
every window or one for each, comma-separated, which reims-ctl refuses for
another count of sizes than the displays. The VM form of
the terminal UI has a Displays field beside Resolution, shown on reims-vgpu and
hidden on VMware SVGA, which has one display; `create` and `set` take
`--displays N`; a VM's summary says how many windows it opens. The terminal
viewer shows display 0, the head its screendumps name.

**What the guests do**, each **measured** before it was built on. The code and
docs cite these by their labels:
- **X1, the pointer.** With two displays macOS scales the USB tablet's range over
  the display the cursor is on, neither the box around the displays nor the main
  display alone, on x86-64 11.7.11 to 26.7.2. So the tablet reaches display i
  once the cursor is there and never carries it across: the kext moves it, on
  `POINTER_OVER`.
  - From the kernel `IOHIDSystem::extPostEvent` of a mouse-moved with
    `kIOHIDSetCursorPosition` moves the cursor and the tablet follows it.
    `extSetMouseLocation` answers success and moves nothing, and a process's
    `IOHIDSetMouseLocation` and `IOHIDPostEvent` are refused.
  - The point is in the desktop's points, a HiDPI display's too, from the
    rectangle IOHIDSystem keeps for each display (`RgfxDisplayBounds.hpp`).
  - IOHIDSystem's class lives in IOHIDFamily on those releases: a kext naming
    `com.apple.iokit.IOHIDSystem` as a library is not injected, one naming
    `com.apple.iokit.IOHIDFamily` is.
- **X2, the second display's connection.** macOS 11 to 26 runs two displays that
  both say they are built in (`kIOConnectionBuiltIn`), and 26.7.2 one that says it
  is external too. The two differ only in the density rule ("The display's density",
  above), which built in keeps, so the kext says every display is built in.
- **X3, the pipe's index.** WindowServer opens two pipe clients a display, which
  associate the display's index, the framebuffer's in the device control's 0x980
  list. A display that list leaves out gets no pipe client.
- **X4, `DisplayPortCount`.** No process of x86-64 26.7.2 read it of the
  accelerator, and a Mac's GPU has none. The kext states the count all the same,
  as arm64 needs it.
- **X5, WindowServer's reserve.** With four displays of 3840 × 2160 HiDPI its
  blocks peaked at 20360 KiB and 460 blocks, against the reserve's 160 MiB and
  4096 entries.
- **A1, the arm64 display nodes.** WindowServer waits up to 30 seconds for a
  service for each node it counts, so the nodes number the device's displays.
  Under Ambrosia's interface revision 2 (0.1.3 on) the module reports the count,
  and Ambrosia adds a node for each display it reports, as far as `Graphics` >
  `DisplayNode`'s list of names goes ([architecture.md](../architecture.md)
  11.5). Our configuration names four, one bundle for every count.
- **A2, the arm64 services.** IOMobileFramebuffer.framework (27.0.1) pairs
  displays with services by count alone. It takes the services registered
  already, and where it counted more, runs its run loop once, for at most 30
  seconds, and takes what that one batch of notifications brings: a service
  registered after it is never driven, so the kext registers every display's
  service together. IOMobileFramebufferLegacy's start registers the service last,
  by a virtual `registerService` a subclass can hold. 14.6.1's start does too,
  and its WindowServer logs the same steps; more of 14.6.1 is not established.
- **A3, the pointer on arm64.** It reads as X1 does (14.6.1 and 27.0.1), and
  `extPostEvent` moves the cursor there too, in 15 to 23 us, a drag as a move. A
  point past every display is held at the edge of the cursor's own. Under TCG a
  crossing's landing showed 18 to 153 ms after its `POINTER_OVER`. WindowServer
  tells the kernel nothing of where it placed each display, so the kext learns
  each one's place from its own posts' landings.

## A pointer for games

A VM's pointer is QEMU's USB tablet: absolute, a position in the display's
range. The tablet is sent over the window's image alone, and in a drag held
at the image's edge (features.md, "Pointer"). A game that hides the
cursor and turns its camera by the mouse's motion (a cursor disassociated
from the mouse, `CGAssociateMouseAndMouseCursorPosition(false)`, read
through NSEvent's or CGEvent's deltas, an event tap, or GCMouse) gets no
motion once the tablet reaches the edge: the tablet stays where it is.
So the guest gets a mouse of its own, whose motion has no edge:
- **The guest's mouse.** A guest that took `POINTER_MOTION` publishes a
  mouse: the kext's `RgfxPointerDevice` (`guest/kext/src`), an IOHIDDevice
  named "Reims vGPU Mouse" by "Reims vGPU", vendor 0x1234 and product 0x5247
  (the device's own PCI IDs), a report of five buttons,
  16-bit relative X and Y and an 8-bit wheel (`RgfxPointerMotion.hpp`), with
  no resolution of its own. IOHIDFamily's event driver makes it a mouse for
  WindowServer, NSEvent, CGEvent, event taps, GCMouse and IOHIDManager. Display
  0's driver starts it once its own start is done, only where the guest took
  the bit, so a guest without it sees no new device, and stops it at its stop.
  It has a work loop of its own, and so have the scroller and the trackpad
  ("The guest's trackpad"): IOHIDDevice handles a
  report in the gate of the device's work loop, IOService's answer to which is
  the provider's, so the display's, and the class holds that gate while a swap
  or a mode change waits for a command's answer. The thread that takes the
  answers hands the reports over too, so with the display's gate a
  `POINTER_MOTION` ahead of a `SET_CURSOR`'s answer stopped both until the
  command timed out, 5 s in which the guest showed no frame and took no input
  (measured, arm64 macOS 27.3 with a game's lock; the x86-64 classes have the
  same gates, read).
  Each `POINTER_MOTION` (0x105, `RgfxPointerMotion`) becomes one report, or
  several where its motion or wheel passes a report's range, the buttons in
  each.
- **The device.** The device tracks the guest's cursor on each display from
  `MOVE_CURSOR`'s `visible`: the cursor is hidden while no display the guest has
  moved it on shows it, counted from the hide that made it so
  (`PointerLink::cursor_hidden_for`, `None` for a guest that did not take the
  bit), or, while a `POINTER_OVER` has yet to show the cursor on the pointer's
  display, from a second after it at the earliest (`CROSSING_HIDE_NS`): the
  guest hides the cursor on the display it leaves before it shows it on the
  next, and an arm64 guest under TCG showed it there up to 491 ms after the
  `POINTER_OVER`, so that hide, counted as a game's, drove the guest's mouse in
  the middle of captured drags across displays. A window's motion
  (`PointerLink::motion`) is owed as a `POINTER_MOTION` and posted at once;
  while the completion ring is held, full or behind answers handed over, or the
  guest has yet to take 32 events of the pointer's, the owed wait in order for
  the next refresh, a motion of the same buttons joining the last owed, and a
  change of buttons, notches of the wheel after a distance and a distance after
  notches each owed after it, so all of it keeps its order; past 256 owed the
  wheel joins the moves again, and past 512 the last takes the new buttons. The
  32 count every event the pointer makes (`POINTER_MOTION`, `SCROLL`,
  `SCROLL_STEP`, `POINTER_LOOK`, `POINTER_OVER`), so a mouse that reports 1,000
  times a second leaves the 32 KiB ring's room to the answers and `VBLANK`s of a
  guest that takes nothing for a while. A reset forgets the hidden cursor and
  the owed motion.
- **A guest whose CPU is emulated** is sent motion alone at most every 4 ms
  (`MOTION_HOLD_NS`): what moves meanwhile is owed and joins, and goes with the
  first move after that, at a display's next refresh, or right before a press, a
  release or scrolling, none of which waits. macOS works through each move in
  several processes. Measured in two boots of macOS 26.6.2 under TCG on 6
  vCPUs, with the same distance a second: at 1000 moves a second as they came,
  WindowServer took 1.5 to 4.2 times the CPU time it took at 250, and the
  process of the HID drivers 2.7 to 4.2 times. With the hold, 20 s of 1000 moves
  a second went as 4,808 and 3,462 events, and both took about as much as at 250
  without it. In a third boot, ten clicks among 20 s of such motion came to a
  program up to 18 s late without the hold, and with it nine within 0.2 s and
  one after 1.7 s. macOS scales motion by the size of each report, so the camera
  may turn up to about twice as far for the same movement of a very fast mouse:
  1.7 to 2.3 times at 1000 moves a second, measured at three speeds. QEMU says
  so of its guest (`guest_cpu_emulated`); a guest on the host's own CPU is sent
  every move as it comes.
- **A guest that stands still.** The device counts how long the guest answers
  within a hide where a window asks (`PointerLink::settle`): it posts a
  `SUBMIT_ROOM` record, which the guest only has to take, looks at the ring's
  guest count at each move and at each refresh of display 0, and where the
  record is taken adds the time since it went, 20 ms of it at most, and posts
  the next, until the time asked for is reached. So a guest that stood still
  for any length has still to answer for most of that time once it goes on,
  and a guest whose display is idle, with no `VBLANK` and nothing else on the
  ring, answers as any other.
- **The window.** While it has the keyboard and the pointer is over its image, a
  hide's first move goes to the tablet, as while the guest shows its cursor.
  Once the guest's cursor has stayed hidden for 50 ms past that move, and the
  guest has answered for 50 ms since (above), the window's next move locks the
  host's pointer where it is and hands its motion to the guest's mouse in the
  device's own counts, unaccelerated, so the guest accelerates it once, as its
  mouse settings say: SDL's relative mode with `SDL_MOUSE_RELATIVE_SYSTEM_SCALE`
  0 on Linux, and on macOS `CGAssociateMouseAndMouseCursorPosition(false)` with
  the events' `kCGEventUnacceleratedPointerMovementX` and `Y`. A hide that
  outlives a move is a game's: macOS hides the cursor while text is typed until
  the mouse moves, and a guest that stands still at that move shows it only once
  it goes on. A guest that answers may take longer over it too: an emulated
  arm64 macOS 27.3 one showed the cursor up to 646 ms into a slow move of 1
  pixel each 8 ms, and up to 199 ms into a quick one. So a hide that began
  within 2 s of a key that types (no modifier, Escape or function key, and
  neither Command nor Control held) settles for 1 s, in which the pointer has to
  move and the guest to answer. macOS hides the hardware cursor as well where the
  person shakes the pointer to find it, and draws a large one into the picture:
  the arm64e kext sees the swap of a game's hide, a layer 1 without a surface
  (read, macOS 27.0.1). Measured on an arm64 macOS 27.3 guest: the hide comes at
  the shake's tenth turn, in 6 of 25 shakes, and the cursor is back 0.3 s after
  the last turn at the latest; on an x86-64 26.7.2 one none of 20 shakes hid it.
  The window therefore counts the pointer's turns, as macOS
  does (`crates/reims-vgpu-window/src/shake.rs`): a hide that began in a shake, or
  within 2 s after, settles only once the shake is over, and then for the same
  1 s. Buttons and a mouse wheel's notches go to the
  guest's mouse too. At the guest's next show of its cursor the pointer is the
  tablet's again; the release chord, losing the keyboard and closing end the
  lock as well, and so does a guest that takes nothing off the ring for 5 s
  while there is motion to take (`PointerLink::unanswered_for`), as long as a
  desktop waits before it calls a program not responding: a game that hitches or
  compiles leaves its guest's kernel taking events. The rest of that hide is the
  tablet's, as after the release chord. However a lock ends, the device forgets
  the distances it still owes (`PointerLink::end_motion`), so a guest that goes
  on does not move its cursor away from the pointer; the presses and releases
  owed still go. A button comes up by the route it went down by. How:
  `crates/reims-vgpu-window/src/game.rs`. On a device of several displays, a
  pointer gone past a shared edge ("A drag across displays") drives the guest's
  mouse from there once the guest hides its cursor.
- **The hidden cursor's place.** A hide whose cursor the tablet does not move is
  no game's. macOS hides the hardware cursor for as long as the guest's screen
  is recorded and draws the cursor into the recording itself: the framebuffer
  sees one `setCursorState(x, y, false)` and no call while the pointer moves, as
  in a game's hide. While a game hides the cursor, WindowServer keeps writing
  the hidden cursor's place into the framebuffer's shared cursor state
  (`StdFBShmem_t`'s `cursorLoc`), and the tablet's positions move it; while the
  screen is recorded, it leaves that place where the recording hid the cursor.
  Measured on x86-64 26.7.2: a game's hidden cursor, disassociated from the
  mouse, associated, warped and on a captured display, moved under the tablet; a
  system recording's stayed put while the tablet and the guest's mouse moved the
  cursor. So:
  - **The guest.** Once its mouse is up after each start, the x86-64 kext sends
    `HIDDEN_PLACES` (12, `RgfxHiddenPlaces`) with `reports` 1. On each
    `POINTER_LOOK` (0x107, `RgfxPointerLook`) it looks every 10 ms, for 150 ms
    past the last one, at the shared state of each display whose cursor the
    last `MOVE_CURSOR` of it hid, and reports each new place in a
    `MOVE_CURSOR` with `visible` 0 (`RgfxHiddenCursor.hpp`): the shared
    state's place plus the difference from it that the hide's `MOVE_CURSOR`
    had, posted under the lock `setCursorState` posts under, so no report
    follows a show it was read before. It reads nothing while the cursor
    shows, and nothing outside those looks.
  - **The device.** For a guest whose last `HIDDEN_PLACES` since its start
    said it reports them, each move of a window's pointer over the window (the
    tablet's), on a device of any number of displays
    (`PointerLink::tablet_moved`), while the guest hides its cursor on every
    display sends `POINTER_LOOK`, one every 50 ms at most, until the guest
    reports its hidden cursor at a new place: a `MOVE_CURSOR` that leaves a
    hidden cursor hidden, at another place than the last `MOVE_CURSOR` of that
    display. Until then the hide reads as none (`cursor_hidden_for` is
    `None`), so the window's pointer stays the tablet's; from then to the
    guest's next show it counts from the hide, as before, and the window's
    next move begins the settle. A show and each new hide start over. A
    `MOVE_CURSOR` that leaves a hidden cursor hidden reaches no screen
    (nothing of it shows).
  - **What it costs.** A game's hide drives the guest's mouse a move later than
    before: the first move goes to the tablet, the guest reports the hidden
    cursor where the tablet put it, and the settle counts from the next move. A
    system recording's hide never drives it: the pointer stays the tablet's,
    absolute, and crosses onto every display, each crossing carried out once its
    `POINTER_OVER` is posted ("A crossing no cursor shows", in "The pointer
    across displays"); until that, the pointer back over the display the cursor
    last showed on was told nothing, and every crossing held the positions the
    whole second. A guest that sends no `HIDDEN_PLACES` (a kext built before it,
    or the arm64e kext, whose cursor is a layer of IOMobileFramebuffer's swaps)
    is sent no `POINTER_LOOK`, and each hide of its counts as a game's as
    before; a host built before it answers the command `UNKNOWN_COMMAND`, which
    no thread of the kext waits for, and asks nothing, so the kext never looks.
    macOS hides an arm64 guest's cursor for its own recording and draws it into
    the frame, and the arm64e kext has no hidden place to report: measured on
    macOS 26 under TCG, a game's hide and the recording's both come as swaps
    whose layer 1 has no surface, at words 0,0 (two for the game, one for the
    recording), and no later swap carries layer 1 while the cursor is hidden.
    The recording's hide counts as a game's there, and the release chord stays
    the way out.
- **Compatibility.** Nothing changes on the C API, in QEMU or in reims-ctl:
  the tablet stays the guest's pointer, and the guest's mouse rides the
  device. A guest that did not take `POINTER_MOTION` (a kext built before it,
  the option ROM, Ambrosia's module) publishes no mouse and is sent no
  event, its hidden cursor drives nothing, and the window's pointer is the
  tablet's only, as before. A kext that does not know the event passes over
  it (`handleEvent`'s default).

## Scrolling

QEMU's USB tablet, an x86-64 guest's pointer, has a vertical wheel and no
sideways one: a sideways scroll of the host's never reached the guest. An
x86-64 guest's scrolling goes to its own mouse ("A pointer for games")
instead, and a wheel's notches do in an arm64 guest ("An arm64 guest" below):
- **The guest.** The kext's mouse has AC Pan (consumer page 0x0C, usage
  0x238) after its wheel, both 8-bit relative, which IOHIDEventDriver makes the
  scroll event's sideways axis (IOHIDFamily's
  `IOHIDEventDriver::handleScrollReport`). A notch either way is the tablet's
  notch field by field: line delta 1, point delta 1, not continuous, and the
  same acceleration, since the mouse declares the tablet's resolution, none (9
  notches an inch, `HIDScrollResolution`), and notches 16 ms apart scroll as far
  through both, 585 points for ten (measured, x86-64 26.7.2). Once its mouse is
  up, after each start, the kext sends `SCROLL_DEVICES` (11) naming it
  (`RGFX_SCROLL_DEVICE_WHEEL`), and hands each `SCROLL` (0x106, `RgfxScroll`) to
  it as reports of at most 127 notches each way, with the buttons its last
  `POINTER_MOTION` left held.
- **An arm64 guest.** Its tablet, vmapple's, scrolls smoothly and sideways, in
  pixels and with a gesture's phases, so a touchpad's distance goes there as the
  host has it. macOS does not accelerate that device: a notch of a wheel was 10
  pixels there however fast the wheel turned, and the guest's scrolling speed
  did nothing to it. A Mac host accelerates its wheel's lines before it sends
  them; a Linux or Windows host does not. So the arm64e kext's mouse takes the
  notches, and glides them by the wheel's pace and the guest's scrolling speed
  as the x86-64 kext's does, and it names that alone
  (`RGFX_SCROLL_DEVICE_NOTCHES`) beside its trackpad. The device sends such a
  guest a notch, whole or gliding, and the end of a glide, as `SCROLL_STEP`, and
  refuses everything else, which the window then hands the tablet: a precise
  device's distance and phases, a high-resolution wheel's parts of a notch among
  them, and the lines a Mac host accelerated (`ScrollStep::accelerated`), whose
  pace would count twice. There is no precise scroller.
- **The guest's precise scroller.** Beside the mouse the x86-64 kext starts
  "Reims vGPU Scroller" (product 0x5248): the mouse's descriptor and reports,
  with a physical range on the wheel and pan against their logical -127 to 127,
  which `IOHIDEventService::determineResolution` reads as 396 counts a unit.
  macOS marks its events continuous and precise, in points, as a touchpad's. A
  point of a touchpad's is one of its counts, whatever its speed: its event
  service's scroll curve (`HIDScrollAccelCurves`) is a straight line
  (`kRgfxScrollerGain`), which the kext sets as macOS makes the service, before
  macOS reads it. Points came out as sent at 4 to 100 ms an event, and in lumps
  (measured, 26.7.2). The guest's scrolling speed is for wheels, and the
  scroller names an acceleration setting of its own
  (`HIDScrollAccelerationType`). macOS keeps two distances of an event, the one
  the device says and the one its curve makes of it, and both are the points
  here, as a trackpad's are. A scroller with its acceleration off
  (`HIDSupportsScrollAcceleration` false) scrolls a count 10 points, so it has
  to say a tenth of the points, and Safari on 26.7.2 moves by what it says once
  the fingers have lifted: the page stood still (measured there). A report holds
  whole counts, so whole points, and no phase. The kext sends reports until
  macOS has made the event service, and from then on the scroll events below.
  The rest under a point is carried on within a gesture, and started afresh
  where the scrolling turns back; a step is at most 8 x 127 points. With the
  scroller up, `SCROLL_DEVICES` names it too (`RGFX_SCROLL_DEVICE_PRECISE`, with
  `RGFX_SCROLL_DEVICE_PHASES`: it takes a gesture's phases and coasts).
- **Parts of a line and phases.** A report holds whole counts and no phase,
  so the x86-64 kext dispatches its scroll events itself, on the event
  service macOS made for each device, with the service's own
  `dispatchScrollWheelEventWithFixed`: distances in 16.16, and options for
  the gesture's phase, the momentum's phase and no acceleration
  (`RgfxPointerScroll.cpp`). The method is virtual and protected, one of
  `IOHIDEventService`'s reserved vtable slots, so the kext imports no name a
  release could lack and keep the whole kext out over: it finds the service
  below its device by class name (`metaCast`), and calls slot 310. The same
  place holds in the sources of IOHIDFamily 1633.40.25 (macOS 11.0.1, read
  from its source alone), 1633.100.36, 1787.40.10, 2008.1.1 and 2238.100.59,
  and in the kernel collections of 11.7.11, 12.7.6, 13.7.8, 14.8.9, 15.8.2
  and 26.7.2, for `IOHIDEventService` and every class derived from it there
  (`guest/tools/kc-slot.py`, which `make -C guest kc-check KC=...` runs). On
  arm64 it is slot 316, as IOService has six methods more there, and those of
  14.6.1, 15.6.1, 26.6.2 and 27.3.1 hold it, signed for that method's name, by
  which the kext checks it at the call. The
  service below each device is an `AppleUserHIDEventService` on 11.7.11,
  15.8.2 and 26.7.2 (measured). Until macOS has made it, scrolling goes in
  reports.
- **A wheel's glide.** A notch that glides (`RGFX_SCROLL_STEP_GLIDE`) goes
  out over `kRgfxGlideNs`, 150 ms, as several wheel events: one with the
  event itself and the others at display 0's refreshes after it, as each
  step falls due (`RgfxScrollGlide.hpp`). The kext asks for the refreshes
  only while something glides; no timer and no thread runs. Overlapping
  notches add up. A turn back, `RGFX_SCROLL_STEP_END`, a `POINTER_MOTION`,
  the display's panel going off, a `RESUMED`, or 250 ms without a refresh
  ends it, and what is left is dropped.
  The steps are lines and not points, because a line is each app's own
  distance: 10 points in a scroll view, 24 in a table of that row height, 40
  pixels in Safari and Chrome. A step is a line at least, but for the part
  left at a notch's end, and a longer one goes by halves. That is for the
  apps that count lines: Terminal takes 0.1 to 1 line in an event for one
  line, 1.2 to 2 for two (measured, 26.7.2), so for `less` and `vim` ten
  notches 100 ms apart counted 46 lines in steps of a tenth or two, where
  they count 18 whole. A program that asks Terminal for the
  mouse's own reports got 17 for those ten notches where whole ones had
  given 20, and as many as before at 50 and 16 ms apart (48 to 49, 64 to 64;
  measured, 26.7.2). A notch of a line or less, as slow turning gives, is
  one event, as before. From the kernel a scroll event takes one distance an
  axis and its phases: macOS works out the whole-line count and the points
  from it, so a smooth distance with whole-line counts cannot be sent.
  macOS accelerates each wheel event by how fast they come, so a notch cut
  into events before that scrolls much further: at 125 notches a second an
  event of one notch scrolled 9.5 lines, one of two notches 12. The steps
  therefore go out unaccelerated, and `RgfxNotchPace` gives each notch the
  lines macOS gives it at the wheel's pace and the guest's scrolling speed,
  which the kext reads from the service at each notch
  (`HIDMouseScrollAcceleration`), so the slider in System Settings counts
  from the next one. Its table is measured on 11.7.11 at the slider's eight
  settings, and between them it goes in a straight line. 26.7.2 gave the same
  distances within 5% in 85 of 86 runs and 5.5% in the other; macOS 12 to 15
  are taken to be alike. A setting below 0, acceleration off, is a line a
  notch, and one past the fastest counts as the fastest.
- **Whole lines.** An app scrolls by a scroll event's points, or counts its
  whole lines, as Terminal does for `less` and `vim`. macOS works the lines out
  of an event's distance and its device's resolution, and nothing in the event
  can say otherwise. At the scroller's resolution and curve `less` goes about a
  line per 10 points: 6 lines for 60 points at 2 an event, 18 for 150 at 5, 60
  for 450 at 15 and 88 for 750 at 25 (measured, 26.7.2), and as many on 11.7.11
  as on 26.7.2 at each speed tried. With the acceleration off, a scroller of 40
  counts a unit or fewer gave a line with every event, however short, and one of
  127 or more gave none to events of 2 or 5 points.
- **A touchpad's gesture.** Its steps go to the scroller with its phase and its
  momentum's. A gesture's end with `RGFX_SCROLL_STEP_COAST` carries no distance
  but the speed the fingers lifted at. The guest gets the gesture's end at once,
  and then momentum, as a Mac's own trackpad sends it: a first step with the
  end, one at each refresh after it, and its own end. The speed falls to 1/e
  every 325 ms, to 60 points a second. Whatever ends a wheel's glide ends the
  momentum at once, and so does any other scroll. A host's own momentum goes out
  as momentum events too, but only a Mac host has any, and no x86-64 guest runs
  on one. Apps move on by themselves: AppKit's scroll views ran on 207 points
  from a gesture that ended at 1500 points a second without momentum, cancelled
  or not, and Safari 217 points past the end of a momentum cut short, as it
  works out its own from the start of ours. Both stop at once for fingers that
  touch the trackpad and lift (`MAY_BEGIN` and `CANCELLED`), so those follow a
  momentum that something ended early, and a gesture's end without the coast, as
  a press makes it (measured, 26.7.2). With them, a key or a click as the
  fingers lift, 315 points into a swipe at 650 a second, left AppKit's view,
  Safari and Chrome within 40 points of there, and Safari's page stretched at
  its top and settled, on 26.7.2 and 11.7.11 (Chrome on 26.7.2 alone).
- **A sideways gesture** moves pages as far and coasts, but with no phase and no
  momentum's (`RgfxToldGesture`), as an app that knows gestures takes it for a
  way through its history, which could not work. Safari and Chrome ask AppKit
  how far such a swipe has come (`trackSwipeEventWithOptions`). For a real
  trackpad that follows the fingers. For the scroller it is one scroll event's
  distance, a thousandth of the way a point, and the events add up to no more:
  through scrollers of 40, 400 and 1270 counts a unit, with an event's own
  distance as its points, double and a tenth of them, and one with a trackpad's
  properties, at 5 to 90 points an event and 4 to 33 ms (measured, 26.7.2).
  AppKit completed a swipe of 0.06 and dropped one of 0.04, so only fingers at
  60 points an event went back a page, and any slower swipe lifted it by a hair
  and let it spring back, however far it went. A gesture counts as sideways
  while it has gone further sideways than up or down, and one told already until
  it has gone twice as far. A host's window sends the scroller none that begins
  sideways where the guest has a trackpad ("The guest's trackpad").
- **The device.** From a guest's `SCROLL_DEVICES` to its next reset, a
  window's scroll (`PointerLink::scroll`) is owed as a `SCROLL_STEP`, or as a
  `SCROLL` where the guest names no `RGFX_SCROLL_DEVICE_GLIDE`, and posted
  after the owed motion. While the ring is held or full, one joins the last
  owed field by field, saturating, where both are alike and neither a phase's
  beginning or end nor a whole notch among gliding ones is lost. A key's or a
  button's press (`PointerLink::end_glide`) sends `RGFX_SCROLL_STEP_END`
  where something may still glide or coast. A precise device's distance goes where
  the guest names a precise device (`RGFX_SCROLL_DEVICE_PRECISE`), and
  otherwise as the notches in it, one per 10 points each way
  (`FINE_PER_NOTCH`, a line of SDL's, so a touchpad on Linux and Windows
  turns the guest's wheel a notch a line, as SDL counts the tablet's), the
  rest counted on and counted afresh where the scrolling turns back.
- **The window.** Where the guest's devices take scrolling
  (`PointerMotion::scrolled`), every scroll over the image goes to them, and
  the host's `scroll` callback hears none of it: a wheel's whole
  notches, and a precise device's distance (SDL's events in parts of a line,
  and whole lines within 100 ms of one, at 10 points a line, on Linux and
  Windows; AppKit's precise events, momentum included, in points). A notch
  glides unless a modifier key is held, when it stays whole for the apps that
  count it: a zoom gets what it always has. A captured pointer's wheel goes
  as whole notches too, in `POINTER_MOTION`. The
  pointer's position still goes by the tablet, before the scroll, by another
  path: a scroll that follows a move within a tablet's poll may land where
  the cursor was.
- **When the fingers lift.** Which hosts tell the window decides what a
  touchpad's gesture is in the guest:

  | host | what the window is told | source | in the guest |
  |---|---|---|---|
  | macOS | the gesture's phases, and the system's own momentum with its phases | AppKit's `NSEvent` (`phase`, `momentumPhase`) | only arm64 guests run there, and get both through their virtual tablet, not through this kext |
  | Linux, Wayland | that the fingers scroll and that they lift (`wl_pointer.axis_source`, `axis_stop`); no momentum, which is left to the client | the protocol's text (`wayland.xml`, version 5). SDL 3.4.22 drops both events (read, `SDL_waylandevents.c`), so the window listens beside it (`native/linux/fingers.rs`) | up and down, the gesture, then the guest's own coast; sideways, two fingers on the guest's trackpad ("Linux's swipes") |
  | Linux, an X server's touchpad on libinput | that a touchpad scrolls (the driver's `libinput Tapping Enabled` property, which it gives no other device) and that the fingers lift (a scroll event whose valuators have not changed); no momentum | read, not run with fingers on a touchpad: the X server's libinput driver posts libinput's last event of a scroll as it is (`xf86libinput_handle_axis`), and GTK 3 takes it for the end. SDL 3.4.22 sends on each change of the valuators and nothing else (`SDL_x11xinput2.c`), so the window reads the events in SDL's hook ahead of it (`native/linux/x11_fingers.rs`) | as under Wayland |
  | Linux, XWayland, or an X server's touchpad on another driver | distance alone, as SDL's event has it | read: XWayland sends the event of the lift too, but shows every pointer as one device of its own, a wheel among them, without the property (`xwayland-input.c`) | the distance |
  | Windows 11 with the touchpad calls (`RegisterTouchpadCapableWindow`), a precision touchpad | each finger of a gesture of two, with its place on the touchpad | measured on 26H2 with fingers the system injects (`native/windows/touchpad.rs`), and with none on a touchpad: the lab's Windows host has none | the fingers themselves, on the guest's trackpad ("The guest's trackpad"); no scroll |
  | Windows, any other | distance alone, as SDL's event has it, the system's own coasting among it | `WM_MOUSEWHEEL` and `WM_MOUSEHWHEEL` carry an amount (`SDL_windowsevents.c`); they are what Windows makes of a gesture a window does not take (measured, 26H2) | the distance |

  The coast begins at the speed of the last 80 ms, and there is none where
  the fingers had stopped for 50 ms or went slower than 50 points a second.
  A touchpad on an X server that has not sent a lift yet has its gesture
  ended by a second without a scroll, with no coast, so that a driver that
  never sends one leaves no fingers resting in the guest; the next scroll
  begins another gesture. Once it has sent one, fingers rest as long as they
  like.
- **Compatibility.** A guest that does not send `SCROLL_DEVICES` (a kext built
  before it, the option ROM, Ambrosia's module), or names a trackpad alone (an
  arm64e kext built before `RGFX_SCROLL_DEVICE_NOTCHES`), is sent no `SCROLL`,
  and its scrolling reaches the tablet as before. So it does from a newer
  arm64e kext on a host built before that flag, which reads the trackpad alone. One that sends it
  without `RGFX_SCROLL_DEVICE_GLIDE` (a kext built before the glide) is sent
  `SCROLL`: whole notches, and distances with no phase. One that names
  `_GLIDE` without `RGFX_SCROLL_DEVICE_PHASES` gets its glides, no phase and no
  coast, whose speed it would take for a distance. A host built before
  it reads the two flags it knows and sends the newer kext `SCROLL`, whose
  notches turn the mouse's wheel in reports.

## The guest's trackpad

A gesture is more than its scrolling: macOS follows a sideways swipe through a
browser's history, zooms by a pinch and turns by a twist, and each app asks it
how far the fingers have come. It works all of that out from where the fingers
are. So where the host tells the window that ("When the fingers lift" has which
hosts do), the guest gets a trackpad of its own with those fingers on it, and
macOS makes of them what it makes of a real one's, by the guest's own
settings.
- **The device.** The kext's `RgfxTrackpadDevice` is an `IOHIDDevice`
  named "Reims vGPU Trackpad" with the numbers of Apple's Magic Trackpad 2
  (vendor 0x05AC, product 0x0265), by which macOS's own driver takes it
  (`AppleMultitouchTrackpadHIDEventDriver`, which the kernels of arm64 VMs have
  too: read from those of macOS 14.6.1, 15.6.1, 26.0 and 27.3.1).
  `RgfxTrackpad.hpp` has its
  descriptor, the feature reports the driver asks for and the report that
  holds the fingers, and says where each number comes from. Its surface is 160
  by 114 mm.
- **Where a finger is.** A report's place counts in 1/50 mm. macOS takes `x` as
  it is and puts `y` 50 mm up from it, against edges the device gives in
  1/100 mm, so the surface goes from -7 to 107 mm on that scale. With edges
  taken from the reports' own scale macOS 11 and 14 put every finger on the top
  edge: sideways gestures worked and no other did, while 26 passed (measured on
  11.7.11, 14.8.9 and 26.7.2 with a tool that reads macOS's own contacts).
- **The wire.** The kext names the trackpad it can make in `SCROLL_DEVICES`
  (`RGFX_SCROLL_DEVICE_TOUCHES`), and the device then posts `TOUCHES` (0x10b,
  `RgfxTouches`): every finger on the trackpad now, five at most, with its
  place from the middle in 1/100 mm, and when. A finger left out has lifted.
  While the ring is held or full, the last eight are kept in order; past them a
  move takes the place of the last one, and a touch and a lift are never lost
  (`PointerLink::touches`).
- **The reports' pace.** macOS 26 takes the speed a scroll coasts at from when
  the trackpad's last reports come and how far the fingers went from one to the
  next. The host's words of the fingers come unevenly, a few at once after a
  while with none, and as often as its touchpad reports. Told as they came, ten
  swipes of one speed coasted 1.3 to 8 times too far (measured, 26.7.2 on a busy
  Windows host). So `TOUCHES` says when the fingers were there (`time_us`), and
  the kext's reports go through that time in even steps of 8 ms, 8 ms apart or
  more, each with every finger where it was then, between two words' places.
  Where the words do not reach that far yet it waits for them, and is so much
  behind the host from there, 50 ms at most, which it makes up little by little
  (`RgfxTrackpadFingers`, whose doc has the measurements).
- **When it is there.** A guest shows its Trackpad settings for as long as it
  has a trackpad, so the kext makes it only for a host that has a touchpad: at
  the first `TOUCHES`, one of no finger, which the window has sent as the
  pointer first moves over it, on Linux once a touchpad has scrolled, pinched
  or swiped there, on a Mac once fingers have rested, pinched or twisted there
  (`PointerLink::has_touchpad`), and which each start of the
  guest gets again. Windows is asked for its touchpads as the window opens: the
  first gesture on one plugged in later scrolls by the wheel, and has the guest
  make its trackpad. The device then stays until the guest's next start. Where
  macOS's driver has not taken it 30 s later the kext names its devices again
  without it, and the host's scrolling goes to the scroller.
- **Which fingers.** The window sends a gesture that began over the image, of
  two fingers or more, to its end, wherever the pointer goes meanwhile. A
  finger alone moves the pointer, which the host's does, and a click or a tap
  is the host's own too, so neither is sent. The gestures of three fingers and
  four that the host's shell acts on go the same way while the guest gets the
  shell's keys (`crate::grab` in the window crate), wherever the pointer is. A
  finger goes as far in the guest as on the touchpad, and a gesture begins as
  near the trackpad's edge as it did the touchpad's (`touch.rs` in the window
  crate). Linux tells of a pinch only how far its fingers have come apart
  (Wayland's `zwp_pointer_gesture_pinch_v1`, the X server's
  `XI_GesturePinchUpdate`, both by SDL): the window puts two fingers of its
  own in the middle of the trackpad and moves them apart and together by as
  much (`touch::turned`). Wayland's compositor also tells how far they turned,
  which SDL 3.4.22 leaves out (read from its code) and the window hears itself
  (`native/linux/gestures.rs`), and they turn around each other by as much.
  AppKit tells a Mac's window of a pinch and of a twist (`magnifyWithEvent:`,
  `rotateWithEvent:`), and the two fingers turn as far too (`touch::Turning`).
- **Linux's swipes** are told as how far the fingers went, never where they
  are. The window puts a row of its own on this trackpad for them, which begins
  with room ahead of it and goes as far (`touch::Row`). libinput gives 0.9 x
  0.2968 of each 1000th of an inch, whatever the pointer's speed is set to
  (`touchpad_constant_filter`, read from its code, 1.15 to 1.29).
  - *Two fingers that begin more sideways than up or down* go there to the
    lift, so a browser can follow them back and forward, and the window scrolls
    nothing beside them. By the scroller it can't ("Scrolling").
  - *Two fingers that begin up or down* stay the scroller's in an x86-64 guest.
    It coasts and stretches pages there already, and macOS sets how far fingers
    on this trackpad scroll: 170 points for 30 mm in 1.5 s, 230 in 0.6 s, 530 in
    0.25 s and 2300 in 0.1 s, the coast included (measured, 26.7.2). Linux's
    scrolling gives 315 points for them at any speed (worked out from
    libinput's scale), so a slow swipe would go about half as far as it does.
    An arm64 guest has no precise scroller, and the host's tablet knows no
    gesture of Linux's, so there they go to this trackpad too.
  - *Three fingers and four* go there under Wayland, while the guest gets the
    shell's keys and from a beginning over the image, where the compositor
    passes them on (`zwp_pointer_gesture_swipe_v1`). GNOME's shell acts on them
    over any window, so the window does not ask for them where
    `XDG_CURRENT_DESKTOP` names GNOME. libinput speeds these up with the hand
    above 130 mm a second and by the pointer's speed setting
    (`touchpad_accel_profile_linear`), so the guest's fingers then go farther
    than the hand.
  - *A finger more or less* makes another gesture of one under way: libinput
    ends the first before it begins the second. The window lifts the first one's
    fingers before the next one's touch, also where it hears of the second
    first, as SDL's events of a pass come before the gestures'.

  This is read from the code of the parties and tested with events written by
  hand, and on Sway 1.10 (wlroots 0.18) and 1.12, headless, with gestures
  played to it as libinput tells them and macOS 15.8.5: a pinch and a twist
  reach Safari, sideways swipes of 400 and of 150 go back and forward there,
  and flicks of three fingers and four, 100 up in 0.13 s, open Mission Control
  (measured). On a laptop's own touchpad, on Sway 1.10, a user's guest scrolled
  and got none of the others; why is not known. The window's log says at info
  which gestures the compositor tells of, and once a kind whether one went to
  the trackpad or why not (`touch::Tale`), and the device's warns where a guest
  that named its trackpad names it no more.
- **A Mac's sideways swipe** goes to this trackpad, and the rest of a Mac's
  scrolling to vmapple's tablet. By the tablet no browser follows a swipe: macOS
  takes the first step of its sideways gesture and drops the rest, and Safari
  went back for one of five swipes, whose first step was 50 points
  (`trackSwipeEventWithOptions:` and Safari, measured on 27.3), where fingers
  begin with 1 or 2. AppKit tells a view that asks where the fingers are
  (`NSTouch`), so a gesture that begins more sideways than up or down has its two
  fingers put on the guest's trackpad until they lift, and the window drops what
  AppKit tells of its scrolling and momentum.
- **Coasting.** macOS coasts on from the gesture by itself, until a finger
  touches the trackpad. The host's window knows how long that is from the speed
  the fingers lifted at (`Gesture::coast`, from times measured on 11.7.11,
  14.8.9 and 26.7.2), and has Windows tell it of a touch meanwhile, sees it
  among the Mac's fingers, or hears from a Wayland compositor that fingers rest
  on the touchpad (`zwp_pointer_gesture_hold_v1`), which ends the scroller's
  coast too. It then rests a finger on the guest's trackpad for
  half a second: macOS stops at once, and makes no click of a touch that long
  with tapping to click on (measured, from 0.4 s).
- **One movement, one way.** The window decides for each of the touchpad's
  movements, as it begins, whether its fingers go to the guest's trackpad or
  its distance scrolls the guest, and Windows sends a window that takes a
  gesture's fingers no scroll of it. AppKit tells of both, and the window drops
  the scroll of a swipe whose fingers it sends. Linux tells of the scroll alone,
  which becomes one or the other, and a swipe the window ended early stays off
  both until the fingers lift. An arm64 guest's scrolling is
  vmapple's tablet's, not the kext's: the kext names its trackpad alone, so the
  device refuses the window's scroll and the window sends it to the tablet, or a
  Linux touchpad's to the trackpad, and no scroll and no finger goes both ways.
- **No finger left behind.** A guest that starts again has a new trackpad with
  none on it, and the device forgets at the guest's reset what it owed the last
  one. A VM that comes back from a suspension has lost the window whose lift
  would have come, so the kext lifts every finger at `RESUMED` ("The resume"),
  on an arm64 guest too, where only a stop or the host's sleep sends one so far.
- **Compatibility.** A guest that does not name `RGFX_SCROLL_DEVICE_TOUCHES`
  (every kext built before it) is sent no `TOUCHES`: the
  window leaves the touchpad's gesture to Windows, whose wheel messages scroll
  the guest as before. A host built before it reads the flags it knows, and the
  kext makes no trackpad.

## The resume

A VM suspended to disk comes back in another QEMU, where the guest goes on at
the instruction it stopped at. Its time counter goes on from the value it was
saved with, so its wall clock is behind by the time in between, and macOS does
not put it right within minutes ([../lessons.md](../lessons.md)). A Mac meets
the same at each wake from sleep, where its kernel sets the wall clock from
the clock its firmware keeps. The resume does the same:
- **The wire.** `FEATURES_EXT` bit 8, `RESUMED`, taken in
  `DRIVER_FEATURES_EXT`. Where the guest took it, the device posts `RESUMED`
  (0x109, `RgfxResumed`, its header alone) onto the control completion ring
  once as a saved VM is loaded, before the guest runs, and raises its vector
  as the VM first runs. A guest that did not take it is told nothing.
- **A host's sleep, and a stop.** The host tells a guest the same as it wakes
  from sleep and as a VM QEMU had stopped runs again
  (`rvg_graphics_device_resumed`; QEMU learns of the wake from the host,
  `system/host-wake.c`, and looks at nothing meanwhile). Whether the guest's
  counter counted that time depends on the host: KVM's guests lose a sleep in
  which the host's TSC began again at zero (ACPI S3), and none of one in which
  it ran on (s2idle), while QEMU has it count no stop
  ([../qemu.md](../qemu.md)). The guest is told each time, as it keeps a
  clock that is right.
- **The second.** The machine's clock counts whole seconds, so a guest that
  reads it is up to a second behind. QEMU tells it once more as the host's next
  second begins, after a load, a stop and a wake alike.
- **The kext.** Both kexts take the bit. At each `RESUMED` a kext enters one
  thread call, which asks RgfxGate (`callPlatformFunction`, `rgfx-resumed`)
  with no lock of the kext's held, as reading the machine's clock may wait for
  it. RgfxGate calls the kernel's
  `clock_wakeup_calendar`: it reads the machine's clock, moves the wall clock
  forward to it and never back, counts the time in between as time asleep, and
  tells every process that asked about a change of the clock. It is no KPI, so
  RgfxGate looks it up by name through Graft at the call; the x86-64 kernels of
  macOS 11.7.11, 12.7.6, 13.7.8, 14.8.9, 15.8.2 and 26.7.2 define it. Where it
  is not found, the clock stays behind until the guest's time service sets it.
- **What the user is told.** After each `RESUMED` the kext writes whether the
  clock was set into `GUEST_CLOCK` (0x060), once a call. The library writes it
  to the log ([api.md](../api.md), "The guest drivers' lines"), and reims-ctl
  says where it was not, as it brings a VM back, in its `show` and its pane.
  It needs no feature, as `GUEST_BUNDLE`.
- **arm64 guests.** An arm64 kernel has the function and no name for it (read
  from the code of macOS 27.0.1's `kernel.release.vmapple`). It names the one
  function that calls it, `IOPMrootDomain::powerChangeDone`, in which the step
  is the call right before that of `clock_get_calendar_microtime`, also named.
  RgfxGate looks there once, at the guest's start, and takes the place only
  where it is the only one and the function there has the step's own signs
  (`guest/rgfxgate/src/rgfx_wake.h`): a wrong call would panic the kernel. On
  any doubt it logs one line, and the clock is left alone. There the function
  takes what the VM's clock chip (`kern.monotonicclock_usecs`) has gained on
  the time counter as time asleep, to the microsecond.
- **The arm64 guest's word.** An arm64 guest's waits follow the counter its
  clock follows: Safari ends a WebGL page whose wait for its GPU process passes
  15 seconds by it (read from WebKit's source). So a counter that counts a stop
  keeps the clock right and may cost the page, and one that stands still is
  right only for a guest that sets its clock. The arm64e kext says which it is:
  where RgfxGate found the kernel's step and the driver took `RESUMED`, it writes
  3 into `GUEST_CLOCK` once RgfxGate's service is there, after the start's reset.
  The library tells the host (`guest_sets_clock`), and QEMU keeps it in one
  place, which every accelerator reads (`system/guest-clock.h`). It is taken back
  at each reset of the device and at a 2, and a saved VM carries it. A guest that
  says nothing, which macOS's installer and Recovery, a guest without the kext
  and one of another system do, keeps a counter that counts the time under HVF
  and KVM.
- **Once, not twice.** For a guest that said it, the counter goes on from the
  stop, and HVF does not move it on at a Mac's wake: moved on after the guest was
  told, it would have the clock ahead by the whole sleep. What stands still where
  is in [qemu.md](../qemu.md), "arm64 guests: the clock".

## The stop request

`reims-ctl stop` asks macOS to shut down with Control-Option-Command-Power
and, a third of its timeout in, the machine's power button. Setup Assistant
ignores both, so a guest that sits in it (a fresh install before its setup, a
disk that boots as a new Mac) ran out the stop's timeout and was powered off
with its volumes mounted (measured: macOS 11.7.11 in Setup Assistant, brought
back by removing its setup-done marker, on a Linux host with an RTX 3090,
where the keys reached loginwindow, which asked Setup Assistant to quit, and
it did not; and macOS 26.7.2 booted as a new Mac on a host with a Radeon
780M). No documented kernel interface lets a kext shut macOS down cleanly:
`reboot(2)` is user space's, and a kext's halt runs after the kernel's
shutdown, with no sync or unmount. So the host asks, the kext publishes, and
macOS's own program shuts down:
- **The wire.** `FEATURES_EXT` bit 5, `STOP_REQUEST`, taken in
  `DRIVER_FEATURES_EXT`. Where the guest took it, the host's
  `rvg_graphics_device_request_stop` has the device post `STOP_REQUEST`
  (0x108, `RgfxStopRequest`, its header alone) onto the control completion
  ring at display 0's next refresh after the driver's start, once. A guest
  that did not take it (the option ROM, a kext built before the bit) is never
  asked: the call answers 0 and posts nothing. A reset
  clears the take and drops a request not yet posted, so no request reaches
  the guest's next boot.
- **The kext.** Both kexts take the bit. At the first `STOP_REQUEST` of
  a boot it publishes a service of its own class, `RgfxStopRequestService`, a
  child of display 0's framebuffer; later ones change nothing. It publishes
  none at its start, so a boot never starts with one.
- **The job.** RgfxGate's install pass writes
  `/Library/LaunchDaemons/ai.aneesiqbal.ReimsGraphics.stop.plist` on the Data
  volume at each boot of the full system, where it is missing or other than
  the kext's, and never in the installer or Recovery. An arm64 boot can reach
  its full system after RgfxGate's first pass, by FileVault's unlock, and the
  job is written then. Its one program is
  macOS's `/sbin/shutdown -h now`, which launchd runs when a service of class
  `RgfxStopRequestService` appears (`LaunchEvents`,
  `com.apple.iokit.matching`, with `IOMatchLaunchStream`). launchd reads the
  directory at its start, so the job runs from the boot after the one that
  wrote it. On macOS 26.7.2, System Settings lists it under General, Login
  Items & Extensions, App Background Activity, by its program, as "shutdown,
  Item from unidentified developer.", with a switch its user may turn off,
  which asks for an administrator's password. Turned off, launchd no longer
  loads the job, and a stop in Setup Assistant ends at the power-off at its
  timeout, as before the job (measured).
- **The host's order.** `reims-ctl stop` sends the keys at once, and the power
  button and the request (QEMU's `x-stop-request` property) a third of its
  timeout in, then powers off at the timeout. A desktop shuts down at the
  keys, with its save prompts, well before that (9.2 s with an unsaved
  document on macOS 26.7.2, measured), so the request reaches a guest that has
  not shut down a third of the timeout in: one that ignored the keys and the
  button, or one whose user has not answered a save prompt. A stop with no
  timeout, which waits for the guest as long as it takes, sends no request.
  The request asks no session, so it is also what is left where macOS answers
  neither the keys nor the button. At a locked screen an arm64 macOS 27.3 did
  not shut down at them in 90 s, and did 6 s after the request (measured). At
  its login window an arm64 macOS 26.6.2 ignored them for the 30 s until the
  request, and was off 5 s after it; its desktop shut down 6 s after the keys
  (measured). A VM with no reims-graphics device never gets the request, and a
  stop at its login window ends at the power-off. A second user signed in was
  not measured.
- **What stays uncovered.** The boot that writes the job: a fresh install's
  first Setup Assistant, and the first boot on kexts that add it. A boot
  that rewrites a changed job still has the one launchd read at its start.
  An arm64 VM meets Setup Assistant in the first full boot after its restore,
  which is the boot that writes the job, so a stop there still powers off. So
  does one at FileVault's unlock screen, where only the BaseSystem runs, with
  no job of ours and no volume of the guest's unlocked. The kernel and the
  service it published there live on into the full system, which then shuts
  down as it starts if that stop was given up and the disk unlocked after it.

## The host's battery

On a host with a battery, macOS in the VM shows the host's: its level, whether
it is on power and whether it charges, in the menu bar and to every app that
asks. On a host without one nothing of it appears. The Mac's model stays as it
is: macOS's power daemon takes a power source of the kernel's class
`IOPMPowerSource` on any model (measured on an `iMac20,1` with macOS 26.7.2 and
a `VirtualMac2,1` with 27.3). System Settings has a MacBook's Battery page on
27.3, and keeps a desktop's Energy page on 26.7.2 (measured).
- **The host.** The library reads the battery on a thread of its own
  (`crates/reims-vgpu/src/battery.rs`), which sleeps between its reads: on Linux
  `/sys/class/power_supply`, woken by the kernel's uevents; on macOS IOKit's
  power sources, woken by `notify`; on Windows `GetSystemPowerStatus`, woken by
  Windows' own call as the computer is plugged in or unplugged. While there is a
  battery it also reads each 30 s, and as the VM goes on after the host's sleep
  or a suspend. A mouse's, a headset's or a UPS's battery
  is none of the host's own, and several are told as one. Its serial number,
  maker and model are never read.
- **The log** says at info whether the host has a battery, whether the guest's
  driver takes the bit as it starts, what it is told first, and a battery that
  comes or goes, each with its values. `reims-ctl report` goes by these lines to
  say why macOS shows none.
- **The wire.** `FEATURES_EXT` bit 18, `BATTERY`, taken in
  `DRIVER_FEATURES_EXT`. Where the guest took it, the device posts `BATTERY`
  (0x10c, `RgfxBattery`) onto the control completion ring at a refresh of
  display 0 after the driver's start, and again at each change: the flags, the
  charge of 100, and the minutes to empty, or to full while it charges, all bits
  set where the host knows none. A guest shows no battery until it is told of
  one, so a host without one posts nothing. Only the last of several changes is
  posted. A reset begins anew. After a load, and with each `RESUMED`, the guest
  is told again, a host without a battery too, as it may show another host's.
- **The kext.** Both kexts take the bit. Display 0's framebuffer publishes a
  power source, `RgfxBatterySource`, at the first `BATTERY` of a boot that has
  one, and it then says what each later one does. It stays for the boot: the
  power daemon keeps showing the last it read of a power source that goes or
  that says it has no battery (measured on macOS 26.7.2). So where the battery
  is taken out, or the VM goes on on a host without one, it says that the
  battery is full and the Mac on power, until macOS starts again. For its first
  two minutes it tells the daemon again each 20 s: macOS 11's shows a battery
  that came while it ran only from the next message on (measured on 11.7.10).
- **Nothing sleeps or shuts down for it.** The host decides when its VM stops. A
  Mac sleeps by force at a low level only as its battery's driver sends the
  kernel a power emergency (read from the kernel's source), which the kext never
  does, and it sets no level to warn at. While the guest shows that it runs on
  the battery, the kext holds an assertion against an idle sleep of the system,
  as macOS lets go of most others there.
- **The display stays on as on power.** On a battery macOS turns an idle
  display off after 2 minutes, where it takes 10 on power, and dims it
  (measured on macOS 26.7.2: the VM's picture went black). A Mac saves its
  panel's power so, but a VM's display is a window of the host's, which turns
  its panel off itself. So with the battery the kext gives macOS the 10 minutes
  and no dimming as its defaults, in the root domain's
  `SystemPowerProfileOverrideDict`, where a Mac's platform driver gives the
  power daemon its model's. What the user sets goes before them. An x86-64
  guest's platform driver makes the dictionary anew after the kext (measured),
  so the kext looks again for its first two minutes, and has the daemon read the
  settings again where it changed them.
- **What else macOS does on a battery** is as on a MacBook: Time Machine and
  some of its background work wait for power, as does an update of macOS. It
  shows no time left for about a minute after the power was plugged in or out.

## BlueTool's skip file

On x86-64, RgfxGate's install thread also keeps a file for the VM's Bluetooth
adapter, QEMU's `usb-reims-bt`. At its start bluetoothd runs macOS's
`/usr/sbin/BlueTool` for the firmware of the Mac's internal module, and opens an
adapter only where BlueTool ended well. A VM has no internal module: BlueTool
waits for one for about five minutes, bluetoothd gives up before that, and
Bluetooth stays off (measured, macOS 26.7.2). BlueTool leaves the step out where
`/etc/bluetool/SkipBluetoothAutomaticFirmwareUpdate` exists, whatever is in it:
with the file, the adapter was on 4 s after bluetoothd's start (measured, macOS
26.7.2).
- **When it is written.** Where the boot's arguments hold
  `bt-transport-override`, which has bluetoothd open a USB adapter, and nothing
  is at the path. The file is one line that names RgfxGate. The thread writes it
  as the Data volume mounts, before the bundle's install, since bluetoothd starts
  meanwhile. Where BlueTool looked first, Bluetooth is off in that boot and on
  from the next.
- **When it is taken away.** In a boot without the argument, where it holds that
  line: a disk that went to a Mac has its module's firmware updated again. A file
  with anything else in it is not ours and is left.
- **Where not.** The installer, Recovery and arm64.

## Stage 3 wire protocol: the Metal-call stream

Stage 3 keeps the stage-2 transport unchanged — the registers, the region, the
256-byte ring header, the doorbell and interrupt handshake, and the 16-byte
message header (`type`, `size`, `seqno`). It adds rings per command queue, a
family of device-level object-lifecycle messages, command-buffer encodings on
the per-queue submission rings, and completion records on the per-queue
completion rings.

Our guest Metal GPU bundle is the host of Apple's Metal SPI: every Metal call
an app makes lands in one of the bundle's objects, and the bundle serialises it
into this stream. The host reads the stream and drives the library's `Platform`
(metal2vulkan's runtime on Vulkan, on every host). So the host decoder is: wire
message → handle-table lookup/insert → `Platform` call → completion. The
bundle's serialiser is the mirror of that decoder.

**A texture the host has no memory for** is nil at its create, as Metal's is,
without each create waiting for the host. The host refuses one for memory only
past the limit it holds the guest's GPU objects to (accuracy-ledger.md, "The
guest's host-memory bound"), and tells how far that is: its control thread
writes the bytes left, in MiB plus 1, to ring 0's `memory_room` before each
sleep, 0 where there is no limit, and `SubmitBatch` answers the word in the
upper 32 bits of its count of messages posted. A texture's create is held for
that call ("Destroys and creates no one waits for go together"), so the word is
there with no call or message of its own.

The word needs no feature bit. Its four bytes were reserved in the ring's
header: no kext before it reads or writes them, and a host before it never
writes them, nor sees `SubmitBatch`, which is a call between the bundle and the
kext alone. A kext before it answers 0 in the upper half, and a bundle before it
takes the low half only. So with any side older the word is 0 or unread, and no
create asks. One stale word can stay: a VM saved here and loaded on a host
before it keeps the saved one. An ask that brings on is answered `NOT_FOUND`
there for a texture that host made, which leaves the create as it was.

It is anew after each break. A device reset sets it to 0 with the rest of the
header, until the control thread has first taken from the new guest. A device
that goes on after a save, a refused save or a load writes it before it takes a
message (`unquiesce`), as a loaded header holds the word of the host the VM was
saved on. A process's own copy is as old as its last `SubmitBatch`, so a
texture of 16 MiB or more sends its batch at its create, not up to 1 ms later,
and goes by the word that brings; a smaller one, and a no-copy buffer, go by
the copy.

The bundle adds up the bytes of the textures it makes, but for those placed in a
heap, and where they come to more than half of the memory left since it last
asked, asks the host whether the last was made (`PAGES_BUFFER_ADDRESS`, `OK` or
`REFUSED`) and waits for the answer: with 5 GiB left once in 2.5 GiB of
textures, with less than a MiB left at each (`RgfxSerializer::asTold`). One
refused is destroyed, its address and resource id go back, and the app gets
nil. A create that did not ask may still have been refused, as other processes
take of the same memory: it stands for a refused object, as below. A no-copy
buffer over the app's pages takes none of this memory where the host's GPU
imports the pages, and is refused only where the host has to copy them and has
no memory for the copy. So its create asks where its length is more than the
memory left, and one refused goes the way of pages the kext makes no block of:
over a range of the process's slabs, and nil where the pool refuses that too.

**Guest input the host refuses.** Everything on the wire comes from the guest,
which the host does not trust, and no guest input ends QEMU. A message the host
cannot carry out (one shorter than its record, a span it does not cover, an
object it does not hold or of the wrong kind, the platform refusing the create)
is refused at its op, and nothing of it is made. So is a `HEAP_CREATE` of a
Shared heap from an x86-64 guest, before the platform is asked for it: the x86
Macs make none (their Metal ends the process at the heap's descriptor, "Shared
storage mode disallowed", where the guest's bundle ends it too, sending
nothing), and the heaps the bundle lays over its own Shared memory
(`HEAP_OVER_POOL`, `HEAP_OVER_HOST_MEMORY`) are no such
create. A create the guest waits on (a
pipeline's reflection, a library create or lookup, a queue's create, a
context's close) is answered at that op: a refused `PIPELINE_REFLECTION`, or a
`COMPLETE` with the refusal's status, so no guest thread waits out the kext's
timeout. A refused command buffer completes with an error status, as a buffer
Metal could not run does: a stand-in on its queue, holding the buffer's event
waits and signals alone, finishes in the queue's order, and its completion
posts the values the buffer signalled its shared events to, then the buffer's
internal-error `CB_COMPLETE`, whose code is `MTLCommandBufferErrorOutOfMemory`
(8) where the platform had no memory for the buffer's commit and
`MTLCommandBufferErrorInternal` (1) otherwise. So a buffer that names anything
the host does not hold fails after the buffers committed before it, and nothing
waiting for one of its events, a later buffer on the GPU or a guest thread,
waits for good.
An object whose create the bundle answered at the call, without the host's
answer (a buffer, heap, texture, view, depth/stencil state, event, fence, video
session, or a pipeline equal to an accepted one), is one the guest goes on
naming where the host refused it, as Metal would have made it. Its id stands
for a refused object until its destroy (the decoder's `refused`), and what
names it is dropped, never the command buffer that names it: an op that uses
it (a copy, a fill, an indexed or indirect draw from it, a fence update or
wait) is dropped; a binding of it binds nil and marks its slot until the slot
is bound again. The draws and dispatches of an encoder with a buffer, texture
or sampler bound so run, as Metal's do with nil bound there (the x86 Macs read
a texture as zero, `oracle_nilbind`, dgpu-oracle.md Q25), and an offset op at
such a buffer slot sets nothing; while a pipeline state, depth/stencil state or
tessellation factor buffer slot is marked, they are dropped. An indirect
command buffer's CPU encode of it is dropped
and its command reset, and that command's later draws and dispatches are
dropped until the guest resets it or copies a command over it; a use list's
entry of it is nil; a render pass with it as
an attachment, and a video encoder of its session, are skipped whole; a wait
for it as an event is dropped, and a signal of it as a shared event still
reaches the guest's value; a create over it stands refused in turn. The
rest of the buffer runs, its signals of events among them, and where the
platform completes it with no error of its own, its `CB_COMPLETE` tells the
guest it named a refused object, as Metal tells an app of a buffer that
referenced an invalid resource: `RGFX_CB_INTERNAL` with
`MTLCommandBufferErrorOutOfMemory` (8) where an object it named was refused for
memory (the platform's device or host memory ran out, or it refused an import
of the guest's memory), else `RGFX_CB_INVALID_RESOURCE` with 9. Any op that
names one counts, a binding no draw reads among them; an execute of an indirect
command buffer's commands counts where a command in its range was dropped so. A
platform error stands over it. The guest's bundle notes the buffer's signals of
plain events at such a completion, as at an `OK` one, so a later buffer that
waits for one is not held. A buffer with a pass the
platform makes no encoder of (on the Vulkan platform, a pass its runtime
refuses, as a resolve it builds none of, which it counts): the pass is skipped
whole, its ops dropped up to its end, as a Metal app's sends to a nil encoder
do nothing and fail no command buffer. A blit or compute command the platform
refuses for a reason that is not Metal's (on the Vulkan platform, what its
runtime does not build, a rule or limit of the runtime's, the device's, or a
failed Vulkan call, as `generateMipmapsForTexture:` of an sRGB view of a texture
of another format) records nothing, and the buffer completes with
`RGFX_CB_INTERNAL` (`MTLCommandBufferErrorInternal`), as an app that waits for it
would else take what the command was to write for written; the commands after it
run. A command Metal itself refuses, one that names what is not there (a buffer
offset set on an empty slot, a copy past a texture's levels, slices or bounds,
an indirect dispatch whose arguments run past their buffer) and a refused draw
are counted alone, and fail nothing. A copy between two textures that starts
inside the destination and ends past its edge is no such command: it lands the
texels inside, as a Mac's GPU does. Where there is no stand-in (a message too
short to name its queue, a queue the process does not hold), the error status is
posted at once. Nothing in this lane ends the offending context or its process
on malformed input. The host runs each op in a refusal scope
(`reims_vgpu_vulkan::core::raise::refusals`): a death at a platform call, where
the platform refuses a create or an encode,
unwinds to the op's scope, and the op is refused there, logged once at WARN with
the platform's reason. A panic in the device's code, a bug, is refused there
too, logged at ERROR. Where Metal is known to assert, the op is refused before
any platform call: a texture, a view, a heap's size for a texture, or a render or
mesh render pipeline state's attachment, of a pixel format the device describes none
for. A command buffer refused mid-stream has its open encoder ended and is never committed.
Work an op registers to run on another thread takes the op's scope with it
(`refusals::carry`): a command buffer's completed handler runs the platform's
read of the buffer, and itself, in the scope of the decode that added it. A
death in that read (a failure no Metal answer matches, which the Vulkan
platform reads on the runtime's thread) fails the command buffer, whose
`CB_COMPLETE` is an internal error (`MTLCommandBufferErrorInternal`), and
nothing else: the context's later command buffers, creates and queries are
carried out as any context's. On a Mac a GPU error fails the command buffers
it strikes, WindowServer's among them, and their processes' later buffers run
(docs/lessons.md, the test that faults the GPU, **measured** on macOS 27.0.1),
so a failed buffer of WindowServer's leaves its later frames to be carried
out, and the display goes on. A release the
platform dies at (at a destroy, a context's close, or the display's swap of
the texture it shows) is refused alone, and the destroy or the close is
carried out whole. So is each of the Vulkan platform's releases of what a
command buffer's commands used, and each change it makes, as the command
buffer ends on the runtime's thread, and so is each such release while a death
in the op unwinds past it: a scope a release opens in the unwind takes a death
in it, where one outside any such scope still ends the process. A draw of the
display (the window's, and the host's reads of it) reads what the guest set
and presented, and runs in a scope of its own: a death in it refuses that draw
alone, its encoder ended and nothing of it committed, and the window keeps the
frame it shows, while the read answers that the platform refused the draw.
What dies elsewhere off the op's thread still ends the process: a notice the
runtime's scheduler thread announces at a host step, which names no command
buffer, and the runtime's own releases after the platform's handlers ran.

**Processes name only their own.** A process names only its own objects and
its own memory. The accelerator kext checks, before it posts a lifecycle
message, that the object the message creates or destroys is in the process's
id range, and that the region the message names lies in the process's own
blocks: a queue's rings, a heap's or a buffer's block over host memory, and a
library chunk's bytes and ack slot. The host checks these spans too, and also
the span a `COMMAND_BUFFER_IN_REGION` on a queue's ring names, which never
passes the kext. Each span must lie in one block the sender holds. The kext
posts a block's `BLOCK_GRANT` (context, offset, size) on ring 0 before its
allocation returns, keeping the block pinned until then so no free overtakes
it. A block's offset is given out again once the device answers its release
or its holder's close, to any process, and the region keeps its bytes across
the device's reset and the guest's reboot; so before a new block is in the
process's window the kext writes zeros over every span the window maps of it,
each through a kernel mapping of the cache mode the window maps it with, and a
surface's new block over the part its holders map. Those mappings are two,
one a mode, of the whole blocks' range, made once at the kext's start and kept:
they hold the kernel's address space and page tables only, and no memory of
the host's, since no page of the region is touched until it is zeroed or used.
On a Windows host (WHP), the kext's zeros are the first touch of a region page
that was never touched before (`RgfxBlockZero.hpp`; the
kext's feature bit 1 << 14 `ZeroedBlocks`, after which the bundle zeroes no
region slab it takes; the guest's `guest/bundle/tools/block_zero_probe.c`
checks it across processes). The host keeps the grant until the block's `BLOCK_RELEASE` or the context's
`CONTEXT_CLOSE`, and copies a buffer out of a block only while the grant
stands. An IOSurface's shared block (§14) is held by every process that
holds the surface: the kext finds it by the physical pages of the surface's
plane 0, which a process presents through its own CPU mapping of the plane
(user-client selector 0x109), so only a holder of the surface can reach the
block, whatever id it claims. The kext wires those pages while the process holds the block,
posts `BLOCK_SHARE` (context, offset, size) for each holder before the process
learns of the block, and `BLOCK_UNSHARE` as a holder other than the last lets
it go (selector 8, or its close). The last holder's let-go frees the block
as a free does, and its `BLOCK_RELEASE` ends every hold; a cached block in
place instead sleeps, its last holder's `BLOCK_UNSHARE` posted, until an ask of
its surface holds it again with a `BLOCK_SHARE` alone or the kext lets it go
with its `BLOCK_RELEASE` (§14, "The device cache"). A block in place
(0x109's fourth input) is found by the pages of the surface's whole
allocation, which every holder's ask wires. Before its first `BLOCK_SHARE`,
the kext writes their runs into the block, past the part the processes map
and are granted, and posts `SURFACE_PAGES`; other asks for the surface wait
for its answer. A refusal frees the block as a share not posted does, and the
ask answers `kIOReturnUnsupported`, so the process copies the surface. Where
the device has `RGFX_FEATURE_SURFACE_CACHE`, 0x109's fifth and sixth inputs
(the surface's IOSurfaceID, and 1 where the process asks it cached, or 2 where
it also lists the surface's resident pages if the kext asks) have the
kext mark a block it makes cached in its `SURFACE_PAGES`, and a fifth output
answers whether the block is, whichever ask made it. A struct input with the
six (`RgfxSurfacePagesLayout`) is the surface's layout, which the kext sends
with a cached block's pages; the surface's resident pages may follow the layout
(`RgfxSurfaceResident`), where the kext took `RGFX_FEATURE_SURFACE_DEFERRED_CARRY`,
for a deferral that carries them, and answered the ask before, which offered
the list, `kRgfxReturnListResident`. The kext then writes the
surface's CPU generation at offset 16 of the block, and asks `SURFACE_DOWNLOAD`
(block offset) at a CPU lock that follows a GPU write, answered once the
surface's pages hold the host's device cache (Decided 14, "The device cache").
A command buffer that writes surfaces' shared blocks is named to the kext
after it is posted and before its commit returns (selector 0x10c: the queue,
the buffer's seqno, and a pair of the block's offset and the surface's
IOSurfaceID for each surface), or in the call by which the kext publishes it ("A
commit behind held messages is one call"), and its completion retires the
queue's writes up to it once any copy is written back (selector 9). Where the
host finishes the buffer before the commit has named it, the completion names
its writes, then retires them: a CPU lock asks for a download only after a write
the kext was told of. A buffer that signals an event names them before it is
posted, as a program may lock the surface once the event is at its value, and
one with a scheduled handler before that handler runs. Only a
holder of a block names it, only for one of its own queues, and the kext keeps a
block's surface only where the surface's memory holds the block's pages, so no
process makes another's locks wait (§14, "CPU locks").

**Processes map only their own.** No process maps the region whole: it holds
every process's blocks, the control rings and the device page. Each
connection has a window, a range of the process the region's size that the
kext makes at the context's open (selector 0x100 answers its base and size).
The window is memory of the connection's own, mapped read-only, and holds no
page until one is read, which then reads zeros. It is purgeable, never made
volatile, so the process's footprint counts only the pages it reads there: xnu
charges an IOKit mapping of anonymous memory to the task's footprint at its
whole size as it is made, but a purgeable object's resident pages to its
owner, the process that opened the context (read from the public xnu source:
`vm_map_enter`, `mach_make_memory_entry`). A window of plain pageable memory
charged every Metal process the region's size at its open, past many
processes' memory high watermarks. The spans are device memory, which no
footprint counts. Region offset `o` of what the process is given lies at the
base plus `o`, so the bundle's pointers stay base plus offset. The kext maps
in, over the window at the span's own offset, only the process's blocks and the
shared blocks of the surface planes it holds.
It maps a span in before the process learns of it. Before the span can go to
anyone else, it maps the window's own memory back over the span, read-only:
before a block's free marks it freed, and when a hold ends. At the close the
whole window goes, every span in it, before the context's blocks are freed. The
framebuffer's own mappings of the device (its rings, control data, cursor slot,
registers and region) stay until it is freed, not just stopped: the accelerator
and its clients, which are not its clients and may stop after it, post on its
rings and ring its doorbell up to their own stops, so a post that runs past its
stop meets no mapping gone. So do the accelerator's region and registers, which
a surface's CPU lock in any process and the release worker reach with no client
of their own. Each span is whole pages past the region's head, so no mapped page
holds a byte of anything else. A page here is the process's: 4 KiB on x86-64 and
16 KiB on arm64, where the kext maps the whole 16 KiB pages of a block's part a
process uses (a plane's bytes, whole 4 KiB guest pages). Every block is whole
such pages, and a surface block's runs start past the mapped pages. The device
info shares its page with the control completion ring's tail, so the kext reads
it for the process (selector 0x10b), and the region's own map
(`kRgfxAccelMemoryRegion`) is refused. One difference from Apple's: a process
that touches a block after releasing it reads zeros, and faults only on a write,
where Apple's faults on both. Only a guest that uses memory it released sees it.
A mapping that fails fails its op; a span that cannot be taken back closes the
window, so the process reaches nothing of the region from then on. A placed
mapping is IOKit's overwrite mapping, which IOKit never takes down itself (read
from the public xnu source, `IOMemoryDescriptor::doUnmap`), so only another
mapping over it takes a span back; vm_protect is not a KPI a third-party kext
may link.

**A device pulled out.** Where the PCI function goes while the guest runs, as a
host other than QEMU may take it away (QEMU's device is not hotpluggable), IOKit
terminates the drivers from the framebuffer down, and stops each only once what
is above it has gone:
- *Every wait ends at `willTerminate`*, which reaches each driver before any
  stops. The framebuffer stops answering (`endAnswers`): asks waiting for the
  device return, and later ones are refused, so no context's close waits for an
  answer. The accelerator's clients wake their completion waiters: IOKit stops
  a client only once its calls have returned, and the bundle's completion
  thread sleeps in one.
- *A process keeps what it maps of the device.* IOKit lets go of a terminated
  client while its process runs on, and the process still reads and writes
  there before it learns that the device is gone (WindowServer at a commit, and
  at a texture's release). So the client's stop hands the window with every span
  in it, the pool blocks and the doorbell page to the task, each mapping held by
  a send right of its own (`exportObjectToClient`), until the process exits. No
  span or block of them goes to another process, as the device makes no context
  again in that boot. The client holds a reference on its task for this.
  A client whose process closed its connection or died lets go of them at once,
  as ever.
- *The accelerator object stays* for the kernel's life, as its state does, since
  surfaces outlive the device and their releases run on it.
- *No kick after the quiesce.* `IOFramebuffer::stop` unregisters its interrupts
  after the framebuffer's own quiesce, and each unregistration kicks the work
  loop, whose source is off it by then (`RgfxKickGate.hpp`).

**The scanout is its owner's.** The scanout holds the display's pixels, so only
the process that drives the display reaches it: the task that holds the
framebuffer's server connection (`kIOFBServerConnectType`), WindowServer. The
kext gives out the framebuffer's VRAM range (which IOFramebuffer maps on its
server connection, and on its shared connection into any process of the
console's user) to that task alone, on the connection it holds. Any other
process gets no memory for it, and nothing is mapped. The accelerator maps the
scanout into no process: it makes no IOAccel surface (user client type 0),
through which CoreDisplay would draw into the display, and CoreDisplay maps the
framebuffer's memory where it is refused one. The server connection is the test
because IOFramebuffer opens it for one task at a time, and the task that holds
it maps the scanout through it already (the system aperture), so the rule gives
no process what IOFramebuffer does not. A new connection's task replaces the
last one. What IOFramebuffer itself mapped for a task (the VRAM range on its
connections) is IOFramebuffer's, and goes only with its connection. The room
keeps what its last owner left there, so a task that is not the last owner (the
next WindowServer, after a crash or a logout) gets its connection only once the
framebuffer has written zeros over the display's room, through a write-back
mapping, the mode the region's other mappings have (`RgfxScanoutOwner.hpp`). The
display shows black, not the last owner's frame, until the new owner presents.
The last owner opening again keeps its bytes, and the first owner finds the boot
screen, which no process wrote and which the first present clears. A room the
kernel will not map for the zeros fails the open. So the zeros are written only
when a new WindowServer process opens the server connection: never at boot, and
never when the same WindowServer opens it again. The new owner maps the whole
room through the VRAM range, so the pass zeroes the display's whole share of the
region (128 MiB in the boots measured here), and the host then backs all of it
(on a device whose displays are plugged in and out, a room past display 0's is
zeroed only where its display was plugged in since its last zeros, as "The
scanouts' BAR" says): up to 128 MiB of the host's RAM committed per VM from its
first WindowServer replacement on, where the last owner's frames had touched
only a frame or two of it. The stores took 103 ms on a Linux host under KVM
(Radeon 780M) and 802 ms on a Windows host under WHP (UHD 630), and the room's
mapping 1.2 ms and 3.8 ms. How often the pass comes was measured on a Linux host
under KVM (RTX 3090), with the guest's kernel buffer read before and after each
step and each read found to continue the one before it. A logout, with autologin
turned off, replaced WindowServer, and the new one made one pass over display
0's room and was given the VRAM range once. The login typed at the login window
kept that WindowServer and made no pass. So a session costs one pass per logout,
and a login none. The boot's own count was not read: its lines had left the
guest's 128 KiB buffer before the first read.

Command buffers do not pass through the kext, so the host checks each
object a message names: it must be
of the message's context, which is the context of the object a ring-0 message
creates or destroys, or the context of the queue whose ring carried the
command buffer. A command buffer runs only on the queue whose ring carried it,
and a queue's ring carries nothing but command buffers: a message of any other
type there is refused, since it would pass the kext's checks by.
A create the kext posted but whose answer did not come in time is destroyed by
the kext right behind it, so a retry under a new id leaves nothing behind.

**A block outlives what lies in it.** A region block is given out again only
once the host has said that nothing of it is in use. A process's free marks the
block freed: from then on no message of the process can name it, and no one can
take it. The free returns at once, as Metal's releases never block. The kext's
one release worker, a thread call that runs one at a time, then posts the
block's `BLOCK_RELEASE` on ring 0, behind every message the process posted
before the free. It posts every freed block's release, 16 under one hold of the
ring's lock with one doorbell at most, up to 256 in flight, and returns without
waiting. Each release has an entry of its own, which the work loop finds by
seqno when its answer comes and then runs the worker to retire it. Answers come
in whatever order the contexts' work finishes, so a slow context holds back
only its own blocks, and a storm of frees waits for each context's work once,
not once a release. A context takes an entry only while more entries are free
than it holds: 128 alone, and 64 where another holds 128 already
(`rgfxReleaseMayTake`). So a process whose command buffer waits for a long
compile, with none of its releases answered, leaves entries for every other's,
whose surfaces' CPU locks wait for those answers. Blocks past their context's
share, or past a full table, stay freed until entries retire.

The host refuses the release at once where an object it holds lies in the
block: a buffer or heap over host memory, or a buffer, texture or heap placed
in one, which keeps its parent's span after the parent's destroy. It also
refuses one where a live queue's ring lies in the block. Otherwise it answers
OK once every command buffer the host has begun for the context before the
release has run its completion handler, and, for a shared block, every one it
began for each other holder before its `BLOCK_UNSHARE`, before its close, or
before the release itself where neither came first: the kext unwired that
holder's pages at its unshare, or at a close it took for refused, and gives
the surface's memory back at the answer. The answer also waits for every
command buffer the context's queues' rings published before the release, taken
or not, to be committed, stood in for or failed, or for its queue to end (its
destroy, or its context's close), and then for those buffers to finish as
above. Such a buffer may still reach the block's pages, which the kext unwires
at the answer, through an object its process destroyed before the release: a
buffer over a pages block (a block whose `SURFACE_PAGES` made a view of the
process's own pages) through its GPU address, or a texture over a surface whose
device cache's shape lies in place over its pages (on a GPU whose memory is the
host's) through its resource index in an argument buffer. The host keeps the
object for the buffer (`tables.rs`, "After the buffers posted before it"), and
the refusal does not see it. The wait holds no thread, ring 0 goes on, and it
ends at the last such buffer's commit, at its queue's end, or at the device's
reset, which drops it. So a block's answer can come later than it would if it
waited only for the buffers begun, by as long as the buffers its process had
published and not yet begun take to be committed and to finish. No guest
thread waits on the answer: the process's free returns at once, and the
release worker posts and retires releases as their answers come. A pages
block's answer also waits for the host to forget its view's import as a block
the platform knows (metal2vulkan-runtime's), and to let go of the view where it
keeps none: the host keeps a view of at most 1 GiB for a later block over the
same pages, as it keeps an IOSurface's. It keeps the view's import only while
the view is among the latest 96 that no block holds (`KEPT_IMPORTS`); past
those the view keeps its mapping alone, and a block that takes it makes a new
import, at a new GPU address. The host knows a kept import again only as such a
block takes it. So after the answer no pin resolves in the
import, no buffer the host makes lies over the pages, and the command buffers
that used them have finished. A kept import still maps the pages until the
host lets the view go (at most 10 s after its last block's release, plus two of
the cache's 1 s looks, or sooner past the cache's bounds): a GPU address the
guest kept of a buffer it destroyed reaches them while it does, where a Mac's
GPU faults. The kext posts an unshare out of its
lock, so another holder's
release can come first, and the host then takes the release as that holder's
unshare too; the unshare that follows is not counted again. It also waits
while the host's display holds a surface's texture over the block, as a
compositor holds the IOSurface it shows: from the surface's present until the
display pipe's next present (or the device's reset), and each window draw of
it until the draw has finished. Command buffers committed later do not hold it
up. On OK the block goes back to the pool; on a refusal it stays out of use
until its process's close posts its release again. Once the host's GPU is lost,
every release and every close is answered `RGFX_STATUS_LOST`: all waits for a
lost device's work end at once, but the card may still run what was submitted
before the loss, and nothing says when it no longer does. The kext then keeps
the block, or all the process held, for good, with its pages wired, so that
work never writes memory macOS has given to something else. The CPU locks of a
cached surface and a new block over it, which wait for the release's answer, go
on, over pages that lack what the GPU wrote last. The guest's wired memory
grows with each release until the VM restarts. A release not answered in 10 s
is logged and stays in flight: the host may still run a buffer over the block
or copy a cached surface's GPU copy into the surface's pages, so the block, its
wired pages, and a cached surface with its wire are held, never handed back to
macOS, until the answer comes. A block a create in flight names is pinned from
the kext's check until the create is answered, and a free of it meanwhile fails
busy, so no block changes hands between the check and the host's carrying out
of the message. A context's close is answered under the same rule, after its
objects are dropped and its queues' threads are past their rings, and the kext
frees the process's blocks only on that answer. None of them is released from
the close's post on, and a release the kext took just before and posts behind
the close waits for the close's buffers on the host too. A close not answered
in 10 s keeps everything the process held from every other process until its
answer comes, however late: its blocks with their wired pages, its holds of
shared blocks, its GPU address units and its resource-id chunks, which the host
may still use or map to the context's objects. None of its blocks is released
meanwhile. The late answer lets go of all of it as an answer in time does. A
close never answered, refused or answered with the GPU lost keeps it for good.

**Handles and addresses.** Every guest Metal object has a 64-bit `ObjId` the
guest picks, unique per device; the host keeps an `ObjId` → `Platform` handle
table (handles are refcounted in core, `clone_ref`/`Drop`). The guest also
picks buffer/texture/heap GPU addresses and resource IDs, and the host pins
them where a block of the process's own that it knows holds the range; any other
pin is made at the driver's device address, counted (section "Addresses and
IDs", above). A destroy carries the `ObjId` alone; the host drops its handle.

**Rings.** Ring 0 stays the control ring: the framebuffer kext's stage-2
display commands, and the device-level object lifecycle below, which the
accelerator kext posts there for each process. Every other ring is one
`MTLCommandQueue`'s ring pair (one submission and one completion ring per
queue, created on demand), which the bundle places in its kext-given blocks and
creates through the accelerator kext. Each ring keeps a single producer and a
single consumer, so their `consumer_idle` handshakes never race. A create carries a priority, which the bundle sends as 0 for every
queue and the host does not read: each queue is the platform's plain one, of the guest's count
("Command buffers in flight").
So the priority marks a guest sets on its queues (`setGPUPriority:`,
`setBackgroundGPUPriority:`), which the bundle keeps and answers back, reach no host queue, and a
buffer committed behind another queue's long buffers waits for all of them on the one `VkQueue`
("A command buffer in parts"), where a Mac's Intel 630 starts it within 0.44 ms when its queue's
GPU priority value is below theirs, and its AMD 5300M does so marked or not (dgpu-oracle.md, Q50).

**Object lifecycle** (ring 0, through the accelerator kext, request/reply). Each `*_CREATE` carries our
schema for the Metal descriptor (plain little-endian fields, decoded straight
into the `Platform` descriptor struct — core keeps descriptors as public-field
structs), the guest-picked `ObjId`, and, where it applies, the address, id or
offset. Resource creates with a guest-picked id/address are fire-and-forget
(the host builds the mirror and pins lazily on first use); pipeline creates
block for the reply, which carries the reflection the guest needs
(`threadExecutionWidth`, max total threads per threadgroup, static threadgroup
memory) — m2v's "take state answers from the created pipeline".

**When a pipeline create's reply comes.** The host compiles a pipeline create
off ring 0's threads and posts its reply as soon as the platform's make of
the state has made every answer the reply carries. The make's last step, the
platform's create of the driver's pipeline where it defers it, then runs on
the same compile thread, and the pipeline is stored after it. Until the store,
whatever names the pipeline waits for it: a command buffer that sets it, on
its queue's lane, and an `ICB_WRITE`, `ICB_SLOTS` or `ICB_SLOTS_IN_PAGES` that
sets it, or a function handle or table create that names it, on its context's
lane. A destroy, a context's close or the device's reset between the reply and
the store cancels it as before the reply, and a create cancelled before its
last step begins skips that step (`crates/reims-vgpu/src/graphics/compile.rs`,
"Order"). On the rt platform the last step is the driver's create of the
state's main pipelines, so the reply no longer waits for it; the store, and the
command buffers that name the pipeline, still do. A failure of the last step
is a known gap: the create was answered made, and the failure reaches the guest
only in the pipeline's draws and dispatches, which make the pipeline again and,
where that make fails too, the platform answers as encodes it refuses, while a
Mac's synchronous create answers it as the create's error.
The host counts it (`pipeline-finish-failed`), logs the first of the process,
keeps no answer of its key for the next runs, and the VM goes on.

**Messages in blocks.** The kext posts no message of a process's over 16 KiB on
ring 0, half the ring. Most messages have a size of their own, but the length of
some is the process's to choose: a render, mesh render or compute pipeline's
create names every function linked to it, with its constants, and its dynamic
libraries; a `FUNCTION_HANDLE_CREATE` carries a function's constants, an
`ARGUMENT_LAYOUT` its descriptors or constants, and a `RATE_MAP_CREATE` or
`RATE_MAP_RESET` each layer's samples. An app may link hundreds of functions to
one pipeline. Where the host offers `MESSAGE_IN_BLOCK`, the bundle puts such a
message, once it is over 16 KiB, in a block of its own process's and posts a
`MESSAGE_IN_BLOCK` (ring 0, `0x244`) that says where it lies, what type and
`obj_id` it has, and for an `ARGUMENT_LAYOUT` which span its answer goes to. The
kext admits the reference as the message it says it stands for, checks that the
process holds both spans, and waits for the answer that message has. The host
reads the block once, as the process's lane carries the reference out, behind
the block's grant and ahead of its release, so the bundle frees the block when
its call returns. From then on the message is one the ring carried: it is
answered with the reference's `seqno`, and a snapshot records it whole. The host
takes no message over 4 MiB, none outside one block of the sender's, and none
that says another type, length, `obj_id` or answer span than its reference; each
of these is refused as a message of its type too short to read, so a process
that waits gets its answer. A pipeline create whose linked functions share bytes
of the message, or a rate map whose layers do, is malformed, so no message makes
the host read more than its own length.

Every message of the bundle's goes through one type, `RgfxKextMessage`
(`guest/bundle/src`), which picks the ring or a block. One that can go neither
way, as the kext or the host is older, the region is full or it is over 4 MiB,
is refused in the guest, and the bundle logs its type and length once.

**When an asynchronous create's handler is called.** Metal calls the handler
of an asynchronous pipeline create once the driver has compiled the pipeline,
so an app that waits for its handlers before it draws waits for the compiles.
The create's reply comes before the driver's last step (above), and a known
create (below) does not wait for its reply at all. So where the host offers
`PIPELINE_AWAIT`, the bundle makes the pipeline of an asynchronous create as
it makes a synchronous one's, and before it calls the handler with it posts a
`PIPELINE_AWAIT` (ring 0, `0x243`) naming the pipeline, whose `COMPLETE` the
host posts once the pipeline is stored: after the last step, whether it made
the driver's pipeline or not. The handler gets the pipeline, the reflection
and the error it would get without the ask. A create the host refused has its
error in its reply, and its handler is called at once. The host also answers
an await whose pipeline is not being compiled at once, and one still open at
the pipeline's destroy or its context's close there; a quiesce waits for each
open one's answer, so no snapshot holds one; and the device's reset drops them
with the guest's processes.

An open await holds no thread on either side, however many an app has. The
bundle posts it with Submit's `kRgfxSubmitDeferred` flag, and the kext keeps a
slot for its answer as for a known create's (below), none of the waiters the
whole guest shares, so one app's awaits hold up no other process's creates. The
process keeps at most 16 open, and the rest go in their order as answers come.
While any is open, one thread of the process sleeps in the kext until any of
its deferred posts is answered (`TakeAnswers` with `kRgfxTakeAnyAnswer`),
whichever thread then takes the answer
(`guest/bundle/src/RgfxPipelineAwaits.hpp`). Where the kext has no slot for an
await and the process has none open, or where the device stops or the context
closes, the handler is called at once. So it is where the kext refuses the
wait, which the bundle logs once a process. On the host an await's answer lies
with the pending pipeline, and the thread that stores the pipeline posts it
(`crates/reims-vgpu/src/graphics/compile.rs`, "An await"). It does not move the
pipeline's compile ahead of others: the replies that synchronous creates wait
for still go first. The counts line has how many awaits the host took, how many
the scanout's owner sent, and how long they took
(`crates/reims-vgpu/src/graphics/create_waits.rs`).

A guest without the ask, or on a host that does not offer it, calls the
handler once the create returns, as before. The first draw with the pipeline
then waits for its store.

**Known pipeline creates.** A pipeline create whose message equals, in every
byte but its header and object id, one the device accepted for the same
process does not wait for its reply (the bundle's `RgfxKnownPipelines.hpp`).
It is posted with Submit's `kRgfxSubmitDeferred` flag, and its state takes the
earlier create's reflection at once. Its `gpuResourceID`, the one value the
host gives each create alone, waits at its first read for the create's own
reply, which the kext keeps until the process takes it (`TakeAnswers`). The
process also takes the replies no one asked for every 32 such posts. Each
create is still a new object with its own resource ID, as Metal's equal
creates are. The first create of each message waits as before, so a refusal is
still known at the create. A refusal is never kept, so its equal create waits
again. Where the kext has no slot left (64 per process, 256 in all), the create
waits as any. The bundle posts this way only where the kext's feature word
has `kRgfxKextFeatureDeferredAnswers`.

Across processes, the key is the create's pipeline key (`PIPELINE_KEYS`,
above), which names its libraries by their content, not by the process's
ids. The kext keeps the device's answer to every create it waited for that
carries a key (`RgfxSharedPipelines.hpp`): the reflection with its header,
object id, `gpuResourceID`, unique identifier and resource index zeroed, in a
table of 2,048 answers (256 sets of 8, a full set replacing the answer found
or learnt longest ago). The bundle computes
the key of each create whose libraries all have content keys, and posts it
with Submit's `kRgfxSubmitShared` flag and the key: where the kext keeps an
answer of that key and has a slot left, it posts the create as a deferred one
and hands back the kept answer, stamped with the create's seqno and object id,
which the state takes as it takes a known create's; the process then knows the
create too. Else the create is posted and waits as any, and its answer is kept.
A process sees the same answers as with its own equal create before: the
reflection at once, its own `gpuResourceID` at the first read, and a refusal
at the create only where no process's equal create was accepted. Where the
device refuses a create a kept answer answered, the kext forgets that answer
(the deferred slot holds the key), so the next equal create of any process
waits for its own answer and takes the refusal at the create. And the kext
keeps the device's own answer to every create posted so that made a keyed
pipeline, so a kept answer the device answers otherwise answers no later
create. The create it
answered keeps the kept values: a state takes its reflection once, and only
its `gpuResourceID` from its own answer. The kext
learns only answers the device gave, whose key the host computed, so no
process can place an answer for another's key; a process naming a key that is
not its create's only takes a wrong reflection for its own pipeline. The
bundle posts so only where the kext's feature word has
`kRgfxKextFeatureSharedPipelines` and the device's has `PIPELINE_KEYS`.

No answer outlives the kext: after a guest's boot, the first process with a
create waits for the device's answer to it, which rt's pipeline cache on the
host's disk makes fast.

Every reason the host refuses a pipeline create is either impossible for an
equal create or known to the process when it posts:
- its object id is new;
- its libraries are held by its functions;
- its bytes are the accepted create's;
- the platform's pipeline resource IDs are not refused (measured to
  1,000,000);
- the ring and the context are checked by the kext before it posts;
- a command buffer's failure fails no other work of its context ("Guest input
  the host refuses", above).

One reason stays: the platform failing to make again what an equal create
needs (read from metal2vulkan's code at the pinned commit). The Vulkan runtime
gives a state of an equal descriptor the live variant of an earlier state (its
shader modules, layouts and `VkPipeline`s) with no driver call, or the objects
of one among the last 16 it released, and the `VkPipeline` it begins at a
create never refuses the create. Where no such variant is left, the create
makes the variant's objects again, which can fail for want of memory; where
the runtime's memo of compiled pipelines has let the pipeline go and its shader
cache misses, it compiles it again, under a compile attempt's 20-second
deadline. That refusal shows at the state's first `gpuResourceID` (as 0) and
in the command buffers that name it, whose draws with it are dropped on the
host ("Guest input the host refuses"), instead of at the create. Only a create
that waits for its answer would close it, at the cost the known creates remove.

| group | messages | `Platform` call |
|---|---|---|
| memory | `HEAP_OVER_HOST_MEMORY`, `HEAP_CREATE`, `BUFFER_CREATE`, `BUFFER_OVER_HOST_MEMORY`, `BUFFER_AT_OFFSET`, `TEXTURE_CREATE`, `TEXTURE_FROM_BUFFER`, `TEXTURE_FROM_IOSURFACE`, `MANAGED_TEXTURE_CREATE`, `MANAGED_BUFFER_CREATE`, `*_DESTROY` | `new_heap_over_host_memory`, `new_heap`, `new_buffer`, `Heap::new_buffer_of_length`, `new_texture`, `Buffer::new_texture`, `Buffer::new_tiled_texture`, drop |
| Managed ranges | `BUFFER_DID_MODIFY_RANGE`, `TEXTURE_REPLACE_REGION` | `Buffer::did_modify_range`, `Texture::replace_region` |
| a texture's bytes changed | `TEXTURE_DID_MODIFY_DATA` (not answered; carried out as a range message) | `Texture::did_modify_data` |
| heap sizes | `HEAP_TEXTURE_SIZE_AND_ALIGN` (answered `SIZE_AND_ALIGN` on the control completion ring; makes nothing) | `heap_texture_size_and_align` |
| rasterization rate maps | `RATE_MAP_CREATE`, `RATE_MAP_RESET` (answered `RATE_MAP_STATE`), `RATE_MAP_QUERY` (answered `RATE_MAP_ANSWER`; makes nothing), `*_DESTROY` | `new_rate_map`, `RateMap::reset`, `RateMap::physical_size`, `screen_to_physical` and `physical_to_screen`, `RateMap::copy_parameter_data` |
| function pointers | `FUNCTION_HANDLE_CREATE`, `FUNCTION_TABLE_CREATE` (answered `FUNCTION_POINTER_STATE`), `FUNCTION_TABLE_SET` (not answered; makes nothing), `*_DESTROY` | `ComputePipeline::function_handle`, `ComputePipeline::new_visible_function_table`, `VisibleFunctionTable::set_functions` |
| dynamic libraries | `DYNAMIC_LIBRARY_CREATE` (answered `COMPLETE`), `*_DESTROY`; a `COMPUTE_PIPELINE_CREATE`'s run of `RgfxPipelineLibrary` | `new_dynamic_library`; the compute descriptor's `libraries` (`preloaded`, and `loaded` by install name) |
| state | `SAMPLER_CREATE`, `DEPTH_STENCIL_CREATE`, `*_DESTROY` | `new_sampler_state`, `new_depth_stencil_state` |
| shaders | `LIBRARY_LOOKUP` (the content key of the `.metallib`'s AIR slice: a hit binds the library the device made for any process, and no bytes cross), `LIBRARY_CREATE` and `LIBRARY_FROM_REGION` (the slice's bytes forwarded unchanged on a miss, answered once made), `RENDER_PIPELINE_CREATE`, `MESH_RENDER_PIPELINE_CREATE`, `COMPUTE_PIPELINE_CREATE`, `*_DESTROY` | the device's library cache, `new_library_with_data`, `new_render_pipeline_state_full`, `new_mesh_render_pipeline_state_full` and `new_compute_pipeline_state_full` (the whole descriptor the guest set: vertex or stage-input descriptor, every colour attachment, a render pipeline's tessellation state and vertex and fragment call stack depths, each stage's linked functions, made with their constant values, none among them too, as each stage's function is, and those made with options or a specialized name by `Library::new_function_with_options`; the Vulkan platform refuses a specialized name, which its runtime's function descriptor lacks) |
| sync | `EVENT_CREATE`, `SHARED_EVENT_CREATE`, `FENCE_CREATE`, `*_DESTROY`; the kext's `SHARED_EVENT_NAME` (answered `COMPLETE`), `SHARED_EVENT_IMPORT` (answered `SHARED_EVENT_VALUE`) and `SHARED_EVENT_UNNAME` (not answered) | `new_event`, `new_shared_event`, `new_fence`; an import's value `SharedEvent::signaled_value` |
| queue | `QUEUE_CREATE` (priority, region offset, vector), `QUEUE_DESTROY` | `new_command_queue` |

`*_OVER_HOST_MEMORY` map guest region blocks (Shared) and the host builds a
placement heap/buffer over them.

**A block is written once its import is made.** A Windows host's import of
memory by its pointer writes the first byte of each 4 KiB page back as it found
it, so a write to that byte meanwhile is lost, a vCPU's, a host thread's or the
GPU's (measured on an Intel UHD 630 with Vulkan, and the CPUs' with Direct3D 12
too, there and on Windows' software renderer; that Windows' kernel does it, and
so for every driver, is supposed). Such a host offers no
`IMPORT_ADDRESSES_LATER`. There:
- the bundle's creates over the region return once the host has carried them
  out (`RgfxSerializer::regionImported`, by `PAGES_BUFFER_ADDRESS`), so nothing
  of the process's writes a surface's copy, an upload chunk, a Managed
  texture's CPU copy or a heap before. A buffer over bytes of another object's
  waits for nothing, its import made with that object, and another host is
  asked nothing;
- the host imports a block whole, once, for as long as someone holds it, and
  every buffer and heap over it, in whichever process, is a range of that
  import (`crates/reims-vgpu/src/graphics/decode/region_stretch.rs`). So no
  process's create undoes what another, or the GPU, wrote.

**Shared and Managed buffers lie in slabs** (`guest/bundle/src/RgfxSlabs.hpp`).
A device buffer of either mode takes whole 4 KiB pages of a slab, a region
block the bundle holds, so its create and its free call neither the kext nor
the host's import, and the kext's block table holds one entry per slab:
- A Shared slab is one Placement `HEAP_OVER_HOST_MEMORY` of the buffers'
  options, hazard tracking resolved, and each buffer a `BUFFER_AT_OFFSET` there,
  at the heap's GPU address plus its offset. The heap of a slab the region gives
  (a device with no Shared pool) names no address: the host places it, as
  metal2vulkan-runtime's device keeps a guest's pick only in a block it knows,
  which the region is not, and the create asks the address
  (`PAGES_BUFFER_ADDRESS`), once a slab. A Managed buffer lies in the Shared
  class of its cache and hazard tracking modes: its CPU copy is a Shared buffer
  of that class, made as any (a `BUFFER_AT_OFFSET`), and the buffer a
  `MANAGED_BUFFER_CREATE` over it at an address of its own
  (`MANAGED_BUFFER_SLABS`, which every host offers), so a Managed buffer of any
  size lies where a Shared one of its size does, on every host; its range goes
  back once the copy's destroy follows the buffer's. The buffer's `heap` is nil:
  the slab is no object of the app's.
- `allocatedSize` is the pages taken, 4096 for a 256-byte buffer, and contents
  and GPU addresses start a page, as both x86-64 Macs' GPUs answer (AMD 5300M,
  Intel 630, measured with `tools/shmem`). Every new buffer reads zeros: a
  create zeroes what of its range is dirty, and a background thread zeroes
  freed ranges first. So a Managed buffer's `MANAGED_BUFFER_CREATE` says which
  bytes of its CPU copy read zero (`RgfxManagedBufferZero`, after the create):
  all of them for a buffer made with no bytes, those past the bytes given for
  one made with bytes, and none for one over the app's own memory, which its
  program wrote ("Managed storage", below).
- A buffer up to 1 MiB shares a slab of its class, the slabs growing from
  128 KiB to 2 MiB, and a class left with no slab, none holding a buffer and
  none kept, starts again at 128 KiB; a larger one takes a slab of its own,
  which is cached for reuse at offset 0 once freed (a sixteenth of the region
  at most, 2 s idle).
- A class keeps two empty slabs, each for 2 s at most, so a process at rest
  holds only the slabs its buffers lie in. A slab let go destroys its heap,
  then frees its block on the background thread, so no buffer's free waits
  for a `BLOCK_RELEASE`.
- Where the device has a Shared pool and the kext maps its blocks (`POOL`,
  the kext's `Pool`; "The Shared pool", below), the pool is every slab's one
  source, in place of the region: each slab is one block of the pool, made one
  Shared Placement `HEAP_OVER_POOL`, its buffers placed in it as in a region
  slab's heap. A class's slabs grow to 16 MiB and hold buffers of up to 4 MiB,
  and a larger buffer takes a block of its own of its length rounded up to 64
  KiB, with its heap, up to 4 GiB. The pool's slabs are kept once empty as the
  region's are: two empty slabs a class, and large buffers' own slabs cached up
  to a sixteenth of the guest's RAM, each for 2 s at most; a slab let go goes
  with its heap's destroy and then its block's give. No slab falls back to the
  region: where the kext refuses a take (the pool full, or no GPU address left)
  for the slab and for slabs half as large down to the buffer's size, the buffer
  is nil, as Metal's `newBufferWithLength:` is where memory runs out, and so is
  one past 4 GiB.
- A queue's upload chunks, the bytes `set*Bytes:` hands in, are buffers of the
  slabs too: Shared where the device answers `hasUnifiedMemory` YES, so the GPU
  reads them in place, and Managed where it answers NO, each commit naming
  each chunk's written bytes in the buffer's own stream (`UPLOADS_WRITTEN`,
  bit 53), or, on a host without the bit, in a `BUFFER_DID_MODIFY_RANGE` of
  each ahead of the command buffer, so the host copies them into the GPU's
  own memory before the buffer runs, as Metal's driver copies `setBytes:` data
  into its own memory on the AMD 5300M (`guest/bundle/src/RgfxUploads.h`). Where
  a buffer's chunks hold 512 KiB or more, the host starts that copy as the
  buffer begins, in a command buffer of its own ahead of the walk
  (`decode/early_copy.rs`).
- Where the source has no memory for a new slab, the process's own empty and
  cached slabs go first, then smaller slabs are tried down to the buffer's size;
  nil only past that. Any other block of the process's the kext has no room for
  (a texture's CPU copy, a heap, an upload chunk, an IOSurface's block) is asked
  again once those slabs went (`RgfxRegion::setReclaim`).

The host makes an `Automatic` heap a `Placement` heap: the guest places what
the heap makes itself, as Metal's Automatic heap places it (lowest free offset
at the resource's alignment; `guest/bundle/src/RgfxHeapRanges.hpp`), a buffer
at its length and a texture at the size `HEAP_TEXTURE_SIZE_AND_ALIGN` answers,
and sends each as a placement at that offset. The heap's `usedSize` and
`maxAvailableSizeWithAlignment:` answer from those placements.

**The Shared pool.** The device's Shared pool is a range of guest physical
addresses past the guest's RAM with no RAM under it, which the host fills with
its own memory a piece at a time as the guest's buffers need it
(`crates/reims-vgpu/src/pool.rs`; QEMU reserves the range at realize,
docs/qemu.md "The reims-graphics device"). The device offers it (`POOL`, feature
bit 57) to an x86-64 or arm64 guest on a Linux, macOS or Windows host where it
has a pool, and both kexts take it; what a pool block costs under WHP beside a
region block is in docs/qemu.md, "Windows hosts: the Shared pool". An arm64
guest's processes use their blocks write-back, as an x86-64 guest's do: the kext
maps each into its process with `kIOMapCopybackCache`, and an unaligned access
to memory left Device faults under TCG and on the hardware alike. arm64 boots
ran on pool blocks with no fault: under TCG, macOS 26 and 14 with the range just
past an 8 GiB guest's RAM, at 0x300000000, and macOS 26 with it moved to 2^36;
under HVF on an M3 Max, macOS 27.0.1 at 0x300000000, where each 256 MiB piece
maps into the VM as RAM, 16 KiB aligned (`hv_vm_map`). Where the guest took the
bit, `POOL_BASE_LO` to `POOL_LENGTH_HI` read the range, the same for the
device's life, and the kext reads it once.
- **A take.** A slab asks the kext for a block of the bytes it needs
  (selector 16, `PoolTake`): the kext posts its context's `POOL_TAKE` on ring
  0 and waits for the answer, `POOL_BLOCK`. The host carves the block from a
  piece with room, first fit at a multiple of 64 KiB, on the thread that
  carries the take out, neither allocating nor zeroing there; the context's
  own worker (`reims-vgpu.graphics-pool-take`) zeroes the block through the
  host's mapping and answers. Where nothing fit, the worker first takes a
  block of the take's length from rt itself, so only that take waits for
  rt's allocation; the pool's thread places it ahead of the headroom's
  blocks and carves the take at its first byte, and the worker zeroes the
  take while the host maps the piece, answering once it is mapped. rt says
  nothing of a block's bytes as it hands it out, so bytes no block of the
  piece held before are zeroed too. Ahead
  of the takes, the pool's zeroer (`reims-vgpu.graphics-pool-zero`) zeroes,
  off every take's path, the bytes no block holds in each piece a block
  lies in and in the headroom's pieces (below), a new piece's from its place
  on, and a take over them leaves them as zeroed (`pool-zeroed-ahead-bytes`,
  `pool-take-zero-skipped-prezeroed-bytes`); a take over bytes it has not
  reached zeroes them itself. The zeroer claims 64 KiB at a time with the
  pool's lock held, writes it with the lock let go of, and marks it zeroed
  with the lock held again; a take whose first fit holds some of the
  claimed 64 KiB waits for its write (`pool-take-claim-waits`), so a block
  lies where it would with no zeroer. No other empty piece is zeroed: it goes back
  whole. The device's release waits for the zeroer and the take workers to
  let go of the pool. So a context's takes are answered in its order, and
  never wait behind another context's growth or zeroing, nor behind the
  headroom's blocks or the pieces going back. The host keeps
  64 MiB of empty pieces ahead of the takes from the kext's take of `POOL`
  on (`Host::pool_taken`), each 16 MiB, metal2vulkan-runtime's unit, so a take
  grows the pool only where those pieces have no room for it, as a take longer
  than a unit does. An empty piece above them goes back to rt 5 s after it
  emptied, but while the guest presents, such pieces stay until its first half
  second with no present and no committed command buffer, or for 5 minutes,
  since a driver's free may hold a frame's submits; a guest that commits and
  presents nothing gives them back one every 5 s (`pool.rs`, "While the guest
  draws"). The answer is
  the block's offset in the pool and its length, the bytes asked for rounded
  up to 64 KiB, every byte zero, or `REFUSED` where the pool has no room;
  where the guest took `POOL_ADDRESSES` (below), also its GPU address. The
  kext maps the block into the process, read and write and write-back, as a
  range of its own, and answers its address, offset and length, and its GPU
  address where the process asks for a fourth output. The bundle
  writes none of its zeros again; the slab's buffers are zeroed only where
  one reuses a range another freed in it. The take happens on the thread
  whose buffer found no room, and only then: nothing is taken ahead.
- **No deadline.** The kext waits for a take's answer with no deadline,
  `THREAD_UNINT`, where its other asks behind the host's work wait with none
  interruptibly (*How a waiter waits*). A take ends at its answer, its
  context's close or the device's reset; the host gives back the block of a
  take whose context closed first and sends no answer. Where the host stops
  answering (the library stalled), each taking thread waits holding one of
  the kext's 16 waiters for the device's own asks, and a kill of its process
  completes only once the host answers; the process's other threads, and
  other processes, go on, their asks ending at their processes' kills. A
  paused VM runs no guest thread. The kext resets the device only at its
  start, before a process can open it, and at its stop, once every process
  closed it.
- **A heap.** The bundle makes each block one Shared Placement heap,
  `HEAP_OVER_POOL` (an `RgfxHeapOverHostMemory` whose `region_offset` is the
  block's offset in the pool) at the block's GPU address where the host gave
  one, else at one it picks, and places the slab's buffers in it. The host
  makes it over the block's bytes in place, as `HEAP_OVER_HOST_MEMORY` makes
  one over a region block; a span outside the blocks the sender's context
  holds is a bad reference. The heap holds the block.
- **Its GPU address.** The device offers `POOL_ADDRESSES` (feature bit 59)
  wherever it offers `POOL`, and both kexts take it (kext feature bit
  1 << 16 `PoolAddresses`, `PoolTake`'s fourth output). Where the guest took
  it, each `POOL_BLOCK` that answers `OK` carries the block's GPU address
  (`RgfxPoolBlock.gpu_address`, at byte 40 of 48; a kext that reads 40 bytes
  reads the rest of the answer as before), and the bundle, where its kext
  answers the fourth output, makes the block's heap there, picking no address
  of the context's and giving none back at the heap's destroy; its buffers
  lie at their offsets from it. The address is the block's Vulkan device address
  on metal2vulkan-runtime's device. A guest that did not take the bit reads 0
  there and picks its heaps' addresses itself, as before.
- **A give.** When a slab goes (2 s after its last buffer at most, "Empty
  slabs kept", below), the bundle destroys its heap and gives the block back
  (selector 17, `PoolGive`); every call into the
  kext first posts the destroys the control ring holds, so the heap's
  destroy goes first. The kext takes the block's mapping out of the process,
  then posts `POOL_GIVE`, after every message the process posted before. The
  host refuses it while an object lies in the block, and otherwise answers
  once every command buffer the host has begun for the context has finished,
  and only then does the block go back to the pool. A command buffer posted
  on a ring and not yet begun is not waited for. A context's close takes
  every mapping out of the process before its `CONTEXT_CLOSE`, which gives
  back every block the context still holds the same way. The device's reset
  frees every block at once.
- **What moves.** Buffers' slabs: a class's and a large buffer's own,
  and so every buffer that lies in one, upload chunks and Managed buffers'
  copies among them; and a Shared heap, which an Apple GPU's device makes
  (an arm64 guest's), a block of its own of the heap's size rounded up to
  64 KiB, made one `HEAP_OVER_POOL` of the heap's size, type and options.
  None of them falls back to the region: a buffer the
  pool has no block for is nil, as is a Shared heap, and an upload chunk
  none, which fails its command buffer as out of memory. The rings, command buffers' bodies,
  surface copy blocks, the scanout and the cursor stay in the region, and
  the ICB slots where they were (the kext's chunks, else the region).
- **Where a Shared heap's bytes lie.** Over its block, as made, and where
  the GPU has memory of its own (`hasUnifiedMemory` NO), in that memory from
  the post of the first command buffer that names the heap or a buffer in it
  until an app asks for what only the block can give: a buffer's `contents`,
  a GPU address in the heap, a texture in it. macOS 27's MPSGraph keeps a
  graph's intermediates in Shared heaps and never asks, and over the block
  every kernel read and write of them crosses the PCIe link. The bundle makes
  the heap again under its own id, `HEAP_CREATE` as a Private one and later
  `HEAP_OVER_POOL` over its block, and each buffer in it with
  `BUFFER_AT_OFFSET`, so the host sees only commands it had: it lets go of
  what an id named before once nothing uses that any more. The heap reads zero
  there, as the host zeroes each heap it makes in a Private block ("A block's
  bytes", below). The first ask waits
  for the command buffers in flight that name the heap, has the bytes copied
  once into the block and leaves the heap there for good, so the CPU and the
  GPU never have two copies to keep in step. A heap goes to the GPU's memory
  only while the process's such heaps take at most half of
  `recommendedMaxWorkingSetSize` and all it holds at most the whole, and only
  by a command buffer that cannot wait for the app: one that waits for an
  event not yet at its value, and any posted while the process has such a one
  posted, runs with the heaps it names over their blocks. A heap that hadn't
  gone yet goes at the next commit that names it once none before it is in
  flight and nothing waits, with one copy of the bytes the GPU wrote; one that
  had is back over its block for good, so none goes back and forth. A process that
  asked for eight such heaps' bytes, and for more than half of all that went,
  keeps its next heaps over their blocks. The block stays the heap's
  throughout (`RgfxHeapHome.hpp`).
- **Empty slabs kept.** A class keeps two empty slabs of the pool, and
  large buffers' own slabs are cached, as the region's are ("Shared and
  Managed buffers lie in slabs", above), each for 2 s at most, the cache up
  to a sixteenth of the guest's RAM (the kext reads the pool's length,
  `POOL_LENGTH`, and tells the bundle nothing of it). A kept or cached block
  is its process's alone for those 2 s: a take that finds no block lets go of
  its own process's kept and cached slabs and asks again (above, "Where no
  source has memory for a new slab"),
  never another's, so where the pool is full (its range holds as many bytes
  as the host GPU's memory heaps, at most the guest's RAM, docs/qemu.md "The
  guest's Shared pool", and the host's memory backs it) another process's take may be refused for up
  to 2 s where it would have found a block. Without them, a process that makes a
  buffer and frees it again and again in an otherwise empty class takes a
  block, makes a heap over it and gives the block back for each buffer, and
  as each new slab doubles its class's next one, the block is 16 MiB for a
  buffer of a page, which the host zeroes as it gives it: the slab churn
  lines of an x86-64 guest on a Windows host counted one process making and
  letting go about 17 such slabs a second, none taken from again. On the
  Radeon 780M host (an x86-64 macOS guest's boot to its desktop, a window
  dragged for 31 s, and a GPU benchmark's run) the kept slabs were taken from
  again 5 times before the desktop and never in the drag or the benchmark.
  The bundle's churn line carries the pool's takes too: blocks taken and
  given back, takes refused, and how long the takes waited for the host.

**Private blocks.** Where the guest took `PRIVATE_BLOCKS` (feature bit 60),
a context's Private objects lie in blocks of GPU addresses the host gives the
context, rather than in the context's own range: its Private buffers
(`BUFFER_CREATE`), its heaps that are not Shared (`HEAP_CREATE`) and its
Managed buffers' GPU copies (`MANAGED_BUFFER_CREATE`), but where it took `MANAGED_AT_COPY` ("Managed
buffers at their copies", below). Every host offers the bit, and both kexts take
it (kext feature bit 1 << 17 `PrivateBlocks`); the bundle uses blocks where
its kext sets that bit and the device took the feature.
- **A take.** Where no block the context holds has room for a pick, the
  bundle asks the kext for one (selector 18, `PrivateTake`): 16 MiB
  (`kPrivateBlockBytes`), metal2vulkan-runtime's allocation unit, which its block
  maker makes ahead of need, so the host answers it with no allocation of
  the driver's in the take. Where the pick's span and alignment are more,
  the block is the pick's own: their length rounded up to 64 KiB, holding
  that pick alone, which rt allocates in the take. The kext
  posts the context's `PRIVATE_TAKE` on ring 0 and waits for its answer,
  `PRIVATE_BLOCK`, with no deadline, as it waits for a pool take: the block's
  GPU address and its length, at least the bytes asked for rounded up to
  64 KiB, or `REFUSED` where the host has no block for it. The kext maps
  nothing and keeps no list of blocks: the host holds each against the
  context. The take happens on the thread whose create found no room, and
  only then.
- **A block's bytes.** Neither a take nor a give zeroes a block, so it comes
  with what another process may have left in it, and a range used again with
  what its last object did. The host zeroes the range of each buffer and heap
  it makes there, with a GPU fill that nothing waits for: after the work that
  named the range's last object, whose destroy comes only once that work has
  completed, and before every command buffer the guest posts after the create,
  on any queue.
- **What a block holds.** A take says what the context will place in its block,
  the `PRIVATE_TAKE`'s `holds`: `RGFX_PRIVATE_HOLDS_BUFFERS`, buffers alone, or
  `RGFX_PRIVATE_HOLDS_ANYTHING`. The bundle takes one kind for its Private
  buffers and its Managed buffers' GPU copies and the other for its heaps, and
  picks an object's address only in the blocks of its kind, so a heap and a
  buffer never share one. Few GPUs need that, so a host that has no use for two
  kinds of memory says in each take's answer that it mixes (`PRIVATE_BLOCK`'s
  `mixes`, `RGFX_PRIVATE_MIXES`): the bundle then lays both kinds in the blocks
  for anything, that one among them, whatever it was taken for, and the host
  keeps each block as one for anything. The word is each answer's, no feature
  bit: a VM resumed on a host of the other sort learns it at its next take. The
  blocks it holds stay as they were given, so where it had mixed before, a
  texture over a buffer in one of them may still lie in memory a driver
  compresses, which the runtime counts (`rt-textures-over-compressible-block`),
  while its next blocks for buffers hold buffers alone. Kept apart, a process
  that makes no heap takes the blocks it would without the two kinds. One that
  makes both takes more, as its buffers no longer fill what its heaps leave of
  their blocks: a guest running a test program of heaps of 9 and 40 MiB among
  buffers of 0.25 to 20 MiB held 549 MiB of blocks at most, and 457 MiB before,
  where its desktop alone held no more (**measured** on an Iris Xe, a macOS
  14.8.10 guest). On a host that mixes, the same program held what it did before
  the two kinds (**measured** on a Radeon RX 7900 XTX: 561 MiB of blocks at
  most, and 674 MiB kept apart).

  A host keeps the kinds apart only where rt has other memory for the buffers
  (its `Device::keeps_buffer_blocks_apart`): on an NVIDIA card with resizable
  BAR on, from driver 580, whose memory that the host sees is on the card's main
  heap and is never compressed. With resizable BAR off, blocks of both kinds
  would come of one memory, and the host mixes. In ordinary use keeping them
  apart took about 32 to 64 MiB of blocks (**measured** on a GeForce RTX 2080 of
  8 GiB with resizable BAR off, which was told to keep them apart until the host
  took rt's word, a macOS 14.8.10 guest, one boot of each):

  | in use | blocks before the two kinds | kept apart | mixed again |
  |---|---|---|---|
  | the desktop | 160 MiB | 208 MiB | 176 MiB |
  | and Safari with three pages | 768 MiB | 832 MiB | 720 MiB |
  | and a full-HD film in a fourth, after 20 s | 784 MiB | 848 MiB | 752 MiB |
  | after 45 s | 784 MiB | 816 MiB | 752 MiB |
  | after 70 s | 784 MiB | 816 MiB | 752 MiB |

  The figures compare only roughly: at the desktop two boots of one version
  differed by as much as 48 MiB, the first build was older in more than this,
  metal2vulkan's version too, and in the last boot each moment is counted from
  the page being drawn, not from its opening. The driver's account of the
  process was 30 to 180 MiB below the boot kept apart at the same moments.

  The word is a promise that lets the host give the buffers' blocks memory that
  a texture of the GPU's own layout cannot lie in. The textures over a buffer's
  bytes can: they are linear, or images of their own the host copies the bytes
  into. A driver may keep the memory of the other blocks compressed, and then
  read a buffer's bytes there raw through the texture over them. The host keeps
  the word with the block, a suspended VM's too, and refuses a `HEAP_CREATE` any
  byte of which lies in a block of the sender's for buffers alone, but where it
  mixes. The word has no feature bit: a host that does not know it reads it
  nowhere and gives a block that holds anything, and 0, what a guest that does
  not know it sends, asks for one, as does any value the host does not know. The
  user client's `PrivateTake` carries it as a second input and the answer's word
  as a third output, which a kext that takes them says with its feature bits 1
  << 33 `PrivateHolds` and 1 << 35 `PrivateMixes`; a bundle beside a kext
  without the latter keeps the kinds apart, as does one beside a host that says
  nothing. A texture over a buffer placed in a heap keeps the heap's memory.
- **Picks.** The bundle picks an object's address in its blocks of the object's
  kind as it picks one in its range: next fit through the blocks in address
  order, each pick holding its span on the 32 KiB granule (its pages and a
  guard page), a freed span picked again only once the picks wrap round. Free ranges never
  join across blocks, so no pick spans two of them, side by side as the host
  may give them. A heap's address lies at a multiple of 256 KiB from its
  block's first byte (`kHeapAddressAlign`), not from 0: on metal2vulkan-runtime
  the host binds a heap's texture at the heap's offset in the block's memory
  plus the texture's offset, and rt refuses a texture whose place there is
  off its image's alignment (counted as `rt-refused-heap-texture-place`).
  256 KiB is the largest image alignment measured on the hosts' GPUs (a
  multisample target on an RX 7900 XTX; 64 KiB on a Radeon 780M and an Iris
  Xe), and the block's memory starts at a multiple of 2 MiB there, which its
  address need not be.
- **Refused.** Where the host refuses a take, the bundle picks the object's
  address in the context's own range, as a guest that did not take the bit
  does, and logs the first refusal of the process. The host makes such an
  object at an address of its own, which no pointer made from the pick
  reaches, or refuses it. So the create of a buffer or heap asks the host
  for its address (`PAGES_BUFFER_ADDRESS`, below) and waits for the answer.
  One the host made is given that address and its pick goes back, and a
  buffer placed in the heap lies at the heap's address plus its offset. One
  the host refused is nil to the app, as Metal answers where memory runs
  out: no address would be safe for it, as metal2vulkan's shaders read
  zeros at a null pointer only in its first 64 KiB. No load makes such a
  buffer or heap again at the address the guest holds, so while one lives a
  suspend is refused and the VM runs on (`decode/record.rs`, `again`).
- **A give.** When a block's last object goes and the context holds another
  empty block of its kind, the bundle gives the block back (selector 22,
  `PrivateGive`); the one empty block left of each kind is kept for the next
  picks. A pick's own block goes back with its pick. Every call into the
  kext first posts the destroys the control ring holds, so the last object's
  destroy goes first. The kext posts `PRIVATE_GIVE` and returns. The host
  refuses it while an object of the context's still lies in the block, answers
  `NOT_FOUND` for a block the context does not hold, and otherwise lets the
  block go once every command buffer the host has begun for the context has
  finished. A command buffer posted on a ring and not yet begun is not waited
  for. A context's `CONTEXT_CLOSE` lets go of every block it still holds, and
  the device's reset of every block.
- **Its addresses.** On metal2vulkan-runtime's device a block is device memory no
  process maps, its address the memory's Vulkan device address, and the host
  answers the whole block it took. On a platform that gives no Private blocks
  (the testkit's), the host picks a block's addresses in `[2^44, 2^45)`,
  below the Shared pool's and every context's range, where the platform
  places none of its own
  ranges: next fit, as it picks the pool's
  (`crates/reims-vgpu/src/pool/addresses.rs`, `private_blocks.rs`), with no
  memory behind them; the platform pins each object made there, as it pins
  the guest's picks. A buffer made in a block reads zero from its create, as
  one made in the context's range does.
- **What the guest sees.** The `gpuAddress` of a Private buffer, a heap that
  is not Shared and the buffers in it, and a Managed buffer (but at its copy,
  below) lies in `[2^44, 2^45)` on the Vulkan platform, and wherever the
  host's device memory lies on metal2vulkan-runtime's, rather than in the context's range in
  `[2^46, 2^47)`. Shared buffers, the pool's heaps and no-copy buffers keep
  theirs.

**No-copy buffers.** `newBufferWithBytesNoCopy:` over bytes in a block of the
process's lies over them in place (`BUFFER_OVER_HOST_MEMORY` at their offset).
Metal makes one over any range the process maps readable, at any alignment:
malloc'd, `vm_allocate`d, read-only, or a file mapping (measured on an M3 Max,
16 KiB and 4 KiB pages). Writable Shared or Managed memory the kext wires lies
in place (`PagesBlock`, `BUFFER_OVER_PAGES`), but where it shares its first or
last line of 64 bytes with other bytes of the program's ("A line of its own",
below). A Managed one is a Managed buffer
whose CPU copy is the Shared buffer over the pages (`MANAGED_BUFFER_CREATE`, as
a slab's, above): two copies where the host's GPU has memory of its own,
as the AMD Radeon Pro 5300M's no-copy Managed buffer is, its GPU copy filled
from the pages at the create, and one copy, over the pages, where the GPU
shares the CPU's memory, as the Intel UHD 630's is (dgpu-oracle.md Q3). Its
`didModifyRange:`, and a blit's synchronize of it or of a texture over it, go
to the host as any Managed buffer's do; Apple's OpenCL makes them around its
maps of a buffer's memory. Shared memory the process maps read-only lies in
place too, where the device took `READ_ONLY_PAGES`: the kext wires it for
reading alone and marks its block read-only, and the buffer over it is made
with `MTLResourceOptions` bit 24, sent to the host alone (the buffer's options
answer the app's, as Metal's leave the bit out), whose GPU writes the host
drops as Metal drops them: Metal makes a buffer over read-only memory whose GPU
reads see the memory and whose blit fills and kernel stores complete with their
writes dropped, a file mapped under it unchanged (the AMD 5300M and the Intel
UHD 630, `oracle_bundle` `nocopy.ro`; the M3, accuracy-ledger.md
`read-only-pages-written`, whose row the host's drop follows). A texture over
such a buffer takes the same answers: a draw's, a kernel's or a blit's write of
it completes, dropped, and so does a render pass that stores into it or
resolves into it, its stores and resolves dropped with the buffer's other
writes, as the 5300M and the UHD 630 complete one over pages the process maps
read-only, the pages unchanged; the M3 fails its command buffer with a page
fault (`PageFault`). The host counts such a pass, `rt-copied-store-outs`, the
process's first with a line (accuracy-ledger.md `read-only-pages-written`,
dgpu-oracle.md Q38). Over any other
memory (read-only Managed memory, whose copies the host would write back to
its pages; read-only memory where the kext makes no block of it; a Managed
buffer's where the device makes no Managed buffer over a Shared one; or memory
the kext or host makes no pages block of) the buffer lies
over a range of a slab of its own options, as a device buffer of them does
("Shared and Managed buffers lie in slabs"). `contents` stays the app's pointer.
The bundle maps the memory's pages a second time as it makes the buffer, and
syncs through that mapping, so an app that unmaps or protects its memory, or maps
other memory at its address, leaves the buffer the pages of its make, as Metal's
kernel side holds them; the buffer's end unmaps it. Where the kernel makes no
second mapping (`MAP_JIT` memory), the syncs read the app's address. The
mapping's pages are entered at the first sync, not at the make.
The range syncs with the memory as the IOSurface copies do
(Decided 14): from the memory before the commit of each command buffer that uses
the buffer, and back to it as one that may write it completes, before its
completion is reported. Each side's bytes that moved since the two last agreed go
to the other, byte by byte, so CPU and GPU writes beside each other both stand
(`guest/bundle/src/RgfxMemoryShadow.hpp`). A GPU write shows in the memory at
its command buffer's completion, or as a shared event's value rises, before the
program sees either, not as it runs: a CPU that polls a word the GPU writes in
the middle of a command buffer sees the memory without what it wrote before. Memory mapped read-only is
never written back and keeps no agreed copy: the whole of it is written into
the range before each commit that uses it, with no compare, so the GPU's writes
to the range are dropped at the next such commit, as Metal's are dropped. A
read-only Managed buffer on a GPU with memory of its own syncs at no commit: the
GPU reads the host's copy of it, which takes the range's bytes at the make and at
a `didModifyRange:` alone, and the bundle writes the memory into the range before
it sends that. A write the program tells nothing of never reaches the GPU, as on
the AMD 5300M (dgpu-oracle.md Q3). The bundle counts the commits that sync each
kind, the bytes and the time, and logs the process's totals at the info level
within a minute of a change.

**A line of its own.** Some GPUs put a whole line of 64 bytes back for a write of
a part of it: an Iris Xe under Mesa's driver for every kind of write, in place or
through an import alike, and a UHD 630 under Windows for a shader's stores
(measured by metal2vulkan-runtime's `tests::line_bytes`). What a CPU stores into
the line's other bytes while the GPU works is then replaced by what they held
before. A program makes no-copy buffers of its malloc blocks, so those bytes can
be another thread's new object: a mask of 14x14 bytes in a block of 224 ends in
the line the next block starts in, and the object made there while the GPU drew
the mask got back the first word the free block had held. So writable
memory whose first or last line holds bytes that are not the buffer's takes a
range of a slab, synced with it (`rgfxSharesALine`), whose write-back stores the
buffer's own bytes alone; on every host, since no Vulkan property says which GPU
does it. The rest of the last line counts as the buffer's own only where
the buffer is longer than 64 KiB and that is the end of a malloc block made for its
length. Memory the GPU's writes never reach (read-only) stays in place. The
bundle counts these buffers and their bytes in the shadows' totals. One
difference from Metal comes with it: two buffers over the same bytes each have a
range of their own, so what the GPU writes through one shows through the other to
command buffers committed after the write's completed, where Metal's lie in the
same pages. The totals count each buffer made over bytes that a command buffer in
flight may write through such a range, and each commit that uses another range of
them. Nothing else
the GPU writes shares a line with a program's own allocations: a slab's ranges and
the pools' are whole 4 KiB pages, a heap's resources lie 64 bytes apart at the
least, and a surface has whole pages.

**The memory a large no-copy buffer leaves.** The kext wires a no-copy buffer's
pages for the buffer's life, and wired pages can be neither compressed nor
written out, so large ones take memory from the whole guest: each buffer of
Apple's OpenCL is such a one (measured: 5 GiB of buffers wired 5 GiB of a macOS
26.7.2 guest's 8), and a guest of 8 GiB with 7 GiB of them stopped (macOS
11.7.10). So the bundle makes one of 16 MiB or more only where it leaves 768 MiB
of the guest's memory unwired, whoever wired the rest, by the kernel's own count
of wired pages (`RgfxWireRoom.hpp`, which says what a guest did with less).
Where it would leave less, the bundle waits up to 2 s for memory on its way back
(a released buffer's, an ended process's), then asks the kext for a block over
memory another block wires already (`kRgfxPagesWiredAlready`), as another
process's over memory both map is. The kext refuses any other, and the app's
buffer is nil, as Metal answers one it cannot place, with no copy in a slab; the
bundle logs a process's first. Smaller buffers and WindowServer's are made as
before.

**Unchanging pages.** Read-only memory under a no-copy buffer is read from a
copy where the host's GPU cannot import it as it is, so memory that provably
cannot change is named so, and the host reads it once (`UNCHANGING_PAGES`).
"Cannot change" is the guest OS's word, read once at the buffer's make, never a
compare of the bytes. The bundle names two kinds, both in one VM region whose
maximum protection has no write:
- a file's pages, each one the file's own, where the file's volume is mounted
  read-only;
- anonymous memory no one else can write: a copy pending on the region's own
  object (`SM_COW` at shadow depth 0), or, where the kext sets
  `SoleHolderPages`, an object the mapping alone holds.

The clauses, the kernel source each rests on and what they leave out:
`guest/bundle/src/RgfxFilePages.hpp`. `guest/bundle/tools/sole_holder_probe.c`,
which a guest's boot check runs, checks them on a new macOS.

The block is of the app's own memory, as every pages block is. The kext wires it
for reading and marks its `SURFACE_PAGES` `RGFX_SURFACE_PAGES_UNCHANGING` (and
`_COPY_ON_WRITE`); it refuses a sole holder's block where one of its own
writable wires covers a page (`guest/kext/src/RgfxPagesBlock.hpp`), and the
bundle then asks for a read-only block. The host copies an unchanging block's
pages into its copy once and never compares them; it writes them again only
after a command buffer that can write the copy, as Metal drops the GPU's writes
there (`crates/reims-vgpu-vulkan/src/rt_platform/copied.rs`). The guest's word
ends with the block's release: the pages may be other memory's then, so the host
keeps no copy of them past it, and copies them again for a later block over the
same pages.

Memory that is neither takes a read-only block, with why not in the block's
flags (`RGFX_PAGES_WHY_*`), a diagnostic the host counts its copies by.

**The host's memory for its copies.** The host's copy of a read-only block, one
of unchanging pages too, is as long as the block, in memory beside the guest's.
A program that lays buffers over gigabytes of files, as one that runs a language
model does, takes as many of the host's, which would run out. So the kext marks
each such block `RGFX_SURFACE_PAGES_REFUSABLE`, but WindowServer's, where the
device offers `PAGES_NO_MEMORY`. The host answers one of 16 MiB or more
`RGFX_STATUS_NO_MEMORY` where its copy would leave the host less than 2 GiB and a
sixteenth of its memory, past the guest's RAM not touched yet and the copies it
owes for blocks named before, or less than 1 GiB of what the VM's GPU may hold of
the host's memory, at most as much as the guest's RAM
(`crates/reims-vgpu/src/graphics/decode/surface_pages/copy_room.rs`). Before
that it lets go of the copies it keeps for no block, whose room then counts. The
kext answers the bundle `kIOReturnCannotWire`, the bundle asks again for half a
second, and the app's buffer is nil, as where the guest itself has too little
memory left to wire. The program's thread waits meanwhile, so the buffers refused
after it are asked for once each, with no wait, until ten seconds have passed
with no refusal (`RgfxCopyAsks`, `RgfxWireRoom.hpp`). The host counts the
refusals (`read-only-pages-no-memory`) and logs the first.

**Why such a file is copied, not read in place** (decided 2026-12-28). A block
over a file on a writable volume could be imported as it lies and copied only
where a shader may write it or keeps its address. No kind of GPU gains enough by
it. A 256 MiB file lay in 16,400 to 46,500 runs of an x86-64 macOS 26 guest's
pages (**measured**), and programs ask for gigabytes:
- NVIDIA (RTX 2080, **measured**): a submission costs the same with none and with
  1 GiB imported in 196,608 runs, 2 µs to submit and 40 µs to its fence. But an
  import by pointer takes a kernel mapping a run. A quarter of a
  `vm.max_map_count` of 1,048,576, the most to be taken with QEMU's own maps at
  stake, holds 1.4 to 4 GiB of such files, and of the kernel's default of 65,530
  0.1 to 0.25 GiB. The rest would be copied as now.
- Intel (Iris Xe, **measured**): a submission costs 0.5 µs more for each import,
  whatever its bytes and runs. It imports by pointer as well, within the same
  mappings.
- AMD: the pages go in as dma-bufs of at most 1,024 runs, each 0.55 µs a
  submission (`crates/reims-vgpu-vulkan/src/os/linux/dma_buf.rs`), so 8 GiB cost
  each submission 0.3 to 0.8 ms.

The mappings themselves slow nothing (**measured** up to 900,000 of them: page
faults, maps and unmaps as with none, 0.4 s more at the exit); only their limit
counts. Against those gigabytes stand a check in the kext that the process may
write the file, a copy forced wherever a buffer's address can leave, and the
guest's files open to a GPU write where either is wrong.

**Import addresses.** Where the guest took `IMPORT_ADDRESSES` (feature bit
61), a no-copy buffer over a pages block lies at the GPU address the host
gives the block's view, rather than at a pick in the context's range. Every
host offers the bit, and both kexts take it (kext feature bit 1 << 18
`ImportAddresses`); the bundle uses it where its kext sets that bit and the
device took the feature.
- **The answer.** Where the guest took the bit, the host answers a pages
  block's `SURFACE_PAGES` with an `RgfxPagesAnswer`: the `COMPLETE`'s 24
  bytes, then the GPU address of the block's view at byte 24 of 32, 0 where
  it gives none. A kext that reads 24 bytes reads the answer as before. The
  kext returns the address as `PagesBlock`'s third output where the bundle
  asks for three outputs, and 0 where the answer was not `OK` or carried
  none. The blocks of the kext's own chunks (`PagesChunked`) are given none.
- **Where buffers lie.** The bundle makes each `BUFFER_OVER_PAGES` over such
  a block at the view's address plus the buffer's offset in the view (its
  pointer's offset in its first page). It picks no address in the context's
  range for it and gives none back at its destroy. A no-copy buffer over the
  same bytes as a live one joins its block, and so lies at the same address. A
  Managed no-copy buffer's CPU copy, the Shared buffer over the pages, lies
  there; the Managed buffer's own address is its GPU copy's, as before, or its
  CPU copy's where the guest took `MANAGED_AT_COPY`. Where the address is 0, the
  bundle picks one in the context's range, as a guest that did not take the bit
  does.
- **Its address.** On metal2vulkan-runtime's device the address is the Vulkan
  device address of the import of the block's pages. A block of memory the
  process maps read-only is given its import's address as any block is, and
  its buffers lie in the import, which is over a copy of the pages that takes
  the GPU's writes in the pages' place, so none reaches them, as Metal drops
  them.
- **What the guest sees.** The `gpuAddress` of a no-copy Shared buffer over
  memory the kext wires lies at its pages' import, rather than in the
  context's range in `[2^46, 2^47)`. Two no-copy buffers over the same bytes
  answer the same `gpuAddress`, where each had a pick of its own before.
  Buffers over memory the bundle copies, and Managed ones keep theirs.
- **Addresses given later.** Where the guest also took
  `IMPORT_ADDRESSES_LATER` (feature bit 9), the host answers a pages block's
  `SURFACE_PAGES` once it has checked and kept the block's runs, with the
  address 0, and then makes the view and gives it its address on the same
  surface-worker job, before the block settles. On metal2vulkan-runtime's device
  that is the import of the block's pages, which the guest's no-copy call then
  no longer waits for. The
  sender's later messages that name the block (its `BUFFER_OVER_PAGES`, and
  the textures and command buffers over those buffers) wait for the block to
  settle on the host's side, as they wait for its view elsewhere. The bundle
  makes each `BUFFER_OVER_PAGES` over such a block at `gpu_address` 0, which
  the host places at the view's address plus the buffer's offset, where it
  would lie had the answer carried the address: what `gpuAddress` answers is
  unchanged. The bundle learns the address only where the process asks for it,
  with `PAGES_BUFFER_ADDRESS` (ring 0, `0x23d`), answered by an
  `RgfxPagesAnswer` once the buffer is made. The same ask answers any buffer,
  heap or texture of the sender's, `REFUSED` where the host refused its create:
  the bundle asks it of a Private buffer or heap it had no block for ("Refused",
  above), of a texture where the host has little memory left ("A texture the
  host has no memory for"), and of its copy reserve ("Managed storage"), of which it keeps only
  that the host made it, so a resumed VM's reserve may lie at another
  address. A host offers the bit only where its platform imports the views as
  blocks it knows (`ViewImports`), as the Vulkan platform does. A Windows
  host does not offer it: an import by the pages' pointer may write
  bytes of the pages back there as it found them (measured, as for "The
  surface hold"), and the process may write its memory as soon as its no-copy
  call returns, so the answer, and the call, wait for the import. The host
  counts those waits, their time and the longest (`rt-pages-import-waits`,
  `rt-pages-import-wait-ns`, `rt-pages-import-wait-max-ns`).
- **Small buffers that only textures read.** The guest's compositor makes a
  no-copy buffer of a page or two for each icon and line of a menu, 36 to 81
  of them, lays one tiled texture over each and uses the buffer for nothing
  else (measured 2026-12-26, a macOS 26.7.2 guest). So where the host answers
  a pages block of 64 KiB or less with no address, it makes the block no view:
  the block's `BUFFER_OVER_PAGES` stands for a buffer not made yet, and a tiled
  texture over it for one filled from the pages. The commit that first uses
  such textures maps the pages of all of them side by side and imports that
  once, the GPU copies each texture from there, and the import goes as that
  work retires. Whatever else names the buffer makes it and its block's view
  there and then: its `PAGES_BUFFER_ADDRESS`, a binding, a copy, another
  texture. A guest sees no difference. A block made again over pages that were
  left so lately has its view at once, and keeps it in the views' cache
  (`crates/reims-vgpu/src/graphics/decode/late_pages.rs`). A host that does not
  offer `IMPORT_ADDRESSES_LATER` makes every view before its answer.

**Every surface cached.** Where the guest took `SURFACE_CACHE_EVERY` (feature
bit 62), the host's GPU form of every IOSurface is its device cache: it keeps
one for every block in place named cached, lays no texture over a surface's
pages, and refuses a block in place named uncached. A host offers it where its
platform caches every surface, as metal2vulkan-runtime's does, and it offers
`POOL`; both kexts take it, read with `SURFACE_CACHE`. A surface's copy block
is then a second copy beside the device cache its other holders use, so the
guest keeps it only as the fallback, counted by why.
- **The kext.** A block in place is cached or not made. An ask in place that
  names no surface, or asks no cache (the bundle's video outputs where the
  host lands no picture in one), is refused before anything is posted
  (`uncacheable`); one whose IOSurface device cache the kext cannot make, or
  whose deferral comes back uncached, goes back as if never made, nothing
  posted (`no device cache`). Its tables grow rather than
  refuse: a block's holders past 16 into an array of its own, doubled each
  time; the table of the surfaces' blocks by chunks of 512 entries, up to 32,
  which never move, before a dormant block gives its entry; and the table of
  the cached surfaces into a larger array. It counts the asks in place it
  refuses by why, and the copy blocks made and held again, logging the first
  of each, with all of them and the growths on a line beside the dormancy
  line ("every surface cached").
- **The bundle.** A view not in place is still a copy, made as before, never
  nil: counted by why (`RgfxSurfaceCopyReason`) in the minute's surface copies
  line. The reasons are alignment; unsupported, where the device uses no
  surface in place; refused by the kext; no room in the kext; asked uncached
  where every surface is cached, the kext's `uncacheable`; and refused by the
  device, which refused the surface's pages. The kext answers the last three
  alike, and the bundle tells them apart by the ask and by the device's
  `SURFACE_PAGES` and `SURFACE_CACHE_EVERY`. The line is logged at the
  default level where a copy was made in that minute, and the first of each
  reason logged at the default level with the surface's format and shape
  (`rgfxIOSurfaceSetCacheEvery`). A plane goes in place where its offset and
  rows are multiples of 4 bytes, of its own element and of the texel of the
  texture that makes the view, rather than of the host's linear texture
  alignment (`copyMultiple`): the host's textures over it are views of images
  it fills from the plane's place and pitch in the cache and writes back
  there, by copies that address them in texels of the view's format, and a
  copy's place in a buffer is a multiple of 4 on a queue that only copies
  (`kShapeCopyAlign`). Rows with no padding lie so: a HEIC's pictures 356
  across, decoded at 356 bytes a row. A later texture of a larger texel, of
  which the rows in place are no whole number, lies over a copy of the
  process's own beside the view in place, counted for alignment. Metal is
  taken to make such a texture: over a plane it checks the descriptor alone,
  not the plane's rows (measured on both x86 Macs, `dgpu-oracle.md`, Q20,
  with textures wider than their plane and of another format's bytes; no
  case had rows of no whole number of texels, so that is inferred). The copy
  syncs through the pages: before a commit, with what the GPU wrote in place
  in command buffers committed before; and, written by the GPU, at its
  buffer's completion, for the command buffers committed after. Between the
  two within one command buffer it does not follow. The buffer over
  a copy names no GPU address, as one over a surface in place names none: the
  host would not keep it, so the textures over either answer 0.
- **What the guest sees.** No Metal answer changes: a texture over a surface
  is in place or over a copy, as before. A process's surface whose block the
  kext refused uncacheable or uncached is a copy where it lay in place
  uncached before; on the host that offers the bit, the host refused such a
  block's pages all the same. A surface whose planes lie at multiples of 4
  bytes and of their elements but not of the host's alignment is in place
  where it was a copy.
- **The host.** It makes no view of a surface's pages, nor a buffer over
  them, for a block named cached: each fill and download of the cache goes
  through Shared pieces that the host's CPU fills from the pages, or empties
  into them once the GPU's copy is done, through its mapping of the guest's
  RAM (`decode/surface_cache.rs`, "Staged copies"). Runs that are not the
  surface's bytes in whole guest pages, or that the host maps no part of, are
  refused.

**Managed buffers at their copies.** Where the guest took `MANAGED_AT_COPY`
(feature bit 63), a Managed buffer's `gpuAddress` is its CPU copy's: on a GPU
that shares the CPU's memory a Managed buffer is its bytes, one copy, so the
address the guest's pointers hold is the address of those bytes. A host offers
it where its GPU shares the CPU's memory, its platform keeps a pin only inside
a block it knows (metal2vulkan-runtime's), and the slabs' copies lie in such
blocks: the Shared pool's, or with no pool the region's, where the platform
imports each block of the region whole as one it knows
(`decode/region_stretch.rs`, "Blocks": a Windows host's). Both kexts take it
(it is carried, with no kext feature bit of its own), and the bundle reads it
from the device's features.
- **The bundle.** A `MANAGED_BUFFER_CREATE` (a slab's Managed buffer over its
  Shared copy, and a Managed no-copy buffer over its Shared buffer over the
  pages) carries the CPU copy's address as its `gpu_address`, or 0 where the
  host placed the copy (`IMPORT_ADDRESSES_LATER`), which names the same
  address and asks nothing of the host. There the app's first read of the
  buffer's `gpuAddress`, or an argument encoder's write of it, asks it with
  `PAGES_BUFFER_ADDRESS`, and the host then takes the address as held: where
  the host's driver gives no import back at its address, a VM is refused its
  suspend only while something holds one. Elsewhere it is the copy's
  first byte as the copy's create gave it, and the buffer answers that
  `gpuAddress`. The bundle takes no Private block pick and no pick in the
  context's range for it, and gives none back at its destroy: the copy's own
  address goes back with the copy, as before.
- **The host.** The platform makes the buffer at that address, a range of the
  known Shared block its CPU copy lies in: a pool block's, a region block's
  import, or a pages block's view's import. Where it does not make the buffer
  at the guest's address (a copy in no block the platform knows, a pin that is
  not the copy's bytes), the host keeps the buffer where the platform made it,
  as the same create makes it from a guest that did not take the bit: Metal
  makes the buffer, so the create is not refused, and the guest's pointers to
  it hold the address it posted. Each is counted as `managed-at-copy-unkept`,
  the first logged. A guest that did not take the bit is answered as before.
- **Where it is not offered.** On a GPU of its own memory a Managed buffer
  is two copies, and its address its GPU copy's, in a Private block, as
  before. With no pool, where the platform imports the region a stretch at a
  time (a Linux host's), a slab's heap over the region has an import of its
  own, which the platform does not know.
- **What the guest sees.** A Managed buffer's `gpuAddress` equals its CPU
  copy's: the pool or region block's address plus the copy's offset, or the
  pages block's view's import's address plus the pointer's offset in its page,
  where it lay in a Private block before, at an address the platform did not
  keep. An argument buffer or a `set*Bytes` word holding it reaches the
  buffer's bytes.

**A buffer's escaped identity.** The host reads a no-copy buffer's bytes in
place: one over bytes in a block of the process's (`BUFFER_OVER_HOST_MEMORY`),
or over pages the process maps, writable or read-only (`BUFFER_OVER_PAGES`),
Managed neither. A slab's buffer, placed in the slab's heap
(`BUFFER_AT_OFFSET`), is none. Where the device took `BUFFER_ESCAPED`, the
bundle posts `RGFX_CMD_BUFFER_ESCAPED` (the buffer's id and the act) the first
time in the buffer's life that its identity leaves the guest's Metal with no
message naming the buffer:
- the app reads its `gpuAddress`;
- an argument encoder's `setBuffer:` or `setBuffers:` writes it, or
  `setTexture:` or `setTextures:` writes a texture over it;
- the app reads the `gpuResourceID` of a texture or view over it (`gpuHandle`
  and `resourceIndex` answer through it);
- the buffer, or such a texture, joins a residency set.

A texture's or view's act names the buffer. From then on the GPU may reach the
buffer through memory alone, and the host takes it as named for its life
(`decode::escape`). The note is unwaited and changes nothing the guest
observes: the host marks the buffer and counts the escape by its act on its
counts line (`buffer-escaped-*`, beside `no-copy-buffers`, the no-copy
buffers made). A recording (`REIMS_VGPU_RECORD`, docs/api.md) holds nothing of
it: each buffer's `m2v.bufferEscaped`, for a replay player's typed stop, stands
at its make.

The note goes ahead of any command buffer that could use the identity:
- the bundle marks the buffer as it makes it, and each act reads the mark with
  one relaxed load, all an act costs after the first;
- the first act takes the buffer's lock, which no post path takes, posts the
  note on ring 0 (or holds it to go before the next commit's messages, where
  the bundle batches them), and clears the mark with a release store. A
  concurrent act waits on the lock, and a texture's mark clears only after its
  buffer's note has gone;
- a command buffer's `commit` begins with an acquire fence, which pairs with
  that release store where the committing thread's act found the mark clear,
  so the note is on ring 0, or held, before the command buffer is published;
  the post of a command buffer sends the held messages first;
- the host carries out a command buffer only after every ring-0 message its
  process published before its queue's thread took it.

A note the ring refuses leaves the mark set, so the buffer's next act posts it,
and is logged once. What the order cannot cover is a command buffer committed
before the act that reads memory the act writes: the app racing its own GPU
work. An identity handed between the app's threads through the app's own
synchronisation keeps the order through it.

An escaped buffer over pages the process maps read-only lies over a copy of
its pages on Linux and Windows, and the GPU may then read the copy through
memory, with no binding naming it, after the CPU changed the pages. Metal
requires such a reach to be made resident by the encoder (`useResource:usage:`),
which names the buffer as a use, and the Vulkan platform brings every copy a
command buffer's uses name up to date at its commit. It also brings up to date
each of the process's escaped copies at each commit whose commands may reach
memory no binding names (metal2vulkan-runtime's `reads_unbound` and
`writes_unbound`): as a read where they may only read such memory, as a write,
its GPU writes merged back or dropped, where they may write it, and declared to
the runtime either way, so it flushes the copy's block where the device's
Shared memory is not host-coherent. A commit whose commands reach their
bound slots alone syncs none of them (the Vulkan crate's
`rt_platform/copied.rs`, "And for every command buffer of its process once it
escaped" and "Declared to rt"). The host keeps each process's count of its
live escaped copies and counts each command buffer begun of a process that
holds one (`escaped-copy-commits`). The Vulkan crate's tests hold the gate
(`an_escaped_copy_no_encoder_names_is_synced_at_its_process_s_commits_on_vulkan`
and `an_escaped_copy_is_declared_to_rt_at_the_commit_that_syncs_it_on_vulkan`):
a plain blit syncs none, a kernel that may only read through an address syncs
them as reads, and a pass that may write through one syncs them both ways.

**Each pages block's view is one import.** The host imports each pages block's
view once, as a buffer over the whole view that the block's `BUFFER_OVER_PAGES`
buffers lie in. On metal2vulkan-runtime's device, where the guest took
`IMPORT_ADDRESSES`, that import is made at the block's `SURFACE_PAGES`, before
its answer or right after it, but a small block's at its first use as a buffer
("Import addresses"); else at the block's first message that needs
it. On RADV the import is one dma-buf a view, or several where its pages pass
udmabuf's limits (the Vulkan crate's `rt_platform/buffer.rs`, "Dma-bufs of the
pages"), and the driver lists every import in every submission, so each live
view is one more buffer object every `vkQueueSubmit` lists, at about 0.5 us
each. Measured on the Radeon 780M (Geekbench 7.1 Metal in a macOS 26.7.2 guest,
2026-11-14), and again at 0.49 to 0.50 us an import by metal2vulkan's own
control on 2026-11-22: at Super Resolution's midpoint about 580 such imports
were live, under about 1,573 no-copy objects, of the 945 buffer objects the
process held (about 605 of them the runtime's own memory), and a submission took
about 494 us.

**Managed storage** (Decided 4). A Managed buffer's or texture's CPU copy is
memory of its process's, which the guest maps: a buffer's a Shared buffer of
the slabs where the device takes `RGFX_FEATURE_MANAGED_BUFFER_SLABS`, else a
range of a slab ("Shared and Managed buffers lie in slabs") or a region block;
a texture's a Shared buffer of the slabs where the device takes
`RGFX_FEATURE_MANAGED_TEXTURE_SLABS`, else a region block.
- **A buffer**, on any host: a no-copy Managed buffer over its CPU copy's bytes
  at the guest's address, whose copies the platform keeps as Metal does. Where
  the GPU shares the CPU's memory that is one copy. Otherwise the Vulkan
  platform's runtime keeps a GPU copy in the GPU's memory, with the guest's
  bytes its CPU copy: copied in whole at the create, a range at each
  `didModifyRange:` before the next submission, and out whole at each
  `synchronizeResource:` where the blit encoder runs it. The bytes a
  `MANAGED_BUFFER_CREATE` says read zero (its `RgfxManagedBufferZero`, from
  `zero_from` to the length) are not copied in: the GPU writes zeros there in
  its own memory, so a buffer made with no bytes moves nothing over the GPU's
  link at its create, as a Mac's GPU copy of one starts as zeros. A guest write
  there reaches the GPU copy by a `didModifyRange:`, as Metal's does; a create
  without the tail, an older guest's, is copied in whole. Where the GPU's memory
  has no room for that copy, the buffer lies in its bytes, as a Shared one does,
  which the runtime announces. `BUFFER_DID_MODIFY_RANGE` is the platform's
  `didModifyRange:` of the range, and a blit's synchronize of the buffer the
  platform's own.
  The runtime takes a range at the commit of a command buffer whose encoders
  name the buffer, as a discrete Mac GPU does. A residency set's buffer is
  reached by its address with nothing naming it, so on the arm64 device a
  command buffer that uses a set, or is committed to a queue that holds one,
  names in a compute pass ahead of its first encoder each Managed buffer that
  joined the set or was told changed since a buffer named it
  (`RgfxResidentChanges.hpp`). First, as the host may commit a long buffer in
  parts ("A command buffer in parts"), and a range named in a later one comes
  after what the ones before it read and wrote. So a queue that holds a set
  sends no pieces, whose passes would go before it. It names the buffer
  written, so that later ranges go
  over alone and undo no write of a kernel's beside them. A commit asks a
  set's list for its count and walks nothing where it is empty. A texture over
  a buffer in no heap, which the runtime may keep in an image of its own, takes its copies
  only for an encoder that declares it: each compute and render encoder
  declares those of the sets its buffer uses, as it begins, and those of a set
  that comes to the buffer while it is open.
- **A texture** takes its form from the platform's answer of whether the GPU
  shares the CPU's memory:
  - **Shared memory:** one copy. A one-level 2D texture of one slice and
    a linear format is a texture over its block's Shared buffer; the range
    messages are checked and do nothing more. One the GPU could not use there is
    two copies, by the host's pick or as an older pair's create asks ("Which
    textures lie in place", below). A texture of any other shape (more levels, a
    2D array, a cube, a 3D texture, a block-compressed format) is two copies, as
    below: no texture over a buffer has its shape, and without the CPU copy an
    upload would be a staging blit of its own command buffer, many times a
    Managed one's (dgpu-oracle.md Q17). The guest's `getBytes:` of it reads its
    GPU copy, copied on the device: on a GPU that shares the CPU's memory
    Metal's CPU reads of a Managed texture see the GPU's writes with no
    synchronize (the Intel UHD 630 and the M3, dgpu-oracle.md Q2).
  - **Otherwise:** two copies. The object the command buffers name is the
    platform's own Managed texture, and the block sits beside it as a Shared
    buffer. `TEXTURE_REPLACE_REGION` is the platform's `replaceRegion:` from
    the block, carried out as a range message ("Range messages", below), and a
    blit encoder's `synchronizeResource:` and `synchronizeTexture:` become
    copies of the GPU's copy into the block at that point of the encoder.
- Ring 0 is carried out before any later command buffer of the process, on any
  queue, so a range message is ordered before every command buffer committed
  after it, as Metal promises.
- **ANGLE's Shared buffers are drawn from a Managed copy.** WebKit and Chromium
  run WebGL on ANGLE, which keeps what a page fills once, as most meshes are, in
  Shared buffers, but for AMD's vendor alone, where they are Managed. On a GPU
  with memory of its own each draw then read the whole mesh over the bus: on a
  Radeon RX 550, a page of 57 MB of meshes took 21 ms of GPU time a frame, and
  2.7 ms with the meshes in the card's memory. AMD's vendor is not stated for it: ANGLE
  then also stages every update of a buffer in a blit of its own, which ends the
  render pass (21 command buffers a frame for 3 on a page of 300 updates). So
  the bundle keeps the copy, and the app sees the Shared buffer it asked for.
  - Which buffers: a Shared one ANGLE's image makes (`RgfxAngleCaller.hpp`) on a
    GPU that does not share the CPU's memory. The command buffer after the eighth
    that drew it, as vertices or indices, with no question asked of it, draws
    from a Managed buffer the bundle makes over the same bytes
    (`MANAGED_BUFFER_CREATE`), and so does each one after.
  - Which image that is: WebKit's `libANGLE-shared.dylib`, and the
    `libGLESv2.dylib` of an app built on Chromium. Since Chrome 152 Chromium links
    ANGLE into the browser's framework, whose name is the product's. So a
    framework of an app's is taken for ANGLE's in the process Chromium starts with
    `--type=gpu-process`, where ANGLE runs in every product.
  - Every CPU write of ANGLE's comes with a question of the buffer: its
    `contents` before, its `storageMode` after. One asked before there is a copy
    starts the count again; one asked later puts the buffer back in place for
    good, so a buffer is drawn from one copy at most.
  - The draws are encoded with the buffer's own id, and the commit writes the
    copy's over it (`RgfxChooseDrawCopies`), so a write between the two is drawn,
    as Metal draws it. The buffer's lock orders a question against a commit.
    The copy is made with the lock let go, and is dropped if a question came
    meanwhile, as the host may have read the bytes before the write.
  - A process's copies take a quarter of the GPU's recommended working set at
    most; a buffer past it stays in place. A driver may make room on a full card
    by moving other memory out over the bus, so its refusal is no bound.
  - What the GPU may write, or reach by an address, has no copy again, a draw
    encoded before that in the same command buffer included: a buffer bound to
    any stage but the vertex one or at an index the vertex function may write, a
    blit's destination, one named by an indirect command buffer or used with a
    write usage, one whose `gpuAddress` was read, and one under a texture.
- Where the platform refuses a buffer, or a texture's GPU copy, the create is
  refused, as Metal's answers nil. Metal makes Managed resources past a
  discrete GPU's memory (measured on the AMD 5300M: 12 GiB of Managed buffers,
  three times its 4 GiB, made, used by one command buffer and read back as
  written), and the platform does too (the Vulkan platform's runtime places a
  texture in system memory past a full device-local heap, and lays a buffer in
  its bytes), so it refuses one only where that memory is gone as well.
- A buffer comes from `BUFFER_OVER_HOST_MEMORY` with Managed options; a texture
  from `MANAGED_TEXTURE_CREATE`, which names the copy's Shared buffer and the
  texel block of its format (bytes, width, height). The host reads the copy
  where the buffer's contents lie: its block, its heap's bytes at its offset
  (over a block or the Shared pool), or a pages block's view. Both sides
  compute the copy's linear layout from it (`crates/reims-vgpu-graphics/src/managed.rs`,
  `guest/bundle/src/RgfxManagedLayout.hpp`): levels in order, then slices,
  images and rows of blocks, each row rounded up to 256 bytes.
- **Which textures lie in place.** On shared memory a texture over its CPU
  copy lies in the copy's own bytes only where the GPU can use a linear image
  there. Anywhere else the platform's runtime keeps an image of its own over
  them, copied whole from the bytes at every submission that uses the texture,
  changed or not, and back after each that writes it. What decides it is the
  driver's:
  - The rows' pitch. The copy's rows are at multiples of 256 bytes. RADV's
    integrated GPUs lay a linear row at such a multiple too. ANV lays one at
    the texels' own bytes, so on an Intel GPU only widths whose texels fill
    whole 256s are in place: a BGRA8 texture 1024 texels wide, and not one 258
    wide.
  - The image's memory. A driver may ask for more than the rows' bytes: ANV on
    Windows and lavapipe count the rows in fours, so a copy of 9 rows is short
    of its image, or a render target's memory reaches past the copy.
  - The usage, the format and the kind of memory, each of which a driver may
    refuse for a linear image over imported pages.

  So the host picks: it asks the platform, as it makes a one-level, one-sample
  2D texture of one slice and a linear format, whether the texture would lie in
  place, and makes two copies of one that would not. It is then what a Managed
  texture is on a discrete GPU, an image of the GPU's own that a
  `replaceRegion:` and a synchronize copy to and from: an upload is copied once
  and not at each use, and a GPU write is copied back only where a synchronize
  asks. Its `getBytes:` reads the GPU's copy on the device, and its
  `virtualAddress` answers NULL, as a mipmapped one's do.
  - Such a read is a blit the call waits for, 0.4 to 1.1 ms on an integrated
    GPU's host, and WebKit's `readPixels` reads a picture a row a call. So a
    `getBytes:` of the rows next to the last call's, up or down, of the same
    texture and columns, reads 16 times as many, then 32, 64 and so on up to
    1 MiB, and the calls after it are answered from those: 256 rows take 6
    round trips. The rows kept are never older than what Metal would read. They
    are kept only from a read at which none of the process's command buffers was
    committed and unfinished, and go at the next commit and at a
    `replaceRegion:`, so no GPU write can come between that the app may learn of
    without the bundle, by a shared event's value or a word in a Shared buffer.
    A texture over a buffer or in a heap, whose bytes another resource may
    share, is read as asked, as is every read elsewhere, one pixel's among them
    (`RgfxReadAhead.hpp`).
  - The guest predicts nothing. The first `getBytes:` or `virtualAddress` of a
    texture that could lie over its copy (a one-level 2D array among them, which
    is two copies) posts what its control
    ring holds, then a `MANAGED_TEXTURE_PLACE` (ring 0, `0x242`) naming the
    texture, and keeps the answer for the texture's life. The host answers
    with a `COMPLETE`: `OK` for a texture over its CPU copy, and `NOT_FOUND`
    for one of two copies, one the host refused and an id that names no Managed
    texture. It answers once the messages before the ask are carried out, the
    texture's create among them, and waits for no GPU work. With no answer the
    read goes as for two copies, which is right either way, and the next one
    asks again. The process's other CPU writes and its creates ask nothing.
  - A texture in place is a linear image in the guest's pages, which a GPU
    draws into more slowly than into its own: on a Radeon 780M the passes into
    a game's two such targets took 0.79 ms a frame in place and 0.68 ms in the
    GPU's own (measured). So the host makes two copies of one in place that
    a render pass's attachment or a blit writes, where the guest took
    `MANAGED_OWN_COPY`: at a later command buffer's
    begin it gives it an image of the GPU's own, which that buffer fills with
    the texture's bytes before anything else
    (`crates/reims-vgpu/src/graphics/decode/own_copy.rs`). It does not where
    the usage lets no pass draw into it, where its hazards are untracked, or
    once the CPU or the app reached it another way: a `replaceRegion:`, a view
    of it, the ask above, whose `OK` stands for the texture's life. While a
    command buffer of the process waits for an event, it waits for a later
    begin.
  - The host sees no read of `gpuResourceID`, and buffers in flight read the
    texture in place through the index the guest gave it, so the image is at
    an index of the host's. The bundle therefore answers a texture's
    `gpuResourceID`, where it could be given one, with that of a view of it
    the bundle makes at the first read and keeps for the texture's life
    (`-[RgfxTexture rgfxShaderIndex]`): the view keeps the texture in place, or
    is one of the image where it has one.
  - The texture's record in a suspended VM's file holds the host's pick, as
    the two copies' flag (`RGFX_MANAGED_TEXTURE_TWO_COPIES`, which a guest's
    create may not hold), so the texture made again, on this GPU or another,
    is what the guest was told.
  - The host's copy counts line gives the asks answered and the longest one's
    time from its message's taking to its answer.

  Without `MANAGED_PLACE` the guest asks nothing and the host picks nothing:
  every texture that could lie over its copy does, and one the GPU cannot use
  there is copied at each use.

  The copy's rows are not laid at the GPU's own pitch instead, where that is
  below a CPU cache line: a GPU that writes the image through the CPU's caches
  writes back whole lines, 64 bytes, so a store to the end of one row could
  undo a CPU write to the start of the next.
- In the guest, `replaceRegion:` and `getBytes:` are memcpys of the block, and
  `replaceRegion:` posts its region; neither waits for the host, but for the
  `getBytes:` of a two-copy texture on shared memory, above. A format the
  layout has no block for (PVRTC) keeps no CPU copy: the texture is the
  platform's alone, one copy on any GPU, and the CPU reaches it through the
  staging blits of a Shared texture's calls (which put a PVRTC level's blocks
  in rows, as the CPU's copies hold them in an order of their own), which see the GPU's writes
  with no synchronize, as the Intel 630's and the M3's Managed textures do
  (dgpu-oracle.md Q2). A depth or stencil texture in Managed storage ends the
  process first, as on both x86 oracles; an Apple GPU's rules make it, and
  it keeps no copy either. The format and shape decide, before any memory
  is asked for: a Managed texture whose format a copy holds is made with
  its copy or not at all (`newTextureWithDescriptor:` answers nil, which
  Metal's header allows), never without the copy because the Shared pool
  refused one (`+[RgfxTexture textureWithManagedDescriptor:...]`).
- **A full Shared pool drops no upload.** A CPU copy through the staging
  blit (a Shared texture's, a texture over a buffer past its length, a
  tiled texture's other levels) whose staging buffer the pool refuses goes
  through the device's copy reserve instead, in slices: 64 KiB of a block
  of the device region and a Shared buffer over it at the host's own
  address, made as the device starts (`RgfxCopyReserve`, `RgfxUploads.h`),
  so the copy takes no memory. Each slice is the most whole rows of blocks
  the reserve holds, or whole blocks of a row wider than it, one blit the
  call waits for before the next. The device asks the reserve's address
  with `PAGES_BUFFER_ADDRESS`, whose `REFUSED` tells it the host refused
  the buffer, whose uses it would drop ("Guest input the host refuses"):
  refused at the start, it is logged once and made again by the first copy
  that needs it; refused there too, the process ends with one line naming
  both refusals and the pool's bytes the process holds, where a Mac under
  that pressure would page. The reserve costs each process 64 KiB of the
  region's room, one import of the host's and one object id, and none of
  its GPU addresses.
- Until the device's identity answers carry `hasUnifiedMemory`, the host takes
  a texture's two copies on every GPU, which hold Metal's contract on any of
  them.

**Command buffers** (per-queue submission ring). A `COMMAND_BUFFER` message is
one command buffer: its `ObjId`, then a byte stream of encoder ops. The decoder
opens the `Platform` command buffer and walks the ops:
- `ENCODER_BEGIN_RENDER` (our render-pass schema: colour/depth/stencil
  attachments by texture `ObjId`, load/store actions, clears),
  `ENCODER_BEGIN_BLIT`, `ENCODER_BEGIN_COMPUTE`; `ENCODER_END`.
- one op per `Platform` encoder method — set pipeline/buffer/texture/sampler/
  bytes, viewport, scissor, draw / draw-indexed / dispatch, copy/blit, update/
  wait fence, `useResource`/`useHeap`. The op set is the trait's encoder
  methods; the first slice is the subset WindowServer and simple Metal apps
  issue.
- `SIGNAL_EVENT` / `WAIT_EVENT` (event `ObjId`, value), between encoders, as
  Metal's `encodeSignalEvent:value:` and `encodeWaitForEvent:value:` are →
  `encode_signal` / `encode_wait`, for an `MTLEvent` and an `MTLSharedEvent`
  alike (an event op with an encoder open, or naming no event, faults the
  buffer). The end of the message closes it: the host commits and registers an
  `add_completed_handler` that writes the completion record.
- `SURFACE_USE` (block offset, the kext's count of the surface's read-write
  locks, whether the buffer may write it, and, where the guest took
  `SURFACE_REFILL`, whether a CPU wrote the pages after the lock that moved
  the count: `RGFX_SURFACE_USE_REFILL`), one for each IOSurface with a device
  cache the buffer uses, before its first encoder: the host fills the cache
  before the buffer's work where it holds an older count, or the refill asks
  it at the count it holds (Decided 14, "The device cache"). One naming a
  block with no cache does nothing.
- `SUBMITTED` (no body), where the device has `CB_SUBMITTED`: the buffer is
  committed by a `commitAndWaitUntilSubmitted` that does not return at its post
  ("Submitted as it is posted", below), or by a queue one of whose
  buffers has presented a drawable ("Present hold", below), and asks for its
  `CB_SUBMITTED` ("Submitted", below). The bundle puts it last, as it posts; the host reads
  it as it takes the buffer, before its other ops.
- `GUEST_TIMES` (made, committed and posted, each the guest's clock), where
  the guest took `GUEST_TIMES`: first in the stream, once, a diagnostic the
  host reads as it takes the buffer ("Guest times", below). The walk steps
  past it.

A command buffer too large for half its queue's submission ring goes out of
line: the whole `COMMAND_BUFFER` message lies in a block of the process's own,
from its queue's pool, and the ring carries a `COMMAND_BUFFER_IN_REGION`
(region offset and length).
- The bundle builds the message on its own heap. When it outgrows half the
  ring, its buffer grows at once to the queue's recent largest message, and
  doubles after that. Up to 512 KiB the whole message is copied once, at the
  commit, into a block of the pool, from the block's start. The block is
  write-combined where the kext maps it so, and is never read back.
- When a message grows past 512 KiB, what there is of it is copied to a
  write-back block of the pool, of the queue's recent largest message at once,
  and to one of twice the size after that, the message read back out of the
  smaller one. The rest of it is still built on the heap, in a piece of
  16 KiB: a full piece is copied to its place in the block with streaming
  stores, and the commit copies the last one alone.
- The pool keeps the two kinds apart. A message copied at the commit takes a
  write-back block only where no other is to be had.
- The header and the commit's `SURFACE_USE` ops go into room kept before the
  ops, so they move nothing.
- No op is built in the block itself. In a write-combined block, on an AMD
  host, which applies the guest's memory type, a store still pending stalled
  the encoding thread's next locked instruction (an app's retain or release
  among them) by about 90 ns; in a write-back one, whose lines the host read
  last, an op cost 2 to 8 ns more. A whole message built on the heap and
  copied at the commit took 1.1 ms for the 2.4 MB of a WebGL page's 30,000
  draws (`RgfxEncoder.hpp`).
- Measured with the message copied whole at any size against pieces past
  512 KiB, four boots of each on a 780M and on an Iris Xe host: the page made
  25.9 and 27.6 frames a second on the first, 18.4 and 19.2 on the second. A
  buffer of encode_probe's mixed draws, its calls, end and commit together,
  took as long within the noise on the 780M host at 100, 400, 3,200 and
  10,000 draws (17 KB to 1.7 MB); on the Iris Xe host it took 12.5 % less at
  10,000 and as long at the others. At 10,000 draws there, a call cost 52 ns
  in pieces against 49, and the commit 19 us against 129. Not measured on a
  Windows host, nor on a discrete GPU.
- Where the region has no block to give, the message is built on the heap and
  copied into one at the commit; where there is none then either, the buffer
  fails with `MTLCommandBufferErrorOutOfMemory`. One that signals an event has
  its event waits and signals posted in its place, so what waits for them goes
  on, and fails as they complete; any other is on no ring.

The queue's service thread copies the message out of the block once, as it
does a ring's, with the reference's seqno, and the host walks and commits the
buffer from that copy, on its lane, copying it no more. It does not read the
block in place: the process may write its block at any time, and what the host
checked must stay what it carries out (the region's rule, `region.rs`). The
bundle gives the block back
to the queue's pool when the buffer completes. The pool keeps every block given
back and reuses the smallest that holds the next message, so of each size a
queue makes blocks only up to the most of its buffers in flight at once, and a
stream of large buffers asks the kext for none past them, where handing a block
back at each completion beyond a few kept cost a later buffer a block
allocation, a mapping into the process and a grant and release on the control
ring. Measured on an RTX 5080 host, an out-of-line buffer costs what an inline
one does, about 2.1 to 2.5 us a dispatch, up to 2000 in flight either way.
Metal sets no maximum size, so nothing is refused for size.

**A command buffer in pieces.** Where the guest took `COMMAND_BUFFER_PIECES`,
the first ops of a buffer its process still encodes go to the host before its
commit, in `COMMAND_BUFFER_PIECE` messages on its queue's submission ring
(0x304: the buffer's `ObjId`, the block and the length of the piece's ops, and
how many bytes of ops the pieces before it held). Its `COMMAND_BUFFER` then
carries the ops after them, and a `PIECES_BEFORE` op ahead of its first
encoder's with the bytes of ops its pieces held. The host records a piece as it
comes, so at the commit only the last ops are left to walk, and the GPU gets the
buffer that much sooner: at ultra settings an OpenGL game's one long render pass
took 0.55 ms to walk after its commit, on an RTX 2080 host (measured).
- To the guest the buffer is the one its message would have been had it held
  every op. A piece is answered nothing, takes no place in its queue's order,
  commits nothing and waits for nothing. The buffer's turn, its waits, the
  fills of the device caches it uses and its answers are its
  `COMMAND_BUFFER`'s. A fault of a piece's ops shows at the buffer's commit.
- A buffer whose pieces were all handed to its recording may get its place and
  its `CB_SUBMITTED` ahead of its begin, at its doorbell or as its queue's
  thread takes it, as one of no pieces may: a recorded piece holds nothing a
  begin waits for. One with a piece that was kept gets both at its begin. Where
  a piece faulted, the guest gets the `CB_SUBMITTED` and then the buffer's
  failure, as for any fault of a walk.
- The host records on, on the queue's lane, while a piece holds render encoders
  and their ops alone. The first that holds anything else, an indirect command
  buffer's commands, or the name of a pipeline still compiling, ends the
  recording: its ops and those after it are kept, and walked at the commit. A
  queue records one buffer at a time, and keeps the pieces of any other.
- What a piece's ops name is what its context's table held as the piece was
  taken, after every ring-0 message published before it, as for a command
  buffer ("What a walk sees").
- The host copies a piece out of its block as it takes it. The process keeps the
  block until the buffer completes.
- A buffer that is never committed is let go of by a last piece,
  `RGFX_PIECE_ABANDONED`, or with its queue, its process or the device's reset:
  its encoder is ended and its host command buffer dropped, uncommitted.
- What a queue keeps is bounded: 8 buffers with pieces and no `COMMAND_BUFFER`
  yet, and 16 MiB of ops in their pieces. The buffer of a piece past either
  fails at its commit.
- A suspend's snapshot holds a buffer still encoded as its pieces' ops; the VM
  that resumes from it walks them at the buffer's commit.
- `RGFX_PIECE_MAY_RUN` leaves the host free to start the GPU on the ops so far
  before the commit. No guest sets it and no host acts on it yet.

How: `decode/early.rs`.

The bundle sends a piece each time a buffer's ops fill 32 KiB, on the thread
that encodes, and posts the creates it holds first, as a commit does. A buffer
of fewer ops sends none, and its message is what it is without the bit. One
buffer a queue sends pieces at a time, at most 8 MiB of them. The buffer's rest
goes whole at its commit from the first op that is not a render encoder's, or
is an indirect command buffer's draw, from a parallel pass's sub-encoder, from
the first naming of a buffer that the commit may draw from its copy in the
card's memory ("ANGLE's Shared buffers are drawn from a Managed copy", above,
whose id a piece already sent could not take), and from a piece that would have
to wait: the ring full, or no block to be had. The
pieces of a buffer lie one after another in blocks of its queue's pool. Those
of a buffer let go of go back once a later buffer of the queue has completed,
as the host may still have to read them. How: the bundle's `RgfxPieces`.

It sends them only where the app waits for the queue's GPU work, as they bring
nothing sooner to an app that does not, and cost its thread 0.05 ms a frame of
3.5 buffers (measured: an OpenGL game at normal settings, a 26.7.2 guest on a
Radeon 780M host). A wait is a sleep of the thread between a commit's
return and the making of the queue's next buffer, 0.1 ms or more and longer than
the thread ran there, that ends within 0.2 ms of the completion of a buffer of
the queue. The queue's next buffer sends pieces where the waits come to 40 us a
buffer or more, averaged over about the last 64. How: `RgfxQueueWaits`.

**An OpenGL pass in parts.** The system's OpenGL renderer encodes a frame's
draws into one command buffer and commits it at the flush, so the GPU stands
idle while the app draws, and an app that then reads a query waits for the whole
frame's work. OpenGL lets a draw run at any time after its call. So where the app
waits for the queue's GPU work, as for the pieces above, the bundle cuts a long
pass of the renderer's in two as it is encoded and commits the first part, a
command buffer of its own like any other to the kext and the host. The pass ends
there with every attachment stored and goes on in the app's buffer with every
attachment loaded, from the state, the bindings and the uses the first part left.
The app's own load actions stay the first part's and its store actions the last
one's. A part is cut at a draw once 32 KiB of ops have gathered.
- Only the renderer's work: a queue whose descriptor says `isOpenGLQueue`, and a
  pass whose descriptor says `openGLModeEnabled`. Any other Metal app sees when
  its buffer runs, and sends pieces instead.
- The app sees one buffer. A part takes none of the queue's
  `maxCommandBufferCount` and runs no handler. Where one fails, the app's buffer
  fails with its error, whatever became of the rest, and `GPUStartTime` is the
  first part's. A signal the app encodes is in its own buffer.
- What a part names, and the inline bytes it reads, stay until the host is done
  with it and with the app's buffer, one let go of uncommitted too.
- What a draw needs done first, uploads and index work, the renderer encodes into
  a second buffer, which stays open beside the first and which its flush commits
  ahead of it. So what that buffer has goes ahead of the part, as a part of its
  own, and its blit or compute encoder goes on in the app's buffer with the same
  state. In each of the renderer's calls the work and the CPU's writes for a draw
  precede the call's first draw, and its queue is its context's own (read in
  macOS 11.7.11's, 26.7.2's and 27's), so a part has all its draws need. What is
  encoded later is a later call's, which OpenGL has take effect after the part's
  draws. Beside any other buffer (one with a pass, more than one, one already
  enqueued) no pass is cut.
- The renderer does two more things between a draw and its flush that a draw may
  depend on. It waits for the back buffer's surface to leave the screen
  (`IOSurfaceIsInUse`): no pass is cut while a surface it draws to is in use. It
  fills the levels of a texture that answers YES to `canGenerateMipmapLevels`
  with the CPU: this device's textures answer NO or nothing, and no pass that
  draws to one that answers YES is cut.
- No pass is cut once a query counts in it, as a count is of one pass, nor after
  an event, a barrier, a fence, an indirect command buffer, a stage but the
  vertex and the fragment one, or into a resolve, a memoryless attachment or
  programmed sample positions. The buffer sends pieces from there. The guest's
  log names each reason a pass went whole for, once in a process.
- None is cut while the host has more than one buffer of the queue to finish, as
  the GPU then has work, and a cut costs the thread a commit and the GPU a store
  and a load.

How: `RgfxEncoder::cut` (`RgfxPassState.cpp`), and "PASSES IN PARTS" in
`RgfxCommandObjects.mm`.

**Command buffers in flight.** A queue holds `maxCommandBufferCount` buffers
(64 by default) alive and not completed. `-commandBuffer` blocks past that, as
Metal's does, which keeps the ring from filling in the common case; `-commit`
never waits for a completion, as Metal's does not (dgpu-oracle.md, Q49: the
5300M, the 630 and the M3 keep a queue's count in flight and block in
`-commandBuffer` alone). The bundle hands the count to the kext with the
queue's create (`QueueCreate`'s eighth input, where the kext's word holds
`QueueCount`), the largest count of 32 bits at most, and the kext carries it
in the tail, `RGFX_QUEUE_COUNT` with the count, where it took `QUEUE_COUNT`.
The host makes the queue's platform queue hold that count, 64 where the create
carries none, and 48 more (`TAKE_IN_FLIGHT_MAX`), the most of its own command
buffers it adds on the queue, the parts it cuts a buffer into, which it makes
only while the queue holds fewer than 48 made and not completed. So no begin
of a buffer the guest's queue holds waits on the host, where a wait there, on
the queue's service thread, would hold up the queue's later commits, and with
them the ring. The queue's lane walks as many of its buffers ahead of their
turns as the guest's queue holds ("What a walk sees"). The host's queue
accepts any count of 32 bits but 0, which metal2vulkan's runtime refuses
(`Device::new_command_queue`); the device refuses a create carrying 0 before
the host sees it. A commit
that still finds the ring full rings the doorbell, sets the ring's
`producer_waiting`, looks once more, and waits for the host's `SUBMIT_ROOM`
record on the queue's completion ring, which the queue's reader hands to the
ring's writer, with a 20 ms backstop. Each buffer's
completion is expected before the host can see it, under the ring's lock.

Metal splits one command buffer into several kernel submissions (a render pass;
a run of blits or of computes with no event between) — m2v's measured
granularity. The host preserves it so IOGPU error reporting lines up.

**Completion** (per-queue completion ring). A `CB_COMPLETE` record: the
command-buffer `ObjId`, status, GPU start/end time, and on error the
`CommandBufferError` the host maps 1:1 from the IOGPU code the runtime returns
(page fault, hang/timeout, recovery victim, access revoked, invalid resource —
the map m2v gave). The guest takes the GPU times as the run's length alone,
the device's clock being the host's: the bundle answers `GPUEndTime` with the
guest's own clock as it takes the record, and `GPUStartTime` with the record's
end less its start before that, no earlier than the buffer's post
(`rgfxNoteGPUTimes:`, held by `test_reply_reader_completion`); a buffer with
no times (a failed one) starts as it ends. A buffer committed in parts sends
its first part's start and its parts' GPU time summed, so its record's end
can fall before its last part's end ("A command buffer in parts"). The host
writes the platform's GPU times as the platform answers them, on
metal2vulkan's runtime's host clock.
The ring's armed/interrupt handshake is the stage-2 one.
The buffer's completion-seen handler posts it, with the values of the shared
events it signalled ahead of it: on metal2vulkan the runtime's thread that saw
the buffer complete runs it, in its queue's commit order, and with no
completed handler on the buffer no handler thread is woken. Where a queue's
completion ring has no room, the host counts each
spell of it (`queue-ring-full`) and each post onto it that waited for room
(`queue-ring-post-waited`) in its degradation counts, and logs the first of
each kind, naming the thread that waited. No handler of the buffer's waits
for room: the platform's thread that runs one holds up every queue's
completions or submissions behind it. A record the ring has room for, with
no record handed over before it, is posted on the handler's thread; any
other is handed to the queue's service thread, which posts the records in
the order handed, waiting for room, and runs what follows each right after
it: a value's posts to the other holders of the event's name, the shows of
the presents waiting for the buffer, and the answers waiting for its
context's drain. So the guest sees them in the order it would had the
handler waited, and every later post onto the ring goes behind them.

**Scheduled** (per-queue completion ring). A `CB_SCHEDULED` record (the
command-buffer `ObjId`, at the buffer's seqno; 24 bytes, and the guest reads a
record of at least that size) goes on the queue's completion ring once, ahead of
its `CB_COMPLETE`:
- of a buffer that gets its `CB_SUBMITTED` at its take or at its doorbell
  (below), right after that record, where no buffer begun before it on its queue
  owes its own, so a queue's records keep their order;
- of a buffer that a waiting thread asks for, at the ask ("Scheduled at an ask",
  below);
- of any other, at its commit, behind an order on the GPU ("Surface order",
  below), or once the host's platform has taken its work for the GPU: the
  buffer's submission handler posts it, itself or through its queue's service
  thread, once every wait of the buffer is satisfied. It is not posted at the
  take of a buffer that does not ask: it would need a ticket in its process's
  commit order there, and a walk held on one of the process's queues would then
  hold up the commits of its others.

A buffer the platform fails before it takes its work posts its `CB_SCHEDULED`
from its completion handler, first. A buffer the host could not carry out has
none, and its `CB_COMPLETE` stands for both; so does every `CB_COMPLETE` from a
host that posts none.

The guest's buffer is then submitted (`commitAndWaitUntilSubmitted` returns,
before the scheduled handlers run), becomes `Scheduled`, runs its scheduled
handlers, then lets `waitUntilScheduled` return, as Metal's does (measured on
the M3 Max, macOS 27: on an idle queue `commitAndWaitUntilSubmitted` returns in
0.05-0.1 ms with the buffer `Committed` and its scheduled handler about 10 us
from running; behind a 120 ms buffer it and `waitUntilScheduled` return in 0.1
ms, `Scheduled`; a buffer that waits for an event nothing has signalled is
neither submitted nor scheduled until the event is signalled, or Metal's timeout
fails it after 5 s). A CPU lock of a surface the buffer writes waits for the
GPU's writes from the commit on (§14, "CPU locks"), so a reader handed the
surface at submission reads the GPU's results.

**Scheduled at an ask.** A thread that waits for a buffer that does not ask for
its `CB_SUBMITTED` to be scheduled (`waitUntilScheduled`) asks for it, where the
device's word holds `SCHEDULED_ASK`: the bundle posts `SCHEDULED_ASK`
(`RgfxScheduledAsk`, the buffer's `ObjId` and the seqno of its message; 32
bytes) on the buffer's queue's ring, after the buffer's message, once, unless
the buffer is held as far as the process knows or is scheduled already. The
queue's service thread takes the ask after its begin of the buffer. Where the
buffer waits for no event, follows no deferred copy of a device cache and is
behind no buffer of its queue that does and is not yet scheduled, the host posts
the `CB_SCHEDULED` of each buffer before it on its queue that owes its own, in
their order, and then the buffer's, whether or not their walks are done, each
with its ticket in the commit order issued ahead of it. Any other ask changes
nothing. So a walk held on one of a process's queues holds up the commits of its
other queues only for buffers sent once a thread has asked to wait for it, as
after a `CB_SUBMITTED` at its take. The ask is posted for blocking waits alone:
a scheduled handler, which no thread waits on, runs at the buffer's scheduling.
Without it a guest's GPU process waited 1.3 to 1.5 ms a time through a window's
live resize (a 780M host, macOS 26.7.2; measured).

**Submitted as it is posted.** `commitAndWaitUntilSubmitted` returns as the buffer goes on its
queue's ring, with no word from the host, where nothing holds the buffer. Metal's call returns once
the buffer is submitted, in about 0.1 ms (dgpu-oracle.md, Q7), and what an app may rest on from
then on is set at the post here:
- A buffer committed afterwards on another queue of the process names this one, and the host
  commits it after ("Commit order").
- An IOSurface it uses names it, so what reads the surface next, in any process, the display's
  present and a CPU lock among them, waits for it ("Surface order"; §14, "CPU locks").
- A CPU write of a `Managed` resource told of afterwards (`didModifyRange:`, `replaceRegion:`) is
  not seen by it. The host orders such a message behind the buffers it has taken ("Range
  messages"), so the message waits in the process for the host's take of each buffer whose call
  returned so: the bundle posts the buffer's `SCHEDULED_ASK`, and sends the message at its
  `CB_SCHEDULED` (`guest/bundle/src/RgfxOwedTakes.hpp`).
- The buffer is `Committed`, and its scheduled handlers run at its `CB_SCHEDULED`, as Metal's may
  at the return.

Three buffers ask the host instead, and the call returns at their `CB_SUBMITTED` ("Submitted",
below):
- one that waits for an event not at its value as the process knows it, or is behind one on its
  queue: Metal's call returns at the signal;
- one that uses an IOSurface where the host may still be compiling a pipeline it runs, or one
  before it on its queue runs. The bundle takes a pipeline for compiled once a buffer that named it,
  or an equal of it, has completed, and cannot tell for one an indirect command buffer names;
- one of a queue past the 256 whose buffers the process's others name.

Apple's OpenGL renderer makes the call for each `glCopyTexSubImage2D`: 7 a frame in one game at its
highest settings, which waited 0.46 ms of a 6.2 ms frame in them on an RTX 2080 host, though the
host answered most inside the doorbell write (measured).

**Submitted** (per-queue completion ring), where the device has `CB_SUBMITTED` (`FEATURES_LO`
bit 2; every host sets it). A command buffer whose call does not return at its post carries a
`SUBMITTED` op, and the host posts its `CB_SUBMITTED` record (the command-buffer `ObjId`, at the
buffer's seqno; 24 bytes) once, ahead of its `CB_SCHEDULED` and `CB_COMPLETE`: as soon as the
host takes it, before it walks the buffer's ops and before the fills of device caches it makes
at the take, where the buffer waits for no event (its `WAIT_EVENT` ops), it follows no copy of a
device cache asked before it and not yet made, nor needs a fill of one that must wait for buffers
begun before it (decided at the take from its `SURFACE_USE` ops, which lead the stream; "What a
walk sees", "Device caches"), and no buffer before it on its queue waits for one and is not yet
scheduled; else at its scheduling. A fill made at once at the take, or one made before and not
yet done, holds back nothing, as a wait for another queue's buffer does not ("Surface order"):
it waits for nothing of the guest's to come. The call returns
there.

A buffer that uses an IOSurface and waits for a pipeline's compile, its own or that of a buffer
before it on its queue, waits as one does for an event: both its records come at its scheduling
(`a_surface_s_buffer_behind_a_compile_is_answered_once_the_compile_ends`). A pipeline's create is
answered before the driver's compile, where a Mac's returns after it. Answered at its take, the
buffer's process would hand the surface over, its drawable's present among the ways ("Present
hold"), and WindowServer's next frames, which wait on the GPU for the surface's writer, would
keep every app off the display until the compile ended. The buffers of the process that draws the
display are left out: its frame waits for them either way. So is a render pipeline that no compile
is run for, one whose create equals that of a pipeline made and still living ("Known pipeline
creates"): its buffer is answered at its take, and its walk waits for the pipeline's store
(`a_surface_s_buffer_naming_an_equal_of_a_living_pipeline_is_answered_as_it_is_taken`). Apple's
OpenGL renderer creates its copies' state anew for every copy between textures.

Answering such a buffer at its take too, and holding only the present, was looked at and not
built. The order of the surface's accesses would stay right, but the desktop would stand during
each compile, as it did before this rule. An OpenGL swap gives us no present to hold: it commits by
the same call as a copy in the middle of a frame, and then hands its surface to WindowServer with
no call of ours.

A guest whose bundle sends no such op never sees the event,
and a bundle sends it only where the bit is set, which it reads in the device info's
`features_lo`. What Metal does, on the M3, the 5300M and the 630
(docs/graphics-kext/dgpu-oracle.md, Q6 and Q7), and the class of each choice:
- Contract (all three agree): the call returns once the buffer is submitted,
  about 0.1 to 0.4 ms behind a long buffer, and not before the signal where the
  buffer, or one before it on its queue, waits for an event. A buffer committed
  on any queue once the call returned is ordered after it for a tracked
  resource. The host answers as it takes the buffer, once its ticket in the
  commit order is issued, and commits every command buffer the buffer's process
  sends after the answer, on any of its queues, after that buffer's commit; a
  range message the process sends after it waits for that commit too ("What a
  walk sees", below). Another process's buffers do not wait for it: a tracked
  resource is one process's, and what processes share, an IOSurface, is ordered
  on the GPU by the order of IOSurface accesses ("Surface order", below), as a
  Mac orders it (Q16). metal2vulkan orders by commit across queues, and Metal
  orders behind what it has submitted, which a held queue's buffers are not,
  hence the rule for a queue held by a wait.
- Loose (they race): whether the buffer is `Scheduled`, and its scheduled handlers have run, by
  the time the call returns. Ours is the cheapest: still `Committed`, the handlers at its
  `CB_SCHEDULED`, as on an idle queue on all three.
- Loose (later than Metal, inside the envelope): a buffer that waits for an event already
  reached is answered at its scheduling, not at its take; so is one that follows a deferred copy
  of a device cache, which Metal has none of.
- Loose (inside the envelope): a buffer whose take fills a device cache at once is answered
  before the fill, as Metal, which has no fill, answers it at once. The host takes its ticket in
  the commit order first and holds the caches it uses from the answer until it has made their
  fills, so no other begin counts a use of one between and defers a fill decided at once. The
  answer comes at the take, not at the doorbell: a doorbell cannot know the fill will be made at
  once, as another queue's begin before the take may count a use of the cache.
- Loose (what "submitted" means on the host): Metal answers once it has submitted the buffer;
  ours once the host has taken the message, before it encodes the buffer on its platform, which
  the guest cannot tell apart, as nothing the guest sends after the answer is carried out
  before that commit. Where nothing need be waited for, the answer comes earlier still: on the
  guest's vCPU, inside its doorbell write, before the queue's thread takes the buffer
  ("The answer at the doorbell", below).
- Loose (what "scheduled" means on the host), the same way: a buffer that asks for its
  `CB_SUBMITTED` and waits for nothing is `Scheduled` once the host has taken it, or at its
  doorbell, before its platform has its work,
  where Metal makes it so once it has submitted it, which the guest cannot tell apart either:
  nothing of the guest's is ordered by a buffer's scheduling but its later commits, which the
  ticket orders, and what the GPU reads and writes, which a present, a CPU lock and another
  queue's or process's buffer wait for from the commit or the post on, not from the scheduling
  (§14, "CPU locks"; "Surface order", below). A buffer that waits on an event or a deferred copy
  of a device cache, or is behind one that does, is `Scheduled` at its scheduling, past its
  waits, as on a Mac.
- Inside the envelope (a fault): a buffer whose ops the host cannot carry out after it was
  answered fails at its `CB_COMPLETE`, as Metal reports a command buffer's errors at its
  completion, not at its commit.

**Shared events.** The host's event is the one command buffers wait on and
signal; the bundle keeps the value as the process knows it. It only rises, as
Metal's does (measured on the M3 Max: a CPU set or a GPU signal to a lower value
leaves it). A CPU `setSignaledValue:` posts `SHARED_EVENT_SET_VALUE` on the
control ring, which sets the host's (so its GPU waits are released), and raises
the bundle's value. A command buffer's signal of a shared event reaches the
process as `EVENT_SIGNALLED` (`ObjId`, value), which the host posts on the
buffer's queue completion ring, once for each signal, ahead of the buffer's
`CB_COMPLETE` and whatever its outcome. Where the buffer has more work after the
signal (an encoder, or a wait for an event), the host posts it as its own event
reaches the value: it asks its platform for a notification at that value, on one
listener of the device's (the runtime sees the value rise as the batch that ends
at the signal finishes), which may come while the buffer runs, or while it waits
to be scheduled. A signal at the buffer's end, and any no notification posted, go
with the buffer's completion; so does a signal of a shared event whose create
the host refused, wherever it lies ("Guest input the host refuses"): the host
holds no event to watch for it, and the walk runs ahead of the GPU, so a post
there could come before the buffer's earlier work is done. So a thread that
waits on the CPU for such a mid-buffer signal before it sets a value the buffer
waits for later waits for good, the one case where ours deadlocks where Metal's
goes on (below). The queue's reader hands each to the device's, where the
process's shared events listen. The records of a buffer on another queue that
waited for the event may come first, so a buffer's completion with no error
raises each event it waited for to the value it waited for too: an app that
waited for that buffer reads the value then, as on Metal. `notifyListener:` blocks run on their listener's queue with the value
they were registered at, at once where the value has reached it, as Metal's do
(measured). A shared event made at another value is set to it on the host after
its create.

**Shared events across processes.** A process hands its shared event to
another as Metal's do: by the event's `eventPort` (SPI), or by its handle
(`newSharedEventHandle`), Metal's own `MTLSharedEventHandle`, which NSXPC
carries with the port; the other process makes an event of its own from either
(`newSharedEventWithMachPort:`, SPI, and `newSharedEventWithHandle:`). Both are
the one host event: each process's command buffers signal and wait on it on the
GPU's timeline, and each process's CPU sets, waits and listeners work on it.
What Metal answers was measured on the AMD 5300M and the Intel 630 under macOS
26.7.1 (`guest/bundle/tools/oracle/oracle_events.m`, identical on both): the
port is the same name at each ask, and the event holds one send reference of
it; a handle takes a reference of its own and keeps the event's label; an event
made from the port or a handle takes one more, is a new object of the same
value, and is labelled as the handle (nil from a port); each lets its reference
go at its dealloc; `MACH_PORT_NULL`, a dead name, a port the process receives, a
task port and a nil handle are answered nil, the references as they were; and
the event and its handle code only through an NSXPCCoder (a keyed archiver's
encode and decode raise `NSInvalidArgumentException`, "This object may only be
encoded by an NSXPCCoder.", and the convenience archiver answers
`NSCocoaErrorDomain` 4866). An event made from a port keeps working once the
event that gave it is gone, while the port is held.

- **The port is a token's.** The kext can give a process no port of an object
  of its own (`IOUserClient::copyPortNameForObjectInTask` is in
  `com.apple.kpi.private` alone). Where the kext sets `SharedEventTokens`
  (1 << 26), the bundle makes each event it hands out a token, an IOSurface of
  one page that holds nothing, as a shared texture's (below), and the token's
  Mach port (`IOSurfaceCreateMachPort`) is the event's `eventPort`.
  `SharedEventTokenExport` (28), on the accelerator's own client, has the kext
  name the event device-wide by the token, which the caller holds:
  `SHARED_EVENT_NAME`, a name from 1 the kext never gives again, answered
  `COMPLETE`; the kext answers the bundle only then, so an import that follows
  finds the name. `SharedEventTokenImport` (29), by any process that holds the
  token, has it make the caller's new event of the name:
  `SHARED_EVENT_IMPORT`, answered `SHARED_EVENT_VALUE` with the host event's
  value, which the new event starts at. Each takes ids of the caller's own
  context and is one of that client's asks, so a process names and makes
  events in no context but its own. `Submit` refuses the three messages: only
  the kext builds them. The process a port reaches finds the token by it
  (`IOSurfaceLookupFromMachPort`), which looks the port up in the caller's
  space and sends it nothing, so a send right of another process's own port is
  answered nil at once, as Metal's, where an IOKit call made on it kills the
  caller (dgpu-oracle.md, Q23). Only a task that holds the token reaches it by
  its IOSurfaceID, so the token is the capability. The event that exports a token, and each event made of its port,
  holds a reference of the token until it goes (`RgfxShareEventByToken`,
  `RgfxTakeEventByToken`); its dealloc lets go of its send reference of the
  port first, and of the token then. The kext keeps the name while any task
  holds the token, its port or a reference found by it, and watches it as it
  watches a shared texture's: as each task's last reference of it goes, it
  looks, and once nothing but the kext holds it, lets the name go
  (`SHARED_EVENT_UNNAME`). So the name goes as the last event of it goes, where
  no handle or message holds a port of it then. Where a port outlives every event of it (a handle
  kept, or a message never received), the kext learns nothing as that port
  goes, and the name goes at the next token export, or as the device stops.
- **A connection's send right cannot move.** So the port is no connection to
  the accelerator, whose send right the kernel makes immovable: a Mach message
  that carries it to another process, or to the sender's own, XPC's among them,
  ends the sender with `EXC_GUARD` (`GUARD_TYPE_MACH_PORT`, `ILLEGAL_MOVE`,
  flavor 32, `kGUARD_EXC_IMMOVABLE`), where a Mac's event's port crosses
  (measured on an x86-64 macOS 26.7.2 guest: `oracle_events`' `xpc`,
  `xpc.event`, `spawn`, `kill` and `xpc.service` senders, GitHub issue 306).
- **One host event, its values to every holder.** The host keeps the event of
  each name (`decode::shares`): each holder's id in its own table is that one
  event. The values one holder's command buffers signal it to, as the host
  posts each to that holder, and its CPU's sets, as the host carries them out,
  are posted to every other holder as `EVENT_SIGNALLED` for its own id, on the
  completion ring of a queue the bundle keeps for that (its listen queue, which
  no command buffer uses), each tried at once and kept for a thread of the
  host's where the ring has no room, so a process that stops taking its rings
  holds up no other process's.
- **The port holds the event.** The name holds the host event as a holder does,
  until the token goes (above), or the connection: once no task holds a send
  right of it, IOKit frees it, and its free posts `SHARED_EVENT_UNNAME`. Its
  close, and IOKit's word that
  its creator died, only detach it from the accelerator, so a port another
  process holds outlives a creator killed with it. The host event goes once its
  last holder and its last name have.
- **Residual: a value read across processes waits for its post.** Metal's event
  is a kernel object whose value page each process maps, so a CPU set in one
  process is read at once in the other (measured: "read 8 at once" across a
  spawned pair). Ours raises the other process's value as its post arrives, on
  its listen queue's ring, so a read right after another process's set may see
  the value before it. Two events of one process over one port are one object's
  (the second is the first's alias), so within a process a read sees a set at
  once, as Metal's does.

Metal's CPU sees a signal from the middle of a buffer while the buffer runs
(docs/graphics-kext/dgpu-oracle.md, Q18): on the 5300M and the M3 within a few
milliseconds of the GPU reaching it, on the 630 about 100 ms after the commit,
which is later where the buffer runs on. On all three, a thread that waits on the
CPU for a mid-buffer signal before it sets a value the same buffer waits for
later goes on, and the buffer completes. So does ours: the host's notification
comes as its GPU reaches the signal, as the 5300M's and the M3's do. A signal at
the buffer's end reaches the CPU with the buffer's completion on all three, its
listener's block within 0.3 ms of the completed handler, either one first, and
ours comes ahead of the completion record. GPU waits are not affected either
way: another buffer's `WAIT_EVENT` waits on the host's event, which the host's
GPU signals at the point Metal's would.

A command buffer that waits on an event is watched: one not finished 5 s after
its commit is named in the log at WARN, with each event and value it waits for,
and again at INFO once it finishes (at most 32 per device). It is diagnostics
only: Metal waits without end for a value nothing reaches (measured: the buffer
stays `Committed`), and so does the host while the process lives. Once its
context is gone, at its close or a reset of the device, nothing is left to
set or signal its events: the host sets each shared event past every value and
signals each plain event past every value from a queue of its own, so a buffer
still waiting on one runs and finishes. A shared event another process or a
name still holds is left to them ("Shared events across processes"), and set
past every value once its last hold goes. It then
lets go of what it holds (its buffers' GPU addresses among them, which the
rebooted guest picks again after a reset), and the close's answer, which
waits for the context's buffers, comes. A Mac drops such a buffer instead
(measured, the 5300M and the 630 under macOS 26.7.1: a buffer that waits on
its process's own shared or plain event when the process exits or is killed
never runs; its writes to a shared-memory buffer and to an IOSurface never
land, 2 s and 5 s after). The host has committed the buffer to its platform
behind a GPU wait by then, and a platform takes back no committed buffer:
running it is the only end that holds nothing for good, so its writes land
where a Mac's never do.

**Shared textures across processes.** A process hands its shared texture
(`newSharedTextureWithDescriptor:`) to another as Metal's do: by its handle
(`newSharedTextureHandle`), Metal's own `MTLSharedTextureHandle`, which NSXPC
carries; the other process opens it (`newSharedTextureWithHandle:`). Both are
the one host texture, which each process's GPU work reads and writes with no
copy. What Metal answers was measured on the M3 Max under macOS 27 and on the
AMD 5300M and the Intel 630 under macOS 26.7.1
(`guest/bundle/tools/oracle/oracle_shtex.m`, alike on all three but where
said):
- the creator makes a Private texture, answers nil for Shared, Managed and
  Memoryless before it validates anything else, and otherwise answers as the
  plain creator does, format by format (nil for RGBA16Float_XR on the 5300M
  and the M3, which the 630 makes; the device answers as its guest's model);
- each handle is a new object, labelled as the texture, over the same
  IOSurface, and the texture's `iosurface` stays nil;
- the opened texture has the texture's shape, the handle's label and its own
  `gpuResourceID`, is shareable, and its handles carry the same IOSurface; it
  keeps the texels once the creator's texture is gone, and a handle that
  outlived the texture still opens it;
- a view of a shared or an opened texture is not shareable and has no handle;
- a keyed archiver refuses a handle, and a nil handle is answered nil by the
  5300M and the M3 (the 630 ends the process; the device answers nil).

- **The token is the capability.** The bundle makes a shared texture's handles
  over one IOSurface of its own, a page that holds no texels (the token), made
  at the texture's first handle and kept while the texture lives. Its creation
  properties name the device's `registryID` under `kMetalRegistryID`: Metal's
  handle made over a surface answers the device of that ID, in the process
  and once NSXPC has carried it to another, and ends the process for a
  surface that names no device's ID or another's (measured: `oracle_shtex`
  made, the 5300M). A process
  reaches an IOSurface by its ID only where it holds it (IOSurfaceRoot's
  lookup in the caller's task), whether it made it or NSXPC carried it a
  handle, so the token proves the caller may open the texture. Two calls on
  the accelerator's own client name and open textures by it
  (`RgfxSharedTextureNames.hpp`, `RgfxSharedTextures.cpp`):
  `SharedTextureExport` (23), once a token, has the kext name the caller's texture device-wide,
  `SHARED_TEXTURE_NAME`, a name from 1 the kext never gives again, answered
  `COMPLETE`; `SharedTextureImport` (24), by any process that holds the token,
  has the kext open the name as the caller's new texture at the id and
  resource id the bundle picked, `SHARED_TEXTURE_IMPORT`, answered
  `SHARED_TEXTURE` with the texture's descriptor, which the new texture
  answers. Each looks the token up in the caller's task and names the
  caller's context, an id of which it takes alone, and the kext posts through
  the caller's own client of that context, so a process names and opens
  textures in no context but its own. `Submit` refuses the three messages:
  only the kext builds them.
- **One storage, a view per holder.** `SHARED_TEXTURE_CREATE` has the host
  make the texture's storage itself, of the platform's own address and
  resource index, which no context holds, and the sender's texture as a view
  over all of it at the resource id the sender picked; each process that
  opens the name gets a view of its own, at its own resource id
  (`decode::shared_textures`). A holder's id and resource id are its own
  context's, gone at its destroy or its context's close. The opened texture
  answers the descriptor the wire carries (type, format, sizes, levels,
  slices, samples, usage, the storage, cache and hazard modes, and swizzle),
  and Metal's defaults for `allowGPUOptimizedContents` and `compressionType`.
- **The token holds the name, the name holds the storage.** The kext watches
  each named token through a device cache of its own on it. As IOSurface tells
  it a client of the token went, it looks, outside IOSurface's lock, whether
  anything but the kext still holds the token: a process's client of it, or a
  mach port or an XPC object carrying it, each counted in the surface's
  references. Once nothing does, no process can reach the token again, and
  the kext posts `SHARED_TEXTURE_UNNAME`. A token whose clients all went while
  a port carried it is looked at again at each later export. An export that
  ends with no client of its token left (the exporter's went before the device
  cache was there to tell the kext) looks at it as that client's going would
  have, so its name goes as the token's last holder does. The storage goes
  once its last view and its last name have, so a handle in flight opens the
  texture after its creator is gone, as Metal's does. At the device's stop the
  kext forgets every name, which the host forgot at its reset.
- **Bounded.** The kext holds at most 1024 names at once, device-wide
  (`kRgfxSharedTextureNamesMax`): an export past it is refused
  (`kIOReturnNoResources`), counted, and logged at the first and at each power
  of two after, and the bundle's handle is nil.
- **Negotiated.** The host offers the four messages in `FEATURES_EXT` bit 0,
  `SHARED_TEXTURE_NAMES` ("Negotiated features"), the kext sets
  1 << 21 `SharedTextures` only where it is offered, and the bundle takes the
  two calls only with that bit (`rgfxOfferedTextureShare`). A guest set on a
  host before it, or on a kext before it, answers nil from the three creators
  and sends none of the messages, as before. `supportsSharedTextureHandles`
  answers YES where the bundle takes the calls, as Metal's devices answer,
  and NO elsewhere.
- **Residual: what the handle's IOSurface holds.** Metal's handle carries the
  texture's own IOSurface; ours carries the token, a page with nothing in it.
  No public API reads a handle's IOSurface. A view of a shared texture
  likewise answers a nil `iosurface`, where Metal's views answer a surface of
  their own; that is undocumented, and no guest framework is shown to rely on
  it.
- **Not built: `newSharedTextureWithHandle:withResourceIndex:`**, the SPI form
  at a resource index the caller picks: unsupported, nil. The device picks
  every resource id itself.

**Who takes the completions.** Every queue raises the device's one vector, the
control ring's. The accelerator kext maps each queue's completion-ring header
into the kernel at its `QUEUE_CREATE`. The vector's interrupt source is a filter
source: its filter, at primary interrupt context as the interrupt arrives, has
the accelerator scan the watched rings, and a ring whose `producer` moved since
the last scan, and still holds records its process has not taken, wakes that
process. So a completion thread is woken as the interrupt arrives, not after the
work loop's thread is scheduled and has taken the control ring. Then the filter
answers whether the framebuffer's work loop runs its pass
(`RgfxPassWanted.hpp`): only where the control ring holds records no pass has
followed up, a post waits for the control ring's room, a CPU lock waits on the
GPU's writes or a hold word, or the last pass left a post of its own undone. So
a queue's completion with nothing else owed wakes no thread but its process's.
Each waiter counts itself before it looks at what it waits for, and the filter
counts the interrupt before it reads them, so either the waiter sees what came
or the filter sees the waiter. A pass's own post that finds no room has the work
loop pass again where an interrupt was counted since the pass's mark, which it
takes before its posts, and the work loop's kick (a vblank or connect
registration, the panel, a pipe's vblank or removal, a waiter's take of others'
records) runs the pass whatever the filter answers. A pass that runs scans the
rings again, waking a process only for a `producer` the filter's scan has not
looked at (`RgfxQueueWakes.hpp`). The filter's scan takes only the watch table's
spin lock and each woken client's wake-count lock, spin locks every holder takes
with interrupts disabled; the work loop's scan takes the watch table's lock,
which no submit path takes. The kext counts what the vector and the pass do:
interrupts, those reasons, passes by source, passes that did nothing, the
clients each scan woke, and the rings watched; and the sleeps of CPU locks
waiting on the GPU's writes, with the time they slept. The accelerator publishes
the counts, with the uptime they were read at, as its registry property
`RgfxVectorCounts`, at most once a second, from the pass and from each
completion thread's wait. A diagnostic: nothing decides on it. Each process has
one completion thread in the bundle. It sleeps in the kext (user-client selector
`0x107`, an interruptible wait on a per-client wake count it passes back), and
each pass it drains every queue's ring, arms it, fences and looks again. A
completion posted while it works shows in the count or in its last look, so none
is missed and nothing polls. The thread runs at user-interactive QoS, as the
queue does on which Metal hears from its driver (measured on the M3 Max): the
kernel cannot raise it for the threads that wait on it, so a lower class would
have a busy guest's other threads hold completions back. It takes each command
buffer's records whether or not anything waits, and runs no handler. At a `CB_SUBMITTED` or
`CB_SCHEDULED` the buffer is submitted there, and at its `CB_COMPLETE` what the
host is done with goes back: the message's block and the inline bytes' chunks.
The rest runs on the queue's completion queue, in ring order: the dispatch queue `setCompletionQueue:` gave (WindowServer sets one), or
a serial queue of the queue's own, labelled `com.Metal.CompletionQueueDispatch`
at user-interactive QoS. That is where Metal runs a queue's handlers: one
queue's one at a time, two queues' at once (measured on the M3 Max, an AMD 5300M
and an Intel 630). The scheduling makes the buffer `Scheduled` and runs its
scheduled handlers, and the completion runs its write-backs, its status, its
completed handlers and its waiters. The queue's slot goes back between the last
two, as a Mac's does (dgpu-oracle.md, Q49, "Against a handler that stands"):
where a handler stands, `-commandBuffer` blocks at the queue's count, so no more
buffers' resources than that wait behind it. `waitUntilScheduled` and
`waitUntilCompleted` return once the handlers have run, as Metal's do. What the
buffer kept goes after that, still before the queue's next record runs: a wait
does not stand for the releases, on Metal's either. A buffer with no scheduled or completed handler and nothing to write back (every surface
it writes in place, no copy of app memory) behind none of its queue's records
still to run has its records run by the completion thread itself, which wakes
its waiters: one wake where the queue's would be two, as Metal's waiter for a
buffer with no completed handler is woken by the thread that saw it complete. So
does the scheduling of a buffer with no scheduled handler, behind none of its
queue's records still to run, whatever its completion runs: it flips the status
and lets `waitUntilScheduled` go there, so a buffer with only a completed
handler pays the completion queue's wake once, for its completion. A wait for a
buffer of a queue from that queue's completion queue, a handler's for its own
buffer or a later buffer of its queue, waits for good, as Metal's does on all
three GPUs; a wait for another queue's buffer is released.
`commitAndWaitUntilSubmitted` returns at the submission, whatever handlers run.
Waiters take the ring themselves only where no thread drives it (none could be
made, or it was destroyed), and then run the records too.

**The device's stop.** Where the thread's wait ends because the kext closed the
process's completions (the device's stop, or the context's release), no record
comes any more, and the kext takes the context's window, the rings among it, out
of the process. So the thread stops every queue's reader
(`RgfxReplyReader::stop`): the ring is read no more, and each command buffer
still awaited fails as a GPU recovery's victim does, with
`MTLCommandBufferStatusError` and `MTLCommandBufferErrorInternal`, the bundle's
answer for work the stopped device never took. Its scheduled and completed
handlers run, nothing of its surfaces or copies is touched (no write-back, no
naming), and every wait for it returns: `waitUntilCompleted`,
`waitUntilScheduled`, `commitAndWaitUntilSubmitted`, the queue's `finish`, and
its `commandBuffer` waiting for the slot the buffer held. A buffer committed
after the stop fails at its commit the same way, with nothing put on its ring.
So does one whose commit waits for room on its queue's full ring: the reader
stops the ring's room events, which end the wait (`RgfxRingRoomEvents`).

**Enqueue order.** A queue's command buffers go on its submission ring in the
order they were enqueued, whatever order they are committed in, as Metal runs
them (measured on the M3 Max, an AMD 5300M and an Intel 630). The queue keeps
its enqueued buffers that are not yet posted, oldest first; a commit with no
`enqueue` before it enqueues the buffer there. A buffer committed behind one
not yet committed stays `Committed` and unposted, and the commit that readies
the front posts every ready buffer behind it, in order, on its own thread. An
enqueued buffer let go uncommitted stays, holding back the buffers after it,
as Metal's does.

**Present hold.** A buffer that presents drawables (`presentDrawable:` and its
variants) holds back its queue's later buffers until each of those drawables
reports its present scheduled (`addPresentScheduledHandler:`), as Metal's queue
does (macOS 27; on the MBP16, with a drawable that reported 200 ms after its
present, a buffer committed right behind the presenting one ran at 200.7 to
210.5 ms, against 0.3 to 1.3 ms with an immediate report). WindowServer paces a
CAMetalDrawable's report, so a GPU-bound app's frames reach the GPU paced by
what WindowServer takes. The report comes after the presenting buffer is
scheduled, and the next frame waits for it: once a buffer of a queue presents,
it and every buffer the queue commits after it ask for their `CB_SUBMITTED`, and
the host schedules each at its take where it waits for nothing. Scheduled at the
platform's submission instead, behind its frame's 89 ms pass, a sample's
presenting buffer left the RTX 3090 idle 19 to 22 ms a frame. How the bundle
counts the reports: `guest/bundle/src/RgfxCommandObjects.mm`, "PRESENT HOLD".

**Surface order**, where the guest took `SURFACE_ORDER` (`FEATURES_LO` bit 11).
On a Mac, a GPU access to an IOSurface committed after another process's
pending GPU access to it runs after that access, where either writes:
read after write, write after read and write after write. Accesses to other
surfaces are not ordered (measured on the MBP16's AMD 5300M, macOS 26.7.1: a
blit of the surface committed just after another process committed a 212 ms
pass over it waited for the pass in all three cases, and read or left what
the order says; a blit of another surface took 2.4-4 ms; the Intel 630
runs one process's work at a time, so it orders all of it; dgpu-oracle.md,
Q16). Behind a queue of work, a read waits out the writing process's whole
queue ahead of the write, and on the 5300M nothing that process committed
after the write, where the 630 runs both processes' work first in, first out
(measured, the same Mac: dgpu-oracle.md, Q48). Queues and
processes here reach the host on rings of their own, which the host takes
apart, so the order the host takes buffers in is not the order they were
committed in. The bundle names the order instead, as it posts each buffer:
- Each surface's shared block holds its writers (`RgfxSurfaceWriters`, one
  slot a queue: its latest buffer that writes the surface) and, after them, its
  readers (the same record, the latest buffer of each queue that only reads
  it), which only the bundles read. Every block has both: a copy's planes start
  and end on 256 bytes, so its header, its writers and its readers (152 bytes)
  fit in the page its planes end in, and a block in place holds the header and
  the slots alone, from its start. Every holder asks a block's size from the
  writers' end, as a bundle without readers did.
- A slot names a buffer only while it runs: once the host has finished it, and
  its post has named it, its process empties the slot where no later buffer of
  the queue raised it, as a buffer that named it would wait for nothing. A
  buffer of a video decode alone into device caches, which the host completes
  as the decode is done, ahead of its copy into the caches (docs/video/devices.md),
  leaves its slot then, and the host itself has every later buffer of another
  queue that uses the surface, every download and every present wait for its
  end, as they would for a slot that named it. A process that ends with work
  in flight empties none, so once the host has answered its context's close
  the kext empties its queues' slots in each cached block it held (one that is
  a copy keeps them, as the kext maps no header of it). Four
  slots of each record are shared by every process's queues. A queue that finds
  none free takes one of its process's that names a buffer of another of its
  queues which its own buffer runs after, its post having named that buffer:
  whatever names the slot from then on runs after both. A read that finds no
  reader slot is named among the writers instead (its queue's writer slot, a
  free one, or one taken so), which every later buffer that uses the surface
  names: a later read, and a present, then wait for it too, later than a Mac
  would and never sooner. Only an access whose record holds every slot for
  other processes' queues, or for buffers it does not run after, is not named
  (its process logs it once), so a later write of the surface by another queue
  waits for none of that queue's reads, nor a present or a read for its writes.
- The post of a buffer that uses surfaces, just before it goes on its queue's
  ring, reads, for each, the writers of other queues, and where the buffer
  writes the surface the readers too, and names each queue once, at its highest
  seqno, in one `SURFACE_ORDER` op before its first encoder. Once the buffer is
  on its queue's ring it raises its own queue's slot: a writer's for a surface
  it writes, else a reader's. The post, not the commit, is where Metal submits
  the buffer: a buffer committed behind one enqueued before it and not yet
  committed is submitted once that one is, as Metal's enqueue order has it, and
  goes on its ring here then, so it runs after the accesses of other queues
  submitted meanwhile (read from Metal's enqueue order; no oracle has measured
  a held buffer's surface order).
- So each buffer named was posted before the post that names it read the
  slots: the buffers' waits run from later posts to earlier ones, and cannot
  meet in a cycle.
- A buffer named that the host has not walked yet holds back the buffer that
  names it until it is prepared: its own begin has returned, and no buffer of
  its queue up to it still holds a video op uncommitted, so one with a video op
  is prepared only by its commit. The host takes each queue's ring on a thread
  of its own, so it may take a buffer before one it names on another queue is
  walked. Waiting on the GPU alone, the naming buffer could wait for itself:
  the named buffer's begin may fill a device cache the naming buffer uses (a
  decode's output, for the CPU's newer generation); the fill waits for the end
  of each buffer that used the cache before, the naming buffer among them where
  it was begun and finished first; the naming buffer waits on the GPU for the
  named buffer's signal, which comes with that buffer's commit after its walk;
  and the walk's decode waits on the CPU for the fill. Seen on the Windows host,
  where a guest's video decodes stopped there. So the naming buffer's
  begin waits, on its queue's thread, until the named buffer is prepared,
  before any of its uses counts among a cache's users and before it takes its
  ticket in the commit order ("Commit order", below); then it waits on the GPU
  as any other buffer. Only a queue the host holds, whose ring has published
  the seqno named, is waited for so. Past 2 s the wait is named in the log, with
  the buffer it waits for and how far the host took and committed that queue.
- That wait, too, runs from a later post to an earlier one, and every other
  wait of a begin, a walk or a commit is for a buffer posted or begun before
  the one that waits. A buffer waiting at its begin is not begun, and a
  doorbell's thread never answers it, as the buffer it names has not finished,
  so it holds no ticket; it keeps its queue's claim on its ring, so no later
  buffer of its queue is taken or answered meanwhile. No wait is for it.
- A buffer that comes after a decode whose picture the host lands by work of
  its own (VA-API, NVDEC, and on Windows a draw over Direct3D 11 textures) is
  held at its begin until the picture's planes are said written. That work
  writes the planes off the platform's queues, and the platform's reads see it
  only in command buffers committed after the landing says it done (the
  acquire, `SurfaceMemory`'s `external_writes_done`, recorded ahead of every
  command buffer committed after it). A GPU wait for the decode's end does not
  keep that: the reader would be committed first, and read the planes as they
  were before (seen on the Windows host: a reader taken after the decode's
  buffer and committed before its acquire read the surface's earlier picture
  through a plain shape). The key is the decode's buffer, named in the
  reader's `SURFACE_ORDER` (which names surfaces, whatever shape of one the
  reader binds), or kept by the host for a block the reader uses as a decode
  completed ahead of its end (above), which is how a reader ordered by the
  decode's early `CB_COMPLETE` alone comes after it. The begin waits, on its
  queue's thread, until that buffer is committed, where its ring has published
  it, and then until the session signals the decode's value, which the host's
  landing gives once the planes are said written, or once the picture ended
  without landing. So the reader's `CB_SUBMITTED`, its ticket and its commit
  come after the acquire. Nothing times the hold out: it ends with the
  session's signal, the end of either queue, or a reset. The decode's buffer
  was posted before the reader, and the landing waits only for the hardware,
  the session's earlier pictures and the decode's own fill, made while the
  reader was not begun, so the hold ends. A doorbell's thread answers no buffer
  that uses the block of a decode completed ahead of its end, so a held buffer
  holds no ticket. A buffer of the decode's own queue is not held: its ring
  orders it behind the decode's buffer, which the platform holds on the host
  until the session's value (below). Counted on the order's summary line, with
  how many waited for a landing, the longest, and the buffers named that their
  rings had not published, which nothing holds; past 2 s a hold is named in
  the log with what it waits for.
- Names written wrong (a process that writes the slots itself, naming a buffer
  not yet posted) can name each other across two queues, of any processes, both
  published before either begins. Their two queues' threads, and their
  doorbells' answers, then hold until either queue is destroyed or its
  process's context closes, or the device resets, which ends both waits.
  Nothing else of the host is held.
- The host keeps each queue's surface timeline, a shared event. A buffer that
  holds `SURFACE_ORDER` signals its queue's to its seqno as it ends, and waits
  first, on the GPU, for each named queue's to reach the seqno named, except
  where the host has seen that buffer finish, or the queue is the buffer's own,
  whose order is its ring's. A queue the host does not hold, or a seqno past
  every one the queue's ring has published, names no buffer and waits for
  nothing.
- A Mac orders no access after a buffer it has not submitted: one that waits on
  an event not yet at its value, or is behind one on its queue (measured, the
  5300M and the 630 under macOS 26.7.1: another process's blit of the surface,
  and its read-only CPU lock, went on at once while the write waited on its
  event, the blit reading the surface as it was). So the bundle holds such a
  buffer's accesses: one that waits on an event below its value as the process
  knows it (a shared event's value as the host posted it and the CPU set it, a
  plain event's as the host finished the buffers of the process that signalled
  it), or is posted behind a held buffer of its queue, raises its slots and
  names its writes to the kext at its `CB_SCHEDULED`, which the host posts once
  its platform has scheduled it, past its waits. A read posted meanwhile names
  none of it and waits for none of it, and nor does a CPU lock.
- The wait for a buffer the host has walked is an order on the GPU and nothing
  more (but for a decode's planes, above), as a Mac's is: a Mac answers
  a command buffer it runs after another queue's or process's pending access to
  a surface submitted and scheduled within a millisecond of its commit (the 630,
  and the M3 in a run's first round, within 1 to 5 ms), and completes it after
  that access (dgpu-oracle.md, Q16). So the wait holds back none of the buffer's
  records, nor its queue: it gets its `CB_SUBMITTED` at its take, as a buffer
  that waits for nothing does, and its `CB_SCHEDULED` there too where it gets
  that and no buffer before it on its queue owes its own, else at its commit,
  though the
  platform may hold it until the buffer it waits for finishes (the Vulkan
  platform holds a wait for a shared event's value on the host until it is
  reached). So does every buffer committed behind it on its queue while the
  platform holds it, and each buffer's records still go in its queue's order. A
  buffer that waits for an event, or for a deferred copy of a device cache it
  follows, or is behind one, keeps its records at its scheduling; a fill the
  host makes at once holds back none of them.
- Work the host starts off a buffer's own GPU timeline waits for the same
  buffers on the CPU first: a video session's decode runs on a queue of its own
  as the host walks the buffer, so its output lands only after the reads and
  writes of other queues the buffer names. For an output in a device cache it
  also waits for every command buffer committed before it that used the cache
  with no video op, its own queue's among them, whose ring order holds the GPU
  and not the session (video/devices.md, "The work starts at once"); an encode
  waits so for its source's writers alone.
- What will not signal is signalled for it: a buffer stood in for signals from
  its stand-in, and one with no stand-in, or whose stand-in the platform refuses
  before its commit, from a command buffer of its own on its queue. A signal the
  platform refuses after it was encoded (its buffer's or its stand-in's commit
  refused) is made so again, though the buffer holds no `SURFACE_ORDER`. Where
  the queue makes no command buffer (the platform out of memory), or the
  platform refuses that one too, the host sets the timeline on the CPU, once it
  has reached what the queue's command buffers committed before signal, so no
  signal comes before the queue's earlier work. A queue's destroy, or its
  context's close, signals the last value a buffer waits for of it. A buffer
  the host has taken that holds no `SURFACE_ORDER` signals where another
  queue's buffer waits past what the queue has signalled.
- An upload into a texture that no call waits for is named in the same op. The
  `replaceRegion:` of a texture with no CPU copy (a Shared texture's) is a blit
  on a queue the bundle keeps for such copies, and Metal's is a CPU write: every
  command buffer committed after it sees the bytes, whatever the texture's hazard
  tracking. So the blit's buffer holds the op, naming nothing, and each queue's
  first buffer posted while the upload is in flight names it, with its surfaces'
  buffers or alone. The commit order does not do that, as the host's platform may
  hold a queue's buffer for room while another queue's goes on. A `getBytes:`,
  and a later upload, are on the same queue, behind it. The call waits for its
  blit where an app could learn it returned, or its bytes be read, by another
  way: while a posted buffer of the process is held by an event, and for a
  texture over a buffer; and past 32 MiB of uploads in flight
  (`RgfxTextureUploads.hpp`).
- A queue is known to the order from its create's answer on: the device tells
  the host of it before it answers, so a buffer of another queue that names one
  of its buffers waits for it though the host has yet to make the queue's handle.

Measured on the lane's RTX 5080 laptop host with a macOS 26.6.1 guest, one boot
each of the effort's tip before the order (18fd065e5) and with it: the sweep's
`video.h264.reader`, an AVAssetReader of frames VTDecoderXPCService decodes, failed
35 of 40 runs, then none of 40; vlprobe's AVAssetReader of 420v frames read
another frame than its sample's in 96 of 100 runs (39 an earlier one, 56 a
later one), then in none of 100. A CPU lock needs nothing more: on the MBP16's
AMD 5300M and Intel 630 (macOS 26.7.1), once a command buffer that writes a
surface is scheduled, every lock of the surface waits for it, read-only or
read-write, in its process or another, and then reads what it wrote; a lock
taken before the buffer is scheduled may not wait. The kext's locks wait for the
writes named from the commit on, which is inside that.

**Commit order**, where the guest took `COMMIT_ORDER` (`FEATURES_LO` bit 18).
Metal orders a tracked resource across a process's queues by the order the
command buffers were committed in (dgpu-oracle.md, Q6). The platform orders it
by the order the host commits to it, and each queue's ring is taken on a thread
of its own, so the bundle names the order as it posts each buffer:
- The process keeps its command queues in a list, each with the seqno of its
  latest buffer on its ring (`posted`), raised once the buffer is there.
- Before a buffer goes on its ring, it names each other queue of the process
  whose `posted` rose since this queue last named it, at that `posted`, in one
  `COMMIT_ORDER` op before its first encoder; then it goes on its ring, and its
  queue's `posted` rises. So each buffer named was on its ring before, and the
  names cannot meet in a cycle. A buffer committed but held behind an
  uncommitted one on its queue is not on its ring, and is not named, as Metal
  does not submit it either.
- The host commits a buffer that holds the op only once each named queue has
  committed through the seqno named. A name of its own queue, of another
  process's queue, of a queue the host does not hold, or past every seqno the
  queue's ring has published, waits for nothing. A queue's destroy, its
  context's close and a reset of the device end the waits, so a process that
  names a cycle holds up only its own queues, until it closes.
- Nothing else changes: no GPU wait is added, and the buffer's records go as
  they did.

How the host waits, and why its waits end: `reims-vgpu`'s
`graphics::decode::commit_order`.

**Guest times**, where the guest took `GUEST_TIMES` (`FEATURES_HI` bit 12), a
diagnostic. The host sees a command buffer only once its queue's thread takes it
off the ring, so the guest stamps each buffer for the host to split the time
before that:
- The bundle reads its clock (`mach_absolute_time` in nanoseconds, the kext's
  clock) as the buffer is made (`commandBuffer`), as its `commit` is entered,
  and as its message goes on its ring: under the ring's lock, before `producer`
  is published, at `RGFX_GUEST_TIMES_POSTED_OFFSET` (64) of the message, or of
  the block the ring's reference names. The op, 32 bytes, goes first.
- At each `VBLANK` the framebuffer writes ring 0's
  `guest_clock_offset_ns`, the held reading's offset, then
  `guest_clock_bound_ns`, its bound (half the reading's round trip, widened by
  50 ppm of its age), with release. The host zeroes both at a reset.

The host gives each buffer's spans to its trace (`REIMS_VGPU_TRACE`) as a
`cbguest` line and sums them in a debug line once a second
(`reims_vgpu_graphics`'s `device::guest_times`). The `transport` span is off by
the clocks' drift since the kext's last reading, up to 230 us with 5 s between
two on one host whose `CLOCK_MONOTONIC` NTP steered by 45 ppm (measured). The
stamps cost three clock reads a buffer. Nothing else the guest or the host
observes changes.

**Left for later** (extends the same op families, not the transport):
a status from the host for each encoder of a failed buffer (`errorOptions`:
of several encoders the bundle answers each as Unknown); Metal 4.

**Where the decoder lives.** In reims-vgpu (`graphics::decode`), generic over `P: Platform`.
The reims-vgpu-graphics crate stays the transport
(rings, region, registers); the decoder consumes ring bytes and drives
`Platform`.

**What a walk sees.** No lock of the device's is held across a command buffer's
walk and commit. Each context's objects are in a table of their own, each
message is carried out on a decoder of its own, and every lock is held for a
short section (the list is in `crates/reims-vgpu/src/graphics/decode/mod.rs`).
Ring 0 goes on while a queue walks, and so does every other queue, and the
queue's own later buffers are walked beside it. What the guest observes is what
one lock held from each buffer's take to its commit would give, each other
message coming wholly before the take or wholly after the commit:
- **Objects.** A command buffer names objects as its context's table was when
  its first lookup (its queue, at its begin) took its view of the table. A
  create, destroy or close carried out on another thread after that is not seen:
  an object destroyed during the walk is named whole, and let go of after the
  commit; one made during the walk is not named, and the op naming it faults.
  The begin comes after ring 0 has carried out every message of its context's
  published before the buffer was taken ("A buffer's wait on ring 0"), so a
  buffer finds every create its process sent before it. A close during the walk
  empties the table at once, and is answered after the buffer's completion
  handler.
- **The commit order.** A buffer answered `CB_SUBMITTED` at its take or its
  doorbell holds a ticket until it is committed (or its stand-in is), and a
  buffer of its context begun after the ticket is committed after it. A buffer
  begun before the answer does not wait: the guest sent it with no answer in
  hand. Another context's buffer waits for no ticket of this one: it names none
  of the context's objects, and what the two share, an IOSurface, is ordered on
  the GPU ("Surface order"), as a Mac orders tracked resources by commit only
  within a process (dgpu-oracle.md, Q6 and Q16). So one process's long walk (a
  cold make in a draw) holds up only its own process's commits. How:
  `decode/sequencer.rs`.
- **Range messages.** `BUFFER_DID_MODIFY_RANGE`, `TEXTURE_REPLACE_REGION` and
  `TEXTURE_DID_MODIFY_DATA` reach the platform's next submission. One is carried
  out once every ticket its context held when it came is given back, so a buffer
  answered before the message was sent does not see its bytes. A buffer of the
  context not answered at its take is not waited for, and may see the bytes, as
  it may on Metal. Ring 0 does not wait: the message is checked there, and its
  platform call is made where the last ticket is given back, a context's range
  messages one at a time in the order they came. Every command buffer of the
  context begun after it came is committed after it, and its context's close and
  its blocks' releases are answered after it. It reads the block when it runs,
  not when it came: a CPU write made after the message and before the next
  commit may reach the GPU with it, as Metal's copy of a `Managed` resource is
  made at the next submission.
- **Device caches.** A command buffer counts among the users of each cached
  block it uses from its begin to its commit. A fill follows every user counted
  before it was asked, and a copy out of a cache (a download, a release, the
  block named again) every such user that may write it. No thread that asks a
  copy waits for those users: a copy none holds up is made at once, and any
  other in the finish of the last of them. A buffer counted after a copy was
  asked waits for it on the GPU where it reads what the copy writes or may write
  what the copy reads, and holds its queue meanwhile, as a buffer that waits for
  an event does. A block named again waits on ring 0, for its writers and the
  copies asked. How: `decode/surface_cache.rs`.
- **The device's reset.** A reset ends every queue at once and is passed to the
  host on the control thread, before anything the guest publishes after it. Each
  message carried out off the control thread holds a gate shared, from before it
  asks whether its poster is stale to its end, and so does each compile's and
  library make's store; the host's reset holds the gate alone. So a walk in
  flight names its objects and commits, and then every object goes; a message
  after the gate finds its poster stale.
- **A queue's own order.** A queue's service thread begins each of its command
  buffers in the order the guest published them and hands the walk and the
  commit to the queue's lane, whose threads walk several at once. Each buffer
  gets its turn at its begin, and its commit, its stand-in's commit and the
  failure posted at once for it wait for every turn before its own, so they come
  in the order the buffers were taken. A walk encodes into its own command
  buffer, which the platform runs in commit order: Apple's Metal guide lets a
  queue's buffers be encoded on several threads and run in the order they are
  committed. Four things a buffer does before its commit are seen beyond it, and
  each keeps the queue's order:
  - its hold of its queue: a buffer that waits for an event, or for a deferred
    copy of a device cache it follows, holds its queue from its begin, so a
    buffer after it that asks for its `CB_SUBMITTED` is answered at its
    scheduling;
  - a video encoder's work, which its session starts as it is walked: a buffer
    that holds one is walked only in its turn;
  - its signal of its queue's surface timeline ("Surface order"), and the
    release that stands in for one of a buffer that does not run: each is
    decided in the buffer's turn, after its walk;
  - its answer at its take, posted at its begin, before the buffers before it on
    its queue commit: everything its process sends after the answer is committed
    after the buffer, so nothing sent later sees the difference.

How the lane's threads are made, bounded and woken, and why the waits end:
`decode/lane.rs`. A buffer that need wait for nothing is walked on the service
thread itself where it is short (2 KiB of message, or 8 KiB with nothing
published behind it); the thread then marks its ring walking (`consumer_idle`
2), for which the guest rings only for a buffer that asks for its `CB_SUBMITTED`
(`graphics.rs`, `carry_out`).
- **A command buffer in parts.** The Vulkan platform starts a command buffer's
  GPU work only at its commit, so a long buffer's walk and its GPU work would
  run in series: WindowServer's composite of a Liquid Glass desktop walked 2.6
  to 3.5 ms and then ran 1.6 to 3.3 ms on an RTX 5080 Laptop GPU. So the walk
  commits such a buffer in parts, each cut between two encoders and committed on
  the buffer's queue in order. The guest sees one buffer: its handlers, records,
  ticket and commit marks are its last part's, its error the first failed
  part's, and its GPU times start at the first part's start and span the parts'
  GPU time summed. While its parts are out no other command buffer of its
  context is committed, so each other message comes wholly before its commit or
  wholly after it. A buffer splits only where the whole of it could be committed
  then, waiting for nothing, and is kept whole where a part would answer
  otherwise (`rt_platform/command.rs`, "Parts"). A buffer whose walk faults
  after a part fails at its stand-in's completion; the parts committed before
  the fault ran, as the encoders before a fault of Metal's GPU run. When it
  cuts, how many parts, and how far a walk runs ahead of the GPU:
  `decode/split.rs`.
- **What still waits on ring 0's thread:** a block named again, for that block's
  writers; a present's fill, for that block's users begun and not finished; and
  the device's reset, for every message in flight. A context's close waits for
  no walk: it is answered once its buffers have finished.
- **A landed download at ring 0's doorbell.** A write of ring 0's doorbell
  through `Device::mmio_write_taking` answers ring 0's next message on the
  writing thread where it is a `SURFACE_DOWNLOAD` the host has carried out
  already (`Host::surface_downloaded`), so a CPU lock with nothing left to copy
  does not wait for the control thread's wake. QEMU takes ring 0's
  doorbell with an ioeventfd, so under QEMU this applies only once
  `reims-graphics-pci` sends that write through `_mmio_write_taking` too.
- **The answer at the doorbell.** A queue's doorbell write, on the guest's vCPU,
  may answer `CB_SUBMITTED` to the buffer at the head of the queue's ring before
  the queue's thread wakes to take it (`Device::mmio_write_taking`), where the
  buffer would get it at its take and nothing need be waited for or allocated.
  The stream's last op must be the buffer's `SUBMITTED`, where the bundle
  appends it at the commit, so a buffer that does not ask costs the vCPU no scan
  of its ops. One that waits for a copy of a device cache, an event or another
  queue's buffer, sits behind a held buffer, or finds a lock busy is left to the
  queue's thread. The answer takes the buffer's turn and its ticket together, so
  its commit and every commit it orders come where they would had it been
  answered at its begin. The record is on the queue's completion ring before the
  doorbell write returns, so `commitAndWaitUntilSubmitted` returns with no
  interrupt and no wake of the completion thread on its way
  (`RgfxReplyReader::holdsSubmitted`). Where ring 0 is behind (a create of its
  process's not yet carried out), the lane's thread that carries out the last of
  it offers the buffer the same way. Under `DOORBELL_ASKS` only a write that
  carries `RGFX_DOORBELL_ASKS` is answered; a plain write wakes the queue's
  thread alone.
- **Routed doorbells.** A plain doorbell write needs nothing of the host but the
  wake of the queue's thread, so where the guest took `DOORBELL_ASKS` each
  queue's thread sleeps on an eventfd of its own as well as on its wake, and the
  device hands the host that eventfd with the ring's id at the queue's create
  (the C API's `route_doorbell`). QEMU registers it with KVM as an ioeventfd on
  `DOORBELL` matching the ring's id exactly, so KVM signals it inside the
  guest's write with no exit to QEMU; the asking write, the id with bit 0,
  matches no route. (Measured on the Radeon 780M host: a write QEMU takes as an
  ioeventfd costs the guest 8.9 us, one it runs through the library 13.4 us.)
  The device routes at most 128 queues' doorbells: KVM holds 1000 devices on its
  MMIO bus, and QEMU ends the VM where KVM refuses one. A queue past them, or
  one whose route the host refuses, keeps its doorbell on the write, logged once
  per kind and then counted. A queue's route goes at its destroy, its context's
  close and the device's reset, and QEMU drops every route at its teardown. QEMU
  adds and drops a route under the BQL before the callback returns, so the
  device calls it holding no lock of its own but the queue's `routing`, which no
  function a host calls takes, and on a thread no create's answer waits for. A
  route that lands after a reset ended its queue is dropped, and the queue the
  guest made again over the ring is woken. A route changes no order: the ring's
  records, its completions and interrupts are the thread's. Where the guest took
  `DOORBELL_PAGES`, a queue of a context with a doorbell page is routed at the
  page's doorbell in BAR4 instead, and the page's routes count among the 128
  ("BAR4: the doorbell pages").
- **A process rings at its doorbell page.** Where the kext mapped the context's
  doorbell page (`OpenContext`'s seventh output), the bundle rings a queue with
  one 32-bit store of the ring's id at the page's first byte, a DMB OSHST before
  it on arm64 and the store one STR of a W register, the one form a hypervisor
  decodes from its abort's syndrome (`guest/bundle/src/RgfxDoorbellPage.hpp`).
  The store exits to the hypervisor as the kext's register write does, so what
  it saves is the call into the kext. The control ring's held messages still go
  first. With no page the bundle calls `Doorbell`.
- **Ring 0's doorbell rings out of its lock.** The framebuffer publishes a post
  on ring 0 under its submit lock and reads whether the host's consumer sleeps
  there, and writes `DOORBELL` once it has let the lock go
  (`rgfxControlPublishWantsBell`, `guest/kext/src/RgfxControlRing.hpp`), as
  another CPU's post would otherwise wait the write's exit out under the lock. A
  doorbell is a wake: two posts that both find the consumer asleep ring twice.


## Stage 3 guest stack

How a Metal bundle plugs into macOS, in Apple's own terms:

- **Discovery/load.** The bundle installs under `/Library/GPUBundles/`. Metal
  does not scan that directory; it loads the bundle from two properties on the
  accelerator service's registry entry — `MetalPluginName` (the path) and
  `MetalPluginClassName` (the Obj-C class Metal instantiates as the
  `MTLDevice`) — under `IOMatchCategory IOAccelerator`. Our
  **accelerator kext** matches our PCI device and publishes those two keys;
  the bundle ships beside it.
- **Trusted-bundle gate (with SIP on).** Before it loads a GPU bundle from
  `/Library/GPUBundles`, Metal asks the system whether that path is trusted,
  and the answer is yes only for a path carrying the particular SIP "rootless"
  storage class the OS gives the bundles its own kext-staging writes there (or
  for a path sealed on the system volume). A bundle merely copied onto the data
  volume does not carry it, so with SIP on Metal declines to load it and
  WindowServer, finding the accelerator registered, crashes and restarts in a
  loop.
  Our install kext (`guest/rgfxgate`, a Graft client) therefore writes the
  bundle to the data volume and gives the whole tree that exact storage class
  and the matching restricted flag from kernel context, below the file-system
  MAC layer, so only our bundle's own paths are tagged and SIP is relaxed for
  nothing. The unsigned bundle's executable still has to pass library
  validation when WindowServer and the Metal helpers map it; the same kext
  answers the library-validation, mmap and signature MAC checks for our bundle
  by its code-directory hash, leaving every other binary's signing rules
  untouched. The signature check, the wall that gates the other two, also
  requires the executable's path to be under `/Library/GPUBundles`, so the
  exemption follows the installed bundle and a byte-identical copy of it placed
  elsewhere is not trusted — the same pinning the install writes carry. No
  boot-arg and no SIP relaxation is involved in it (the boot-args an x86-64
  VM boots with are reims-util's: `keepsyms=1 tlbto_us=0 vti=9 clump_size=16`
  in every OpenCore image reims-ctl makes now, where an image made before
  keeps the first three alone until it is made again, and none of them is
  the gate's) — the guest
  boots with SIP fully enabled (measured on an RTX 5080 Laptop, x86-64 macOS 26.6.1: desktop
  composites on our Metal device and Safari WebGL renders, `csrutil` enabled).
  `/Library/GPUBundles` itself comes with every install: the data-volume
  template on the sealed system volume holds it, already restricted and of
  that storage class (measured: the x86-64 26.6.1 guest and a 27.0.1 host).
  The install kext waits for the data volume to mount (`/Library/Preferences`
  appears) and creates the container, with the same class, only where it is
  missing.
  - *The platform mark (arm64 macOS 14.0 to 14.3.1).* Their dyld loads the arm64e slice of a
    platform binary only: it adds the file's signature and asks the kernel for its mark
    (`F_GETSIGSINFO`, `GETSIGSINFO_PLATFORM_BINARY`). Our bundle's is ad-hoc, so dyld found no
    slice to load ("missing compatible architecture (have 'arm64,arm64e', need '')"), and
    WindowServer aborted for want of a Metal device every 30 s, the screen black (measured on
    14.2.1). On kernels before Darwin 23.4 the signature hook adds `CS_PLATFORM_BINARY` to the
    flags of our bundle's own executable, by the same hash and folder it is admitted by
    (`rgfx_vsig_flags`). macOS 14.4's dyld no longer asks, and there the hook marks nothing.
  - *Checklist (per supported OS).* The three load hooks and the three install
    hooks are Graft routes of six XNU MAC dispatchers
    (`_mac_file_check_library_validation`, `_mac_file_check_mmap`,
    `_mac_vnode_check_signature`, `_mac_vnode_check_{create,open,truncate}`),
    whose argument lists `RgfxGateHooks.cpp` hard-codes. Routing is by symbol,
    not by raw bytes, so a moved patch site is not the risk; a changed
    *prototype* is. RgfxGate has no kernel version range, so when a release
    joins the test matrix, re-verify each of the six prototypes against that
    release's kernel before shipping it, and confirm `_csfg_get_cdhash` and
    `_csblob_get_cdhash` still resolve (a miss on either now logs loudly and
    leaves the gate inert rather than bricking silently).
  - *Free-page order (x86-64).* An x86-64 kernel keeps its free pages on queues
    a clump at a time (4 pages unless the `clump_size` boot-arg says otherwise),
    each clump's pages in ascending order. macOS 15 and 26 refill a CPU's list
    of free pages through `vm_page_free_queue_grab`, which pushes each page it
    takes onto the head of the list it returns, so a CPU's pages come out each
    clump backwards and a range faulted from its first page up lands a page a
    run of guest RAM (**measured** on the 15.8.2 and 26.7.2 kernels' code, and
    on 26.7.2's views: an app's no-copy buffers 0.91 runs a page). macOS 11 to
    14 have no such function and build the list head to tail, so their pages
    come out ascending (**measured** on the 11.7.11, 12.7.6, 13.7.8 and 14.8.9
    kernels' `vm_page_grab_options`). Where the kernel has
    `_vm_page_free_queue_grab` and `_vm_page_get_next`, RgfxGate routes the
    first, in a request of its own that leaves the client's published state as
    it was, and reverses each list it returns, so the pages come out in the
    order it took them (`RgfxGateFreeOrder.cpp`, `rgfx_free_order.h`). The route
    runs under the free-page lock with preemption off and only moves pointers.
    Before its first reversal it checks once that word 0 is the link (against
    `vm_page_get_next`) and that the first list of two or more pages ends after
    the count the function returned, following a link only where it is 0 or an
    8-byte-aligned kernel-half address (a vm_page's word 0 is a union with two
    packed 32-bit links); where either fails, every list passes through for the
    rest of the boot. Such a release's views would come out descending, as the
    kext no longer faults a range from its last page down, so a boot of a new
    release checks that RgfxGate's `RgfxFreeOrder` reads `link` `checked`
    (`ioreg -l -w0 -c RgfxGate`, with `calls`, `reversed` and `pages`). Nothing
    reads a setting or a boot-arg. Known gap: Graft routes
    vm_page_free_queue_grab by replacing its first whole instructions, at least
    14 bytes (17 on 26.7.2), with a 14-byte absolute jump padded with NOPs; the
    original instructions move to a trampoline. It writes them inside
    mp_rendezvous_no_intrs: every CPU is held in the rendezvous with interrupts
    off while one CPU writes, and all of them serialize instruction fetch before
    resuming. Graft cannot rule out a CPU that was interrupted part-way through
    those first instructions and held in the rendezvous: on resuming, it would
    execute from the middle of the new bytes. This function runs with preemption
    disabled but interrupts on, so only an interrupt can stop a CPU there. Graft
    installs before BSD starts; the gap is not closed, and no boot has shown it.
    No branch inside the function lands in those bytes on 26.7.2 (read from the
    26.7.2 kernelcache).
  - *One time for all CPUs (x86-64).* XNU takes the TSCs of all CPUs for one
    clock: its scheduler panics ("Non-monotonic time") where a thread starts to
    run before the time another CPU made it runnable. Where the host's Linux has
    marked its TSC unstable, KVM sets each vCPU's TSC anew, by itself, whenever
    the vCPU's thread is scheduled in, and they part by microseconds
    (**measured** nested, on a host started with `tsc=unstable`: 0.8 and 9 us at
    two panics of macOS 26.6.2's installer; **read** in Linux's
    `kvm_arch_vcpu_load`, which no setting of QEMU's changes). RgfxGate gives KVM
    a page for its clock (`MSR_KVM_SYSTEM_TIME_NEW`), whose
    `PVCLOCK_TSC_STABLE_BIT` says whether the TSCs run as one, and looks at it
    once a second. While it says yes the kernel stays as it is. Where it says no,
    `_rtc_nanotime_read`, the one function every reader of the time in the
    kernel calls, is replaced by one that raises what it read to the last time
    any CPU was given (`RgfxGateClock.cpp`, `rgfx_clock.h`). It computes the time
    itself from the kernel's `pal_rtc_nanotime_info`, and is checked against the
    kernel's function first. It is no route of Graft's, which refuses the
    function's `LFENCE` and routes only before BSD starts: a 5-byte jump goes
    into the padding after the function and a 2-byte jump to it takes the place
    of the first two bytes, in one aligned store, with every other CPU held in
    `mp_rendezvous_no_intrs`. The first instruction is 3 bytes long, so no CPU
    can be stopped between the two bytes and the third.
    - The function is known by its first instruction, its end and its padding.
      It is known in 11.7.11, 12.7.6, 13.7.8, 14.8.10, 15.8.5, 26.6.2 (the
      installer's), 26.7.2 and 26.7.5 (**measured**). A kernel with another one stays as
      it is, and Graft's log says so ("clock: "): on such a host it can still
      panic.
    - A read costs 35 to 37 ns in place of 31 to 33 on one CPU. Where 8 or 16
      CPUs each read every 2 us, it is about 72 ns, and 150 (8) and 250 (16)
      where they read back to back (**measured**, the two functions in a
      program on an 8-core host).
    - Known gaps: the kernel's time before RgfxGate starts, and programs, which
      read the TSC themselves. Where a program's four threads each read the
      time in turn, 4 in 100 readings were before the last one, by 0.13 us and
      5 us on average on two hosts and by 1.2 ms at most (**measured** in macOS
      26.7.2 on nested hosts started with `tsc=unstable`).
  - *Free-page order and the clump size.* Every OpenCore image reims-ctl makes
    boots with `clump_size=16`; an image made before keeps its boot-args until
    it is made again. The two are independent: the route sets the order in which
    a CPU's list hands out the pages it took, and the clump size how the pages
    are grouped on the colour queues those lists are filled from (16 colours of
    4-page clumps at the stock size, 4 colours of 16-page clumps at 16).
    **Measured**, the runs a page of the views of the ranges the kext wires at
    the desktop, without the route and with it: 1.00 and 0.26 on 11.7.11, 0.98
    and 0.32 to 0.44 on 14.8.9; and 0.70 with it on 15.8.2. In a timed walk on
    26.7.2 the route took 16% off the peak mappings, and `clump_size=16` on top
    of it 39 to 41% more, 6 to 8% off an OpenCL pass and 17 to 22% off the
    host's syncs of copied writable imports. All views together took 34% fewer
    runs with it on 11.7.11, 23% fewer on 15.8.2 and as many on 14.8.9, within
    two boots' spread.
- **Bundle updates.** The marker beside the executable (below, "Registration
  waits for the bundle") carries the kext's wire version, and the bundle is the
  kext's own payload, so a newer kext whose executable or wire version differs
  replaces the installed bundle. The replacement is atomic: the whole new tree
  is built and tagged in a sibling staging directory (`NAME.bundle.new`), then
  put in place with a single rename — an existing bundle is exchanged with it
  (`VNOP_RENAMEX`, `VFS_RENAME_SWAP`) and the old tree, swapped aside, dropped;
  where there is none the staged tree is moved in. A reader (WindowServer, a
  Metal helper) therefore sees either the whole old bundle or the whole new
  one, never a half-written one, so an upgrade that keeps the wire version
  cannot leave a torn executable mid-boot (the "RgfxGate rewrite race"). The
  container is never unlocked, so SIP is not widened around it even mid-upgrade.
  A bundle that is byte-current but untagged — staged by a tool under relaxed
  SIP and then first seen on a SIP-on boot — is detected and tagged in place
  without a rewrite. The test is the bundle directory's storage class and
  restricted flag together: a bundle copied into the restricted container is
  given the flag but not the class, and the class is what Metal reads.
  Userspace cannot remove the class even with SIP off, so only the kext writes
  or clears it. A current, tagged bundle is left as it is, and the boot writes
  nothing. The accelerator, in turn, registers only once RgfxGate has signalled
  that its install pass has ended, so it never registers against a tree
  mid-swap.
- **The bundle's place.** Where the bundle's files sit decides which
  sandboxed processes may read them:
  - a sandbox profile reads `/Library/GPUBundles` only where it takes the
    system's graphics rules. A profile built on the system's base profile
    without them reads under `/System` instead (**read** from the guests'
    profiles, arm64 13.6 to 27.0.1 and x86-64 11.7.11 to 26.7.3), and its
    processes (the 3D-preview service and the attributed-string agent on
    arm64, the attributed-string and app-lifecycle agents on x86-64) were
    refused a tree in `/Library/GPUBundles` and found no Metal device on our
    GPU, where on a real Mac they have one (**measured** on x86-64 26.7.2
    and on arm64);
  - a browser engine's GPU-process profile reads `/Library/GPUBundles`,
    `/System/Library/Extensions` and some directories of `/System`; of the
    directories under `/System/Library` that the system firmlinks to the
    Data volume (`Assets`, `AssetsV2`, `Caches`, `PreinstalledAssets`,
    `PreinstalledAssetsV2`, `Speech` and
    `CoreServices/CoreTypes.bundle/Contents/Library`), it reads only the
    last (**read** from the engine's profile, the Data volumes of x86-64
    11.7.11, 12.7.6, 13.7.8 and 14.8.9 guests, and 14.8.9's
    `/usr/share/firmlinks`);
  - the sandbox judges a file of the Data volume by its path under the
    system's firmlink to it, and a symbolic link by the link's target
    (**measured**, x86-64 26.7.2: the engine's GPU process was refused the
    bundle's files under `/System/Library/Caches` through the link at
    `/Library/GPUBundles`);
  - the booted system volume is a sealed snapshot that takes no write, below
    the MAC layer included (`VNOP_MKDIR` and `VNOP_CREATE` fail with EROFS;
    **measured**, x86-64 26.7.2 with SIP and authenticated root on), so no
    kernel route puts the bundle in `/System/Library/Extensions`.

  So on a full system RgfxGate places the installed tree in
  `/System/Library/CoreServices/CoreTypes.bundle/Contents/Library/ai.aneesiqbal.reims-graphics`,
  a Data-volume directory whose path is under `/System` (the system's
  firmlink of `CoreTypes.bundle/Contents/Library`), which both profiles read,
  tagged with the same storage class and restricted flag, and makes
  `/Library/GPUBundles/reims-graphics.bundle`, where Metal looks, a symbolic
  link to it, also tagged. Metal follows the link, maps the executable by the
  placed path, and IOGPU trusts it there; the signature pin and the install
  writes take the placed directory as well as `/Library/GPUBundles`. With the
  tree there, the browser engine's GPU process draws on our device, and the
  base-profile agents are refused none of its files (**measured**, x86-64
  26.7.2). An install or update first removes the link and moves the placed
  tree back to the link's path, then swaps the new tree in there as before
  (above), and places whichever tree is there afterwards: the new one, or
  after a failed write the old one, which stays whole throughout. A link that
  cannot be removed, or a tree that cannot move back, leaves the placement as
  it was and stages nothing. The writes go below the VFS, which skips its
  read-only check, so the steps make it themselves: where the place's path
  resolves to a read-only volume (no firmlink to the Data volume), nothing is
  written there and the tree stays at `/Library/GPUBundles`, and a placed tree
  on such a volume does not move back, so the install stages nothing. A pass
  that finds the link in place only tags it again; one that finds the link
  dangling, the place cleared, reads the bundle missing and installs it
  afresh. The steps' order is `guest/rgfxgate/src/rgfx_place.h`'s, which
  `guest/rgfxgate/tests/place_test.cpp` runs over real directories. A base
  system keeps the tree in `/Library/GPUBundles`. Placement admits reads only:
  on arm64 the 3D-preview service then reads and maps the bundle, and its
  profile still refuses it the open of our user client.
- **Device class.** The bundle's device subclasses Apple's private
  `IOGPUMetalDevice` and conforms to `<MTLDevice, MTLDeviceSPI>`; entry
  `-initWithAcceleratorPort:` (may return `nil` to decline). The base fills the
  limit tables (zero limits make CoreImage refuse), and the bundle implements
  the whole `MTLDevice` object graph plus enough of the GL/OpenCL private
  selectors. AIR arrives as `.metallib` through `newLibraryWith*`; the bundle
  takes the AIR slice, asks the host for it by its content key
  (`LIBRARY_LOOKUP`), and forwards the slice's bytes over the wire only where
  the host holds none (`LIBRARY_CREATE`), which the host compiles.
- **Core Image's link.** Core Image makes its kernel libraries (file type 1,
  whose kernels are extern functions of `functionType` 4, left out of
  `functionNames`) through `newLibraryWith*`, takes each kernel and its own
  helpers with the private `newExternFunctionWithName:`, and links them on the
  CPU in Metal's base device class (`newLibraryWithImageFilterFunctionsSPI:…`,
  which calls `newLibraryWithCIFilters:…` on the device). The link reads
  Metal-internal library data from each function, which no function of ours
  holds. So each library of ours keeps the bytes it was made from and makes, on
  first use, a shadow: Metal's own library over them (the base class's
  `newLibraryWithData:`), whose extern functions ours hold. The device's link
  overrides hand Metal the shadows, and make the library Metal links (the bytes
  it answers as `libraryDataContents`: one kernel, `ciKernelMain`) the device's
  own through `newLibraryWithData:`, so the kernel's pipeline is made on the
  host like any other (measured: macOS 27, and 26.6.1 in the guest;
  `tools/ci_probe.m` renders through it).
- **Load policy.** Loading our unsigned bundle into WindowServer, the Metal
  compiler helpers and sandboxed apps is done with SIP and library validation
  left on, by the install kext's two gates above — the rootless storage-class
  tag that makes the path trusted, and the code-directory-hash answer to the
  library-validation and signature MAC checks. It is a concern of our kext, not
  a boot-args relaxation.

## Stage 3 accelerator kext

`RgfxAccelerator` (`guest/kext/src/RgfxAccelerator.{hpp,cpp}`) is a second
IOService in the one kext, on the same PCI device as the Stage-2 framebuffer:
the framebuffer matches in category `IOFramebuffer`, the accelerator in category
`IOAccelerator`, both children of the one `IOPCIDevice`. Its `Info.plist`
personality holds only what matches the provider and names the driver, as
Graft takes a personality's other keys for the provider's matching ("Graft",
above). The accelerator sets its driver keys on its registry entry at the
start of `start`, before it registers (`setDriverKeys`), of the same types on
x86-64 and arm64: `MetalPluginName = reims-graphics` (the bundle
`/Library/GPUBundles/reims-graphics.bundle`) and `MetalPluginClassName
= RgfxMetalDevice`, which is how Metal (`IOServiceMatching("IOAccelerator")`)
finds and loads the bundle; `IOGLBundleName` (OpenGL, below);
`AcceleratorProperties`, whose
`IOAccelDisplayPipeCapabilities` say the display pipe and its transactions
are supported; and `DisplayPortCount` 1. Where the host decodes video it also
sets `IODVDBundleName`, `IOVARendererID` and `IOGVACodec` (hardware video,
Decided 16), before it registers (`publishVideoCodecs`). The accelerator maps
BAR 0 for the doorbell and
holds BAR 2 to map each process's part of it in; it touches no pixels and no
control ring (the framebuffer owns those).

**OpenGL.** The accelerator also carries `IOGLBundleName =
AppleMetalOpenGLRenderer`, the GL renderer OpenGL loads for an accelerator: the
system's own GL over Metal, which finds its Metal device among
`MTLCopyAllDevices()` by the accelerator's registry entry ID (the device's
`registryID`). The renderer hands the device each GL shader as GL IR and each
variant as plugin data; Metal's own devices lower the two to AIR in their
compiler service. The bundle has none, so it lowers a variant in the app's
process, through the GL code generator the system ships beside the renderer
(`libGLDPlugin<V>.dylib`, called in place), into a .metallib of one function,
and makes an ordinary library of it (`guest/bundle/src/RgfxGLFunction.h`,
`RgfxGLLowering.hpp`): the host compiles GL shaders as it compiles any
library. A tessellated draw's vertex and control shaders are one kernel the
renderer makes a compute pipeline of under a stage input descriptor; the
kernel takes the draw's vertices as a patch control point input, which Metal
compiles in no kernel, so its pipeline is made of the kernel made one without
the input under that descriptor (`RgfxGLStageInKernel`), whose fetch reads what
Metal's `[[stage_in]]` fetch reads (bit for bit on the M3 Max, every
attribute format: `guest/bundle/tests/gl_tests.mm`). A vertex function, the
fragment function it is paired with and the vertex descriptor may disagree in
the types they pass each other, which Metal's devices take of the renderer and
the host refuses; the bundle then lowers the function again to agree
(`RgfxGLLinkedDescriptor`). Measured on an x86 Mac (macOS 26.7.1, the Intel
UHD 630): the renderer runs on a non-Apple Metal device, and the bundle's
lowering draws what Metal's own does (`guest/bundle/tools/gl_probe.m`,
`gl_inject.mm`). An on-screen context's drawable is the IOGPU base's, over the
kext's GL drawable and window surface ("A GL window", below). OpenCL lists a
GPU for every accelerator that names an `IOGLBundleName`, and runs its kernels
through the same renderer. It answers a quarter of the device's
`maxBufferLength` as its largest allocation (`CL_DEVICE_MAX_MEM_ALLOC_SIZE`),
the one use the renderer makes of that length (macOS 27.0.1's x86-64 slice;
OpenGL reads it nowhere), so the renderer reads a longer one than the 2 GiB
every other caller does: what a Mac with the host GPU's memory answers, but at
most four times the longest buffer the host makes, so the host makes every
allocation OpenCL allows (`rgfxGLBufferLength`, `RgfxGLCaller.hpp`). macOS 11's
OpenCL does not follow that length: 11.7.10 answered 1 GiB on a card of 4 GiB
and on one of 24 GiB (measured; macOS 12 to 15 are not).

**The renderer's settings.** The renderer picks a set of per-vendor settings
for a device when it makes its first context (macOS
27.0.1, both slices): by the device's `vendorName`, "AMD" or "ATI" (AMD's
settings only where the device's class is the one of AMD's older Metal driver,
NVIDIA's otherwise), "NVIDIA" or "Intel"; for any other vendor by
`supportsFamily:` of Apple7, then Apple5; and it ends the process on a device
that answers none ("Unknown GPU!!"). Among what the settings decide:
- Whether the renderer sends GL's provoking vertex to the encoder
  (`setProvokingVertexMode:`, 1 for GL's default last-vertex convention, 0 for
  the first), before the first draw of each encoder and at each change. The
  Apple and AMD settings do. Under NVIDIA's and Intel's, the
  renderer reorders each triangle's vertices itself, with a compute dispatch
  that rewrites the draw's indices before every draw of triangles under the
  last-vertex convention. A line then keeps its first vertex's flat value, and
  under the first-vertex convention each triangle of a fan takes the fan's first
  vertex's: gl_cases' provoking-line-last and provoking-fan-first fail (measured
  on the M3 Max with a renderer given NVIDIA's, macOS 27.0.1). Measured: a game of
  about 770 draws a frame sends 770 such dispatches beside them (Xonotic, macOS
  26.7.2 on a Radeon 780M host). Measured: the M3 Max
  sends 1 and 0 to its encoder and passes every provoking case (macOS 27.0.1);
  the Intel 630's Metal GL renderer fails that one case (macOS 26.7.1, commit
  17b468160's measurement). The AMD Radeon Pro 5300M's Metal device is not of
  the older driver's class, so it takes NVIDIA's settings (its class read on
  macOS 26.7.1).
- With it, where GL's strips restart. The renderer rewrites the indices of a draw
  Metal has no primitive or index type of under any settings (fans, quads,
  polygons, line loops, 8-bit indices), and GL's restart with them. A draw it
  rewrites for no other reason than the last-vertex convention it draws, under
  the Apple and AMD settings, from its own indices, and GL's restart state and
  index are then the encoder's (`setPrimitiveRestartEnabled:index:`, sent for
  each encoder under every settings; read from the renderer of macOS 26.7.2).
  It draws a list with a restart index in it as it is too (traced, macOS 27.0.1
  and 11.7.11 to 14.8.9). Metal restarts strips alone, but in a pass whose
  descriptor has the private `openGLModeEnabled`, which the renderer sets on each
  of its passes, a restart is OpenGL's. Measured on the M3 Max (macOS 27.0.1),
  for lists of points, lines and triangles and for strips alike: enabled, they
  restart at the index; not enabled, at none; with no call, at the all-ones
  index. The bundle tells the host of such a pass (`RGFX_PASS_FLAG_OPENGL_MODE`),
  and the Vulkan platform restarts its lists on a device that can
  (`VK_EXT_primitive_topology_list_restart`); on another the index is a vertex
  in a list.
- Whether GL's `GL_POINT` polygon mode goes to the encoder as
  `setTriangleFillMode:` 2, which no public `MTLTriangleFillMode` names. The
  Apple, AMD and Intel settings send it. Measured with a triangle at mode 2: the
  M3 Max and the Intel 630 draw its three vertices' pixels, the 5300M fills it.
  The Vulkan platform draws them as the M3 Max does, as points of one pixel (the
  runtime's `TriangleFillMode::Points`, `VK_POLYGON_MODE_POINT`), where the
  device has `fillModeNonSolid`, and `pointPolygons` on a portability-subset
  device; elsewhere it fills the triangle.
- Whether glPointSize counts for a polygon's points: under AMD's settings each
  is one pixel, and under the Apple and NVIDIA's ones it has GL's size.
  Measured by gl_cases' polygon-point-size on the M3 Max, with the renderer
  given each vendor's settings (macOS 27.0.1). Front and back faces of
  different polygon modes keep each its own under all three
  (legacy-polygon-modes).
- Whether texture uploads and mipmap generation take the renderer's other
  path (`gldModifyTexSubImage`, `gldGenerateTexMipmaps`): the Apple settings
  alone.
- Whether it keeps `supportsForceSeamsOnCubemaps`' answer: the Apple settings
  alone; every other vendor's drop it.
- Who maps GL's clip space, z from -w to w, to the viewport's depths. Under
  NVIDIA's settings the renderer's vertex functions write z = (z + w) / 2, and
  the viewport has glDepthRange's depths. Under AMD's they write GL's own z,
  and the viewport's near depth is the middle of glDepthRange's: the driver's
  usual mapping then lands right, and the driver has to keep the z under 0,
  which Metal clips. It does so in a pass whose descriptor has
  `openGLModeEnabled`, under every settings. Measured with plain Metal calls on
  the M3 Max (macOS 27.0.1), for triangles, lines and points alike, with near
  and far the viewport's depths:
  - `MTLDepthClipModeClip` keeps z from -w to w, and `MTLDepthClipModeClamp`
    all, its stored depth held between 2 near - far and far, and 0 and 1;
  - the depth is near + (far - near) z / w, as in any pass;
  - the pipeline's property of the same name changes neither. Each pipeline the
    renderer sets in such a pass has it, and two of gl_cases' are set in a pass
    without it, whose draws Metal clips at 0 (counted in macOS 26.7.2).

  The bundle tells the host of the pass (`RGFX_PASS_FLAG_OPENGL_MODE`), and the
  Vulkan platform draws it so where the device has `VK_EXT_depth_clip_control`,
  with a viewport from 2 near - far to far. Where that begins outside 0 to 1,
  as under NVIDIA's settings, it clips a draw whose depth shows (in a depth
  buffer or to the fragment shader) at 0, where Metal draws what the renderer
  has mapped to a z under 0 at the depth 0 and GL clips it. A draw whose depth
  does not show keeps it, as Metal's: nearer than the near plane, it is drawn
  (gl_cases' nodepth-too-near, forced to NVIDIA's settings). On a host that
  clipped every draw at 0 a guest under AMD's settings lost all that lay nearer
  than the middle of its depth range, and VLC's film, drawn at z = -1, was
  black. gl_cases' ortho-* and nodepth-* cases check this.
- The largest point the renderer draws (`updateRenderPointSettings` clamps
  GL's point size to it): 16 pixels under Apple5's settings, 64 under every
  other set.

Apple7's settings and Apple5's are the same but for that point size: both
answer each of the settings above as Apple's (macOS 27.0.1's arm64e
slice). So the
narrowest answers that give a device the Apple settings are a `vendorName`
that holds none of "AMD", "ATI", "NVIDIA" and "Intel" and `supportsFamily:`
of Apple5; "Apple" without Apple5 or Apple7 ends every process that makes a
GL context.

Our device answers `vendorName` "AMD" on an x86-64 guest, on every host, the
vendor of the name it answers there, which holds neither "Intel" nor "NVIDIA"
(`rgfxMetalVendorNameOf` and `rgfxMetalNameOf` in
`guest/bundle/src/RgfxCaps.hpp`, and the reason in
`guest/kext/src/RgfxDeviceName.hpp`; the code of Metal Performance Shaders
alone is answered a `name` of no vendor on either guest, from macOS 15 on,
`guest/bundle/src/RgfxMpsCaller.hpp`). On an arm64 guest it answers the host
GPU's vendor, and "AMD" for any other (`rgfxVendorNameOf`). It answers no
Apple family short of Apple7 (`crates/reims-vgpu/src/graphics/device_info.rs`).

So its x86-64 guests get AMD's settings where the host draws all that they
leave to the driver, and NVIDIA's elsewhere, as the 5300M does. The renderer
picks AMD's by the device's `className` alone, the name of AMD's older driver's
class, so the device answers that name to the renderer's own code and its own
class name to every other caller (`guest/bundle/src/RgfxGLCaller.hpp`): Metal,
Core Image, WindowServer, Metal Performance Shaders and apps see no change. It
answers it where the device info's `flags` say the host draws under a last
provoking vertex, points for polygons, a restart at any index or none, and
OpenGL's clip space (the Vulkan platform's `answers::gl_raster_modes`:
`VK_EXT_provoking_vertex`, `fillModeNonSolid`, `VK_EXT_primitive_restart_index`
and `VK_EXT_depth_clip_control`). A host that lacks one, or an older one, says
no, and its guests keep NVIDIA's settings. The renderer asks once a process, so
an app that was running when its VM was saved keeps the settings it had, on
whatever host the VM resumes: with AMD's on a device that draws no last vertex,
its flat inputs come from the first, counted, with one line in the log, and on
one without OpenGL's clip space it loses the nearer half of its depths. What a
program loses by AMD's settings is glPointSize under `glPolygonMode(GL_POINT)`
alone; points drawn as points keep their size.

Its arm64 guests get NVIDIA's settings, or Intel's on an
Intel host. An arm64 guest on the M3 Max gets NVIDIA's
settings where the M3 Max's own renderer takes the Apple ones: GL lines under
the last-vertex convention take their first vertex's flat value there (arm64
macOS 27.0.1, a64walk2's walks), whatever the bundle and the host do with the
setter. The device does not answer Apple5 for it: Apple4's and Apple5's rows
hold tile shaders, imageblocks and nonsquare tile dispatch, which the device
does not carry (no tile pipeline crosses the wire) and the Vulkan platform's
runtime refuses on every device (its family audit, measured on an Iris Xe at
metal2vulkan c796a88d6a: 26 rows of Apple5's block it, these four among
them). Apple5 without Apple7 is also no Mac's answer, which is why the
device claims no Apple family short of Apple7 (`FIRST_MAC_APPLE_FAMILY` in
`device_info.rs`).

**Registration waits for the bundle.** Where the accelerator is registered and
its bundle is not on disk, every WindowServer aborts in CoreDisplay as it
brings the display up, and launchd starts another until it gives up: the
screen stays black. That is every boot before the bundle is installed: the
install boot, Recovery, the installer. Where no accelerator is registered,
WindowServer composites in software on the framebuffer. Measured on an RTX 5080 Laptop
(x86-64 macOS 26, no bundle): an accelerator that does not start leaves
WindowServer up with a console session and the desktop drawn, the framebuffer
still naming it in `IOAccelTypes`; a registered accelerator still aborts it,
the framebuffer naming it or not. So the accelerator starts as before but
registers only once its bundle is on disk:
- From its start, a thread call checks for the bundle's executable,
  `/Library/GPUBundles/NAME.bundle/Contents/MacOS/NAME`, NAME its
  `MetalPluginName`, and for the marker of the kext's wire version beside it,
  `Contents/Resources/wire-version-N` ("The wire's version"). An executable
  without that marker is a bundle of another version, and counts as none.
- WindowServer's first server connection to the framebuffer, which comes before
  any of the accelerator's user clients, settles it: the accelerator checks once
  more and registers at once where the bundle is there. No check runs after it.
- **RgfxGate's install pass comes first.** Where RgfxGate installs the bundle,
  nothing on disk counts while its install pass is under way, as WindowServer
  could then load a bundle mid-rewrite. RgfxGate publishes `RgfxGateInstallDone`
  on IOResources, false from the pass's start and true once the pass has ended,
  on every path. Where no Data volume has mounted after 60 s it says that the
  pass has ended without one, so nothing waits, and goes on looking: a volume
  that mounts later still gets its pass before launchd starts WindowServer
  (`rgfx_data_wait`). The check looks again while it is false. The settling
  connection waits up to 5 s for it, and leaves the accelerator unregistered for
  the boot where the pass is still under way.
- **Only RgfxGate's own bundle counts.** RgfxGate's hooks admit the executable
  it carries alone, by its code directory's hash. An older build's of the same
  wire version has the kext's marker and is refused, and WindowServer would
  abort at every boot under an accelerator registered for it. So the accelerator
  registers only where the pass's result (next) is `RGFX_GATE_INSTALLED`,
  `_TAGGED` or `_PRESENT` (`rgfxGateAdmits`), and where there is no result, as
  where Graft or a hook of RgfxGate's was refused, it stays unregistered. Not
  covered: an arm64 guest with FileVault, whose accelerator the BaseSystem's
  pass registered before the full system's pass fails.
- **A pass that leaves another build's bundle in place** leaves the desktop
  drawn in software for the boot, which the host is told. It does so for one
  of three reasons, each of which it publishes as its result
  (`RgfxGateInstallResult`, "The guest's bundle, told to the host"): no Data
  volume had mounted by the time WindowServer opened the display, 60 s or more
  after the pass's thread started (`RGFX_GATE_NO_DATA_VOLUME`); a write, mkdir
  or rename of the staged tree failed (`RGFX_GATE_FAILED`, with its errno: a
  full disk, `ENOSPC`; an I/O error, `EIO`; a Data volume mounted read-only,
  `EROFS`); or it could not start (`RGFX_GATE_REFUSED`: no thread or VFS
  context). The sealed system volume does not stop it, since
  `/Library/GPUBundles` is on the Data volume, and neither does a bundle in
  use: the swap renames the directories, a process keeps the files of the old
  tree it has open, and WindowServer's connection waits for the pass (above).
  The pass runs again at every boot, so the next boot replaces the bundle
  where the cause has passed: after a full disk, once space is freed.
- **The framebuffer comes first too.** A process's context reaches the device
  only through the framebuffer's rings, so the check registers the accelerator
  only once the framebuffer has started as well (`ReimsGraphics::hasStarted`). A
  context opens only while the framebuffer is started (`kIOReturnNotReady`
  otherwise), and a close that finds none started gives its context's units back
  at once: the device's last reset dropped every context's objects ("Reset").

- **A bundle installed later takes effect at the next boot**: a running
  WindowServer never sees a GPU appear under it. The guest's install puts the
  bundle in place and reboots.
- **x86-64's Recovery and installer composite in software.** RgfxGate's
  x86-64 build installs nothing where `/System/Installation` exists, so the
  accelerator stays unregistered there and WindowServer draws Recovery's and
  the installer's windows on the framebuffer, at our mode. The bundle could not give them Metal
  anyway. Recovery's base system ships no `IOGPU.framework`, and our device
  subclasses that framework's `IOGPUMetalDevice`. Measured on the x86-64 15.4
  and 26.6.2 recovery images: neither has the framework in
  `/System/Library/PrivateFrameworks`, and 26.6.2's dyld cache names no
  `IOGPUMetalDevice`. In 26.6.2's Recovery, `/Library` is a link to
  `System/Volumes/Data/Library`, a tmpfs that `rc.temporaryDataVolume` mounts. A
  probe build of RgfxGate wrote and tagged the bundle there and the accelerator
  registered. WindowServer then opened the bundle's executable and mapped it
  through RgfxGate's checks, but never opened the user client `IOGPUMetalDevice`
  opens (type 5), and it aborted at every launch with the screen black. In
  15.4's Recovery, `/Library` is a directory on the read-only HFS root,
  `/Library/GPUBundles` stays on that root all boot (Recovery's RAM disks cover
  only other directories), and `kernel_mount` is not in the kernel symbol table
  Graft resolves. The installer's second stage, the boot after a Reinstall from
  26.6.2's Recovery, is no full system either: it roots from the base system it
  copied into `macOS Install Data`
  (`auth-root-dmg=file:///macOS%20Install%20Data/BaseSystem.dmg` in its
  boot-args), a read-only APFS volume, with `/Library` on the same tmpfs. The
  probe build failed there as it did in 26.6.2's Recovery: registered, mapped by
  WindowServer, no type 5 user client, and WindowServer aborted at every launch
  with the screen black. With today's set, the accelerator stays unregistered
  there and the stage's progress screen draws. So the skip stays.
- **arm64's BaseSystem draws through Metal, so the bundle goes there too.**
  On arm64 the kernel roots from the system volume and pivots onto the paired
  Recovery volume's `arm64eBaseSystem.dmg` on every boot
  (`imageboot_pivot_image`). launchd's `select-boot-mode` then leaves for the
  full system by a userspace reboot, which keeps the kernel and its kexts, or
  stays: for FileVault's unlock (`fvunlock`: every cold start of a FileVault
  guest, and every restart but `fdesetup authrestart`'s), for Recovery, and
  for the obliteration boot (`eacs`). That BaseSystem ships `IOGPU.framework`
  and Apple's GPU bundles, and its WindowServer composites with Metal only:
  with no Metal device it aborts 30 s after it starts, in SkyLight's
  `WSSystemCanCompositeWithMetal`, and launchd starts another, the screen
  black (measured on 15.6.1 with no RgfxGate: four aborts in four minutes,
  each at 30 s). So RgfxGate's arm64e build installs there as well. In the
  BaseSystem `/Library` is a link to `System/Volumes/Data/Library` on the tmpfs
  `rc.temporaryDataVolume` mounts from `/System/Library/Templates/Data`, whose
  `Library/GPUBundles` carries the rootless class. The pass first checks that
  volume takes writes (`vfs_isrdonly`, as the writes go below the VFS), then
  writes and tags the bundle there (3.7 ms on 26.6.2), and the accelerator
  registers as on a full system's boot.
  - AMFI refuses all but platform code in the BaseSystem, with a fatal
    description ("The system only allows platform binaries"). RgfxGate's
    signature hook admits the embedded bundle's cdhashes under
    `/Library/GPUBundles` or, as a BaseSystem's vnode path names it,
    `/System/Volumes/Data/Library/GPUBundles`. Where it admits the bundle past
    AMFI's refusal it drops that description: XNU's dispatcher panics on an
    answer of 0 that leaves one set (measured on 26.6.2:
    `mac_vnode_check_signature: MAC hook returned no error, but status is
    claimed to be fatal`, then a reset at every boot).
  - macOS 27's BaseSystem does not trust the bundle on that tmpfs by itself.
    IOGPU loads a GPU bundle only from a trusted path, and with SIP on
    libsystem_sandbox's `gpu_bundle_is_path_trusted` asks the Sandbox policy,
    through `mac_syscall(2)` call 2, whether writing the path is rootless
    protected for the storage class `KernelExtensionManagement`. 14, 15 and 26
    answer yes for the tagged bundle on the tmpfs; 27 answers no (measured on
    27.2.1: the bundle written and tagged, the accelerator registered,
    WindowServer reading `MetalPluginName`, then aborting every 30 s with the
    unlock screen black). RgfxGate's arm64e build routes the Sandbox policy's
    `policy_syscall` through Graft (0.4.0 and later) and, while the root is the
    BaseSystem, answers yes for exactly that query on a path under the bundle;
    every other call, and every call on a full system, goes to the Sandbox
    policy's own handler (`wrapSandboxPolicySyscall`,
    `rgfx_rootless_trust_ours`). Each install pass clears the answer and only
    the BaseSystem's pass sets it, so the full system's pass after the unlock
    hands the query back to the Sandbox policy. With it, on Graft 0.4.0, the
    unlock screen draws on 27.0.1 and 27.2.1 and the password reaches a desktop
    drawn with Metal 3 on our device.
  - After that pass RgfxGate watches the Data volume (the file system of
    `/Library/Preferences`, every 100 ms) and passes again on each one the boot
    moves to without restarting the kernel: the full system's, once the
    password unlocks it (`rgfx_pass.h`). The watch ends once the root is a full
    system whose Data volume has had its pass. A boot that starts in its full
    system has no watch: RgfxGate starts after its userspace reboot.
  - The accelerator stays registered across the userspace reboot, so the full
    system's WindowServer finds a GPU before that system's Data volume has had
    its pass, and that volume can hold another build's bundle, which RgfxGate's
    hooks do not admit. Metal reads the accelerator's `MetalPluginName` before
    it loads the bundle (IOGPU's `+[IOGPUMetalDevice
    registerAcceleratorService:]`, from Metal's `IOServicePublish`
    notification on `IOAccelerator`), so that read is the order: while the
    watch runs, each of its passes publishes the id of the root file system it
    ended under as `RgfxGatePassRoot` on IOResources, false once the watch ends,
    and the accelerator holds a process's read of `MetalPluginName`, alone or
    with its other properties, made on any other root until the pass of that
    root has ended, up to 10 s (`rgfxMetalNameWaits`). A read in the kernel,
    and every read on a boot that starts in its full system, goes on at once.
  - Measured on clones of FileVault guests whose Data volume held an older
    build's bundle. On 26.6.2 the unlock screen draws, the password unlocks, and
    the full system's pass replaces the bundle, ending 0.35 s after launchd
    commits the full system's boot; WindowServer starts after it, and the
    desktop comes up on our GPU. A second unlock cycle in the same VM finds the
    bundle current. On 15.6.1 (before the hold) the pass ends 0.42 s after that
    commit. With the full system's pass held back 8 s by a probe build (26.6.2),
    WindowServer read `MetalPluginName` before the pass ended, was held 5.1 s
    until it had, and then loaded the new bundle, with no abort.
  - Of the boots that stay in the BaseSystem, an arm64 guest on Ambrosia meets
    FileVault's unlock and the obliteration boot, not Recovery: Ambrosia boots
    no recoveryOS (its README and `docs/internals/replacing-iboot.md`), and the
    guest's `nvram recovery-boot-mode=unused` sets nothing (measured on 26.6.2:
    the variable reads back as absent, and the restart is FileVault's unlock
    again).
  - x86-64 is unchanged: its RgfxGate and ReimsGraphics binaries are
    byte-identical to the build without these.
- Unregistered, the accelerator refuses every user client
  (`kIOReturnNotReady`): a task can still reach it by the framebuffer's
  `IOAccelTypes` path.
- Neither the check nor its wait runs on the kext's start or the
  framebuffer's console path.

`RgfxAcceleratorUserClient`
(`guest/kext/src/RgfxAcceleratorUserClient.{hpp,cpp}`) is **our own** transport,
not Apple's IOGPU user-client ABI: the context's window ("Processes map only
their own"), where the bundle's `RgfxRegion` / `RgfxRingWriter` write into real
device memory, the device info (selector 0x10b), and
`externalMethod(kRgfxAccelMethodDoorbell)`, which writes a ring id to
`RGFX_REG_DOORBELL`. These ids/selectors are defined in `RgfxUserClientABI.hpp`,
which the kext and the bundle both include;
the bundle's wire handshake opens them with `IOServiceOpen` /
`IOConnectCallStructMethod` / `IOConnectCallScalarMethod`.

**The accelerator's user client: its numbers.** The selectors of the 'RGFX' user
client, each with its inputs, its outputs, its refusals and the kext feature bit
a bundle needs to use it, are in `guest/kext/src/RgfxUserClientABI.hpp`, which
the kext and the bundle include. A new selector takes the next free number
there, among the numbers below, and one that a kext may lack gets a kext feature
bit, which the kext sets in the second word `Features` answers once it carries
it out.

Every number is one that every WebKit web-content sandbox lets its process call
on an IOAccelerator connection, on every release from 11 to 26. WebKit's
web-content profile (`com.apple.WebProcess.sb`, its
`IOAcceleratorMessageFilter`) lists numbers on macOS 12 alone and refuses any
other there before the kext sees it: from Safari 15.1 to 17.6 every list holds
0-13, 15-18, 22-24, 28-31, 40, 42, 48, 256-265, 267, 268 and 512, the numbers
Apple's own drivers take. On macOS 11 and from 13 on it allows every number; its
asynchronous methods (0 and 47 on 12) and traps the bundle makes none of.
`user_client_words_test` holds the set, checks every number against it, and
checks that every `IOConnectCall*Method` in the bundle's sources names one of
these selectors.

Free of these are 30, 31, 40, 42, 48 and 0x200. Kept from use: 1 and 6, which no
kext ever answered, 2, which is the IOGPU base's device-info call on its own
client type, and 10, 11, 15 and 0x108, which kexts before gave to calls now
gone.

The numbers move only with the set: the bundle and the kext ship together. A
move takes the next selector map number (`kRgfxSelectorMap`), which `Features`
answers third, at a number it keeps in every map. A bundle whose map is not the
kext's has no Metal device in its process, logged, rather than call a number
that means another call there.

Where the device offers no `POOL` (an arm64 guest on a Windows host), the kext sets no `Pool`
bit, selector 16 answers `kIOReturnUnsupported`, and its processes keep the
region's blocks and the kext's chunked pages. A take's wait has no deadline ("No
deadline", above): the host answers each take of an open context, and the
context's close waits for its takes in flight.

**A GL window: the drawable (type 7) and the window surface (type 0x20).**
These are IOGPU's types, not ours. The bundle leaves `newGLDrawable` to its
IOGPU base, which opens type 7. The kext serves both types
(`guest/kext/src/RgfxGLUserClients.{hpp,cpp}`, with the rules in
`RgfxGLSurfaces.hpp` and their native test). Measured on a macOS 26.6.1
guest, for window-backed and layer-backed `NSOpenGLView`s alike:
- the app opens type 7, then its `SLSBindSurface` opens type 0x20 for the
  window's surface: `SetIDMode`(id, 0x4024), then `SetShape` with the
  view's size;
- the drawable's set surface (selector 1) names that id. Its lookups
  (selector 5) of indexes 0 and 1 get two IOSurfaces, which the kext makes
  in the app's task;
- the app draws into those IOSurfaces through the bundle, and WindowServer
  composites the window from them (screen dumps show the frames). It opens
  no user client of the accelerator for the window.

An app can give its drawable a size of its own (`kCGLCPSurfaceBackingSize`), as
a game that draws at a lower resolution than its window's does. Its set surface
then has `fixedSource` and that size, and the kext makes both colour buffers of
it. Measured on a macOS 26.7.2 guest: the app draws as it asked, and WindowServer
shows the picture unscaled in the window's top left corner, where a refusal left
the window blank. What tells WindowServer to scale it is not known. A front
buffer of the window's size does not: macOS's renderer takes both buffers to be
of the drawable's size, and an app whose size is the larger died on it.

The rules are IOGPU's, on macOS 26.7.1:
the mode and shape checks, the request bits a drawable's mode gives,
the eleven buffer slots and their formats, and when buffers are made again.
Not served, each answering `kIOReturnUnsupported`:
- surface modes of IOGPU's shared buffers (0x700000);
- a drawable's shared events;
- every surface method but `SetIDMode` and `SetShape`.

## Stage 3 device control

`RgfxDeviceControl` (`guest/kext/src/RgfxDeviceControl.{hpp,cpp}`) is the
third service on the PCI device, in a category of its own: an
`AppleGraphicsDeviceControl` (AGDC), the System-KC library class
AppleGraphicsControl.kext's plug-in defines. WindowServer's IOPresentment
builds a display pipe only for a framebuffer whose PCI device has an AGDC,
and AppleGPUWrangler pairs the AGDC with the GPU's record and sets its
attribute 3 to its `InitFlags`. Without one, CoreDisplay logs "Unable to find
display pipe for IOFB service" and WindowServer picks the software
compositor. The kext names the library in `OSBundleLibraries`; the loader
binds its base-class sites as it binds IOGraphicsFamily's.
`AppleGraphicsDeviceControl.hpp` is our declaration of the base class, from
the names and vtable order the KDK's x86_64 binary exports. The control
answers attributes 1 (its description), 3 (what it makes), 0x301 (the
wrangler's GPU index), 0x921 and 0x980 (which IOPresentment reads before it
builds a pipe), and refuses the rest.
