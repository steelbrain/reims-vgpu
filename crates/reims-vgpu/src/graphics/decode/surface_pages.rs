//! IOSurfaces whose GPU view is their own guest pages (`SURFACE_PAGES`,
//! `BUFFER_OVER_SURFACE_PAGES`; docs/graphics-kext/design.md, Decided 14).
//!
//! The accelerator kext wires an IOSurface's allocation while a process holds the surface's
//! shared block, and lists its guest RAM runs in the block (`SURFACE_PAGES`). The host maps the
//! runs as one view through the memory map ([`MemoryMap::new_range_mapping`]), and a `BUFFER_OVER_SURFACE_PAGES` buffer lies over the
//! view, so the GPU reads and writes the surface's own pages in place: no copy of them is made
//! or synced. The view is the block's until its `BLOCK_RELEASE`; each buffer over it holds it
//! until the platform frees the buffer.
//!
//! **The cache.** WindowServer lets a surface's last texture go and makes one again every frame, so
//! the kext gives the surface a fresh block each time (measured on an RTX 5080 Laptop, macOS 26
//! guest, a window dragged: 975 fresh blocks in 30 s, 729 of them one 8 MiB surface's). The views
//! made or taken last are kept, by their runs, each with a platform buffer over the whole view that
//! holds the runtime's import of its pages: a block over the same pages takes that view, and
//! buffers over it the live import, with no mapping or import made again. A view maps the guest's
//! pages themselves, so it never goes stale: the memory map's pages stay the guest's RAM while the
//! device lives (`GraphicsConfig::memory_map`). A pages block's view is kept so too, at its
//! block's release (below, "Pages blocks"). On metal2vulkan-runtime's platform the cache holds
//! pages blocks' views alone: the platform keeps no view of an IOSurface's pages (below, "Surfaces
//! with no views"), so no surface block's `SURFACE_PAGES` makes one to keep. What can outlive a
//! surface block's
//! `BLOCK_RELEASE` answer there is the platform's import of the block's pages under its device
//! cache (`surface_cache`): on a GPU whose memory is the host's (`ApiPlatform::shapes_in_place`), a
//! shape of the cache in place over the pages holds that import, and each texture over the shape
//! holds the shape's image, so the import lives while any such texture does, after the cache itself
//! has gone (`surface_cache::shapes`, "In place"). That import is no block the platform knows, so
//! no pin lies in it. But a command buffer its process published before the release, and begun
//! after the answer, still reaches a texture over the shape that the process destroyed meanwhile:
//! through an argument buffer, at the texture's resource index, with no entry named, since the
//! table keeps the texture's entry until such buffers are committed (`tables`, "After the buffers
//! posted before it"). So the release's answer waits for such buffers too
//! (`GraphicsDecoder::drain_context_after_published`), and their writes land in the pages before
//! the kext gives them back. One policy bounds what the cache keeps, three ways:
//! - **Bytes.** Its views map at most [`CACHED_BYTES`] (1 GiB): as a view is cached past it, the
//!   oldest go, whether a block holds them or not. Within it the cache is one order, the view
//!   cached or taken last at its back ([`cache`]), found by its runs' hash ([`runs_hash`]), so
//!   however many views a guest sends again in turn, a working set within the bound is kept
//!   whole. Of its views no block holds, the latest [`KEPT_IMPORTS`] (96) in that order keep the
//!   runtime's import of their pages; past them a view's import is dropped and its mapping kept,
//!   at the release that leaves the view unheld or at the age's next look once the buffers over
//!   it have let it go, and a block that takes it imports its pages again, outside the views'
//!   lock: a pages block's on its view's make, at a new address where the platform knows the
//!   import as a block, which its `PAGES_BUFFER_ADDRESS` answers ("Addresses the host gives"
//!   below). Its imports are bounded apart from its bytes, as views of a few pages hold an import
//!   each as a large one does: each import is one of the device's memory allocations, of which
//!   Mesa's Mac driver takes 4,096 in all, and on RADV every submission pays for each live one
//!   ([`KEPT_IMPORTS`]). The views blocks hold keep theirs, however many. **Measured**
//!   2026-12-07 on an Iris Xe (Mesa ANV 26.2.6), an x86-64 macOS 26.7.2 guest running a compute
//!   benchmark's OpenCL pass, the views' debug lines on: 1,712 pages blocks' views made in the
//!   pass. One of its workloads released and sent again a cycle of 81 buffers' blocks, each of
//!   0x7e9000 bytes in about 1,970 one-page runs, so the old bound, a count of 32, kept none for
//!   their next block: replayed in the cache's order, the cycle's views needed 82 kept, at most 633
//!   MiB and 134,927 mappings. Two others sent again views of 38 to 113 MiB, each 20 to 21 times,
//!   which a bound of 32 MiB a view at the release let go of every time: 15 and 6 views kept would
//!   have served them, at most 603 MiB and 306 MiB.
//! - **Room.** A view costs a kernel mapping a run where the platform counts them, and the views
//!   no block holds keep theirs within the other bounds, however many they are: none is let go of
//!   at a release for room. Room is made only for a view being made that lacks it (below), of
//!   views that give back no fewer mappings for their bytes than the view takes for its own, so a
//!   view that guests take again in turn is not let go of for one that the room holds no better.
//!   Where the room is plenty, a block over the same pages takes its view again: a fixed number of
//!   their mappings let go of a guest's views over and over though the budget had room for them.
//!   **Measured** 2026-11-23 on an RTX 3090 host (Linux 7.3.3, `vm.max_map_count` 1,048,576), an
//!   8 GiB x86-64 macOS 26 guest scrolling a browser's page on its own: blocks took the pages of
//!   scattered 10,000 KiB surfaces (2,151 to 2,500 runs) in turn about every 1.2 s, each such view
//!   made in 4.5 to 10.8 ms, and each of the step's 7 such makes in its 595 presents put the
//!   present after it 1.96 to 2.07 times the step's median interval late; 3 of the 7 were of runs
//!   whose views a fixed bound of 8,192 mappings had let go of 2.1 to 2.3 s before, while the
//!   process held 24,772 mappings at most. **Measured** 2026-12-13 on an RTX 5080 Laptop host
//!   (Linux 7.2.8, `vm.max_map_count` 65,530, NVIDIA 615.71.09), an x86-64 macOS 26.7.2 guest
//!   running a recorded compute pass, with the unheld views kept to leave the budget's headroom
//!   free at each release (as the cache did before): at the budget every release let go of the
//!   view just released (4,499 such let-gos, each at its release), and a block took the same pages
//!   again 0.12 to 0.40 s later (10th to 90th percentile), so 159 views were made 9 to 60 times
//!   each, 156 of them 20 or 21 times, 2,807 of those 3,231 makes through dma-bufs and copied,
//!   which took 0.91 s making room, 10.38 s mapping and 21.11 s importing. Its requests and
//!   releases replayed under this policy (sizes and run counts alone) made 2,047 views, against
//!   5,082, none of them more than twice
//!   (`a_recorded_compute_pass_makes_no_view_more_than_twice_at_the_budget`). The pass run again
//!   under this policy on the same host and guest made 2,060 views over 2,037 sets of runs, against
//!   5,112, none of them more than three times: the views of the 2 sets made three times were let
//!   go of for room before each make after the first. Its makes took 1.16 s making room, 1.98 s
//!   mapping and 4.66 s importing, against 1.29 s, 12.15 s and 24.48 s for all 5,112 before
//!   (**measured** 2026-12-13).
//! - **Age.** A view no block holds goes once it stayed so for [`CACHED_IDLE_FOR`], so a guest
//!   that makes no new view, which no other bound acts on, still gives back the imports and
//!   mappings of the views it no longer takes. A thread of its own looks at the cache every
//!   [`AGE_LOOK`] while it keeps a view ([`age`]), off every guest message's thread: each look
//!   marks the views it finds unheld and not yet marked, clears the mark of those a block holds
//!   (a take clears it too), and lets go of those marked [`CACHED_IDLE_FOR`] or longer before,
//!   on the views' let-go worker ([`AGED`]), as a released block's views go. So a view goes no
//!   sooner than [`CACHED_IDLE_FOR`] after it went unheld, which is no sooner than its last block's
//!   release, and two looks later at most, then within the pieces' time: the look hands its
//!   views over a piece at a time, each taken out of the cache only as it goes, the next once the
//!   piece before it is gone and the worker's bound has room for it, so the host's age never
//!   fills the bound a guest's release meets (`views_let_go`, "The age's pieces", which gives the
//!   worst case: 494 views of 514.5 MiB in about 0.1 to 0.2 s with the guest quiet, and longer
//!   only while the guest's own let-gos keep that bound within a piece of full). The views not yet
//!   handed over wait in the cache meanwhile, within its bound, and a block may take one again.
//!   **Measured** 2026-11-23 on the RTX 3090 host and guest above, the desktop walked (app grid,
//!   apps, window overview, window drag, browser scroll, autoscroll and video): of the 29 blocks
//!   that took a pages block's view from the cache, the longest-waiting took one its last block
//!   had released 7.95 s before, and every other one released 2.8 s before at most; the bound is
//!   that and 2.05 s more.
//!
//! So before a view is made, where the platform's room for views' mappings ([`HostVm::view_room`];
//! on Linux the views' budget's room short of its headroom, past which a view is mapped through
//! dma-bufs that a device pinning its pages cannot import) is less than the view adds, a mapping a
//! run and one at each end, cached views no block holds go first, until the mappings they hold
//! ([`HostVm::view_mappings`]: a mapping a run, fewer where the platform mapped the view another
//! way) cover what it lacks. Only views that hold a mapping a run at least go so, each with no more
//! bytes a mapping than the view being made has for the mappings it adds: the fewest bytes a
//! mapping first, then among equals those whose mapping nothing else holds, then those a host's
//! video device holds too, the oldest first among each; and none where they would not cover it,
//! as the view is then mapped another way whatever goes. So a view mapped another way (on Linux
//! through dma-bufs, a mapping per 1,024 runs, and imported as a copy where the device's imports
//! need its pages' files) goes only by its age or the bytes, and is taken again as it is, not made
//! again; and the room goes to the views with the most bytes a mapping. A video session's views,
//! which no block holds once it ends, go so for the next view made, or by their age. Each view of
//! the guest's pages is made after this; the maps of a view's pages from their files for an import
//! by its pointer or a video device's registration (`reims_vgpu_vulkan::os::map_for_pointer`)
//! make no room so, and where the budget has none they fold the views no import holds into
//! dma-bufs first, then copy (the runtime's import) or leave the picture to the CPU's copy (the
//! video device's). The let-go views' mappings are torn down where their last holds go
//! ([`Cached::let_go_now`]): on the surface
//! worker where nothing else holds them, else on the runtime's thread that frees their import or
//! the thread that drops a device's import of them, and the view waits for that room,
//! [`ROOM_WAIT_STEPS`] steps of [`ROOM_WAIT_STEP`] at most, before it is mapped; a pages block's
//! view alike. So a view a block needs is not mapped another way while an unheld one that the room
//! holds no better holds the room. **Measured** 2026-11-07 on an RTX 5080 Laptop
//! (`vm.max_map_count` 65,530), an 8 GiB x86-64 macOS 26 guest decoding 1080p H.264, 4K HEVC and
//! 1080p H.264 into views, before views were let go of for room: 31 views made and none taken from
//! the cache, which kept every one, ended sessions' among them, so the process's mappings only
//! grew, from 3,220 at the desktop to 43,949, past the headroom. **Measured** 2026-11-08 on the
//! same host and
//! guest, at 3648 x 2052, with NVDEC's pictures made to land in their pages (a diagnostic build:
//! they land in device caches, which take no view): a 4K HEVC session's views took about 19,000
//! mappings at once (6 to 7 NV12 surfaces of about 3,041 runs), and the views it left kept about
//! 19,000 more until the next view was made. With one such session running and two more run one
//! after the other beside it, room was made 11 times, a view let go of each time: its mappings
//! were never gone at once, gone in 1.1 to 5.1 ms in 8, and not within 50 ms in 3. The two
//! running sessions' live views, which no block lets go of, still passed the headroom: one NV12
//! surface of each later session was mapped through dma-bufs, and its pictures copied by the CPU
//! (200 of 1,200, and 1,500 of 9,000). Run again with the holds of each let-go view and its
//! mapping traced (the same host, guest and sessions), room was made 11 times, one NV12 view of
//! 2,891 to 3,040 runs let go of each time, before views were weighed by their mappings: in 7,
//! NVDEC's hold of the view's memory (its CUDA registration) kept the mapping until a thread of
//! the video crate let go of it, 1.3 to 8.3 ms on; in 1, nothing else held it, and it went at
//! once; in 3, the view
//! had been mapped through dma-bufs and gave back 0 to 3 mappings, and the view being made waited
//! out the 20 ms for room that could not come.
//!
//! [`HostVm::view_room`]: reims_vgpu_vulkan::core::platform::os::vm::HostVm::view_room
//! [`HostVm::view_mappings`]: reims_vgpu_vulkan::core::platform::os::vm::HostVm::view_mappings
//!
//! **The cache's debug lines** (target `reims_vgpu::graphics::surface_pages`, a diagnostic). Each
//! pages block's view is logged as taken from the cache or made anew, and as kept in the cache or
//! let go of at its block's release. Each view the cache lets go of is logged with what chose it
//! (past [`CACHED_BYTES`], room for a view being made, or the age) and the cache's load after it,
//! and each import dropped past [`KEPT_IMPORTS`]. Every line names the view's
//! runs by one hash of them ([`runs_hash`]), so a view made anew that matches a view let go of
//! before shows which bound made the guest's block over the same pages pay for its view again.
//! A pages block's view made anew is logged once more when made, with its make's steps, each
//! timed: the room made for its mappings, its mapping, with the kernel mappings it takes where
//! the platform counts them ([`HostVm::view_mappings`]), and its import, with its runs' layout.
//! A pages block that takes a view whose import was dropped is logged with that import's make,
//! timed, as a cache hit ("its view made in T us, a cache hit: imported in I us"), with its runs'
//! layout. The hash, the counts and the steps' times are computed only where the lines are on.
//!
//! The runs are the guest's: each must be whole pages of the guest's (4 KiB) and of the host's
//! from a page, lie in guest RAM, and the runs must sum to the surface's length; else the block
//! gets no view, `SURFACE_PAGES` is refused, and the kext gives the surface a copy block instead.
//! On a host of 16 KiB pages (a Mac) the runs are whole 16 KiB pages, which only a guest that takes
//! `RGFX_FEATURE_PAGES_16K` lays out: the device offers the in-place features to no other guest
//! there (`reims_vgpu_graphics::device`).
//!
//! On a Mac each run of a view takes a kernel map entry of its own, at most one a 16 KiB page of
//! the surface (2,025 for a 3840 x 2160 surface of 4 bytes a pixel), and Mach counts them against
//! no budget the platform answers ([`HostVm::view_room`] is `None`). **Measured** 2026-11-09 on
//! the M3 Max host, macOS 27.0.1: one process made 1,500,000 views of one 16 KiB page each, every
//! one its own map entry (`mach_vm_region_recurse` walked one an entry), and none was refused, so
//! no limit was reached. That is 740 views of such a surface at once, where the cache keeps 32 of
//! them at most ([`CACHED_BYTES`]). `vmmap`'s summary merges a view's entries into one
//! region: the arm64 guests' boots in job m3-max-12451 (14.6.1 to 27.0.1, 26.6.2 making 403
//! views) showed 4,500 to 15,000 untagged regions in QEMU.
//!
//! **Pages blocks** (`RGFX_FEATURE_PAGES_BUFFERS`). A `SURFACE_PAGES` marked
//! `RGFX_SURFACE_PAGES_PRIVATE` names a block of one process's own, which holds nothing but the
//! runs of pages of that process's the kext wired for it (its `PagesBlock` call): an app's memory
//! under a no-copy buffer. Its runs are checked as a surface's, and must lie in guest RAM, at its
//! `SURFACE_PAGES`; its view is made at its first `BUFFER_OVER_PAGES`, so a pages block no buffer
//! is laid over costs no mapping or import. The view is mapped as a surface's, with a buffer over
//! the whole of it that holds the runtime's import of its pages (none for a block of pages its
//! process maps read-only, "Read-only pages blocks" below). A `BUFFER_OVER_PAGES` of the context
//! the block was made for lies over a part of the view, at the guest's GPU address, which keeps the
//! app pointer's place in its page. At the block's `BLOCK_RELEASE` its view, where it maps at most
//! [`CACHED_BYTES`], goes into the cache by its runs, with its import, and a later pages
//! block over the same runs takes it at its first `BUFFER_OVER_PAGES`, with no mapping or import
//! made, as a surface's block takes a cached view: the guest makes pages blocks again over the same
//! runs, and a view made again costs its mapping and its import's make and free. **Measured**
//! 2026-12-04 on an RTX 3090 (NVIDIA 620.70.06), an x86-64 macOS 26.7.2 guest
//! scrolling Safari, with a Vulkan layer timing the driver's host-pointer imports (job
//! m3-max-87721, a boot of each form): the imports of 4 MiB or more took 3.2 ms to make and 2.9 ms
//! to free (medians), 20 such imports a boot with the views kept with their imports, and 42 with
//! their mappings alone kept, whose frees' median was 1.9 ms; every host-pointer import's free took
//! 0.65 to 0.77 ms (medians), at most 22.7 ms. A larger view goes at the release, as the cache
//! could not keep it; so does a view at its context's close, its process gone. Either goes once
//! the buffers over it have let it go. So the cache keeps pages blocks' views of at most
//! [`CACHED_BYTES`] in all, the latest [`KEPT_IMPORTS`] of those no block holds with their import,
//! each for [`CACHED_IDLE_FOR`] and two looks of the age at most after no block holds it, and the
//! age's pieces' time (above, "The cache"'s bounds): their imports keep that much of the guest's
//! RAM pinned for the GPU, and on a device that lists every live import in every submission (RADV)
//! each costs every submission while it lives. Where the platform knows a view's import as a block,
//! the cache keeps it forgotten for now ("Addresses the host gives" below). **Measured** 2026-12-04
//! on an Iris Xe (job m3-max-87539, a guest scrolling Safari, four boots of each form and one more
//! each with the views' debug lines on): with no pages block's view kept, the 41 views of 4 MiB or
//! more a boot made took 293 ms in all, 280 ms of it mapping their runs (one view of 7,261 one-page
//! runs mapped in 10.1 ms) and 12.8 ms importing; with the views kept with their imports, 19 such
//! makes took 105.6 ms and 22 views a boot were taken from the cache, and the pages' p99 frame time
//! came back from 27.25 to 21.75 ms (scroll) and from 30.0 to 22.5 ms (autoscroll), at the same
//! frame rate. Frees overlapped 11 and 10 of about 14,800 submissions in the two forms, so on the
//! Iris what keeping the views saves is their mapping, not the imports' frees.
//!
//! Two pages blocks over some of the same guest pages are two views, with two imports, which the
//! runtime's hazard tracking does not tie together, and no tie between them is built: Metal does
//! not order a write through one no-copy buffer before a read through another over the same pages
//! either, on the M3 Max not even into the next command buffer of the queue, nor on the Radeon Pro
//! 5300M before a blit's read (**measured** 2026-12-02, docs/graphics-kext/dgpu-oracle.md, Q51).
//!
//! **Read-only pages blocks** (`RGFX_SURFACE_PAGES_READ_ONLY`). A block of pages its process maps
//! read-only takes only buffers whose GPU writes are dropped ([`READ_ONLY_OPTION`]), which the
//! platform makes over a copy of their pages (docs/accuracy-ledger.md, `read-only-pages-written`;
//! a platform that knows a view's import as a block makes that copy the view's import, which
//! drops the GPU's writes, "Addresses the host gives" below): no buffer over such a block lies in
//! an import of its pages. The contents of such a buffer are the pages themselves, so an op whose
//! answer the host writes there by its own hand, the video's and a rate map's, is refused
//! (`GraphicsDecoder::host_writes_admitted`). So its view is mapped, for those copies to read, with no buffer over the whole of it and no import, and it goes into
//! the cache at the release as it is, with none. A later read-only block over the same runs takes
//! it so; a writable block or a surface's block, whose buffers lie in its import, takes only a
//! cached view that has one, and makes its own otherwise. Such an import served nothing, and on a
//! device that lists every live import in every submission (RADV) cost each submission while it
//! lived.
//! These buffers are the only no-copy buffers or heaps the device makes over pages their process
//! maps read-only: a heap, an indirect command buffer's slots and a Managed object's CPU copy over
//! such a block are refused. Each one made is counted, with its bytes, in the degradation counts'
//! line, on every host (`read-only-pages-buffers` and `read-only-pages-kib`,
//! [`READ_ONLY_PAGES_BUFFERS`]).
//! **Measured** 2026-11-16 on a host with a Radeon 780M and an RX 7900 XTX, a macOS 26.7.2 guest's
//! desktop walk: 101 to 137 of the live pages blocks were read-only blocks with a view
//! (m3-max-38623, traced), and with none of their views imported each submission during the
//! window drags listed 105 to 111 shared dma-buf files on the Radeon 780M, against 133 to 135
//! (two walks each: m3-max-38741 and 38743 against 38553 and 38555), and 106 on the RX 7900 XTX,
//! against 136 (38742 against 38554); during Launchpad's opens and closes as many as before.
//!
//! **Addresses the host gives** (`RGFX_FEATURE_IMPORT_ADDRESSES`). Where the guest took it, a
//! pages block's `SURFACE_PAGES` is answered with a GPU address for the first byte of its view
//! ([`SurfaceViews::pages_address`]), and the guest places each `BUFFER_OVER_PAGES` over the
//! block there, plus the buffer's offset in the view: buffers over the same bytes, which share
//! a block, share their address, as they share the import of its pages on metal2vulkan-runtime.
//! Here the address is the host's pick in `[2^43, 2^44)` (`pool::addresses`), holding Metal's span
//! of the view's length until the block goes. The first buffer made there is pinned there, as a
//! buffer at the guest's own pick is, and the block keeps it until it goes, so the address
//! reaches the view's pages for as long as any buffer over the block lives; a buffer made there
//! after it, over the same bytes, is made where the platform places it, and the guest's pointers
//! to it reach the same pages through the first. A block of pages its process maps read-only
//! gets no address here: each of its buffers lies over a copy of its own.
//!
//! Where the platform keeps a pin only inside a block it knows and knows a view's import as one
//! (metal2vulkan-runtime's, [`ViewImports`]), the address is the import's own: a block's view and
//! its import are made at its `SURFACE_PAGES`, before the answer, rather than at its first
//! `BUFFER_OVER_PAGES`, and every buffer over the block at the address plus its offset is pinned
//! there, a range of the import with no import of its own; no buffer is kept. The import is known
//! while a live block holds the view: at the block's release, or its context's close, where no
//! other live block holds the view, the import is forgotten for now ([`KnownSwitch`]), before the
//! release is answered, and the cache keeps the view with its import buffer, so no pin resolves in
//! the import and nothing the platform makes lies over the pages while the cache keeps it. A later
//! block over the same runs takes the cached view at the same address and knows its import again,
//! for its buffers to be pinned in; a block takes no cached view whose import the platform did not
//! know. The import is forgotten for good as the view's import buffer goes: as the cache lets the
//! view go, or drops its import past [`KEPT_IMPORTS`] (the module doc, "The cache"), or the device
//! resets. A later block over the same runs that takes a view whose import was dropped knows a new
//! import of its own, at that import's address, which the block's address answers then; the
//! address an earlier block's buffers were given reaches the pages no more once the platform frees
//! the dropped import. Each buffer pinned in the import holds the platform's block of
//! its own, so one that outlives the
//! forget stays where it is, and the platform frees the import once the last of them and the
//! command buffers that used it are gone; the import holds the view's mapping until then. The
//! block's release is refused while a buffer over it lives, and its answer waits for the command
//! buffers posted before it (`GraphicsDecoder::drain_context_after_published`), so once the kext
//! unwires its pages at the release's answer, or as its context's close is answered, none of the
//! guest's buffers lies in the import and no work of the guest's uses it. A cached import stays
//! over the guest's RAM the guest reuses until the cache lets it go: the host reads and writes
//! nothing through it, and no command buffer uses it, but its GPU address range stays the
//! import's, so a GPU address the guest kept of a buffer it destroyed still reaches those pages
//! from a shader until then, where a Mac's GPU faults. A block of pages its process maps read-only
//! is made so too, one
//! known import a view, its address the import's and its buffers pinned in it, the import asked
//! as read-only: the platform makes it a copy of the pages whose GPU writes are dropped at each
//! completion (metal2vulkan-runtime's, its `buffer` module's docs, "Read-only memory"), so a GPU
//! write through its buffers never reaches the pages, as Metal's GPU drops it. Such a view is
//! cached apart: a read-only block takes only a cached view whose import drops the GPU's writes,
//! and any other block only one whose import keeps them. The refusals above stay.
//!
//! **Unchanging pages** (`RGFX_SURFACE_PAGES_UNCHANGING`, `RGFX_FEATURE_UNCHANGING_PAGES`). A
//! read-only block the guest marks unchanging holds pages its process can never write and no one
//! else writes, a file's on a read-only volume, anonymous memory with a copy pending, or anonymous
//! memory its process's mapping alone holds (docs/graphics-kext/design.md, "Unchanging pages"): its
//! import is asked as unchanging, copy-on-write where the guest marks it so
//! (`RGFX_SURFACE_PAGES_COPY_ON_WRITE`, counted apart), and the platform reads its pages into the
//! copy once, at the import's make, with no compare at a commit (metal2vulkan-runtime's, its
//! `copied` module's docs, "Unchanging pages"); the GPU's writes are dropped as a read-only block's
//! are. Such a view is cached apart again: a block takes only a cached view whose import was asked
//! as its own would be, so a view read once serves no block whose pages may change. A read-only
//! block not marked unchanging may carry why not (`RGFX_SURFACE_PAGES_WHY_SHIFT`), a diagnostic:
//! the views count such blocks by it, and the decoder the textures made over them ([`whys`]).
//!
//! **Surfaces with no views** (`ApiPlatform::SURFACE_VIEWS`). A platform may keep no view of an
//! IOSurface's pages (metal2vulkan-runtime, whose surfaces are device images that the device
//! cache's copies sync at the guest's events): an IOSurface block's `SURFACE_PAGES`, and a deferred
//! block's pages, then make no view and import nothing, however the guest's RAM is mapped, its
//! runs checked as a view's are ([`PagesRefusal::Unviewed`], counted), and a block named by its
//! runs that gets no device cache makes none either ([`Unmade::make`]). The surface takes a copy
//! of its pages as it does where the host makes no view. A pages block, an app's no-copy memory,
//! still takes its view and its import, where the GPU must see the app's later writes.
//!
//! **Heaps over pages** (`RGFX_FEATURE_HEAP_OVER_PAGES`). A pages block, a slab of the guest's, can
//! hold a `HEAP_OVER_PAGES`, the buffers placed in it costing what a heap over host memory's do. A
//! block of one run holds it over that run where the guest's RAM is mapped for the host (the memory
//! map's), not over the view, so the platform imports it as it does guest RAM. A block of more
//! than one run, as a guest's slab of plain pages mostly is, holds it over the block's view, made as
//! a `BUFFER_OVER_PAGES`'s is, on the surface worker where it is not made yet. Either way the heap
//! lies over the block, so the block is not released while it lives (its `BLOCK_RELEASE` is
//! refused), and the heap's deallocator holds what keeps its bytes mapped, the platform's lease on
//! the guest's RAM or the view, as its entry does (`Entry::ram_kept`, which a
//! `BUFFER_MANAGED_AT_OFFSET` in it holds too): the platform runs it once it let go of its import
//! of them, which may be well after the heap went, so the view, or a test's RAM, is unmapped only
//! then.
//!
//! **One import a view.** Each pages block's view is one import of its own. On
//! metal2vulkan-runtime's platform, where the guest took `IMPORT_ADDRESSES`, it is made at the
//! block's `SURFACE_PAGES` answer ("Addresses the host gives"); else at the block's first
//! `BUFFER_OVER_PAGES` or `HEAP_OVER_PAGES` that needs it. On RADV that import is one dma-buf a
//! view, or several where its pages pass udmabuf's limits (the Vulkan crate's
//! `rt_platform/buffer.rs`, "Dma-bufs of the pages"), and each live import is one more buffer
//! object every `vkQueueSubmit` lists. **Measured** 2026-11-14 on a Radeon 780M, an
//! x86-64 macOS 26.7.2 guest running Geekbench 7.1 Metal (three walks): about 0.5 us an import a
//! submission, which metal2vulkan's own control measured again on 2026-11-22 at 0.49 to 0.50 us. At
//! Super Resolution's midpoint about 580 such imports were live (debugfs `amdgpu_gem_info`), under
//! about 1,573 no-copy objects, of the 945 buffer objects the process held (about 605 of them the
//! runtime's own memory), and `vkQueueSubmit` took about 494 us a batch.
//!
//! **By runs.** A cached block (`RGFX_SURFACE_PAGES_CACHED`) on a device that copies the guest's
//! RAM by its runs ([`GpuDevice::copies_guest_ram`]) takes no view: its `SURFACE_PAGES` checks
//! its runs and finds their pages' host addresses in the guest's RAM, in the surface's order, and
//! its device cache copies by those ([`super::surface_cache`]), so the block costs no mapping and
//! no import. What would make its view is kept with it ([`Unmade`]): the cache makes the view
//! where the platform refuses a copy, or where it makes no cache, and the block then lies over
//! the view as any other. A block whose runs leave the RAM's mapping takes its view as before.
//! Where the device caches' copies are staged ([`SurfaceViews::set_staged`]), every cached block
//! is named by its runs too, and its cache copies their pages through the host's CPU
//! (`super::surface_cache`, "Staged copies"); a surface's view, where one is made, takes no
//! import of its pages.
//!
//! [`GpuDevice::copies_guest_ram`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::copies_guest_ram
//!
//! **Device caches where the pages cannot serve** (`RGFX_FEATURE_SURFACE_CACHE_REFUSED`, which no
//! device offers now: one whose GPU shares the CPU's memory offers `SURFACE_CACHE`, and caches
//! every surface the kext caches within a budget, `super::surface_cache`, "Within a budget"). On a
//! device whose GPU shares the CPU's memory a surface's textures lie in its pages, but not every
//! surface's can: the platform takes its own copy of the pages instead (a shadow) where the GPU
//! cannot place a texture over them as the guest laid them out (rows that end inside the cache
//! line the GPU writes back by, on an Intel GPU; rows at a pitch no linear image of the GPU's
//! takes, or more pieces than a dma-buf takes, on RADV), and that copy goes back and forth at
//! every command buffer. Such a surface takes a device cache
//! instead, which is copied only at the CPU's locks and unlocks, as on a GPU of its own memory. A
//! block in place asks for it at its `SURFACE_PAGES` (`RGFX_SURFACE_PAGES_ASK_CACHE`), with its
//! surface's planes, which must lie in its bytes ([`layout_planes`]). Where the device answers
//! first that textures over the surface would lie in place over no buffer of its pages, whatever
//! it imports them as ([`GpuDevice::surface_pages_never_in_place`], the runtime's answer before
//! any import, asked of the runs' host pages a view would map: on a device that imports views as
//! dma-bufs alone, RADV, the dma-bufs' answers and the count of each plane's pieces against one
//! dma-buf's), the block is answered
//! `RGFX_STATUS_CACHE` at once, with no view made ([`SurfaceViews::cache_unmade`]), where its runs
//! pass a view's checks. Otherwise its view is made as any block's, and the device asked whether
//! textures over it lie in place ([`GpuDevice::surface_pages_in_place`]). Where they do, or where
//! the device's verdict is not known yet, the block keeps its view and its buffers lie over its
//! pages, as a block that asks nothing; where they do not, the block is answered
//! `RGFX_STATUS_CACHE` with no view, its view left in the cache of views. Either way the kext then
//! posts the block again marked cached, which takes a device cache ([`super::surface_cache`]),
//! and a view where it is not named by its runs, the one left in the cache where there is one.
//! The counts keep how each ask was answered. **Measured** 2026-11-08 on the Iris Xe host,
//! macOS 26.7.2 guest, Safari scrolling a 96,482 px page down to its end and back at 60 wheel
//! clicks a second (jobs m3-max-8402 and m3-max-8403): each 7264 KiB WebKit tile (1,815 runs)
//! asked and was answered a cache. With a view made for each ask and the cache's first fill
//! committed before the cached naming was answered, the ask took 7.66 ms and the naming 2.12 ms
//! on the kext's wait (210 tiles in 16.7 s); with the answer before any view and the fill after
//! the naming's answer ([`super::surface_cache`]), 0.11 ms and 0.23 ms (294 tiles), the fill
//! 1.43 ms on the surface worker, which 292 messages naming the blocks waited for, 1.2 ms on
//! average and 9.1 ms at the 99th percentile. The surface workers' time in a second of 20 or more
//! namings went from 223 ms to 58 ms, and the page's `requestAnimationFrame` callbacks over the 5 s
//! of the scroll down from 80 to 199.
//!
//! A block that asks is answered `RGFX_STATUS_CACHE` with no view made where the platform has no
//! room for its view's mappings ([`HostVm::view_room`]) once the cached views no block holds went
//! where they cover it ([`PagesRefusal::NoRoom`]): past that room a view is mapped another way,
//! and on a device that imports a view's pages only mapped from their files (one whose dma-buf of
//! a view rt refused, `views_need_files`: NVIDIA's driver, and Intel's ANV before metal2vulkan
//! d122da6ae3), every buffer over such a view is copied rather than imported, which costs each command
//! buffer a compare of its bytes. **Measured** 2026-11-08 on an Iris Xe (ANV), an 8 GiB
//! x86-64 macOS 26.7.2 guest at 3648 x 2038 with Safari playing two 4K HEVC clips at once, then
//! three: every view's pages were imported, so the views held all they mapped, about 66,000
//! mappings by the desktop and 273,000 to 282,000 with the clips, at the host's
//! `vm.max_map_count` of 1,048,576, and the clips presented 52 to 56 frames a second. With the
//! library's limit set to a stock host's 65,530 (a diagnostic build), the views stayed within the
//! 40,954 short of the headroom, 116 buffers of 1.7 GiB were copied, and the clips presented 29
//! to 31 frames a second two at once, and 7 to 30 three at once.
//!
//! [`GpuDevice::surface_pages_in_place`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::surface_pages_in_place
//! [`GpuDevice::surface_pages_never_in_place`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::surface_pages_never_in_place
//!
//! **Off ring 0's threads.** A view costs a kernel mapping per run, and the runtime's import of
//! them: real surfaces' runs are single 4 KiB pages, most laid right below the run before (measured
//! on an RTX 5080 Laptop host, macOS 26 guest, Safari scrolling: every run one page, 74% of them
//! downwards), so a 3840x2400 layer takes 9000 mappings, made in 16 to 478 ms and imported in 18 to
//! 21 ms. Ring 0 waits for none of it: the block's lane hands each `SURFACE_PAGES` to the surface
//! worker, `reims-vgpu.graphics-surfaces-<i>` ([`Worker`]), whose threads make each block's views
//! in the order they are handed over (its ring order), other blocks' beside them, and answer each
//! once its block's view, and device cache, are made. Until then the block is unsettled
//! ([`Unsettled`]): every later message that names it, on ring 0 or a queue's ring, waits for it
//! first, and a command buffer that uses it is not answered at a doorbell, so it sees the block as
//! it would have right after the `SURFACE_PAGES`; a pages block's `SURFACE_PAGES`, which only
//! checks its runs, is carried out
//! there too, in its order with the rest. The guest's kext names a block only after the answer, so
//! in its order nothing waits but for the worker to let go of the block once it answered; a new
//! device cache's first fill is made as what reads the cache first comes (`surface_cache`,
//! "Fill"). A pages block's view, which its first `BUFFER_OVER_PAGES` or
//! `HEAP_OVER_PAGES` makes, is made on the worker as well (`GraphicsControl::start_over_pages`):
//! neither message has an answer, so its context's later messages, its block's release and its
//! context's close wait for it instead, and none of its context's command buffers is answered at
//! a doorbell meanwhile. What lets a view go is dropped off ring 0 too, on a worker of its
//! own, the views' let-go worker (`reims-vgpu.graphics-views-let-go-<i>`, [`ViewsLetGo`]), where
//! it may be the last hold of an import or a mapping: a surface's buffer
//! (`BUFFER_OVER_SURFACE_PAGES`) at its `OBJECT_DESTROY`, and a block's views at its
//! `BLOCK_RELEASE` (its device cache on the let-go worker). A texture and a pages block's buffer
//! go at once, as the guest may pick their id or their GPU address again in its next message;
//! where one is the last hold of a view, the view's mapping still goes on the views' let-go
//! worker ([`SurfaceView`]), as does every view's, wherever its last hold goes. So a burst of
//! releases' let-gos holds none of the surface worker's threads: on them, `SURFACE_PAGES` waited
//! behind such bursts up to 98 ms (`views_let_go`).
//!
//! [`Worker`]: super::worker::Worker
//! [`Unsettled`]: super::worker::Unsettled

use std::any::Any;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut, Range};
use std::panic::Location;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::wire::{
    RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, RGFX_CMD_TEXTURE_FROM_BUFFER,
    RGFX_EVT_COMPLETE, RGFX_STATUS_INVALID_ARGUMENT, RGFX_STATUS_NOT_FOUND, RGFX_STATUS_OK,
    RGFX_STATUS_REFUSED, RGFX_SURFACE_PAGES_PLANES, RgfxBufferOverPages,
    RgfxBufferOverSurfacePages, RgfxHeapOverPages, RgfxLinearTextureFromBuffer, RgfxMsgHeader,
    RgfxPageRun, RgfxPagesAnswer, RgfxPagesBufferAddress, RgfxSurfacePages, RgfxSurfacePagesLayout,
    RgfxTextureDescriptor, RgfxTextureFromBuffer,
};
use reims_vgpu_video::core::device_memory::{DeviceMemory, HostView, MemoryIdentity, MemoryLife};
#[cfg(target_os = "linux")]
use reims_vgpu_video::core::device_memory::{DmaBufError, SurfaceDmaBuf};
use reims_vgpu_video::core::surfaces::SurfaceError;
use reims_vgpu_vulkan::core::host::{HostPtr, PhysRange};
use reims_vgpu_vulkan::core::memory::PAGE_SIZE as MAPPING_PAGE;
use reims_vgpu_vulkan::core::memory::map::MemoryMap;
use reims_vgpu_vulkan::core::memory::mapping::Mapping;
use reims_vgpu_vulkan::core::num::{ToU64 as _, ToUsize as _};
use reims_vgpu_vulkan::core::platform::device::{GpuDevice as _, NoCopyDeallocator};
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, MonoTime};
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Heap as _};
use reims_vgpu_vulkan::core::platform::values::{
    BufferDesc, HeapDesc, OptionSet, PagesAccess, PagesPlane, pages_why_as,
};
use reims_vgpu_vulkan::core::platform::{Handle, HostRange, Platform};
use reims_vgpu_vulkan::core::raise::{RaiseResult, refusals};
use reims_vgpu_vulkan::core::sync::{Mutex, MutexGuard};

use crate::platform::{KnownSwitch, ViewImports};
use crate::pool::HostAddresses;
use crate::trail;

use super::surface_cache::Now;
use super::tables::BytesKeep;
use super::views_let_go::ViewsLetGo;
use super::worker::Settle;

/// The guest's least page: every run is whole pages of it, and of the host's ([`SurfaceViews`]'
/// checks).
pub(crate) const GUEST_PAGE: u64 = 4096;

/// The page of a guest that takes `RGFX_FEATURE_PAGES_16K`: its runs are whole pages of it, as a
/// host of 16 KiB pages needs them.
pub(crate) const GUEST_PAGE_16K: u64 = 16384;

/// The most bytes of guest pages the cache's views map, past which the oldest go, whether a block
/// holds them or not: it bounds every pages view mapped, held or not, once the cache keeps it. A
/// view a block took from the cache stays in it, and counts, while the block holds it; a pages
/// block's view made anew counts from the block's release, as the cache takes it. And so it is the
/// most a pages block's view maps that the cache takes at the block's release (the module doc,
/// "The cache", "Pages blocks").
pub(crate) const CACHED_BYTES: u64 = 1 << 30;

/// How many of the cache's views no block holds keep the runtime's import of their pages, the
/// latest in its order (the module doc, "The cache"): past them an unheld view drops its import
/// and keeps its mapping, and a block that takes it imports its pages again. Each import is one of
/// the device's memory allocations, which metal2vulkan-runtime counts against the device's
/// `maxMemoryAllocationCount` with every other it holds: 4,096, Vulkan's minimum, on Mesa's Mac
/// driver, against about 4.29 billion on RADV, NVIDIA's Linux driver and ANV
/// (metal2vulkan-runtime's README). On a device that lists every live import in every submission
/// (RADV) each costs every submission while it lives (the module doc, "One import a view").
/// **Measured** 2026-12-07, a compute benchmark's OpenCL pass in an x86-64 macOS 26.7.2 guest,
/// two runs a count, keeping 96 against none (each unheld view dropping its import at once):
/// - on an RX 7900 XTX (RADV of Mesa 26.2.6), 132.3 s against 142.3 s, none making 3,279 imports
///   again a pass, 0.57 ms each at the median;
/// - on an RTX 3090 (NVIDIA 620.70.06), 151.9 s against 157.7 s, none making about 2,930 again,
///   6.1 ms each at the median against 0.4 ms for a view made anew;
/// - on an Iris Xe (ANV of Mesa 26.2.6), 269.4 s against 270.3 s, none making about 3,280 again,
///   0.15 ms each at the median against 0.04 ms for a view made anew; one workload of the pass
///   took 0.55 s longer with 96.
///
/// The Metal pass took the same with either. Kept imports cost RADV's submissions: up to 256
/// against at most 32 took 139 us and 154 us more a submission in the pass's two workloads of the
/// most submissions, and on the RTX 3090 none took longer. The workloads that took cached views
/// again kept at most 38 to 70 unheld views in the cache at once on the RX 7900 XTX, and one cycle
/// on an Iris Xe needed 82 (the module doc, "Bytes").
pub(crate) const KEPT_IMPORTS: u64 = 96;

/// How long a cached view stays with no block holding it before the cache lets it go (the module
/// doc, "The cache", Age), in the platform clock's nanoseconds: 10 s, the longest a block took a
/// view after its last block's release in the walk the module doc gives, 7.95 s, and 2.05 s more.
pub(crate) const CACHED_IDLE_FOR: u64 = 10_000_000_000;

/// How often the age's thread looks at the cache while it keeps a view ([`age`]), in the
/// platform clock's nanoseconds.
pub(crate) const AGE_LOOK: u64 = 1_000_000_000;

/// The views' let-go worker's key of the cached views the age lets go of ([`SurfaceViews::age`]):
/// no block's offset, nor [`TEARDOWN`], so they wait behind no block's jobs, and no view's
/// mapping behind them.
pub(super) const AGED: u64 = u64::MAX - 1;

/// The target of the views' debug lines (the module doc, "The cache's debug lines").
const VIEWS_TARGET: &str = "reims_vgpu::graphics::surface_pages";

/// The code of a host's view of a surface's memory for a video device that pins its pages
/// (`ViewMemory`'s `host_view`, for a CUDA registration) whose pages lie in a view mapped through
/// dma-bufs and whose map from their files the views' budget had no room for, after a fold of the
/// views no import holds (`reims_vgpu_vulkan::os::map_for_pointer`): the device's registration of
/// it is refused, and its pictures copied by the CPU. No view's room is made for it (the module
/// doc, "Room"). Counted per view asked, its KiB as [`UNFOLD_SHORT_KIB`].
#[cfg(target_os = "linux")]
pub(crate) const UNFOLD_SHORT: &str = "views-host-view-unfold-short";

/// The code whose count is the KiB of the views counted as [`UNFOLD_SHORT`].
#[cfg(target_os = "linux")]
pub(crate) const UNFOLD_SHORT_KIB: &str = "views-host-view-unfold-short-kib";

/// What let go of a view the cache kept, as the views' debug lines name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LetGo {
    /// Past [`CACHED_BYTES`], the oldest first.
    Bytes,
    /// A view being made lacked the platform's room for its mappings
    /// ([`SurfaceViews::make_room_for`]).
    Room,
    /// No block held it for [`CACHED_IDLE_FOR`] ([`SurfaceViews::age`]); its bound in the line is
    /// that in milliseconds.
    Age,
}

impl LetGo {
    /// The name the debug lines give it.
    fn name(self) -> &'static str {
        match self {
            Self::Bytes => "bytes",
            Self::Room => "room",
            Self::Age => "age",
        }
    }
}

/// Whether the views' debug lines are on: what they need is computed only then.
fn views_debug() -> bool {
    log::log_enabled!(target: VIEWS_TARGET, log::Level::Debug)
}

/// A 64-bit hash of `runs`, in order, each its address and length: the same for the same pages
/// in the same order, by which the cache finds a view of them ([`cache::Cache`]) and the views'
/// debug lines match a view made, kept, taken and let go of across the blocks over its pages. A
/// step a word (FxHash's: a rotate, an xor and a multiply), as each block that looks for a view
/// hashes its runs, thousands for a scattered surface's.
fn runs_hash(runs: &[(u64, u64)]) -> u64 {
    (runs.iter())
        .flat_map(|&(address, length)| [address, length])
        .fold(0, |hash, word| {
            (hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95)
        })
}

/// The hold of the views' lock, or a known import's switch under it, past which it is logged at
/// debug with who held it ([`ViewsLock`]).
const LONG_HOLD: Duration = Duration::from_millis(1);

/// The target of those lines: the `SURFACE_PAGES`' own, which a boot that times them logs at
/// debug.
const HOLDS: &str = "reims_vgpu::graphics::surface_pages";

/// The views' lock: the [`SurfaceViews`] under a mutex, each hold of which longer than
/// [`LONG_HOLD`] is logged at debug with who held it, where the lock was taken and on which thread,
/// at a stamp's cost, two reads of the platform's clock a hold. The surface worker's carry-outs,
/// ring 0's releases and buffers, and the age take it, and ring 0's `SURFACE_PAGES` begin took it
/// until it read what it needs with no lock held: which holds keep the others waiting, and how
/// long, is what those lines tell.
pub(crate) struct ViewsLock<P: Platform> {
    views: Mutex<SurfaceViews<P>>,
    /// The platform's clock the holds are timed on.
    now: Now,
}

impl<P: Platform> ViewsLock<P> {
    /// `views` under the lock, its holds timed on `now`.
    pub(crate) fn new(views: SurfaceViews<P>, now: Now) -> Self {
        ViewsLock {
            views: Mutex::new(views),
            now,
        }
    }

    /// The views, held until the returned hold drops, which logs a long hold with where this was
    /// called.
    #[track_caller]
    pub(crate) fn lock(&self) -> HeldViews<'_, P> {
        let by = Location::caller();
        let guard = self.views.lock();
        let at = (self.now)();
        HeldViews {
            guard,
            at,
            by,
            now: &self.now,
        }
    }

    /// The platform's clock the holds are timed on.
    pub(crate) fn clock(&self) -> Now {
        Arc::clone(&self.now)
    }
}

/// A hold of the views' lock ([`ViewsLock::lock`]): taken at `at`, where `by` called.
pub(crate) struct HeldViews<'a, P: Platform> {
    guard: MutexGuard<'a, SurfaceViews<P>>,
    at: MonoTime,
    by: &'static Location<'static>,
    now: &'a Now,
}

impl<P: Platform> Deref for HeldViews<'_, P> {
    type Target = SurfaceViews<P>;

    fn deref(&self) -> &SurfaceViews<P> {
        &self.guard
    }
}

impl<P: Platform> DerefMut for HeldViews<'_, P> {
    fn deref_mut(&mut self) -> &mut SurfaceViews<P> {
        &mut self.guard
    }
}

impl<P: Platform> Drop for HeldViews<'_, P> {
    /// The hold logged where it was long, just before the lock goes.
    fn drop(&mut self) {
        let held = (self.now)().saturating_duration_since(self.at);
        if held > LONG_HOLD {
            log::debug!(
                target: HOLDS,
                "the IOSurface views' lock was held {} us, taken at {}:{} on {}",
                held.as_micros(),
                self.by.file(),
                self.by.line(),
                std::thread::current().name().unwrap_or("a thread with no name")
            );
        }
    }
}

/// The host addresses of the guest pages of `runs` in the mapping of the guest's RAM `memory`
/// names, as runs ([`crate::device_writes::sorted`]): what the host's devices' writes of them
/// name; none where the device has no map. A page the map does not hold is left out. A
/// `SURFACE_PAGES` takes them on the surface worker, before it is carried out, from the map the
/// decoder keeps, set once at the device's make, with no lock held
/// (`GraphicsDecoder::wait_copies_into`); the views from their own, the same.
pub(crate) fn host_runs<P: Platform>(
    memory: Option<&MemoryMap<P>>,
    runs: &[RgfxPageRun],
) -> Vec<Range<u64>> {
    crate::device_writes::page_runs(&host_pages(memory, runs), GUEST_PAGE)
}

/// [`host_runs`]' pages, one host address each, run by run: each run's pages from its
/// first, a page apart, those the map holds. A run is walked only where it meets the map's
/// ranges, and the walk ends once it has walked as many pages as the map holds, so runs the
/// guest wrote wrong (one past its RAM, or the same RAM named again and again), which a
/// `SURFACE_PAGES`'s begin takes before its runs are checked, cost no more than the guest's
/// RAM.
fn host_pages<P: Platform>(memory: Option<&MemoryMap<P>>, runs: &[RgfxPageRun]) -> Vec<u64> {
    let Some(memory) = memory else {
        return Vec::new();
    };
    let ranges = memory.ranges();
    let mut left = (ranges.iter()).fold(0u64, |sum, r| {
        sum.saturating_add(r.physical_length.div_ceil(GUEST_PAGE))
    });
    let mut pages = Vec::new();
    for r in runs {
        let end = r.address.saturating_add(r.length);
        // The run's first page not walked yet: the ranges are in address order, and a page
        // two of them hold is walked once.
        let mut next = r.address;
        for range in ranges {
            let from = next.max(range.physical_address);
            let to = end.min(range.physical_end);
            if from >= to {
                continue;
            }
            let skip = (from - r.address).div_ceil(GUEST_PAGE);
            let Some(mut at) =
                (skip.checked_mul(GUEST_PAGE)).and_then(|s| r.address.checked_add(s))
            else {
                continue;
            };
            while at < to {
                if left == 0 {
                    return pages;
                }
                left -= 1;
                let host = memory.virtual_address_for_physical(at, GUEST_PAGE);
                if !host.is_null() {
                    pages.push(host.addr().to_u64());
                }
                let Some(after) = at.checked_add(GUEST_PAGE) else {
                    break;
                };
                at = after;
            }
            next = next.max(at);
        }
    }
    pages
}

/// The key of what is let go of on a worker wherever its last hold goes: on the views' let-go
/// worker a view's mapping ([`SurfaceView`]'s drop), and on the surface worker a `Managed`
/// buffer's CPU copy's buffer, which a deallocator the platform runs from its release holds
/// (`managed`'s `CopyBufferHold`). No block's offset, so those never wait behind a block's jobs,
/// nor they behind them, and on each worker they go one at a time, on one of its threads at
/// most.
pub(super) const TEARDOWN: u64 = u64::MAX;

/// One surface's view of its guest pages, which the buffers of its blocks lie over.
///
/// Its last hold may go on any thread: a block's release or the cache's eviction on the views'
/// let-go worker, a context's close on the closes' worker, or the deallocator of a buffer over
/// it, which the platform runs where the buffer's last release is, ring 0's thread among them (a
/// texture's or a pages block's buffer's `OBJECT_DESTROY`, which lets go of its object at once,
/// the module doc). So the view's mapping, whose teardown is one unmap of every run it maps, is
/// let go of on the views' let-go worker ([`TEARDOWN`]) wherever that is, never on the thread
/// that let go of the view last.
///
/// A device of the host's video reaches the view as its memory ([`Self::memory`]): one mapping
/// of the surface's pages, whose identity ends as the view goes, and whose hold keeps the
/// mapping, not the view, so a device's import of it (a CUDA registration, a dma-buf) holds the
/// pages mapped until the device has let go of it, which it does once the identity ends.
pub(crate) struct SurfaceView<P: Platform> {
    /// The view's first byte, and its bytes: its mapping's.
    base: HostPtr,
    length: u64,
    /// The mapping, which the devices' imports of the view hold too.
    held: Arc<MappingHold<P>>,
    /// The view's life, which ends as it goes ([`Self::memory`]).
    life: MemoryLife,
}

/// A view's mapping: the runs mapped in order, and the platform's hold on the guest's RAM, kept
/// until the last hold goes, then let go of on the views' let-go worker ([`TEARDOWN`]), or where
/// the last hold goes once the cache let go of the view to make room ([`Cached::let_go_now`]).
struct MappingHold<P: Platform> {
    /// Taken as it goes.
    held: Option<(Arc<Mapping<P>>, Lease)>,
    /// The bytes it maps, which the views' let-go worker counts it by while it waits there.
    length: u64,
    /// The runs of guest pages it maps, which the views' let-go worker's timing of its teardown
    /// names (`views_let_go`, "Teardowns timed").
    runs: u64,
    /// Where `held` is let go of; `None` where it goes where the hold does (the costs' runs).
    teardown: Option<Arc<ViewsLetGo>>,
    /// Whether `held` goes where the last hold does, whatever `teardown` says: a view the cache
    /// let go of to make room, whose room a view being made waits for, never on ring 0's
    /// threads, as no ring holds such a view.
    here: AtomicBool,
}

impl<P: Platform> Drop for MappingHold<P> {
    fn drop(&mut self) {
        let Some(held) = self.held.take() else {
            return;
        };
        match self.teardown.take() {
            Some(worker) if !self.here.load(Ordering::Acquire) => {
                worker.drop_from_release(TEARDOWN, 0, (self.length, self.runs), held);
            }
            _ => drop(held),
        }
    }
}

/// A view's memory as the host's video devices take it ([`SurfaceView::memory`]).
struct ViewMemory<P: Platform> {
    identity: MemoryIdentity,
    /// The mapping's first byte, a page's, and its bytes.
    base: HostPtr,
    length: usize,
    held: Arc<MappingHold<P>>,
}

impl<P: Platform> DeviceMemory for ViewMemory<P> {
    fn identity(&self) -> MemoryIdentity {
        self.identity.clone()
    }

    fn length(&self) -> usize {
        self.length
    }

    /// A dma-buf of the view's pages behind `ranges`: the guest's RAM pages the view maps, which
    /// the Vulkan platform's backing table resolves to the files behind them, made by udmabuf
    /// (`platform/vulkan/lent_memory.rs`). The view is mapped while this lives.
    #[cfg(target_os = "linux")]
    fn dma_buf_of(&self, ranges: &[(usize, usize)]) -> Result<SurfaceDmaBuf, DmaBufError> {
        let first = NonNull::new(self.base.as_ptr::<u8>())
            .ok_or_else(|| DmaBufError::Refused("a view at no address".to_owned()))?;
        crate::platform::host_dma_buf(first, self.length, ranges)
    }

    /// The whole mapping, the surface's first byte its first, held mapped by the view's mapping
    /// hold, which outlives the view while the caller keeps it. On Linux its pages are mapped from
    /// their files first, for the device that registers it, which pins a pointer's pages
    /// (`reims_vgpu_vulkan::os::map_for_pointer`): a view one dma-buf holds is mapped through it
    /// on a GPU whose imports need files. They are held so while the caller keeps the answer
    /// (`reims_vgpu_vulkan::os::hold_mappings`), from before they are mapped so: no fold of the
    /// views maps them through a dma-buf again, between the mapping and the registration, which a
    /// `VM_PFNMAP` mapping fails, or under a live registration, which is undone by its pointer.
    fn host_view(&self) -> Result<HostView, SurfaceError> {
        let first = NonNull::new(self.base.as_ptr::<u8>())
            .ok_or_else(|| SurfaceError::Unreachable("a view at no address".to_owned()))?;
        #[cfg(target_os = "linux")]
        let held = reims_vgpu_vulkan::os::hold_mappings(first, self.length.to_u64());
        // Past the views' budget the pages stay where they are, and the registration is refused
        // as it is there, counted ([`UNFOLD_SHORT`]).
        #[cfg(target_os = "linux")]
        {
            let length = self.length.to_u64();
            if !reims_vgpu_vulkan::os::map_for_pointer(first, length) {
                reims_vgpu_vulkan::answer::count_kind(UNFOLD_SHORT);
                reims_vgpu_vulkan::answer::count_kind_by(UNFOLD_SHORT_KIB, length.div_ceil(1024));
            }
        }
        #[cfg(target_os = "linux")]
        let hold: Box<dyn Send + Sync> = Box::new((Arc::clone(&self.held), held));
        #[cfg(not(target_os = "linux"))]
        let hold: Box<dyn Send + Sync> = Box::new(Arc::clone(&self.held));
        Ok(HostView {
            first,
            size: self.length,
            offset: 0,
            hold,
        })
    }
}

/// The platform's hold on the guest's RAM the views are made of.
pub(crate) type Lease = Arc<dyn Any + Send + Sync>;

impl<P: Platform> SurfaceView<P> {
    /// The view of `mapping`, of `runs` runs of guest pages, which holds `lease` until it goes,
    /// let go of on `teardown`.
    pub(crate) fn new(
        mapping: Arc<Mapping<P>>,
        runs: usize,
        lease: Lease,
        teardown: Option<Arc<ViewsLetGo>>,
    ) -> Self {
        let length = mapping.length();
        SurfaceView {
            base: mapping.virtual_address(),
            length,
            held: Arc::new(MappingHold {
                held: Some((mapping, lease)),
                length,
                runs: runs.to_u64(),
                teardown,
                here: AtomicBool::new(false),
            }),
            life: MemoryLife::new(),
        }
    }

    /// The view as the host's video devices take memory: its identity, which ends as the view
    /// goes, and its whole mapping, held while the caller keeps what it makes of it; `None` for
    /// a view of no bytes.
    pub(crate) fn memory(&self) -> Option<Arc<dyn DeviceMemory>> {
        let length = usize::try_from(self.length).ok().filter(|&n| n > 0)?;
        if self.base.is_null() {
            return None;
        }
        Some(Arc::new(ViewMemory {
            identity: self.life.identity(),
            base: self.base,
            length,
            held: Arc::clone(&self.held),
        }))
    }

    /// The view's bytes: the surface's.
    pub(crate) fn length(&self) -> u64 {
        self.length
    }

    /// The view's first byte.
    pub(crate) fn base(&self) -> HostPtr {
        self.base
    }
}

/// Why a `SURFACE_PAGES` left its block with no view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PagesRefusal {
    /// The device has no memory map: the host was given no guest RAM.
    NoMemoryMap,
    /// The host's or the guest's page is not one the runs can be mapped in.
    PageSize,
    /// No runs, or a run that is empty or not whole pages from a page.
    Unaligned,
    /// The runs' lengths do not sum to the surface's.
    Length,
    /// A run lies outside guest RAM, or the host refused the view (its views' budget).
    NotMapped,
    /// The platform made no buffer over the view.
    NoBuffer,
    /// Not a refusal: the block asked whether it needs a device cache, and the platform has no
    /// room for its view's mappings ([`HostVm::view_room`]), the cached views no block holds let
    /// go of first where they cover it, so it takes a device cache instead (the module doc,
    /// "Device caches where the pages cannot serve").
    ///
    /// [`HostVm::view_room`]: reims_vgpu_vulkan::core::platform::os::vm::HostVm::view_room
    NoRoom,
    /// The platform keeps no view of an IOSurface's pages (`ApiPlatform::SURFACE_VIEWS`, the
    /// module doc, "Surfaces with no views"): the block's runs are good, and no view is made.
    Unviewed,
}

/// What the views did, for the log ([`SurfaceViews::counts`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ViewCounts {
    /// Views made.
    pub(crate) made: u64,
    /// Blocks given a cached view.
    pub(crate) reused: u64,
    /// `SURFACE_PAGES` refused for runs that are not whole pages, or do not sum to the length.
    pub(crate) bad_runs: u64,
    /// `SURFACE_PAGES` refused for runs outside guest RAM, or a view or buffer the host did not
    /// make.
    pub(crate) not_mapped: u64,
    /// Pages blocks' views made (`RGFX_SURFACE_PAGES_PRIVATE`), each at its block's first
    /// `BUFFER_OVER_PAGES`, which `made` does not count.
    pub(crate) private: u64,
    /// Pages blocks given a cached view at their first `BUFFER_OVER_PAGES`, which `reused` does
    /// not count.
    pub(crate) private_reused: u64,
    /// Cached views no block held let go of as their mappings passed the platform's bound for
    /// them (the module doc).
    pub(crate) idle_returned: u64,
    /// Cached views let go of as the cache's views passed [`CACHED_BYTES`], the oldest first
    /// (the module doc, "The cache").
    pub(crate) past_bytes: u64,
    /// Imports dropped from cached views no block held, past the latest [`KEPT_IMPORTS`] of
    /// them that keep one (the module doc, "The cache").
    pub(crate) imports_dropped: u64,
    /// Blocks given a cached view whose import was dropped, which imported its pages again
    /// (the module doc, "The cache").
    pub(crate) imports_again: u64,
    /// Cached views let go of as no block held them for [`CACHED_IDLE_FOR`] (the module doc,
    /// "The cache", Age).
    pub(crate) aged: u64,
    /// Cached blocks named by their runs, with no view (the module doc).
    pub(crate) by_runs: u64,
    /// Blocks that asked whether they need a device cache and stay in place (the module doc,
    /// "Device caches where the pages cannot serve"), the device's verdict known, which
    /// `asked_pending` does not count.
    pub(crate) asked_in_place: u64,
    /// Such blocks kept in place while the device's verdict for their pages was pending.
    pub(crate) asked_pending: u64,
    /// Such blocks answered `RGFX_STATUS_CACHE`.
    pub(crate) asked_cache: u64,
    /// Of `asked_cache`, those answered so with no view made, the platform having no room for
    /// its mappings ([`PagesRefusal::NoRoom`]).
    pub(crate) asked_room: u64,
    /// IOSurface blocks and deferred blocks' pages given no view, the platform keeping none of a
    /// surface's pages ([`PagesRefusal::Unviewed`]).
    pub(crate) unviewed: u64,
}

/// How a block that asked whether it needs a device cache was answered, for the counts
/// ([`SurfaceViews::asked`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Asked {
    /// In place: the device's textures lie in place over its pages.
    InPlace,
    /// In place, the device's verdict for its pages pending.
    Pending,
    /// A device cache.
    Cache,
    /// A device cache, with no view made, the platform having no room for its mappings
    /// ([`PagesRefusal::NoRoom`]).
    Room,
}

/// The planes of the surface `layout` gives ([`RgfxSurfacePagesLayout`]), where it has 1 to
/// [`RGFX_SURFACE_PAGES_PLANES`] planes, each of at least one row of texels, its rows apart by
/// at least a row's texels where it has more than one, and its texels in the surface's `length`
/// bytes; `None` otherwise.
pub(crate) fn layout_planes(
    layout: &RgfxSurfacePagesLayout,
    length: u64,
) -> Option<Vec<PagesPlane>> {
    let count = usize::try_from(layout.plane_count).ok()?;
    if !(1..=RGFX_SURFACE_PAGES_PLANES as usize).contains(&count) {
        return None;
    }
    let planes: Vec<PagesPlane> = (layout.planes[..count].iter())
        .map(|p| PagesPlane {
            offset: p.offset,
            bytes_per_row: p.bytes_per_row,
            row_bytes: p.row_bytes,
            rows: p.rows,
        })
        .collect();
    let lies = |p: &PagesPlane| {
        p.rows != 0
            && p.row_bytes != 0
            && (p.rows == 1 || p.row_bytes <= p.bytes_per_row)
            && p.end().is_some_and(|end| end <= length)
    };
    planes.iter().all(lies).then_some(planes)
}

/// How a surface's or a pages block's runs lie in guest RAM, for the log: each run takes a kernel
/// mapping of its own in the view, so their count is the view's cost; the longest run tells a
/// pages block of the kext's 64 KiB chunks from one of a process's own scattered pages.
struct Layout {
    runs: usize,
    /// Runs of one host page.
    single: usize,
    /// Runs that end where the run before them starts: the guest's pages laid out downwards.
    downwards: usize,
    /// The longest run's bytes.
    longest: u64,
}

impl Layout {
    /// The layout of `runs`, each its guest address and length, in order.
    fn of(runs: impl IntoIterator<Item = (u64, u64)>, page: u64) -> Layout {
        let mut layout = Layout {
            runs: 0,
            single: 0,
            downwards: 0,
            longest: 0,
        };
        let mut before: Option<u64> = None;
        for (address, length) in runs {
            layout.runs += 1;
            layout.single += usize::from(length == page);
            layout.downwards += usize::from(address.checked_add(length) == before);
            layout.longest = layout.longest.max(length);
            before = Some(address);
        }
        layout
    }
}

impl std::fmt::Display for Layout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} runs ({} of one page, {} right below the run before, the longest {:#x} bytes)",
            self.runs, self.single, self.downwards, self.longest
        )
    }
}

/// A pages block's view, with the buffer over the whole of it that holds the runtime's import of
/// its pages, where it has one ([`Private`]'s `view`).
type PrivateView<P> = (Arc<SurfaceView<P>>, Option<<P as Platform>::Buffer>);

/// A view the cache keeps, with the buffer that holds the runtime's import of its pages, where
/// it has one: a read-only pages block's view has none where its buffers lie over copies of the
/// pages (the module doc, "Read-only pages blocks"), and a view no block holds none once its import
/// was dropped (the module doc, "The cache").
struct Cached<P: Platform> {
    /// The runs the view maps, in order.
    runs: Vec<(u64, u64)>,
    /// Their hash ([`runs_hash`]), which the cache finds the view by.
    hash: u64,
    view: Arc<SurfaceView<P>>,
    import: Option<P::Buffer>,
    /// Its import was dropped as no block held it, past the latest [`KEPT_IMPORTS`] of those
    /// that keep one (the module doc, "The cache"): a block that takes it imports its pages again.
    dropped: bool,
    /// The import is a block the platform knows ([`ViewImports`]).
    known: bool,
    /// How the known import was asked ([`ViewImports`]): read-only, its GPU writes dropped, for a
    /// read-only pages block, and unchanging, read once, for one of unchanging pages
    /// (the module doc, "Addresses the host gives", "Unchanging pages"); `Writable` for every
    /// other import.
    access: PagesAccess,
    /// What switches the known import between known and not ([`KnownSwitch`]): the cache keeps
    /// it forgotten for now while no block holds the view, and a pages block that takes the view
    /// knows it again (the module doc, "Pages blocks").
    switch: Option<KnownSwitch>,
    /// When a look of the age's found the view with no block holding it, in the platform clock's
    /// nanoseconds, where none has since it was cached or last taken, or found it held
    /// ([`SurfaceViews::age`]).
    unheld_since: Option<u64>,
}

impl<P: Platform> Cached<P> {
    /// Whether the cache alone holds the view: its own hold and its import's, whose deallocator
    /// holds the view (`buffer_over`), where it has one, and the platform's known import's,
    /// which holds it until the platform frees the import ([`known_import_over`]). Under the
    /// views' lock, which every new hold of a cached view takes, such a view stays so until the
    /// lock is let go.
    fn idle(&self) -> bool {
        let holds = 1 + usize::from(self.import.is_some()) + usize::from(self.known);
        Arc::strong_count(&self.view) <= holds
    }

    /// Lets go of the view and its import, to make room ([`SurfaceViews::make_room_for`]), with
    /// the view's mapping torn down where its last hold goes rather than on the views' let-go
    /// worker:
    /// here, where the platform frees the import at once and no device's import of the view's
    /// memory holds it; else on the runtime's thread that frees the import once the command
    /// buffers that use it completed, or on the thread that drops a device's import as the
    /// view's life ends (a CUDA registration's reaper). The view being made waits for the room
    /// on a surface worker's thread, which none of those needs.
    fn let_go_now(self) {
        let Cached { view, import, .. } = self;
        view.held.here.store(true, Ordering::Release);
        drop((import, view));
    }
}

/// How many steps a view being made waits at most for the room the cached views let go of for it
/// give back ([`SurfaceViews::make_room_for`]): 20 ms in all, four times the longest such wait
/// that gave the room back (the module doc).
const ROOM_WAIT_STEPS: u32 = 100;

/// One step of that wait.
const ROOM_WAIT_STEP: std::time::Duration = std::time::Duration::from_micros(200);

/// A pages block (the module doc): its runs, and the view its `BUFFER_OVER_PAGES` buffers lie
/// over.
pub(crate) struct Private<P: Platform> {
    /// The runs, checked, in order.
    runs: Vec<(u64, u64)>,
    /// The bytes they hold, the view's length.
    length: u64,
    /// The block's size, as its `SURFACE_PAGES` gave it.
    block_size: u64,
    /// The context the block was made for, the one that may name it.
    context: u32,
    /// The place of its `SURFACE_PAGES` among the guest's creates, where the decoder keeps records
    /// (`super::record`): an object over the block made before it lies over pages the block had
    /// before.
    since: u64,
    /// The view, made at the block's first `BUFFER_OVER_PAGES`, with a buffer over the whole of
    /// it that holds the runtime's import of its pages for the buffers over its parts; none for a
    /// block of pages its process maps read-only where its buffers lie over copies of the pages
    /// (the module doc, "Read-only pages blocks").
    view: Option<PrivateView<P>>,
    /// Where the guest's RAM mapping holds the block's pages, where they are one run: what a
    /// `HEAP_OVER_PAGES` lies over, which then makes no view (a block of more runs holds its heap
    /// over the view).
    ram: Option<(HostPtr, u64)>,
    /// How its process maps the pages: read-only (`RGFX_SURFACE_PAGES_READ_ONLY`), where only a
    /// buffer whose GPU writes are dropped lies over the block
    /// (`GraphicsDecoder::read_only_pages_admit`), and unchanging among those
    /// (`RGFX_SURFACE_PAGES_UNCHANGING`), where the platform's known import reads them once (the
    /// module doc, "Unchanging pages").
    access: PagesAccess,
    /// Why its guest found its pages not unchanging, for a read-only block that is not
    /// (`RGFX_SURFACE_PAGES_WHY_SHIFT`, [`whys`]): a diagnostic; 0 for every other block.
    why: u8,
    /// The first buffer its `BUFFER_OVER_PAGES` made at its view's address, pinned there, kept
    /// until the block goes ("Addresses the host gives"); before [`Self::address`], which it is
    /// let go of before.
    kept: Option<P::Buffer>,
    /// The GPU address the host gave its view (`IMPORT_ADDRESSES`), picked at its
    /// `SURFACE_PAGES` answer ([`SurfaceViews::pages_address`]); none for a block whose answer
    /// asked for none.
    address: Option<ViewAddress>,
    /// Whether the guest was told that address ([`SurfaceViews::told`]).
    told: bool,
    /// Its view's import is a block the platform knows, at the import buffer's address
    /// ([`ViewImports`]): every buffer over the block at the view's address is pinned there.
    known: bool,
    /// What switches that known import between known and not ([`KnownSwitch`]), forgotten for
    /// now at the block's release where no other block holds the view.
    switch: Option<KnownSwitch>,
}

/// The GPU address the host gave a pages block's view (`IMPORT_ADDRESSES`), held in the views'
/// picks ([`HostAddresses::imports`]) until the block goes; or its import's own, where the
/// platform knows the import as a block ([`ViewImports`]), which holds no pick.
pub(crate) struct ViewAddress {
    at: u64,
    /// The view's length: a buffer over the block whose address lies in it lies at the view's.
    length: u64,
    picks: Option<Arc<Mutex<HostAddresses>>>,
}

impl Drop for ViewAddress {
    fn drop(&mut self) {
        if let Some(picks) = &self.picks {
            picks.lock().free(self.at);
        }
    }
}

/// What makes the view of a block named by its runs (the module doc): its runs, checked, the
/// guest's RAM they are mapped through, and the platform's hold on it.
pub(crate) struct Unmade<P: Platform> {
    memory: Arc<MemoryMap<P>>,
    lease: Lease,
    /// Where the view's mapping is let go of ([`SurfaceView`]).
    teardown: Option<Arc<ViewsLetGo>>,
    key: Vec<(u64, u64)>,
    length: u64,
    /// Whether the view takes a buffer over the whole of it, which holds the runtime's import of
    /// its pages: none where the device caches' copies are staged ([`SurfaceViews::set_staged`]).
    import: bool,
    /// Whether the platform keeps no view of a surface's pages, so none is made
    /// ([`PagesRefusal::Unviewed`]).
    unviewed: bool,
    /// The block and the runs the trail names the view's import by ([`crate::trail`]).
    held: trail::Held,
}

impl<P: Platform> Unmade<P> {
    /// The surface's bytes.
    pub(crate) fn length(&self) -> u64 {
        self.length
    }

    /// The view, mapped now, and a Shared buffer over the whole of it on `device`, which holds
    /// the view and the runtime's import of its pages, where the view takes one; the refusal
    /// where either is not made, [`PagesRefusal::Unviewed`] on a platform that keeps no view of a
    /// surface's pages.
    pub(crate) fn make(&self, device: &P::Device) -> RaiseResult<Result<Made<P>, PagesRefusal>> {
        if self.unviewed {
            return Ok(Err(PagesRefusal::Unviewed));
        }
        let view = match map_view(
            &self.memory,
            Arc::clone(&self.lease),
            self.teardown.clone(),
            &self.key,
            self.length,
        ) {
            Ok(view) => view,
            Err(why) => return Ok(Err(why)),
        };
        if !self.import {
            return Ok(Ok((view, None)));
        }
        match import_over(device, &view, self.held)? {
            Some(import) => Ok(Ok((view, Some(import)))),
            None => Ok(Err(PagesRefusal::NoBuffer)),
        }
    }
}

impl<P: Platform> Unmade<P> {
    /// The view, mapped now, made whatever [`Self::make`] would take: for the import of the images
    /// that lie in place over a surface's pages, its device cache's (`surface_cache::shapes`, "In
    /// place"), which [`Self::import`] makes. Mapping touches no byte of the pages. The refusal
    /// where it is not made.
    pub(crate) fn map(&self) -> Result<Arc<SurfaceView<P>>, PagesRefusal> {
        map_view(
            &self.memory,
            Arc::clone(&self.lease),
            self.teardown.clone(),
            &self.key,
            self.length,
        )
    }

    /// A Shared buffer over the whole of `view`, which [`Self::map`] made, on `device`: it holds
    /// the view and the runtime's import of its pages. On rt over host memory, the driver may
    /// write bytes of the pages back as it found them while it imports them, so the caller keeps
    /// the guest's writes out meanwhile (`surface_cache::shapes`, "The hold").
    pub(crate) fn import(
        &self,
        device: &P::Device,
        view: &Arc<SurfaceView<P>>,
    ) -> RaiseResult<Result<P::Buffer, PagesRefusal>> {
        Ok(import_over(device, view, self.held)?.ok_or(PagesRefusal::NoBuffer))
    }
}

/// A block named by its runs ([`SurfaceViews::by_runs`]): its pages' host addresses in the
/// guest's RAM, in the surface's order, as runs, and what makes its view.
pub(crate) type NamedByRuns<P> = (Vec<Range<u64>>, Arc<Unmade<P>>);

/// A block named by its runs, with no view (the module doc).
struct ByRuns<P: Platform> {
    /// The pages' host addresses in the guest's RAM, in the surface's order, as runs.
    runs: Vec<Range<u64>>,
    unmade: Arc<Unmade<P>>,
    /// The size of the block's part its holders map.
    size: u64,
}

/// The bounds of the cache of views (the module doc, "The cache").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CacheBounds {
    /// The most bytes its views map, and a pages block's view at its release ([`CACHED_BYTES`]).
    bytes: u64,
    /// How many of its views no block holds keep their import, the latest ([`KEPT_IMPORTS`]).
    kept: u64,
}

impl Default for CacheBounds {
    fn default() -> Self {
        CacheBounds {
            bytes: CACHED_BYTES,
            kept: KEPT_IMPORTS,
        }
    }
}

/// The views of the surfaces whose blocks name their pages, by block offset, and the cache.
pub(crate) struct SurfaceViews<P: Platform> {
    /// The guest's RAM, through which the views are made, and the platform's hold on it; `None`
    /// makes none.
    memory: Option<(Arc<MemoryMap<P>>, Lease)>,
    /// Where each view's mapping is let go of ([`SurfaceView`]): the views' let-go worker.
    teardown: Option<Arc<ViewsLetGo>>,
    /// Each block's view, and the size of the block's part its holders map.
    by_block: HashMap<u64, (Arc<SurfaceView<P>>, u64)>,
    /// Each block named by its runs, with no view.
    by_runs: HashMap<u64, ByRuns<P>>,
    /// Each pages block's view, by block offset.
    private: HashMap<u64, Private<P>>,
    /// The layout of each block answered that it needs a device cache, by block offset, until
    /// the block's cached `SURFACE_PAGES` takes it for its cache ([`Self::take_layout`]).
    laid_out: HashMap<u64, Vec<PagesPlane>>,
    /// The views made or taken last, the latest at the back.
    cache: cache::Cache<P>,
    /// The cache's bounds: [`CACHED_BYTES`], and the [`KEPT_IMPORTS`] unheld views that keep their
    /// import, which a test may set lower (`set_cache_bounds`, in tests).
    bounds: CacheBounds,
    /// The views the walks over the cache's imports visited ([`Self::imports_past_kept`]), for
    /// the tests.
    #[cfg(test)]
    imports_walked: u64,
    counts: ViewCounts,
    /// The read-only pages blocks that are not unchanging made, by their guest's why ([`whys`]).
    read_only_whys: [whys::WhyCounts; whys::WHYS],
    /// The device's resets so far: a `SURFACE_PAGES` begun before the last makes no view
    /// ([`Settle`]). Raised under the views' lock ([`Self::reset`]), and read without it on ring 0
    /// at a `SURFACE_PAGES`' begin (`GraphicsDecoder::begin_surface_pages`), which shares it.
    resets: Arc<AtomicU64>,
    /// The addresses the host gives the pages blocks' views ([`Self::pages_address`]).
    view_addresses: Arc<Mutex<HostAddresses>>,
    /// Where the platform knows a pages block's view's import as a block, what imports it: each
    /// such block's view is made at its `SURFACE_PAGES`, and its address is its import's
    /// ([`Self::pages_address`]).
    known_imports: Option<ViewImports<P>>,
    /// The device caches' copies are staged ([`Self::set_staged`]): a surface's view takes no
    /// import of its pages.
    staged: bool,
    /// Whether the platform keeps no view of an IOSurface's pages ([`PagesRefusal::Unviewed`]).
    surfaces_unviewed: bool,
    /// The age's timer, told as a view is cached ([`Self::set_age`]).
    age: Option<Arc<age::ViewsAge>>,
    /// The platform's clock, which times a known import's switch ([`Self::switched`]).
    now: Now,
}

/// What a `SURFACE_PAGES` found under the views' lock ([`SurfaceViews::surface_pages`]).
enum Found<P: Platform> {
    /// The block's view, the cache's, or the refusal.
    Done(Result<Arc<SurfaceView<P>>, PagesRefusal>),
    /// A view to make of the runs `key` outside the lock, through `memory`, with a buffer over
    /// it that holds the runtime's import of its pages where `import`.
    Make {
        memory: Arc<MemoryMap<P>>,
        lease: Lease,
        teardown: Option<Arc<ViewsLetGo>>,
        key: Vec<(u64, u64)>,
        import: bool,
    },
    /// The cache's view whose import was dropped (the module doc, "The cache"), its pages to
    /// import again outside the lock, the import's making and its free events of the trail
    /// naming `held`, boxed: its runs make it 304 bytes, where the other variants take at most
    /// 64, and a block takes it only at a cache hit whose import was dropped.
    Import {
        view: Arc<SurfaceView<P>>,
        held: Box<trail::Held>,
    },
}

/// What a block's `BLOCK_RELEASE` takes out of the views ([`SurfaceViews::released`]): its hold
/// of its view, or its pages block, for the caller to let go of with no lock held.
pub(crate) struct Released<P: Platform> {
    _view: Option<Arc<SurfaceView<P>>>,
    _private: Option<Private<P>>,
    _by_runs: Option<ByRuns<P>>,
    /// What left the cache as the block's view went into it.
    _evicted: Vec<Cached<P>>,
    /// The imports of cached views no block holds dropped past the latest [`KEPT_IMPORTS`]
    /// ([`SurfaceViews::imports_past_kept`]).
    _imports: Vec<(P::Buffer, Option<KnownSwitch>)>,
    /// The bytes of the views it may be the last hold of: the block's view where the cache keeps
    /// none of it, a pages block's view too large to cache, and what left the cache.
    bytes: u64,
}

impl<P: Platform> Released<P> {
    /// The bytes of the views it may be the last hold of, which the views' let-go worker counts
    /// it by ([`ViewsLetGo`]).
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl<P: Platform> SurfaceViews<P> {
    /// No views, made through `memory`, each let go of on `teardown` ([`SurfaceView`]), the
    /// device's resets counted in `resets`, which ring 0 reads ([`Self::resets`]), the known
    /// imports' switches timed on `now`.
    pub(crate) fn new(
        memory: Option<(Arc<MemoryMap<P>>, Lease)>,
        teardown: Option<Arc<ViewsLetGo>>,
        resets: Arc<AtomicU64>,
        now: Now,
    ) -> Self {
        SurfaceViews {
            memory,
            teardown,
            by_block: HashMap::new(),
            by_runs: HashMap::new(),
            laid_out: HashMap::new(),
            private: HashMap::new(),
            cache: cache::Cache::default(),
            bounds: CacheBounds::default(),
            #[cfg(test)]
            imports_walked: 0,
            counts: ViewCounts::default(),
            read_only_whys: [whys::WhyCounts::default(); whys::WHYS],
            resets,
            view_addresses: Arc::new(Mutex::new(HostAddresses::imports())),
            known_imports: None,
            staged: false,
            surfaces_unviewed: false,
            age: None,
            now,
        }
    }

    /// The cache keeps views of at most `bytes` from now on, the latest `kept` of those no block
    /// holds keeping their import, in place of [`CACHED_BYTES`] and [`KEPT_IMPORTS`]: a test's,
    /// which fills the cache past them with views small enough to make.
    #[cfg(test)]
    pub(crate) fn set_cache_bounds(&mut self, bytes: u64, kept: u64) {
        self.bounds = CacheBounds { bytes, kept };
    }

    /// Tells `timer` as each view is cached from now on, so it looks at the cache while it keeps
    /// one (the module doc, "The cache", Age).
    pub(crate) fn set_age(&mut self, timer: Arc<age::ViewsAge>) {
        self.age = Some(timer);
    }

    /// The platform knows a pages block's view's import as a block, which `imports` makes
    /// ([`ViewImports`]).
    pub(crate) fn set_view_imports(&mut self, imports: ViewImports<P>) {
        self.known_imports = Some(imports);
    }

    /// The platform keeps no view of an IOSurface's pages: [`Self::surface_pages`] makes none
    /// ([`PagesRefusal::Unviewed`]).
    pub(crate) fn set_surfaces_unviewed(&mut self) {
        self.surfaces_unviewed = true;
    }

    /// Whether the platform knows a pages block's view's import as a block ([`ViewImports`]).
    pub(crate) fn imports_known(&self) -> bool {
        self.known_imports.is_some()
    }

    /// Whether the buffers over a pages block lie over copies of its pages, where its process
    /// maps them read-only (`read_only`): where the platform knows no view's import as a block
    /// (the module doc, "Read-only pages blocks").
    fn over_copies(&self, read_only: bool) -> bool {
        read_only && self.known_imports.is_none()
    }

    /// Has the views of the surfaces' blocks take no import of their pages from now on, where
    /// the device caches' copies are staged, through the host's CPU and a Shared buffer of each
    /// copy's own ([`super::surface_cache`], "Staged copies"): a surface's buffers then lie over
    /// its cache alone, and its cache copies by the pages' host bytes, so an import of them would
    /// serve nothing and might cost each of the platform's submissions while it lived. A pages
    /// block's view is made as before. Set once, at the device's make.
    pub(crate) fn set_staged(&mut self) {
        self.staged = true;
    }

    /// The GPU address of the view of the pages block at `block`, for its `SURFACE_PAGES`
    /// answer (`IMPORT_ADDRESSES`, "Addresses the host gives"): the one given it before, else
    /// where the platform knows the view's import as a block ([`ViewImports`]), the import's,
    /// where its view is made with one, else one picked now in `[2^43, 2^44)`, holding Metal's
    /// span of the view's length, until the block goes; 0 where no pages block lies there, for
    /// one of pages its process maps read-only where its buffers lie over copies of the pages
    /// ([`Self::over_copies`]), where the platform's known import is not made, and where no room
    /// is left.
    pub(crate) fn pages_address(&mut self, block: u64) -> u64 {
        let picks = Arc::clone(&self.view_addresses);
        let known_imports = self.known_imports.is_some();
        let Some(p) = self.private.get_mut(&block) else {
            return 0;
        };
        if p.access.read_only() && !known_imports {
            return 0;
        }
        if let Some(address) = &p.address {
            return address.at;
        }
        if known_imports {
            let at = match &p.view {
                Some((_, Some(import))) if p.known => import.gpu_address(),
                _ => return 0,
            };
            p.address = Some(ViewAddress {
                at,
                length: p.length,
                picks: None,
            });
            return at;
        }
        let Some(at) = picks.lock().pick(p.length) else {
            return 0;
        };
        p.address = Some(ViewAddress {
            at,
            length: p.length,
            picks: Some(picks),
        });
        at
    }

    /// The guest was told the address of the view of the pages block at `block`
    /// ([`Self::pages_address`]), by its `SURFACE_PAGES`' answer.
    pub(crate) fn told(&mut self, block: u64) {
        if let Some(p) = self.private.get_mut(&block) {
            p.told = p.address.is_some();
        }
    }

    /// Whether a buffer at `gpu_address` over the pages block at `block` lies at the address
    /// its view was given ([`Self::pages_address`]): `Some(true)` where the block keeps a buffer
    /// made there before it, over the same bytes (a join), `Some(false)` for the first, and for
    /// each where the view's import is a block the platform knows, in which each is pinned;
    /// `None` for a block given no address, or a buffer not in its view's.
    pub(crate) fn at_view_address(&self, block: u64, gpu_address: u64) -> Option<bool> {
        let p = self.private.get(&block)?;
        let address = p.address.as_ref()?;
        let end = address.at.checked_add(address.length)?;
        (address.at..end)
            .contains(&gpu_address)
            .then_some(p.kept.is_some() && !p.known)
    }

    /// The address the view of the pages block at `block` was given ([`Self::pages_address`])
    /// plus `offset`, where a buffer at the host's address (`IMPORT_ADDRESSES_LATER`) lies;
    /// `None` for a block given no address, or an offset past its view's.
    pub(crate) fn view_address_plus(&self, block: u64, offset: u64) -> Option<u64> {
        let address = self.private.get(&block)?.address.as_ref()?;
        (offset < address.length).then(|| address.at.checked_add(offset))?
    }

    /// The pages block at `block` keeps `buffer`, the first made at its view's address, until it
    /// goes; nothing where it keeps one already, or where its view's import is a block the
    /// platform knows, which its view's import buffer keeps known.
    pub(crate) fn keep_at_view_address(&mut self, block: u64, buffer: &P::Buffer) {
        if let Some(p) = self.private.get_mut(&block)
            && p.kept.is_none()
            && !p.known
        {
            p.kept = Some(buffer.clone_ref());
        }
    }

    /// Whether views can be made: a memory map, and a host page core's mappings take that a
    /// guest's runs can be whole pages of: the guest's 4 KiB ([`GUEST_PAGE`]), or 16 KiB
    /// ([`GUEST_PAGE_16K`]), which only a guest that takes `PAGES_16K` lays its runs out in
    /// ([`Self::needs_16k_pages`]); the device's [`RGFX_FEATURE_SURFACE_PAGES`] says so.
    ///
    /// [`RGFX_FEATURE_SURFACE_PAGES`]: reims_vgpu_graphics::wire::RGFX_FEATURE_SURFACE_PAGES
    pub(crate) fn available(&self, platform: &P) -> bool {
        let page = platform.vm().page_size();
        self.memory.is_some()
            && page == MAPPING_PAGE
            && (page == GUEST_PAGE || page == GUEST_PAGE_16K)
    }

    /// Whether the guest's runs must be whole 16 KiB pages for a view: a host of 16 KiB pages,
    /// whose device offers the in-place features only to a guest that takes
    /// [`RGFX_FEATURE_PAGES_16K`].
    ///
    /// [`RGFX_FEATURE_PAGES_16K`]: reims_vgpu_graphics::wire::RGFX_FEATURE_PAGES_16K
    pub(crate) fn needs_16k_pages(&self, platform: &P) -> bool {
        platform.vm().page_size() == GUEST_PAGE_16K
    }

    /// What the views did so far.
    pub(crate) fn counts(&self) -> ViewCounts {
        self.counts
    }

    /// The views held now, for the host's summary (`crate::graphics::summary::kept`): the
    /// surfaces' blocks' views, the pages blocks', and the views the cache keeps, each with the
    /// platform's import of its pages where it made one.
    pub(crate) fn live(&self) -> (u64, u64, u64) {
        let count = |n: usize| n as u64;
        (
            count(self.by_block.len()),
            count(self.private.len()),
            count(self.cache.len()),
        )
    }

    /// The read-only pages blocks that are not unchanging made so far, by their guest's why
    /// ([`whys`]).
    pub(crate) fn read_only_whys(&self) -> [whys::WhyCounts; whys::WHYS] {
        self.read_only_whys
    }

    /// The `len` bytes at `at` in the view of the pages block at `block`, where it is read-only and
    /// not unchanging ([`PagesAccess::ReadOnly`]): its why, the bytes of the 4 KiB pages the range
    /// touches and the block's page runs it touches, and the block's bytes and runs ([`whys`]).
    /// `None` for any other block, and for a range past the block's runs.
    pub(crate) fn read_only_range(
        &self,
        block: u64,
        at: u64,
        len: u64,
    ) -> Option<whys::TextureRange> {
        const PAGE: u64 = 4096;
        let p = self.private.get(&block)?;
        if p.access != PagesAccess::ReadOnly || len == 0 {
            return None;
        }
        let end = at.checked_add(len)?;
        let (mut from, mut bytes, mut runs, mut block_bytes) = (0_u64, 0_u64, 0_u64, 0_u64);
        for &(_, length) in &p.runs {
            let to = from.saturating_add(length);
            let (lo, hi) = (from.max(at), to.min(end));
            if lo < hi {
                // The run's pages lie from its start, which is a page's.
                let first = from + (lo - from) / PAGE * PAGE;
                let last = (from + (hi - from).div_ceil(PAGE) * PAGE).min(to);
                bytes += last - first;
                runs += 1;
            }
            block_bytes = to;
            from = to;
        }
        (end <= block_bytes).then_some(whys::TextureRange {
            why: p.why,
            bytes,
            runs,
            block_bytes,
            block_runs: p.runs.len().to_u64(),
        })
    }

    /// `SURFACE_PAGES`: the view of `runs` for the block `pages` names, in place of any it had:
    /// the cache's over the same runs, else one made, with a buffer over it on `device`; or, where
    /// `by_runs`, no view, the block named by its runs (the module doc), where every page lies in
    /// the guest RAM's mapping. The
    /// mapping and the import are made with `views` unlocked, so a message that asks of the
    /// views meanwhile does not wait for them; the views and the cache are changed only here,
    /// by one `SURFACE_PAGES` of a block at a time (the surface [`Worker`]), and at a release,
    /// which names another block, and a reset, which waits for it. Two blocks' at once change
    /// only their own entries, and two views made at once over the same runs are both cached.
    /// What leaves the views goes once the lock is let go, on this thread. A block that `ask`s
    /// whether it needs a device cache, whose view the platform has no room for, gets none
    /// ([`PagesRefusal::NoRoom`]); on a platform that keeps no view of a surface's pages, no
    /// block gets one, its runs checked ([`PagesRefusal::Unviewed`]). `None` where the device was
    /// reset since `settle` began it.
    ///
    /// [`Worker`]: super::worker::Worker
    #[allow(clippy::too_many_arguments)] // the block, its runs, and how its message asks
    pub(crate) fn surface_pages(
        views: &ViewsLock<P>,
        platform: &P,
        device: &P::Device,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        settle: &Settle,
        by_runs: bool,
        ask: bool,
    ) -> RaiseResult<Option<Result<(), PagesRefusal>>> {
        let (old, found) = {
            let mut v = views.lock();
            if v.resets() != settle.resets {
                return Ok(None);
            }
            let old = (
                v.by_block.remove(&pages.block_offset),
                v.private.remove(&pages.block_offset),
                v.by_runs.remove(&pages.block_offset),
            );
            if by_runs && v.name_by_runs(platform, pages, runs) {
                drop(v);
                drop(old);
                return Ok(Some(Ok(())));
            }
            if v.surfaces_unviewed {
                let why = match v.checked_runs(platform, pages, runs) {
                    Ok(_) => PagesRefusal::Unviewed,
                    Err(why) => why,
                };
                let why = v.refused(why);
                drop(v);
                drop(old);
                return Ok(Some(Err(why)));
            }
            (old, v.find(platform, pages, runs))
        };
        drop(old);
        let made = match found {
            Found::Done(view) => view,
            Found::Make {
                memory,
                lease,
                teardown,
                key,
                import,
            } => {
                let bytes = (key.iter()).map(|&(_, length)| length).sum();
                Self::make_room_for(views, platform, key.len(), bytes);
                if ask && !Self::room_for(platform, key.len()) {
                    return Ok(Some(Err(PagesRefusal::NoRoom)));
                }
                let on = (&*memory, lease, teardown);
                match make_view(platform, device, pages, runs, on, &key, import)? {
                    Ok((view, import)) => {
                        let evicted = views.lock().keep(key, &view, import);
                        drop(evicted);
                        Ok(view)
                    }
                    Err(why) => Err(why),
                }
            }
            Found::Import { view, held } => {
                let clock = platform.clock();
                let begun = views_debug().then(|| clock.now_mono());
                let import = match import_over(device, &view, *held) {
                    Ok(import) => import,
                    Err(raise) => {
                        views.lock().not_imported_again(&view);
                        return Err(raise);
                    }
                };
                if let Some(begun) = begun {
                    log::debug!(
                        target: VIEWS_TARGET,
                        "the block at {:#x}: a view of {:#x} bytes at {:#x} taken from the \
                         cache, a cache hit: {} in {} us",
                        pages.block_offset,
                        pages.length,
                        view.base().addr(),
                        match import {
                            Some(_) => "imported",
                            None => "its import not made",
                        },
                        clock.now_mono().saturating_duration_since(begun).as_micros()
                    );
                }
                let mut v = views.lock();
                match import {
                    Some(import) => {
                        let left = v.imported_again(&view, import, (false, None));
                        drop(v);
                        drop(left);
                        Ok(view)
                    }
                    None => {
                        v.not_imported_again(&view);
                        Err(PagesRefusal::NoBuffer)
                    }
                }
            }
        };
        let mut v = views.lock();
        Ok(Some(match made {
            Ok(view) => {
                v.by_block
                    .insert(pages.block_offset, (view, pages.block_size));
                Ok(())
            }
            Err(why) => Err(v.refused(why)),
        }))
    }

    /// The host addresses of the guest pages of `runs`, checked (the module doc), in the mapping
    /// of the guest's RAM the memory map names, in their order, as runs: what a view of them maps,
    /// which the device is asked of before any is made
    /// ([`GpuDevice::surface_pages_never_in_place`]). `None` where the runs fail a view's checks
    /// or leave the mapping, for the view's path to refuse them.
    ///
    /// [`GpuDevice::surface_pages_never_in_place`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::surface_pages_never_in_place
    pub(crate) fn ram_runs(
        views: &ViewsLock<P>,
        platform: &P,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
    ) -> Option<Vec<Range<u64>>> {
        let v = views.lock();
        let key = v.checked_runs(platform, pages, runs).ok()?;
        let (memory, _) = v.memory.as_ref()?;
        in_order(memory, &key)
    }

    /// An ask whether the block `pages` names needs a device cache
    /// (`RGFX_SURFACE_PAGES_ASK_CACHE`), answered that it does before any view of `runs` is made,
    /// the device's textures lying in place over no buffer of its pages
    /// ([`GpuDevice::surface_pages_never_in_place`]), so a view made for the ask would be left at
    /// once: where the runs pass a view's checks and lie in the guest RAM's mapping, any view or
    /// naming the block had goes, once the lock is let go, as at such an answer over a view, the
    /// ask is counted, and its layout `planes` kept for the block's cached `SURFACE_PAGES`
    /// ([`Self::take_layout`]): `Some(true)`. `Some(false)`, with nothing changed, where the runs
    /// fail them, for the view's path to refuse them as before; `None` where the device was reset
    /// since `settle` began it.
    ///
    /// [`GpuDevice::surface_pages_never_in_place`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::surface_pages_never_in_place
    pub(crate) fn cache_unmade(
        views: &ViewsLock<P>,
        platform: &P,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        planes: &[PagesPlane],
        settle: &Settle,
    ) -> Option<bool> {
        let old = {
            let mut v = views.lock();
            if v.resets() != settle.resets {
                return None;
            }
            let Ok(key) = v.checked_runs(platform, pages, runs) else {
                return Some(false);
            };
            let in_ram =
                (v.memory.as_ref()).is_some_and(|(memory, _)| in_order(memory, &key).is_some());
            if !in_ram {
                return Some(false);
            }
            let old = v.released(pages.block_offset);
            v.asked(Asked::Cache);
            v.laid_out(pages.block_offset, planes.to_vec());
            old
        };
        drop(old);
        Some(true)
    }

    /// `SURFACE_PAGES` of a deferred block (`RGFX_SURFACE_PAGES_DEFERRED`), which has no pages
    /// yet, and so no view: any view the block had goes, once the lock is let go, on this thread.
    /// False where the device was reset since `settle` began it.
    pub(crate) fn deferred(views: &ViewsLock<P>, block: u64, settle: &Settle) -> bool {
        let old = {
            let mut v = views.lock();
            if v.resets() != settle.resets {
                return false;
            }
            (
                v.by_block.remove(&block),
                v.private.remove(&block),
                v.by_runs.remove(&block),
            )
        };
        drop(old);
        true
    }

    /// `SURFACE_PAGES` of a pages block (`RGFX_SURFACE_PAGES_PRIVATE`, the module doc): `runs`,
    /// checked and in guest RAM, for the block `pages` names, in place of any view it had, of
    /// pages its process maps as `access` (`RGFX_SURFACE_PAGES_READ_ONLY`,
    /// `RGFX_SURFACE_PAGES_UNCHANGING`), and for a read-only block that is not unchanging, `why`
    /// not ([`whys`]), by which it is counted; its view is made at its first `BUFFER_OVER_PAGES`
    /// ([`Self::private_view`]). What the block
    /// had goes once the lock is let go, on this thread. `None` where the device was reset since
    /// `settle` began it.
    pub(crate) fn private_pages(
        views: &ViewsLock<P>,
        platform: &P,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        (access, why): (PagesAccess, u8),
        settle: &Settle,
    ) -> Option<Result<(), PagesRefusal>> {
        let mut v = views.lock();
        if v.resets() != settle.resets {
            return None;
        }
        let old = (
            v.by_block.remove(&pages.block_offset),
            v.private.remove(&pages.block_offset),
        );
        let checked = match v.checked_runs(platform, pages, runs) {
            Ok(key) if !v.in_ram(&key) => Err(PagesRefusal::NotMapped),
            checked => checked,
        };
        let made = match checked {
            Ok(runs) => {
                let ram = match (runs.as_slice(), &v.memory) {
                    (&[(address, length)], Some((memory, _))) => {
                        let host = memory.virtual_address_for_physical(address, length);
                        (!host.is_null()).then_some((host, length))
                    }
                    _ => None,
                };
                let why = match access {
                    PagesAccess::ReadOnly => why,
                    PagesAccess::Writable | PagesAccess::Unchanging { .. } => 0,
                };
                if access == PagesAccess::ReadOnly
                    && let Some(counts) = v.read_only_whys.get_mut(usize::from(why))
                {
                    counts.note(pages.length, runs.len().to_u64());
                }
                v.private.insert(
                    pages.block_offset,
                    Private {
                        runs,
                        length: pages.length,
                        block_size: pages.block_size,
                        context: pages.context,
                        since: 0,
                        told: false,
                        view: None,
                        ram,
                        access,
                        why,
                        kept: None,
                        address: None,
                        known: false,
                        switch: None,
                    },
                );
                Ok(())
            }
            Err(why) => Err(v.refused(why)),
        };
        drop(v);
        drop(old);
        Some(made)
    }

    /// Whether every byte of the runs `key` lies in the guest RAM the memory map holds, each run
    /// split across the map's ranges in their order, as [`MemoryMap::new_range_mapping`] maps it.
    fn in_ram(&self, key: &[(u64, u64)]) -> bool {
        let Some((memory, _)) = &self.memory else {
            return false;
        };
        key.iter().all(|&(address, length)| {
            let Some(end) = address.checked_add(length) else {
                return false;
            };
            let mut at = address;
            for r in memory.ranges() {
                if at >= r.physical_address && at < r.physical_end {
                    at = r.physical_end.min(end);
                    if at == end {
                        return true;
                    }
                }
            }
            false
        })
    }

    /// `why`, counted.
    fn refused(&mut self, why: PagesRefusal) -> PagesRefusal {
        if matches!(why, PagesRefusal::Unaligned | PagesRefusal::Length) {
            self.counts.bad_runs += 1;
        } else if why == PagesRefusal::Unviewed {
            self.counts.unviewed += 1;
        } else {
            self.counts.not_mapped += 1;
        }
        why
    }

    /// Names the block `pages` names by `runs` (the module doc), with no view: false, naming
    /// nothing, where the runs are refused or a page is not in the guest RAM's mapping, for the
    /// caller to make its view (whose refusal is counted there).
    fn name_by_runs(
        &mut self,
        platform: &P,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
    ) -> bool {
        let Ok(key) = self.checked_runs(platform, pages, runs) else {
            return false;
        };
        let Some((memory, lease)) = self.memory.as_ref() else {
            return false;
        };
        let Some(host) = in_order(memory, &key) else {
            return false;
        };
        let held = trail::Held::over(
            Some(pages.context),
            Some(pages.block_offset),
            key.iter().copied(),
        );
        let unmade = Unmade {
            memory: Arc::clone(memory),
            lease: Arc::clone(lease),
            teardown: self.teardown.clone(),
            key,
            length: pages.length,
            import: !self.staged,
            unviewed: self.surfaces_unviewed,
            held,
        };
        let block = ByRuns {
            runs: host,
            unmade: Arc::new(unmade),
            size: pages.block_size,
        };
        self.by_runs.insert(pages.block_offset, block);
        self.counts.by_runs += 1;
        true
    }

    /// The runs of `pages`, checked (the module doc), as (address, length) pairs.
    fn checked_runs(
        &self,
        platform: &P,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
    ) -> Result<Vec<(u64, u64)>, PagesRefusal> {
        if self.memory.is_none() {
            return Err(PagesRefusal::NoMemoryMap);
        }
        // Whole pages of the host's, of the guest's and of the length core's mappings take.
        let page = platform.vm().page_size().max(MAPPING_PAGE).max(GUEST_PAGE);
        if !page.is_power_of_two() {
            return Err(PagesRefusal::PageSize);
        }
        if runs.is_empty()
            || runs.iter().any(|r| {
                r.length == 0 || !r.address.is_multiple_of(page) || !r.length.is_multiple_of(page)
            })
        {
            return Err(PagesRefusal::Unaligned);
        }
        let total = runs
            .iter()
            .try_fold(0u64, |sum, r| sum.checked_add(r.length));
        if total != Some(pages.length) {
            return Err(PagesRefusal::Length);
        }
        Ok(runs.iter().map(|r| (r.address, r.length)).collect())
    }

    /// The cache's view of `runs`, taken to the back, the refusal of runs that cannot be one,
    /// or what the view to make takes.
    fn find(&mut self, platform: &P, pages: &RgfxSurfacePages, runs: &[RgfxPageRun]) -> Found<P> {
        let key = match self.checked_runs(platform, pages, runs) {
            Ok(key) => key,
            Err(why) => return Found::Done(Err(why)),
        };
        // A read-only pages block's view, which has no import, serves no surface's block, but
        // where the caches' copies are staged, whose surfaces' views take none; a writable view
        // whose import was dropped serves one that imports its pages again.
        let staged = self.staged;
        let hit = (self.cache).find(&key, runs_hash(&key), |c| {
            c.import.is_some() || staged || (c.dropped && c.access == PagesAccess::Writable)
        });
        if let Some(mut cached) = hit.and_then(|turn| self.cache.remove(turn)) {
            cached.unheld_since = None;
            let view = Arc::clone(&cached.view);
            let (context, block) = (Some(pages.context), Some(pages.block_offset));
            let held = trail::Held::over(context, block, key.iter().copied());
            if cached.import.is_some() {
                trail::record(trail::Kind::ImportTaken, held);
            }
            // Its import made again for this block: no other block takes it meanwhile.
            let again = cached.dropped && !staged;
            cached.dropped &= !again;
            self.cache.push(cached);
            self.counts.reused += 1;
            if again {
                return Found::Import {
                    view,
                    held: Box::new(held),
                };
            }
            return Found::Done(Ok(view));
        }
        let Some((memory, lease)) = self.memory.as_ref() else {
            return Found::Done(Err(PagesRefusal::NoMemoryMap));
        };
        Found::Make {
            memory: Arc::clone(memory),
            lease: Arc::clone(lease),
            teardown: self.teardown.clone(),
            key,
            import: !staged,
        }
    }

    /// Caches `view`, just made of the runs `key` with `import` over it where it took one, at
    /// the back ([`Self::cache_view`]), counted as made.
    fn keep(
        &mut self,
        key: Vec<(u64, u64)>,
        view: &Arc<SurfaceView<P>>,
        import: Option<P::Buffer>,
    ) -> Vec<Cached<P>> {
        self.counts.made += 1;
        let kinds = (false, PagesAccess::Writable, None);
        let evicted = self.cache_view(key, Arc::clone(view), import, kinds);
        self.cache.rise();
        evicted
    }

    /// Caches `view` of the runs `key`, with `import` over it where it has one, a block the
    /// platform knows where `known` ([`ViewImports`]), asked as `access`, switched by `switch`
    /// where it is one ([`KnownSwitch`]), at the back; what leaves the cache past
    /// [`CACHED_BYTES`], the oldest first, is returned, for the caller to let go of with no lock
    /// held. No view leaves it for room here: room is made only for a view being made
    /// ([`Self::make_room_for`]; the module doc, "Room"). The caller raises the cache's gauges
    /// once it is done with the bounds ([`cache::Cache::rise`]).
    fn cache_view(
        &mut self,
        key: Vec<(u64, u64)>,
        view: Arc<SurfaceView<P>>,
        import: Option<P::Buffer>,
        (known, access, switch): (bool, PagesAccess, Option<KnownSwitch>),
    ) -> Vec<Cached<P>> {
        let hash = runs_hash(&key);
        self.cache.push(Cached {
            runs: key,
            hash,
            view,
            import,
            dropped: false,
            known,
            access,
            switch,
            unheld_since: None,
        });
        if let Some(age) = &self.age {
            age.cached();
        }
        let mut evicted = Vec::new();
        let bounds = self.bounds;
        // The view just cached stays, whatever it maps: a pages block's view of more than the
        // bound goes at its release instead (`Self::released`).
        while self.cache.kept().bytes > bounds.bytes && self.cache.len() > 1 {
            let Some(old) = self.cache.pop_oldest(|_| true) else {
                break;
            };
            self.counts.past_bytes += 1;
            self.log_let_go(&old, (LetGo::Bytes, bounds.bytes));
            evicted.push(old);
        }
        evicted
    }

    /// Room in `platform`'s mappings for a view of `runs` runs of `bytes` bytes, made before the
    /// view is (the module doc): where the room the platform answers is less than the most the
    /// view adds, a mapping a run and one at each end, cached views no block holds that the room
    /// holds no better ([`Self::make_room`]) let go of on this thread, a surface worker's, until
    /// the mappings they hold ([`HostVm::view_mappings`]) cover what it lacks; none where they
    /// would not.
    ///
    /// [`HostVm::view_mappings`]: reims_vgpu_vulkan::core::platform::os::vm::HostVm::view_mappings
    fn make_room_for(views: &ViewsLock<P>, platform: &P, runs: usize, bytes: u64) {
        let needed = runs.to_u64().saturating_add(2);
        let vm = platform.vm();
        let Some(room) = vm.view_room().filter(|&room| room < needed) else {
            return;
        };
        let held = |view: &SurfaceView<P>| vm.view_mappings(view.base, view.length).unwrap_or(0);
        let evicted = views.lock().make_room(needed - room, (bytes, needed), held);
        if evicted.is_empty() {
            return;
        }
        for cached in evicted {
            cached.let_go_now();
        }
        // Their mappings go here, or a little later on the threads that hold them last.
        for _ in 0..ROOM_WAIT_STEPS {
            if vm.view_room().is_none_or(|room| room >= needed) {
                break;
            }
            std::thread::sleep(ROOM_WAIT_STEP);
        }
    }

    /// Whether `platform` has room for the mappings of a view of `runs` runs, a mapping a run and
    /// one at each end, as [`Self::make_room_for`] weighs them; always where it counts none.
    fn room_for(platform: &P, runs: usize) -> bool {
        let needed = runs.to_u64().saturating_add(2);
        platform.vm().view_room().is_none_or(|room| room >= needed)
    }

    /// Views no block holds, out of the cache, until the mappings each holds (`held`) add up to
    /// `short`, for a view of `made`'s bytes that adds its mappings (the module doc, "Room"): of
    /// those that hold a mapping a run at least, each with no more bytes a mapping than that
    /// view, the fewest bytes a mapping first, then among equals first those whose mapping nothing
    /// but the view holds, which goes at once, then those a host's video device holds too
    /// ([`SurfaceView::memory`]), which goes once the device lets go of it, the oldest first among
    /// each; none where they hold fewer, as the view is then mapped another way whatever goes.
    /// Counted as let go of for their mappings; for the caller to let go of with no lock held
    /// ([`Cached::let_go_now`]).
    fn make_room(
        &mut self,
        short: u64,
        made: (u64, u64),
        held: impl Fn(&SurfaceView<P>) -> u64,
    ) -> Vec<Cached<P>> {
        // A's bytes a mapping against B's, each (bytes, mappings), by their cross products.
        let per_mapping = |(a_bytes, a_maps): (u64, u64), (b_bytes, b_maps): (u64, u64)| {
            let a = u128::from(a_bytes) * u128::from(b_maps);
            a.cmp(&(u128::from(b_bytes) * u128::from(a_maps)))
        };
        let mut idle: Vec<(cache::Turn, (u64, u64), bool)> = (self.cache.iter())
            .filter(|(_, c)| c.idle())
            .filter_map(|(turn, c)| {
                let mappings = held(c.view.as_ref());
                // Mapped a mapping a run at least: a view the platform mapped another way holds
                // a mapping per many runs, and goes by the other bounds alone.
                if mappings == 0 || mappings < c.runs.len().to_u64() {
                    return None;
                }
                let weight = (c.view.length, mappings);
                let shared = Arc::strong_count(&c.view.held) > 1;
                per_mapping(weight, made)
                    .is_le()
                    .then_some((turn, weight, shared))
            })
            .collect();
        // Stable: the oldest first among equals.
        idle.sort_by(|a, b| per_mapping(a.1, b.1).then(a.2.cmp(&b.2)));
        let mut chosen = Vec::new();
        let mut freed: u64 = 0;
        for (turn, (_, mappings), _) in idle {
            if freed >= short {
                break;
            }
            freed = freed.saturating_add(mappings);
            chosen.push(turn);
        }
        if freed < short {
            return Vec::new();
        }
        let evicted: Vec<Cached<P>> = (chosen.into_iter())
            .filter_map(|turn| self.cache.remove(turn))
            .collect();
        self.counts.idle_returned += evicted.len().to_u64();
        for old in &evicted {
            self.log_let_go(old, (LetGo::Room, short));
        }
        evicted
    }

    /// The age's look at the cache at `now`, in the platform clock's nanoseconds (the module doc,
    /// "The cache", Age): each view no block holds is marked unheld from `now` where it is not
    /// marked, each a block holds has its mark cleared, and those marked [`CACHED_IDLE_FOR`] or
    /// longer before go, the oldest first, counted and logged, a piece at a time
    /// ([`Self::aged_piece`]); with the last piece, the imports of the views no block holds past
    /// the latest [`KEPT_IMPORTS`] are dropped ([`Self::imports_past_kept`]), as those views'
    /// release's last holds went since. Each piece is taken out of the cache only as it is handed
    /// to the views' let-go worker to let go of there ([`AGED`]), with no lock held, and the next
    /// only once its turn came there ([`ViewsLetGo::age_turn`]): the piece before it gone, with
    /// the teardowns it handed over, and room at the worker's bound (`views_let_go`, "The age's
    /// pieces"). So the views not yet handed over wait in the cache, within its bound, where a
    /// block may take one again, which then no longer ages. Whether the cache still keeps a view,
    /// for which the next look is due.
    pub(crate) fn age(views: &ViewsLock<P>, now: u64) -> bool {
        let mut v = views.lock();
        for cached in v.cache.marks() {
            if cached.idle() {
                cached.unheld_since.get_or_insert(now);
            } else {
                cached.unheld_since = None;
            }
        }
        let teardown = v.teardown.clone();
        let most = match &teardown {
            Some(worker) => worker.piece(),
            None => super::views_let_go::piece_of(
                super::views_let_go::MOST_WAITING,
                super::views_let_go::MOST_BYTES,
            ),
        };
        loop {
            let (piece, rest) = v.aged_piece(now, most);
            // The views no block held at their release, which have been let go of since.
            let imports = match rest {
                true => Vec::new(),
                false => v.imports_past_kept(),
            };
            let more = !v.cache.is_empty();
            drop(v);
            if !piece.is_empty() || !imports.is_empty() {
                let views_bytes = (piece.len(), piece.iter().map(|c| c.view.length()).sum());
                match &teardown {
                    Some(worker) => worker.drop_later(AGED, 0, views_bytes, (piece, imports)),
                    None => super::drop_refused(0, (piece, imports)),
                }
            }
            if !rest {
                return more;
            }
            if let Some(worker) = &teardown {
                worker.age_turn();
            }
            v = views.lock();
        }
    }

    /// The next piece of the views the age's look at `now` finds past their age, a mark of
    /// [`CACHED_IDLE_FOR`] or longer before and no block holding them, the oldest first, out of
    /// the cache, counted and logged: `most`'s views and bytes at most, one view at least, the
    /// piece of the views' let-go worker's bound (`views_let_go`, "The age's pieces"); and
    /// whether more are past it.
    fn aged_piece(&mut self, now: u64, most: (usize, u64)) -> (Vec<Cached<P>>, bool) {
        let past = |c: &Cached<P>| {
            c.idle() && (c.unheld_since).is_some_and(|at| now.saturating_sub(at) >= CACHED_IDLE_FOR)
        };
        let mut turns: Vec<cache::Turn> = Vec::new();
        let mut bytes: u64 = 0;
        let mut rest = false;
        for (turn, c) in (self.cache.iter()).filter(|(_, c)| past(c)) {
            let length = c.view.length();
            let full = turns.len() >= most.0 || bytes.saturating_add(length) > most.1;
            if !turns.is_empty() && full {
                rest = true;
                break;
            }
            bytes = bytes.saturating_add(length);
            turns.push(turn);
        }
        let mut piece = Vec::with_capacity(turns.len());
        for turn in turns {
            let Some(old) = self.cache.remove(turn) else {
                continue;
            };
            self.counts.aged += 1;
            self.log_let_go(&old, (LetGo::Age, CACHED_IDLE_FOR / 1_000_000));
            piece.push(old);
        }
        (piece, rest)
    }

    /// The cache's views, the bytes they map, and the mappings of those no block holds, a
    /// mapping a run: the load the views' debug lines give.
    fn cache_load(&self) -> (usize, u64, u64) {
        let idle = (self.cache.iter())
            .filter(|(_, c)| c.idle())
            .map(|(_, c)| c.runs.len().to_u64())
            .sum();
        (self.cache.len(), self.cache.kept().bytes, idle)
    }

    /// The debug line of `old`'s let-go from the cache, chosen by `why` against its bound (bytes,
    /// imports or mappings), with the cache's load after it.
    fn log_let_go(&self, old: &Cached<P>, (why, bound): (LetGo, u64)) {
        if !views_debug() {
            return;
        }
        let (views, bytes, idle) = self.cache_load();
        log::debug!(
            target: VIEWS_TARGET,
            "a cached view let go of ({}, {}): runs {:016x}, {} runs, {:#x} bytes; the cache then \
             holds {views} views of {bytes:#x} bytes, {idle} mappings unheld; the bound {bound}",
            why.name(),
            if old.idle() { "unheld" } else { "held by a block" },
            old.hash,
            old.runs.len(),
            old.view.length()
        );
    }

    /// The buffer over the whole of the view of the block at `block` that holds its import, one
    /// more reference to it, where the block has a view the cache of views keeps.
    pub(crate) fn import_of(&self, block: u64) -> Option<P::Buffer> {
        let (view, _) = self.by_block.get(&block)?;
        let cached = self.cache.get(self.cache.turn_of(view)?)?;
        cached.import.as_ref().map(|import| import.clone_ref())
    }

    /// A block that asked whether it needs a device cache was answered `how`, counted.
    pub(crate) fn asked(&mut self, how: Asked) {
        match how {
            Asked::InPlace => self.counts.asked_in_place += 1,
            Asked::Pending => self.counts.asked_pending += 1,
            Asked::Cache => self.counts.asked_cache += 1,
            Asked::Room => {
                self.counts.asked_cache += 1;
                self.counts.asked_room += 1;
            }
        }
    }

    /// The block at `block` was answered that it needs a device cache, its surface laid out as
    /// `planes`, which its cached `SURFACE_PAGES` takes for the cache ([`Self::take_layout`]).
    pub(crate) fn laid_out(&mut self, block: u64, planes: Vec<PagesPlane>) {
        self.laid_out.insert(block, planes);
    }

    /// The layout the block at `block` was answered a device cache with ([`Self::laid_out`]),
    /// taken; `None` for a block no such answer laid out.
    pub(crate) fn take_layout(&mut self, block: u64) -> Option<Vec<PagesPlane>> {
        self.laid_out.remove(&block)
    }

    /// The device's resets so far ([`Settle`]): Acquire, as ring 0 reads it without the lock
    /// that [`Self::reset`] raises it under.
    pub(crate) fn resets(&self) -> u64 {
        self.resets.load(Ordering::Acquire)
    }

    /// Whether the block at `m.block_offset` is named, by a view or by its runs, where its
    /// holders' part holds the `m.block_size` bytes `m` names and its pages at least `m.length`
    /// bytes.
    pub(crate) fn names(&self, m: &RgfxBufferOverSurfacePages) -> bool {
        let fits =
            |size: u64, length: u64| m.block_size <= size && m.length != 0 && m.length <= length;
        self.view_for(m).is_some()
            || (self.by_runs.get(&m.block_offset)).is_some_and(|b| fits(b.size, b.unmade.length()))
    }

    /// The runs and the view's maker of the block at `block`, where it is named by its runs.
    pub(crate) fn by_runs(&self, block: u64) -> Option<NamedByRuns<P>> {
        (self.by_runs.get(&block)).map(|b| (b.runs.clone(), Arc::clone(&b.unmade)))
    }

    /// The block at `block`, named by its runs, lies over `view` from now on: its cache made no
    /// copy by runs, or none was made.
    pub(crate) fn viewed(&mut self, block: u64, view: Arc<SurfaceView<P>>) {
        if let Some(b) = self.by_runs.remove(&block) {
            self.by_block.insert(block, (view, b.size));
        }
    }

    /// The view of the block at `m.block_offset`, where its holders' part holds the
    /// `m.block_size` bytes `m` names and the view at least `m.length` bytes.
    pub(crate) fn view_for(&self, m: &RgfxBufferOverSurfacePages) -> Option<Arc<SurfaceView<P>>> {
        self.by_block
            .get(&m.block_offset)
            .filter(|(v, size)| m.block_size <= *size && m.length != 0 && m.length <= v.length())
            .map(|(v, _)| Arc::clone(v))
    }

    /// The view of the block at `block`.
    pub(crate) fn view(&self, block: u64) -> Option<Arc<SurfaceView<P>>> {
        self.by_block.get(&block).map(|(v, _)| Arc::clone(v))
    }

    /// The view of the pages block at `block`, where it was made for `context` (any context
    /// where `None`, the decoder's own tests) and holds the `block_size` bytes a message names:
    /// the cache's view of its runs, taken to the back, with its import, else made, the view with
    /// its import on `device` (the module doc), with `views` unlocked, so a message that asks of
    /// the views meanwhile does not wait for the mapping or the import, after room is made in
    /// `platform`'s mappings for it. A block its process maps read-only takes a cached view with
    /// no import as well, and makes none, where its buffers lie over copies of its pages
    /// ([`Self::over_copies`]; the module doc, "Read-only pages blocks"); where the platform knows
    /// views' imports, its import is asked as read-only, and it takes only a cached view whose
    /// import was. `None` where the block is no such pages block, or the view or its import is not
    /// made, which is counted, or the block went while it was made.
    pub(crate) fn private_view(
        views: &ViewsLock<P>,
        platform: &P,
        device: &P::Device,
        block: u64,
        block_size: u64,
        context: Option<u32>,
    ) -> RaiseResult<Option<Arc<SurfaceView<P>>>> {
        let (runs, length, copies, imports, (access, why), owner, load) = {
            let mut v = views.lock();
            let Some(p) = (v.private.get(&block))
                .filter(|p| block_size <= p.block_size && context.is_none_or(|c| c == p.context))
            else {
                return Ok(None);
            };
            if let Some((view, _)) = &p.view {
                return Ok(Some(Arc::clone(view)));
            }
            let (runs, length) = (p.runs.clone(), p.length);
            let (access, why) = (p.access, p.why);
            let owner = p.context;
            if let Some((view, again)) = v.take_cached(block, &runs, access) {
                let imports = v.known_imports.clone();
                drop(v);
                if again {
                    let asked = (imports, access, why);
                    let at = (block, owner, runs.as_slice());
                    return Self::import_again(views, platform, device, at, view, asked);
                }
                if views_debug() {
                    log::debug!(
                        target: VIEWS_TARGET,
                        "the pages block at {block:#x} of context {owner}: its view taken from \
                         the cache: runs {:016x}, {} runs, {length:#x} bytes",
                        runs_hash(&runs),
                        runs.len()
                    );
                }
                return Ok(Some(view));
            }
            if v.memory.is_none() {
                v.refused(PagesRefusal::NoMemoryMap);
                return Ok(None);
            }
            (
                runs,
                length,
                v.over_copies(access.read_only()),
                v.known_imports.clone(),
                (access, why),
                owner,
                views_debug().then(|| v.cache_load()),
            )
        };
        if let Some((views, bytes, idle)) = load {
            log::debug!(
                target: VIEWS_TARGET,
                "the pages block at {block:#x} of context {owner}: its view is not in the cache, \
                 made anew: runs {:016x}, {} runs, {length:#x} bytes; the cache holds {views} \
                 views of {bytes:#x} bytes, {idle} mappings unheld",
                runs_hash(&runs),
                runs.len()
            );
        }
        let clock = platform.clock();
        // The make's steps are timed only where the views' lines are on: no clock is read else.
        let now = || load.is_some().then(|| clock.now_mono());
        let begun = now();
        Self::make_room_for(views, platform, runs.len(), length);
        let roomed = now();
        let mut mapped = None;
        let made = match Self::map_runs(views, &runs, length) {
            // Its buffers lie over copies of its pages, which join no import.
            Ok(view) if copies => {
                mapped = now();
                Ok((view, None, None))
            }
            Ok(view) => {
                mapped = now();
                // The platform's copies of the pages count by the guest's why, where it gave one.
                let held = trail::Held::over(Some(owner), Some(block), runs.iter().copied());
                let import = pages_why_as(why, || match &imports {
                    Some(imports) => known_import_over(imports, device, &view, access, held)
                        .map(|made| made.map(|(import, switch)| (import, Some(switch)))),
                    None => import_over(device, &view, held)
                        .map(|made| made.map(|import| (import, None))),
                })?;
                match import {
                    Some((import, switch)) => Ok((view, Some(import), switch)),
                    None => Err(PagesRefusal::NoBuffer),
                }
            }
            Err(why) => Err(why),
        };
        if let (Some(begun), Some(roomed), Some(mapped), Ok((view, import, _))) =
            (begun, roomed, mapped, &made)
        {
            let done = clock.now_mono();
            let mappings = (platform.vm().view_mappings(view.base, view.length))
                .map_or_else(|| "uncounted".to_owned(), |n| n.to_string());
            let imported = match import {
                Some(_) => "imported in",
                None => "no import, over copies, in",
            };
            log::debug!(
                target: VIEWS_TARGET,
                "the pages block at {block:#x} of context {owner}: its view made in {} us: room \
                 {} us, mapped in {} us ({mappings} mappings), {imported} {} us; {}",
                done.saturating_duration_since(begun).as_micros(),
                roomed.saturating_duration_since(begun).as_micros(),
                mapped.saturating_duration_since(roomed).as_micros(),
                done.saturating_duration_since(mapped).as_micros(),
                Layout::of(runs.iter().copied(), GUEST_PAGE)
            );
        }
        let mut v = views.lock();
        let (view, import, switch) = match made {
            Ok(made) => made,
            Err(why) => {
                v.refused(why);
                return Ok(None);
            }
        };
        // The block's entry as it was taken, else it went meanwhile (a release, its context's
        // close): the view goes with no lock held.
        let Some(p) = (v.private.get_mut(&block)).filter(|p| p.runs == runs && p.view.is_none())
        else {
            drop(v);
            drop((view, import, switch));
            return Ok(None);
        };
        let imported = import.is_some();
        p.view = Some((Arc::clone(&view), import));
        p.known = imported && imports.is_some();
        p.switch = switch;
        v.counts.private += 1;
        Ok(Some(view))
    }

    /// The cache's view of `runs`, taken to the back, with its import, as the view of the pages
    /// block at `block`, whose process maps its pages as `access`; one with no import only where
    /// the block is read-only and its buffers lie over copies of its pages ([`Self::over_copies`];
    /// the module doc, "Read-only pages blocks"); where the platform knows views' imports, one
    /// whose import was asked as the block's would be: dropping the GPU's writes only where the
    /// block is read-only, and reading its pages once only where they are unchanging (the module
    /// doc, "Unchanging pages"). A view whose import was dropped is taken too, but where the
    /// block's buffers lie over copies with no import made: `true` with it, the view taken
    /// to the back with no import, for the block to import its pages again with no lock held
    /// ([`Self::import_again`]; the module doc, "The cache"). `None` where the cache has none.
    fn take_cached(
        &mut self,
        block: u64,
        runs: &[(u64, u64)],
        access: PagesAccess,
    ) -> Option<(Arc<SurfaceView<P>>, bool)> {
        // Where the platform knows views' imports as blocks, a block takes only a view whose
        // import is one.
        let copies = self.over_copies(access.read_only());
        let known_only = self.known_imports.is_some();
        let asked = match known_only {
            true => access,
            false => PagesAccess::Writable,
        };
        let turn = self.cache.find(runs, runs_hash(runs), |c| {
            (copies || c.import.is_some() || c.dropped)
                && (c.known || c.dropped || !known_only)
                && c.access == asked
        })?;
        let mut cached = self.cache.remove(turn)?;
        if cached.dropped && !copies {
            // No other block takes it while its import is made again.
            cached.dropped = false;
            cached.unheld_since = None;
            let view = Arc::clone(&cached.view);
            self.cache.push(cached);
            return Some((view, true));
        }
        let known = cached.known && !copies;
        // Its import, forgotten for now while the cache alone held the view, known again at its
        // address for the block's buffers to be pinned in (the module doc, "Pages blocks"); a
        // view whose import the platform cannot know again stays where it was, and the block
        // makes its own.
        let switch = cached.switch.as_ref().filter(|_| known).map(Arc::clone);
        if let Some(switch) = &switch
            && !self.switched(switch, true)
        {
            self.cache.put_back(turn, cached);
            return None;
        }
        cached.unheld_since = None;
        let view = Arc::clone(&cached.view);
        let import = cached.import.as_ref().map(|import| import.clone_ref());
        self.cache.push(cached);
        // A read-only block's buffers lie over copies of its pages, never in the import.
        let imported = import.is_some() && !copies;
        let mut context = None;
        match self.private.get_mut(&block) {
            Some(p) => {
                p.view = Some((Arc::clone(&view), import));
                p.known = known;
                p.switch = switch;
                context = Some(p.context);
            }
            None => {
                if let Some(switch) = &switch {
                    self.unknow_unless_held(&view, switch);
                }
            }
        }
        self.counts.private_reused += 1;
        if imported {
            let held = trail::Held::over(context, Some(block), runs.iter().copied());
            trail::record(trail::Kind::ImportTaken, held);
        }
        Some((view, false))
    }

    /// The import of `view`, the cache's view of `runs` that the pages block at `block` of context
    /// `owner` took though its import was dropped ([`Self::take_cached`]; the module doc, "The
    /// cache"), made again as at the view's make ([`Self::private_view`]), the platform's known
    /// import asked as `access` where it knows views' imports (`imports`), its copies counted by
    /// the guest's `why`, with `views` unlocked: the view, the block's with the import and the
    /// cache's again with it, and stamped where the views' lines are on. `None` where the import
    /// is not made, which is counted, or the block went meanwhile; the cache's view is then one
    /// whose import was dropped again.
    fn import_again(
        views: &ViewsLock<P>,
        platform: &P,
        device: &P::Device,
        (block, owner, runs): (u64, u32, &[(u64, u64)]),
        view: Arc<SurfaceView<P>>,
        (imports, access, why): (Option<ViewImports<P>>, PagesAccess, u8),
    ) -> RaiseResult<Option<Arc<SurfaceView<P>>>> {
        let clock = platform.clock();
        let begun = views_debug().then(|| clock.now_mono());
        let held = trail::Held::over(Some(owner), Some(block), runs.iter().copied());
        let made = pages_why_as(why, || match &imports {
            Some(imports) => known_import_over(imports, device, &view, access, held)
                .map(|made| made.map(|(import, switch)| (import, Some(switch)))),
            None => import_over(device, &view, held).map(|made| made.map(|import| (import, None))),
        });
        let imported = begun.map(|begun| clock.now_mono().saturating_duration_since(begun));
        let stamp = |what: &str| {
            if let (Some(begun), Some(imported)) = (begun, imported) {
                log::debug!(
                    target: VIEWS_TARGET,
                    "the pages block at {block:#x} of context {owner}: its view made in {} us, \
                     a cache hit: {what} in {} us; {}",
                    clock.now_mono().saturating_duration_since(begun).as_micros(),
                    imported.as_micros(),
                    Layout::of(runs.iter().copied(), GUEST_PAGE)
                );
            }
        };
        let mut v = views.lock();
        let (import, switch) = match made {
            Ok(Some(made)) => made,
            Ok(None) => {
                v.not_imported_again(&view);
                v.refused(PagesRefusal::NoBuffer);
                drop(v);
                stamp("its import not made");
                return Ok(None);
            }
            Err(raise) => {
                v.not_imported_again(&view);
                return Err(raise);
            }
        };
        // The block's entry as it was taken, else it went meanwhile (a release, its context's
        // close): the import goes with no lock held.
        let Some(p) =
            (v.private.get_mut(&block)).filter(|p| p.runs.as_slice() == runs && p.view.is_none())
        else {
            v.not_imported_again(&view);
            drop(v);
            drop((import, switch));
            stamp("imported, the block gone,");
            return Ok(None);
        };
        let known = imports.is_some();
        p.view = Some((Arc::clone(&view), Some(import.clone_ref())));
        p.known = known;
        p.switch = switch.clone();
        v.counts.private_reused += 1;
        let left = v.imported_again(&view, import, (known, switch));
        drop(v);
        drop(left);
        stamp("imported");
        Ok(Some(view))
    }

    /// `import`, made again over `view`, the cache's, whose import was dropped (the module doc,
    /// "The cache"), a block the platform knows where `known`, switched by `switch`: the view's
    /// again where the cache keeps it, counted, and the cache's gauges raised; else handed back,
    /// for the caller to let go of with no lock held.
    fn imported_again(
        &mut self,
        view: &Arc<SurfaceView<P>>,
        import: P::Buffer,
        kinds: (bool, Option<KnownSwitch>),
    ) -> Option<(P::Buffer, Option<KnownSwitch>)> {
        self.counts.imports_again += 1;
        let Some(turn) = self.cache.turn_of(view) else {
            return Some((import, kinds.1));
        };
        let left = self.cache.set_import(turn, import, kinds);
        self.cache.rise();
        left
    }

    /// `view`, the cache's, whose import a block that took it made again
    /// ([`Self::imported_again`]), marked again as one whose import was dropped, where the cache
    /// still keeps it: the import was not made, or the block went.
    fn not_imported_again(&mut self, view: &Arc<SurfaceView<P>>) {
        if let Some(turn) = self.cache.turn_of(view) {
            self.cache.mark_dropped(turn);
        }
    }

    /// The imports of the cache's views no block holds, but the latest [`KEPT_IMPORTS`] of
    /// those that hold one (the bound a test may set lower), taken out, each view kept with its
    /// mapping as one whose import was dropped (the module doc, "The cache"), counted and
    /// logged: for the caller to let go of, with what switched those the platform knew, with no
    /// lock held. It runs under the views' lock at every block's release and every look of the
    /// age's, so it visits no view where the cache holds no more imports in all than the bound,
    /// and else only the views that hold one ([`cache::Cache::imported`]), never those that keep
    /// their mapping alone.
    fn imports_past_kept(&mut self) -> Vec<(P::Buffer, Option<KnownSwitch>)> {
        if self.cache.kept().imports <= self.bounds.kept {
            return Vec::new();
        }
        #[cfg(test)]
        {
            self.imports_walked += self.cache.imported_len().to_u64();
        }
        let kept = self.bounds.kept.to_usize();
        let past: Vec<cache::Turn> = (self.cache.imported())
            .filter(|(_, c)| c.idle())
            .skip(kept)
            .map(|(turn, _)| turn)
            .collect();
        let mut dropped = Vec::with_capacity(past.len());
        for turn in past {
            let Some(import) = self.cache.drop_import(turn) else {
                continue;
            };
            self.counts.imports_dropped += 1;
            if views_debug()
                && let Some(c) = self.cache.get(turn)
            {
                log::debug!(
                    target: VIEWS_TARGET,
                    "an unheld cached view's import dropped, its mapping kept: runs {:016x}, {} \
                     runs, {:#x} bytes; {kept} kept",
                    c.hash,
                    c.runs.len(),
                    c.view.length()
                );
            }
            dropped.push(import);
        }
        dropped
    }

    /// A view of `runs`, `length` bytes, through the views' memory map, mapped with `views`
    /// unlocked.
    fn map_runs(
        views: &ViewsLock<P>,
        runs: &[(u64, u64)],
        length: u64,
    ) -> Result<Arc<SurfaceView<P>>, PagesRefusal> {
        let (memory, lease, teardown) = {
            let v = views.lock();
            let Some((memory, lease)) = v.memory.as_ref() else {
                return Err(PagesRefusal::NoMemoryMap);
            };
            (Arc::clone(memory), Arc::clone(lease), v.teardown.clone())
        };
        map_view(&memory, lease, teardown, runs, length)
    }

    /// How many addresses the pages blocks' views hold ([`Self::pages_address`]; for the tests).
    #[cfg(test)]
    pub(crate) fn view_addresses_held(&self) -> usize {
        self.view_addresses.lock().held()
    }

    /// Where the guest's RAM mapping holds the pages of the pages block at `block`, where they are
    /// one run and the block was made for `context` (any where `None`) and holds the `block_size`
    /// bytes a message names: its first byte and length.
    pub(crate) fn private_ram(
        &self,
        block: u64,
        block_size: u64,
        context: Option<u32>,
    ) -> Option<(HostPtr, u64)> {
        self.private
            .get(&block)
            .filter(|p| block_size <= p.block_size && context.is_none_or(|c| c == p.context))
            .and_then(|p| p.ram)
    }

    /// The platform's hold on the guest's RAM the views are made of, which keeps its mapping
    /// mapped while it lives: what an import of a run of it holds ([`Self::private_ram`]).
    pub(crate) fn lease(&self) -> Option<Lease> {
        self.memory.as_ref().map(|(_, lease)| Arc::clone(lease))
    }

    /// Whether the block at `block` is a pages block whose view is not made yet: its first
    /// `BUFFER_OVER_PAGES` makes it ([`Self::private_view`]).
    pub(crate) fn private_unmade(&self, block: u64) -> bool {
        self.private.get(&block).is_some_and(|p| p.view.is_none())
    }

    /// Whether the block at `block` is a pages block of pages its process maps read-only
    /// (`RGFX_SURFACE_PAGES_READ_ONLY`).
    pub(crate) fn private_read_only(&self, block: u64) -> bool {
        self.private
            .get(&block)
            .is_some_and(|p| p.access.read_only())
    }

    /// The host addresses of the guest pages of `runs` in the mapping of the guest's RAM the
    /// memory map names, as runs ([`crate::device_writes::sorted`]): what the host's devices'
    /// writes of them name. A page the map does not hold is left out.
    pub(crate) fn host_runs(&self, runs: &[RgfxPageRun]) -> Vec<Range<u64>> {
        host_runs(self.memory.as_ref().map(|(memory, _)| &**memory), runs)
    }

    /// [`Self::host_runs`]'s pages ([`host_pages`]; for the tests).
    #[cfg(test)]
    fn host_pages(&self, runs: &[RgfxPageRun]) -> Vec<u64> {
        host_pages(self.memory.as_ref().map(|(memory, _)| &**memory), runs)
    }

    /// A view of the guest RAM runs `runs`, `(address, length)` in order, that hold a surface of
    /// `length` bytes from the first run's first byte: a surface the guest's kext lent with a
    /// `VT_MESSAGE`, which a VideoToolbox decoder of the host's writes its picture into
    /// ([`super::super::vt`]). Each run starts on a page, and every run but the last is whole
    /// pages; the last is mapped to its page's end, a page the surface's allocation holds whole.
    /// The view is made apart from the blocks' views and their cache, with no buffer over it, and
    /// its mapping is let go of on the views' let-go worker as theirs is.
    pub(crate) fn lent_view(
        views: &ViewsLock<P>,
        platform: &P,
        runs: &[(u64, u64)],
        length: u64,
    ) -> Result<Arc<SurfaceView<P>>, PagesRefusal> {
        let (memory, lease, teardown) = {
            let v = views.lock();
            let Some((memory, lease)) = v.memory.as_ref() else {
                return Err(PagesRefusal::NoMemoryMap);
            };
            (Arc::clone(memory), Arc::clone(lease), v.teardown.clone())
        };
        let page = platform.vm().page_size().max(MAPPING_PAGE).max(GUEST_PAGE);
        if !page.is_power_of_two() {
            return Err(PagesRefusal::PageSize);
        }
        let Some((last, whole)) = runs.split_last() else {
            return Err(PagesRefusal::Unaligned);
        };
        if runs
            .iter()
            .any(|&(address, n)| n == 0 || !address.is_multiple_of(page))
            || whole.iter().any(|&(_, n)| !n.is_multiple_of(page))
        {
            return Err(PagesRefusal::Unaligned);
        }
        let held = runs
            .iter()
            .try_fold(0u64, |sum, &(_, n)| sum.checked_add(n));
        if held.is_none_or(|held| held < length) {
            return Err(PagesRefusal::Length);
        }
        let mut key = runs.to_vec();
        let end = last
            .1
            .checked_next_multiple_of(page)
            .ok_or(PagesRefusal::Length)?;
        if let Some(run) = key.last_mut() {
            run.1 = end;
        }
        let mapped = key
            .iter()
            .try_fold(0u64, |sum, &(_, n)| sum.checked_add(n))
            .ok_or(PagesRefusal::Length)?;
        map_view(&memory, lease, teardown, &key, mapped)
    }

    /// Each guest page of `runs`, in their order, as its host address in the guest's RAM mapping
    /// and its bytes (a run's last may be short): what a cache the host's CPU copies reads and
    /// writes ([`super::surface_cache`]'s copied pages). `None` where the host has no mapping of
    /// the guest's RAM, or a page of them lies outside it.
    pub(crate) fn host_pages_in_order(&self, runs: &[RgfxPageRun]) -> Option<Vec<(HostPtr, u64)>> {
        let (memory, _) = self.memory.as_ref()?;
        let mut pages = Vec::new();
        for r in runs {
            let end = r.address.checked_add(r.length)?;
            let mut at = r.address;
            while at < end {
                let bytes = (GUEST_PAGE - at % GUEST_PAGE).min(end - at);
                let host = memory.virtual_address_for_physical(at, bytes);
                if host.is_null() {
                    return None;
                }
                pages.push((host, bytes));
                at += bytes;
            }
        }
        Some(pages)
    }

    /// The host's mapping of the first `length` bytes `runs` hold, in order, as
    /// [`Self::host_pages_in_order`] maps every byte of them: each run walked only as far as
    /// those bytes reach, so a run past them costs nothing. `None` where the host has no mapping
    /// of the guest's RAM, a byte of those lies outside it, the runs hold fewer, or `length` is
    /// more than the guest RAM the memory map holds, which only runs that name the same RAM again
    /// and again can hold.
    pub(crate) fn host_pages_through(
        &self,
        runs: &[RgfxPageRun],
        length: u64,
    ) -> Option<Vec<(HostPtr, u64)>> {
        let (memory, _) = self.memory.as_ref()?;
        let ram =
            (memory.ranges().iter()).fold(0u64, |sum, r| sum.saturating_add(r.physical_length));
        if length > ram {
            return None;
        }
        let mut pages = Vec::new();
        let mut left = length;
        for r in runs {
            if left == 0 {
                break;
            }
            let end = r.address.checked_add(r.length)?;
            let mut at = r.address;
            while at < end && left > 0 {
                let bytes = (GUEST_PAGE - at % GUEST_PAGE).min(end - at).min(left);
                let host = memory.virtual_address_for_physical(at, bytes);
                if host.is_null() {
                    return None;
                }
                pages.push((host, bytes));
                at += bytes;
                left -= bytes;
            }
        }
        (left == 0).then_some(pages)
    }

    /// The block at `offset` went (its `BLOCK_RELEASE`): its view goes once the buffers over it
    /// and the cache have let it go, a pages block's view of at most [`CACHED_BYTES`] into the
    /// cache where it is not there already (the module doc), its bounds kept as at a view's
    /// making ([`Self::cache_view`]); what the block held of its view, and what left the cache,
    /// is returned, for the caller to let go of with no lock held.
    pub(crate) fn released(&mut self, offset: u64) -> Option<Released<P>> {
        let view = self.by_block.remove(&offset).map(|(view, _)| view);
        let mut private = self.private.remove(&offset);
        let by_runs = self.by_runs.remove(&offset);
        self.laid_out.remove(&offset);
        let mut evicted = Vec::new();
        // The views the release may be the last hold of, for the views' let-go worker's bound.
        let mut bytes = (view.as_ref())
            .filter(|&v| !self.cache.holds(v))
            .map_or(0, |v| v.length());
        if let Some(p) = private.as_mut()
            && let Some((made, import)) = p.view.take()
        {
            let cached = self.cache.holds(&made);
            let large = !cached && made.length() > self.bounds.bytes;
            // Its import forgotten for now, before the release is answered, where no other live
            // block holds the view: no pin resolves in it while it is kept (the module doc,
            // "Pages blocks").
            if p.known
                && let Some(switch) = &p.switch
            {
                self.unknow_unless_held(&made, switch);
            }
            if views_debug() {
                log::debug!(
                    target: VIEWS_TARGET,
                    "the pages block at {offset:#x} released: its view {}: runs {:016x}, {} runs, \
                     {:#x} bytes",
                    match large {
                        true => "let go of (too large to cache)",
                        false => "kept in the cache",
                    },
                    runs_hash(&p.runs),
                    p.runs.len(),
                    made.length()
                );
            }
            if large {
                bytes = bytes.saturating_add(made.length());
            }
            if cached || large {
                p.view = Some((made, import));
            } else {
                let access = match p.known {
                    true => p.access,
                    false => PagesAccess::Writable,
                };
                let kinds = (p.known, access, p.switch.clone());
                evicted = self.cache_view(p.runs.clone(), made, import, kinds);
            }
        }
        let bytes = (evicted.iter()).fold(bytes, |b, c| b.saturating_add(c.view.length()));
        let imports = self.imports_past_kept();
        self.cache.rise();
        let any = view.is_some() || private.is_some() || by_runs.is_some() || !imports.is_empty();
        any.then_some(Released {
            _view: view,
            _private: private,
            _by_runs: by_runs,
            _evicted: evicted,
            _imports: imports,
            bytes,
        })
    }

    /// Context `context` closed: the views of its pages blocks, which the kext frees with no
    /// `BLOCK_RELEASE` once the close is answered, taken out for the caller to let go of with no
    /// lock held. Each goes once the buffers over it have let it go.
    pub(crate) fn context_closed(&mut self, context: u32) -> Vec<Private<P>> {
        let blocks: Vec<u64> = (self.private.iter())
            .filter(|(_, p)| p.context == context)
            .map(|(&at, _)| at)
            .collect();
        let gone: Vec<Private<P>> = (blocks.iter())
            .filter_map(|at| self.private.remove(at))
            .collect();
        // A view one of them took from the cache stays there: its import forgotten for now, as at
        // a release.
        for p in &gone {
            if p.known
                && let (Some((view, _)), Some(switch)) = (&p.view, &p.switch)
            {
                self.unknow_unless_held(view, switch);
            }
        }
        gone
    }

    /// Forgets for now the known import that `switch` switches ([`KnownSwitch`]), the view's,
    /// where no live pages block that knows it holds `view`: the cache keeps it so until a block
    /// takes the view (the module doc, "Pages blocks").
    #[track_caller]
    fn unknow_unless_held(&self, view: &Arc<SurfaceView<P>>, switch: &KnownSwitch) {
        let held = (self.private.values())
            .any(|p| p.known && (p.view.as_ref()).is_some_and(|(held, _)| Arc::ptr_eq(held, view)));
        if !held {
            self.switched(switch, false);
        }
    }

    /// `switch` to `know` ([`KnownSwitch`]), under the views' lock: whether the import is known.
    /// A switch longer than [`LONG_HOLD`] is logged at debug with where it was asked and on which
    /// thread, at a stamp's cost, as the lock's long holds are ([`ViewsLock`]).
    #[track_caller]
    fn switched(&self, switch: &KnownSwitch, know: bool) -> bool {
        let by = Location::caller();
        let at = (self.now)();
        let known = switch(know);
        let took = (self.now)().saturating_duration_since(at);
        if took > LONG_HOLD {
            log::debug!(
                target: HOLDS,
                "a known import's switch to {} took {} us under the IOSurface views' lock, asked \
                 at {}:{} on {}",
                if know { "known" } else { "forgotten" },
                took.as_micros(),
                by.file(),
                by.line(),
                std::thread::current().name().unwrap_or("a thread with no name")
            );
        }
        known
    }

    /// The device's reset: every block's view and every cached one go, each buffer over them
    /// let go of in a refusal scope, as no block names its pages any more; what the views did is
    /// still counted.
    pub(crate) fn reset(&mut self) {
        // Raised under the views' lock, before the views go: a `SURFACE_PAGES` begun before it
        // makes nothing, whichever thread read the count.
        self.resets.fetch_add(1, Ordering::Release);
        let views = std::mem::take(&mut self.by_block);
        let private = std::mem::take(&mut self.private);
        let cache = self.cache.take();
        self.by_runs.clear();
        self.laid_out.clear();
        let all = (views, private, cache);
        if let Err(refusal) = refusals::refusing(move || drop(all)) {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "the IOSurface views were let go of at the device's reset, and a release was \
                 refused: {refusal}"
            );
        }
    }

    /// Whether the guest has registered any block's IOSurface pages: a view of them, their runs
    /// with no view, or a pages block's view.
    pub(crate) fn any_registered(&self) -> bool {
        !self.by_block.is_empty() || !self.by_runs.is_empty() || !self.private.is_empty()
    }

    /// How many blocks have a view, and how many views the cache keeps (for the tests).
    #[cfg(test)]
    pub(crate) fn len(&self) -> (usize, usize) {
        (self.by_block.len(), self.cache.len())
    }

    /// How many pages blocks have a view (for the tests).
    #[cfg(test)]
    pub(crate) fn private_len(&self) -> usize {
        self.private.len()
    }
}

/// A view just made, and the buffer over the whole of it that holds its import, where it took
/// one.
pub(crate) type Made<P> = (Arc<SurfaceView<P>>, Option<<P as Platform>::Buffer>);

/// The host addresses of the guest pages of `key` in `memory`'s mapping of the guest's RAM, in
/// their order, as runs, each page that follows the last one's end in the same run; `None` where
/// a page is not in the mapping.
fn in_order<P: Platform>(memory: &MemoryMap<P>, key: &[(u64, u64)]) -> Option<Vec<Range<u64>>> {
    let mut runs: Vec<Range<u64>> = Vec::new();
    for &(address, length) in key {
        let end = address.checked_add(length)?;
        for at in (address..end).step_by(GUEST_PAGE.to_usize()) {
            let host = memory.virtual_address_for_physical(at, GUEST_PAGE);
            if host.is_null() {
                return None;
            }
            let host = host.addr().to_u64();
            match runs.last_mut() {
                Some(last) if last.end == host => last.end += GUEST_PAGE,
                _ => runs.push(host..host + GUEST_PAGE),
            }
        }
    }
    Some(runs)
}

/// A view of the runs `key` through `memory`, which holds `lease`, `length` bytes, let go of on
/// `teardown`.
fn map_view<P: Platform>(
    memory: &MemoryMap<P>,
    lease: Lease,
    teardown: Option<Arc<ViewsLetGo>>,
    key: &[(u64, u64)],
    length: u64,
) -> Result<Arc<SurfaceView<P>>, PagesRefusal> {
    let ranges: Vec<PhysRange> = key
        .iter()
        .map(|&(physical_address, physical_length)| PhysRange {
            physical_address,
            physical_length,
        })
        .collect();
    // Writable: the GPU draws into a surface as it samples one.
    let Some(mapping) = memory.new_range_mapping(&ranges, length, 0) else {
        return Err(PagesRefusal::NotMapped);
    };
    Ok(Arc::new(SurfaceView::new(
        mapping,
        key.len(),
        lease,
        teardown,
    )))
}

/// The view of the runs `key` of the block `pages` names, through `on`'s memory, which holds its
/// lease, let go of on its teardown, with a buffer over the whole of it on `device`, which holds
/// the runtime's import of its pages, where `import` (none where the caches' copies are staged,
/// [`SurfaceViews::set_staged`]); logs what each cost.
fn make_view<P: Platform>(
    platform: &P,
    device: &P::Device,
    pages: &RgfxSurfacePages,
    runs: &[RgfxPageRun],
    (memory, lease, teardown): (&MemoryMap<P>, Lease, Option<Arc<ViewsLetGo>>),
    key: &[(u64, u64)],
    import: bool,
) -> RaiseResult<Result<Made<P>, PagesRefusal>> {
    let clock = platform.clock();
    let start = clock.now_mono();
    let view = match map_view(memory, lease, teardown, key, pages.length) {
        Ok(view) => view,
        Err(why) => return Ok(Err(why)),
    };
    let mapped = clock.now_mono();
    let import = match import {
        true => {
            let (context, block) = (Some(pages.context), Some(pages.block_offset));
            let held = trail::Held::over(context, block, key.iter().copied());
            match import_over(device, &view, held)? {
                Some(import) => Some(import),
                None => return Ok(Err(PagesRefusal::NoBuffer)),
            }
        }
        false => None,
    };
    let imported = clock.now_mono();
    log::debug!(
        target: "reims_vgpu::graphics::surface_pages",
        "the block at {:#x}: a view of {:#x} bytes at {:#x} in {}; mapped in {} us, imported in \
         {} us",
        pages.block_offset,
        pages.length,
        view.base().addr(),
        Layout::of(runs.iter().map(|r| (r.address, r.length)), GUEST_PAGE),
        mapped.saturating_duration_since(start).as_micros(),
        imported.saturating_duration_since(mapped).as_micros()
    );
    Ok(Ok((view, import)))
}

/// `MTLResourceOptions` bit 24, Metal's private bit, which the platform takes as memory whose GPU
/// writes it drops, as Metal drops them (docs/accuracy-ledger.md, `read-only-pages-written`): the
/// one kind of object that lies over a block of pages its process maps read-only.
pub(crate) const READ_ONLY_OPTION: u32 = 1 << 24;

/// The kind a buffer made over a block of pages its process maps read-only
/// (`RGFX_SURFACE_PAGES_READ_ONLY`) is counted as, once each, in the degradation counts' line
/// (`reims_vgpu_vulkan::answer::degradation_counts`, docs/conventions.md; the module doc,
/// "Read-only pages blocks"). It is counted on every host: on Linux and Windows the platform
/// makes each such buffer over a copy of its pages, and on macOS it imports them in place,
/// where the buffer is no degradation. Why a copy: reims-vgpu-vulkan's `rt_platform/buffer.rs`,
/// "Read-only memory".
pub(crate) const READ_ONLY_PAGES_BUFFERS: &str = "read-only-pages-buffers";

/// The kind the bytes of the buffers counted as [`READ_ONLY_PAGES_BUFFERS`] are counted as, in
/// KiB: their sum's, rounded up. Why a copy: reims-vgpu-vulkan's `rt_platform/buffer.rs`,
/// "Read-only memory".
pub(crate) const READ_ONLY_PAGES_KIB: &str = "read-only-pages-kib";

/// The bytes of the buffers this process counted as [`READ_ONLY_PAGES_BUFFERS`], whose KiB
/// [`READ_ONLY_PAGES_KIB`] counts.
static READ_ONLY_BYTES: AtomicU64 = AtomicU64::new(0);

/// The kind a blit command that writes a buffer made over a block of pages its process maps
/// read-only is counted as, where the platform places pinned objects only in its known blocks
/// (metal2vulkan-runtime's), which makes such a buffer over the pages themselves and drops none of
/// its GPU writes, so the write reaches pages Metal leaves as they are: a copy into the buffer
/// (from a buffer or a texture) or a fill of it ([`GraphicsDecoder::count_read_only_pages_write`]).
/// A shader's write through a slot the buffer is bound at is not counted: no platform tells a
/// buffer slot's access. A diagnostic: the guest sees nothing of it.
///
/// [`GraphicsDecoder::count_read_only_pages_write`]: super::GraphicsDecoder::count_read_only_pages_write
pub(crate) const READ_ONLY_PAGES_WRITES: &str = "read-only-pages-writes";

/// A blit command [`READ_ONLY_PAGES_WRITES`] counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadOnlyWriter {
    /// A copy into the buffer from another.
    CopyBuffer,
    /// A copy into the buffer from a texture.
    CopyTexture,
    /// A copy into the buffer from a texture, with options.
    CopyTextureOptions,
    /// A fill of the buffer by a byte.
    Fill,
    /// A fill of the buffer by a 4-byte pattern.
    FillPattern4,
}

impl ReadOnlyWriter {
    /// Its selector, which its first write logs.
    fn selector(self) -> &'static str {
        match self {
            ReadOnlyWriter::CopyBuffer => {
                "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"
            }
            ReadOnlyWriter::CopyTexture => {
                "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:\
                 destinationOffset:destinationBytesPerRow:destinationBytesPerImage:"
            }
            ReadOnlyWriter::CopyTextureOptions => {
                "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:\
                 destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:"
            }
            ReadOnlyWriter::Fill => "fillBuffer:range:value:",
            ReadOnlyWriter::FillPattern4 => "fillBuffer:range:pattern4:",
        }
    }
}

/// Whether this process logged a write of [`READ_ONLY_PAGES_WRITES`] by each [`ReadOnlyWriter`],
/// at its discriminant: the first is logged, the rest counted.
static READ_ONLY_WRITE_LOGGED: [AtomicBool; 5] = [const { AtomicBool::new(false) }; 5];

/// Counts a buffer of `length` bytes made over a block of pages its process maps read-only
/// ([`READ_ONLY_PAGES_BUFFERS`], [`READ_ONLY_PAGES_KIB`]): the KiB counted grow to the KiB of
/// the bytes' new sum, rounded up. A diagnostic: the guest sees nothing of it.
fn count_read_only_pages_buffer(length: u64) {
    use reims_vgpu_vulkan::answer::{count_kind, count_kind_by};
    count_kind(READ_ONLY_PAGES_BUFFERS);
    let before = READ_ONLY_BYTES.fetch_add(length, Ordering::Relaxed);
    let kib = |bytes: u64| bytes.div_ceil(1024);
    let (from, to) = (kib(before), kib(before.saturating_add(length)));
    count_kind_by(READ_ONLY_PAGES_KIB, to.saturating_sub(from));
}

/// A Shared buffer of `options` over the `length` bytes at `offset` in `view`, at GPU address
/// `pin` where given, which holds the view until the platform frees it. A make of the view's
/// ([`super::unkept::Kind::PagesView`]) where the caller names no other kind.
pub(crate) fn buffer_over<P: Platform>(
    device: &P::Device,
    view: &Arc<SurfaceView<P>>,
    offset: u64,
    length: u64,
    options: u64,
    pin: Option<u64>,
) -> RaiseResult<Option<P::Buffer>> {
    over(device, view, (offset, length), options, pin, None)
}

/// The buffer over the whole of `view` that holds the runtime's import of its pages
/// ([`buffer_over`]), its making and its free each an event of the trail naming `held`, the
/// block it is made for and the view's runs ([`crate::trail`]).
fn import_over<P: Platform>(
    device: &P::Device,
    view: &Arc<SurfaceView<P>>,
    held: trail::Held,
) -> RaiseResult<Option<P::Buffer>> {
    let made = over(device, view, (0, view.length()), 0, None, Some(held))?;
    if made.is_some() {
        trail::record(trail::Kind::ImportMade, held);
    }
    Ok(made)
}

/// [`buffer_over`]'s buffer over the `length` bytes at `offset`, whose free is an event of the
/// trail naming `freed`, where given.
fn over<P: Platform>(
    device: &P::Device,
    view: &Arc<SurfaceView<P>>,
    (offset, length): (u64, u64),
    options: u64,
    pin: Option<u64>,
    freed: Option<trail::Held>,
) -> RaiseResult<Option<P::Buffer>> {
    debug_assert!(
        offset
            .checked_add(length)
            .is_some_and(|end| end <= view.length())
    );
    // SAFETY: the deallocator holds the view, so its pages stay mapped until the platform frees
    // the buffer; the `length` bytes at `offset` lie in the view.
    let bytes = unsafe { HostRange::new(view.base().wrapping_add(offset), length) };
    let keep = Arc::clone(view);
    super::unkept::Kind::PagesView.making(|| {
        device.new_buffer(BufferDesc {
            length,
            options: vec![OptionSet::ResourceOptions(options)],
            pinned_gpu_address: pin,
            pin_block: None,
            contents: Some(bytes),
            no_copy: true,
            deallocator: Some(Box::new(move |_, _| {
                if let Some(held) = freed {
                    trail::record(trail::Kind::ImportFreed, held);
                }
                drop(keep);
            })),
            zero_from: None,
        })
    })
}

/// The platform's import of the whole of `view` as a block it knows (`imports`, [`ViewImports`]),
/// asked as read-only where its block's process maps the pages so (`read_only`, the import then
/// dropping the GPU's writes), and the Shared buffer over the whole of it at the import's
/// address, the view's import buffer: a range of that block, which the buffer's deallocator
/// forgets as the buffer goes (each buffer pinned in the block holds the block of its own, at
/// rt), the import holding the view until the platform frees it, and what switches the block
/// between known and not ([`KnownSwitch`]). The block is forgotten at once
/// where the buffer is not made. A make of the view's ([`super::unkept::Kind::PagesView`]). The
/// buffer's making and the import's free are each an event of the trail naming `held`, the block
/// it is made for and the view's runs ([`crate::trail`]).
fn known_import_over<P: Platform>(
    imports: &ViewImports<P>,
    device: &P::Device,
    view: &Arc<SurfaceView<P>>,
    access: PagesAccess,
    held: trail::Held,
) -> RaiseResult<Option<(P::Buffer, KnownSwitch)>> {
    let (first, length) = (view.base(), view.length());
    let keep = Arc::clone(view);
    let made = super::unkept::Kind::PagesView.making(|| {
        let then = Box::new(move || {
            trail::record(trail::Kind::ImportFreed, held);
            drop(keep);
        });
        let Some((at, forget, switch)) = imports(device, first, length, access, then) else {
            return Ok(None);
        };
        let forget = Arc::new(Mutex::new(Some(forget)));
        let on_free = Arc::clone(&forget);
        // SAFETY: the import holds the view, so its pages stay mapped until the platform frees
        // the import, after the buffer; the buffer is the whole view.
        let bytes = unsafe { HostRange::new(first, length) };
        let made = device.new_buffer(BufferDesc {
            length,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: Some(at),
            pin_block: None,
            contents: Some(bytes),
            no_copy: true,
            deallocator: Some(Box::new(move |_, _| {
                if let Some(forget) = on_free.lock().take() {
                    forget();
                }
            })),
            zero_from: None,
        });
        if !matches!(made, Ok(Some(_)))
            && let Some(forget) = forget.lock().take()
        {
            forget();
        }
        made.map(|made| made.map(|buffer| (buffer, switch)))
    })?;
    if made.is_some() {
        trail::record(trail::Kind::ImportMade, held);
    }
    Ok(made)
}

impl<P: Platform> super::GraphicsDecoder<P> {
    /// `BUFFER_OVER_SURFACE_PAGES`: a Shared buffer over the view of the surface whose shared
    /// block the sender holds, lying over the block's part the holders map (`spans`), as a
    /// buffer over host memory lies over its block. A block the sender does not hold is a guest
    /// protocol error; one with no view, or a length past it, is refused.
    pub(super) fn buffer_over_surface_pages(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), super::DecodeError>> {
        let clock = self.platform.clock();
        let start = clock.now_mono();
        let made = self.over_surface_pages(device, message);
        if let Some(m) = super::read::<RgfxBufferOverSurfacePages>(message) {
            log::debug!(
                target: "reims_vgpu::graphics::surface_pages",
                "BUFFER_OVER_SURFACE_PAGES of the block at {:#x} ({:#x} bytes): {} in {} us",
                m.block_offset,
                m.length,
                if matches!(made, Ok(Ok(()))) { "made" } else { "not made" },
                clock.now_mono().saturating_duration_since(start).as_micros()
            );
        }
        made
    }

    /// [`Self::buffer_over_surface_pages`], untimed.
    fn over_surface_pages(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), super::DecodeError>> {
        let Some(m) = super::read::<RgfxBufferOverSurfacePages>(message) else {
            return Ok(Err(super::DecodeError::Malformed));
        };
        if !self.in_own_block(m.block_offset, m.block_size) {
            return Ok(Err(super::DecodeError::BadReference));
        }
        self.settle_surface(m.block_offset);
        let (names, view) = {
            let views = self.shared.surface_views.lock();
            (views.names(&m), views.view_for(&m))
        };
        // A block with a device cache: the buffer is the cache, over the surface's bytes in the
        // pages' layout (`surface_cache`); a block named by its runs has one, or took its view. A
        // deferred block whose pages are not named, or a block whose cache copies its pages, has
        // its cache, and neither.
        // The buffer keeps the cache's layout, by which the textures over it are placed.
        let cache = {
            let caches = self.surface_caches.lock();
            match names {
                true => caches.buffer(m.block_offset),
                false => caches.unviewed_buffer(&m),
            }
            .map(|c| (c.clone_ref(), caches.repitched(m.block_offset)))
        };
        let (buffer, laid_out, over_cache) = match (cache, view) {
            (Some((cache, laid_out)), _) => {
                // The first buffer over a new cache names the context that owns its first fill;
                // another context's makes it (`SurfaceCaches::buffer_made`).
                (self.surface_caches).buffer_made(device, m.block_offset, self.context)?;
                (cache, laid_out, true)
            }
            (None, Some(view)) => {
                match buffer_over(device, &view, 0, m.length, m.options.into(), None)? {
                    Some(buffer) => (buffer, None, false),
                    None => return Ok(Err(super::DecodeError::Refused)),
                }
            }
            (None, None) => return Ok(Err(super::DecodeError::Refused)),
        };
        let span = Some((m.block_offset, m.block_size));
        let entry = (super::tables::Entry::of(super::ObjHandle::Buffer(buffer)))
            .over(span)
            .laid_out(laid_out)
            .over_cache(over_cache);
        self.store(m.obj_id, entry.over_view());
        Ok(Ok(()))
    }

    /// Whether the message `name`, which lays an object over the pages block at `block` (one of
    /// the sender's, settled), may lie there: anything over a block of pages its process maps
    /// read-only must leave them as they are (`RGFX_SURFACE_PAGES_READ_ONLY`), so only a buffer
    /// whose `options` drop its GPU writes ([`READ_ONLY_OPTION`]) may, and an object with no such
    /// options (`None`: a heap, an indirect command buffer's slots, a Managed object's CPU copy)
    /// may not. The kext marks the block, as the process can post any message on its rings; a
    /// refusal is logged as the guest error it is.
    pub(super) fn read_only_pages_admit(
        &self,
        name: &str,
        block: u64,
        options: Option<u32>,
    ) -> bool {
        if !(self.shared.surface_views.lock()).private_read_only(block) {
            return true;
        }
        let admitted = options.is_some_and(|o| o & READ_ONLY_OPTION != 0);
        if !admitted {
            log::warn!(
                target: "reims_vgpu::graphics",
                "{name} over the read-only pages block at {block:#x}{}: refused, as it could \
                 write pages its process maps read-only",
                options.map_or_else(String::new, |o| format!(" with options {o:#x}"))
            );
        }
        admitted
    }

    /// Whether the host may write the bytes of the buffer `obj_id` names for the message or op
    /// `name`: not where they lie in a block of pages its process maps read-only
    /// ([`Self::read_only_pages_admit`]). The buffer's option, which drops the GPU's writes, drops
    /// none of the host's own: its contents are the pages.
    pub(super) fn host_writes_admitted(&self, name: &str, obj_id: u64) -> bool {
        (self.span_of(obj_id))
            .is_none_or(|(block, _)| self.read_only_pages_admit(name, block, None))
    }

    /// Counts a texture of `desc` made over the buffer `buffer_obj_id` names, whose span is
    /// `span`, taking the `len` bytes at `offset` in it, where the buffer lies over a read-only
    /// pages block that is not unchanging ([`whys::note_texture`]); nothing for any other. A
    /// diagnostic: the guest sees nothing of it.
    pub(super) fn note_read_only_texture(
        &self,
        span: Option<(u64, u64)>,
        buffer_obj_id: u64,
        (offset, len): (u64, u64),
        desc: &RgfxTextureDescriptor,
    ) {
        let Some((block, _)) = span else {
            return;
        };
        let Some(bytes) = self.bytes_of(buffer_obj_id) else {
            return;
        };
        let at = bytes.at.saturating_add(offset);
        let range = (self.shared.surface_views.lock()).read_only_range(block, at, len);
        if let Some(range) = range {
            whys::note_texture(desc, &range);
        }
    }

    /// Counts the blit command `writer` writing buffer `obj_id`, where the buffer lies over a
    /// block of pages its process maps read-only and the platform places pinned objects only in
    /// its known blocks ([`READ_ONLY_PAGES_WRITES`]); the first by each command is logged.
    pub(super) fn count_read_only_pages_write(&self, obj_id: u64, writer: ReadOnlyWriter) {
        if !(self.shared.pins_in_blocks).load(Ordering::Relaxed) {
            return;
        }
        let entry = self.entry(obj_id);
        let over = entry.and_then(|e| e.escape.as_ref()).map(|e| e.over());
        if over != Some(super::escape::NoCopy::ReadOnlyPages) {
            return;
        }
        reims_vgpu_vulkan::answer::count_kind(READ_ONLY_PAGES_WRITES);
        let logged = READ_ONLY_WRITE_LOGGED.get(writer as usize);
        if logged.is_some_and(|logged| !logged.swap(true, Ordering::Relaxed)) {
            log::info!(
                target: "reims_vgpu::graphics",
                "{}: writes no-copy buffer {obj_id:#x}, over pages its process maps read-only, \
                 where the GPU's write reaches the pages and Metal drops it (logged once per \
                 command, counted as {READ_ONLY_PAGES_WRITES})",
                writer.selector()
            );
        }
    }

    /// `BUFFER_OVER_PAGES`: a Shared buffer over the `length` bytes at `offset` in the view of a
    /// pages block of the sender's (the module doc), at the guest's GPU address, or at 0 the
    /// view's address plus `offset` ([`SurfaceViews::view_address_plus`]), lying over the
    /// block, so the block is not released while it lives, its contents those bytes of the view.
    /// A block the sender does not hold is a guest protocol error; one that is no pages block of
    /// its context's, or a range past its view, is refused, and so is a buffer longer than the
    /// device's `maxBufferLength` ([`Self::past_max_buffer_length`]) and a buffer over a block
    /// of pages its process maps read-only whose options do not drop its GPU writes
    /// ([`Self::read_only_pages_admit`]). A buffer made over such a block is counted, with its
    /// length ([`READ_ONLY_PAGES_BUFFERS`], [`READ_ONLY_PAGES_KIB`]).
    pub(super) fn buffer_over_pages(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), super::DecodeError>> {
        let Some(m) = super::read::<RgfxBufferOverPages>(message) else {
            return Ok(Err(super::DecodeError::Malformed));
        };
        if !self.in_own_block(m.block_offset, m.block_size) {
            return Ok(Err(super::DecodeError::BadReference));
        }
        if self.past_max_buffer_length("BUFFER_OVER_PAGES", m.length) {
            return Ok(Err(super::DecodeError::Refused));
        }
        // Its block's `SURFACE_PAGES` is carried out on the surface worker.
        self.settle_surface(m.block_offset);
        if !self.read_only_pages_admit("BUFFER_OVER_PAGES", m.block_offset, Some(m.options)) {
            return Ok(Err(super::DecodeError::Refused));
        }
        let view = SurfaceViews::private_view(
            &self.shared.surface_views,
            &*self.platform,
            device,
            m.block_offset,
            m.block_size,
            self.context,
        )?;
        let Some(view) = view.filter(|v| {
            m.length != 0 && (m.offset.checked_add(m.length)).is_some_and(|end| end <= v.length())
        }) else {
            return Ok(Err(super::DecodeError::Refused));
        };
        // At the guest's address, which its pointers to the buffer hold, as a
        // BUFFER_OVER_HOST_MEMORY's is. At the address the host gave the block's view
        // ("Addresses the host gives"): the first buffer there pinned, and kept by the block;
        // one over the same bytes after it, which the guest's pointers reach through the first,
        // where the platform places it. A block is its context's, whose messages are carried out
        // in order, so no other buffer over it is made between the two. At 0, the host's: the
        // view's address plus the buffer's offset (`IMPORT_ADDRESSES_LATER`), where the guest
        // would have placed it had the block's answer carried the address; where the view has
        // none, where the platform places it.
        let views = &self.shared.surface_views;
        let gpu_address = match m.gpu_address {
            0 => (views.lock().view_address_plus(m.block_offset, m.offset)).unwrap_or(0),
            at => at,
        };
        let at_view = (gpu_address != 0)
            .then(|| views.lock().at_view_address(m.block_offset, gpu_address))
            .flatten();
        let pin = (gpu_address != 0 && at_view != Some(true)).then_some(gpu_address);
        let kind = match at_view {
            Some(_) => super::unkept::Kind::Import,
            None => super::unkept::Kind::Pages,
        };
        let options = m.options.into();
        let made = kind.making(|| buffer_over(device, &view, m.offset, m.length, options, pin))?;
        let Some(buffer) = made else {
            return Ok(Err(super::DecodeError::Refused));
        };
        let live = self.made_as(kind, pin, buffer.gpu_address());
        if at_view == Some(false) {
            views.lock().keep_at_view_address(m.block_offset, &buffer);
        }
        log::trace!(
            target: "reims_vgpu::graphics::surface_pages",
            "BUFFER_OVER_PAGES of the block at {:#x} ({:#x} bytes of view): object {:#x}, {:#x} \
             bytes at {:#x}, options {:#x}",
            m.block_offset,
            view.length(),
            m.obj_id,
            m.length,
            m.offset,
            m.options
        );
        // Its contents are the view's bytes at the offset, which the buffer keeps mapped.
        let bytes = super::GuestBytes {
            ram: Some(view.base()),
            at: m.offset,
            length: m.length,
        };
        // A no-copy buffer, whose identity the guest notes as it escapes: over a copy of the
        // block's pages where its process maps them read-only.
        let read_only = (self.shared.surface_views.lock()).private_read_only(m.block_offset);
        let over = if read_only {
            super::escape::NoCopy::ReadOnlyPages
        } else {
            super::escape::NoCopy::Pages
        };
        let escape = super::escape::Escape::made(over);
        if m.gpu_address != 0 {
            escape.hand(super::escape::HandedTo::Guest);
        }
        let entry = super::tables::Entry::of(super::ObjHandle::Buffer(buffer))
            .over(Some((m.block_offset, m.block_size)))
            .with_bytes(Some(bytes))
            .escapes(escape)
            .counted(live);
        self.store(m.obj_id, entry);
        if read_only {
            count_read_only_pages_buffer(m.length);
        }
        Ok(Ok(()))
    }

    /// A `PAGES_BUFFER_ADDRESS`' answer: [`RGFX_STATUS_OK`] and the GPU address of the buffer it
    /// names, a no-copy buffer a `BUFFER_OVER_PAGES` or a `BUFFER_OVER_HOST_MEMORY` of the
    /// sender's made, the address it lies at (a pages buffer's `gpuAddress` where the guest took
    /// `IMPORT_ADDRESSES_LATER`; the host's own for a region buffer the guest gave none, the
    /// guest's bundle's copy reserve); [`RGFX_STATUS_REFUSED`] where the host refused the buffer's
    /// create, [`RGFX_STATUS_NOT_FOUND`] where the id names no such buffer the sender may name
    /// (another context's object among them), and [`RGFX_STATUS_INVALID_ARGUMENT`] for a body too
    /// short, each with 0. `None` for a message too short to carry its seqno, which no
    /// one can be answered by. The caller carries it out after the sender's messages before it,
    /// the buffer's create among them.
    pub(crate) fn pages_buffer_address(&self, message: &[u8]) -> Option<RgfxPagesAnswer> {
        let header = super::read::<RgfxMsgHeader>(message)?;
        let answer = |status, gpu_address| RgfxPagesAnswer {
            header: RgfxMsgHeader {
                r#type: RGFX_EVT_COMPLETE,
                size: size_of::<RgfxPagesAnswer>() as u32,
                seqno: header.seqno,
            },
            status,
            reserved_14: 0,
            gpu_address,
        };
        let Some(m) = super::read::<RgfxPagesBufferAddress>(message) else {
            return Some(answer(RGFX_STATUS_INVALID_ARGUMENT, 0));
        };
        let entry = self.entry(m.obj_id);
        // A region buffer's the guest does not keep: its bundle asks the address of its copy
        // reserve alone, to learn that the host made it.
        if let Some(escape) = entry.and_then(|e| e.escape.as_ref())
            && escape.over() != super::escape::NoCopy::HostMemory
        {
            escape.hand(super::escape::HandedTo::Guest);
        }
        Some(
            match entry.map(|e| (&e.handle, e.escape.as_ref().map(|e| e.over()))) {
                Some((super::ObjHandle::Refused(refused), _)) => {
                    refused.used(m.obj_id);
                    answer(RGFX_STATUS_REFUSED, 0)
                }
                Some((
                    super::ObjHandle::Buffer(buffer),
                    Some(
                        super::escape::NoCopy::Pages
                        | super::escape::NoCopy::ReadOnlyPages
                        | super::escape::NoCopy::HostMemory,
                    ),
                )) => answer(RGFX_STATUS_OK, buffer.gpu_address()),
                _ => answer(RGFX_STATUS_NOT_FOUND, 0),
            },
        )
    }

    /// Whether a `TEXTURE_FROM_BUFFER` or `LINEAR_TEXTURE_FROM_BUFFER` `message` is answered by a
    /// `COMPLETE` once carried out (`RGFX_FEATURE_EXT_SURFACE_HOLD`, "Answered creates over
    /// pages"): the guest's driver took the hold, and the buffer it names is one a
    /// `BUFFER_OVER_PAGES` of the sender's made, the host's refusal of it among them, whose
    /// create the guest waits for then.
    pub(crate) fn answers_create(&self, message: &[u8]) -> bool {
        if !self.surface_caches.hold_taken() {
            return false;
        }
        let buffer = match super::read::<RgfxMsgHeader>(message).map(|h| h.r#type) {
            Some(RGFX_CMD_TEXTURE_FROM_BUFFER) => {
                super::read::<RgfxTextureFromBuffer>(message).map(|m| m.buffer_obj_id)
            }
            Some(RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER) => {
                super::read::<RgfxLinearTextureFromBuffer>(message).map(|m| m.buffer_obj_id)
            }
            _ => None,
        };
        let Some(entry) = buffer.and_then(|id| self.entry(id)) else {
            return false;
        };
        match (&entry.handle, entry.escape.as_ref().map(|e| e.over())) {
            (super::ObjHandle::Refused(refused), _) => refused.kind == RGFX_CMD_BUFFER_OVER_PAGES,
            (
                super::ObjHandle::Buffer(_),
                Some(super::escape::NoCopy::Pages | super::escape::NoCopy::ReadOnlyPages),
            ) => true,
            _ => false,
        }
    }

    /// `HEAP_OVER_PAGES`: a Shared heap over the pages of a pages block of the sender's (the
    /// module doc), in place, as a `HEAP_OVER_HOST_MEMORY` is over the region: its memory is the
    /// `size_bytes` from the pages' first byte, rounded up to Metal's 16 KiB page, where the
    /// guest's RAM is mapped for a block of one run, else in the block's view. It lies over the
    /// block, and records its bytes, where a `BUFFER_MANAGED_AT_OFFSET` in it finds its CPU copy.
    /// A block the sender does not hold is a guest protocol error; one that is no pages block of
    /// its context's, has no view, or is smaller than the heap, is refused, as is any heap over a
    /// block of pages its process maps read-only ([`Self::read_only_pages_admit`]).
    pub(super) fn heap_over_pages(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), super::DecodeError>> {
        let Some(m) = super::read::<RgfxHeapOverPages>(message) else {
            return Ok(Err(super::DecodeError::Malformed));
        };
        if !self.in_own_block(m.block_offset, m.block_size) {
            return Ok(Err(super::DecodeError::BadReference));
        }
        // Its block's `SURFACE_PAGES` is carried out on the surface worker.
        self.settle_surface(m.block_offset);
        if !self.read_only_pages_admit("HEAP_OVER_PAGES", m.block_offset, None) {
            return Ok(Err(super::DecodeError::Refused));
        }
        let (ram, lease) = {
            let views = self.shared.surface_views.lock();
            let ram = views.private_ram(m.block_offset, m.block_size, self.context);
            (ram, views.lease())
        };
        // One run: the guest's RAM itself, which the platform's lease on it keeps mapped. More:
        // the block's view, made here where it is not yet (on the surface worker,
        // `GraphicsControl::start_over_pages`).
        let pages = match ram {
            Some((at, room)) => lease.map(|lease| (at, room, lease)),
            None => SurfaceViews::private_view(
                &self.shared.surface_views,
                &*self.platform,
                device,
                m.block_offset,
                m.block_size,
                self.context,
            )?
            .map(|view| {
                let (at, room) = (view.base(), view.length());
                let kept: BytesKeep = view;
                (at, room, kept)
            }),
        };
        let Some((at, length, kept)) = pages.and_then(|(at, room, kept)| {
            let length = m.size_bytes.checked_next_multiple_of(super::HEAP_PAGE)?;
            (m.size_bytes != 0 && length <= room).then_some((at, length, kept))
        }) else {
            return Ok(Err(super::DecodeError::Refused));
        };
        // SAFETY: the bytes lie in the run or the view (checked above), which `kept`, the lease on
        // the guest's RAM or the view, keeps mapped while it lives; the deallocator holds it until
        // the platform runs it.
        let bytes = unsafe { HostRange::new(at, length) };
        let held = Arc::clone(&kept);
        let desc = HeapDesc {
            size: m.size_bytes,
            heap_type: super::host_heap_type(m.heap_type),
            options: vec![OptionSet::ResourceOptions(m.options.into())],
            pinned_gpu_address: (m.gpu_address != 0).then_some(m.gpu_address),
            pin_block: None,
        };
        let kind = super::unkept::Kind::Pages;
        let made = kind.making(|| {
            let deallocator: NoCopyDeallocator = Box::new(move || drop(held));
            device.new_heap_over_host_memory(bytes, &desc, Some(deallocator))
        })?;
        match made.heap {
            Some(heap) => {
                let live = self.made_as(kind, desc.pinned_gpu_address, heap.gpu_address());
                log::trace!(
                    target: "reims_vgpu::graphics::surface_pages",
                    "HEAP_OVER_PAGES of the block at {:#x}: object {:#x}, {:#x} bytes at {:#x}, \
                     {}",
                    m.block_offset,
                    m.obj_id,
                    length,
                    at.addr(),
                    if ram.is_some() {
                        "in the guest's RAM (one run)"
                    } else {
                        "in the block's view"
                    }
                );
                // A heap over a copy the platform keeps is on its process's escaped copies for
                // its life: its address is the guest's own pick, which no note names
                // ([`super::escape`]).
                let listed = heap.escaped_copy().map(|copy| {
                    let context = self.context_made(super::context_of(m.obj_id));
                    super::escape::Listed::new(&context.escapes, copy)
                });
                let mut entry = super::tables::Entry::of(super::ObjHandle::Heap(heap))
                    .over(Some((m.block_offset, m.block_size)))
                    .counted(live);
                entry.ram = Some((at, length));
                entry.ram_kept = Some(kept);
                entry.listed = listed;
                self.store(m.obj_id, entry);
                Ok(Ok(()))
            }
            None => {
                super::heap_refused(
                    m.obj_id,
                    m.size_bytes,
                    m.heap_type,
                    m.options,
                    m.gpu_address,
                );
                Ok(Err(super::DecodeError::Refused))
            }
        }
    }

    /// The pages of the pages block at `block` of the sender's (the module doc), which a message
    /// names with `block_size`, where the host reads and writes them in place
    /// (`ICB_SLOTS_IN_PAGES`): in the guest's RAM for a block of one run, as a heap over the block
    /// lies, else in the block's view, made here where it is not yet. A block the sender does not
    /// hold is a guest protocol error; one that is no pages block of its context's, whose view
    /// is not made, or of pages its process maps read-only ([`Self::read_only_pages_admit`]), is
    /// refused.
    pub(super) fn own_pages(
        &self,
        device: &P::Device,
        block: u64,
        block_size: u64,
    ) -> RaiseResult<Result<OwnPages<P>, super::DecodeError>> {
        if !self.in_own_block(block, block_size) {
            return Ok(Err(super::DecodeError::BadReference));
        }
        // Its block's `SURFACE_PAGES` is carried out on the surface worker.
        self.settle_surface(block);
        if !self.read_only_pages_admit("ICB_SLOTS_IN_PAGES", block, None) {
            return Ok(Err(super::DecodeError::Refused));
        }
        let ram = (self.shared.surface_views.lock()).private_ram(block, block_size, self.context);
        if let Some((at, length)) = ram {
            return Ok(Ok(OwnPages {
                at,
                length,
                _view: None,
            }));
        }
        let view = SurfaceViews::private_view(
            &self.shared.surface_views,
            &*self.platform,
            device,
            block,
            block_size,
            self.context,
        )?;
        Ok(match view {
            Some(view) => Ok(OwnPages {
                at: view.base(),
                length: view.length(),
                _view: Some(view),
            }),
            None => Err(super::DecodeError::Refused),
        })
    }
}

/// Where a pages block's pages lie in the host ([`GraphicsDecoder::own_pages`]): in the guest's
/// RAM mapping, which stays mapped as long as the device, or in the block's view, which this
/// holds, so it stays mapped while they are read.
///
/// [`GraphicsDecoder::own_pages`]: super::GraphicsDecoder::own_pages
pub(super) struct OwnPages<P: Platform> {
    at: HostPtr,
    length: u64,
    _view: Option<Arc<SurfaceView<P>>>,
}

impl<P: Platform> OwnPages<P> {
    /// The pages' first byte.
    pub(super) fn at(&self) -> HostPtr {
        self.at
    }

    /// Whether `len` bytes from `offset` in the pages lie in them, `offset` 8-aligned.
    pub(super) fn holds(&self, offset: u64, len: u64) -> bool {
        offset.is_multiple_of(8)
            && offset
                .checked_add(len)
                .is_some_and(|end| end <= self.length)
    }
}

/// The counts' codes of the creates of a texture over a pages buffer the host answered once
/// carried out, as the guest's driver took the hold and waits for them
/// ([`super::GraphicsDecoder::answers_create`]): how many, and their nanoseconds in all from the
/// message's take to its answer.
pub(crate) const CREATES_ANSWERED: &str = "rt-pages-texture-creates-answered";
pub(crate) const CREATES_ANSWERED_NS: &str = "rt-pages-texture-creates-answered-ns";

/// The count's code of those creates answered `RGFX_STATUS_REFUSED`, as the host did not carry
/// them out (the platform refused the texture, or the message was malformed or faulted): the
/// guest's driver answers nil for each, as Metal answers a texture it does not make.
pub(crate) const CREATES_ANSWERED_REFUSED: &str = "rt-pages-texture-creates-answered-refused";

/// A create of a texture over a pages buffer answered `ns` nanoseconds after its take, `made` or
/// refused: counted ([`CREATES_ANSWERED`], [`CREATES_ANSWERED_NS`], and
/// [`CREATES_ANSWERED_REFUSED`] where not `made`).
pub(crate) fn count_create_answered(ns: u64, made: bool) {
    reims_vgpu_vulkan::answer::count_kind(CREATES_ANSWERED);
    reims_vgpu_vulkan::answer::count_kind_by(CREATES_ANSWERED_NS, ns);
    if !made {
        reims_vgpu_vulkan::answer::count_kind(CREATES_ANSWERED_REFUSED);
    }
}

pub(crate) mod age;
pub(crate) mod cache;
#[cfg(test)]
pub(in crate::graphics) mod costs;
pub(super) mod saved;
pub(crate) mod whys;

#[cfg(test)]
pub(super) mod tests {
    use reims_vgpu_graphics::region::Region;
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_BUFFER_AT_OFFSET, RGFX_CMD_BUFFER_MANAGED_AT_OFFSET,
        RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CMD_BUFFER_OVER_PAGES,
        RGFX_CMD_BUFFER_OVER_SURFACE_PAGES, RGFX_CMD_HEAP_OVER_PAGES,
        RGFX_CMD_MANAGED_BUFFER_CREATE, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_SURFACE_PAGES,
        RGFX_CMD_TEXTURE_FROM_BUFFER, RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CONTEXT_OBJ_ID_SHIFT,
        RGFX_CURSOR_SPAN, RGFX_PAGES_WHY_SHADOWED, RGFX_STATUS_CACHE, RGFX_STATUS_INVALID_ARGUMENT,
        RGFX_STATUS_OK, RGFX_STATUS_REFUSED, RGFX_SURFACE_PAGES_ASK_CACHE,
        RGFX_SURFACE_PAGES_CACHED, RGFX_SURFACE_PAGES_COPY_ON_WRITE, RGFX_SURFACE_PAGES_PRIVATE,
        RGFX_SURFACE_PAGES_READ_ONLY, RGFX_SURFACE_PAGES_UNCHANGING, RGFX_SURFACE_PAGES_WHY_SHIFT,
        RgfxBufferAtOffset, RgfxBufferManagedAtOffset, RgfxBufferOverHostMemory,
        RgfxManagedBufferCreate, RgfxMsgHeader, RgfxObjectDestroy, RgfxSurfacePagesLayout,
        RgfxSurfacePlaneLayout, RgfxTextureDescriptor, RgfxTextureFromBuffer,
    };
    use reims_vgpu_vulkan::core::memory::descriptor::{GuestPhysicalRange, MemoryMapDescriptor};
    use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
    use reims_vgpu_vulkan::core::testkit::{Arg, FakePlatform, GuestRam};
    use zerocopy::IntoBytes;

    use super::super::views_let_go::{MOST_BYTES, MOST_WAITING};
    use super::super::{DecodeError, GraphicsDecoder, no_raise};
    use super::*;

    /// The processes' blocks start here.
    pub(crate) const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4000;
    /// Where [`BLOCK`]'s hold word lies, as [`Rig::pages_of_runs`] names it: in its hold page,
    /// `RGFX_SURFACE_HOLD_ROOM` bytes before its runs.
    pub(crate) const HOLD_AT: u64 =
        BLOCK + 0x2000 - reims_vgpu_graphics::wire::RGFX_SURFACE_HOLD_ROOM;
    /// The guest RAM's first byte.
    pub(crate) const RAM: u64 = 0x10_0000;

    pub(crate) struct Rig {
        pub(crate) p: Arc<FakePlatform>,
        pub(crate) device: <FakePlatform as Platform>::Device,
        pub(crate) ram: GuestRam,
        pub(crate) dec: GraphicsDecoder<FakePlatform>,
        /// The host's page, which the runs are whole pages of here.
        pub(crate) page: u64,
    }

    /// A decoder over a region with a MiB of blocks, and `pages` host pages of guest RAM from
    /// [`RAM`] behind its memory map.
    pub(crate) fn rig(pages: u64) -> Rig {
        rig_leased(pages, Arc::new(()))
    }

    /// [`rig`], the decoder's guest memory held by `lease`.
    fn rig_leased(pages: u64, lease: Lease) -> Rig {
        let bound = (MOST_WAITING, MOST_BYTES);
        rig_with(pages, lease, bound)
    }

    /// [`rig`], the decoder's views' let-go worker bounded at `bound`'s jobs and bytes.
    fn rig_bounded(pages: u64, bound: (usize, u64)) -> Rig {
        rig_with(pages, Arc::new(()), bound)
    }

    /// [`rig`], the decoder's guest memory held by `lease`, its views' let-go worker bounded at
    /// `bound`'s jobs and bytes.
    fn rig_with(pages: u64, lease: Lease, bound: (usize, u64)) -> Rig {
        rig_of_blocks(pages, lease, bound, 0x10_0000)
    }

    /// [`rig_with`], over a region with `blocks` bytes of blocks.
    fn rig_of_blocks(pages: u64, lease: Lease, bound: (usize, u64), blocks: u64) -> Rig {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let page = p.vm().page_size();
        let size = BLOCK + blocks + RGFX_CURSOR_SPAN;
        let region = Arc::new(Region::new(size as usize).unwrap());
        let mut dec =
            GraphicsDecoder::<FakePlatform>::with_views_let_go_bound(Arc::clone(&p), region, bound);
        let ram = GuestRam::with_range(RAM, pages * page).unwrap();
        p.fake_vm().adopt(&ram);
        let mut desc = MemoryMapDescriptor::new();
        for r in ram.ranges() {
            desc.add_range(GuestPhysicalRange {
                physical_address: r.physical_address,
                physical_length: r.physical().physical_length,
                host_address: r.host(),
            });
        }
        let map = MemoryMap::new(Arc::clone(&p), &desc).unwrap();
        dec.set_guest_memory(map, lease);
        Rig {
            p,
            device,
            ram,
            dec,
            page,
        }
    }

    fn header(r#type: u32) -> RgfxMsgHeader {
        RgfxMsgHeader {
            r#type,
            size: 0,
            seqno: 0,
        }
    }

    impl Rig {
        /// A `SURFACE_PAGES` for the block at `block` of `runs`, given as (page, pages) of guest
        /// RAM, over `length` bytes; its answer.
        pub(crate) fn pages(&mut self, block: u64, runs: &[(u64, u64)], length: u64) -> u32 {
            self.pages_cached(block, runs, length, false)
        }

        /// [`Self::pages`], the block marked `cached`.
        pub(crate) fn pages_cached(
            &mut self,
            block: u64,
            runs: &[(u64, u64)],
            length: u64,
            cached: bool,
        ) -> u32 {
            let flags = if cached { RGFX_SURFACE_PAGES_CACHED } else { 0 };
            self.pages_flagged(block, 0, runs, length, flags)
        }

        /// A `SURFACE_PAGES` for the block at `block` of context `context`, of `runs` (as
        /// [`Self::pages`]) over `length` bytes, with `flags`; its answer.
        pub(crate) fn pages_flagged(
            &mut self,
            block: u64,
            context: u32,
            runs: &[(u64, u64)],
            length: u64,
            flags: u32,
        ) -> u32 {
            self.pages_laid_out(block, context, runs, length, flags, None)
        }

        /// A `SURFACE_PAGES` for the block at `block` of `runs` (as [`Self::pages`]) over
        /// `length` bytes that asks whether it needs a device cache, with the layout `layout`; its
        /// answer.
        pub(crate) fn pages_asking(
            &mut self,
            block: u64,
            runs: &[(u64, u64)],
            length: u64,
            layout: Option<RgfxSurfacePagesLayout>,
        ) -> u32 {
            let flags = RGFX_SURFACE_PAGES_ASK_CACHE;
            self.pages_laid_out(block, 0, runs, length, flags, layout)
        }

        /// [`Self::pages_flagged`], the message carrying `layout`.
        pub(crate) fn pages_laid_out(
            &mut self,
            block: u64,
            context: u32,
            runs: &[(u64, u64)],
            length: u64,
            flags: u32,
            layout: Option<RgfxSurfacePagesLayout>,
        ) -> u32 {
            let runs: Vec<RgfxPageRun> = runs
                .iter()
                .map(|&(at, n)| RgfxPageRun {
                    address: RAM + at * self.page,
                    length: n * self.page,
                })
                .collect();
            self.pages_of_runs(block, context, &runs, length, flags, layout)
        }

        /// [`Self::pages_laid_out`] of `runs` as the message carries them, the block laid out as
        /// the kexts lay a block in place: its header's page, its hold page, whose first word is
        /// its hold word (`RGFX_SURFACE_HOLD_ROOM` before its runs, [`HOLD_AT`]), then its runs.
        pub(crate) fn pages_of_runs(
            &mut self,
            block: u64,
            context: u32,
            runs: &[RgfxPageRun],
            length: u64,
            flags: u32,
            layout: Option<RgfxSurfacePagesLayout>,
        ) -> u32 {
            let at = block + 0x2000;
            self.pages_of_runs_at(block, at, context, runs, length, flags, layout)
        }

        /// [`Self::pages_of_runs`], the message naming its runs at region offset `runs_offset`.
        #[allow(clippy::too_many_arguments)] // the message's fields
        pub(crate) fn pages_of_runs_at(
            &mut self,
            block: u64,
            runs_offset: u64,
            context: u32,
            runs: &[RgfxPageRun],
            length: u64,
            flags: u32,
            layout: Option<RgfxSurfacePagesLayout>,
        ) -> u32 {
            let m = RgfxSurfacePages {
                header: header(RGFX_CMD_SURFACE_PAGES),
                context,
                run_count: runs.len() as u32,
                block_offset: block,
                block_size: 0x3000,
                runs_offset,
                length,
            };
            (self.dec).surface_pages_laid_out(&self.device, &m, runs, flags, layout)
        }

        /// A `BUFFER_OVER_SURFACE_PAGES` of `length` bytes over the block at `block`.
        pub(crate) fn buffer(
            &mut self,
            obj_id: u64,
            block: u64,
            length: u64,
        ) -> Result<(), DecodeError> {
            let m = RgfxBufferOverSurfacePages {
                header: header(RGFX_CMD_BUFFER_OVER_SURFACE_PAGES),
                obj_id,
                block_offset: block,
                block_size: 0x1000,
                length,
                options: 0,
                reserved_34: 0,
            };
            self.dec.decode(&self.device, m.as_bytes()).unwrap()
        }

        /// The view the block at `block` has.
        pub(crate) fn view(&self, block: u64) -> Arc<SurfaceView<FakePlatform>> {
            Arc::clone(&self.dec.views_of_surfaces().by_block[&block].0)
        }

        /// The view the pages block at `block` has: its first buffer made it.
        fn private_view(&self, block: u64) -> Arc<SurfaceView<FakePlatform>> {
            let views = self.dec.views_of_surfaces();
            Arc::clone(&views.private[&block].view.as_ref().expect("no view yet").0)
        }

        /// Whether the pages block at `block` has a view.
        fn has_private_view(&self, block: u64) -> bool {
            self.dec.views_of_surfaces().private[&block].view.is_some()
        }

        /// A `BUFFER_OVER_PAGES` of `length` bytes at `offset` in the view of the pages block at
        /// `block` (of [`Self::pages_flagged`]'s size), at `gpu_address`.
        fn pages_buffer(
            &mut self,
            obj_id: u64,
            gpu_address: u64,
            block: u64,
            offset: u64,
            length: u64,
        ) -> Result<(), DecodeError> {
            self.pages_buffer_of(obj_id, gpu_address, block, offset, length, 0)
        }

        /// [`Self::pages_buffer`] of `options`.
        pub(crate) fn pages_buffer_of(
            &mut self,
            obj_id: u64,
            gpu_address: u64,
            block: u64,
            offset: u64,
            length: u64,
            options: u32,
        ) -> Result<(), DecodeError> {
            let m = RgfxBufferOverPages {
                header: header(RGFX_CMD_BUFFER_OVER_PAGES),
                obj_id,
                gpu_address,
                block_offset: block,
                block_size: 0x2000,
                offset,
                length,
                options,
                reserved_44: 0,
            };
            self.dec.decode(&self.device, m.as_bytes()).unwrap()
        }

        /// A `HEAP_OVER_PAGES` of `size` bytes over the pages block at `block` (of
        /// [`Self::pages_flagged`]'s size), at an address of its id's.
        pub(crate) fn pages_heap(
            &mut self,
            obj_id: u64,
            block: u64,
            size: u64,
        ) -> Result<(), DecodeError> {
            let m = RgfxHeapOverPages {
                header: header(RGFX_CMD_HEAP_OVER_PAGES),
                obj_id,
                gpu_address: 0x2_0000_0000 + (obj_id & 0xff) * 0x100_0000,
                block_offset: block,
                block_size: 0x2000,
                size_bytes: size,
                options: 0,
                heap_type: 1,
            };
            self.dec.decode(&self.device, m.as_bytes()).unwrap()
        }

        /// A `BUFFER_MANAGED_AT_OFFSET` of `length` bytes at `offset` in the heap `heap`, at an
        /// address of its id's.
        fn managed_at(
            &mut self,
            obj_id: u64,
            heap: u64,
            offset: u64,
            length: u64,
        ) -> Result<(), DecodeError> {
            let m = RgfxBufferManagedAtOffset {
                header: header(RGFX_CMD_BUFFER_MANAGED_AT_OFFSET),
                obj_id,
                gpu_address: 0x1_0000_0000 + (obj_id & 0xff) * 0x10_0000,
                heap_obj_id: heap,
                offset,
                length,
                options: STORAGE_MODE_MANAGED_OPTION,
                reserved_3c: 0,
            };
            self.dec.decode(&self.device, m.as_bytes()).unwrap()
        }

        /// An `OBJECT_DESTROY` of `obj_id`.
        fn destroy(&mut self, obj_id: u64) {
            let destroy = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(
                self.dec.decode(&self.device, destroy.as_bytes()).unwrap(),
                Ok(())
            );
        }

        /// The mapping teardowns of a view at `at` so far.
        fn torn_down(&self, at: usize) -> usize {
            (self.p.call_log().calls_to("mach_vm_deallocate").iter())
                .filter(|c| c.args.first() == Some(&Arg::Ptr(at)))
                .count()
        }

        /// The host's first byte of guest RAM.
        pub(crate) fn ram_base(&self) -> HostPtr {
            self.ram.ranges()[0].host()
        }

        /// The GPU address and the contents of the buffer `obj_id` names.
        fn buffer_at(&self, obj_id: u64) -> (u64, HostPtr) {
            match self.dec.object(obj_id) {
                Some(super::super::ObjHandle::Buffer(b)) => (b.gpu_address(), b.contents()),
                _ => panic!("no buffer {obj_id:#x}"),
            }
        }
    }

    /// A surface's runs, scattered and out of order in guest RAM, are one view in their order,
    /// over the guest's own pages: a buffer over the block lies over it, and over the block's
    /// part its holders map, so the block is not released while it lives
    #[test]
    fn a_surface_s_runs_are_one_view_its_buffers_lie_over() {
        let mut r = rig(8);
        let page = r.page;
        // Pages 5 and 6, then page 1.
        assert!(r.ram.write(RAM + 5 * page, b"fifth"));
        assert!(r.ram.write(RAM + page, b"first"));
        assert_eq!(r.pages(BLOCK, &[(5, 2), (1, 1)], 3 * page), RGFX_STATUS_OK);
        let view = r.view(BLOCK);
        assert_eq!(view.length(), 3 * page);
        let fake = r.p.fake_vm();
        assert_eq!(fake.read(view.base(), 5).unwrap(), b"fifth");
        assert_eq!(
            fake.read(view.base().wrapping_add(2 * page), 5).unwrap(),
            b"first"
        );
        // Writes through the view reach the guest's page.
        assert!(fake.write(view.base().wrapping_add(2 * page), b"GPU"));
        fake.sync();
        let mut got = [0u8; 3];
        assert!(r.ram.read(RAM + page, &mut got));
        assert_eq!(&got, b"GPU");

        let mark = r.p.call_log().mark();
        assert_eq!(r.buffer(10, BLOCK, 3 * page), Ok(()));
        assert_eq!(
            r.p.call_log().sels_since(mark),
            ["newBufferWithDescriptor:"]
        );
        assert!(r.dec.span_in_use(BLOCK, 0x1000));
        // Past the view, or a block with none: refused.
        assert_eq!(r.buffer(11, BLOCK, 3 * page + 1), Err(DecodeError::Refused));
        assert_eq!(
            r.buffer(12, BLOCK + 0x10000, page),
            Err(DecodeError::Refused)
        );
        // The buffer holds the view after the block's release.
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        assert_eq!(r.buffer(13, BLOCK, page), Err(DecodeError::Refused));
        assert!(
            Arc::strong_count(&view) > 2,
            "the buffer and the cache hold it"
        );
        let destroy = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id: 10,
        };
        assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        assert!(!r.dec.span_in_use(BLOCK, 0x1000));
    }

    /// Two live blocks whose runs share a page of guest RAM, as two surfaces' would where each is
    /// named to the end of its last page and the two met in one, each get a view and a buffer of
    /// their own, and the shared page is one memory under both: a write through either view is in
    /// the RAM and read through the other, and neither's write takes the other's away
    #[test]
    fn blocks_whose_runs_share_a_page_both_lie_over_it() {
        let mut r = rig(8);
        let page = r.page;
        assert_eq!(r.pages(BLOCK, &[(1, 2)], 2 * page), RGFX_STATUS_OK);
        assert_eq!(r.pages(BLOCK + 0x8000, &[(2, 2)], 2 * page), RGFX_STATUS_OK);
        let (first, second) = (r.view(BLOCK), r.view(BLOCK + 0x8000));
        assert!(!Arc::ptr_eq(&first, &second), "a view each");
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        assert_eq!(r.buffer(11, BLOCK + 0x8000, 2 * page), Ok(()));
        // The first view's second page is the second's first: the RAM's page 2.
        let fake = r.p.fake_vm();
        assert!(fake.write(first.base().wrapping_add(page), b"first"));
        assert!(fake.write(second.base().wrapping_add(8), b"second"));
        fake.sync();
        assert_eq!(fake.read(second.base(), 5).unwrap(), b"first");
        assert_eq!(
            fake.read(first.base().wrapping_add(page + 8), 6).unwrap(),
            b"second"
        );
        let mut got = [0u8; 14];
        assert!(r.ram.read(RAM + 2 * page, &mut got));
        assert_eq!(&got[..5], b"first");
        assert_eq!(&got[8..], b"second");
    }

    /// A block made again over the same runs takes the cached view, with no mapping made; past
    /// its bytes the cache lets the oldest go, held by a block or not
    #[test]
    fn a_block_over_the_same_runs_takes_the_cached_view() {
        let mut r = rig(64);
        let page = r.page;
        assert_eq!(r.pages(BLOCK, &[(3, 1), (0, 1)], 2 * page), RGFX_STATUS_OK);
        let first = r.view(BLOCK);
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages(BLOCK + 0x8000, &[(3, 1), (0, 1)], 2 * page),
            RGFX_STATUS_OK
        );
        assert!(
            r.p.call_log().sels_since(mark).is_empty(),
            "no mapping or buffer made"
        );
        assert!(Arc::ptr_eq(&first, &r.view(BLOCK + 0x8000)));
        assert_eq!(r.dec.views_of_surfaces().counts().reused, 1);
        // The same pages in another order are another view.
        assert_eq!(r.pages(BLOCK, &[(0, 1), (3, 1)], 2 * page), RGFX_STATUS_OK);
        assert!(!Arc::ptr_eq(&first, &r.view(BLOCK)));
        // Past its bytes the two oldest go from the cache, the first held by its block.
        fill_the_cache(&mut r, BLOCK, 10);
        assert_eq!(r.dec.views_of_surfaces().len().1, FILL.to_usize());
        assert_eq!(r.dec.views_of_surfaces().counts().past_bytes, 2);
        r.dec.block_released(
            &r.device,
            BLOCK + 0x8000,
            0,
            || (),
            Box::new(|| ()),
            no_raise(),
        );
        // The block's hold goes on the views' let-go worker.
        r.dec.flush_surfaces();
        assert_eq!(
            Arc::strong_count(&first),
            1,
            "only the test holds the first view"
        );
    }

    /// No cached view is let go of at a release for room, whatever room the platform answers for
    /// views' mappings: the views no block holds stay, with their mappings, until a view being
    /// made lacks the room, their age or the cache's bytes
    #[test]
    fn no_cached_view_is_let_go_of_at_a_release_for_room() {
        let mut r = rig(64);
        let page = r.page;
        r.p.fake_vm().set_view_room(Some(0));
        let block = |i: u64| BLOCK + i * 0x8000;
        let sets: [&[(u64, u64)]; 3] = [&[(6, 1), (8, 1)], &[(10, 1), (12, 1)], &[(14, 1)]];
        let mut unheld = Vec::new();
        for (at, runs) in (1u64..).map(block).zip(sets) {
            assert_eq!(
                r.pages(at, runs, runs.len().to_u64() * page),
                RGFX_STATUS_OK
            );
            unheld.push(Arc::downgrade(&r.view(at)));
            r.dec
                .block_released(&r.device, at, 0, || (), Box::new(|| ()), no_raise());
        }
        r.dec.flush_surfaces();
        assert!(unheld.iter().all(|v| v.upgrade().is_some()), "all stay");
        let views = r.dec.views_of_surfaces();
        assert_eq!(views.counts().idle_returned, 0);
        assert_eq!(views.len(), (0, 3));
    }

    /// Under a budget of views' mappings with room to spare, the cached views no block holds
    /// stay, however many mappings they hold, and a block over the same pages takes its view
    /// again with nothing mapped; once views fill the budget, a view made for a block lets the
    /// unheld ones go first, the oldest first, torn down before it is mapped in the room they
    /// gave back, and none more as it is cached; the view a block holds stays
    #[test]
    fn unheld_cached_views_give_way_to_a_block_s_view_at_the_budget() {
        use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
        let mut r = rig(64);
        let page = r.page;
        // Its address space, shared.
        let vm = r.p.fake_vm().clone();
        // The rig's own remaps, which the budget counts as Linux's counts every view's.
        vm.set_view_budget(Some(1 << 20));
        let base = (1 << 20) - vm.view_room().expect("a budget");
        // Sixteen mappings for the views.
        vm.set_view_budget(Some(base + 16));
        let block = |i: u64| BLOCK + i * 0x8000;
        // A view its block holds throughout, of two runs.
        assert_eq!(
            r.pages(block(0), &[(0, 1), (2, 1)], 2 * page),
            RGFX_STATUS_OK
        );
        let held = Arc::downgrade(&r.view(block(0)));
        // Five more of two runs each, whose blocks go: ten mappings unheld, four left.
        let runs = |i: u64| [(4 + 4 * i, 1), (6 + 4 * i, 1)];
        let mut unheld = Vec::new();
        for i in 0..5 {
            let at = block(1 + i);
            assert_eq!(r.pages(at, &runs(i), 2 * page), RGFX_STATUS_OK);
            unheld.push(Arc::downgrade(&r.view(at)));
            r.dec
                .block_released(&r.device, at, 0, || (), Box::new(|| ()), no_raise());
        }
        r.dec.flush_surfaces();
        assert!(unheld.iter().all(|v| v.upgrade().is_some()), "all stay");
        assert_eq!(vm.view_room(), Some(4));
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 0);

        // A block over the oldest's pages takes its view again, nothing mapped.
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages(block(6), &runs(0), 2 * page), RGFX_STATUS_OK);
        assert!(
            !(r.p.call_log().sels_since(mark)).contains(&"mach_vm_allocate"),
            "nothing mapped"
        );
        let again = unheld[0].upgrade().expect("cached");
        assert!(Arc::ptr_eq(&again, &r.view(block(6))));
        drop(again);

        // A view of five runs of two pages adds up to seven mappings, three past the budget, at
        // ten pages for seven, more than the unheld views' page a mapping: the two oldest unheld
        // views go, four mappings, torn down before it is mapped; none more as it is cached.
        let mark = r.p.call_log().mark();
        let five = [(40, 2), (43, 2), (46, 2), (49, 2), (52, 2)];
        assert_eq!(r.pages(block(7), &five, 10 * page), RGFX_STATUS_OK);
        r.dec.flush_surfaces();
        let sels = r.p.call_log().sels_since(mark);
        let made_at = sels.iter().position(|&s| s == "mach_vm_allocate");
        let torn_down: Vec<bool> = (sels.iter().enumerate())
            .filter(|&(_, &s)| s == "mach_vm_deallocate")
            .map(|(i, _)| Some(i) < made_at)
            .collect();
        assert_eq!(torn_down, [true, true], "two before, none after");
        assert!(held.upgrade().is_some(), "the view its block holds stays");
        assert!(unheld[0].upgrade().is_some(), "the view taken again stays");
        assert!(
            unheld[1..3].iter().all(|v| v.upgrade().is_none()),
            "the two oldest unheld views went"
        );
        assert!(
            unheld[3..].iter().all(|v| v.upgrade().is_some()),
            "the newer ones stay"
        );
        assert_eq!(vm.view_room(), Some(3));
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 2);
    }

    /// A view being made that lacks the room lets go only of unheld views with no more bytes a
    /// mapping than its own, the fewest first, whatever their age; one with fewer bytes a mapping
    /// than all of them lets none go, and is mapped another way
    #[test]
    fn room_is_made_only_of_views_with_no_more_bytes_a_mapping() {
        use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
        let mut r = rig(64);
        let page = r.page;
        let vm = r.p.fake_vm().clone();
        vm.set_view_budget(Some(1 << 20));
        let base = (1 << 20) - vm.view_room().expect("a budget");
        vm.set_view_budget(Some(base + 6));
        let block = |i: u64| BLOCK + i * 0x8000;
        // Two unheld views of two runs each: the older of four pages a run, the newer of one.
        let wide = [(0, 4), (5, 4)];
        let narrow = [(10, 1), (12, 1)];
        let mut unheld = Vec::new();
        for (i, runs) in [&wide[..], &narrow[..]].into_iter().enumerate() {
            let at = block(i.to_u64());
            let length = runs.iter().map(|&(_, pages)| pages).sum::<u64>() * page;
            assert_eq!(r.pages(at, runs, length), RGFX_STATUS_OK);
            unheld.push(Arc::downgrade(&r.view(at)));
            r.dec
                .block_released(&r.device, at, 0, || (), Box::new(|| ()), no_raise());
        }
        r.dec.flush_surfaces();
        assert_eq!(vm.view_room(), Some(2));

        // Three runs of a page, five mappings for three pages: fewer bytes a mapping than either
        // view's, so none goes. Its block keeps it.
        let thin = [(20, 1), (22, 1), (24, 1)];
        assert_eq!(r.pages(block(2), &thin, 3 * page), RGFX_STATUS_OK);
        assert!(unheld.iter().all(|v| v.upgrade().is_some()), "none went");
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 0);

        // Three runs of two pages, five mappings for six pages, two short: more bytes a mapping
        // than the newer view's page, fewer than the older's four, so the newer goes, whatever
        // their age.
        vm.set_view_budget(Some(base + 10));
        assert_eq!(vm.view_room(), Some(3));
        let mid = [(30, 2), (33, 2), (36, 2)];
        assert_eq!(r.pages(block(3), &mid, 6 * page), RGFX_STATUS_OK);
        assert!(unheld[0].upgrade().is_some(), "the older, wider view stays");
        assert!(
            unheld[1].upgrade().is_none(),
            "the newer, narrower view went"
        );
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 1);
    }

    /// A view the platform mapped through dma-bufs, past the room, holds a mapping per many runs:
    /// no view being made lets it go for room, whatever its bytes a mapping, and a block over the
    /// same pages takes it again as it is
    #[test]
    fn a_view_through_dma_bufs_is_never_let_go_of_for_room() {
        use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
        let mut r = rig(64);
        let page = r.page;
        let vm = r.p.fake_vm().clone();
        vm.set_view_budget(Some(1 << 20));
        let base = (1 << 20) - vm.view_room().expect("a budget");
        // Room for three mappings; a dma-buf holds two runs.
        vm.set_view_budget(Some(base + 3));
        vm.set_views_through(Some(2));
        let block = |i: u64| BLOCK + i * 0x8000;
        // Four runs of a page, six mappings past the room of three: through dma-bufs, two
        // mappings, then unheld.
        let through = [(0, 1), (2, 1), (4, 1), (6, 1)];
        assert_eq!(r.pages(block(0), &through, 4 * page), RGFX_STATUS_OK);
        let first = Arc::downgrade(&r.view(block(0)));
        r.dec
            .block_released(&r.device, block(0), 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        assert_eq!(vm.view_room(), Some(1));
        // Two runs of eight pages, four mappings: eight times its bytes a mapping, yet it stays.
        let wide = [(10, 8), (20, 8)];
        assert_eq!(r.pages(block(1), &wide, 16 * page), RGFX_STATUS_OK);
        assert!(first.upgrade().is_some(), "the view through dma-bufs stays");
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 0);
        // Taken again, nothing mapped.
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages(block(2), &through, 4 * page), RGFX_STATUS_OK);
        assert!(
            !(r.p.call_log().sels_since(mark)).contains(&"mach_vm_allocate"),
            "nothing mapped"
        );
        let again = first.upgrade().expect("cached");
        assert!(Arc::ptr_eq(&again, &r.view(block(2))));
    }

    /// The views of the cache's bytes, set to [`FILL`] pages while it fills: the views of `FILL`
    /// blocks at `block`, each over one page from `first` on, so every view the cache kept before
    /// them goes from it, held by a block or not; its bytes then [`CACHED_BYTES`] again.
    fn fill_the_cache(r: &mut Rig, block: u64, first: u64) {
        let page = r.page;
        r.dec
            .views_of_surfaces()
            .set_cache_bounds(FILL * page, KEPT_IMPORTS);
        for i in 0..FILL {
            assert_eq!(r.pages(block, &[(first + i, 1)], page), RGFX_STATUS_OK);
        }
        r.dec
            .views_of_surfaces()
            .set_cache_bounds(CACHED_BYTES, KEPT_IMPORTS);
    }

    /// The pages of the bytes the tests that fill the cache set ([`fill_the_cache`]), and the
    /// imports the views no block holds keep in the test of known imports
    /// (`released_pages_views_are_kept_within_the_bounds_none_of_their_imports_known`).
    const FILL: u64 = 32;

    /// A pages block's view of `runs`, at `block`, made by a buffer `obj_id` over it, that
    /// buffer destroyed and the block released, its view then cached; the view, held weakly.
    fn pages_cycle(
        r: &mut Rig,
        block: u64,
        runs: &[(u64, u64)],
        obj_id: u64,
    ) -> std::sync::Weak<SurfaceView<FakePlatform>> {
        let page = r.page;
        let length = runs.iter().map(|&(_, pages)| pages).sum::<u64>() * page;
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(block, 0, runs, length, private),
            RGFX_STATUS_OK
        );
        assert_eq!(r.pages_buffer(obj_id, 0, block, 0, page), Ok(()));
        let view = Arc::downgrade(&r.private_view(block));
        let m = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id,
        };
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        r.dec
            .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        view
    }

    /// The age's look at the decoder's views at `now`, in nanoseconds ([`SurfaceViews::age`]).
    fn age_at(r: &Rig, now: u64) -> bool {
        SurfaceViews::age(&r.dec.shared.surface_views, now)
    }

    /// The age: a cached view no block holds goes once a look finds it was unheld for
    /// [`CACHED_IDLE_FOR`] since the first look that found it so, counted and let go of on the
    /// views' let-go worker; one a pages block took again within that stays, its age started anew
    /// at the next look that finds it unheld, and goes once that one is as old
    #[test]
    fn a_cached_view_unheld_past_the_age_goes_and_one_taken_within_it_stays() {
        let mut r = rig(64);
        let taken = pages_cycle(&mut r, BLOCK, &[(1, 1), (3, 1)], 10);
        let left = pages_cycle(&mut r, BLOCK + 0x8000, &[(5, 1), (7, 1)], 11);
        let at = 1_000_000_000;
        assert!(age_at(&r, at), "both unheld from here");
        // A pages block over the first's runs takes its view, and goes.
        let again = pages_cycle(&mut r, BLOCK + 0x10000, &[(1, 1), (3, 1)], 12);
        assert!(again.ptr_eq(&taken), "taken from the cache");
        assert_eq!(r.dec.views_of_surfaces().counts().private_reused, 1);
        let five = 5_000_000_000;
        assert!(age_at(&r, at + five), "unheld again from here");
        assert!(age_at(&r, at + CACHED_IDLE_FOR - 1));
        assert_eq!(
            r.dec.views_of_surfaces().len().1,
            2,
            "none past the age yet"
        );
        assert!(
            age_at(&r, at + CACHED_IDLE_FOR),
            "the view taken again stays"
        );
        r.dec.flush_surfaces();
        assert!(left.upgrade().is_none(), "the view no block took went");
        assert!(taken.upgrade().is_some(), "the view taken again stays");
        assert_eq!(r.dec.views_of_surfaces().counts().aged, 1);
        assert!(age_at(&r, at + five + CACHED_IDLE_FOR - 1));
        assert!(
            !age_at(&r, at + five + CACHED_IDLE_FOR),
            "the cache keeps no view"
        );
        r.dec.flush_surfaces();
        assert!(taken.upgrade().is_none(), "past its age from its take");
        let views = r.dec.views_of_surfaces();
        assert_eq!((views.counts().aged, views.counts().idle_returned), (2, 0));
        assert_eq!(views.len(), (0, 0));
    }

    /// A view's mapping torn down on the views' let-go worker is timed there, from before its
    /// unmap to after, on the platform's clock: the counts carry the teardown, its nanoseconds,
    /// and, as the longest, its time with its view's bytes and runs, so a walk tells whether a
    /// long unmap of a large cached view of many runs held the host's makes and imports up
    /// (`views_let_go`, "Teardowns timed")
    #[test]
    fn a_view_s_teardown_on_the_let_go_worker_is_timed_with_its_bytes_and_runs() {
        use reims_vgpu_vulkan::core::testkit::{HeldCall, Step};
        // On an RTX 3090 a cached view of 79,248 runs was let go of 38 ms before a Private make
        // of 175.8 ms, which waited beside an import: here the unmap takes as long as that make.
        const TOOK: std::time::Duration = std::time::Duration::from_micros(175_832);
        const CODES: [&str; 5] = [
            "views-let-go-teardowns",
            "views-let-go-teardown-ns",
            "views-let-go-teardown-ns-most",
            "views-let-go-teardown-ns-most-bytes",
            "views-let-go-teardown-ns-most-runs",
        ];
        let mut r = rig(64);
        let page = r.page;
        let view = pages_cycle(&mut r, BLOCK, &[(1, 1), (3, 2), (6, 1)], 10);
        let unmap = HeldCall::new();
        r.p.script()
            .push("mach_vm_deallocate", Step::Hold(unmap.clone()));
        let before = CODES.map(crate::platform::counted);
        let at = 1_000_000_000;
        assert!(age_at(&r, at), "unheld from here");
        assert!(!age_at(&r, at + CACHED_IDLE_FOR), "past its age, it goes");
        assert!(
            unmap.reached(std::time::Duration::from_secs(10)),
            "its mapping's unmap began on the worker"
        );
        r.p.virtual_clock().advance(TOOK);
        unmap.open();
        r.dec.flush_surfaces();
        assert!(view.upgrade().is_none(), "the view went");
        let after = CODES.map(crate::platform::counted);
        let ns = u64::try_from(TOOK.as_nanos()).unwrap();
        assert_eq!(
            (after[0] - before[0], after[1] - before[1]),
            (1, ns),
            "one teardown, of the unmap's time"
        );
        assert_eq!(
            [after[2], after[3], after[4]],
            [ns, 4 * page, 3],
            "the longest, its view's bytes and runs"
        );
    }

    /// The age lets go of the views past their age a piece at a time, each piece taken out of
    /// the cache as it is handed over to the views' let-go worker, and the next only once the
    /// teardowns the one before it handed over there have gone, so what the age puts in flight
    /// never fills the worker's bound by itself: a guest's release made right after an age of
    /// more unheld views than the bound takes, as the 494 of an RTX 3090's burst were past its 256
    /// jobs (`views_let_go`, "The age's pieces"), is not deferred, and its answer comes while the
    /// age's teardowns still wait. Meanwhile the views not yet handed over stay in the cache, where
    /// a block takes one again and it no longer ages, and the cache's bytes and the worker's
    /// together stay within the cache's bound. At a bound of 16 jobs and pieces of 2 views, so
    /// that the testkit's VM, whose every call goes over every view mapped, makes the views in
    /// well under a second
    #[test]
    fn a_release_right_after_an_age_past_the_bound_is_not_deferred_behind_it() {
        use std::sync::mpsc;
        use std::time::Duration;

        use reims_vgpu_vulkan::core::testkit::{HeldCall, Step};

        use super::super::views_let_go::{DEFERRED_BYTES, DEFERRED_JOBS, piece_of};
        use crate::platform::counted;

        /// The views' let-go worker's bound: 16 jobs, and 16 pages of views.
        const BOUND: (usize, u64) = (16, 16 * MAPPING_PAGE);
        /// The most views and bytes of one piece of the age's: an eighth of that, 2 views of 2
        /// pages.
        const PIECE: (usize, u64) = piece_of(BOUND.0, BOUND.1);
        /// The views the age lets go of: over twice the jobs the bound takes, as the 494 views of
        /// the RTX 3090's burst were past its 256.
        const VIEWS: u64 = 40;
        /// The cache's views no block holds that keep their import: the latest 4, so the oldest,
        /// which the age hands over first, keep their mapping alone, as the 494's oldest did past
        /// the cache's `KEPT_IMPORTS`.
        const KEPT: u64 = 4;

        /// What a job or a release's answer holds: told as it goes.
        struct Told(mpsc::Sender<()>);
        impl Drop for Told {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }

        assert_eq!(PIECE, (2, 2 * MAPPING_PAGE));
        let mut r = rig_bounded(VIEWS + 16, BOUND);
        let page = r.page;
        assert_eq!(page, MAPPING_PAGE);
        assert_eq!(r.dec.views_let_go_bound().piece(), PIECE);
        let bound = (VIEWS + 1) * page;
        r.dec.views_of_surfaces().set_cache_bounds(bound, KEPT);
        // A block the guest releases once the age began: its view is in the cache, held.
        let released = BLOCK + 0x8000;
        assert_eq!(r.pages(released, &[(VIEWS + 1, 1)], page), RGFX_STATUS_OK);
        // The views the age lets go of: each the block's in turn, none held once it is released.
        let mut aged = Vec::new();
        for i in 0..VIEWS {
            assert_eq!(r.pages(BLOCK, &[(i, 1)], page), RGFX_STATUS_OK);
            aged.push(Arc::downgrade(&r.view(BLOCK)));
        }
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        assert_eq!(r.dec.views_of_surfaces().len().1, (VIEWS + 1) as usize);
        let at = 1_000_000_000;
        assert!(age_at(&r, at), "every view unheld from here");
        // The imports it dropped past the latest kept go first.
        r.dec.flush_surfaces();

        // The first teardown's unmap waits, as the teardowns behind it go one at a time.
        let unmap = HeldCall::new();
        r.p.script()
            .push("mach_vm_deallocate", Step::Hold(unmap.clone()));
        let codes = [DEFERRED_JOBS, DEFERRED_BYTES];
        let before = codes.map(counted);
        let reused = r.dec.views_of_surfaces().counts().reused;
        let shared = Arc::clone(&r.dec.shared);
        let (looked, look) = mpsc::channel();
        std::thread::Builder::new()
            .name("views-age-test".into())
            .spawn(move || {
                let more = SurfaceViews::age(&shared.surface_views, at + CACHED_IDLE_FOR);
                let _ = looked.send(more);
            })
            .expect("the age's thread");
        assert!(
            unmap.reached(Duration::from_secs(10)),
            "the age's first teardown began"
        );
        // A job behind the age's under its key: every teardown the age's job handed over is in.
        let (tx, behind) = mpsc::channel();
        r.dec.views_let_go().drop_later(AGED, 0, Told(tx));
        (behind.recv_timeout(Duration::from_secs(10))).expect("the age's job was let go of");

        // While the age paces: what it put in flight, and what stays in the cache.
        let (jobs, bytes) = r.dec.views_let_go_bound().held();
        let (cached, cached_bytes) = {
            let views = r.dec.views_of_surfaces();
            (views.cache.len(), views.cache.kept().bytes)
        };
        // At once a guest's release.
        let (tx, answered) = mpsc::channel();
        r.dec.block_released_keeping(
            &r.device,
            released,
            0,
            || (),
            Box::new(|| ()),
            no_raise(),
            Box::new(Told(tx)),
        );
        let deferred = r.dec.views_let_go_bound().deferred();
        let answer = answered.recv_timeout(Duration::from_secs(5));
        // A block over the newest aged view's runs, which the age has not handed over yet.
        let newest = VIEWS - 1;
        assert_eq!(
            r.pages(BLOCK + 0x10000, &[(newest, 1)], page),
            RGFX_STATUS_OK
        );
        let taken = r.dec.views_of_surfaces().counts().reused - reused;

        unmap.open();
        let more = look.recv_timeout(Duration::from_secs(30));
        r.dec.flush_surfaces();
        let after = codes.map(counted);
        assert_eq!(
            (deferred, after[0] - before[0], after[1] - before[1]),
            (0, 0, 0),
            "the release is not deferred, at either bound"
        );
        assert_eq!(
            answer,
            Ok(()),
            "its answer came while the age's teardowns wait"
        );
        assert!(
            jobs <= PIECE.0 && bytes <= PIECE.1,
            "one piece's teardowns in flight: {jobs} jobs, {bytes:#x} bytes"
        );
        assert_eq!(
            (cached, cached_bytes + bytes),
            ((VIEWS + 1) as usize - jobs, bound),
            "the views not yet handed over stay in the cache, within its bound"
        );
        assert_eq!(taken, 1, "a block took one of them again");
        assert_eq!(
            more,
            Ok(true),
            "the age's look ended, the views held cached"
        );
        let views = r.dec.views_of_surfaces();
        assert_eq!(
            views.counts().aged,
            VIEWS - 1,
            "every view but the one taken"
        );
        assert!(
            (aged.iter().zip(0..)).all(|(view, i)| view.upgrade().is_some() == (i == newest)),
            "every aged view went but the one taken"
        );
    }

    /// A cached view a block holds never ages, however long it is held; its age starts at the
    /// first look that finds it unheld, a block's take of it clears it, and it goes once a look
    /// finds it unheld for [`CACHED_IDLE_FOR`] since the first look after that take
    #[test]
    fn a_cached_view_a_block_holds_never_ages() {
        let mut r = rig(16);
        let page = r.page;
        let runs = [(0, 1), (2, 1)];
        assert_eq!(r.pages(BLOCK, &runs, 2 * page), RGFX_STATUS_OK);
        let view = Arc::downgrade(&r.view(BLOCK));
        let at = 1_000_000_000;
        assert!(age_at(&r, at));
        assert!(age_at(&r, at + 100 * CACHED_IDLE_FOR), "held, it stays");
        let release = |r: &mut Rig, block: u64| {
            r.dec
                .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
            r.dec.flush_surfaces();
        };
        release(&mut r, BLOCK);
        let unheld = at + 101 * CACHED_IDLE_FOR;
        assert!(age_at(&r, unheld), "unheld from here");
        assert!(age_at(&r, unheld + CACHED_IDLE_FOR - 1));
        // A block over the same pages takes it, and goes.
        assert_eq!(r.pages(BLOCK + 0x8000, &runs, 2 * page), RGFX_STATUS_OK);
        assert!(view.ptr_eq(&Arc::downgrade(&r.view(BLOCK + 0x8000))));
        release(&mut r, BLOCK + 0x8000);
        let again = unheld + CACHED_IDLE_FOR;
        assert!(age_at(&r, again), "taken, its age starts again here");
        assert!(age_at(&r, again + CACHED_IDLE_FOR - 1));
        assert!(view.upgrade().is_some());
        assert!(!age_at(&r, again + CACHED_IDLE_FOR), "past its age");
        r.dec.flush_surfaces();
        assert!(view.upgrade().is_none(), "let go of");
        let counts = r.dec.views_of_surfaces().counts();
        assert_eq!((counts.made, counts.reused, counts.aged), (1, 1, 1));
    }

    /// The age's timer: with no view cached no look is due; the first view cached sets one
    /// [`AGE_LOOK`] on, and each look that leaves a view in the cache the next, so a view whose
    /// block went goes [`CACHED_IDLE_FOR`] after the look that found it unheld with no view made
    /// or block released meanwhile; once the cache keeps none no look is due
    #[test]
    fn the_age_s_timer_lets_go_of_a_view_no_block_takes() {
        use std::time::Duration;
        let mut r = rig(16);
        let page = r.page;
        r.dec.start_views_age();
        assert_eq!(r.dec.views_age(), Some((None, 0)), "no view cached");
        let p = Arc::clone(&r.p);
        let clock = p.virtual_clock();
        let start = clock.elapsed_nanos();
        assert_eq!(r.pages(BLOCK, &[(0, 1)], page), RGFX_STATUS_OK);
        let view = Arc::downgrade(&r.view(BLOCK));
        assert_eq!(r.dec.views_age(), Some((Some(start + AGE_LOOK), 0)));
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        let wait = |what: &str, done: &dyn Fn() -> bool| {
            let mut looks = 0;
            while !done() {
                looks += 1;
                assert!(looks < 20_000, "{what} within 20 s");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        clock.advance(Duration::from_nanos(AGE_LOOK));
        wait("the first look", &|| {
            r.dec.views_age().is_some_and(|(_, looks)| looks == 1)
        });
        assert!(view.upgrade().is_some(), "unheld from the first look");
        clock.advance(Duration::from_nanos(CACHED_IDLE_FOR));
        wait("the view's let-go", &|| {
            r.dec.views_of_surfaces().counts().aged == 1
        });
        wait("no look due", &|| r.dec.views_age() == Some((None, 2)));
        r.dec.flush_surfaces();
        assert!(view.upgrade().is_none(), "let go of");
        assert_eq!(r.dec.views_of_surfaces().len(), (0, 0));
    }

    /// A block asking whether it needs a device cache whose view the platform has no room for,
    /// with no unheld cached view to let go of, is answered `RGFX_STATUS_CACHE` with no view
    /// mapped and the device not asked, counted apart, and its cached `SURFACE_PAGES` then gets
    /// a device cache; with room, a block asking takes the device's answer as before
    #[test]
    fn a_block_asking_with_no_room_for_its_view_is_answered_a_cache() {
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        let world = Arc::clone(r.p.world());
        let layout = one_plane(page, page - 16, 2);
        let runs: [&[(u64, u64)]; 2] = [&[(1, 1), (3, 1)], &[(5, 1), (7, 1)]];

        // Room for the four mappings a view of two runs adds: in place.
        r.p.fake_vm().set_view_room(Some(4));
        assert_eq!(
            r.pages_asking(BLOCK, runs[0], 2 * page, Some(layout)),
            RGFX_STATUS_OK
        );
        assert!(r.dec.views_of_surfaces().view(BLOCK).is_some());
        assert_eq!(world.surface_pages_asked().len(), 1);

        // Room for three, and the one view its block holds: a cache, nothing mapped or asked.
        r.p.fake_vm().set_view_room(Some(3));
        let second = BLOCK + 0x8000;
        let made = r.dec.views_of_surfaces().counts().made;
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_asking(second, runs[1], 2 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        let sels = r.p.call_log().sels_since(mark);
        assert!(
            !sels.contains(&"mach_vm_allocate"),
            "no view mapped: {sels:?}"
        );
        assert!(r.dec.views_of_surfaces().view(second).is_none());
        assert!(r.dec.views_of_surfaces().view(BLOCK).is_some());
        assert_eq!(r.dec.views_of_surfaces().counts().made, made);
        assert_eq!(world.surface_pages_asked().len(), 1, "the device not asked");
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!((c.asked_in_place, c.asked_cache, c.asked_room), (1, 1, 1));

        // Its cached SURFACE_PAGES gets a device cache.
        assert_eq!(
            r.pages_cached(second, runs[1], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().has(second));
    }

    /// Where the platform has too little room for a new view's mappings, cached views no block
    /// holds, each with no more bytes a mapping than the new view, go before it is made, until
    /// the mappings they hold cover what it lacks: the fewest bytes a mapping first, then among
    /// equals those whose mapping no device's import holds, the oldest first, torn down at once;
    /// then one a device's import holds, torn down on that device's thread before the new view is
    /// mapped. A view its block holds stays, however old. Where the unheld views hold too few
    /// mappings to cover it (a view the platform mapped another way holds fewer than its runs),
    /// none goes, and the view is made all the same, as the platform maps it. A pages block's view
    /// makes room alike
    #[test]
    fn a_view_short_of_room_lets_unheld_cached_views_go_by_the_mappings_they_hold() {
        let mut r = rig(64);
        let page = r.page;
        let block = |i: u64| BLOCK + i * 0x8000;
        // The oldest, of three runs, its block held throughout.
        assert_eq!(
            r.pages(block(0), &[(0, 1), (2, 1), (4, 1)], 3 * page),
            RGFX_STATUS_OK
        );
        let held = Arc::downgrade(&r.view(block(0)));
        // Three more, of two runs each, whose blocks go: the first two pages a mapping, the
        // others one.
        let sets: [&[(u64, u64)]; 3] =
            [&[(6, 2), (9, 2)], &[(12, 1), (14, 1)], &[(16, 1), (18, 1)]];
        let mut unheld = Vec::new();
        for (at, runs) in (1u64..).map(block).zip(sets) {
            let pages: u64 = runs.iter().map(|&(_, n)| n).sum();
            assert_eq!(r.pages(at, runs, pages * page), RGFX_STATUS_OK);
            unheld.push(Arc::downgrade(&r.view(at)));
            r.dec
                .block_released(&r.device, at, 0, || (), Box::new(|| ()), no_raise());
        }
        // The oldest unheld view's memory, held by a device that lets go of it on a thread of
        // its own a little after the view's life ends, as a CUDA registration's reaper does.
        let memory = unheld[0]
            .upgrade()
            .and_then(|v| v.memory())
            .expect("a view's memory");
        let threads = r.p.threads().handle();
        memory.identity().when_gone(move || {
            reims_vgpu_vulkan::core::rt::spawn_named(
                &*threads,
                "reims-vgpu.test",
                512 * 1024,
                Box::new(()),
                move || {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    drop(memory);
                },
            );
        });
        // The blocks' holds go on the views' let-go worker.
        r.dec.flush_surfaces();
        assert!(unheld.iter().all(|v| v.upgrade().is_some()), "cached");
        // The teardowns since `mark`, and whether each came before the next view was mapped.
        let torn_down = |r: &Rig, mark: u64| {
            let sels = r.p.call_log().sels_since(mark);
            let made_at = sels.iter().position(|&s| s == "mach_vm_allocate");
            (sels.iter().enumerate())
                .filter(|&(_, &s)| s == "mach_vm_deallocate")
                .map(|(i, _)| Some(i) < made_at)
                .collect::<Vec<_>>()
        };

        // A view of three runs of two pages adds up to five mappings, 1.2 pages each, with room
        // for two: the two unheld views no device holds, a page a mapping, go, four mappings,
        // torn down before the view is mapped; the oldest, whose mapping a device holds, two
        // pages a mapping, stays.
        r.p.fake_vm().set_view_room(Some(2));
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages(block(4), &[(20, 2), (23, 2), (26, 2)], 6 * page),
            RGFX_STATUS_OK
        );
        assert!(held.upgrade().is_some(), "the view its block holds stays");
        assert!(
            unheld[1..].iter().all(|v| v.upgrade().is_none()),
            "the unheld views no device holds went"
        );
        assert!(
            unheld[0].upgrade().is_some(),
            "the one a device holds stays"
        );
        assert_eq!(torn_down(&r, mark), [true, true]);
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 2);

        // No room at all, a view of one run of six pages three mappings short, two pages each:
        // the view of block 4, unheld since, two pages a mapping like the one a device holds,
        // goes first, as nothing else holds it, and covers it alone.
        r.dec
            .block_released(&r.device, block(4), 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        r.p.fake_vm().set_view_room(Some(0));
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages(block(5), &[(30, 6)], 6 * page), RGFX_STATUS_OK);
        assert!(held.upgrade().is_some(), "the view its block holds stays");
        assert!(
            unheld[0].upgrade().is_some(),
            "the one a device holds stays"
        );
        assert_eq!(torn_down(&r, mark), [true]);
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 3);

        // A pages block's view of one run of 18 pages, three short again, six pages a mapping:
        // the one a device holds, two mappings of two pages, and the view of block 5, one of
        // six, go, the first's mapping torn down on the device's thread before the view is
        // mapped.
        let last = Arc::downgrade(&r.view(block(5)));
        r.dec
            .block_released(&r.device, block(5), 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        let pages = block(6);
        assert_eq!(
            r.pages_flagged(pages, 0, &[(40, 18)], 18 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_buffer(10, 0x1_0000_0000, pages, 0, 18 * page),
            Ok(())
        );
        assert!(r.has_private_view(pages));
        assert!(last.upgrade().is_none(), "the unheld view went");
        assert!(unheld[0].upgrade().is_none(), "the one a device held went");
        assert!(held.upgrade().is_some(), "the view its block holds stays");
        assert_eq!(torn_down(&r, mark), [true, true]);
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 5);

        // An unheld view of three runs mapped another way, holding one mapping: too few for
        // the three a view of one run lacks, so it stays, and the view is made.
        assert_eq!(
            r.pages(block(7), &[(58, 1), (60, 1), (62, 1)], 3 * page),
            RGFX_STATUS_OK
        );
        let other = r.view(block(7));
        r.p.fake_vm().set_view_mappings(other.base(), Some(1));
        let other = Arc::downgrade(&other);
        r.dec
            .block_released(&r.device, block(7), 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages(block(8), &[(63, 1)], page), RGFX_STATUS_OK);
        assert!(
            other.upgrade().is_some(),
            "the view mapped another way stays"
        );
        assert!(r.dec.views_of_surfaces().view(block(8)).is_some());
        assert_eq!(torn_down(&r, mark), Vec::<bool>::new());
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 5);
    }

    /// A surface of one plane of `rows` rows of `row_bytes` texel bytes `bytes_per_row` apart.
    pub(crate) fn one_plane(
        bytes_per_row: u64,
        row_bytes: u64,
        rows: u64,
    ) -> RgfxSurfacePagesLayout {
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 1,
            ..Default::default()
        };
        layout.planes[0] = RgfxSurfacePlaneLayout {
            offset: 0,
            bytes_per_row,
            row_bytes,
            rows,
        };
        layout
    }

    /// A block in place that asks whether it needs a device cache, on a host whose GPU shares the
    /// CPU's memory, takes the device's answer for its view and its planes. Where the device
    /// answers that every texture over them lies in place, or that its verdict is pending, the
    /// block keeps its view in place with no cache, as a block that asks nothing does, and its
    /// buffers lie over the pages. Where it answers no, the block is answered `RGFX_STATUS_CACHE`
    /// and keeps no view, the view staying in the cache of views; the block's cached
    /// `SURFACE_PAGES` that follows takes that view, mapping nothing again, and gets a device
    /// cache, which its buffers are. A layout that does not lie in the surface's bytes, an ask
    /// with no layout, or an ask of a cached block, is refused and makes nothing
    #[test]
    fn a_block_asking_for_a_device_cache_takes_the_devices_answer() {
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        let world = Arc::clone(r.p.world());
        let layout = one_plane(page, page - 16, 2);
        let planes = vec![PagesPlane {
            offset: 0,
            bytes_per_row: page,
            row_bytes: page - 16,
            rows: 2,
        }];

        // In place: a view, no cache, and the buffers over the pages.
        let made = r.dec.views_of_surfaces().counts().made;
        assert_eq!(
            r.pages_asking(BLOCK, &[(1, 2)], 2 * page, Some(layout)),
            RGFX_STATUS_OK
        );
        assert_eq!(world.surface_pages_asked(), vec![planes.clone()]);
        assert!(r.dec.views_of_surfaces().view(BLOCK).is_some());
        assert!(!r.dec.caches().has(BLOCK));
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        assert_eq!(r.buffer_at(10).1, r.view(BLOCK).base(), "over the pages");

        // A verdict not known yet: in place too, counted apart.
        let second = BLOCK + 0x8000;
        world.answer_surface_pages(PagesInPlace::Pending);
        assert_eq!(
            r.pages_asking(second, &[(3, 2)], 2 * page, Some(layout)),
            RGFX_STATUS_OK
        );
        assert!(r.dec.views_of_surfaces().view(second).is_some());
        assert!(!r.dec.caches().has(second));

        // Not in place: answered a cache, with no view of its own; its cached SURFACE_PAGES
        // takes the view made for the ask.
        let third = BLOCK + 0x10000;
        world.answer_surface_pages(PagesInPlace::No("the rows end inside a line".into()));
        assert_eq!(
            r.pages_asking(third, &[(5, 2)], 2 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        assert!(r.dec.views_of_surfaces().view(third).is_none());
        assert!(!r.dec.caches().has(third));
        assert_eq!(r.dec.views_of_surfaces().counts().made, made + 3);
        assert_eq!(
            r.pages_cached(third, &[(5, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.dec.views_of_surfaces().counts().made,
            made + 3,
            "the cached block takes the ask's view"
        );
        assert!(r.dec.caches().has(third));
        let mark = r.p.call_log().mark();
        assert_eq!(r.buffer(11, third, 2 * page), Ok(()));
        assert!(
            r.p.call_log().sels_since(mark).is_empty(),
            "no buffer made: it is the cache"
        );
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!(
            (c.asked_in_place, c.asked_pending, c.asked_cache),
            (1, 1, 1)
        );

        // Refused, nothing made or asked.
        world.answer_surface_pages(PagesInPlace::Yes);
        let asked = world.surface_pages_asked().len();
        let fourth = BLOCK + 0x18000;
        let past = one_plane(page, page, 3);
        let none = one_plane(page, 0, 2);
        for layout in [Some(past), Some(none), None] {
            assert_eq!(
                r.pages_asking(fourth, &[(7, 2)], 2 * page, layout),
                RGFX_STATUS_INVALID_ARGUMENT
            );
        }
        let flags = RGFX_SURFACE_PAGES_ASK_CACHE | RGFX_SURFACE_PAGES_CACHED;
        assert_eq!(
            r.pages_flagged(fourth, 0, &[(7, 2)], 2 * page, flags),
            RGFX_STATUS_INVALID_ARGUMENT
        );
        assert!(r.dec.views_of_surfaces().view(fourth).is_none());
        assert!(!r.dec.caches().has(fourth));
        assert_eq!(world.surface_pages_asked().len(), asked);
    }

    /// Where the device answers, before any view of a block's pages, that textures over them
    /// would lie in place over no buffer of them, a block that asks whether it needs a device
    /// cache is answered `RGFX_STATUS_CACHE` with no view made and nothing asked over one,
    /// counted as answered a cache, its layout kept for its cached `SURFACE_PAGES`, which gets a
    /// device cache. An ask whose runs fail a view's checks is refused as before. Where the device
    /// leaves it to the view, the block is asked over its view and kept in place where the device
    /// answers so, as before
    #[test]
    #[allow(clippy::single_range_in_vec_init)] // pages of one run
    fn a_block_in_place_over_no_buffer_is_answered_a_cache_with_no_view() {
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        let world = Arc::clone(r.p.world());
        let layout = one_plane(page, page - 16, 2);
        let planes = vec![PagesPlane {
            offset: 0,
            bytes_per_row: page,
            row_bytes: page - 16,
            rows: 2,
        }];
        world.answer_surface_pages(PagesInPlace::Yes);
        world.answer_surface_pages_unmade(Some("no import's rows lie on its lines".into()));

        let made = r.dec.views_of_surfaces().counts().made;
        assert_eq!(
            r.pages_asking(BLOCK, &[(1, 2)], 2 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        {
            let mut views = r.dec.views_of_surfaces();
            assert_eq!(views.counts().made, made, "no view made");
            assert_eq!(views.counts().asked_cache, 1);
            assert!(views.view(BLOCK).is_none());
            let kept = views.take_layout(BLOCK);
            assert_eq!(kept.as_ref(), Some(&planes), "the layout, for the cache");
            views.laid_out(BLOCK, planes.clone());
        }
        assert!(
            world.surface_pages_asked().is_empty(),
            "nothing asked over a view"
        );
        let host = r.ram.host_addr(RAM + page).unwrap().addr().to_u64();
        assert_eq!(
            world.surface_pages_unmade_asked(),
            [vec![host..host + 2 * page]],
            "asked of the pages a view would map, in the guest RAM's mapping"
        );
        assert!(!r.dec.caches().has(BLOCK));
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().has(BLOCK));
        assert!(
            r.dec.views_of_surfaces().take_layout(BLOCK).is_none(),
            "taken by the cache"
        );

        // Runs past guest RAM: refused, as the view's path refuses them.
        let second = BLOCK + 0x8000;
        assert_eq!(
            r.pages_asking(second, &[(100, 2)], 2 * page, Some(layout)),
            RGFX_STATUS_REFUSED
        );
        assert_eq!(r.dec.views_of_surfaces().counts().asked_cache, 1);

        // Left to the view: asked over it, and in place.
        world.answer_surface_pages_unmade(None);
        let third = BLOCK + 0x10000;
        assert_eq!(
            r.pages_asking(third, &[(5, 2)], 2 * page, Some(layout)),
            RGFX_STATUS_OK
        );
        assert_eq!(world.surface_pages_asked(), vec![planes]);
        assert!(r.dec.views_of_surfaces().view(third).is_some());
        assert!(!r.dec.caches().has(third));
    }

    /// Runs that are not whole pages, that do not sum to the surface's length, or that lie
    /// outside guest RAM make no view, are refused, and are counted
    #[test]
    fn bad_runs_make_no_view() {
        let mut r = rig(8);
        let page = r.page;
        assert_eq!(r.pages(BLOCK, &[], 0), RGFX_STATUS_REFUSED);
        assert_eq!(r.pages(BLOCK, &[(1, 1)], 2 * page), RGFX_STATUS_REFUSED);
        assert_eq!(r.pages(BLOCK, &[(100, 1)], page), RGFX_STATUS_REFUSED);
        let runs = [RgfxPageRun {
            address: RAM + 0x800,
            length: page,
        }];
        let m = RgfxSurfacePages {
            header: header(RGFX_CMD_SURFACE_PAGES),
            run_count: 1,
            block_offset: BLOCK,
            block_size: 0x2000,
            runs_offset: BLOCK + 0x1000,
            length: page,
            ..RgfxSurfacePages::default()
        };
        assert_eq!(
            r.dec.surface_pages(&r.device, &m, &runs, 0),
            RGFX_STATUS_REFUSED
        );
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!((c.made, c.bad_runs, c.not_mapped), (0, 3, 1));
        assert_eq!(r.buffer(10, BLOCK, page), Err(DecodeError::Refused));
        // A good one after them has its view.
        assert_eq!(r.pages(BLOCK, &[(1, 1)], page), RGFX_STATUS_OK);
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
    }

    /// What may be the last hold of a view's import or mapping goes on the views' let-go worker:
    /// a buffer over the view at its `OBJECT_DESTROY` and the block's own hold at its
    /// `BLOCK_RELEASE`; and, as the surface worker makes the views, the cache's as it leaves the
    /// cache
    #[test]
    fn a_view_s_last_holds_go_on_the_worker() {
        let mut r = rig(64);
        let page = r.page;
        assert_eq!(r.pages(BLOCK, &[(1, 1)], page), RGFX_STATUS_OK);
        let view = r.view(BLOCK);
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        let held = Arc::strong_count(&view);
        r.dec.views_let_go().hold();
        let destroy = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id: 10,
        };
        assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        assert!(
            !r.dec.span_in_use(BLOCK, 0x1000),
            "the object is gone at once"
        );
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        assert_eq!(
            Arc::strong_count(&view),
            held,
            "its holds wait for the worker"
        );
        r.dec.views_let_go().release();
        r.dec.flush_surfaces();
        assert_eq!(
            Arc::strong_count(&view),
            held - 2,
            "the buffer's and the block's holds went there"
        );
        fill_the_cache(&mut r, BLOCK + 0x8000, 10);
        assert_eq!(Arc::strong_count(&view), 1, "the cache let it go");
    }

    /// A `SURFACE_PAGES` handed over during a burst of views let go of is carried out without
    /// waiting for them: the released blocks' views go on the views' let-go worker, off the
    /// surface worker's threads. A guest that releases a pass's blocks hands over a burst of
    /// let-gos at once, each of which may free a view's import and unmap its runs; on the surface
    /// worker's four threads the next `SURFACE_PAGES` waited for a thread behind them, up to 98 ms
    /// on an Iris Xe under a compute benchmark
    #[test]
    fn a_pages_job_handed_over_during_a_let_go_burst_does_not_wait_for_it() {
        use super::super::worker::POOL_THREADS;
        let mut r = rig(64);
        let page = r.page;
        let burst = 2 * POOL_THREADS as u64;
        let blocks: Vec<u64> = (1..=burst).map(|i| BLOCK + 0x8000 * i).collect();
        let mut views = Vec::new();
        for (&block, at) in blocks.iter().zip(10..) {
            assert_eq!(r.pages(block, &[(at, 1)], page), RGFX_STATUS_OK);
            views.push(r.view(block));
        }
        let held: Vec<usize> = views.iter().map(Arc::strong_count).collect();
        let hits = r.dec.surface_worker().cap_hits();
        r.dec.views_let_go().hold();
        for &block in &blocks {
            r.dec
                .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
        }
        assert!(
            r.dec.views_let_go().cap_hits() > 0,
            "the burst outnumbers the let-go worker's threads"
        );
        let (tx, rx) = std::sync::mpsc::channel();
        r.dec.hand_off_surface_pages(BLOCK, move |settle| {
            let _ = tx.send(());
            drop(settle);
            None
        });
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("the SURFACE_PAGES is carried out while the burst waits");
        assert_eq!(
            r.dec.surface_worker().cap_hits(),
            hits,
            "it waited for no thread of the surface worker"
        );
        let now: Vec<usize> = views.iter().map(Arc::strong_count).collect();
        assert_eq!(now, held, "the blocks' holds still wait to go");
        r.dec.views_let_go().release();
        r.dec.flush_surfaces();
        let after: Vec<usize> = views.iter().map(Arc::strong_count).collect();
        let less: Vec<usize> = held.iter().map(|h| h - 1).collect();
        assert_eq!(after, less, "each block's hold went there");
    }

    /// At the views' let-go worker's bound a block's release on ring 0 is deferred, and ring 0
    /// goes on: later `SURFACE_PAGES`, of another block's pages and of the released block's own,
    /// are carried out and answered while the release's answer is held, and the release is let
    /// go of, and its answer let go, once a job makes room. Nothing on ring 0's thread waits for
    /// the worker: here the bound's jobs are mappings' teardowns, which never wait, and the
    /// worker runs none until the end
    #[test]
    fn at_the_let_go_bound_a_release_is_deferred_and_later_messages_are_carried_out() {
        use std::sync::mpsc;

        use super::super::views_let_go::{DEFERRED_BYTES, DEFERRED_JOBS};
        use crate::platform::counted;

        /// The release's answer's hold: told as it goes.
        struct Answer(mpsc::Sender<()>);
        impl Drop for Answer {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }

        let mut r = rig(64);
        let page = r.page;
        assert_eq!(r.pages(BLOCK, &[(1, 1)], page), RGFX_STATUS_OK);
        let before = [DEFERRED_JOBS, DEFERRED_BYTES].map(counted);
        r.dec.views_let_go().hold();
        for i in 0..MOST_WAITING as u64 {
            (r.dec.views_let_go_bound()).drop_from_release(TEARDOWN, i, (0, 0), ());
        }
        let (tx, answered) = mpsc::channel();
        r.dec.block_released_keeping(
            &r.device,
            BLOCK,
            0,
            || (),
            Box::new(|| ()),
            no_raise(),
            Box::new(Answer(tx)),
        );
        assert_eq!(
            r.dec.views_let_go_bound().deferred(),
            1,
            "the release is deferred, and ring 0 went on"
        );
        assert_eq!(
            r.pages(BLOCK + 0x8000, &[(2, 1)], page),
            RGFX_STATUS_OK,
            "another block's SURFACE_PAGES is carried out"
        );
        assert_eq!(
            r.pages(BLOCK + 0x10000, &[(1, 1)], page),
            RGFX_STATUS_OK,
            "and one over the released block's pages"
        );
        assert_eq!(
            answered.try_recv(),
            Err(mpsc::TryRecvError::Empty),
            "the release's answer is held"
        );
        r.dec.views_let_go().release();
        answered
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the release is let go of once a job made room");
        r.dec.flush_surfaces();
        assert_eq!(r.dec.views_let_go_bound().deferred(), 0);
        let after = [DEFERRED_JOBS, DEFERRED_BYTES].map(counted);
        assert_eq!(
            (after[0] - before[0], after[1] - before[1]),
            (1, 0),
            "deferred once, at the jobs' bound"
        );
    }

    /// A view's host view, which a device that pins a pointer's pages registers (CUDA's
    /// registration of a guest buffer), holds the view's pages as they are mapped while it lives
    /// (`reims_vgpu_vulkan::os::hold_mappings`), so no fold of the views maps them through a
    /// dma-buf under the registration, and lets go of them as it goes
    #[test]
    #[cfg(target_os = "linux")]
    fn a_view_s_host_view_holds_its_pages_as_mapped_while_it_lives() {
        let mut r = rig(64);
        let page = r.page;
        assert_eq!(r.pages(BLOCK, &[(1, 1)], page), RGFX_STATUS_OK);
        let view = r.view(BLOCK);
        let memory = view.memory().expect("a view's memory");
        let host = memory.host_view().expect("the view's host view");
        let (first, size) = (host.first, host.size.to_u64());
        assert!(
            reims_vgpu_vulkan::os::mappings_held(first, size),
            "the host view holds its pages"
        );
        drop(host);
        assert!(
            !reims_vgpu_vulkan::os::mappings_held(first, size),
            "let go of with the host view"
        );
    }

    /// A device's hold of a view's memory keeps the view's mapping past the view: the view's
    /// identity ends as the view goes, which tells a device to let go of what it made of the
    /// memory (a CUDA registration of its pages), and the mapping is torn down only once the
    /// device's hold goes too, after the device let go, so the pages a registration pinned are
    /// still mapped when it is undone.
    #[test]
    fn a_view_s_mapping_outlives_it_while_a_device_holds_its_memory() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut r = rig(64);
        let page = r.page;
        assert_eq!(r.pages(BLOCK, &[(1, 1)], page), RGFX_STATUS_OK);
        let view = r.view(BLOCK);
        let at = view.base().addr();
        let memory = view.memory().expect("a view's memory");
        let identity = memory.identity();
        let gone = Arc::new(AtomicBool::new(false));
        identity.when_gone({
            let gone = Arc::clone(&gone);
            move || gone.store(true, Ordering::SeqCst)
        });
        let host = memory.host_view().expect("the view's host view");
        assert_eq!(
            (host.first.as_ptr().addr(), host.size, host.offset),
            (at, page.to_usize(), 0)
        );
        assert_eq!(memory.length(), page.to_usize());
        drop((view, memory));
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        fill_the_cache(&mut r, BLOCK + 0x8000, 10);
        r.dec.flush_surfaces();
        assert!(
            gone.load(Ordering::SeqCst),
            "the view went, its identity with it"
        );
        assert!(!identity.is_live());
        let torn_down = || {
            (r.p.call_log().calls_to("mach_vm_deallocate").iter())
                .filter(|c| c.args.first() == Some(&Arg::Ptr(at)))
                .count()
        };
        assert_eq!(torn_down(), 0, "the device's hold keeps the mapping");
        drop(host);
        r.dec.flush_surfaces();
        assert_eq!(torn_down(), 1, "torn down on the worker once the hold went");
    }

    /// A destroy that gives back a name the guest picked lets go of its object at once, though the
    /// block it lies over has a view and the views' let-go worker is held: a texture over the
    /// view's buffer (its resource id) and a buffer over the block's host memory (its GPU address),
    /// which the guest's next create may take at once. The view's buffer waits for the worker
    #[test]
    fn a_destroy_that_gives_back_a_guest_s_name_waits_for_no_worker() {
        let mut r = rig(64);
        let page = r.page;
        let world = Arc::clone(r.p.world());
        r.dec.hold_resource_ids(0, 1);
        assert_eq!(r.pages(BLOCK, &[(1, 1)], page), RGFX_STATUS_OK);
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        r.dec.views_let_go().hold();
        let send = |r: &mut Rig, bytes: &[u8]| r.dec.decode(&r.device, bytes).unwrap();
        let destroy = |obj_id| RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id,
        };
        let texture = |obj_id| RgfxTextureFromBuffer {
            header: header(RGFX_CMD_TEXTURE_FROM_BUFFER),
            obj_id,
            resource_id: 0x41,
            buffer_obj_id: 10,
            offset: 0,
            bytes_per_row: 64 * 4,
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: 64,
                height: 16,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1,
                ..RgfxTextureDescriptor::default()
            },
        };
        const PIN: u64 = 0x1_0000_0000;
        let host_memory = |obj_id| RgfxBufferOverHostMemory {
            header: header(RGFX_CMD_BUFFER_OVER_HOST_MEMORY),
            obj_id,
            gpu_address: PIN,
            region_offset: BLOCK,
            length: page,
            ..RgfxBufferOverHostMemory::default()
        };
        let textures = world.live("MTLTexture").len();
        assert_eq!(send(&mut r, texture(11).as_bytes()), Ok(()));
        assert_eq!(world.live("MTLTexture").len(), textures + 1);
        assert_eq!(send(&mut r, destroy(11).as_bytes()), Ok(()));
        assert_eq!(
            world.live("MTLTexture").len(),
            textures,
            "the texture went at once"
        );
        assert_eq!(
            send(&mut r, texture(12).as_bytes()),
            Ok(()),
            "at the same resource id"
        );
        let buffers = world.live("MTLBuffer").len();
        assert_eq!(send(&mut r, host_memory(13).as_bytes()), Ok(()));
        assert_eq!(world.live("MTLBuffer").len(), buffers + 1);
        assert_eq!(send(&mut r, destroy(13).as_bytes()), Ok(()));
        assert_eq!(
            world.live("MTLBuffer").len(),
            buffers,
            "the buffer went at once"
        );
        assert_eq!(
            send(&mut r, host_memory(14).as_bytes()),
            Ok(()),
            "at the same address"
        );
        assert_eq!(send(&mut r, destroy(12).as_bytes()), Ok(()));
        let buffers = world.live("MTLBuffer").len();
        assert_eq!(send(&mut r, destroy(10).as_bytes()), Ok(()));
        assert_eq!(
            world.live("MTLBuffer").len(),
            buffers,
            "the view's buffer waits"
        );
        r.dec.views_let_go().release();
        r.dec.flush_surfaces();
        assert_eq!(world.live("MTLBuffer").len(), buffers - 1);
    }

    /// A view's mapping goes on the views' let-go worker wherever its last hold goes: a texture
    /// over a surface's buffer and a pages block's buffer, each the last hold of its view once the
    /// buffer, the blocks and the cache let theirs go, are let go of at once at their
    /// `OBJECT_DESTROY`, on ring 0's thread, and the views' mappings wait for the worker
    #[test]
    fn a_view_s_mapping_goes_on_the_worker_from_a_destroy_on_ring_0() {
        let mut r = rig(64);
        let page = r.page;
        let world = Arc::clone(r.p.world());
        r.dec.hold_resource_ids(0, 1);
        let send = |r: &mut Rig, bytes: &[u8]| r.dec.decode(&r.device, bytes).unwrap();
        let destroy = |obj_id| RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id,
        };
        // A surface's view, a buffer over it and a texture over the buffer.
        assert_eq!(r.pages(BLOCK, &[(1, 1)], page), RGFX_STATUS_OK);
        let surface = Arc::downgrade(&r.view(BLOCK));
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        let texture = RgfxTextureFromBuffer {
            header: header(RGFX_CMD_TEXTURE_FROM_BUFFER),
            obj_id: 11,
            resource_id: 0x41,
            buffer_obj_id: 10,
            offset: 0,
            bytes_per_row: 64 * 4,
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: 64,
                height: 16,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1,
                ..RgfxTextureDescriptor::default()
            },
        };
        assert_eq!(send(&mut r, texture.as_bytes()), Ok(()));
        // A pages block's view, which its buffer made.
        const PAGES: u64 = BLOCK + 0x8000;
        assert_eq!(
            r.pages_flagged(PAGES, 0, &[(3, 1)], page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        assert_eq!(r.pages_buffer(20, 0x1_0000_0000, PAGES, 0, page), Ok(()));
        let private = Arc::downgrade(&r.private_view(PAGES));
        // Every other hold goes: the surface's buffer, both blocks, and the cache's.
        assert_eq!(send(&mut r, destroy(10).as_bytes()), Ok(()));
        for block in [BLOCK, PAGES] {
            r.dec
                .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
        }
        fill_the_cache(&mut r, BLOCK + 0x10000, 10);
        r.dec.flush_surfaces();
        let bases = [&surface, &private].map(|v| v.upgrade().expect("the view lives").base());
        assert_eq!(
            surface.strong_count(),
            1,
            "the texture's buffer alone holds it"
        );
        assert_eq!(
            private.strong_count(),
            1,
            "the pages block's buffer alone holds it"
        );
        let unmaps = |r: &Rig, mark| -> Vec<usize> {
            (r.p.call_log().since(mark).iter())
                .filter(|c| c.sel == "mach_vm_deallocate")
                .filter_map(|c| match c.args[0] {
                    Arg::Ptr(at) => Some(at),
                    _ => None,
                })
                .filter(|&at| bases.iter().any(|b| b.addr() == at))
                .collect()
        };
        r.dec.views_let_go().hold();
        let mark = r.p.call_log().mark();
        let (textures, buffers) = (
            world.live("MTLTexture").len(),
            world.live("MTLBuffer").len(),
        );
        assert_eq!(send(&mut r, destroy(11).as_bytes()), Ok(()));
        assert_eq!(send(&mut r, destroy(20).as_bytes()), Ok(()));
        assert_eq!(
            world.live("MTLTexture").len(),
            textures - 1,
            "the texture went at once"
        );
        assert_eq!(
            world.live("MTLBuffer").len(),
            buffers - 2,
            "so did both buffers"
        );
        assert_eq!((surface.strong_count(), private.strong_count()), (0, 0));
        assert!(
            unmaps(&r, mark).is_empty(),
            "the mappings wait for the worker"
        );
        r.dec.views_let_go().release();
        r.dec.flush_surfaces();
        let mut unmapped = unmaps(&r, mark);
        unmapped.sort_unstable();
        let mut want = bases.map(|b| b.addr());
        want.sort_unstable();
        assert_eq!(unmapped, want, "each view's mapping went on the worker");
    }

    /// A block named again, or released and its offset given to another surface, lies over its
    /// new runs' view from then on, never over the view of the pages it named before; a buffer
    /// made before keeps the view it was made over
    #[test]
    fn a_block_named_again_never_lies_over_its_old_view() {
        let mut r = rig(16);
        let page = r.page;
        assert!(r.ram.write(RAM + page, b"old"));
        assert!(r.ram.write(RAM + 2 * page, b"new"));
        let p = Arc::clone(&r.p);
        let fake = p.fake_vm();
        assert_eq!(r.pages(BLOCK, &[(1, 1)], page), RGFX_STATUS_OK);
        let old = r.view(BLOCK);
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        // Named again, over other pages.
        assert_eq!(r.pages(BLOCK, &[(2, 1)], page), RGFX_STATUS_OK);
        let new = r.view(BLOCK);
        assert!(!Arc::ptr_eq(&old, &new));
        assert_eq!(fake.read(new.base(), 3).unwrap(), b"new");
        assert_eq!(
            fake.read(old.base(), 3).unwrap(),
            b"old",
            "buffer 10 keeps its view"
        );
        // Refused: the block keeps no view, not its last.
        assert_eq!(r.pages(BLOCK, &[(100, 1)], page), RGFX_STATUS_REFUSED);
        assert_eq!(r.buffer(11, BLOCK, page), Err(DecodeError::Refused));
        // Released, and given to a surface of other pages.
        let destroy = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id: 10,
        };
        assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        assert_eq!(r.buffer(12, BLOCK, page), Err(DecodeError::Refused));
        assert_eq!(r.pages(BLOCK, &[(3, 1)], page), RGFX_STATUS_OK);
        let next = r.view(BLOCK);
        assert!(!Arc::ptr_eq(&next, &old) && !Arc::ptr_eq(&next, &new));
        assert_eq!(r.buffer(13, BLOCK, page), Ok(()));
    }

    /// A pages block's runs are one view, made at its first `BUFFER_OVER_PAGES` and kept for the
    /// next, not the cache's view of other runs, and a `BUFFER_OVER_PAGES` lies over the bytes at
    /// its offset in the view, at the guest's GPU address, over the app's own page, and over the
    /// block, so the block is not released while it lives. A range past the view, an empty one,
    /// and a `BUFFER_OVER_SURFACE_PAGES` of the block are refused; after the block's release the
    /// buffer still holds the view, the block takes no new buffer, and the cache keeps the view
    /// once the buffers let it go
    #[test]
    fn a_pages_block_s_buffers_lie_over_its_view_at_their_offsets() {
        let mut r = rig(8);
        let page = r.page;
        // A surface's view in the cache, over page 5 as the pages block's.
        assert_eq!(r.pages(BLOCK + 0x8000, &[(5, 1)], page), RGFX_STATUS_OK);
        assert_eq!(r.dec.views_of_surfaces().len(), (1, 1));
        // The app's bytes, 0x123 into page 5, the first of the block's.
        assert!(r.ram.write(RAM + 5 * page + 0x123, b"app"));
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_flagged(
                BLOCK,
                0,
                &[(5, 2), (1, 1)],
                3 * page,
                RGFX_SURFACE_PAGES_PRIVATE
            ),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.p.call_log().sels_since(mark),
            Vec::<&str>::new(),
            "no view or import before a buffer is laid over the block"
        );
        assert!(!r.has_private_view(BLOCK));
        let views = r.dec.views_of_surfaces();
        assert_eq!((views.len(), views.private_len()), ((1, 1), 1));
        let c = views.counts();
        assert_eq!((c.made, c.reused, c.private), (1, 0, 0));
        drop(views);

        let pin = 0x1_0000_0123;
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_buffer(10, pin, BLOCK, 0x123, 2 * page), Ok(()));
        assert_eq!(
            r.p.call_log().sels_since(mark),
            [
                "mach_vm_allocate",
                "mach_vm_remap",
                "mach_vm_remap",
                "mach_vm_protect",
                "newBufferWithDescriptor:",
                "newBufferWithDescriptor:"
            ],
            "the first buffer: a view of the block's two runs and its import, made anew, not the \
             cache's of page 5, then the buffer"
        );
        assert_eq!(r.dec.views_of_surfaces().counts().private, 1);
        let view = r.private_view(BLOCK);
        assert_eq!(view.length(), 3 * page);
        let (gpu_address, contents) = r.buffer_at(10);
        assert_eq!(gpu_address, pin);
        assert_eq!(contents, view.base().wrapping_add(0x123));
        assert_eq!(r.p.fake_vm().read(contents, 3).unwrap(), b"app");
        assert!(r.dec.span_in_use(BLOCK, 0x2000));
        // Its last byte the view's: taken, over the view the first made; one past it, or none,
        // refused.
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_buffer(11, 0, BLOCK, page, 2 * page), Ok(()));
        assert_eq!(
            r.p.call_log().sels_since(mark),
            ["newBufferWithDescriptor:"]
        );
        assert_eq!(r.dec.views_of_surfaces().counts().private, 1);
        assert_eq!(
            r.pages_buffer(12, 0, BLOCK, page, 2 * page + 1),
            Err(DecodeError::Refused)
        );
        assert_eq!(
            r.pages_buffer(12, 0, BLOCK, u64::MAX, 2),
            Err(DecodeError::Refused)
        );
        assert_eq!(
            r.pages_buffer(12, 0, BLOCK, 0, 0),
            Err(DecodeError::Refused)
        );
        assert_eq!(r.buffer(12, BLOCK, page), Err(DecodeError::Refused));

        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        let views = r.dec.views_of_surfaces();
        assert_eq!((views.len(), views.private_len()), ((1, 2), 0));
        drop(views);
        assert_eq!(
            r.pages_buffer(13, 0, BLOCK, 0, page),
            Err(DecodeError::Refused)
        );
        for obj_id in [10, 11] {
            let destroy = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        }
        assert!(!r.dec.span_in_use(BLOCK, 0x2000));
        // The block's hold of it goes on the views' let-go worker.
        r.dec.flush_surfaces();
        assert_eq!(
            Arc::strong_count(&view),
            3,
            "the test, the cache and the import the cache keeps hold the view"
        );
    }

    /// A pages block's view is given an address where the guest took `IMPORT_ADDRESSES`
    /// ("Addresses the host gives"): the host's pick in `[2^43, 2^44)`, on a granule, the same
    /// at each ask; none for a read-only block, whose buffers lie over copies, nor where no
    /// pages block lies. The first `BUFFER_OVER_PAGES` at it plus its offset is pinned there, and
    /// the block keeps it; one over the same bytes after it, and after the first is destroyed,
    /// is made where the platform places it, over the same pages. The block's release gives the
    /// address back, and so does the device's reset
    #[test]
    fn a_pages_block_s_view_is_given_an_address_and_its_first_buffer_is_pinned_there() {
        use crate::pool::{IMPORT_BASE, IMPORT_END};
        let mut r = rig(16);
        let page = r.page;
        let read_only = BLOCK + 0x8000;
        assert_eq!(
            r.pages_flagged(
                BLOCK,
                0,
                &[(5, 2), (1, 1)],
                3 * page,
                RGFX_SURFACE_PAGES_PRIVATE
            ),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.pages_flagged(
                read_only,
                0,
                &[(8, 4)],
                4 * page,
                RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY
            ),
            RGFX_STATUS_OK
        );
        let at = r.dec.pages_address(&r.device, BLOCK);
        assert!((IMPORT_BASE..IMPORT_END).contains(&at), "{at:#x}");
        assert_eq!(at % 0x8000, 0, "on a granule");
        assert_eq!(
            r.dec.pages_address(&r.device, BLOCK),
            at,
            "the same at each ask"
        );
        assert_eq!(r.dec.pages_address(&r.device, read_only), 0);
        assert_eq!(r.dec.pages_address(&r.device, BLOCK + 0x1_0000), 0);
        assert_eq!(r.dec.views_of_surfaces().view_addresses_held(), 1);

        // The app's bytes, 0x123 into page 5, the first of the block's.
        assert!(r.ram.write(RAM + 5 * page + 0x123, b"app"));
        let destroy = |r: &mut Rig, obj_id| {
            let destroy = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        };
        let gpu_address = at + 0x123;
        assert_eq!(
            r.pages_buffer(10, gpu_address, BLOCK, 0x123, 2 * page),
            Ok(())
        );
        let (first, contents) = r.buffer_at(10);
        assert_eq!(first, gpu_address, "pinned there");
        assert_eq!(r.p.fake_vm().read(contents, 3).unwrap(), b"app");
        // The first destroyed after the second is made, the block keeps it for the third.
        for obj_id in [11, 12] {
            assert_eq!(
                r.pages_buffer(obj_id, gpu_address, BLOCK, 0x123, 2 * page),
                Ok(())
            );
            let (placed, over) = r.buffer_at(obj_id);
            assert_ne!(placed, gpu_address, "where the platform places it");
            assert_eq!(over, contents, "over the same pages");
            if obj_id == 11 {
                destroy(&mut r, 10);
            }
        }
        destroy(&mut r, 11);
        destroy(&mut r, 12);
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        // The block's views go on the views' let-go worker.
        r.dec.flush_surfaces();
        assert_eq!(r.dec.views_of_surfaces().view_addresses_held(), 0);

        // The device's reset gives back the addresses of the blocks it drops.
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(5, 2)], 2 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        let again = r.dec.pages_address(&r.device, BLOCK);
        assert!((IMPORT_BASE..IMPORT_END).contains(&again), "{again:#x}");
        assert_eq!(r.pages_buffer(13, again, BLOCK, 0, page), Ok(()));
        assert_eq!(r.buffer_at(13).0, again);
        assert_eq!(r.dec.views_of_surfaces().view_addresses_held(), 1);
        r.dec.reset(&r.device);
        assert_eq!(r.dec.views_of_surfaces().view_addresses_held(), 0);
    }

    /// On a platform that keeps no view of an IOSurface's pages (`ApiPlatform::SURFACE_VIEWS`
    /// false, metal2vulkan-runtime's), an IOSurface block's `SURFACE_PAGES` makes no view and
    /// imports nothing, though the guest's RAM is mapped, counted as kept unviewed, and bad runs
    /// are still refused as bad runs; a pages block, an app's no-copy memory, still takes its view
    /// and its known import, at its `SURFACE_PAGES` answer
    #[test]
    fn surfaces_take_no_view_where_the_platform_keeps_none_but_pages_blocks_do() {
        const IMPORTS: u64 = 0x6_0000_0000;
        let mut r = rig(16);
        let page = r.page;
        // The lengths of the known imports made.
        let log: Arc<Mutex<Vec<u64>>> = Arc::default();
        let made = Arc::clone(&log);
        let imports: ViewImports<FakePlatform> = Arc::new(move |_, _, length, _, then| {
            let at = IMPORTS + made.lock().len().to_u64() * 0x100_0000;
            made.lock().push(length);
            Some((at, then, crate::platform::fake_known_switch()))
        });
        r.dec.set_view_imports(imports);
        r.dec.set_surfaces_unviewed();
        let surface = BLOCK + 0x8000;
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(surface, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_REFUSED,
            "no view: the surface takes a copy"
        );
        assert!(r.dec.views_of_surfaces().view(surface).is_none());
        let made_buffers = r.p.call_log().sels_since(mark);
        assert!(
            !made_buffers.iter().any(|sel| sel.starts_with("newBuffer")),
            "no buffer over a view: {made_buffers:?}"
        );
        assert_eq!(
            r.pages_cached(surface, &[(1, 1)], 2 * page, true),
            RGFX_STATUS_REFUSED,
            "runs short of the surface"
        );
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!((c.made, c.unviewed, c.bad_runs, c.not_mapped), (0, 1, 1, 0));
        assert!(log.lock().is_empty(), "no import of a surface's pages");
        // The app's pages block: its view and its known import at the answer.
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(5, 2), (1, 1)], 3 * page, private),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.pages_address(&r.device, BLOCK), IMPORTS);
        assert!(r.has_private_view(BLOCK), "made at the answer");
        assert_eq!(*log.lock(), [3 * page], "the view's import");
        assert_eq!(r.dec.views_of_surfaces().counts().unviewed, 1);
        // Where the caches' copies are staged, a cached block is named by its runs, and what
        // would make its view, where it got no device cache, makes none.
        r.dec.set_staged_surface_copies();
        let named = BLOCK + 0x10000;
        r.pages_cached(named, &[(9, 2)], 2 * page, true);
        let unmade = r
            .dec
            .views_of_surfaces()
            .by_runs(named)
            .map(|(_, unmade)| unmade);
        let made = unmade.expect("named by its runs").make(&r.device);
        assert!(matches!(made, Ok(Err(PagesRefusal::Unviewed))));
        assert!(r.dec.views_of_surfaces().view(named).is_none());
        assert_eq!(*log.lock(), [3 * page], "no import of a surface's pages");
    }

    /// Where the platform knows a view's import as a block (metal2vulkan-runtime's,
    /// [`ViewImports`]), a writable pages block's view is made with that import at its
    /// `SURFACE_PAGES` answer, and the address the guest is told is the import's; every
    /// `BUFFER_OVER_PAGES` at it plus its offset is pinned there, the first and those over the
    /// same bytes after it alike, with no import of its own. A block of pages its process maps
    /// read-only gets the same, its view's own known import at its answer, asked as read-only
    /// (the platform's then drops the GPU's writes), and its buffers of bit 24 pinned in it, over
    /// its pages. The block's release keeps the view in the cache with its import, forgotten for
    /// now, so no pin resolves in it while the cache keeps it, and a later block over the same
    /// runs takes it at the same address, knowing it again; a read-only block's view is cached
    /// apart, which a writable block over its runs does not take. The imports are forgotten for
    /// good once the last buffer over each view at its address goes, here at the device's reset
    #[test]
    fn a_pages_block_s_address_is_its_view_s_known_import_s_where_the_platform_knows_one() {
        const IMPORTS: u64 = 0x6_0000_0000;
        let mut r = rig(16);
        let page = r.page;
        // The imports made, by address, those forgotten, how each was asked, and those known now.
        type Log = (
            Vec<u64>,
            Vec<u64>,
            Vec<PagesAccess>,
            std::collections::BTreeSet<u64>,
        );
        let log: Arc<Mutex<Log>> = Arc::default();
        let made = Arc::clone(&log);
        let imports: ViewImports<FakePlatform> = Arc::new(move |_, _, _, access, then| {
            let at = IMPORTS + made.lock().0.len().to_u64() * 0x100_0000;
            made.lock().0.push(at);
            made.lock().2.push(access);
            made.lock().3.insert(at);
            let gone = Arc::clone(&made);
            let forget: Box<dyn FnOnce() + Send> = Box::new(move || {
                let mut log = gone.lock();
                log.1.push(at);
                log.3.remove(&at);
                drop(log);
                then();
            });
            let switched = Arc::clone(&made);
            let switch: crate::platform::KnownSwitch = Arc::new(move |know| {
                let mut log = switched.lock();
                match know {
                    true => log.3.insert(at),
                    false => log.3.remove(&at),
                };
                know
            });
            Some((at, forget, switch))
        });
        r.dec.set_view_imports(imports);
        let read_only = BLOCK + 0x8000;
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(5, 2), (1, 1)], 3 * page, private),
            RGFX_STATUS_OK
        );
        let flags = private | RGFX_SURFACE_PAGES_READ_ONLY;
        assert_eq!(
            r.pages_flagged(read_only, 0, &[(8, 4)], 4 * page, flags),
            RGFX_STATUS_OK
        );
        assert!(!r.has_private_view(BLOCK));
        let at = r.dec.pages_address(&r.device, BLOCK);
        assert_eq!(at, IMPORTS, "the import's address");
        assert!(r.has_private_view(BLOCK), "made at the answer");
        assert_eq!(
            r.dec.pages_address(&r.device, BLOCK),
            at,
            "the same at each ask"
        );
        let read_only_at = r.dec.pages_address(&r.device, read_only);
        assert_eq!(
            read_only_at,
            IMPORTS + 0x100_0000,
            "its own import's address"
        );
        assert!(r.has_private_view(read_only), "made at the answer");
        assert_eq!(
            r.dec.views_of_surfaces().view_addresses_held(),
            0,
            "no pick"
        );
        // The guest's read-only no-copy buffer, 0x10 into the block: pinned in the import, over
        // the view's pages.
        let (option, ro_at) = (READ_ONLY_OPTION, read_only_at + 0x10);
        assert_eq!(
            r.pages_buffer_of(13, ro_at, read_only, 0x10, page, option),
            Ok(())
        );
        let (placed, contents) = r.buffer_at(13);
        assert_eq!(placed, ro_at, "pinned there");
        assert_eq!(
            contents,
            r.private_view(read_only).base().wrapping_add(0x10)
        );

        // The app's bytes, 0x123 into page 5, the first of the block's: every buffer at the
        // view's address is pinned there, over the same pages.
        assert!(r.ram.write(RAM + 5 * page + 0x123, b"app"));
        let gpu_address = at + 0x123;
        let mut contents = None;
        for obj_id in [10, 11] {
            assert_eq!(
                r.pages_buffer(obj_id, gpu_address, BLOCK, 0x123, 2 * page),
                Ok(())
            );
            let (placed, over) = r.buffer_at(obj_id);
            assert_eq!(placed, gpu_address, "pinned there");
            assert_eq!(*contents.get_or_insert(over), over, "over the same pages");
        }
        let over = contents.unwrap();
        assert_eq!(r.p.fake_vm().read(over, 3).unwrap(), b"app");
        let both = [IMPORTS, read_only_at];
        assert_eq!(log.lock().0, both, "one import a view");
        assert_eq!(
            log.lock().2,
            [PagesAccess::Writable, PagesAccess::ReadOnly],
            "the read-only block's asked so"
        );
        for obj_id in [10, 11] {
            let destroy = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        }
        assert!(log.lock().3.contains(&at), "known while its block lives");
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        assert!(log.lock().1.is_empty(), "the cache keeps the import");
        assert!(!log.lock().3.contains(&at), "and no longer knows it");

        // A block over the same runs takes the cached view, at the same address, known again.
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(5, 2), (1, 1)], 3 * page, private),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.pages_address(&r.device, BLOCK), at);
        assert!(log.lock().3.contains(&at), "known again as it is taken");
        assert_eq!(r.pages_buffer(12, at, BLOCK, 0, page), Ok(()));
        assert_eq!(r.buffer_at(12).0, at);
        assert_eq!(log.lock().0, both, "no import more");

        // The read-only block's view, cached at its release, drops the GPU's writes: a writable
        // block over the same runs makes a view and an import of its own.
        let destroy = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id: 13,
        };
        assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        r.dec
            .block_released(&r.device, read_only, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        assert!(!log.lock().3.contains(&read_only_at), "cached, not known");
        let writable = BLOCK + 0x10000;
        assert_eq!(
            r.pages_flagged(writable, 0, &[(8, 4)], 4 * page, private),
            RGFX_STATUS_OK
        );
        let writable_at = r.dec.pages_address(&r.device, writable);
        assert_eq!(writable_at, IMPORTS + 0x200_0000, "an import of its own");
        let asked = [
            PagesAccess::Writable,
            PagesAccess::ReadOnly,
            PagesAccess::Writable,
        ];
        assert_eq!(log.lock().2, asked, "asked writable");
        r.dec.reset(&r.device);
        let mut forgotten = log.lock().1.clone();
        forgotten.sort_unstable();
        assert_eq!(forgotten, [IMPORTS, read_only_at, writable_at], "forgotten");
    }

    /// A pages block marked unchanging (`RGFX_SURFACE_PAGES_UNCHANGING`, pages that never change)
    /// has its view's known import asked as unchanging, copy-on-write where it is marked so, which
    /// the platform reads once; its view, cached at its release, is taken by a
    /// later block over the same runs that is marked the same, at the same address, and by no
    /// block that is only read-only, which gets an import of its own. A block marked unchanging
    /// and not read-only, or copy-on-write and not unchanging, is refused as an invalid argument
    #[test]
    fn an_unchanging_pages_block_s_view_is_asked_unchanging_and_taken_only_by_its_kind() {
        const IMPORTS: u64 = 0x6_0000_0000;
        let mut r = rig(16);
        let page = r.page;
        let log: Arc<Mutex<Vec<PagesAccess>>> = Arc::default();
        let made = Arc::clone(&log);
        let imports: ViewImports<FakePlatform> = Arc::new(move |_, _, _, access, then| {
            let at = IMPORTS + made.lock().len().to_u64() * 0x100_0000;
            made.lock().push(access);
            Some((at, then, crate::platform::fake_known_switch()))
        });
        r.dec.set_view_imports(imports);
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        let unchanging = read_only | RGFX_SURFACE_PAGES_UNCHANGING;
        let cow = unchanging | RGFX_SURFACE_PAGES_COPY_ON_WRITE;
        let runs = [(8, 4)];
        for refused in [
            RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_UNCHANGING,
            read_only | RGFX_SURFACE_PAGES_COPY_ON_WRITE,
            RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_COPY_ON_WRITE,
        ] {
            assert_eq!(
                r.pages_flagged(BLOCK, 0, &runs, 4 * page, refused),
                RGFX_STATUS_INVALID_ARGUMENT,
                "flags {refused:#x}"
            );
        }
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &runs, 4 * page, cow),
            RGFX_STATUS_OK
        );
        let at = r.dec.pages_address(&r.device, BLOCK);
        assert_eq!(at, IMPORTS, "the import's address");
        let file_cow = PagesAccess::Unchanging {
            copy_on_write: true,
        };
        assert_eq!(*log.lock(), [file_cow], "asked unchanging, copy-on-write");
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();

        // The same kind over the same runs takes the cached view.
        let again = BLOCK + 0x8000;
        assert_eq!(
            r.pages_flagged(again, 0, &runs, 4 * page, cow),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.pages_address(&r.device, again), at, "the cached view");
        assert_eq!(log.lock().len(), 1, "no import more");
        r.dec
            .block_released(&r.device, again, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();

        // A read-only block, and an unchanging one not copy-on-write, over the same runs: each an
        // import of its own.
        let (plain, file) = (BLOCK + 0x10000, BLOCK + 0x18000);
        assert_eq!(
            r.pages_flagged(plain, 0, &runs, 4 * page, read_only),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.pages_flagged(file, 0, &runs, 4 * page, unchanging),
            RGFX_STATUS_OK
        );
        let plain_at = r.dec.pages_address(&r.device, plain);
        let file_at = r.dec.pages_address(&r.device, file);
        assert_eq!(
            (plain_at, file_at),
            (IMPORTS + 0x100_0000, IMPORTS + 0x200_0000)
        );
        let file_only = PagesAccess::Unchanging {
            copy_on_write: false,
        };
        assert_eq!(
            *log.lock(),
            [file_cow, PagesAccess::ReadOnly, file_only],
            "each asked as its block"
        );
    }

    /// A `BUFFER_OVER_PAGES` longer than the device's `maxBufferLength`, which the bundle's
    /// `newBufferWithBytesNoCopy:` posts none of but a guest may write, is refused though its view
    /// holds it, and its id stands for a refused object, as any refused posted create's does; one
    /// of exactly the length is made, and with no length set none is refused for its length
    #[test]
    fn a_pages_buffer_past_max_buffer_length_is_refused() {
        let mut r = rig(8);
        let page = r.page;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(1, 4)], 4 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        let most = 2 * page;
        r.dec.set_max_buffer_length(most);
        assert_eq!(r.pages_buffer(10, 0, BLOCK, 0, most), Ok(()));
        assert!(matches!(
            r.dec.object(10),
            Some(super::super::ObjHandle::Buffer(_))
        ));
        let past = RgfxBufferOverPages {
            header: header(RGFX_CMD_BUFFER_OVER_PAGES),
            obj_id: 11,
            gpu_address: 0,
            block_offset: BLOCK,
            block_size: 0x2000,
            offset: 0,
            length: most + 4096,
            options: 0,
            reserved_44: 0,
        };
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.dec.decode_refusing(&r.device, past.as_bytes()).unwrap(),
            Err(DecodeError::Refused)
        );
        assert_eq!(r.p.call_log().sels_since(mark), Vec::<&str>::new());
        assert!(matches!(
            r.dec.object(11),
            Some(super::super::ObjHandle::Refused(_))
        ));
        r.dec.set_max_buffer_length(0);
        assert_eq!(r.pages_buffer(12, 0, BLOCK, 0, most + 4096), Ok(()));
    }

    /// A pages block made again over the runs of one released, as the guest makes one again over
    /// the same pages, takes the released block's view from the cache at its first
    /// `BUFFER_OVER_PAGES`, with its import: no mapping or import is made. A block over the
    /// same pages in another order makes a view of its own, and a released view past the cache's
    /// bytes ([`CACHED_BYTES`], set lower here) leaves no entry in the cache
    #[test]
    fn a_pages_block_made_again_over_the_same_runs_takes_the_released_view() {
        let page = FakePlatform::new().vm().page_size();
        let bytes = 16 * page;
        let large = bytes / page + 1;
        let mut r = rig(large + 8);
        r.dec
            .views_of_surfaces()
            .set_cache_bounds(bytes, KEPT_IMPORTS);
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        let destroy = |r: &mut Rig, obj_id: u64| {
            let m = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        };
        let runs = [(5, 2), (1, 1)];
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &runs, 3 * page, private),
            RGFX_STATUS_OK
        );
        assert_eq!(r.pages_buffer(10, 0, BLOCK, 0, page), Ok(()));
        let first = r.private_view(BLOCK);
        destroy(&mut r, 10);
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        assert_eq!(
            r.dec.views_of_surfaces().len(),
            (0, 1),
            "the cache keeps it"
        );

        let again = BLOCK + 0x8000;
        assert_eq!(
            r.pages_flagged(again, 0, &runs, 3 * page, private),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_buffer(11, 0, again, page, page), Ok(()));
        assert_eq!(
            r.p.call_log().sels_since(mark),
            ["newBufferWithDescriptor:"],
            "the buffer alone: no mapping or import made"
        );
        assert!(Arc::ptr_eq(&first, &r.private_view(again)));
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!((c.private, c.private_reused, c.reused), (1, 1, 0));

        // The same pages in another order: a view of their own.
        let other = BLOCK + 0x10000;
        assert_eq!(
            r.pages_flagged(other, 0, &[(1, 1), (5, 2)], 3 * page, private),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_buffer(12, 0, other, 0, page), Ok(()));
        assert!(
            (r.p.call_log().sels_since(mark)).contains(&"mach_vm_allocate"),
            "a view mapped"
        );
        assert!(!Arc::ptr_eq(&first, &r.private_view(other)));
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!((c.private, c.private_reused), (2, 1));

        // Past the cache's bytes: let go of at the release, with no entry left.
        let big = BLOCK + 0x18000;
        assert_eq!(
            r.pages_flagged(big, 0, &[(8, large)], large * page, private),
            RGFX_STATUS_OK
        );
        assert_eq!(r.pages_buffer(13, 0, big, 0, page), Ok(()));
        let big_view = r.private_view(big);
        destroy(&mut r, 13);
        r.dec
            .block_released(&r.device, big, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        assert_eq!(r.dec.views_of_surfaces().len().1, 1, "the first view alone");
        assert_eq!(Arc::strong_count(&big_view), 1, "only the test holds it");
    }

    /// The cache filled past each of its bounds lets the oldest go by each, counted: past its
    /// bytes the oldest views, and where the views' mappings budget leaves less room than a view
    /// being made adds, the oldest unheld views until their mappings cover it; past the imports
    /// the unheld views keep, the oldest of those drop theirs and stay, counted; the gauges count
    /// the most it kept, as the bounds left it
    #[test]
    fn the_cache_filled_past_its_bytes_kept_imports_and_mappings_budget_lets_the_oldest_go() {
        use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
        const GAUGES: [&str; 4] = [
            cache::MOST_KIB,
            cache::MOST_IMPORTS,
            cache::MOST_MAPPINGS,
            cache::MOST_VIEWS,
        ];
        let mut r = rig(64);
        let page = r.page;
        // Its address space, shared.
        let vm = r.p.fake_vm().clone();
        let before = GAUGES.map(crate::platform::counted);
        // Each view three one-page runs laid backwards: three mappings.
        let backwards = |first: u64| [(first + 2, 1), (first + 1, 1), (first, 1)];
        let past = |r: &mut Rig| {
            let c = r.dec.views_of_surfaces().counts();
            (c.past_bytes, c.imports_dropped, c.idle_returned)
        };

        // Past its bytes, eight pages here: the third view lets the oldest go.
        r.dec
            .views_of_surfaces()
            .set_cache_bounds(8 * page, KEPT_IMPORTS);
        let a = pages_cycle(&mut r, BLOCK, &backwards(0), 10);
        let b = pages_cycle(&mut r, BLOCK + 0x4000, &backwards(3), 11);
        let c = pages_cycle(&mut r, BLOCK + 0x8000, &backwards(6), 12);
        assert_eq!(past(&mut r), (1, 0, 0), "one let go of past the bytes");
        assert!(a.upgrade().is_none(), "the oldest went");
        assert!(
            b.upgrade().is_some() && c.upgrade().is_some(),
            "the rest stay"
        );

        // Past the imports kept, none here: at the fourth's release the three views, none of them
        // held, drop theirs and stay, their mappings kept.
        r.dec.views_of_surfaces().set_cache_bounds(CACHED_BYTES, 0);
        let d = pages_cycle(&mut r, BLOCK + 0xc000, &backwards(9), 13);
        assert_eq!(past(&mut r), (1, 3, 0), "three imports dropped");
        assert!(
            [&b, &c, &d].iter().all(|v| v.upgrade().is_some()),
            "all stay"
        );
        assert_eq!(r.dec.views_of_surfaces().cache.kept().imports, 0);

        // Past the mappings budget: 10 mappings for the views, of which the cached views' 9 leave
        // room for 1, two short of the 3 a view of one run of three pages adds, at a page a
        // mapping, as many as the cached views': the oldest goes, its 3 mappings covering them.
        // The rig's own remaps, which the budget counts as Linux's counts every view's, come on
        // top.
        r.dec
            .views_of_surfaces()
            .set_cache_bounds(CACHED_BYTES, KEPT_IMPORTS);
        vm.set_view_budget(Some(1 << 20));
        let base = (1 << 20) - vm.view_room().expect("a budget") - 9;
        vm.set_view_budget(Some(base + 10));
        assert_eq!(vm.view_room(), Some(1), "the cached views' 9 taken");
        let e = pages_cycle(&mut r, BLOCK + 0x1_0000, &[(12, 3)], 14);
        assert_eq!(past(&mut r), (1, 3, 1), "one let go of for the room");
        assert!(b.upgrade().is_none(), "the oldest went");
        assert!(
            [&c, &d, &e].iter().all(|v| v.upgrade().is_some()),
            "the rest stay"
        );
        assert_eq!(
            vm.view_room(),
            Some(3),
            "its mappings gone, the new view's one taken"
        );

        // The most it kept at once: three views, nine pages and nine mappings, two imports.
        let gauges = GAUGES.map(crate::platform::counted);
        assert_eq!(
            [0, 1, 2, 3].map(|i| gauges[i] - before[i]),
            [(9 * page).div_ceil(1024), 2, 9, 3],
            "the most kept, the bounds kept"
        );
    }

    /// A compute benchmark's OpenCL pass, on an Iris Xe host, released and sent again the pages
    /// blocks of a cycle of 81 buffers, each of 0x7e9000 bytes in about 1,970 one-page runs, 20
    /// to 21 times each: each block over a released buffer's runs takes its view from the cache,
    /// so after the cycle's first round no view is made again. Here each of the 81 views is three
    /// one-page runs laid backwards, as the guest lays its pages out; the guest's own 81 views'
    /// bytes fit the cache's
    #[test]
    fn a_cycle_of_81_released_pages_views_is_taken_again_from_the_cache() {
        const CYCLE: u64 = 81;
        const { assert!(CYCLE * 0x7e_9000 <= CACHED_BYTES, "the guest's cycle fits") };
        let mut r = rig(3 * CYCLE + 8);
        let runs = |i: u64| [(3 * i + 2, 1), (3 * i + 1, 1), (3 * i, 1)];
        for round in 0..3 {
            let before = r.dec.views_of_surfaces().counts();
            for i in 0..CYCLE {
                let block = BLOCK + (i % 16) * 0x4000;
                drop(pages_cycle(&mut r, block, &runs(i), 10 + i));
            }
            let after = r.dec.views_of_surfaces().counts();
            let made = after.private - before.private;
            let taken = after.private_reused - before.private_reused;
            if round == 0 {
                assert_eq!((made, taken), (CYCLE, 0), "the first round makes each view");
            } else {
                assert_eq!(
                    (made, taken),
                    (0, CYCLE),
                    "round {round}: each view from the cache"
                );
            }
        }
    }

    /// A compute benchmark's OpenCL pass, on an Iris Xe host, released and sent again pages blocks
    /// whose views map more than 32 MiB (38 to 113 MiB, each sent 20 to 21 times): such a view is
    /// kept at its block's release, as every view the cache's bytes hold, and a block over the
    /// same runs takes it again, with no view made. Here a view of 40 MiB in four runs laid
    /// backwards
    #[test]
    fn a_released_pages_view_past_32_mib_is_taken_again_from_the_cache() {
        let page = FakePlatform::new().vm().page_size();
        let quarter = (10 << 20) / page;
        let mut r = rig(4 * quarter + 8);
        let runs = [
            (3 * quarter, quarter),
            (2 * quarter, quarter),
            (quarter, quarter),
            (0, quarter),
        ];
        let first = pages_cycle(&mut r, BLOCK, &runs, 10);
        let before = r.dec.views_of_surfaces().counts();
        let again = pages_cycle(&mut r, BLOCK + 0x8000, &runs, 11);
        let after = r.dec.views_of_surfaces().counts();
        assert_eq!(
            (
                after.private - before.private,
                after.private_reused - before.private_reused
            ),
            (0, 1),
            "taken from the cache, none made"
        );
        assert!(first.ptr_eq(&again), "the released block's view");
    }

    /// The pages blocks of a recorded compute pass, at 1/64 of their runs and pages, replayed at
    /// 1/64 of the views' budget at a stock `vm.max_map_count` (65,530) on a GPU whose imports need
    /// the pages' files: a view the room does not hold is mapped through dma-bufs, a mapping per
    /// 1,024 runs (16 here), and the cache keeps 1 GiB of views (16 MiB here). The pass
    /// (`surface_pages/recorded_pass.txt`) is each block's runs and pages and the order the guest
    /// sent and released them, sizes and counts alone. When the cache let go of the views no block
    /// held to leave the budget's headroom free at each release, a block over the same runs soon
    /// made its view again, 9 to 60 times each in the whole pass (156 of them 20 or 21 times); now
    /// no view is made more than twice in the replay
    #[test]
    fn a_recorded_compute_pass_makes_no_view_more_than_twice_at_the_budget() {
        use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
        /// The most blocks the pass holds at once, and more.
        const SLOTS: u64 = 512;
        const SCALE: u64 = 64;
        let pass = include_str!("surface_pages/recorded_pass.txt");
        // Each block's runs and pages, and the pass's sends (true) and releases of them.
        let mut sets: Vec<(u64, u64)> = Vec::new();
        let mut steps: Vec<(bool, usize)> = Vec::new();
        for line in pass.lines().filter(|line| !line.starts_with('#')) {
            let words: Vec<&str> = line.split_whitespace().collect();
            if let [runs, pages] = words[..]
                && !runs.starts_with(['+', '-'])
            {
                sets.push((runs.parse().unwrap(), pages.parse().unwrap()));
                continue;
            }
            for word in words {
                let (sign, set) = word.split_at(1);
                steps.push((sign == "+", set.parse().unwrap()));
            }
        }
        // Each block's runs laid out in turn, a page apart, its pages spread over them.
        let mut next = 0;
        let runs: Vec<Vec<(u64, u64)>> = (sets.iter())
            .map(|&(runs, pages)| {
                (0..runs)
                    .map(|i| {
                        let run = (next, pages / runs + u64::from(i < pages % runs));
                        next += run.1 + 1;
                        run
                    })
                    .collect()
            })
            .collect();
        let bound = (MOST_WAITING, MOST_BYTES);
        let mut r = rig_of_blocks(next + 1, Arc::new(()), bound, SLOTS * 0x4000);
        let page = r.page;
        let vm = r.p.fake_vm().clone();
        vm.set_mappings_alone(true);
        // The rig's own remaps, which the budget counts as Linux's counts every view's.
        vm.set_view_budget(Some(1 << 20));
        let base = (1 << 20) - vm.view_room().expect("a budget");
        // The views' room short of the headroom at 65,530: 65,530 less the reserve (16,384) and
        // the headroom (8,192).
        vm.set_view_budget(Some(base + 40_954 / SCALE));
        vm.set_views_through(Some(1024 / SCALE));
        let cached = CACHED_BYTES / SCALE / 0x1000 * page;
        (r.dec.views_of_surfaces()).set_cache_bounds(cached, KEPT_IMPORTS);

        let mut free: Vec<u64> = (0..SLOTS).rev().map(|i| BLOCK + i * 0x4000).collect();
        let mut live: Vec<Vec<u64>> = vec![Vec::new(); sets.len()];
        let mut made = vec![0u64; sets.len()];
        let mut short = 0;
        for (i, &(sent, set)) in steps.iter().enumerate() {
            if !sent {
                let block = live[set].pop().expect("sent before");
                r.dec
                    .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
                r.dec.flush_surfaces();
                free.push(block);
                continue;
            }
            let block = free.pop().expect("a free block");
            let needed = runs[set].len().to_u64() + 2;
            short += usize::from(vm.view_room().is_some_and(|room| room < needed));
            let before = r.dec.views_of_surfaces().counts().private;
            let (length, flags) = (sets[set].1 * page, RGFX_SURFACE_PAGES_PRIVATE);
            assert_eq!(
                r.pages_flagged(block, 0, &runs[set], length, flags),
                RGFX_STATUS_OK
            );
            let obj_id = 10 + i.to_u64();
            assert_eq!(r.pages_buffer(obj_id, 0, block, 0, page), Ok(()));
            let m = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
            // A block over runs another block holds makes a view of its own; only a make where
            // none holds them is the view's made again.
            if live[set].is_empty() {
                made[set] += r.dec.views_of_surfaces().counts().private - before;
            }
            live[set].push(block);
        }
        assert!(short > 0, "the views filled the budget");
        let again: Vec<u64> = made.iter().copied().filter(|&n| n > 2).collect();
        assert!(
            again.is_empty(),
            "{} views made more than twice, up to {} times",
            again.len(),
            again.iter().max().unwrap_or(&0)
        );
    }

    /// The views' debug lines name a pages block's runs by one hash: its view made anew, kept in
    /// the cache at its block's release, taken from the cache by a block over the same runs, and
    /// let go of for room for a view being made, with that bound named; blocks over other runs
    /// have other hashes
    #[test]
    fn the_views_debug_lines_name_a_view_s_runs_by_one_hash() {
        let mut r = rig(64);
        let page = r.page;
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let cycle = |r: &mut Rig, block: u64, runs: &[(u64, u64)], obj_id: u64| {
            let private = RGFX_SURFACE_PAGES_PRIVATE;
            let length = runs.iter().map(|&(_, pages)| pages).sum::<u64>() * page;
            assert_eq!(
                r.pages_flagged(block, 0, runs, length, private),
                RGFX_STATUS_OK
            );
            assert_eq!(r.pages_buffer(obj_id, 0, block, 0, page), Ok(()));
            let m = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
            r.dec
                .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
            r.dec.flush_surfaces();
        };
        cycle(&mut r, BLOCK, &[(5, 1), (1, 1)], 10);
        cycle(&mut r, BLOCK + 0x8000, &[(5, 1), (1, 1)], 11);
        cycle(&mut r, BLOCK + 0x10000, &[(8, 1), (10, 1)], 12);
        // Room for one mapping, two short of the three a view of one run of three pages adds, at
        // a page a mapping, as many as the cached views': its make lets go of the oldest, its two
        // mappings.
        r.p.fake_vm().set_view_room(Some(1));
        cycle(&mut r, BLOCK + 0x18000, &[(12, 3)], 13);

        // Each views' line: what it says of the view, and the hash it names.
        let lines: Vec<(&str, String)> = (logs.take().into_iter())
            .filter(|(level, target, _)| *level == log::Level::Debug && target == VIEWS_TARGET)
            .filter_map(|(_, _, line)| {
                let what = [
                    "taken from the cache",
                    "not in the cache, made anew",
                    "kept in the cache",
                    "let go of (room, unheld)",
                ]
                .into_iter()
                .find(|what| line.contains(what))?;
                let hash = line.split("runs ").nth(1)?.split(',').next()?.to_owned();
                Some((what, hash))
            })
            .collect();
        let hash = |at: usize| lines.get(at).map(|(_, hash)| hash.clone()).expect("a line");
        let (first, second, third) = (hash(0), hash(4), hash(6));
        assert!(
            first != second && first != third && second != third,
            "other runs, another hash"
        );
        assert_eq!(
            lines,
            [
                ("not in the cache, made anew", first.clone()),
                ("kept in the cache", first.clone()),
                ("taken from the cache", first.clone()),
                ("kept in the cache", first.clone()),
                ("not in the cache, made anew", second.clone()),
                ("kept in the cache", second),
                ("not in the cache, made anew", third.clone()),
                ("let go of (room, unheld)", first),
                ("kept in the cache", third),
            ]
        );
        assert_eq!(r.dec.views_of_surfaces().counts().idle_returned, 1);
    }

    /// A pages block's view made anew logs its make's steps once, at debug on the views' target:
    /// the room made, its mapping with the kernel mappings it takes, its import and its runs'
    /// layout; a block that takes the cached view logs none
    #[test]
    fn a_pages_view_made_anew_logs_its_make_s_steps() {
        let mut r = rig(64);
        let page = r.page;
        // Where a room is set, the fake counts a view's mappings: one a run.
        r.p.fake_vm().set_view_room(Some(1000));
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        for (block, obj_id) in [(BLOCK, 10), (BLOCK + 0x8000, 11)] {
            assert_eq!(
                r.pages_flagged(block, 0, &[(5, 1), (1, 1)], 2 * page, private),
                RGFX_STATUS_OK
            );
            assert_eq!(r.pages_buffer(obj_id, 0, block, 0, page), Ok(()));
            let m = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
            r.dec
                .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
            r.dec.flush_surfaces();
        }
        let steps: Vec<String> = (logs.take().into_iter())
            .filter(|(level, target, line)| {
                *level == log::Level::Debug
                    && target == VIEWS_TARGET
                    && line.contains("its view made in")
            })
            .map(|(_, _, line)| line)
            .collect();
        assert_eq!(steps.len(), 1, "the first block's make alone: {steps:?}");
        let line = &steps[0];
        let named = format!("the pages block at {BLOCK:#x} of context ");
        for part in [
            named.as_str(),
            ": its view made in ",
            ": room ",
            " us, mapped in ",
            " us (2 mappings), imported in ",
            " us; 2 runs (",
        ] {
            assert!(line.contains(part), "{part:?} in {line:?}");
        }
    }

    /// A pages block of pages its process maps read-only (`RGFX_SURFACE_PAGES_READ_ONLY`) holds a
    /// `BUFFER_OVER_PAGES` only of `MTLResourceOptions` bit 24, which the platform takes as memory
    /// whose GPU writes it drops, so nothing the GPU or the host does writes its pages: a buffer
    /// without the bit, a heap over it, an indirect command buffer's slots in its pages and a
    /// Managed buffer whose CPU copy lies over it are refused, where a writable pages block takes
    /// each. The flag marks pages blocks alone: on a block without `PRIVATE` it is an invalid
    /// argument
    #[test]
    fn a_read_only_pages_block_holds_only_buffers_that_drop_their_writes() {
        let mut r = rig(16);
        let page = r.page;
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        let writable = BLOCK + 0x8000;
        let length = 4 * page;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 4)], length, read_only),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.pages_flagged(writable, 0, &[(8, 4)], length, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        // The guest's no-copy buffer over its read-only memory: made over the view, in place.
        assert_eq!(
            r.pages_buffer_of(10, 0, BLOCK, 0x10, page, READ_ONLY_OPTION),
            Ok(())
        );
        let (_, contents) = r.buffer_at(10);
        assert_eq!(contents, r.private_view(BLOCK).base().wrapping_add(0x10));
        // Without bit 24 its GPU writes would reach the pages: refused, where a writable block
        // takes it.
        assert_eq!(
            r.pages_buffer_of(11, 0, BLOCK, 0, page, 0),
            Err(DecodeError::Refused)
        );
        assert!(r.dec.object(11).is_none());
        assert_eq!(r.pages_buffer_of(11, 0, writable, 0, page, 0), Ok(()));
        // A heap, whose buffers write the pages.
        assert_eq!(r.pages_heap(12, BLOCK, page), Err(DecodeError::Refused));
        assert_eq!(r.pages_heap(12, writable, page), Ok(()));
        // An indirect command buffer's slots, which the host writes in place.
        assert!(matches!(
            r.dec.own_pages(&r.device, BLOCK, 0x2000),
            Ok(Err(DecodeError::Refused))
        ));
        assert!(matches!(
            r.dec.own_pages(&r.device, writable, 0x2000),
            Ok(Ok(_))
        ));
        // A Managed buffer whose CPU copy is the buffer over the read-only pages, whose copies
        // would write them back.
        let managed = |obj_id: u64, cpu: u64| RgfxManagedBufferCreate {
            header: header(RGFX_CMD_MANAGED_BUFFER_CREATE),
            obj_id,
            gpu_address: 0x1_0000_0000 + obj_id * 0x10_0000,
            cpu_buffer_obj_id: cpu,
            length: 0x100,
            options: 0x10,
            reserved_34: 0,
        };
        assert_eq!(
            r.dec.decode(&r.device, managed(13, 10).as_bytes()).unwrap(),
            Err(DecodeError::Refused)
        );
        assert_eq!(
            r.dec.decode(&r.device, managed(13, 11).as_bytes()).unwrap(),
            Ok(())
        );
        // The flag on a surface's block.
        assert_eq!(
            r.pages_flagged(
                BLOCK + 0x10000,
                0,
                &[(12, 1)],
                page,
                RGFX_SURFACE_PAGES_READ_ONLY
            ),
            RGFX_STATUS_INVALID_ARGUMENT
        );
    }

    /// A buffer made over a block of pages its process maps read-only is counted in the
    /// degradation counts, once each, with its bytes' KiB, of their sum rounded up
    /// (`read-only-pages-buffers`, `read-only-pages-kib`); a buffer over a writable pages block,
    /// with bit 24 or without, and one refused over the read-only block are not
    #[test]
    fn a_buffer_over_read_only_pages_is_counted_with_its_bytes() {
        let mut r = rig(16);
        let page = r.page;
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        let writable = BLOCK + 0x8000;
        let length = 4 * page;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 4)], length, read_only),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.pages_flagged(writable, 0, &[(8, 4)], length, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        // The process's counts, which another test in it may have counted before.
        let counted = |code: &str| {
            (reims_vgpu_vulkan::answer::degradation_counts().into_iter())
                .find(|(c, _)| c == code)
                .map_or(0, |(_, n)| n)
        };
        let codes = (READ_ONLY_PAGES_BUFFERS, READ_ONLY_PAGES_KIB);
        let counts = || (counted(codes.0), counted(codes.1));
        let (buffers, kib) = counts();
        let bit = READ_ONLY_OPTION;
        assert_eq!(r.pages_buffer_of(10, 0, writable, 0, page, 0), Ok(()));
        assert_eq!(r.pages_buffer_of(11, 0, writable, 0, page, bit), Ok(()));
        assert_eq!(
            r.pages_buffer_of(12, 0, BLOCK, 0, page, 0),
            Err(DecodeError::Refused)
        );
        assert_eq!(counts(), (buffers, kib), "none counted");
        // 0x1001 and 0x3ff bytes: 5 KiB together, where each rounded up alone would be 6.
        assert_eq!(r.pages_buffer_of(13, 0, BLOCK, 0, 0x1001, bit), Ok(()));
        assert_eq!(counts().0, buffers + 1);
        assert_eq!(r.pages_buffer_of(14, 0, BLOCK, 0, 0x3ff, bit), Ok(()));
        assert_eq!(counts(), (buffers + 2, kib + 5));
    }

    /// A read-only pages block that is not unchanging is counted by the why its `SURFACE_PAGES`
    /// carries in bits 8 to 11, with its bytes and page runs ([`whys`]); a writable block, an
    /// unchanging one and their whys are not. A texture made over a buffer over such a block is
    /// counted by the why too, with the 4 KiB pages and page runs of its range
    /// ([`SurfaceViews::read_only_range`]), and one over a writable block is not
    #[test]
    fn a_read_only_pages_block_and_its_textures_are_counted_by_the_guests_why() {
        let mut r = rig(16);
        let page = r.page;
        r.dec.hold_resource_ids(0, 1);
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        let why = |n: u32| n << RGFX_SURFACE_PAGES_WHY_SHIFT;
        let shadowed = read_only | why(RGFX_PAGES_WHY_SHADOWED);
        let (writable, unchanging) = (BLOCK + 0x8000, BLOCK + 0xc000);
        let counts = |r: &Rig| r.dec.shared.surface_views.lock().read_only_whys();
        let before = counts(&r);
        // Two runs, apart.
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 2), (4, 2)], 4 * page, shadowed),
            RGFX_STATUS_OK
        );
        let flags = RGFX_SURFACE_PAGES_PRIVATE | why(RGFX_PAGES_WHY_SHADOWED);
        assert_eq!(
            r.pages_flagged(writable, 0, &[(8, 2)], 2 * page, flags),
            RGFX_STATUS_OK
        );
        let flags = shadowed | RGFX_SURFACE_PAGES_UNCHANGING;
        assert_eq!(
            r.pages_flagged(unchanging, 0, &[(12, 2)], 2 * page, flags),
            RGFX_STATUS_OK
        );
        let after = counts(&r);
        let shadowed_why = RGFX_PAGES_WHY_SHADOWED as usize;
        assert_eq!(
            after[shadowed_why],
            whys::WhyCounts {
                blocks: before[shadowed_why].blocks + 1,
                bytes: before[shadowed_why].bytes + 4 * page,
                runs: before[shadowed_why].runs + 2,
                most_runs: before[shadowed_why].most_runs.max(2),
            }
        );
        for (i, (now, was)) in after.iter().zip(&before).enumerate() {
            if i != shadowed_why {
                assert_eq!(now, was, "why {i}");
            }
        }
        // A range in the first run, and one over both, by 4 KiB pages.
        let views = &r.dec.shared.surface_views;
        let range = views.lock().read_only_range(BLOCK, 0x10, 0x100);
        let expected = |bytes, runs| whys::TextureRange {
            why: RGFX_PAGES_WHY_SHADOWED as u8,
            bytes,
            runs,
            block_bytes: 4 * page,
            block_runs: 2,
        };
        assert_eq!(range, Some(expected(4096, 1)));
        let range = views.lock().read_only_range(BLOCK, 2 * page - 0x200, 0x400);
        assert_eq!(range, Some(expected(8192, 2)));
        assert_eq!(
            views.lock().read_only_range(BLOCK, 4 * page - 0x10, 0x20),
            None
        );
        assert_eq!(views.lock().read_only_range(writable, 0, 0x100), None);
        assert_eq!(views.lock().read_only_range(unchanging, 0, 0x100), None);
        // Textures over buffers over the blocks: counted over the read-only one alone.
        let counted = |code: &str| {
            (reims_vgpu_vulkan::answer::degradation_counts().into_iter())
                .find(|(c, _)| c == code)
                .map_or(0, |(_, n)| n)
        };
        let code = whys::TEXTURE_CODES[shadowed_why];
        let textures = counted(code);
        assert_eq!(
            r.pages_buffer_of(10, 0, BLOCK, 0, 4 * page, READ_ONLY_OPTION),
            Ok(())
        );
        assert_eq!(r.pages_buffer_of(11, 0, writable, 0, 2 * page, 0), Ok(()));
        let texture = |obj_id, resource_id, buffer_obj_id, offset| RgfxTextureFromBuffer {
            header: header(RGFX_CMD_TEXTURE_FROM_BUFFER),
            obj_id,
            resource_id,
            buffer_obj_id,
            offset,
            bytes_per_row: 32 * 8,
            desc: RgfxTextureDescriptor {
                pixel_format: 110,
                texture_type: 2,
                width: 32,
                height: 4,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1,
                ..RgfxTextureDescriptor::default()
            },
        };
        let m = texture(12, 0x41, 10, 2 * page - 0x200);
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        assert_eq!(counted(code), textures + 1);
        let m = texture(13, 0x42, 11, 0);
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        assert_eq!(counted(code), textures + 1);
    }

    /// Where the platform places pinned objects only in its known blocks (metal2vulkan-runtime's),
    /// which makes a buffer over a block of pages its process maps read-only over the pages and
    /// drops none of its GPU writes, a blit command that writes such a buffer is counted
    /// ([`READ_ONLY_PAGES_WRITES`]): a copy into it or a fill of it, not a copy out of it, nor a
    /// write of a buffer over writable pages. On a platform that places them anywhere none is
    #[test]
    fn a_blit_write_of_a_read_only_pages_buffer_is_counted_where_pins_lie_in_known_blocks() {
        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, RGFX_OP_BLIT_FILL_BUFFER,
            RgfxBlitOpCopyBufferToBuffer, RgfxBlitOpFillBuffer,
        };
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::raise::OnFault;

        let mut r = rig(16);
        let page = r.page;
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        let writable = BLOCK + 0x8000;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(0, 4)], 4 * page, read_only),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.pages_flagged(writable, 0, &[(8, 4)], 4 * page, RGFX_SURFACE_PAGES_PRIVATE),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.pages_buffer_of(10, 0, BLOCK, 0, page, READ_ONLY_OPTION),
            Ok(())
        );
        assert_eq!(r.pages_buffer_of(11, 0, writable, 0, page, 0), Ok(()));
        // The process's count, which another test in it may have counted before.
        let counted = || {
            (reims_vgpu_vulkan::answer::degradation_counts().into_iter())
                .find(|(c, _)| c == READ_ONLY_PAGES_WRITES)
                .map_or(0, |(_, n)| n)
        };
        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer(OnFault::Return).unwrap().unwrap();
        let enc = cb.blit_encoder(OnFault::Return).unwrap().unwrap();
        let fill = |obj_id: u64| {
            let m = RgfxBlitOpFillBuffer {
                buffer_obj_id: obj_id,
                range_location: 0,
                range_length: 16,
                value: 0xab,
                reserved_19: [0; 7],
            };
            let body = m.as_bytes().to_vec();
            let op = super::super::blit::decode_op(
                RGFX_OP_BLIT_FILL_BUFFER,
                &body,
                &r.dec,
                &enc,
                OnFault::Return,
            );
            assert!(op.unwrap());
        };
        let copy = |source: u64, destination: u64| {
            let m = RgfxBlitOpCopyBufferToBuffer {
                source_buffer_obj_id: source,
                destination_buffer_obj_id: destination,
                source_offset: 0,
                destination_offset: 0,
                size: 16,
            };
            let body = m.as_bytes().to_vec();
            let op = super::super::blit::decode_op(
                RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER,
                &body,
                &r.dec,
                &enc,
                OnFault::Return,
            );
            assert!(op.unwrap());
        };
        let before = counted();
        fill(10);
        copy(11, 10);
        assert_eq!(counted(), before, "its buffers lie over copies");
        r.dec.set_pins_in_blocks();
        fill(10);
        copy(11, 10);
        assert_eq!(counted(), before + 2, "a fill of it and a copy into it");
        copy(10, 11);
        fill(11);
        assert_eq!(
            counted(),
            before + 2,
            "a copy out of it, a writable block's buffer"
        );
    }

    /// A read-only pages block's view is mapped with no import: its buffers, of bit 24, lie over
    /// copies of its pages, which read the view, so its first `BUFFER_OVER_PAGES` makes the
    /// buffer alone. At the release the cache keeps the view as it is, which a later read-only
    /// block over the same runs takes, where a writable block over them, whose buffers lie in the
    /// view's import, makes a view of its own; and a writable block's view, with its import,
    /// serves a writable block and a surface's block again, where the read-only one does not
    #[test]
    fn a_read_only_pages_block_s_view_holds_no_import() {
        let mut r = rig(16);
        let page = r.page;
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        let destroy = |r: &mut Rig, obj_id: u64| {
            let m = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        };
        let release = |r: &mut Rig, block: u64| {
            r.dec
                .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
            r.dec.flush_surfaces();
        };
        let made = |r: &Rig, mark| {
            let sels = r.p.call_log().sels_since(mark);
            let buffers = sels.iter().filter(|s| **s == "newBufferWithDescriptor:");
            (buffers.count(), sels.contains(&"mach_vm_allocate"))
        };
        let runs = [(5, 2), (1, 1)];
        assert!(r.ram.write(RAM + 5 * page + 0x10, b"fifth"));
        assert!(r.ram.write(RAM + page, b"first"));
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &runs, 3 * page, read_only),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_buffer_of(10, 0, BLOCK, 0x10, 3 * page - 0x10, READ_ONLY_OPTION),
            Ok(())
        );
        assert_eq!(made(&r, mark), (1, true), "a view mapped, the buffer alone");
        let first = r.private_view(BLOCK);
        assert!(
            (r.dec.views_of_surfaces().private[&BLOCK].view)
                .as_ref()
                .is_some_and(|(_, import)| import.is_none())
        );
        // The buffer reads the guest's pages, in their order.
        let (_, contents) = r.buffer_at(10);
        let fake = r.p.fake_vm();
        assert_eq!(fake.read(contents, 5).unwrap(), b"fifth");
        assert_eq!(
            fake.read(contents.wrapping_add(2 * page - 0x10), 5)
                .unwrap(),
            b"first"
        );
        destroy(&mut r, 10);
        release(&mut r, BLOCK);
        assert_eq!(
            r.dec.views_of_surfaces().len(),
            (0, 1),
            "the cache keeps it"
        );
        assert_eq!(
            Arc::strong_count(&first),
            2,
            "the test and the cache hold the view, with no import"
        );

        // A writable block over the same runs: a view of its own, with its import.
        let writable = BLOCK + 0x8000;
        assert_eq!(
            r.pages_flagged(writable, 0, &runs, 3 * page, private),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_buffer(11, 0, writable, 0, page), Ok(()));
        assert_eq!(
            made(&r, mark),
            (2, true),
            "a view mapped, its import and the buffer"
        );
        let own = r.private_view(writable);
        assert!(!Arc::ptr_eq(&first, &own));

        // A read-only block over them takes the cached view, with no import made.
        let again = BLOCK + 0x18000;
        assert_eq!(
            r.pages_flagged(again, 0, &runs, 3 * page, read_only),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_buffer_of(12, 0, again, 0, page, READ_ONLY_OPTION),
            Ok(())
        );
        assert_eq!(made(&r, mark), (1, false), "the buffer alone");
        assert!(Arc::ptr_eq(&first, &r.private_view(again)));

        // The writable block's view, released, serves a writable block again, with its import.
        destroy(&mut r, 11);
        release(&mut r, writable);
        let later = BLOCK + 0x20000;
        assert_eq!(
            r.pages_flagged(later, 0, &runs, 3 * page, private),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_buffer(13, 0, later, 0, page), Ok(()));
        assert_eq!(made(&r, mark), (1, false), "the buffer alone");
        assert!(Arc::ptr_eq(&own, &r.private_view(later)));
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!((c.private, c.private_reused), (2, 2));
        // A surface's block over them takes the cached view with an import, ahead of whose place
        // in the cache the read-only one lies.
        let surface = BLOCK + 0x10000;
        assert_eq!(r.pages(surface, &runs, 3 * page), RGFX_STATUS_OK);
        assert!(Arc::ptr_eq(&own, &r.view(surface)));
        assert_eq!(r.dec.views_of_surfaces().counts().reused, 1);
    }

    /// A `BUFFER_OVER_PAGES` is the sender's own pages block's alone: a block the sender does not
    /// hold is a bad reference, and a surface's block, a block with no view, or a pages block
    /// made for another context, refused
    #[test]
    fn a_pages_buffer_takes_only_the_sender_s_own_pages_block() {
        let mut r = rig(8);
        let page = r.page;
        let (two, three) = (BLOCK, BLOCK + 0x4000);
        r.dec.region.grant(2, two, 0x2000);
        r.dec.region.grant(3, three, 0x2000);
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(two, 2, &[(1, 1)], page, private),
            RGFX_STATUS_OK
        );
        // Context 2's pages block lies in context 3's block: the kext never makes one so.
        assert_eq!(
            r.pages_flagged(three, 2, &[(2, 1)], page, private),
            RGFX_STATUS_OK
        );
        let obj = |context: u64, n: u64| (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;

        r.dec.set_context(Some(3));
        assert_eq!(
            r.pages_buffer(obj(3, 1), 0, two, 0, page),
            Err(DecodeError::BadReference),
            "context 2's block"
        );
        assert_eq!(
            r.pages_buffer(obj(3, 1), 0, three, 0, page),
            Err(DecodeError::Refused),
            "a pages block made for context 2"
        );
        r.dec.set_context(Some(2));
        assert_eq!(r.pages_buffer(obj(2, 1), 0, two, 0, page), Ok(()));
        // A surface's block, and one with no view.
        assert_eq!(r.pages_cached(two, &[(3, 1)], page, true), RGFX_STATUS_OK);
        assert_eq!(
            r.pages_buffer(obj(2, 2), 0, two, 0, page),
            Err(DecodeError::Refused)
        );
        r.dec.region.grant(2, BLOCK + 0x8000, 0x2000);
        assert_eq!(
            r.pages_buffer(obj(2, 2), 0, BLOCK + 0x8000, 0, page),
            Err(DecodeError::Refused)
        );
    }

    /// A pages block of one run holds a heap over the guest's RAM itself, not over its view, at
    /// the guest's address, rounded up to Metal's page: a buffer placed in it lies at the heap's
    /// address plus its offset, and the block is in use while either lives. A surface's block,
    /// one with no view, a heap past the run or of no bytes, and another context's block are
    /// refused; a block outside the processes' is a bad reference
    #[test]
    fn a_pages_block_of_one_run_holds_a_heap_over_the_guest_s_ram() {
        let mut r = rig(16);
        let page = r.page;
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(2, 4)], 4 * page, private),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_heap(20, BLOCK, 4 * page - 0x100), Ok(()));
        assert_eq!(
            r.p.call_log().sels_since(mark),
            ["newHeapWithDescriptor:"],
            "one heap, with no mapping made"
        );
        let calls = r.p.call_log().since(mark);
        let first = r.ram_base().wrapping_add(2 * page);
        assert_eq!(
            calls[0].args[..2],
            [Arg::Ptr(first.addr()), Arg::U64(4 * page)],
            "over the run's pages where the guest's RAM is mapped, whole pages of Metal's"
        );
        assert!(r.dec.span_in_use(BLOCK, 0x2000));
        let at = RgfxBufferAtOffset {
            header: header(RGFX_CMD_BUFFER_AT_OFFSET),
            obj_id: 21,
            heap_obj_id: 20,
            offset: page,
            length: 0x100,
            options: 0,
            reserved_34: 0,
        };
        assert_eq!(r.dec.decode(&r.device, at.as_bytes()).unwrap(), Ok(()));
        let (gpu_address, _) = r.buffer_at(21);
        assert_eq!(gpu_address, 0x2_0000_0000 + 20 * 0x100_0000 + page);

        // Refusals.
        assert_eq!(r.pages(BLOCK + 0x8000, &[(12, 1)], page), RGFX_STATUS_OK);
        assert_eq!(
            r.pages_heap(22, BLOCK + 0x8000, page),
            Err(DecodeError::Refused),
            "a surface's block"
        );
        assert_eq!(
            r.pages_heap(22, BLOCK + 0xc000, page),
            Err(DecodeError::Refused),
            "no view"
        );
        assert_eq!(
            r.pages_heap(22, BLOCK, 4 * page + 1),
            Err(DecodeError::Refused),
            "past the run"
        );
        assert_eq!(r.pages_heap(22, BLOCK, 0), Err(DecodeError::Refused));
        assert_eq!(r.pages_heap(22, 0, page), Err(DecodeError::BadReference));
        r.dec.region.grant(3, BLOCK, 0x2000);
        r.dec.set_context(Some(3));
        let obj = (3 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
        assert_eq!(
            r.pages_heap(obj, BLOCK, page),
            Err(DecodeError::Refused),
            "a pages block made for context 0"
        );
        r.dec.set_context(None);

        // The block is in use while the buffer or the heap lives.
        for obj_id in [20, 21] {
            assert!(r.dec.span_in_use(BLOCK, 0x2000));
            let destroy = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        }
        assert!(!r.dec.span_in_use(BLOCK, 0x2000));
    }

    /// A pages block of several runs, a guest's slab of plain pages, holds a heap over its view,
    /// made by the heap where no buffer made it before: the heap's bytes are the view's, whose
    /// pages are the guest's runs in their order, a buffer placed in it lies at the heap's address
    /// plus its offset, and the heap records the view's bytes for a CPU copy placed in it. The
    /// block is in use while the heap lives, so its release, which lets go of the view, is refused
    /// until the heap's destroy; a heap past the view is refused
    #[test]
    fn a_pages_block_of_several_runs_holds_a_heap_over_its_view() {
        let mut r = rig(16);
        let page = r.page;
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(8, 1), (3, 2), (12, 1)], 4 * page, private),
            RGFX_STATUS_OK
        );
        assert!(!r.has_private_view(BLOCK));
        assert_eq!(
            r.pages_heap(20, BLOCK, 4 * page + 1),
            Err(DecodeError::Refused),
            "past the view"
        );
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_heap(20, BLOCK, 4 * page - 0x100), Ok(()));
        let view = r.private_view(BLOCK);
        assert_eq!(view.length(), 4 * page);
        let heap = r.p.call_log().since(mark);
        let heap = heap
            .iter()
            .rfind(|c| c.sel == "newHeapWithDescriptor:")
            .expect("a heap");
        assert_eq!(
            heap.args[..2],
            [Arg::Ptr(view.base().addr()), Arg::U64(4 * page)],
            "over the view, whole pages of Metal's"
        );
        assert_eq!(r.dec.ram_of(20), Some((view.base(), 4 * page)));
        // The view maps the runs in their order: its second page is guest page 3, and what the
        // GPU writes there reaches it.
        assert!(r.ram.write(RAM + 3 * page, b"third"));
        let fake = r.p.fake_vm();
        assert_eq!(
            fake.read(view.base().wrapping_add(page), 5).unwrap(),
            b"third"
        );
        assert!(fake.write(view.base().wrapping_add(3 * page), b"GPU"));
        fake.sync();
        let mut got = [0u8; 3];
        assert!(r.ram.read(RAM + 12 * page, &mut got));
        assert_eq!(&got, b"GPU");
        let at = RgfxBufferAtOffset {
            header: header(RGFX_CMD_BUFFER_AT_OFFSET),
            obj_id: 21,
            heap_obj_id: 20,
            offset: page,
            length: 0x100,
            options: 0,
            reserved_34: 0,
        };
        assert_eq!(r.dec.decode(&r.device, at.as_bytes()).unwrap(), Ok(()));
        let (gpu_address, _) = r.buffer_at(21);
        assert_eq!(gpu_address, 0x2_0000_0000 + 20 * 0x100_0000 + page);
        // A second heap over the same block takes the view made.
        let mark = r.p.call_log().mark();
        assert_eq!(r.pages_heap(22, BLOCK, page), Ok(()));
        assert_eq!(
            r.p.call_log().sels_since(mark),
            ["newHeapWithDescriptor:"],
            "no mapping made again"
        );
        assert!(Arc::ptr_eq(&r.private_view(BLOCK), &view));
        // The block is in use, its view kept, while a heap or the buffer lives.
        for obj_id in [21, 22, 20] {
            assert!(r.dec.span_in_use(BLOCK, 0x2000));
            let destroy = RgfxObjectDestroy {
                header: header(RGFX_CMD_OBJECT_DESTROY),
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        }
        assert!(!r.dec.span_in_use(BLOCK, 0x2000));
        assert!(r.has_private_view(BLOCK));
    }

    /// `MTLResourceStorageModeManaged`, as a resource's options.
    const STORAGE_MODE_MANAGED_OPTION: u32 = 1 << 4;

    /// A heap over a pages block's view holds the view, and so its mapping, until the platform
    /// runs its deallocator, which may be well after the heap went (the Vulkan platform runs it
    /// from rt's release of its import of the view's bytes, once rt freed it): the heap's destroy,
    /// the block's release and the cache letting go of the view unmap nothing before, and the view
    /// goes once the deallocator ran
    #[test]
    fn a_heap_over_a_pages_block_s_view_keeps_it_mapped_until_its_deallocator_ran() {
        let mut r = rig(64);
        let page = r.page;
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(8, 1), (3, 2), (12, 1)], 4 * page, private),
            RGFX_STATUS_OK
        );
        r.p.world().run_deallocators_late();
        assert_eq!(r.pages_heap(20, BLOCK, 4 * page), Ok(()));
        let view = r.private_view(BLOCK);
        let (at, gone) = (view.base().addr(), Arc::downgrade(&view));
        drop(view);
        r.destroy(20);
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        fill_the_cache(&mut r, BLOCK + 0x8000, 20);
        r.dec.flush_surfaces();
        assert!(
            gone.upgrade().is_some(),
            "the heap's deallocator holds the view"
        );
        assert_eq!(r.torn_down(at), 0, "mapped until the deallocator ran");
        r.p.world().run_late_deallocators();
        r.dec.flush_surfaces();
        assert!(
            gone.upgrade().is_none(),
            "the view went with the deallocator"
        );
        assert_eq!(r.torn_down(at), 1);
        let dropped = r.p.world().handles_dropped_in_deallocators();
        assert!(
            dropped.is_empty(),
            "let go of in a deallocator: {dropped:?}"
        );
    }

    /// A `Managed` buffer placed in a heap over a pages block's view (`BUFFER_MANAGED_AT_OFFSET`),
    /// a no-copy buffer over the view's bytes, holds the view itself until the platform runs its
    /// deallocator, though the heap, and the heap's own hold, went first
    #[test]
    fn a_managed_buffer_in_a_heap_over_a_view_keeps_it_mapped_until_its_deallocator_ran() {
        let mut r = rig(64);
        let page = r.page;
        r.dec.set_unified_memory(false);
        r.dec.hold_resource_ids(0, 0);
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(8, 1), (3, 2), (12, 1)], 4 * page, private),
            RGFX_STATUS_OK
        );
        assert_eq!(r.pages_heap(20, BLOCK, 4 * page), Ok(()));
        assert_eq!(r.managed_at(21, 20, page, 0x100), Ok(()));
        let view = r.private_view(BLOCK);
        let (at, gone) = (view.base().addr(), Arc::downgrade(&view));
        drop(view);
        // The heap goes, its deallocator run at once.
        r.destroy(20);
        r.p.world().run_deallocators_late();
        r.destroy(21);
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        fill_the_cache(&mut r, BLOCK + 0x8000, 20);
        r.dec.flush_surfaces();
        assert!(
            gone.upgrade().is_some(),
            "the buffer's deallocator holds the view"
        );
        assert_eq!(r.torn_down(at), 0, "mapped until the deallocator ran");
        r.p.world().run_late_deallocators();
        r.dec.flush_surfaces();
        assert!(
            gone.upgrade().is_none(),
            "the view went with the deallocator"
        );
        assert_eq!(r.torn_down(at), 1);
        let dropped = r.p.world().handles_dropped_in_deallocators();
        assert!(
            dropped.is_empty(),
            "let go of in a deallocator: {dropped:?}"
        );
    }

    /// A heap over a pages block of one run, over the guest's RAM itself, holds the platform's
    /// lease on the RAM, which keeps it mapped, until the platform runs its deallocator, as a
    /// `Managed` buffer placed in it does: their destroys let go of the entries' holds alone, and
    /// the deallocators of the rest
    #[test]
    fn a_heap_over_a_run_of_the_guest_s_ram_holds_its_lease_until_its_deallocator_ran() {
        let lease: Lease = Arc::new(());
        let mut r = rig_leased(16, Arc::clone(&lease));
        let holds = || Arc::strong_count(&lease);
        let page = r.page;
        r.dec.set_unified_memory(false);
        r.dec.hold_resource_ids(0, 0);
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(2, 4)], 4 * page, private),
            RGFX_STATUS_OK
        );
        r.p.world().run_deallocators_late();
        let before = holds();
        assert_eq!(r.pages_heap(20, BLOCK, 4 * page), Ok(()));
        assert_eq!(holds(), before + 2, "the heap's entry and its deallocator");
        assert_eq!(r.managed_at(21, 20, page, 0x100), Ok(()));
        assert_eq!(holds(), before + 3, "and the buffer's deallocator");
        r.destroy(20);
        r.destroy(21);
        r.dec.flush_surfaces();
        assert_eq!(
            holds(),
            before + 2,
            "the deallocators, not yet run, hold it"
        );
        r.p.world().run_late_deallocators();
        assert_eq!(holds(), before);
        let dropped = r.p.world().handles_dropped_in_deallocators();
        assert!(
            dropped.is_empty(),
            "let go of in a deallocator: {dropped:?}"
        );
    }

    /// A pages block's runs are checked as a surface's: runs outside guest RAM, not whole pages,
    /// or not summing to its length make no view, are refused and counted, and a block flagged
    /// both private and cached is a pages block, with no device cache
    #[test]
    fn bad_pages_block_runs_make_no_view() {
        let mut r = rig(8);
        let page = r.page;
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[], 0, private),
            RGFX_STATUS_REFUSED
        );
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(1, 1)], 2 * page, private),
            RGFX_STATUS_REFUSED
        );
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(100, 1)], page, private),
            RGFX_STATUS_REFUSED,
            "outside guest RAM"
        );
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!((c.private, c.bad_runs, c.not_mapped), (0, 2, 1));
        assert_eq!(r.dec.views_of_surfaces().private_len(), 0);
        assert_eq!(
            r.pages_buffer(10, 0, BLOCK, 0, page),
            Err(DecodeError::Refused)
        );
        let both = private | RGFX_SURFACE_PAGES_CACHED;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[(1, 1)], page, both),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().buffer(BLOCK).is_none());
        assert_eq!(r.pages_buffer(10, 0, BLOCK, 0, page), Ok(()));
    }

    /// At its context's close a pages block's view goes, as the kext frees the block with no
    /// release; another context's stays
    #[test]
    fn a_closed_context_s_pages_views_go() {
        let mut r = rig(8);
        let page = r.page;
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        assert_eq!(
            r.pages_flagged(BLOCK, 2, &[(1, 1)], page, private),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.pages_flagged(BLOCK + 0x4000, 3, &[(2, 1)], page, private),
            RGFX_STATUS_OK
        );
        let obj = |context: u64, n: u64| (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        assert_eq!(r.pages_buffer(obj(2, 1), 0, BLOCK, 0, page), Ok(()));
        assert_eq!(
            r.pages_buffer(obj(3, 1), 0, BLOCK + 0x4000, 0, page),
            Ok(())
        );
        let view = r.private_view(BLOCK);
        r.dec.drop_context(&r.device, 2);
        assert_eq!(r.dec.views_of_surfaces().private_len(), 1);
        assert_eq!(Arc::strong_count(&view), 1);
        let _ = r.private_view(BLOCK + 0x4000);
    }

    /// With no memory map the device has no `SURFACE_PAGES` and makes no view
    #[test]
    fn no_memory_map_makes_no_view() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let size = BLOCK + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(Region::new(size as usize).unwrap());
        let dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        assert!(!dec.surface_pages_available());
        let m = RgfxSurfacePages {
            header: header(RGFX_CMD_SURFACE_PAGES),
            run_count: 1,
            block_offset: BLOCK,
            block_size: 0x2000,
            runs_offset: BLOCK + 0x1000,
            length: 0x4000,
            ..RgfxSurfacePages::default()
        };
        let runs = [RgfxPageRun {
            address: RAM,
            length: 0x4000,
        }];
        assert_eq!(
            dec.surface_pages(&device, &m, &runs, 0),
            RGFX_STATUS_REFUSED
        );
    }

    /// A `VT_MESSAGE`'s bytes (`guest_bytes`) are the first `length` bytes its runs hold, read
    /// no further: a run after them that the memory map does not hold, here one near 2^63 bytes
    /// long, is not walked, and the bytes are the first run's. A `length` past the guest's RAM,
    /// which only runs that name the RAM again and again hold, is refused before anything is read
    #[test]
    fn a_vt_message_s_bytes_are_read_no_further_than_its_length() {
        let r = rig(4);
        let ram = 4 * r.page;
        assert!(r.ram.write(RAM, b"message"));
        let far = [(RAM, ram), (RAM, 1 << 62)];
        assert_eq!(r.dec.guest_bytes(&far, 7).as_deref(), Some(&b"message"[..]));
        let again = vec![(RAM, ram); 64];
        let once = r.dec.guest_bytes(&again, ram).map(|b| b.len());
        assert_eq!(once, Some(usize::try_from(ram).unwrap()), "the RAM once");
        assert_eq!(
            r.dec.guest_bytes(&again, ram + 1),
            None,
            "past the guest's RAM"
        );
        assert_eq!(
            r.dec.guest_bytes(&again, 64 * ram),
            None,
            "the RAM 64 times"
        );
    }

    /// The host's pages of a `SURFACE_PAGES`'s runs (`host_runs`), which its begin takes before
    /// the runs are checked, cost no more than the guest's RAM: runs that name the RAM again and
    /// again walk no more pages than the memory map holds, and name the RAM once
    #[test]
    fn runs_that_name_the_ram_again_walk_it_once() {
        let r = rig(4);
        let ram = 4 * r.page;
        let host = r.ram.host_addr(RAM).unwrap().addr().to_u64();
        let again = vec![
            RgfxPageRun {
                address: RAM,
                length: ram,
            };
            1024
        ];
        let views = r.dec.shared.surface_views.lock();
        assert_eq!(
            views.host_pages(&again).len(),
            usize::try_from(ram / GUEST_PAGE).unwrap()
        );
        assert_eq!(
            views.host_runs(&again),
            std::slice::from_ref(&(host..host + ram))
        );
    }

    /// A run of a `SURFACE_PAGES` near 2^63 bytes long from the RAM's first page is walked only
    /// over the RAM: its host pages are the RAM's, at once
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: a thread and real time bound the walk
    fn a_run_past_the_ram_is_walked_only_over_it() {
        let r = rig(4);
        let ram = 4 * r.page;
        let host = r.ram.host_addr(RAM).unwrap().addr().to_u64();
        let shared = Arc::clone(&r.dec.shared);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .spawn(move || {
                let far = RgfxPageRun {
                    address: RAM,
                    length: 1 << 63,
                };
                let _ = tx.send(shared.surface_views.lock().host_runs(&[far]));
            })
            .unwrap();
        let Ok(walked) = rx.recv_timeout(std::time::Duration::from_secs(10)) else {
            // The walk holds the views' lock: the rig is not dropped, which would wait for it.
            std::mem::forget(r);
            panic!("the walk of a run near 2^63 bytes did not end in 10 s");
        };
        assert_eq!(walked, std::slice::from_ref(&(host..host + ram)));
    }

    /// A one-page `SURFACE_PAGES` of the block at `BLOCK` over the RAM's second page, and its
    /// run.
    fn one_page_pages(page: u64) -> (RgfxSurfacePages, [RgfxPageRun; 1]) {
        let m = RgfxSurfacePages {
            header: header(RGFX_CMD_SURFACE_PAGES),
            run_count: 1,
            block_offset: BLOCK,
            block_size: 0x3000,
            runs_offset: BLOCK + 0x2000,
            length: page,
            ..RgfxSurfacePages::default()
        };
        let runs = [RgfxPageRun {
            address: RAM + page,
            length: page,
        }];
        (m, runs)
    }

    /// A `SURFACE_PAGES` begun before the device's reset, whose count ring 0 reads with no lock
    /// held, makes nothing and answers nothing, as when its begin took the views' lock: its
    /// carry-out after the reset finds the count raised. One begun after the reset reads it
    /// raised, and makes its view
    #[test]
    fn a_pages_begun_before_a_reset_makes_nothing_and_one_after_makes_its_view() {
        let r = rig(64);
        let (m, runs) = one_page_pages(r.page);
        let settle = r.dec.begin_surface_pages(BLOCK);
        r.dec.shared.surface_views.lock().reset();
        assert_eq!(
            (r.dec).carry_out_surface_pages(&r.device, &m, &runs, 0, None, &settle),
            None,
            "nothing is owed: the device was reset since its begin"
        );
        drop(settle);
        assert!(
            !r.dec.views_of_surfaces().by_block.contains_key(&BLOCK),
            "and nothing made"
        );
        let settle = r.dec.begin_surface_pages(BLOCK);
        assert_eq!(
            (r.dec).carry_out_surface_pages(&r.device, &m, &runs, 0, None, &settle),
            Some(RGFX_STATUS_OK)
        );
        drop(settle);
        assert!(r.dec.views_of_surfaces().by_block.contains_key(&BLOCK));
    }

    /// Ring 0's begins racing the device's resets on another thread: each `SURFACE_PAGES` makes
    /// its view and answers, or, only where a reset came since its begin, makes nothing and
    /// answers nothing; after the resets one answers as before
    #[test]
    fn pages_begun_while_resets_race_answer_or_owe_nothing_after_one() {
        const ROUNDS: u64 = 200;
        let r = rig(64);
        let (m, runs) = one_page_pages(r.page);
        let shared = Arc::clone(&r.dec.shared);
        let resets = std::thread::Builder::new()
            .name("views-resets-test".into())
            .spawn(move || {
                for _ in 0..ROUNDS {
                    shared.surface_views.lock().reset();
                    std::thread::yield_now();
                }
            })
            .expect("a test thread");
        for _ in 0..ROUNDS {
            let settle = r.dec.begin_surface_pages(BLOCK);
            let status = (r.dec).carry_out_surface_pages(&r.device, &m, &runs, 0, None, &settle);
            let now = r.dec.shared.views_resets.load(Ordering::Acquire);
            match status {
                Some(status) => assert_eq!(status, RGFX_STATUS_OK),
                None => assert!(
                    now > settle.resets,
                    "nothing is owed only where a reset came since its begin"
                ),
            }
            drop(settle);
        }
        resets.join().expect("the resets ended");
        let settle = r.dec.begin_surface_pages(BLOCK);
        assert_eq!(
            (r.dec).carry_out_surface_pages(&r.device, &m, &runs, 0, None, &settle),
            Some(RGFX_STATUS_OK)
        );
    }

    /// A `SURFACE_PAGES` takes its host pages, before it is carried out, from the guest's memory
    /// map the decoder keeps, with no lock held (`ring_host_runs`): none before the map is set, the
    /// map's once it is, as the views take them. The map is set once, at the device's make, and
    /// one given again is ignored, so neither the ring's nor the views' changes
    #[test]
    fn ring_0_takes_host_pages_from_the_map_set_once() {
        let p = Arc::new(FakePlatform::new());
        let page = p.vm().page_size();
        let size = BLOCK + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(Region::new(size as usize).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        let map_of = |ram: &GuestRam| {
            p.fake_vm().adopt(ram);
            let mut desc = MemoryMapDescriptor::new();
            for r in ram.ranges() {
                desc.add_range(GuestPhysicalRange {
                    physical_address: r.physical_address,
                    physical_length: r.physical().physical_length,
                    host_address: r.host(),
                });
            }
            MemoryMap::new(Arc::clone(&p), &desc).unwrap()
        };
        let runs = [RgfxPageRun {
            address: RAM,
            length: page,
        }];
        assert!(dec.ring_host_runs(&runs).is_empty(), "no map yet");
        let first = GuestRam::with_range(RAM, 4 * page).unwrap();
        dec.set_guest_memory(map_of(&first), Arc::new(()));
        let host = first.host_addr(RAM).unwrap().addr().to_u64();
        let first = host..host + page;
        let named = std::slice::from_ref(&first);
        assert_eq!(dec.ring_host_runs(&runs), named, "the map's");
        // Another map, which holds none of the runs' pages, given again.
        let second = GuestRam::with_range(RAM + 0x1000_0000, 4 * page).unwrap();
        dec.set_guest_memory(map_of(&second), Arc::new(()));
        assert_eq!(dec.ring_host_runs(&runs), named, "the first map is kept");
        assert_eq!(
            dec.shared.surface_views.lock().host_runs(&runs),
            named,
            "the views' too"
        );
    }

    /// The fake imports of [`released_pages_views_are_kept_at_most_32_none_of_their_imports_known`]:
    /// the addresses made, those forgotten for good (their imports then freed), and those known
    /// now, by each import's [`KnownSwitch`].
    type KnownLog = (Vec<u64>, Vec<u64>, std::collections::BTreeSet<u64>);

    /// View imports that log into `log` ([`KnownLog`]), each at its own address `apart` bytes
    /// after the one before.
    fn logged_imports(log: &Arc<Mutex<KnownLog>>, apart: u64) -> ViewImports<FakePlatform> {
        const IMPORTS: u64 = 0x6_0000_0000;
        let made = Arc::clone(log);
        Arc::new(move |_, _, _, _, then| {
            let at = IMPORTS + made.lock().0.len().to_u64() * apart;
            made.lock().0.push(at);
            made.lock().2.insert(at);
            let gone = Arc::clone(&made);
            let forget: Box<dyn FnOnce() + Send> = Box::new(move || {
                let mut log = gone.lock();
                log.1.push(at);
                log.2.remove(&at);
                drop(log);
                then();
            });
            let switched = Arc::clone(&made);
            let switch: KnownSwitch = Arc::new(move |know| {
                let mut log = switched.lock();
                match know {
                    true => log.2.insert(at),
                    false => log.2.remove(&at),
                };
                know
            });
            Some((at, forget, switch))
        })
    }

    /// Where the platform knows each pages block's view's import as a block (metal2vulkan-
    /// runtime's), a released block's view stays in the cache with its import, which the cache
    /// keeps forgotten for now: past the imports the unheld views keep ([`KEPT_IMPORTS`], set
    /// lower here) the oldest of them drops its import, forgotten for good (the platform then
    /// frees it), and stays; a view past its bytes ([`CACHED_BYTES`], set lower here) goes at its
    /// release, its import with it; and none of the imports the cache keeps is known
    #[test]
    fn released_pages_views_are_kept_within_the_bounds_none_of_their_imports_known() {
        let page = FakePlatform::new().vm().page_size();
        let bytes = 64 * page;
        let large = bytes / page + 1;
        let n = FILL + 1;
        let mut r = rig(n + large + 8);
        r.dec.views_of_surfaces().set_cache_bounds(bytes, FILL);
        let log: Arc<Mutex<KnownLog>> = Arc::default();
        r.dec.set_view_imports(logged_imports(&log, 0x1000_0000));
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        let mut made = Vec::new();
        for i in 0..n {
            let block = BLOCK + i * 0x4000;
            assert_eq!(
                r.pages_flagged(block, 0, &[(i, 1)], page, private),
                RGFX_STATUS_OK
            );
            let at = r.dec.pages_address(&r.device, block);
            assert!(log.lock().2.contains(&at), "known while its block lives");
            made.push(at);
            r.dec
                .block_released(&r.device, block, 0, || (), Box::new(|| ()), no_raise());
            r.dec.flush_surfaces();
            let kept = r.dec.views_of_surfaces().cache.kept();
            assert!(kept.imports <= FILL && kept.bytes <= bytes, "{kept:?} kept");
            assert!(
                log.lock().2.is_empty(),
                "a cached import known after release {i}"
            );
        }
        assert_eq!(
            r.dec.views_of_surfaces().len(),
            (0, n.to_usize()),
            "every view kept"
        );
        assert_eq!(r.dec.views_of_surfaces().counts().imports_dropped, 1);
        assert_eq!(
            log.lock().1,
            [made[0]],
            "the oldest's import forgotten, the rest kept"
        );

        // Past the cache's bytes: let go of at the release, its import with it.
        let big = BLOCK + n * 0x4000;
        assert_eq!(
            r.pages_flagged(big, 0, &[(n, large)], large * page, private),
            RGFX_STATUS_OK
        );
        let at = r.dec.pages_address(&r.device, big);
        r.dec
            .block_released(&r.device, big, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        assert_eq!(
            r.dec.views_of_surfaces().len().1,
            n.to_usize(),
            "not cached"
        );
        assert_eq!(log.lock().1, [made[0], at], "its import forgotten for good");
        assert!(log.lock().2.is_empty(), "none known");
    }

    /// With no view no block holds keeping its import ([`KEPT_IMPORTS`] set to 0 here), a
    /// released pages block's view that nothing else holds stays in the cache with its mapping
    /// alone: its release drops its import, forgotten for good, and the age's look after it finds
    /// none to drop. A block over the same runs takes the same view and imports its pages again,
    /// known at the new import's address, which the block's address answers, and the guest's
    /// bytes are read through it
    #[test]
    fn an_unheld_cached_view_drops_its_import_and_a_block_that_takes_it_imports_again() {
        let mut r = rig(16);
        let page = r.page;
        r.dec.views_of_surfaces().set_cache_bounds(CACHED_BYTES, 0);
        let log: Arc<Mutex<KnownLog>> = Arc::default();
        r.dec.set_view_imports(logged_imports(&log, 0x1000_0000));
        let private = RGFX_SURFACE_PAGES_PRIVATE;
        let runs = [(5, 1), (2, 1)];
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &runs, 2 * page, private),
            RGFX_STATUS_OK
        );
        let first = r.dec.pages_address(&r.device, BLOCK);
        let view = Arc::downgrade(&r.private_view(BLOCK));
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        r.dec.flush_surfaces();
        assert!(age_at(&r, 1_000_000_000), "the cache keeps the view");
        r.dec.flush_surfaces();
        {
            let views = r.dec.views_of_surfaces();
            assert_eq!(
                (views.len().1, views.cache.kept().imports),
                (1, 0),
                "the view kept, no import"
            );
            assert_eq!(views.counts().imports_dropped, 1);
        }
        assert_eq!(log.lock().1, [first], "its import forgotten for good");
        assert_eq!(view.strong_count(), 1, "the cache alone holds the view");

        // A block over the same runs: the same view, its pages imported again.
        let bytes = b"the app's bytes";
        assert!(r.ram.write(RAM + 5 * page, bytes));
        r.p.fake_vm().sync();
        let again = BLOCK + 0x8000;
        assert_eq!(
            r.pages_flagged(again, 0, &runs, 2 * page, private),
            RGFX_STATUS_OK
        );
        let at = r.dec.pages_address(&r.device, again);
        let taken = r.private_view(again);
        assert!(
            view.upgrade().is_some_and(|v| Arc::ptr_eq(&v, &taken)),
            "the cached view"
        );
        assert_eq!(
            log.lock().0,
            [first, at],
            "imported again, at its own address"
        );
        assert_ne!(at, first);
        assert!(log.lock().2.contains(&at), "known while its block lives");
        let c = r.dec.views_of_surfaces().counts();
        assert_eq!(
            (c.private, c.private_reused, c.imports_again),
            (1, 1, 1),
            "taken from the cache, imported again"
        );
        let imports = r.dec.views_of_surfaces().cache.kept().imports;
        assert_eq!(imports, 1, "the cache's import again");
        assert_eq!(
            r.p.fake_vm()
                .read(taken.base(), bytes.len().to_u64())
                .unwrap(),
            bytes
        );
    }

    /// A cache of many views that keep their mapping alone, their imports dropped, and a block's
    /// release that drops no import: no walk over the imports visits one of them. Each release
    /// that dropped an import walked only the views that hold one, its own here, counted through
    /// the cache's index of them, not the cache; while the cache holds no more imports in all
    /// than the bound, a release returns before any walk
    #[test]
    fn a_release_that_drops_no_import_visits_none_of_the_views_that_keep_their_mapping_alone() {
        const VIEWS: u64 = 64;
        let mut r = rig(VIEWS + 8);
        r.dec.views_of_surfaces().set_cache_bounds(CACHED_BYTES, 0);
        for i in 0..VIEWS {
            let block = BLOCK + (i % 16) * 0x4000;
            drop(pages_cycle(&mut r, block, &[(i, 1)], 10 + i));
        }
        {
            let views = r.dec.views_of_surfaces();
            assert_eq!(views.len().1, VIEWS.to_usize(), "every view kept");
            assert_eq!(
                views.counts().imports_dropped,
                VIEWS,
                "each release dropped its own"
            );
            assert_eq!(
                (views.cache.kept().imports, views.cache.imported_len()),
                (0, 0),
                "none holds an import, none indexed"
            );
            assert_eq!(
                views.imports_walked, VIEWS,
                "each release's walk visited its own view alone"
            );
        }

        // One import kept: the next release's stays within the bound, with no walk.
        r.dec.views_of_surfaces().set_cache_bounds(CACHED_BYTES, 1);
        drop(pages_cycle(&mut r, BLOCK, &[(VIEWS, 1)], 10 + VIEWS));
        let views = r.dec.views_of_surfaces();
        assert_eq!(views.counts().imports_dropped, VIEWS, "it dropped none");
        assert_eq!(views.imports_walked, VIEWS, "no view visited");
        assert_eq!(
            (views.cache.kept().imports, views.cache.imported_len()),
            (1, 1),
            "its import alone indexed"
        );
        assert_eq!(views.len().1, (VIEWS + 1).to_usize());
    }

    /// [`rt_pages_rig`]'s rig: the platform, its device, the test's RAM, what keeps the RAM's map,
    /// the decoder, and the host page's size.
    type RtPagesRig = (
        Arc<reims_vgpu_vulkan::RtPlatform>,
        <reims_vgpu_vulkan::RtPlatform as Platform>::Device,
        super::costs::Ram,
        Box<dyn std::any::Any + Send + Sync>,
        GraphicsDecoder<reims_vgpu_vulkan::RtPlatform>,
        u64,
    );

    /// The rt platform's decoder over `pages` host pages of the test's own RAM, with its view
    /// imports, for the tests of a pages block's view kept in the cache.
    fn rt_pages_rig(pages: u64) -> RtPagesRig {
        use reims_vgpu_vulkan::RtPlatform;
        use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;
        use reims_vgpu_vulkan::core::num::ToUsize as _;

        use crate::platform::ApiPlatform as _;

        let platform = RtPlatform::process();
        let device = platform.metal_device(None).expect("a GPU device");
        let imports = platform
            .view_imports()
            .expect("rt knows its views' imports");
        let page = platform.vm().page_size().max(GUEST_PAGE);
        let ram = super::costs::guest_ram(pages * page, true);
        let lease = ram.lease(platform.guest_memory(&ram.map));
        let core =
            CoreMemoryMap::new(Arc::clone(&platform), &ram.map.to_core()).expect("a memory map");
        let size = BLOCK + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(crate::platform::test_region(&*platform, size.to_usize()));
        let mut dec = GraphicsDecoder::<RtPlatform>::new(Arc::clone(&platform), region);
        dec.set_guest_memory(core, Arc::clone(&lease));
        dec.set_view_imports(imports);
        (platform, device, ram, Box::new(lease), dec, page)
    }

    /// A pages block's `SURFACE_PAGES` at `block` of one run of `pages` pages from page `first`
    /// of [`super::costs::RAM`], `page` bytes each, made private, carried out on `dec`.
    fn rt_pages_block(
        dec: &mut GraphicsDecoder<reims_vgpu_vulkan::RtPlatform>,
        device: &<reims_vgpu_vulkan::RtPlatform as Platform>::Device,
        block: u64,
        (first, pages, page): (u64, u64, u64),
    ) {
        use reims_vgpu_graphics::wire::{RgfxPageRun, RgfxSurfacePages};
        let runs = [RgfxPageRun {
            address: super::costs::RAM + first * page,
            length: pages * page,
        }];
        let m = RgfxSurfacePages {
            header: header(RGFX_CMD_SURFACE_PAGES),
            context: 0,
            run_count: 1,
            block_offset: block,
            block_size: 0x2000,
            runs_offset: block + 0x1000,
            length: pages * page,
        };
        let status = dec.surface_pages(device, &m, &runs, RGFX_SURFACE_PAGES_PRIVATE);
        assert_eq!(status, RGFX_STATUS_OK);
    }

    /// On the rt platform, which knows each pages block's view's import as a block, the block's
    /// release keeps its view in the cache with its import, which it forgets for now: a buffer the
    /// guest pins at an address in the import afterwards, as a stale address of the released
    /// block's would name it, lies at rt's own address, over memory of its own, so a write
    /// through it leaves the pages the kext gave back as they were. A pages block made again over
    /// the same runs takes the view at the same address, known again, and a no-copy buffer at that
    /// address lies in the import, over the pages
    #[test]
    fn on_vulkan_a_pin_in_a_cached_pages_view_lies_outside_its_pages_until_a_block_takes_it() {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_BUFFER_CREATE, RgfxBufferCreate, RgfxBufferOverPages,
        };
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

        let (platform, device, ram, lease, mut dec, page) = rt_pages_rig(8);
        // The app's bytes in pages 3 and 4, the block's run.
        let first = |n: u64| ram.at.wrapping_add((n * page).to_usize());
        for n in [3, 4] {
            // SAFETY: a page of the test's own RAM, mapped while `ram` lives.
            unsafe { std::ptr::write_bytes(first(n), 0xa5, page.to_usize()) };
        }
        rt_pages_block(&mut dec, &device, BLOCK, (3, 2, page));
        let at = dec.pages_address(&device, BLOCK);
        assert_ne!(at, 0, "the import's address");
        assert!(device.known_blocks().at(at, page).is_some(), "known");
        let over = |obj_id: u64, block: u64| RgfxBufferOverPages {
            header: header(RGFX_CMD_BUFFER_OVER_PAGES),
            obj_id,
            gpu_address: at,
            block_offset: block,
            block_size: 0x2000,
            offset: 0,
            length: 2 * page,
            options: 0,
            reserved_44: 0,
        };
        assert_eq!(
            dec.decode(&device, over(10, BLOCK).as_bytes()).unwrap(),
            Ok(())
        );
        dec.end_message();
        let view = {
            let views = dec.views_of_surfaces();
            let made = views.private[&BLOCK].view.as_ref().expect("a view");
            Arc::downgrade(&made.0)
        };
        let destroy = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id: 10,
        };
        assert_eq!(dec.decode(&device, destroy.as_bytes()).unwrap(), Ok(()));
        dec.end_message();
        dec.block_released(&device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        dec.flush_surfaces();
        assert!(view.upgrade().is_some(), "the cache keeps the view");
        assert_eq!(dec.views_of_surfaces().len().1, 1, "cached");
        assert!(
            device.known_blocks().at(at, page).is_none(),
            "the cached view's import still known"
        );

        // A Shared buffer pinned there, as a stale address would name it.
        let create = RgfxBufferCreate {
            header: header(RGFX_CMD_BUFFER_CREATE),
            obj_id: 20,
            length: page,
            options: 0,
            gpu_address: at,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        let (placed, contents) = match dec.object(20) {
            Some(super::super::ObjHandle::Buffer(b)) => (b.gpu_address(), b.contents()),
            _ => panic!("no buffer 20"),
        };
        dec.end_message();
        assert_ne!(placed, at, "pinned in the cached view's import");
        // SAFETY: the buffer's own bytes, `page` of them, while it lives in the decoder.
        unsafe { std::ptr::write_bytes(contents.as_ptr::<u8>(), 0xff, page.to_usize()) };
        for n in [3, 4] {
            // SAFETY: as above.
            let bytes = unsafe { std::slice::from_raw_parts(first(n), page.to_usize()) };
            assert!(
                bytes.iter().all(|&b| b == 0xa5),
                "page {n} written through a buffer pinned after the release"
            );
        }

        // The same pages made a block again: the cached view, at the same address, known again,
        // and a no-copy buffer there lies in the import, over the pages.
        let again = BLOCK + 0x8000;
        rt_pages_block(&mut dec, &device, again, (3, 2, page));
        assert_eq!(
            dec.pages_address(&device, again),
            at,
            "the cached view's address"
        );
        assert!(device.known_blocks().at(at, page).is_some(), "known again");
        assert_eq!(dec.views_of_surfaces().counts().private_reused, 1, "taken");
        assert_eq!(
            dec.decode(&device, over(30, again).as_bytes()).unwrap(),
            Ok(())
        );
        let (placed, contents) = match dec.object(30) {
            Some(super::super::ObjHandle::Buffer(b)) => (b.gpu_address(), b.contents()),
            _ => panic!("no buffer 30"),
        };
        dec.end_message();
        assert_eq!(placed, at, "pinned in the import");
        // SAFETY: the buffer's bytes, 2 pages over the block's pages, while it lives.
        unsafe { std::ptr::write_bytes(contents.as_ptr::<u8>(), 0x5a, page.to_usize()) };
        // SAFETY: a page of the test's own RAM.
        let bytes = unsafe { std::slice::from_raw_parts(first(3), page.to_usize()) };
        assert!(
            bytes.iter().all(|&b| b == 0x5a),
            "the buffer over the pages"
        );
        drop(dec);
        drop(lease);
        drop(ram);
        drop(platform);
    }

    /// On the rt platform, with no view no block holds keeping its import ([`KEPT_IMPORTS`] set
    /// to 0 here), a released pages block's view drops its import by the age's next look and
    /// keeps its mapping; a block made again over the same runs at once, while rt may still hold the
    /// dropped import, takes the same view and imports its pages again, known at the new import's
    /// address, and a no-copy buffer the guest places there lies over the pages
    #[test]
    fn on_vulkan_a_cached_view_whose_import_was_dropped_is_imported_again_over_its_pages() {
        use reims_vgpu_graphics::wire::RgfxBufferOverPages;
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

        let (platform, device, ram, lease, mut dec, page) = rt_pages_rig(8);
        dec.views_of_surfaces().set_cache_bounds(CACHED_BYTES, 0);
        let first = |n: u64| ram.at.wrapping_add((n * page).to_usize());
        rt_pages_block(&mut dec, &device, BLOCK, (3, 2, page));
        let at = dec.pages_address(&device, BLOCK);
        assert_ne!(at, 0, "the import's address");
        let view = {
            let views = dec.views_of_surfaces();
            Arc::downgrade(&views.private[&BLOCK].view.as_ref().expect("a view").0)
        };
        dec.block_released(&device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        dec.flush_surfaces();
        assert!(SurfaceViews::age(&dec.shared.surface_views, 1_000_000_000));
        dec.flush_surfaces();
        {
            let views = dec.views_of_surfaces();
            assert_eq!(
                (views.len().1, views.cache.kept().imports),
                (1, 0),
                "the view kept, no import"
            );
            assert_eq!(views.counts().imports_dropped, 1);
        }

        let again = BLOCK + 0x8000;
        rt_pages_block(&mut dec, &device, again, (3, 2, page));
        let at_again = dec.pages_address(&device, again);
        assert_ne!(at_again, 0, "the new import's address");
        assert!(
            device.known_blocks().at(at_again, page).is_some(),
            "known while its block lives"
        );
        {
            let views = dec.views_of_surfaces();
            let taken = &views.private[&again].view.as_ref().expect("a view").0;
            assert!(
                view.upgrade().is_some_and(|v| Arc::ptr_eq(&v, taken)),
                "the cached view"
            );
            assert_eq!(views.counts().imports_again, 1);
        }
        let over = RgfxBufferOverPages {
            header: header(RGFX_CMD_BUFFER_OVER_PAGES),
            obj_id: 30,
            gpu_address: at_again,
            block_offset: again,
            block_size: 0x2000,
            offset: 0,
            length: 2 * page,
            options: 0,
            reserved_44: 0,
        };
        assert_eq!(dec.decode(&device, over.as_bytes()).unwrap(), Ok(()));
        let (placed, contents) = match dec.object(30) {
            Some(super::super::ObjHandle::Buffer(b)) => (b.gpu_address(), b.contents()),
            _ => panic!("no buffer 30"),
        };
        dec.end_message();
        assert_eq!(placed, at_again, "pinned in the new import");
        // SAFETY: the buffer's bytes, 2 pages over the block's pages, while it lives.
        unsafe { std::ptr::write_bytes(contents.as_ptr::<u8>(), 0x5a, page.to_usize()) };
        // SAFETY: a page of the test's own RAM.
        let bytes = unsafe { std::slice::from_raw_parts(first(3), page.to_usize()) };
        assert!(
            bytes.iter().all(|&b| b == 0x5a),
            "the buffer over the pages"
        );
        drop(dec);
        drop(lease);
        drop(ram);
        drop(platform);
    }

    /// On the rt platform, released pages blocks' views of 32 MiB each, past [`CACHED_BYTES`] in
    /// all, leave the cache holding at most that many bytes, 32 of them, the oldest's import freed
    /// by rt, and none of the cached views' imports known
    #[test]
    fn on_vulkan_released_pages_views_past_1_gib_leave_at_most_1_gib_cached_none_known() {
        use crate::platform::ApiPlatform as _;
        let probe = reims_vgpu_vulkan::RtPlatform::process();
        let page = probe.vm().page_size().max(GUEST_PAGE);
        drop(probe);
        const VIEWS: u64 = 32;
        let each = CACHED_BYTES / VIEWS / page;
        let n = VIEWS + 1;
        let (platform, device, ram, lease, mut dec, page) = rt_pages_rig(each + n);
        let mut made = Vec::new();
        let mut first_view = None;
        for i in 0..n {
            let block = BLOCK + i * 0x4000;
            // Each view a window of `each` pages one page on from the last's.
            rt_pages_block(&mut dec, &device, block, (i, each, page));
            let at = dec.pages_address(&device, block);
            assert!(
                device.known_blocks().at(at, page).is_some(),
                "known while its block lives"
            );
            if i == 0 {
                let views = dec.views_of_surfaces();
                let p = views.private[&block].view.as_ref().expect("a view");
                first_view = Some(Arc::downgrade(&p.0));
            }
            made.push(at);
            dec.block_released(&device, block, 0, || (), Box::new(|| ()), no_raise());
            dec.flush_surfaces();
            let kept = dec.views_of_surfaces().cache.kept();
            assert!(
                kept.bytes <= CACHED_BYTES && kept.imports <= KEPT_IMPORTS + 1,
                "{kept:?} kept"
            );
        }
        let (views, bytes, _) = dec.views_of_surfaces().cache_load();
        assert_eq!(
            (views, bytes),
            (VIEWS.to_usize(), CACHED_BYTES),
            "the cache full"
        );
        for (i, &at) in made.iter().enumerate() {
            assert!(
                device.known_blocks().at(at, page).is_none(),
                "view {i}'s import known"
            );
        }
        let first_view = first_view.expect("the first view");
        let mut looks = 0;
        while first_view.upgrade().is_some() {
            looks += 1;
            assert!(looks < 10_000, "rt kept the oldest view's import 10 s");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(dec);
        drop(lease);
        drop(ram);
        drop(platform);
    }
}
