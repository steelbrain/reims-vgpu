//! The device caches of IOSurfaces (`RGFX_FEATURE_SURFACE_CACHE`; docs/graphics-kext/design.md,
//! Decided 14, "The device cache", which says each choice's class).
//!
//! A GPU keeps its copy of an IOSurface in its own memory, the surface's device cache, and moves
//! bytes between it and the surface's pages only where IOSurface's locking asks it to, as a Mac's
//! GPU does: one of its own memory in that memory, and an Intel GPU, which shares the CPU's, in a
//! copy of its own too, written into the pages at a CPU lock after a GPU write (**measured** on a
//! MacBook Pro's UHD 630 under macOS 26.7.1, jobs m3-max-37817 and 37822). A block the kext marks
//! cached ([`RGFX_SURFACE_PAGES_CACHED`]) gets one here, on any host; on a device that answers
//! which blocks need one (`SURFACE_CACHE_REFUSED`, which no host offers now), only a block it
//! answered needs one, its textures unable to lie in place over its pages
//! ([`super::surface_pages`], "Device caches where the pages cannot serve"). A cache is a Private
//! buffer of the surface's bytes, which every `BUFFER_OVER_SURFACE_PAGES` buffer of the block is,
//! so every texture over the surface, of any shape, plane or format, lies over the same bytes, as
//! the textures over the pages did: in the pages' own layout, or, where the kext gave the
//! surface's layout and its rows lie at another pitch than the GPU's, its planes' rows at the
//! GPU's pitch (Laid out at the GPU's pitch, below). The surface's pages are the other end of each
//! copy, through their view ([`super::surface_pages`]) or by their runs (below).
//!
//! - **Fill.** A cache is made as zeros, and owes its first fill from the pages, as of the CPU's
//!   generation of the surface in the block's header as it is made: the kext's count of the
//!   surface's read-write locks, which IOSurface marks at the lock. Its buffer's bytes are zeros
//!   as `newBufferWithLength:options:`'s are, the platform's own work zeroing them before any of
//!   its work reads them, so the host records no zeros of its own; only a cache whose memory is
//!   made for the host's video (exportable, or a dma-buf), which the video writes with no work of
//!   the platform's, is zeroed on the transfer queue before any use, ahead of such a write
//!   ([`SurfaceCaches::zeros_of_new`]), at its make, or, where its memory is made at its first
//!   use ("Deferred memory"), as the video's use first makes it, the use waiting for that fill
//!   as for the cache's last ([`SurfaceCaches::zero_for_video`]). The first thing that reads the
//!   cache makes the fill before it reads
//!   ([`SurfaceCaches::fill_owed`]): a use a command buffer names, a present, a command buffer of
//!   render, compute or blit work in the process that made the first buffer over the block, and
//!   a buffer over the block made by any other. So a texture over the surface that a command
//!   buffer reaches with no use named (through an argument buffer, with no `useResource:`, which
//!   Metal leaves the app to make resident) reads the pages, not zeros, as only a process with a
//!   buffer over the block reaches it. A command buffer whose work is decodes alone, whose decode
//!   writes the whole of both planes of the surface (a decoder's new output), takes the fill as
//!   met instead, and none is made ([`SurfaceCaches::before_one`]): the picture lands over the
//!   zeros, and the cache's copies into the pages copy those planes' rows alone from then on
//!   (Download, below), so every byte of the pages beside them stays as the guest's CPU wrote it
//!   (CoreVideo's header among them). A decode that answers no picture (one the stream's random
//!   access skips) makes the fill, before anything reads the cache. A picture that fails to land,
//!   or lands short of the planes, leaves the texels it did not write zero, where a fill would
//!   have left the pages' bytes: Metal leaves a failed decode's output undefined, and a new
//!   surface's texels are the kernel's zero-filled pages unless its client wrote them first,
//!   which a read-write lock does and the use's newer generation then fills (below); no other
//!   memory's bytes reach the guest, the cache made as zeros, and its surface's planes, whose
//!   fills the decode takes as met too, zeroed where its picture does not write them, by the
//!   host's video or by the fill of a decode that answers none (`exported`). A command
//!   buffer names each cached surface it uses (`RGFX_OP_SURFACE_USE`), with the CPU's generation
//!   of the surface when it was committed. Where the cache holds an older generation, or none,
//!   the cache is filled from the pages before the buffer's work; a buffer of the same generation
//!   decoded later waits for that fill, on any queue. A block named again over the same pages
//!   keeps its cache, filled from the pages again as it is named, as of the generation in the
//!   block's header then, as a new cache is: a texture over it that a command buffer reaches
//!   with no use named reads the pages as they were then. One of an older
//!   generation than the cache's (two queues' buffers committed apart and taken in the other
//!   order) fills nothing. A buffer's write is in the pages before a newer generation's fill
//!   wherever a read-write lock waited for it: a process names its buffer's writes to the kext
//!   before the commit returns, so a lock after the commit waits for them and has them
//!   downloaded, and the download comes before the fill. A commit on one thread racing a lock of
//!   the surface on another, which IOSurface leaves undefined, can name its write after the lock
//!   looked: its write is in no download, and the fill of the newer generation copies the
//!   pages, the CPU's writes, over it. On a block that reads back (Early copy, below), the
//!   write's early copy lands in the pages whenever the GPU runs it, among the CPU's writes, as
//!   a GPU's write lands where the GPU shares the CPU's memory, and the fill waits for it.
//! - **Refill.** The generation moves at a read-write lock, not at its unlock, so a fill made
//!   while a CPU holds the lock (a buffer's committed then, a present's, or the host's own: the
//!   first fill a block owes, a block named again) holds the pages as they were mid-write, and
//!   the CPU's writes after it would reach the cache only at the next lock. A guest that took
//!   `RGFX_FEATURE_SURFACE_REFILL` keeps each cached surface's unlock seed at each read-write
//!   lock, and once that lock's unlock has come, the next buffer's use carries
//!   `RGFX_SURFACE_USE_REFILL`, whatever filled the cache meanwhile: the
//!   cache is filled again at the generation it holds, as for a newer one, unless a buffer that
//!   may write it was committed since its last copy into the pages, whose write a fill would
//!   lose: the cache is then kept, as without the flag ([`SurfaceCaches::refill`]). Both are
//!   counted in the caches' summary.
//! - **Download.** The pages are written from the cache only at a `SURFACE_DOWNLOAD` (a CPU lock
//!   after a GPU write), at the block's `BLOCK_RELEASE` and where the kext names the block's pages
//!   again (`SURFACE_PAGES`), and only where a buffer that may write the surface was committed
//!   since the cache was last copied either way. A release copies whether or not the surface has
//!   a client left (`RGFX_BLOCK_RELEASE_NO_CLIENT` changes nothing): a mach port or an XPC object
//!   holds a surface with no client, and the process that looks it up from one reads its pages.
//!   Only a release the kext flags `RGFX_BLOCK_RELEASE_UNHELD` (no port or object held the
//!   surface either) whose block's header still counts no client as the copy would be made
//!   ([`CLIENTS_OFFSET`]) drops the cache uncopied: no process holds the surface to read its
//!   pages, which the kext frees or gives out again only once the release is answered, and the
//!   kernel zero-fills what it gives out again.
//!   A copy into the pages (a download's, a release's, an early copy, a copied cache's through
//!   its staging) of a cache whose surface's layout the kext gave (its ask, on a GPU that shares
//!   the CPU's memory, or on a GPU of its own memory the cached or deferred block's own
//!   `SURFACE_PAGES`), or whose first fill a decode took as met (Fill, above, the layout its
//!   planes' textures give), copies the surface's texels alone, each plane's rows' bytes
//!   ([`texel_spans`]), a plane's rows its own and, from a decode into the cache's buffer on, the
//!   coded rows below them the decode may write, as far as the surface holds rows for the plane
//!   (a picture's past its crop, CoreVideo's extended pixels: a 1080p `420v` output's rows 1080
//!   to 1087; [`SurfaceCache::decoded_rows`]), which a Mac's decoder writes into the surface:
//!   the bytes beside them, between rows or outside the planes, are the guest's
//!   CPU's alone, as no texture's texel lies there and the device makes no buffer over an
//!   IOSurface, so they stay as it wrote them, whatever a render over the cache leaves in its
//!   own. A fill copies every byte in, but into a cache laid out at the GPU's pitch, which holds
//!   the texels alone (below). Nothing else reads those bytes of the cache, so a laid-out
//!   cache's buffer declares them unobserved
//!   ([`GpuDevice::new_buffer_of_length_padding_unobserved`]): a texture over it whose rows lie
//!   with bytes between them may hold and change them, and lies over the cache's memory where
//!   the platform would otherwise make it a copy of its own (on the Vulkan platform, metal2vulkan's
//!   shadow, which each command buffer copies in before its use and back after its write). On
//!   an RTX 2080 (driver 620.70.06) the declaration moves no texture into a cache's memory: the
//!   textures over a macOS 26.7.2 guest's caches whose rows lie with bytes between them (BGRA8
//!   723 texels wide in rows 3072 bytes apart, 6016 wide in rows 24576 apart) stay shadows,
//!   for the runtime's other reasons once those bytes are none: the driver lays a linear image's
//!   rows a multiple of 128 bytes apart, an image at Metal's pitch past 49152 bytes renders and
//!   samples slower there than the shadow with its copies, or the device's check made no image
//!   over the runtime's pooled memory at Metal's pitch (**measured** 2026-11-11, metal2vulkan's
//!   shadow log with Launchpad and Mission Control held open: 1631 textures over caches were
//!   shadows for the bytes between their rows without the declaration; with it, none was for
//!   those, and 1366 were for the others).
//!   Where the kext gives the surface's layout, the platform places the surface's first plane's
//!   first byte where its textures over the cache's memory may start in place ([`aligned_byte`],
//!   [`CacheLayout`]), whichever way the cache is made, its exportable one among them: CoreVideo
//!   lays a frame's planes 32 bytes into their surface, off every linear image's alignment
//!   measured, and the textures over a decoder's planes are then images of the cache's memory,
//!   not the runtime's shadows, where the platform binds images in that memory. On the RTX 5080
//!   (driver 615.71) metal2vulkan makes each exportable buffer its own dedicated allocation, to
//!   which it binds no image, so every texture over an exportable cache stays its shadow wherever
//!   the byte lies (**measured** 2026-11-11, a macOS 26.6.1 guest's 4K60 videos in Safari: 2850
//!   of the 4063 shadowed IOSurface textures named the exported memory, the NV12 and P010
//!   planes' 1586 among them).
//!   A download or a release copies nothing where, as its copy is made (at once, or in the
//!   finish of a buffer begun before it), the CPU's generation in the block's header
//!   ([`CPU_GEN_OFFSET`]) has moved past the cache's: the lock that asked gave up waiting for the
//!   answer, moved the generation, and let the CPU write the pages, whose writes are the newer,
//!   as at a fill. A download or a release that copies nothing is answered once a copy into the
//!   pages still in flight lands, and a `SURFACE_PAGES` over pages a release still copies into
//!   (the kext made a new block of the surface before the release's answer) waits for the copy
//!   before it is carried out ([`Caches::wait_copies_into`]), and for the release itself where
//!   its context's lane has not carried it out yet (`reims_vgpu_graphics`'s `device::lanes`).
//! - **Laid out at the GPU's pitch.** Where the kext gives the surface's layout ([`CacheLayout`])
//!   and a plane's rows lie at another pitch than the device's own linear images lay rows of
//!   their bytes ([`GpuDevice::linear_rows_pitch`]: RADV's at multiples of 256 bytes, where
//!   CoreAnimation names its backing stores' rows at multiples of 64; a pitch off Metal's
//!   16-byte linear alignment, at which no texture over a buffer is made, the device rounds up
//!   to its line of memory, as ANV's 280 bytes for rows of 70 `BGRA8` texels to 320, so that
//!   the rows to their pitch share no line with bytes past them, which the Iris Xe's renders in
//!   place need), the cache lays each plane's rows out at the device's
//!   pitch ([`Repitched`]): the first plane from the cache's first byte, each next on a 4 KiB
//!   boundary past the last's rows. A texture over a plane lies at the same byte of the same row
//!   of the plane in the cache, at the cache's pitch
//!   (`decode::laid_plane`), so it is the device's image over the cache's memory, not the
//!   runtime's copy of its own (metal2vulkan's shadow, which each command buffer copies in before
//!   its use: a texture over a cache in the pages' layout at another pitch than the GPU's is
//!   one). Every copy between the cache and the pages, a fill's among them, moves each row's
//!   texels between its place in the pages and its place in the cache ([`Repitched::cut`]), the
//!   coded rows a decode into the cache may write among them from that decode on, as above: by
//!   the pages' runs, each part at its own byte of the cache, in one copy; through the view or a
//!   copied cache's staging, a copy for each row, or for rows that follow on at both ends. The
//!   bytes between the pages' rows and outside the planes stay the guest's CPU's alone, as above.
//!   A host video op writes its picture at the cache's place of its texture, and a decode that
//!   writes both planes whole names the surface's (`video::PlanePlace`). A texture that does not
//!   lie in its plane's texels in such a cache lies over the block's wide home (below).
//! - **Wider than the plane.** A texture over a surface whose cache is laid out at the GPU's pitch
//!   whose first byte lies in no plane's texels there, or whose texels pass its plane's (wider
//!   than the plane's row, which may be wider than the cache's pitch, or taller than its rows:
//!   all three Macs make an RG8 texture of 128-byte rows over an L008 surface 64 wide in rows of
//!   128, and one 128 texels wide over a BGRA surface 64 wide in rows of 512,
//!   docs/graphics-kext/dgpu-oracle.md Q20), lies at the surface's own place and pitch over the
//!   block's wide home ([`WideHome`], `decode::laid_plane`): in place over the block's view of
//!   its pages, the cache's own, or one made then for a cache that copies by the pages' runs,
//!   which copies through it from then on (the runtime's image over the pages where the device
//!   takes that pitch, its shadow where not); and where the block has no view (a deferred block
//!   whose pages are not named, pages copied, or a view the platform did not make), a Private
//!   stand-in of the surface's bytes, made as zeros, logged. Its texels and the cache's are two
//!   copies of the same texels, kept one by the copy of what each encoder writes: at the end of
//!   each encoder of a command buffer that may write the surface through textures over one side,
//!   its texel rows are copied into the other side in the same command buffer, before the next
//!   encoder ([`SurfaceCaches::reconcile`]), as each Mac's next encoder of a command buffer reads
//!   a write through another texture over the same plane, tracked or untracked behind a fence
//!   (Q37). A write is a blit's destination, a render pass's attachment, or, outside a blit
//!   encoder, a texture whose usage lets a shader write it. The writing encoder updates a fence
//!   of the caches' own as it ends, which every copy between a cache and its home waits for
//!   ([`SurfaceCaches::writes_fence`]), so the copy follows the write whatever the textures'
//!   hazard tracking. An encoder that writes through both keeps the home's writes in the texels
//!   both hold, logged. What no walk sees written (a texture reached through an argument buffer with no
//!   use named, a video op's picture) and what a fill brings into a stand-in's cache leaves the
//!   home to take the cache's texel rows first in the next command buffer that uses the block
//!   ([`SurfaceCaches::home_in`]), as does a home made over a cache that holds a write its
//!   pages lack. The bytes beside the texels are the home's alone: over the pages, the surface's
//!   own, the CPU's writes read and the GPU's reaching the CPU, as on the M3; in a stand-in, the
//!   GPU's own, as on the 5300M and the UHD 630, which read and keep none of the CPU's there and
//!   whose writes there never reach it (Q37). Neither is a promise of Metal's.
//! - **Early copy.** A surface the CPU reads back after each GPU write (a decoder's output, or a
//!   pixel transfer's, that its client locks each frame to read) is copied into its pages as the
//!   write ends, not at the lock that follows it ([`SurfaceCaches::early_copies`]). Once a
//!   download copied a write that was the only one since the cache's last copy, the block reads
//!   back, and each later writer that is again the only one is followed by a command buffer of
//!   the host's that copies the cache into the pages; the download that follows is answered as
//!   that copy lands. A writer that holds a video encoder has it committed on its own queue right
//!   behind it. Any other writer's goes on the host's read-back queue, waiting on the GPU for the
//!   writer's end, as one on the writer's queue would hold its later work behind it (a window
//!   server drawing into a surface that another process captures). A write that no download
//!   followed ends it, until a download copies again; so a surface locked now and then takes at
//!   most one copy no lock asked for. A download of pages the host copies through the CPU goes as
//!   before, the copy running only where the pages lie in a buffer.
//! - **Synchronized surfaces.** A guest's `synchronizeResource:` or
//!   `synchronizeTexture:slice:level:` of a texture over a surface, an op of its blit encoder, has
//!   the cache's write copied into the pages there, in that encoder, after the guest's work
//!   before the op ([`Caches::synchronize`]), as a download would copy it: the shapes that hold
//!   a write, the dirty ones and those the command buffer's walk saw written so far, into the
//!   buffer, which takes the pages first where it lacks them, and the buffer into the pages,
//!   through their view, by their runs, or through staging pieces whose bytes the CPU moves into
//!   the pages once the command buffer completes, before its completion is posted
//!   ([`SyncLanding`]). So once the command buffer has completed, a read of the pages with no
//!   lock sees the GPU's write, as on a Mac (**measured** 2026-12-02 on the 5300M, macOS 26.7.1,
//!   m3-max-79926: after `synchronizeResource:` of a texture over an IOSurface, in a command
//!   buffer of its own or in the encoder after the write, a read with no lock saw the write once
//!   the buffer completed; with no synchronize it saw the old bytes until the surface's lock).
//!   The cache's record of what it holds that the pages lack is kept, so the next download copies
//!   it again. A synchronize inside an encoder that may have written the block's wide home
//!   copies nothing: the home's write reaches the cache only at the encoder's end, and the
//!   download copies it.
//! - **Order.** Fills and downloads run on the host's own transfer queue, in the order they are
//!   asked, each after every command buffer that used the cache before it: each such buffer
//!   signals its queue's end event as it ends, and the copy waits for the latest value of each
//!   queue's. So a frame drawn from the cache before a CPU write still reads what it read. A copy
//!   asked while such a buffer is still walked (begun and not committed) is made in that buffer's
//!   finish, and a buffer begun after it that reads what it writes, or writes what it reads,
//!   waits for it on the GPU, on the cache's own event ([`Caches`]): no begin of a buffer, no
//!   present and no ring-0 copy waits on the CPU for another queue's walk. Each copy's command
//!   buffer is encoded under the caches' lock and committed once the lock is let go of, in the
//!   order encoded, so the transfer event's values are signalled in order ([`Commits`]).
//! - **Releases' pace.** A release's copy into the pages waits for its turn ([`ReleasePace`]):
//!   until the last release's copy has landed, and as long again as that copy held the GPU has
//!   passed, so a burst of releases leaves the GPU to other work between its copies and takes at
//!   most half its time. A decoder's process lets its output surfaces' blocks go together,
//!   and the kext lets past its caps go at once those its client still holds (a decode-back
//!   holding every frame), each with a written cache to copy. Back to back, 61 such copies of
//!   12.4 MB into the guest's RAM kept an RTX 3090 79 to 100% busy for 400 ms; NVDEC decodes
//!   of the same guest's session made meanwhile took 60 to 377 ms, against 14 ms at the median,
//!   and 3 of them answered failed (status 8), where the same stream decoded on NVDEC with no VM
//!   beside CUDA copies of the same size and rate into host memory failed none (**measured**
//!   2026-11-16, an x86-64 macOS 26.7.2 guest's VideoToolbox decode-back of a 2160p H.264
//!   stream, jobs m3-max-38963 and 39112). A release waits [`RELEASE_TURN_MOST`] at most, far
//!   inside the 10 s the kext waits for its answer; one that copies nothing takes no turn. The
//!   pages take the same bytes; the answer comes later.
//! - **The host's own writes.** A device of the host that writes a surface's pages itself (a
//!   video arm's frame, [`crate::device_writes`]) moves no generation, so each cache's pages
//!   are watched: a write over them makes the cache's next use fill it whatever its generation,
//!   and a download or a release before that copies nothing, the pages being newer than the
//!   cache.
//! - **After a recovery of the device** (the platform made its lost GPU again,
//!   [`GpuDevice::recoveries`]): the platform carries each cache's buffer with its contents lost,
//!   while its pages hold what the CPU wrote and what the last copies out brought, so the pages
//!   are the surface. No cache is copied into its pages again until a command buffer writes it,
//!   no copy waits for the cache's users of the lost device, and each cache with pages is filled
//!   from them whole before what reads it next, as a block named again over the same pages is
//!   ([`SurfaceCaches::after_recovery`]). A deferred block's cache whose pages are not named
//!   loses its bytes, as a `Private` buffer's. A cache made for the host's video (exportable, or
//!   a dma-buf) is the exception: the platform carries it over its own memory, which the video's
//!   imports reach still, so it keeps its bytes, and what a buffer or a decode wrote of it since
//!   its last copy is copied out as before; only its users of the lost device go.
//! - **Deferred blocks.** Where the guest took `RGFX_FEATURE_SURFACE_DEFERRED`, the kext names a
//!   fresh surface only the GPU has touched with no pages
//!   ([`RGFX_SURFACE_PAGES_DEFERRED`](reims_vgpu_graphics::wire::RGFX_SURFACE_PAGES_DEFERRED)), as a
//!   GPU of its own memory keeps such a surface in that memory alone: its cache is made as zeros
//!   (Fill, above), at the CPU's generation 0, with no pages to fill from, download into or
//!   watch. The kext names the pages at the first CPU lock that needs them
//!   ([`RGFX_SURFACE_PAGES_ATTACH`](reims_vgpu_graphics::wire::RGFX_SURFACE_PAGES_ATTACH)), and the
//!   cache takes them as they are, keeping its bytes, its generation and whether a buffer wrote
//!   it, so the download that follows copies what the GPU wrote. A release of a block whose pages
//!   were never named copies nothing. Pages the host makes no view of, or no buffer over, at that
//!   naming are taken all the same, copied (`CachePages::Copied`): each fill and download goes
//!   through a Shared buffer of its own, which the host's CPU fills from the pages, or empties into
//!   them once the GPU's copy is done, through its mapping of the guest's RAM, in place of the
//!   refusal that left the CPU lock asking with pages that held neither the GPU's writes nor a
//!   way for its own to reach the GPU. Such caches hold at most the device's budget of them
//!   (`DEFERRED_BUDGET_LO`), from their make to their release, named or not; a block past it, or
//!   one whose cache the platform does not make, is refused with no cache, and the kext names its
//!   pages instead. In the per-shape form a block named cached whose pages the host makes no view
//!   of, or no buffer over, takes its cache with its pages copied the same way
//!   ([`Caches::make_copied`], `super::surface_shapes`), where it was refused, and the kext gave
//!   the surface a copy block whose textures are no shape's.
//!
//!   On a GPU that shares the CPU's memory, where the guest took
//!   `RGFX_FEATURE_SURFACE_DEFERRED_ASK`, a deferral asks with the surface's layout
//!   ([`RGFX_SURFACE_PAGES_ASK_CACHE`](reims_vgpu_graphics::wire::RGFX_SURFACE_PAGES_ASK_CACHE)), and
//!   the block is deferred only where the surface would need a device cache whatever pages it
//!   comes to have ([`GpuDevice::fresh_surface_never_in_place`]); its cache is then laid out as an
//!   asked one's ([`super::surface_pages`], "Device caches where the pages cannot serve"). Every
//!   other is refused with nothing made, counted, and the kext names its pages asking, as it does
//!   for a block refused past the budget: the pages then decide, as on a device that defers
//!   nothing.
//!
//! - **Within a budget.** The device bounds every cache, deferred or not, by one budget together
//!   ([`SurfaceCaches::set_cache_budget`]), a share of the GPU's memory's budget as the platform
//!   answers it at the device's start ([`GpuDevice::own_memory_budget`]), on any GPU (`graphics`'s
//!   `cache_budget`). On a GPU that shares the CPU's memory a cache is host RAM beside the
//!   guest's pages, and the budget is half of it, twice the deferred blocks' (a quarter, measured
//!   too tight: on a Radeon 780M it held a WebGL page's surfaces in place, and its frames fell by
//!   a quarter). On a GPU of its own memory a cache is that memory, beside everything else the
//!   platform places there for the guest, and the budget is two thirds of it (measured on a 4 GiB
//!   Radeon RX 550, where the caches were the most of what QEMU asked of the card when it asked
//!   for more than it has). A cached block past it gets no cache, counted, and lies in place in
//!   its pages, as where the platform makes none: it takes its view where it was named by its
//!   runs, and its buffers lie over the view, its textures the runtime's over the pages. A
//!   deferral past either budget is refused, and the kext names its pages. So the copies stay
//!   bounded, and only their speed is lost past the budget. In the per-shape form every block
//!   keeps its cache past the budget, and a deferral meets the deferred blocks' budget alone: the
//!   caches' budget trims the shapes no texture references instead, least recently used first,
//!   never a dirty or plane one ([`shapes`], "The bound"), and a texture that takes a trimmed
//!   shape again has it made again, filled from its cache's buffer as any new shape is (rule 2).
//!   There the caches' budget counts a cache's buffer from the moment its memory is made
//!   ("Deferred memory"; `SurfaceCaches::count_made`), and its shapes' images; the deferred
//!   blocks' budget, which the device answers deferrals by, counts each deferred block's cache
//!   whole, its memory made or not.
//!
//! - **By runs or by a view.** A cache's copies go between it and the pages' runs in the guest's
//!   RAM where the platform copies by them ([`GpuDevice::copies_guest_ram`]; the block takes no
//!   view, [`super::surface_pages`]), else through a buffer over the surface's view. A copy by
//!   runs the platform refuses makes the view there and then, the copy goes through it, and the
//!   cache copies through it from then on: what a command buffer wrote of the cache reaches the
//!   pages all the same. The runtime orders a copy by runs against nothing made over the view's
//!   mapping of the pages, so the two never share a command buffer: each copy has a transfer
//!   command buffer of its own, and a refused copy by runs encodes nothing in it.
//!
//! - **Staged copies.** On a platform whose imports of the host's memory may cost each of its
//!   submissions while they live (`ApiPlatform::STAGED_SURFACE_COPIES`, set at the device's make,
//!   [`Caches::set_staged`]), no cache's copies go through an import of its pages: every cache
//!   copies as a copied one does (`CachePages::Copied`, "Deferred blocks", above), its block
//!   named by its runs with no view ([`super::surface_pages`], "By runs"), and a deferred block's
//!   pages taken so at their naming. A fill is the host's CPU reading the pages' bytes into
//!   Shared pieces of its own, which the GPU then copies into the cache; a download is the GPU's
//!   copy of the cache into such pieces, which the CPU empties into the pages once it is done.
//!   A copy lays the bytes it moves back to back in pieces of at most metal2vulkan-runtime's unit
//!   ([`PIECE`], 16 MiB), a range that crosses a piece's end split there ([`pack`]), so no
//!   piece takes an allocation of a surface's length: rt carves each from its pool's free
//!   ranges, or makes one unit for it where none fits. The pieces are the host's own, made
//!   unzeroed ([`GpuDevice::new_scratch_buffer_of_length`]): a fill's CPU copy writes all of
//!   the surface's bytes into them ([`CopiedPages`] hold them all), and a download's CPU copy
//!   reads only the bytes its GPU copy wrote, the surface's texels where its layout is known
//!   (rows alone, with no padding between them or bytes past the last), else all of them. The
//!   caches keep [`SPARE_BYTES`] of pieces, two whole ones ([`Spares`]), which circulate: a copy
//!   takes an idle one for each piece it needs in place of a make, and gives it back once its
//!   command buffer has completed and its CPU copy is done, so a copy in flight never shares
//!   one. The first copies that find none idle make them, whole, each on its own thread, until
//!   two are kept; nothing makes one after, and none is let go of. A copy that finds none idle
//!   once both are kept makes a scratch piece of the length it needs on its own thread, let go
//!   of once its copy is done. A copy out whose bytes take more pieces than the two kept ones
//!   circulates two ([`Rounds`]): it moves its bytes a piece's length at a time, each round
//!   into one of its two pieces on a command buffer of its own, the first two on the transfer
//!   queue with the copy and each later one on a queue of the rounds' own, committed by the host
//!   once its CPU has moved the round before it in that piece into the pages. The GPU copies one
//!   round while the CPU moves the one before it, the transfer queue's other copies go on
//!   between the rounds, and the copy takes two pieces, whatever its length: the kept ones where
//!   idle, else made, let go of with the copy. Such a copy signals no value of the transfer
//!   event: an event of its own stands for it, which the host sets once the last round's bytes
//!   are in the pages, and which a use of the cache after it waits for, a fill or a copy out of
//!   it on the transfer queue among them ([`OutCopy`]). A use's
//!   fill, at once or deferred, a present's fill, a download's
//!   copy out and a release's find their pieces made ahead: where the idle kept pieces and the
//!   pieces reserved for the block lack some a copy of all of the bytes it may move would take
//!   ([`SurfaceCaches::lacking`]), the kept pieces that serve it are taken into the block's
//!   reserve under the lock, so no other copy takes them and no other block's reservation counts
//!   them,
//!   and the rest are made with no lock of the caches' held and reserved for the block
//!   ([`SurfaceCaches::reserved`]): a fill's by the thread that begins the use's command
//!   buffer, the lock let go of once for them ([`Caches::before_answering`]), or by the present's
//!   for its fill ([`Caches::fill_now`]), or by ring 0 for a download's copy out, which the guest
//!   waits for ([`Caches::download`]); a release's on the releases' pace's thread ([`ReleasePace`])
//!   before the release is carried out, so ring 0 waits for no make either. So are those of the
//!   copies a command buffer's finish makes (the copies deferred behind it), by the thread that
//!   finishes it, and those of a first fill a begin, a buffer or a decode reaches, of a block named
//!   again, of a cache's refills after a recovery of the device, each by the thread that asks
//!   it ([`reserve_ahead`]); a copy out of a buffer that lacks the pages ("Straight fills")
//!   reserves those of its fill of the buffer too. The copy takes them first; what it leaves is
//!   the next copy's of the block under the same hold of the lock ([`SurfaceCaches::left_over`]),
//!   and what is left is given back as the lock is let go of, the scratch pieces let go of with
//!   no lock held. A copy
//!   that still finds no piece (one with no reservation, or one that moves more bytes than its
//!   reservation saw) makes its piece on its own thread, under the caches' lock, counted
//!   (`rt-staging-piece-makes-locked`). Each piece taken is counted (`rt-staging-pieces`, and
//!   `rt-staging-pieces-spared` those a kept piece served), with the nanoseconds its take or make
//!   took in all and the longest (`rt-staging-piece-get-ns`, `-get-max-ns`), and each a copy
//!   made, with the nanoseconds its make took in all and the longest, for a cache's first staged
//!   copy (`rt-staging-piece-makes-first`, `-first-ns`, `-first-max-ns`, `-first-kib`) apart
//!   from the copies after it (`rt-staging-piece-makes-repeat`, `-repeat-ns`, `-repeat-max-ns`,
//!   `-repeat-kib`); the kept pieces made the same way (`rt-staging-spares-made`, `-made-ns`,
//!   `-made-max-ns`, `-made-kib`), the scratch pieces let go of (`rt-staging-spares-let-go`,
//!   `-let-go-kib`), the kept pieces let go of as a copy dropped them without giving them back
//!   (`rt-staging-spares-dropped`, `-dropped-kib`), and the most KiB of idle kept pieces at once
//!   (`rt-staging-spares-held-most-kib`).
//!   A download's CPU copy, and the answers that wait for it, run on a thread of the caches' own
//!   ([`INTO_PAGES_THREADS`]), not in its command buffer's completed handler: the platform sees
//!   every queue's completions on one thread, which a large surface's copy, tens of milliseconds
//!   (144 MiB at 3 GB/s is 48 ms), would hold, and every completion behind it with it. Only what
//!   waits for the copy to land waits for that thread: the download's or release's answer, and
//!   the threads that wait for the pages ([`Caches::wait_copied_out`],
//!   [`Caches::wait_copies_into`]).
//!   Each is counted on the counts line by its kind's name (`cache-view`): how many and their
//!   KiB, and the nanoseconds the host's CPU spent on them (`rt-fills-cache-view`,
//!   `rt-fills-cache-view-kib`, `rt-fills-cache-view-cpu-ns`, and the same of `rt-downloads-`),
//!   beside the surfaces the guest presented (`rt-presents`), which a frame's share falls out of.
//!
//! - **Written ranges.** In the per-shape form the GPU's work writes the shapes' images, not the
//!   cache's buffer, so the buffer differs from its pages only where the host's own copies wrote
//!   it since the two last held the same bytes. Each cache keeps a record of those bytes
//!   ([`SurfaceCache::changed`]), and a staged download moves only them, on the GPU into its
//!   pieces and on the host's CPU into the pages, so every other byte of the pages stays as the
//!   guest's CPU last wrote it. A download whose record is empty copies nothing and takes no
//!   piece. A range is marked written as the copy that writes it into the cache's buffer is
//!   encoded: a shape's write-back before a download or a fill ([`shapes::write_back`]), the
//!   shape's whole extent at its place, and a copy of a shape's overlap into the shapes that share
//!   it, which goes through the buffer ([`shapes::copy_overlaps`]), its source's extent. A copy
//!   encoded between the cache and its named pages, either way, empties the record. The record is
//!   whole, and the copy moves every texel as before, wherever the host cannot name the bytes:
//!   from the cache's make to its first copy with its pages named (its make's zeros, or what it
//!   carried); after a lost device's recovery, a refill kept from the CPU's write, the host's
//!   video decodes into the buffer, and a fill that copied nothing; and after a command buffer
//!   that may write the block and whose walk named an object over the buffer itself, not
//!   through a shape's image (the buffer over the surface's pages, a texture or view made over
//!   it, or one that took no shape), as the walk cannot tell what a shader or a blit writes
//!   through it ([`SurfaceCaches::over_written`]). No other GPU work writes the buffer: Metal
//!   makes a resource that the GPU reaches through an argument buffer or an indirect command
//!   buffer resident only by a `useResource` call, which the walk resolves as it does a binding.
//!   A write it sees through a shape's view marks the shape dirty, and the write-back marks the
//!   range. In the default form, and for a cache made for the host's video, textures lie over
//!   the buffer itself as a rule, and the copy is always whole ([`SurfaceCache::raw`]). Fills
//!   stay whole. The texels' bytes a narrowed download leaves as the pages hold them are
//!   counted (`rt-downloads-cache-view-unwritten-kib`), and so are the downloads that moved
//!   nothing (`rt-downloads-cache-view-unwritten`).
//!
//! - **Deferred memory.** In the per-shape form the guest's textures over a cache are views of its
//!   shapes' images, so the cache's buffer holds the device's copy of the pages only for the
//!   copies that go through it: a fill from the pages or into a new shape, a write-back, a
//!   download, an early copy, a release's copy, a write's copy into another shape of its plane,
//!   and a command buffer that names an object over the buffer itself, the host's video's among
//!   them where its picture lands in the buffer: a decode given the planes of the cache's surface
//!   ([`exported`]) makes none (`super::GraphicsDecoder::video_planes`). A cache is made so that
//!   the platform makes the buffer's memory at its first use alone
//!   ([`GpuDevice::new_deferred_buffer_of_length`]), as zeros, as a new cache's are: a cache no
//!   such copy reaches holds none. A cache made for the host's video (exportable, or a dma-buf)
//!   is made so too, its memory exported as it is made
//!   (`GpuDevice::new_deferred_exportable_buffer_of_length`), and zeroed for the video at the
//!   video's first use of it ("Fill", above): a cache whose pictures all land in its surface, and
//!   whose shapes take their zeros from clears of their own (the module doc of [`shapes`],
//!   "Zeros") and the pages straight ("Straight fills"), holds none. Each copy makes it first
//!   ([`Buffer::make_memory`]), a
//!   download's, a release's, an early copy's and a write's copy into another shape's with the
//!   caches' lock let go of ([`Caches::make_memory`]), as a cache's buffer is made
//!   ([`CacheMaker`]); the others' on the thread of their use. Where the platform refuses the
//!   memory, a copy of the caches' own is not made, as where the platform makes no command buffer
//!   for it ("Refused copies"); a command of a guest's command buffer that names the buffer is
//!   dropped, and the command buffer ends with Metal's `MTLCommandBufferErrorOutOfMemory`
//!   ([`CommandBuffer::fail_out_of_memory`], `super::GraphicsDecoder::require_buffer`); a write's
//!   copy into the other shapes of its plane, at the end of its encoder, fails its command buffer
//!   so, and leaves those shapes as they were. A create of a texture over the buffer is refused
//!   (nil) where the platform refuses its memory. A fill straight into the shapes makes none
//!   ("Straight fills", below), nor does a copy out that moves none of its bytes, a write-back,
//!   a download's or a release's, which reads nothing of the buffer
//!   ([`SurfaceCache::moves_none_out`]): the cache's fills then go on going straight.
//!
//! - **Refused copies.** Each copy the host makes for itself between a cache's buffer, its
//!   shapes, its wide home and its pages (a fill, a refill, a write-back, a copy out, an early
//!   copy, a write's copy into the other shapes of its plane, a copy between the cache and its
//!   home) takes the platform's answer to each of its commands ([`Encoded`]): one it refused, or
//!   an encoder it made not, leaves what the copy was to move as not copied, counted at each
//!   refusal ([`COPY_REFUSED`], the process's first logged). A shape whose fill was refused owes
//!   it still, and one whose write-back was refused stays dirty; a fill of the buffer refused
//!   leaves the cache at its older generation; a buffer whose refill was refused lacks the pages
//!   still, and takes no write-back and makes no copy out over them. A copy out refused, a
//!   command of it or a later round of one that circulates its pieces ([`Rounds`]), moves no
//!   more of a piece's bytes into the pages, and leaves the cache written
//!   ([`SurfaceCache::take_refused_out`]): the `SURFACE_DOWNLOAD` it answers, and each that waits
//!   for it, is answered failed (`RGFX_STATUS_REFUSED`), where before it was answered done over
//!   the pages' older bytes; a release's is logged. So is a copy out that the platform makes no
//!   transfer queue or command buffer for, or whose cache's buffer it refuses its memory
//!   ("Deferred memory"), counted the same: none is made, and the cache stays written, but
//!   where the pages hold all the cache holds all the same, its buffer holding no memory, so no
//!   work wrote it, and no shape holding a write ([`SurfaceCaches::not_copied_out`]), as for a
//!   cache nothing wrote. An early copy refused is not made, its command buffer not committed.
//!   A fill, or a copy into a wide home, refused at a command buffer's begin, a fill there that
//!   the platform makes no transfer queue or command buffer for
//!   ([`SurfaceCaches::fill_not_made`]), and a write's copy into another shape or a copy
//!   between a cache and its home refused at its encoder's end, fails the command buffer, as a
//!   refused memory does
//!   ("Deferred memory"), but with Metal's `MTLCommandBufferErrorInternal`, not
//!   `OutOfMemory`, which an app may answer by letting go of caches of its own, and nothing ran
//!   short of memory ([`Failure`]). The platform's refusal of a command does not say why it
//!   refused, nor does a copy that made no view or piece, so every refused copy answers the
//!   internal error; `OutOfMemory` stays the memory's alone. So does a writers' fence update
//!   at a guest encoder's end that the platform refused, which those copies wait for
//!   ([`FENCE_REFUSED`]): unordered, they would read the encoder's writes too early. A cache's zeros refused leave it unmade, as where the platform makes
//!   no encoder for them, and the host's video's zeros owed. The host tries none again of its
//!   own: the next use, download or release that needs the copy makes it. The guest's own
//!   commands are no such copies: one the platform refused is dropped, and its command buffer
//!   goes on, as a Metal app's goes on past a command its device drops.
//!
//! - **Straight fills.** In the per-shape form a fill of a cache whose buffer holds no memory
//!   copies the pages straight into its shapes' images, with nothing copied into the buffer
//!   ([`SurfaceCache::fills_straight`]): its pages are a view or copied through pieces, it keeps
//!   their layout with no wide home and carries nothing, no texture lies over its buffer as a rule
//!   (a cache the host's video writes itself fills so too: a video op that reads or writes its
//!   buffer makes its memory and has it take the pages first, at its command buffer's begin),
//!   and each shape's rows cross a piece's end only between texels. From the view, a shape's rows
//!   go in one GPU copy; from the pieces the host's CPU copied the pages into ("Staged copies"), in
//!   a copy for each run of rows that lies in one piece, a row that crosses a piece's end split
//!   there ([`shapes::fill_from`]). A fill through the buffer makes two GPU copies of each byte,
//!   the pages into the buffer and the buffer into each shape, and holds the buffer's memory from
//!   then on; a straight one makes one, and a surface filled so and never copied through makes no
//!   memory of its buffer. A shape made later fills the same way while no shape holds a write the
//!   buffer lacks. The buffer then lacks the pages ([`SurfaceCache::lacks`]), and each copy through
//!   it fills it from them first, in the same command buffer ([`refill`]): a fill of its shapes
//!   from it, a write-back, a download, a release's copy and an early copy, but for a copy out that
//!   moves none of its bytes; a fill into the buffer ends it. Its pieces are reserved with the
//!   copy's ("Staged copies"). What else reads or writes the buffer has it take the pages before it
//!   runs: a command buffer whose video ops decode into the buffer or encode from it makes its
//!   memory at its begin, with the caches' lock let go of, so no fill of its uses goes straight,
//!   and a buffer that lacks the pages takes them as a fill of its shapes would ([`Reach::named`]);
//!   a texture made over the buffer has it take them as it is made, on the transfer queue, before
//!   the uses counted after it ([`Caches::texture_over`]). A command that names the buffer with no
//!   begin having readied it is met inside its encoder, where no copy can go before it: it is
//!   dropped, the buffer's memory left unmade, and its command buffer fails with Metal's
//!   `MTLCommandBufferErrorInternal`, counted ([`shapes::LACKING_NAMED`], [`Caches::memory_of`]),
//!   where it read the zeros of the memory's make before; the bundle names the buffer only in
//!   `TEXTURE_FROM_IOSURFACE` creates. A cache that lacks the pages never takes a shape's fill as
//!   zeros ([`SurfaceCache::fills_zeros`]). A refill reads the pages as they are then, not as the
//!   straight fill read them: where the CPU wrote them since without a read-write lock, the buffer,
//!   and a copy out of all of it after a refill, holds those later bytes beside the shapes' writes.
//!   The straight fills, the shapes they filled, their bytes, copies and split rows, and the
//!   refills, are on the caches' straight fills line.
//!
//! [`GpuDevice::new_deferred_buffer_of_length`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::new_deferred_buffer_of_length
//! [`Buffer::make_memory`]: reims_vgpu_vulkan::core::platform::resource::Buffer::make_memory
//! [`CommandBuffer::fail_out_of_memory`]: reims_vgpu_vulkan::core::platform::command::CommandBuffer::fail_out_of_memory
//! [`GpuDevice::own_memory_budget`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::own_memory_budget
//! [`GpuDevice::copies_guest_ram`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::copies_guest_ram
//! [`GpuDevice::recoveries`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::recoveries
//! [`GpuDevice::linear_rows_pitch`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::linear_rows_pitch
//! [`GpuDevice::fresh_surface_never_in_place`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::fresh_surface_never_in_place
//! [`GpuDevice::new_buffer_of_length_padding_unobserved`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::new_buffer_of_length_padding_unobserved
//! [`GpuDevice::new_scratch_buffer_of_length`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::new_scratch_buffer_of_length
//!
//! What the guest observes is IOSurface's contract under its locks: a lock after a GPU write sees
//! it, and a GPU use after a read-write lock sees the CPU's writes. A CPU write made without a
//! read-write lock reaches the GPU at the next fill, as on a GPU of its own memory.
//!
//! **Why a buffer, not an image (measured).** A texture over a Private buffer is a linear image in
//! the GPU's memory on the Vulkan platform, and renders and samples as fast as a Private texture,
//! where one over host pages is a shadow filled across PCIe at each first use. On an RTX 5080
//! Laptop GPU (NVIDIA 615.71.09, Linux 7.2.8, metal2vulkan 45b3427434), a 3840x2400 BGRA8Unorm
//! target, commit to completion, median of 60 frames, two rounds:
//!
//! | frame | Private texture | over a Private buffer | over host pages |
//! |---|---|---|---|
//! | a load-store pass, one quad in a 2400x2400 scissor | 96, 219 us | 105, 169 us | 1497, 1507 us |
//! | the same, a 256x256 scissor | 41 us | 41 us | 276 us |
//! | six full-target draws, each sampling a source of the target's size | 408, 439 us | 436, 440 us | 8563, 8570 us |
//!
//! The runtime renders a linear image in place where the driver reports its format's linear
//! tiling as a color attachment, and on NVIDIA under `VK_NV_linear_color_attachment` where every
//! color attachment of the pass is linear; elsewhere it renders through a stand-in copied within
//! the GPU's memory. Neither is measured on a discrete RADV or ANV device yet.
//!
//! [`RGFX_SURFACE_PAGES_CACHED`]: reims_vgpu_graphics::wire::RGFX_SURFACE_PAGES_CACHED

use std::any::Any;
use std::cell::Cell;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, VecDeque};
use std::ops::{Deref, DerefMut, Range};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use reims_vgpu_graphics::ops::{
    RGFX_SURFACE_USE_REFILL, RGFX_SURFACE_USE_WRITES, RgfxOpSurfaceUse,
};
use reims_vgpu_graphics::region::Region;
use reims_vgpu_graphics::wire::{
    RGFX_BLOCK_RELEASE_NO_CLIENT, RGFX_BLOCK_RELEASE_UNHELD, RgfxBufferOverSurfacePages,
};
use reims_vgpu_video::core::device_memory::{MemoryIdentity, MemoryLife};
use reims_vgpu_vulkan::core::collections::hasher::KeyBuild;
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::num::{ToU64 as _, ToUsize as _};
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder};
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer, CommandQueue, CompletedInfo};
use reims_vgpu_vulkan::core::platform::device::GpuDevice;
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent as _};
use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
#[cfg(unix)]
use reims_vgpu_vulkan::core::platform::resource::SurfaceHandle;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, MemoryFor, Texture as _};
use reims_vgpu_vulkan::core::platform::types::NsRange;
use reims_vgpu_vulkan::core::platform::values::{PagesPlane, TextureDesc};
use reims_vgpu_vulkan::core::platform::{Encoded, Handle, Platform};
use reims_vgpu_vulkan::core::raise::{OnFault, Raise, RaiseResult, refusals};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};

use super::refusing;
use super::surface_order::Marks;
use super::surface_pages::{PagesRefusal, SurfaceView, Unmade, buffer_over};
use super::worker::{Job, Worker};
use crate::device_writes::{self, Watcher};

mod exported;
pub(crate) mod shapes;
#[cfg(any(windows, test))]
mod spares;

/// The caches' maps and sets by block, on the decoder's fixed hasher ([`KeyBuild`]): a begin
/// looks each of its uses' blocks up in several of them.
type HashMap<K, V> = std::collections::HashMap<K, V, KeyBuild>;
/// [`HashMap`]'s set.
type HashSet<K> = std::collections::HashSet<K, KeyBuild>;

pub(crate) use exported::planes_line;

use shapes::{Held, ShapeCounts, ShapeKey, ShapeTable};

/// Whether an encoder was refused for writing two shapes of one plane
/// ([`shapes::UNORDERED_WRITES`]): its line is logged the first time alone, the rest counted
/// (docs/conventions.md).
static UNORDERED_LOGGED: AtomicBool = AtomicBool::new(false);

/// Whether a shape was made over a plane holding one of the other kind ([`shapes::ORDER_CASE`]):
/// its line is logged the first time alone, the rest counted (docs/conventions.md).
static ORDER_CASE_LOGGED: AtomicBool = AtomicBool::new(false);

/// Whether the platform refused a promotion ([`shapes::PROMOTIONS_REFUSED`]): its line is logged
/// the first time alone, the rest counted (docs/conventions.md).
static PROMOTION_REFUSED_LOGGED: AtomicBool = AtomicBool::new(false);

/// Whether a command named a cache's buffer that lacked the pages ([`shapes::LACKING_NAMED`]):
/// its line is logged the first time alone, the rest counted (docs/conventions.md).
static LACKING_LOGGED: AtomicBool = AtomicBool::new(false);

/// The copies run under a live raise handler (the ring loop's, or the entry of the ring-0 thread
/// that asks for them).
const ON: OnFault = OnFault::Return;

/// `MTLResourceStorageModePrivate`, in `MTLResourceOptions`.
pub(crate) const STORAGE_PRIVATE: u64 = 2 << 4;
/// `MTLResourceStorageModeShared`, in `MTLResourceOptions`.
const STORAGE_SHARED: u64 = 0;
/// `MTLResourceStorageModeMask`.
pub(crate) const STORAGE_MASK: u64 = 0xf << 4;

/// Where a cached block's header holds its surface's CPU generation, from the block's first
/// byte: a `u64` the kext writes at each read-write lock, and stores 0 in as it caches the block
/// (the kext's `kRgfxSurfaceCpuGenOffset`, which the processes read for `RGFX_OP_SURFACE_USE`).
pub(crate) const CPU_GEN_OFFSET: u64 = 16;

/// The key the host's read-back queue's end event is kept under among the command queues' end
/// events ([`SurfaceCaches::early_copies`]): an id no guest queue takes, as a context's object
/// ids count up from 1 and never reach 2^40 - 1 (`RGFX_CONTEXT_OBJ_ID_SHIFT`).
const READ_BACK: u64 = u64::MAX;

/// The CPU's generation of the surface whose cached block is at `block`, as the kext last wrote
/// it in the block's header ([`CPU_GEN_OFFSET`]); `None` where the header is not in `region`.
pub(crate) fn cpu_generation(region: &Region, block: u64) -> Option<u64> {
    region.load_u64(block.checked_add(CPU_GEN_OFFSET)?)
}

/// Where a cached block's header holds the count of its surface's clients, from the block's first
/// byte: a `u32` the kext writes as it caches the block, as a process holds it again, as each
/// client goes, and past 0 where a process takes the surface again while a release flagged
/// `RGFX_BLOCK_RELEASE_UNHELD` is unanswered (the kext's `kRgfxSurfaceClientsOffset`).
pub(crate) const CLIENTS_OFFSET: u64 = 12;

/// The count of the clients of the surface whose cached block is at `block`, as the kext last
/// wrote it in the block's header ([`CLIENTS_OFFSET`]); `None` where the header is not in
/// `region`.
pub(crate) fn surface_clients(region: &Region, block: u64) -> Option<u32> {
    let bytes = region.read(block.checked_add(CLIENTS_OFFSET)?, 4)?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

/// One surface's device cache.
pub(crate) struct SurfaceCache<P: Platform> {
    /// The cache: a Private buffer of the surface's bytes, which the block's buffers are.
    device: P::Buffer,
    /// The other end of each copy: the surface's own pages; `None` for a deferred block whose
    /// pages the kext has not named yet.
    pages: Option<CachePages<P>>,
    /// A deferred block's carried pages, while its pages are not named
    /// ([`RGFX_FEATURE_SURFACE_DEFERRED_CARRY`](reims_vgpu_graphics::wire::RGFX_FEATURE_SURFACE_DEFERRED_CARRY)):
    /// what its first fill copies in, over its make's zeros.
    carried: Option<Arc<CarriedPages>>,
    /// The surface's bytes.
    length: u64,
    /// The cache's own bytes: the surface's, or its planes' at the GPU's pitch
    /// ([`Repitched::length`]).
    bytes: u64,
    /// The cache's layout at the GPU's pitch, where it lays its surface's planes out so
    /// ([`Repitched`]); `None` where it holds the surface's bytes in the pages' layout.
    repitched: Option<Arc<Repitched>>,
    /// The surface's planes, as the kext laid it out ([`CacheLayout`]) or a decode wrote it
    /// whole; 0 where neither named them. Diagnostics only ([`CopyTrace`]).
    planes: usize,
    /// The bytes of the surface's texels, where the kext laid the surface out ([`CacheLayout`]:
    /// its planes' rows, [`texel_spans`]): a copy out of the cache copies those alone, so the bytes
    /// of the pages beside them, between rows or outside the planes, stay as the guest's CPU
    /// wrote them, whatever the cache holds there. `None` copies all of the surface's bytes.
    /// The rows are [`Self::layout`]'s, the coded rows a decode may write below a plane's own
    /// among them.
    texels: Option<Vec<Range<u64>>>,
    /// The surface's planes, where [`Self::texels`] holds their rows: as the kext laid it out, or
    /// a decode wrote it whole. Each plane's `rows` are those its copies move: its own, and the
    /// coded rows below them a decode into the cache may write ([`Self::decoded_rows`]).
    layout: Option<Vec<PagesPlane>>,
    /// The CPU's generation of the surface the cache holds; `None` until its first fill.
    generation: Option<u64>,
    /// The writes of the host's devices over the pages its last fill read ([`Watched::writes`]):
    /// the pages hold one it does not where they count more.
    host_read: u64,
    /// A command buffer that may write the cache was committed since the cache was last copied.
    written: bool,
    /// Where the cache may differ from its pages ([`Changed`]): the bytes the host's copies into
    /// the cache's buffer wrote since its last copy out or fill, which a staged copy out moves
    /// alone (the module doc, "Written ranges").
    changed: Changed,
    /// The GPU's work writes the cache's buffer itself as a rule, with no copy of the host's
    /// seen: in the default form, where every texture over the surface lies over the buffer,
    /// and for a cache made for the host's video, whose decodes write it. A copy out of such a
    /// cache moves all of its texels, whatever [`Self::changed`] holds. In the per-shape form an
    /// object over the buffer itself is the exception, which a command buffer that may write the
    /// cache makes the record whole by ([`SurfaceCaches::over_written`]).
    raw: bool,
    /// A staged copy of the cache was made ([`copy`]): the pieces the copies after it make are
    /// counted apart from its first's ([`piece_made`]).
    staged: bool,
    /// The transfer event's value at which the cache's last fill is done; 0 for none.
    filled_at: u64,
    /// The CPU's generation of the surface the cache's first fill is of, owed from the cache's
    /// make, which made it zeros, until the first fill of the cache or a decode that takes it as
    /// met (the module doc, "Fill"); `None` then, and for a deferred block's cache, which owes
    /// none but where it carries pages (generation 0, of them alone).
    first_fill: Option<u64>,
    /// The context of the first buffer over the block while its first fill is owed (`Some(None)`
    /// for one of no context): a command buffer of its with work that may reach the cache with no
    /// use named makes the fill ([`SurfaceCaches::fill_reached`]), as does a buffer over the
    /// block of any other context.
    owner: Option<Option<u32>>,
    /// The cache holds its make's zeros where a decode's picture is to land: a decode took its
    /// first fill as met ([`SurfaceCaches::before_one`]), and has not yet answered its picture
    /// ([`SurfaceCaches::decoded`]), which a decode that answers none makes.
    zeros: bool,
    /// Each queue whose command buffers used the cache since its last copy, with the value of the
    /// queue's end event the latest of them signals.
    users: HashMap<u64, u64>,
    /// The ends the CPU waits for before the host's video writes or reads the cache off the
    /// queues ([`Caches::wait_users_ended`]): for each queue, the end values of its committed
    /// command buffers that used the cache and held no video op, each with the number its use
    /// was counted under ([`QueueEnds`]), so a wait takes only those of buffers counted before its
    /// own. One entry a queue; the marks its end event has reached go at the queue's next marks
    /// and at each wait, and an entry with none left goes. Kept past the cache's copies, which
    /// `users` is emptied at.
    ended: HashMap<u64, QueueEnds>,
    /// What its last fill waited for on the GPU, for the log of a wait for it
    /// ([`Caches::waits_named`]).
    fill_waited: FillWaited,
    /// The copies of the cache asked while command buffers they follow were begun and not
    /// finished ([`Deferred`]): how many were asked, and how many made, each its number in that
    /// order; and the event each signals to its number once it is made, which the command buffers
    /// begun after it that follow it wait for on the GPU, made at the first such buffer.
    asked: u64,
    made: u64,
    event: Option<P::SharedEvent>,
    /// Where the block was deferred, the block's size its `SURFACE_PAGES` gave, which a
    /// `BUFFER_OVER_SURFACE_PAGES` is checked against while the block has no view: its cache
    /// counts against the deferred budget until it goes, its pages named or not.
    deferred: Option<u64>,
    /// Whether the CPU reads the surface back after each GPU write, and the early copy that
    /// follows from it ([`SurfaceCaches::early_copies`]).
    read_back: ReadBack,
    /// The cache's last copy into its pages on the transfer queue ([`SurfaceCaches::write_back`]),
    /// until it lands: a download or a release that copies nothing waits for it, as for an
    /// early copy, and so does a use that writes the cache, on the GPU.
    out: Option<OutCopy<P>>,
    /// The cache's life, where its memory was made for the host's video (exportable, or a
    /// dma-buf: [`CacheMaker::make`]), as the host's video keeps what it makes of the
    /// cache's memory (an import of it, [`SurfaceCaches::identity`]): it ends as the cache goes.
    /// `None` for any other cache, whose memory no device of the host's video reaches.
    life: Option<MemoryLife>,
    /// Where the cache is laid out at the GPU's pitch, the buffer the textures over the surface
    /// that pass their plane's texels there lie over, once one is made ([`WideHome`]).
    wide: Option<WideHome<P>>,
    /// The images of the shapes of texture made over the surface, in the per-shape form
    /// ([`shapes`]); none in the default form.
    shapes: ShapeTable<P::Texture>,
    /// In the default form, the shapes the per-shape form would make over the surface, with no
    /// images and no bytes held: what the counts of the per-shape form's bound read
    /// ([`SurfaceCaches::shadow_shape`]); none in the per-shape form, and none of a cache for the
    /// host's video.
    shadow: ShapeTable<()>,
    /// The storage shapes' extents whose plain shapes' promotions it owes, each with the shapes'
    /// clock at its ask ([`shapes`]' "Promotion", [`SurfaceCaches::ask_promotion`]).
    promote: Vec<(ShapeKey, u64)>,
    /// The extents of the promotions a begin waited for its users once, the latest
    /// [`shapes::PROMOTED_KEPT`]: no begin waits for one of them again
    /// ([`promote_at_begin`]).
    waited: VecDeque<ShapeKey>,
    /// The extents of its last [`shapes::PROMOTED_KEPT`] promotions, the latest last: a plain
    /// texture of one takes the storage shape at its make ([`SurfaceCaches::promoted_at_make`]).
    promoted: VecDeque<ShapeKey>,
    /// Where the cache was made for the host's video, the surface its planes may take
    /// ([`exported`]).
    surface: exported::CacheSurface<P>,
    /// Whether the caches' budget counts the buffer's bytes, its memory made, and what made it
    /// and copied through it since ([`BufferMemory`]).
    memory: BufferMemory,
    /// The buffer lacks the pages' bytes its shapes hold: a fill made while its memory was not
    /// made copied the pages into the shapes' images alone (the module doc, "Straight fills").
    /// A copy through the buffer fills it from the pages first ([`refill`]), which ends it.
    lacks: bool,
    /// In the per-shape form, what the guest's textures that lie over the buffer itself hold
    /// ([`Unshaped`]): while one lives, the buffer is kept as current as the shapes (the module
    /// doc of [`shapes`], "Textures over the buffer").
    unshaped: Arc<()>,
}

impl<P: Platform> SurfaceCache<P> {
    /// Whether a guest texture that lies over the buffer itself lives ([`Unshaped`]).
    fn unshaped_live(&self) -> bool {
        Arc::strong_count(&self.unshaped) > 1
    }
}

/// A guest texture, or a view of one, that lies over a device cache's buffer itself in the
/// per-shape form, not over a shape's image (one that took no shape, or one made over the buffer):
/// its hold on the cache, which counts it live while its entry lives
/// ([`SurfaceCache::unshaped_live`]), the block, whether its usage lets a shader write it, and the
/// bytes of the buffer it covers.
#[derive(Clone)]
pub(crate) struct Unshaped {
    pub(crate) block: u64,
    pub(crate) writes: bool,
    pub(crate) span: std::ops::Range<u64>,
    #[allow(dead_code)] // held for its count alone
    live: Arc<()>,
}

/// A cache's buffer's memory as the caches' budget counts it ([`SurfaceCache::held`]): a buffer
/// made deferred holds none until a copy through it, or a command or a texture of the guest's
/// over it, makes it (the module doc, "Deferred memory"), and its bytes count from then. A
/// diagnostic beside the budget: what made it, and how many of the caches' copies went through
/// it since ([`CachesLive::once_fill_bytes`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BufferMemory {
    /// The budget counts the buffer's bytes: its memory was seen made
    /// ([`SurfaceCaches::count_made`]).
    counted: bool,
    /// What made the memory, once seen made; `None` before.
    by: Option<MadeBy>,
    /// The use a make of the caches', with their lock let go of ([`Caches::make_memory`]), asked
    /// the memory for while it was not made ([`SurfaceCaches::deferred_buffer`]): what made it,
    /// where it is seen made next.
    asked: Option<MemoryFor>,
    /// The caches' copies through the buffer since its memory was made: fills, fills of its
    /// shapes, copies out, early copies and writes' copies into other shapes of their plane.
    through: u64,
    /// A command of the guest's named the buffer itself (an object over it,
    /// [`SurfaceCaches::over_written`]).
    commanded: bool,
    /// The memory holds zeros that the host's video may write over, for a cache it writes itself
    /// ([`exported::VideoMemory::written_outside`]): made at the cache's make, which zeroed it
    /// on the transfer queue where the host's video writes it ([`SurfaceCaches::zeros_of_new`]);
    /// zeroed so since ([`SurfaceCaches::zero_for_video`]); or reached by the platform's work, a
    /// copy of the caches' through it, which the platform's own zeros are ahead of.
    zeroed: bool,
}

/// What made a cache's buffer's memory ([`BufferMemory::by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MadeBy {
    /// The cache's make: a buffer not made deferred.
    Make,
    /// A copy of the caches' own through it, for this use.
    Copy(MemoryFor),
    /// A use the caches did not ask it for: a command of the guest's that names the buffer
    /// (`super::GraphicsDecoder::require_buffer`), or a texture made over it.
    Other,
}

impl BufferMemory {
    /// The memory of a new cache's buffer, `made` at its make or not.
    fn new(made: bool) -> Self {
        BufferMemory {
            counted: made,
            by: made.then_some(MadeBy::Make),
            zeroed: made,
            ..BufferMemory::default()
        }
    }

    /// The memory seen made: what made it, where nothing was seen to yet, the make the caches
    /// asked, else a use they did not ask it for.
    fn seen(&mut self) {
        if self.by.is_none() {
            self.by = Some(self.asked.take().map_or(MadeBy::Other, MadeBy::Copy));
        }
        self.asked = None;
    }

    /// A copy through the buffer, which made its memory for `made_for` where `made_now`.
    fn copied_through(&mut self, made_now: bool, made_for: MemoryFor) {
        if made_now {
            self.by = Some(MadeBy::Copy(made_for));
            self.asked = None;
        } else {
            self.seen();
        }
        self.through += 1;
        self.zeroed = true;
    }

    /// The bytes of `bytes` the buffer holds that a fill, a download or anything else made, where
    /// it is made deferred and copied through exactly once since, with no command of the guest's
    /// naming it: (fill, download, other); none for any other buffer.
    fn once(&self, bytes: u64) -> (u64, u64, u64) {
        if !self.counted || self.through != 1 || self.commanded {
            return (0, 0, 0);
        }
        match self.by {
            Some(MadeBy::Copy(MemoryFor::Fill | MemoryFor::FillShapes)) => (bytes, 0, 0),
            Some(MadeBy::Copy(MemoryFor::Download)) => (0, bytes, 0),
            Some(MadeBy::Make) | None => (0, 0, 0),
            Some(_) => (0, 0, bytes),
        }
    }
}

/// Where a cache's buffer may differ from its pages ([`SurfaceCache::changed`]), as bytes of the
/// surface: in the per-shape form the GPU's work writes the shapes' images, and the buffer
/// changes only by the host's copies into it, each of which adds its bytes here as it is
/// encoded; a copy out or a fill of the named pages, once encoded, leaves it empty.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Changed {
    /// These bytes, sorted and apart: none but them differ.
    Spans(Vec<Range<u64>>),
    /// Any byte may differ.
    All,
}

impl Changed {
    /// None differ: the buffer holds its pages' bytes.
    fn none() -> Self {
        Changed::Spans(Vec::new())
    }

    /// The bytes `span` may differ too.
    fn add(&mut self, span: Range<u64>) {
        let Changed::Spans(spans) = self else {
            return;
        };
        if span.is_empty() {
            return;
        }
        // The spans that touch or overlap `span` join it; the rest keep their places.
        let first = spans.partition_point(|s| s.end < span.start);
        let last = spans.partition_point(|s| s.start <= span.end);
        let joined = match spans.get(first..last) {
            Some([one, .., end]) => one.start.min(span.start)..end.end.max(span.end),
            Some([one]) => one.start.min(span.start)..one.end.max(span.end),
            _ => span,
        };
        spans.splice(first..last, [joined]);
    }
}

/// [`shapes::UNREFERENCED_FOR`] in nanoseconds, the shapes' clock's unit in the per-shape form.
const AGE_PERIOD: u64 = shapes::UNREFERENCED_FOR.as_nanos() as u64;

/// The shapes' clock `clock` at a use, a tick past its last: where the platform's clock `now` is
/// given, in the per-shape form, at least it in nanoseconds, which the age rule reads
/// ([`shapes::UNREFERENCED_FOR`]).
fn tick(clock: &mut u64, now: Option<&Now>) -> u64 {
    let now = now.map_or(0, |now| now().as_nanos());
    *clock = now.max(clock.saturating_add(1));
    *clock
}

/// Of `bytes`, the parts that lie in `spans`, sorted and apart: each of `bytes` cut to them, in
/// `bytes`' order.
fn clip(spans: &[Range<u64>], bytes: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut out = Vec::new();
    for b in bytes {
        let first = spans.partition_point(|s| s.end <= b.start);
        for s in spans[first..].iter().take_while(|s| s.start < b.end) {
            out.push(s.start.max(b.start)..s.end.min(b.end));
        }
    }
    out
}

/// A laid-out cache's wide home (the module doc, "Wider than the plane"): a buffer that keeps
/// the surface's own layout, which the textures over the surface that pass their plane's texels
/// at the cache's pitch lie over, at the surface's place and pitch.
struct WideHome<P: Platform> {
    /// A Shared buffer over the block's view of its pages, or a Private stand-in of their layout.
    buffer: P::Buffer,
    /// The buffer lies over the surface's pages (not a stand-in).
    pages: bool,
    /// The home lacks texels the cache holds: the next command buffer that uses the block copies
    /// the cache's texels into it before its work ([`SurfaceCaches::before_one`]).
    stale: bool,
}

impl<P: Platform> SurfaceCache<P> {
    /// The bytes the cache holds in the caches' budget: its buffer's, once its memory is counted
    /// made ([`BufferMemory::counted`]), and its shapes' images' ([`shapes`]).
    fn held(&self) -> u64 {
        self.buffer_held().saturating_add(self.shapes.bytes())
    }

    /// The bytes of the cache's buffer the caches' budget counts: its own, once its memory is
    /// counted made, else none.
    fn buffer_held(&self) -> u64 {
        if self.memory.counted { self.bytes } else { 0 }
    }

    /// A copy of the caches' own through the cache's buffer, for `made_for`: its memory made
    /// first where it is not ([`memory_of`]), and the copy counted among those through it
    /// ([`BufferMemory::through`]). Whether the buffer holds its memory; `false`, nothing
    /// counted, where the platform refused it.
    fn copy_through(&mut self, made_for: MemoryFor) -> bool {
        let made_now = !self.device.memory_made();
        if !memory_of::<P>(&self.device, made_for) {
            return false;
        }
        self.memory.copied_through(made_now, made_for);
        true
    }

    /// The bytes a copy `way` moves between the cache and its pages: a fill's, all of the
    /// surface's the cache holds; a copy out's, its texels where its layout is known, else all
    /// of the surface's.
    fn moved(&self, way: Way) -> u64 {
        match (&self.repitched, way, &self.texels) {
            (Some(laid), _, _) => laid.texel_bytes(),
            (None, Way::Out, Some(spans)) => spans.iter().map(|span| span.end - span.start).sum(),
            (None, _, _) => self.length,
        }
    }

    /// `pieces` of the surface's bytes, each with its first byte at a copy's other end, as a copy
    /// between the cache and that end moves them: each part's byte at the other end, its byte in
    /// the cache and its bytes. A cache laid out at the GPU's pitch cuts them to its rows
    /// ([`Repitched::cut`]); one in the pages' layout moves each whole to its own byte.
    fn moves(&self, pieces: impl IntoIterator<Item = (Range<u64>, u64)>) -> Vec<(u64, u64, u64)> {
        match &self.repitched {
            Some(laid) => laid.cut(pieces),
            None => (pieces.into_iter())
                .filter(|(bytes, _)| !bytes.is_empty())
                .map(|(bytes, other)| (other, bytes.start, bytes.end - bytes.start))
                .collect(),
        }
    }

    /// The bytes of the surface the cache's record holds may differ from its pages
    /// ([`Self::changed`]), each within the surface; `None` where any may: the record is whole,
    /// or textures lie over the buffer ([`Self::raw`]).
    fn written_spans(&self) -> Option<Vec<Range<u64>>> {
        match &self.changed {
            Changed::Spans(spans) if !self.raw => Some(
                (spans.iter())
                    .map(|s| s.start.min(self.length)..s.end.min(self.length))
                    .filter(|s| !s.is_empty())
                    .collect(),
            ),
            Changed::Spans(_) | Changed::All => None,
        }
    }

    /// A staged copy out's bytes: those its CPU copy moves into the pages, the surface's texels
    /// where its layout is known, else all of its bytes, cut to those the record holds may
    /// differ ([`Self::written_spans`]); and the record's own, which its GPU copy moves into the
    /// staging pieces, `None` for all of the cache's. A copy the record narrows is counted in
    /// `counts`, with the texels' bytes it leaves as the pages hold them, and on the counts line
    /// where the copies are `timed` ([`UNWRITTEN_KIB`], [`UNWRITTEN_NONE`]).
    fn out_bytes(
        &self,
        counts: &mut CacheCounts,
        timed: Option<&Now>,
    ) -> (Vec<Range<u64>>, Option<Vec<Range<u64>>>) {
        let whole = 0..self.length;
        let texels = (self.texels.clone()).unwrap_or_else(|| vec![whole]);
        let Some(written) = self.written_spans() else {
            return (texels, None);
        };
        let cpu = clip(&written, &texels);
        let bytes = |spans: &[Range<u64>]| spans.iter().map(|s| s.end - s.start).sum::<u64>();
        let left = bytes(&texels).saturating_sub(bytes(&cpu));
        counts.narrowed += 1;
        counts.unwritten_bytes += left;
        counts.narrowed_none += u64::from(cpu.is_empty());
        if timed.is_some() {
            reims_vgpu_vulkan::answer::count_kind_by(UNWRITTEN_KIB, left.div_ceil(1024));
            if cpu.is_empty() {
                reims_vgpu_vulkan::answer::count_kind(UNWRITTEN_NONE);
            }
        }
        (cpu, Some(written))
    }

    /// Whether the cache holds a write its pages lack ([`Self::written`]), its last copy into them
    /// having landed short among them ([`Self::take_refused_out`]).
    fn holds_write(&self) -> bool {
        self.written || (self.out.as_ref()).is_some_and(|out| out.landing.refused())
    }

    /// The cache's last copy into its pages, where it landed short of what it was to move (a
    /// later round of a copy that circulates its pieces the platform refused, [`Rounds`]), is
    /// taken back: the cache holds its write still, and the next download or release copies it
    /// again (the module doc, "Refused copies"). The copy has ended, so nothing waits for it.
    fn take_refused_out(&mut self) {
        if (self.out.as_ref()).is_some_and(|out| out.landing.refused()) {
            self.out = None;
            self.written = true;
        }
    }

    /// Whether a copy of the cache out to its pages moves none of its bytes, with no shape
    /// holding a write to copy into the buffer first: a staged copy out whose record holds none of
    /// the texels that may differ from the pages ([`Self::out_bytes`]).
    fn moves_none_out(&self) -> bool {
        let whole = 0..self.length;
        let texels = (self.texels.clone()).unwrap_or_else(|| vec![whole]);
        matches!(self.pages, Some(CachePages::Copied(_)))
            && !self.shapes.iter().any(|s| s.dirty)
            && (self.written_spans()).is_some_and(|written| clip(&written, &texels).is_empty())
    }

    /// Whether the pages hold all the cache holds, whatever marks it written: a copy out would
    /// move none of its bytes ([`Self::moves_none_out`]), or its buffer holds no memory, so no
    /// work wrote it (the module doc, "Deferred memory": a command that names a buffer whose
    /// memory is refused is dropped), and no shape holds a write ([`shapes::Shape::dirty`]).
    fn pages_hold_all(&self) -> bool {
        self.moves_none_out()
            || (!self.device.memory_made() && !self.shapes.iter().any(|s| s.dirty))
    }

    /// A decode into the cache's buffer may write `rows` rows of the plane whose rows hold the
    /// surface's byte `offset`, `bytes_per_row` apart, from that byte's row on: its picture's
    /// coded rows, past its crop's (`OutputPlane::rows_held`). The cache's copies, both ways,
    /// move them from now on, as far as the surface holds rows for the plane ([`held_rows`]):
    /// the pages take the rows the decode wrote below the crop, as a Mac's decoder writes them
    /// into the surface, and a fill after it brings the pages' own there. A decode that lands
    /// the crop alone (a copy of it, not the hardware's write in place) leaves those rows as the
    /// cache held them: the pages' from a fill since the first such decode, else the zeros of
    /// the cache's make. Whether they move more rows than before; none where the layout is
    /// unknown, as the copies then move all of the surface's bytes.
    fn decoded_rows(&mut self, (offset, bytes_per_row): (u64, u64), rows: u64) -> bool {
        let length = self.length;
        let Some(layout) = &mut self.layout else {
            return false;
        };
        let holds = |p: &PagesPlane| {
            (offset.checked_sub(p.offset)).is_some_and(|from| {
                p.bytes_per_row == bytes_per_row
                    && bytes_per_row != 0
                    && from / bytes_per_row < p.rows
                    && from % bytes_per_row < p.row_bytes
            })
        };
        let Some(at) = layout.iter().position(holds) else {
            return false;
        };
        let plane = layout[at];
        let row = (offset - plane.offset) / bytes_per_row;
        let to = row
            .saturating_add(rows)
            .min(held_rows(layout, &plane, length));
        if to <= plane.rows {
            return false;
        }
        layout[at].rows = to;
        self.texels = Some(texel_spans(layout));
        if let Some(laid) = &mut self.repitched {
            Arc::make_mut(laid).decoded(plane.offset, bytes_per_row, to);
        }
        true
    }

    /// The host's copies of the shapes `ids` into the cache's buffer are encoded, each its whole
    /// extent at its place ([`shapes::write_back`]): their bytes may differ from the pages'.
    fn wrote_shapes(&mut self, ids: &[u64]) {
        for shape in self.shapes.iter().filter(|s| ids.contains(&s.id())) {
            self.changed.add(shape.key.span());
        }
    }

    /// Whether a fill of its shapes from its buffer would copy zeros (the module doc of `shapes`,
    /// "Zeros"): its buffer holds no memory yet, so it reads zero, as every copy into it makes its
    /// memory first; no fill went straight into the shapes ([`Self::lacks`]), whose new shapes
    /// take the pages' bytes; and no shape holds a write the buffer lacks, none that
    /// [`shapes::write_back`] would copy into it first.
    fn fills_zeros(&self) -> bool {
        !self.device.memory_made() && !self.lacks && !self.shapes.iter().any(|s| s.dirty && !s.owed)
    }

    /// Whether a fill of the cache from its pages goes straight into its shapes' images, with
    /// nothing copied into its buffer (the module doc, "Straight fills"): its buffer holds no
    /// memory, its pages are a view or are copied through pieces of `piece` bytes, it keeps the
    /// pages' layout with no wide home, no texture lies over the buffer as a rule
    /// ([`Self::raw`]; a cache the host's video writes itself is raw for its decodes, which
    /// make its memory and have it take the pages first, [`Caches::before_answering`]), and each
    /// shape's rows cross a piece's end only between texels.
    fn fills_straight(&self, piece: u64) -> bool {
        if self.device.memory_made()
            || (self.raw && !self.surface.written_outside())
            || self.carried.is_some()
            || self.repitched.is_some()
            || self.wide.is_some()
        {
            return false;
        }
        match &self.pages {
            Some(CachePages::View(_)) => true,
            Some(CachePages::Copied(_)) => (self.shapes.iter()).all(|s| {
                let key = &s.key;
                let texel = key.texel_bytes;
                texel != 0
                    && piece.is_multiple_of(texel)
                    && key.offset.is_multiple_of(texel)
                    && key.bytes_per_row.is_multiple_of(texel)
            }),
            Some(CachePages::Runs { .. }) | None => false,
        }
    }
}

/// A copy of a cache into its pages on the transfer queue ([`SurfaceCaches::write_back`]): the
/// transfer event's value it signals as it ends, and its landing; for a copy that circulates its
/// pieces ([`Rounds`]), its own event, which stands for the transfer event's value, and
/// [`ROUNDS_DRAINED`], set once its last round's bytes are in the pages.
struct OutCopy<P: Platform> {
    value: u64,
    landing: Arc<Landing>,
    own: Option<P::SharedEvent>,
}

impl<P: Platform> OutCopy<P> {
    /// Has `cb` wait on the GPU for the copy: on `transfer`, the transfer event, at its value, or
    /// on its own event where it has one.
    fn wait(&self, cb: &P::CommandBuffer, transfer: &P::Event) -> RaiseResult<()> {
        match &self.own {
            Some(own) => cb.encode_wait(Some(EventRef::Shared(own)), self.value),
            None => cb.encode_wait(Some(EventRef::Event(transfer)), self.value),
        }
    }
}

/// A copy of a cache into pages asked and not yet landed, by the pages' host addresses in the
/// guest's RAM ([`SurfaceCaches::copies_into`]): a release's, from its ask on, as it may wait for
/// the buffers that write the cache before it is made, or one made on the transfer queue.
struct IntoPages {
    runs: Vec<Range<u64>>,
    landing: Arc<Landing>,
}

/// What a cache knows of the CPU's reads of its surface after the GPU's writes, and its early
/// copy into the pages ([`SurfaceCaches::early_copies`]).
#[derive(Default)]
struct ReadBack {
    /// Uses that may write the cache counted since it was last copied into its pages: by a
    /// download, a release or an early copy.
    writes: u32,
    /// A download copied a write that was the only one since the cache's last copy: each later
    /// writer that is again the only one is copied out as it ends.
    on: bool,
    /// An early copy that no download has asked for since.
    unread: bool,
    /// The last early copy, which a download or a release of the cache nothing wrote since waits
    /// for, and a use that writes the cache waits for, until it lands.
    copy: Option<EarlyCopy>,
    /// The early copies made since the cache's last other copy into its pages, oldest first,
    /// those landed let go of as one is added: each with the number its writer's use was counted
    /// under ([`Count`]), and its landing. A video op's wait takes the last behind a writer
    /// counted before its own command buffer ([`Caches::wait_copied_out`]); each copy waits on
    /// the GPU for the one before it, so its landing holds theirs.
    copies: Vec<(u64, Arc<Landing>)>,
}

/// An early copy of a cache into its pages: a command buffer of the host's on the queue of the
/// writer it follows, which signals that queue's end event at `value`.
struct EarlyCopy {
    queue: u64,
    value: u64,
    landing: Arc<Landing>,
}

/// A copy into a cache's pages until it lands (an early copy, or one on the transfer queue): the
/// answers waiting for it, given as the platform sees its command buffer done, and the threads
/// waiting for it ([`Caches::wait_copied_out`], [`Caches::wait_copies_into`]).
struct Landing {
    /// The answers waiting, each given whether the copy moved all it was to; `None` once it
    /// landed.
    waiting: Mutex<Option<Vec<Landed>>>,
    /// The platform refused a command of the copy, which lands without all it was to move (the
    /// module doc, "Refused copies"): set as it lands.
    refused: AtomicBool,
    landed: Condvar,
    /// What its command buffer's completion gave of the copy, for a slow answer's line, and a
    /// release's pace ([`ReleasePace`]).
    times: Mutex<CopyTimes>,
}

/// What a copy into a cache's pages took, as its command buffer completed, for the line of an
/// answer that waited for it ([`CopyTrace`]): diagnostics only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyTimes {
    /// Its command buffer's `GPUStartTime` and `GPUEndTime` ([`CompletedInfo::gpu_times_ns`]),
    /// in nanoseconds of the platform's host clock: `None` where the platform gave none.
    pub(crate) gpu: Option<(u64, u64)>,
    /// How long the host's CPU took to copy a staging buffer's bytes into the pages after it
    /// (a copied cache's, [`CachePages::Copied`]); zero where the copy wrote the pages itself.
    pub(crate) staged: std::time::Duration,
}

/// What a `SURFACE_DOWNLOAD`'s or a `BLOCK_RELEASE`'s answer waited for once it was carried out:
/// the cache, how its pages took it, and the copy the answer came with, for the line of an
/// answer that came late ([`super::GraphicsDecoder::timed`]). Diagnostics only: nothing reads it
/// to decide anything.
#[derive(Default)]
pub(crate) struct CopyTrace {
    traced: Mutex<Traced>,
    /// The platform's monotonic clock, which times a staging buffer's copy into the pages;
    /// `None` times none.
    now: Option<Now>,
}

/// A read of the platform's monotonic clock.
pub(crate) type Now = Arc<dyn Fn() -> MonoTime + Send + Sync>;

/// [`CopyTrace`]'s record.
#[derive(Default)]
struct Traced {
    /// The cache's planes, as the kext's ask or a decode laid its surface out (0 where neither
    /// did), and its bytes; `None` where the block had no cache.
    cache: Option<(usize, u64)>,
    /// How the copy reaches the pages ([`CachePages`]): "a view", "runs" or "a staging buffer".
    into: &'static str,
    /// `Some` with the queues whose command buffers that used the cache the copy waited for on
    /// the GPU, where the answer made a copy; `None` where it waited for one in flight, or for
    /// nothing.
    users: Option<usize>,
    /// The copies the answer waited for: its own, or those in flight; it came with the last of
    /// them to end on the GPU.
    landings: Vec<Arc<Landing>>,
}

/// What a late answer's copy phase was ([`CopyTrace::split`]), as its line says it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopySplit {
    /// The cache's planes and bytes; `None` where the block had no cache.
    pub(crate) cache: Option<(usize, u64)>,
    /// [`Traced::into`].
    pub(crate) into: &'static str,
    /// [`Traced::users`].
    pub(crate) users: Option<usize>,
    /// The copies the answer waited for: 0 where it waited for none.
    pub(crate) copies: usize,
    /// Of the copy phase: before the GPU had run the copy (the GPU's wait for the command
    /// buffers that used the cache, the transfer queue's work ahead of it, and the platform's
    /// sight of its end), the GPU's run of it, and the CPU's copy of a staging buffer after it.
    /// `wait` and `transfer` are `None` where the platform gave no GPU times.
    pub(crate) wait: Option<std::time::Duration>,
    pub(crate) transfer: Option<std::time::Duration>,
    pub(crate) staged: std::time::Duration,
}

impl CopyTrace {
    /// A trace whose copies time a staging buffer's copy into the pages by `now`.
    pub(crate) fn new(now: Now) -> Self {
        CopyTrace {
            traced: Mutex::default(),
            now: Some(now),
        }
    }

    /// The cache of the block at `block` in `caches`, and how its pages take a copy.
    fn cache<P: Platform>(&self, caches: &HashMap<u64, SurfaceCache<P>>, block: u64) {
        let mut traced = self.traced.lock();
        let Some(cache) = caches.get(&block) else {
            return;
        };
        traced.cache = Some((cache.planes, cache.length));
        traced.into = match &cache.pages {
            Some(CachePages::View(_)) => "a view",
            Some(CachePages::Runs { .. }) => "runs",
            Some(CachePages::Copied(_)) => "a staging buffer",
            None => "no pages",
        };
    }

    /// The answer made a copy, after the command buffers of `users` queues on the GPU.
    fn made(&self, users: usize, landing: &Arc<Landing>) {
        let mut traced = self.traced.lock();
        traced.users = Some(users);
        traced.landings = vec![Arc::clone(landing)];
    }

    /// The answer waits for `landings`, copies in flight.
    fn behind(&self, landings: &[Arc<Landing>]) {
        self.traced.lock().landings = landings.to_vec();
    }

    /// The copy phase of the answer, `copy` long, split ([`CopySplit`]).
    pub(crate) fn split(&self, copy: std::time::Duration) -> CopySplit {
        let traced = self.traced.lock();
        let times = (traced.landings.iter())
            .map(|landing| *landing.times.lock())
            .max_by_key(|times| times.gpu.map(|(_, end)| end))
            .unwrap_or_default();
        let transfer = times
            .gpu
            .map(|(start, end)| std::time::Duration::from_nanos(end.saturating_sub(start)));
        let wait =
            transfer.map(|transfer| copy.saturating_sub(transfer).saturating_sub(times.staged));
        CopySplit {
            cache: traced.cache,
            into: traced.into,
            users: traced.users,
            copies: traced.landings.len(),
            wait,
            transfer,
            staged: times.staged,
        }
    }
}

/// What runs once, as what it waits for is done: an answer waiting for a copy to land, or what a
/// copy out of a cache runs as it is carried out.
pub(crate) type Answer = Box<dyn FnOnce() + Send>;

/// What an answer waiting for a copy into a cache's pages runs as it lands, given whether it
/// moved all it was to ([`Landing::then`]).
type Landed = Box<dyn FnOnce(bool) + Send>;

/// What a copy into a cache's pages answers where the platform raised at it or refused a command
/// of it ([`CopyAnswers`]).
pub(crate) type Failed = Box<dyn FnOnce(Raise) + Send>;

/// A `SURFACE_DOWNLOAD`'s or a `BLOCK_RELEASE`'s answers ([`SurfaceCaches::download`],
/// [`SurfaceCaches::released`]): `done` once the pages hold the cache, or `failed` where the
/// platform raised at the copy, or refused a command of it, so the pages lack what the cache
/// holds (the module doc, "Refused copies"). The first given goes; the other is dropped ungiven.
#[derive(Clone)]
pub(crate) struct CopyAnswers(Arc<Mutex<Option<(Answer, Failed)>>>);

impl CopyAnswers {
    pub(crate) fn new(done: Answer, failed: Failed) -> Self {
        CopyAnswers(Arc::new(Mutex::new(Some((done, failed)))))
    }

    /// Answers that answer nothing: a copy no message of the guest's asked.
    fn none() -> Self {
        CopyAnswers::new(Box::new(|| {}), Box::new(|_| {}))
    }

    /// The pages hold the cache.
    fn done(&self) {
        let answers = self.0.lock().take();
        if let Some((done, _)) = answers {
            done();
        }
    }

    /// The platform raised at the copy: `raise`.
    pub(crate) fn failed(&self, raise: Raise) {
        let answers = self.0.lock().take();
        if let Some((_, failed)) = answers {
            failed(raise);
        }
    }

    /// The copy landed, `whole` where it moved all it was to: done, else failed as refused.
    fn landed(&self, whole: bool) {
        match whole {
            true => self.done(),
            false => self.failed(copy_refused_raise()),
        }
    }
}

impl Landing {
    /// A copy in flight.
    fn new() -> Arc<Self> {
        Arc::new(Landing {
            waiting: Mutex::new(Some(Vec::new())),
            refused: AtomicBool::new(false),
            landed: Condvar::new(),
            times: Mutex::new(CopyTimes::default()),
        })
    }

    /// [`Self::land`], its copy's command buffer having completed with `gpu`, its GPU times, and
    /// its staging buffer copied into the pages in `staged`.
    fn land_timed(&self, gpu: Option<(u64, u64)>, staged: std::time::Duration) {
        *self.times.lock() = CopyTimes { gpu, staged };
        self.land();
    }

    /// Whether the copy landed.
    fn landed(&self) -> bool {
        self.waiting.lock().is_none()
    }

    /// The copy lands short of what it was to move, the platform having refused a command of it
    /// ([`Self::land`] next).
    fn refuse(&self) {
        self.refused.store(true, Ordering::Release);
    }

    /// Whether the copy landed short of what it was to move ([`Self::refuse`]).
    fn refused(&self) -> bool {
        self.refused.load(Ordering::Acquire)
    }

    /// [`Self::landed`], its lock tried: `None` where it is held.
    fn try_landed(&self) -> Option<bool> {
        Some(self.waiting.try_lock()?.is_none())
    }

    /// Gives `done` once the copy landed, with whether it moved all it was to: here where it has.
    fn then(&self, done: Landed) {
        let mut waiting = self.waiting.lock();
        match waiting.as_mut() {
            Some(answers) => answers.push(done),
            None => {
                drop(waiting);
                done(!self.refused());
            }
        }
    }

    /// The copy landed: the threads waiting are woken, and the answers given.
    fn land(&self) {
        let answers = self.waiting.lock().take();
        self.landed.notify_all();
        let whole = !self.refused();
        for done in answers.into_iter().flatten() {
            done(whole);
        }
    }

    /// Waits for the copy to land, in slices of [`FILL_WAIT_SLICE`] each woken at once by its
    /// landing, until `over` answers true after a slice it did not land in ([`Over`]), as a
    /// fill's wait does ([`Fills::wait`]); whether it landed.
    fn wait(&self, over: Over<'_>) -> bool {
        let mut waiting = self.waiting.lock();
        while waiting.is_some() {
            if self
                .landed
                .wait_for(&mut waiting, FILL_WAIT_SLICE)
                .timed_out()
                && waiting.is_some()
                && MutexGuard::unlocked(&mut waiting, &mut *over)
            {
                return false;
            }
        }
        true
    }
}

/// Answers `answers` once every copy of `landings` has landed: done at once where none is in
/// flight; failed, as refused, once one lands short of what it was to move (the module doc,
/// "Refused copies").
fn after_landings(mut landings: Vec<Arc<Landing>>, answers: CopyAnswers) {
    match landings.pop() {
        Some(landing) => landing.then(Box::new(move |whole| match whole {
            true => after_landings(landings, answers),
            false => answers.landed(false),
        })),
        None => answers.done(),
    }
}

/// The degradation code of a copy of the host's own between a cache and its shapes, home or
/// pages that the platform refused a command or the encoder of, counted at each refusal (the
/// module doc, "Refused copies"; docs/conventions.md).
pub(crate) const COPY_REFUSED: &str = "surface-copy-refused";

/// The platform refused `what`, a copy of the host's own, a command of it or its encoder:
/// counted under [`COPY_REFUSED`], and the process's first logged (the module doc, "Refused
/// copies").
fn copy_refused(what: std::fmt::Arguments<'_>) {
    reims_vgpu_vulkan::answer::count_kind(COPY_REFUSED);
    // Once per boot; later ones at debug, counted (`core::logging`).
    log::warn!(
        target: "reims_vgpu::graphics", kind:% = COPY_REFUSED;
        "{what}: the platform refused it, and what it was to move is left as not copied, for the \
         guest's next use, download or release to copy again ({COPY_REFUSED})"
    );
}

/// The raise a download or a release answers whose copy into the pages the platform refused a
/// command of ([`CopyAnswers::landed`]).
fn copy_refused_raise() -> Raise {
    Raise::foreign("rgfx.platform.refused").with_detail(format!("refused: {COPY_REFUSED}"))
}

/// Folds `encoded`, the platform's answer to a command of a copy of the host's own, into
/// `whole`, the copy's: refused once any is (the module doc, "Refused copies").
pub(crate) fn fold(whole: &mut Encoded, encoded: Encoded) {
    if !encoded.recorded() {
        *whole = Encoded::REFUSED;
    }
}

/// The degradation code of a writers' fence update at a guest encoder's end that the platform
/// refused (`super::cmdbuf`'s `ENCODER_END`): the host's copies of the encoder's writes after it
/// (rule 1's, and those between a cache and its wide home) could not wait for them, so its
/// command buffer fails (the module doc, "Refused copies"; docs/conventions.md). Counted at each
/// refusal.
pub(crate) const FENCE_REFUSED: &str = "surface-fence-refused";

/// How a guest's command buffer fails for what the host did for it, by the platform's refusal's
/// kind: not; with Metal's `MTLCommandBufferErrorInternal` where it refused a command the host
/// added for itself, a copy of the caches' or a writers' fence update (the module doc, "Refused
/// copies"); with `MTLCommandBufferErrorOutOfMemory` where it refused a cache's buffer its memory
/// ("Deferred memory"), which an app may answer by letting go of its own caches. Where both, the
/// memory's: the greater.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Failure {
    #[default]
    None,
    Internal,
    OutOfMemory,
}

impl Failure {
    /// Fails `cb` so, before its commit; nothing for [`Failure::None`].
    pub(crate) fn fail<P: Platform>(self, cb: &P::CommandBuffer) {
        match self {
            Failure::None => {}
            Failure::Internal => cb.fail_internal(),
            Failure::OutOfMemory => cb.fail_out_of_memory(),
        }
    }
}

/// The name of the shapes' age rule's timer's thread ([`AgeTimer`]).
const SHAPE_AGE_THREAD: &str = "reims-vgpu.graphics-shape-age";

/// How much later than its shape's age a deadline the timer sets as a shape comes to wait is
/// ([`AgeTimer::idle`]): the shapes' clock, which the age is of, steps a tick past the platform's
/// at each use where the platform's has not moved ([`tick`]).
pub(super) const AGE_SLACK: u64 = 1_000_000;

/// The age rule's timer, in the per-shape form (`shapes`' module doc, "The bound"): a thread of
/// its own runs the rule's pass once the least recently used shape that waits for the rule, an
/// unreferenced one that is not dirty, has aged ([`SurfaceCaches::age_on_timer`]), so a guest
/// that uses no surface still gives back the shapes no texture references. While no shape waits
/// it waits with no deadline; the first shape to come to wait tells it ([`shapes::Idle`]), and
/// its deadline is a period on ([`Self::idle`]), no earlier than that shape's age; each pass
/// sets the next, the age of the oldest shape left waiting. So it wakes once at each such age,
/// and never while no shape waits. A shape that comes to wait while a deadline is set leaves it,
/// as that shape ages no earlier than the shapes already waiting unless it went unused while a
/// texture referenced it: it then goes at the next pass, a period late at most. Times are the
/// platform's monotonic clock's, in nanoseconds.
struct AgeTimer {
    state: Mutex<AgeState>,
    /// `state`'s deadline is set: a shape that comes to wait leaves it ([`Self::idle`]).
    armed: AtomicBool,
    moved: Condvar,
    /// The platform's clock, for a deadline set as a shape comes to wait.
    now: Now,
    /// The passes the timer ran ([`SurfaceCaches::age_on_timer`]).
    passes: AtomicU64,
}

/// [`AgeTimer`]'s state.
struct AgeState {
    /// When the next pass runs, where a shape waits for one.
    due: Option<u64>,
    /// The caches went ([`AgeStop`]): the timer's thread ends.
    stopped: bool,
}

/// Stops the age rule's timer as the caches go ([`Caches::start_age_timer`]): its thread ends
/// at its next look, which this wakes it for.
struct AgeStop(Arc<AgeTimer>);

impl Drop for AgeStop {
    fn drop(&mut self) {
        self.0.state.lock().stopped = true;
        self.0.moved.notify_all();
    }
}

impl AgeTimer {
    fn new(now: Now) -> AgeTimer {
        AgeTimer {
            state: Mutex::new(AgeState {
                due: None,
                stopped: false,
            }),
            armed: AtomicBool::new(false),
            moved: Condvar::new(),
            now,
            passes: AtomicU64::new(0),
        }
    }

    /// A shape came to wait for the age rule ([`shapes::Idle`]): where no deadline is set, one a
    /// period on, with [`AGE_SLACK`], by when that shape has aged if nothing used it, its thread
    /// told. Called with any lock held, the caches' among them: it takes the timer's alone.
    fn idle(&self) {
        if self.armed.load(Ordering::Acquire) {
            return;
        }
        let at = (self.now)().as_nanos();
        let mut state = self.state.lock();
        if state.due.is_some() || state.stopped {
            return;
        }
        state.due = Some(at.saturating_add(AGE_PERIOD).saturating_add(AGE_SLACK));
        self.armed.store(true, Ordering::Release);
        drop(state);
        self.moved.notify_all();
    }

    /// The timer's thread: waits for each deadline on `platform`'s clock and runs the rule's pass
    /// on `caches` then, while they live, its next deadline the one the pass gives; ends once
    /// they went ([`AgeStop`]).
    fn run<P: Platform>(&self, caches: &Weak<Caches<P>>, platform: &P) {
        use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, Deadline};
        let clock = platform.clock();
        let mut state = self.state.lock();
        loop {
            if state.stopped {
                return;
            }
            let Some(due) = state.due else {
                clock.wait(&self.moved, &mut state);
                continue;
            };
            if clock.now_mono().as_nanos() < due {
                let deadline = Deadline::Mono(MonoTime::from_nanos(due));
                let _ = clock.wait_until(&self.moved, &mut state, deadline);
                continue;
            }
            state.due = None;
            self.armed.store(false, Ordering::Release);
            let next = MutexGuard::unlocked(&mut state, || {
                crate::entry::run(|_| {
                    let caches = caches.upgrade()?;
                    self.passes.fetch_add(1, Ordering::Relaxed);
                    let next = caches.lock().age_on_timer();
                    drop(caches);
                    next
                })
            });
            if let Some(next) = next {
                let at = state.due.map_or(next, |due| due.min(next));
                state.due = Some(at);
                self.armed.store(true, Ordering::Release);
            }
        }
    }
}

/// The longest a release waits for its turn ([`ReleasePace`]), from its ask: past it, its copy is
/// made at once, beside any other. The kext waits for a release's answer with no deadline, at a
/// lock of its surface and at a new block over its pages, so a release's turn holds those up; the
/// copy itself then still waits for the GPU.
const RELEASE_TURN_MOST: std::time::Duration = std::time::Duration::from_secs(2);

/// The name of the releases' pace's thread ([`ReleasePace`]).
const RELEASE_PACE_THREAD: &str = "reims-vgpu.graphics-release-pace";

/// What a release carries out on the caches once its turn comes ([`Caches::release`]): with its
/// turn, where it took one.
type PacedOp<P> = Box<dyn FnOnce(&mut SurfaceCaches<P>, Option<Turn<P>>) + Send>;

/// The turns of the releases' copies of their caches into their pages (the module doc,
/// "Releases' pace"). A release whose cache may need copying ([`SurfaceCaches::release_may_copy`])
/// takes a turn: at once where no release waits, no other's turn is out, and the last release's
/// copy landed at least as long ago as it held the GPU ([`turn_at`]); else it waits, in the order
/// asked, and a thread of the pace's own carries it out once its turn comes, or once it waited
/// [`RELEASE_TURN_MOST`]. A turn is out from its take until its release's copy is committed
/// ([`Turn::made`]), or the release made none. Times are the platform's monotonic clock's.
struct ReleasePace<P: Platform> {
    state: Mutex<PaceState<P>>,
    moved: Condvar,
}

/// [`ReleasePace`]'s state.
struct PaceState<P: Platform> {
    /// The releases waiting for their turns, in the order asked.
    waiting: VecDeque<Paced<P>>,
    /// The turns out.
    turns: u32,
    /// The last copy a release made into its pages.
    last: Option<LastCopy>,
    /// Whether the pace's thread is carrying out `waiting`.
    draining: bool,
}

/// The last copy a release made into its pages, and when it landed, once it has.
struct LastCopy {
    copy: Arc<Landing>,
    landed: Option<MonoTime>,
}

/// A release waiting for its turn.
struct Paced<P: Platform> {
    device: P::Device,
    block: u64,
    op: PacedOp<P>,
    asked: MonoTime,
    now: Now,
    /// The pieces its copy lacks, made before it is carried out ([`Reserve`]).
    reserve: Option<Reserve<P>>,
}

/// The pieces a release's staged copy would make for want of a spare ([`SurfaceCaches::lacking`]),
/// made on the pace's thread with no lock of the caches' held and reserved for the block
/// ([`SurfaceCaches::reserved`]) before the release is carried out, so neither ring 0 nor the
/// caches' lock waits for their makes.
struct Reserve<P: Platform> {
    spares: Arc<Spares<P>>,
    lens: Vec<u64>,
    /// Whether the copy is its cache's first staged copy ([`piece_made`]).
    first: bool,
    timed: Option<Now>,
}

impl<P: Platform> Reserve<P> {
    /// Makes the pieces on `device` and reserves them for the block at `block` in `caches`; none
    /// where the platform makes one not, or raises, as the copy then makes its own.
    fn make(self, caches: &Caches<P>, device: &P::Device, block: u64) {
        let made = self
            .spares
            .pieces(device, &self.lens, self.first, self.timed.as_ref());
        if let Ok(Some(pieces)) = made {
            let mut state = caches.lock();
            state.reserved.entry(block).or_default().extend(pieces);
        }
    }
}

/// When the next release may take its turn ([`turn_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnAt {
    Now,
    At(MonoTime),
    /// Once a turn out is given back, or the last copy lands.
    Later,
}

/// When the next release may take its turn, at `now`, with `turns` out and `last` the last
/// release's copy: at once where none is out and no copy was made; else once the copy landed
/// and as long again as its command buffer held the GPU passed (its GPU times, none where the
/// platform gave none), so that the releases' copies take at most half the GPU's time.
fn turn_at(turns: u32, last: Option<&LastCopy>, now: MonoTime) -> TurnAt {
    if turns > 0 {
        return TurnAt::Later;
    }
    let Some(last) = last else {
        return TurnAt::Now;
    };
    let Some(landed) = last.landed else {
        return TurnAt::Later;
    };
    let held = (last.copy.times.lock().gpu).map_or(0, |(start, end)| end.saturating_sub(start));
    let at = landed.saturating_add(std::time::Duration::from_nanos(held));
    if at <= now {
        TurnAt::Now
    } else {
        TurnAt::At(at)
    }
}

impl<P: Platform> ReleasePace<P> {
    fn new() -> Self {
        ReleasePace {
            state: Mutex::new(PaceState {
                waiting: VecDeque::new(),
                turns: 0,
                last: None,
                draining: false,
            }),
            moved: Condvar::new(),
        }
    }

    /// A turn taken at once, where one may be ([`turn_at`]) and no release waits for its own.
    fn turn_now(self: &Arc<Self>, now: &Now) -> Option<Turn<P>> {
        let mut state = self.state.lock();
        if !state.waiting.is_empty()
            || turn_at(state.turns, state.last.as_ref(), now()) != TurnAt::Now
        {
            return None;
        }
        state.turns += 1;
        Some(Turn {
            pace: Arc::clone(self),
            waited: None,
            now: Arc::clone(now),
        })
    }

    /// The release of the block at `block` waits for its turn, `op` carried out on `caches` once
    /// it comes ([`Caches::after_writers`]): on the pace's thread, started where none runs. Where
    /// the thread cannot be started, every release waiting is carried out here, as if its turn
    /// had come.
    fn wait_turn(
        caches: &Arc<Caches<P>>,
        device: &P::Device,
        block: u64,
        op: PacedOp<P>,
        now: Now,
        reserve: Option<Reserve<P>>,
    ) {
        let pace = &caches.pace;
        let mut state = pace.state.lock();
        state.waiting.push_back(Paced {
            device: device.clone_ref(),
            block,
            op,
            asked: now(),
            now,
            reserve,
        });
        if state.draining {
            return;
        }
        state.draining = true;
        drop(state);
        let spawned = {
            let caches = Arc::clone(caches);
            std::thread::Builder::new()
                .name(RELEASE_PACE_THREAD.into())
                .spawn(move || {
                    reims_vgpu_vulkan::pacing::name_this_thread();
                    ReleasePace::drain(&caches)
                })
        };
        let Err(error) = spawned else {
            return;
        };
        log::warn!(
            target: "reims_vgpu::graphics", kind:% = "release-pace";
            "the releases' pace has no thread ({error}): a release's copy waits for no other's"
        );
        let waiting = {
            let mut state = pace.state.lock();
            state.draining = false;
            state.turns += u32::try_from(state.waiting.len()).unwrap_or(u32::MAX);
            std::mem::take(&mut state.waiting)
        };
        for paced in waiting {
            let Paced {
                device,
                block,
                op,
                asked,
                now,
                reserve,
            } = paced;
            if let Some(reserve) = reserve {
                reserve.make(caches, &device, block);
            }
            let turn = Turn {
                pace: Arc::clone(pace),
                waited: Some(now().saturating_duration_since(asked)),
                now,
            };
            caches.after_writers(&device, block, Box::new(move |state| op(state, Some(turn))));
        }
    }

    /// The pace's thread: carries out each release waiting as its turn comes ([`turn_at`]), or
    /// once it waited [`RELEASE_TURN_MOST`], until none waits. It looks again at least every
    /// [`FILL_WAIT_SLICE`], as the clock it times by may not be the one its waits count.
    fn drain(caches: &Arc<Caches<P>>) {
        let pace = &caches.pace;
        loop {
            let paced = {
                let mut state = pace.state.lock();
                loop {
                    let Some(first) = state.waiting.front() else {
                        state.draining = false;
                        return;
                    };
                    let now = (first.now)();
                    let due = first.asked.saturating_add(RELEASE_TURN_MOST);
                    let until = match turn_at(state.turns, state.last.as_ref(), now) {
                        TurnAt::Now => break,
                        _ if now >= due => break,
                        TurnAt::At(at) => at.min(due),
                        TurnAt::Later => due,
                    };
                    let slice = until.saturating_duration_since(now).min(FILL_WAIT_SLICE);
                    let _ = pace.moved.wait_for(&mut state, slice);
                }
                state.turns += 1;
                state.waiting.pop_front()
            };
            let Some(Paced {
                device,
                block,
                op,
                asked,
                now,
                reserve,
            }) = paced
            else {
                continue;
            };
            let turn = Turn {
                pace: Arc::clone(pace),
                waited: Some(now().saturating_duration_since(asked)),
                now,
            };
            crate::entry::run(|_| {
                if let Some(reserve) = reserve {
                    reserve.make(caches, &device, block);
                }
                caches.after_writers(&device, block, Box::new(move |state| op(state, Some(turn))));
            });
        }
    }

    /// The release whose turn is out made `copy` into its pages: the next release's turn is
    /// timed from its landing, on `now`'s clock ([`turn_at`]), which wakes the pace's thread.
    fn copied(self: &Arc<Self>, copy: Arc<Landing>, now: Now) {
        let id = Arc::as_ptr(&copy) as usize;
        self.state.lock().last = Some(LastCopy {
            copy: Arc::clone(&copy),
            landed: None,
        });
        let pace = Arc::downgrade(self);
        // Timed from its landing whether it moved all it was to or landed short.
        copy.then(Box::new(move |_| {
            let Some(pace) = pace.upgrade() else {
                return;
            };
            let mut state = pace.state.lock();
            if let Some(last) =
                (state.last.as_mut()).filter(|last| Arc::as_ptr(&last.copy) as usize == id)
            {
                last.landed = Some(now());
            }
            drop(state);
            pace.moved.notify_all();
        }));
    }
}

/// A release's turn ([`ReleasePace`]), out until its release's copy is committed: given back as
/// it is dropped.
struct Turn<P: Platform> {
    pace: Arc<ReleasePace<P>>,
    /// How long its release waited for it; `None` where it was taken at once.
    waited: Option<std::time::Duration>,
    now: Now,
}

impl<P: Platform> Turn<P> {
    /// The release of the block at `block` was carried out on `caches`, making `copy` into its
    /// pages where it made one: counted where it waited for its turn, which is given back.
    fn made(self, caches: &mut SurfaceCaches<P>, block: u64, copy: Option<Arc<Landing>>) {
        if let Some(waited) = self.waited {
            let waited_us = u64::try_from(waited.as_micros()).unwrap_or(u64::MAX);
            caches.counts.paced += 1;
            caches.counts.paced_us += waited_us;
            caches.counts.paced_most_us = caches.counts.paced_most_us.max(waited_us);
            reims_vgpu_vulkan::core::trace::event("relpaced", &[block, waited_us]);
        }
        if let Some(copy) = copy {
            self.pace.copied(copy, Arc::clone(&self.now));
        }
    }
}

impl<P: Platform> Drop for Turn<P> {
    fn drop(&mut self) {
        let mut state = self.pace.state.lock();
        state.turns = state.turns.saturating_sub(1);
        drop(state);
        self.pace.moved.notify_all();
    }
}

/// The other end of a cache's copies: the surface's pages (the module doc).
enum CachePages<P: Platform> {
    /// A Shared buffer over the surface's view of its pages.
    View(P::Buffer),
    /// The pages' host addresses in the guest's RAM, in the surface's order, as runs, which the
    /// platform copies by; and what makes the view where it refuses.
    Runs {
        runs: Vec<Range<u64>>,
        unmade: Arc<Unmade<P>>,
    },
    /// Pages the host made no view of, or no buffer over, at their naming, a deferred block's or,
    /// in the per-shape form, a block's named cached ([`Caches::make_copied`]): copied through a
    /// Shared buffer of each copy's own (the module doc).
    Copied(Arc<CopiedPages>),
}

/// How a deferred block's pages are named for its cache ([`SurfaceCaches::attach`]): by a view
/// of them, or by their runs.
pub(crate) enum Named<P: Platform> {
    View(Arc<SurfaceView<P>>),
    Runs(Vec<Range<u64>>, Arc<Unmade<P>>),
}

impl<P: Platform> Named<P> {
    /// The pages named, `length` bytes of them, copied (the module doc, "Staged copies"); `None`
    /// where they hold fewer.
    fn copied(self, length: u64) -> Option<CopiedPages> {
        match self {
            Named::View(view) => CopiedPages::of_view(&view, length),
            Named::Runs(runs, unmade) => CopiedPages::of_runs(&runs, unmade, length),
        }
    }
}

/// The pages of a copied cache ([`CachePages::Copied`]): each run of them the guest's RAM
/// mapping holds contiguously, as its host address and its bytes, in the surface's order.
struct CopiedPages {
    runs: Vec<(HostPtr, u64)>,
    /// What holds the mapping the runs lie in, where they lie in a view's, or in the guest's RAM
    /// through what makes a view of them ([`Self::of_view`], [`Self::of_runs`]).
    _hold: Option<Arc<dyn Any + Send + Sync>>,
    /// Where the cache was made with its pages copied ([`Caches::make_copied`]), not deferred,
    /// the block's size its `SURFACE_PAGES` gave, which a `BUFFER_OVER_SURFACE_PAGES` is checked
    /// against, as the block has no view ([`SurfaceCaches::unviewed_buffer`]).
    block_size: Option<u64>,
}

impl CopiedPages {
    /// The pages of `runs` (host address, bytes), merged where one ends where the next starts,
    /// where they hold at least `length` bytes, of a block of `block_size` bytes where the cache
    /// is made with them ([`CopiedPages::block_size`]); `None` otherwise.
    fn new(runs: &[(HostPtr, u64)], length: u64, block_size: Option<u64>) -> Option<Self> {
        let mut merged: Vec<(HostPtr, u64)> = Vec::new();
        let mut total = 0u64;
        for &(at, bytes) in runs {
            total = total.checked_add(bytes)?;
            let follows = |&(start, len): &(HostPtr, u64)| {
                start.addr().to_u64().checked_add(len) == Some(at.addr().to_u64())
            };
            match merged.last_mut() {
                Some(last) if follows(last) => last.1 += bytes,
                _ => merged.push((at, bytes)),
            }
        }
        (total >= length && length != 0).then_some(CopiedPages {
            runs: merged,
            _hold: None,
            block_size,
        })
    }

    /// The pages `view` maps, `length` bytes of them, held by the view while the cache copies
    /// them (the module doc, "Staged copies"); `None` where it holds fewer.
    fn of_view<P: Platform>(view: &Arc<SurfaceView<P>>, length: u64) -> Option<Self> {
        let mut pages = CopiedPages::new(&[(view.base(), view.length())], length, None)?;
        pages._hold = Some(Arc::clone(view) as Arc<dyn Any + Send + Sync>);
        Some(pages)
    }

    /// The pages of `runs`, the host addresses in the guest's RAM of a block named by its runs,
    /// `length` bytes of them, held by `unmade`, which holds the guest RAM's mapping, while the
    /// cache copies them (the module doc, "Staged copies"); `None` where they hold fewer.
    fn of_runs<P: Platform>(
        runs: &[Range<u64>],
        unmade: Arc<Unmade<P>>,
        length: u64,
    ) -> Option<Self> {
        let runs: Vec<(HostPtr, u64)> = (runs.iter())
            .map(|r| {
                (
                    HostPtr::from_addr(r.start.to_usize()),
                    r.end.saturating_sub(r.start),
                )
            })
            .collect();
        let mut pages = CopiedPages::new(&runs, length, None)?;
        pages._hold = Some(unmade as Arc<dyn Any + Send + Sync>);
        Some(pages)
    }

    /// Copies the surface's bytes `spans` of the pages each to the bytes from its address, its
    /// first byte at the address, or the other way where `into`; `spans` ascending and apart, as
    /// [`texel_spans`] and [`placed`] make them, and the bytes of the pages beside them left as
    /// they are.
    ///
    /// # Safety
    /// Each address holds its span's bytes, which the caller may read and write and no GPU work
    /// uses now; each run is the host's mapping of guest RAM pages the kext holds wired while
    /// their block is named, which the guest's CPU may write meanwhile, as on a GPU of its own
    /// memory.
    unsafe fn copy(&self, spans: &[(Range<u64>, *mut u8)], into: bool) {
        let mut spans = spans.iter().peekable();
        let mut at = 0u64;
        for &(host, bytes) in &self.runs {
            let end = at.saturating_add(bytes);
            while let Some((span, buffer)) = spans.peek() {
                let (from, to) = (span.start.max(at), span.end.min(end));
                if from < to {
                    // SAFETY: the caller's; the run holds the bytes from `from - at` to
                    // `to - at`, and the span's address those from `from - span.start` to
                    // `to - span.start`.
                    unsafe {
                        let here = buffer.add((from - span.start).to_usize());
                        let page = host.as_ptr::<u8>().add((from - at).to_usize());
                        let n = (to - from).to_usize();
                        if into {
                            std::ptr::copy_nonoverlapping(here, page, n);
                        } else {
                            std::ptr::copy_nonoverlapping(page, here, n);
                        }
                    }
                }
                if span.end > end {
                    // The span goes on past the run, into the next one's bytes.
                    break;
                }
                spans.next();
            }
            if spans.peek().is_none() {
                break;
            }
            at = end;
        }
    }
}

/// The buffer over the view `unmade` makes on `device` now, which holds the view and the
/// runtime's import of its pages: the refusal where either is not made, which a view made where
/// the caches' copies are staged is, as it takes no import ([`Unmade::make`]).
fn imported<P: Platform>(
    unmade: &Unmade<P>,
    device: &P::Device,
) -> RaiseResult<Result<P::Buffer, PagesRefusal>> {
    Ok(unmade
        .make(device)?
        .and_then(|(_view, import)| import.ok_or(PagesRefusal::NoBuffer)))
}

/// `copied` as a cache's pages: staged (the module doc, "Staged copies").
fn staged_pages<P: Platform>(copied: CopiedPages) -> CachePages<P> {
    CachePages::Copied(Arc::new(copied))
}

/// A deferred block's carried pages ([`SurfaceCache::carried`]): each run of its surface's
/// resident pages as the surface's byte it starts at, its host address in the guest's RAM, which
/// the kext holds wired until the block's pages are named or its release is answered, and its
/// bytes, in the surface's order.
pub(crate) struct CarriedPages {
    runs: Vec<(u64, HostPtr, u64)>,
}

impl CarriedPages {
    /// The carried pages of a surface of `length` bytes, from `runs` (the surface's byte, host
    /// address, bytes), where each lies in the surface after the one before it and they hold
    /// some bytes; `None` otherwise.
    pub(crate) fn new(runs: Vec<(u64, HostPtr, u64)>, length: u64) -> Option<Self> {
        let mut end = 0u64;
        for &(at, _, bytes) in &runs {
            let run_end = at.checked_add(bytes)?;
            if at < end || bytes == 0 || run_end > length {
                return None;
            }
            end = run_end;
        }
        (!runs.is_empty()).then_some(CarriedPages { runs })
    }
}

/// The host's transfer queue, on which every copy runs, and the event its fills signal.
struct Transfer<P: Platform> {
    /// Unshared ([`new_command_queue_unshared`]): a present of a surface waits for its fill, and
    /// a frame drawn from a cache for the fill before it ([`FillWait`]).
    ///
    /// [`new_command_queue_unshared`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::new_command_queue_unshared
    queue: P::CommandQueue,
    /// The early copies behind writers that hold no video encoder
    /// ([`SurfaceCaches::early_copies`]), apart from the fills, so neither waits behind the
    /// other's writers; it signals the end event the caches keep under [`READ_BACK`]. `None`
    /// where the platform makes no queue: those writers take no early copy.
    read_back: Option<P::CommandQueue>,
    event: P::Event,
    /// The later rounds of the copies out that circulate their pieces ([`Rounds`]), unshared,
    /// so no other queue's work holds them back; `None` where the platform makes none: such
    /// copies take a piece for each piece's length.
    rounds: Option<P::CommandQueue>,
    /// The last value a copy signals.
    signalled: u64,
    /// How far its fills have finished.
    fills: Arc<Fills>,
}

impl<P: Platform> Transfer<P> {
    /// A transfer queue and its event, its fills telling `hook`; `None` where the platform makes
    /// either not.
    fn new(device: &P::Device, hook: &Arc<OnceLock<FillHook>>) -> RaiseResult<Option<Self>> {
        let Some(queue) = device.new_command_queue_unshared() else {
            return Ok(None);
        };
        let Some(event) = device.new_event(ON)? else {
            return Ok(None);
        };
        Ok(Some(Transfer {
            queue,
            read_back: device.new_command_queue(),
            event,
            rounds: device.new_command_queue_unshared(),
            signalled: 0,
            fills: Arc::new(Fills {
                done: AtomicU64::new(0),
                lock: Mutex::new(()),
                moved: Condvar::new(),
                hook: Arc::clone(hook),
            }),
        }))
    }
}

/// The longest a wait for a fill or a copy sleeps at once ([`Fills::wait`], [`Landing::wait`]):
/// the work's end wakes it at once, and after a slice the work did not end in the wait asks
/// whether to go on ([`Over`]).
const FILL_WAIT_SLICE: std::time::Duration = std::time::Duration::from_millis(10);

/// What ends a CPU wait for the host's own work on a cache before the work is done: asked, with
/// no lock of the wait's held, after each slice of [`FILL_WAIT_SLICE`] the work did not end in,
/// and true to end the wait. A video op's wait goes on until a reset of the device
/// (`super::video`), a timed wait until its slices are spent ([`after`]).
pub(crate) type Over<'a> = &'a mut dyn FnMut() -> bool;

/// An end ([`Over`]) for a wait of about `timeout`, counted in slices of [`FILL_WAIT_SLICE`] with
/// no clock read.
fn after(timeout: std::time::Duration) -> impl FnMut() -> bool {
    let mut left = (timeout.as_micros() / FILL_WAIT_SLICE.as_micros()).max(1);
    move || {
        left = left.saturating_sub(1);
        left == 0
    }
}

/// What is told as a fill finishes: the host's presents that wait for one ([`FillWait`]).
pub(crate) type FillHook = Arc<dyn Fn() + Send + Sync>;

/// How far the transfer queue's fills have finished: raised as the platform sees each fill done,
/// which wakes the threads waiting for one ([`Caches::wait_filled`]) and then tells the hook.
pub(crate) struct Fills {
    /// The highest transfer value whose fill has finished.
    done: AtomicU64,
    /// Held around a waiter's look at `done` and around the wake after it rises, so no wake is
    /// missed.
    lock: Mutex<()>,
    moved: Condvar,
    /// The host's presents, set once ([`Caches::on_fill_done`]).
    hook: Arc<OnceLock<FillHook>>,
}

impl Fills {
    /// Whether the fill that signals `value` has finished.
    fn reached(&self, value: u64) -> bool {
        self.done.load(Ordering::Acquire) >= value
    }

    /// The fill that signals `value` finished.
    fn finished(&self, value: u64) {
        self.done.fetch_max(value, Ordering::AcqRel);
        drop(self.lock.lock());
        self.moved.notify_all();
        if let Some(hook) = self.hook.get() {
            hook();
        }
    }

    /// Waits for the fill that signals `value`, in slices of [`FILL_WAIT_SLICE`] each woken at
    /// once by a fill's end, until `over` answers true after a slice it did not finish in
    /// ([`Over`]); whether it finished.
    fn wait(&self, value: u64, over: Over<'_>) -> bool {
        let mut guard = self.lock.lock();
        while !self.reached(value) {
            if self.moved.wait_for(&mut guard, FILL_WAIT_SLICE).timed_out()
                && !self.reached(value)
                && MutexGuard::unlocked(&mut guard, &mut *over)
            {
                return false;
            }
        }
        true
    }
}

/// A present's wait for its surface's fill ([`Caches::fill_now`]): the present is shown once the
/// fill has finished, as once its surface's writers have, waiting for nothing on the control
/// thread.
pub(crate) enum FillWait {
    /// A fill made, done once the transfer queue's fills reach `value`.
    At { fills: Arc<Fills>, value: u64 },
    /// A fill asked while command buffers it follows were begun and not finished, made in the
    /// finish of the last of them ([`SurfaceCaches::run_deferred`]).
    Deferred(Arc<DeferredFill>),
}

impl FillWait {
    /// Whether the fill has finished.
    pub(crate) fn done(&self) -> bool {
        match self {
            FillWait::At { fills, value } => fills.reached(*value),
            FillWait::Deferred(filled) => filled.done(),
        }
    }

    /// Waits for the fill on the calling thread, with no lock of the caches' held: for its make,
    /// as a begin waited for the command buffers it follows, then for its work
    /// ([`Fills::wait`]), each until `over` answers true ([`Over`]); whether it finished.
    fn wait(&self, over: Over<'_>) -> bool {
        match self {
            FillWait::At { fills, value } => fills.wait(*value, over),
            FillWait::Deferred(filled) => match filled.wait_made(over) {
                Some(Some((fills, value))) => fills.wait(value, over),
                Some(None) => true,
                None => false,
            },
        }
    }
}

/// What the caches hold now, for the host's summary of each ten seconds
/// (`crate::graphics::summary::kept`; [`SurfaceCaches::live`]), so a boot's reader can tell
/// which of the platform's buffers and textures no guest id names are the caches'. A diagnostic.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CachesLive {
    /// The caches, a block's each (`by_block`), and the bytes the caches' budget counts them
    /// holding, their buffers' whose memory is made and their shapes' (`cache_bytes`).
    pub(crate) caches: u64,
    pub(crate) cache_bytes: u64,
    /// Their buffers' bytes ([`SurfaceCache::bytes`]), made or not, and of those the bytes of the
    /// buffers whose memory is made (the module doc, "Deferred memory"); the caches made for the
    /// host's video.
    pub(crate) buffer_bytes: u64,
    pub(crate) buffer_made_bytes: u64,
    pub(crate) video: u64,
    /// Of the bytes of the buffers made deferred whose memory is made, those of the buffers the
    /// caches copied through exactly once since, none of the guest's commands naming them, by what
    /// made them ([`BufferMemory::once`]): a fill (of the buffer from its pages, or of its shapes
    /// from it), a download, or anything else (an early copy, a release, a copy out, a write's
    /// copy into another shape of its plane, a command or a texture of the guest's).
    pub(crate) once_fill_bytes: u64,
    pub(crate) once_download_bytes: u64,
    pub(crate) once_other_bytes: u64,
    /// Their other buffers: the Shared buffers over their pages' views, and their wide homes.
    pub(crate) view_buffers: u64,
    pub(crate) wide: u64,
    /// Their shapes' images, summed ([`shapes::ShapesLive`]).
    pub(crate) shapes: shapes::ShapesLive,
    /// The caches that hold shapes none of which a live guest texture references, and the bytes
    /// they hold, their buffers' and their shapes'.
    pub(crate) unreferenced: u64,
    pub(crate) unreferenced_bytes: u64,
    /// The caches holding unreferenced shapes past the bound ([`shapes::ShapesLive`]).
    pub(crate) past_bound: u64,
    /// The [`LARGEST`] caches holding the most bytes, one by one, the most first; a slot holding
    /// no bytes is empty.
    pub(crate) largest: [CacheLive; LARGEST],
}

/// How many of the caches holding the most [`CachesLive::largest`] names one by one.
pub(crate) const LARGEST: usize = 6;

/// One cache's counts, for the caches holding the most ([`CachesLive::largest`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CacheLive {
    /// The block whose cache it is, the bytes it holds in the budget, its buffer's bytes and those
    /// of them the budget counts (none where its memory is not made), and whether it was made for
    /// the host's video.
    pub(crate) block: u64,
    pub(crate) held: u64,
    pub(crate) buffer_bytes: u64,
    pub(crate) buffer_made_bytes: u64,
    pub(crate) video: bool,
    pub(crate) shapes: shapes::ShapesLive,
}

impl CachesLive {
    /// Keeps `one` among the caches holding the most ([`CachesLive::largest`]) where it holds more
    /// than the least of them.
    pub(crate) fn offer(&mut self, one: CacheLive) {
        let last = LARGEST - 1;
        if one.held > self.largest[last].held {
            self.largest[last] = one;
            self.largest.sort_by_key(|one| std::cmp::Reverse(one.held));
        }
    }
}

/// What the caches did, for the log ([`SurfaceCaches::counts`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CacheCounts {
    /// Caches made.
    pub(crate) made: u64,
    /// Of the fills, a cache's first, owed since its make ([`SurfaceCaches::fill_owed`]), and
    /// those as its block was named again over the same pages
    /// ([`SurfaceCaches::fill_named_again`]).
    pub(crate) made_fills: u64,
    /// First fills a decode took as met, its picture landing over the cache's zeros
    /// ([`SurfaceCaches::before_one`]).
    pub(crate) decode_firsts: u64,
    /// Fills, and the bytes they moved.
    pub(crate) fills: u64,
    pub(crate) filled_bytes: u64,
    /// Of the fills, those straight into the shapes' images, with no copy into the buffer (the
    /// module doc, "Straight fills"); and the fills of a buffer that lacked the pages after one,
    /// before a copy through it ([`refill`]), and their bytes; and the fills of such a buffer
    /// asked for a texture made over it ([`SurfaceCaches::take_pages`]) or for a command
    /// buffer's video ops ([`Reach::named`]).
    pub(crate) straight: u64,
    pub(crate) buffer_refills: u64,
    pub(crate) buffer_refilled_bytes: u64,
    pub(crate) buffer_refills_named: u64,
    /// Commands that named a cache's buffer that lacked the pages with no begin having readied
    /// it, dropped, their command buffers failed ([`shapes::LACKING_NAMED`]).
    pub(crate) lacking_named: u64,
    /// Downloads, and the bytes they moved.
    pub(crate) downloads: u64,
    pub(crate) downloaded_bytes: u64,
    /// Staged copies out the cache's record narrowed ([`SurfaceCache::changed`]), those of them
    /// that moved nothing, and the texels' bytes they left as the pages hold them.
    pub(crate) narrowed: u64,
    pub(crate) narrowed_none: u64,
    pub(crate) unwritten_bytes: u64,
    /// Downloads answered at once: of a cache nothing wrote since its last copy, or one whose
    /// pages a device of the host wrote since.
    pub(crate) clean: u64,
    /// Fills a device of the host's write over the pages asked, and downloads and releases of a
    /// written cache it kept from copying.
    pub(crate) host_writes: u64,
    /// Fills a use's [`RGFX_SURFACE_USE_REFILL`] asked at the generation the cache holds, the CPU
    /// having written the pages after the lock that moved it; and refills not made, as a command
    /// buffer that may write the cache was committed since its last copy into the pages
    /// ([`SurfaceCaches::refill`]).
    pub(crate) refills: u64,
    pub(crate) refills_kept: u64,
    /// Releases of a written cache whose surface had no client left
    /// (`RGFX_BLOCK_RELEASE_NO_CLIENT`), copied into the pages all the same.
    pub(crate) unread: u64,
    /// Releases whose surface nothing but the kext held (`RGFX_BLOCK_RELEASE_UNHELD`), every one,
    /// as the kext counts them; of them, those of a written cache, dropped uncopied (its pages
    /// named or not), and their bytes; and those the header said a process took the surface
    /// again, copied.
    pub(crate) unheld_released: u64,
    pub(crate) unheld: u64,
    pub(crate) unheld_bytes: u64,
    pub(crate) retaken: u64,
    /// Downloads and releases of a written cache not copied, as the CPU's generation of the
    /// surface moved past the cache's ([`SurfaceCaches::behind_the_cpu`]).
    pub(crate) behind: u64,
    /// Caches made over their pages' runs, with no view.
    pub(crate) by_runs: u64,
    /// Copies by runs the platform refused, each of which made its cache's view.
    pub(crate) runs_refused: u64,
    /// Deferred blocks' caches made, and refused (past the budget, or not made); of those asked
    /// with their surface's layout, those refused as their textures might lie in place over the
    /// pages they come to have; deferred blocks whose pages were named; and those released with
    /// their pages never named.
    pub(crate) deferred: u64,
    pub(crate) deferred_refused: u64,
    pub(crate) deferred_in_place: u64,
    pub(crate) attached: u64,
    /// Of them, pages the host made no view of, or no buffer over, copied instead.
    pub(crate) attached_copied: u64,
    /// Deferred blocks' caches made carrying pages ([`SurfaceCache::carried`]).
    pub(crate) carried: u64,
    pub(crate) unattached: u64,
    /// Early copies of caches into their pages, behind a writer of a surface that reads back
    /// ([`SurfaceCaches::early_copies`]), and the bytes they moved.
    pub(crate) early: u64,
    pub(crate) early_bytes: u64,
    /// Of them, copies behind a writer that held no video encoder, on the host's read-back queue.
    pub(crate) early_aside: u64,
    /// Downloads that an early copy answered, and early copies that no download followed before
    /// the next write, each of which ended its block's reading back.
    pub(crate) early_read: u64,
    pub(crate) early_unread: u64,
    /// Fills asked while command buffers they follow were begun and not finished, each made in
    /// the finish of the last of them and waited for on the GPU by the uses counted after it
    /// ([`SurfaceCaches::defer_fill`]).
    pub(crate) fills_deferred: u64,
    /// Waits on the CPU, of a command buffer's begin or a decode of the host's, for other command
    /// buffers' uses of a cache: each where the platform made no event to wait on the GPU with
    /// ([`Caches::before_answering`]), or a decode's for a deferred fill ([`Caches::wait_filled`]).
    pub(crate) cpu_waits: u64,
    /// Fills that waited on the GPU, among the command buffers that used their cache, for one
    /// that waits on the GPU for the buffer whose begin asked the fill, or for a later buffer of
    /// its queue, not yet finished ([`SurfaceCaches::held`]): a fill behind a command buffer the
    /// guest ordered after the one that asked it. Where that buffer's video ops wait on the CPU
    /// for the fill ([`Caches::wait_filled`]), neither ever finishes.
    pub(crate) behind_later: u64,
    /// The host's video's CPU waits for the ends of the command buffers committed before it that
    /// used its cache with no video op ([`Caches::wait_users_ended`]): those that found an end
    /// not yet reached, the longest in microseconds, and the marks of other queues than the
    /// waiting buffer's found not reached then (uses in flight that the guest's order of the
    /// queues named to the host, which waits for them on the CPU first, or did not name).
    pub(crate) user_waits: u64,
    pub(crate) user_wait_longest_us: u64,
    pub(crate) user_waits_other_queues: u64,
    /// Command buffers that use a cache and ask for their `CB_SUBMITTED`, looked at on a
    /// doorbell's thread with the caches' lock free ([`Caches::waits_for_nothing`]): those that
    /// wait for no copy of their caches, which the doorbell may answer, and those that wait for
    /// one, left to their queue's thread.
    pub(crate) doorbell_free: u64,
    pub(crate) doorbell_waits: u64,
    /// Caches made exportable for the host's video ([`CacheMaker::make`]), and those the
    /// platform made none for, made as any other buffer.
    pub(crate) exportable: u64,
    pub(crate) unexportable: u64,
    /// Caches made with their memory exported as a dma-buf, for the host's video to decode into
    /// ([`CacheMaker::make`]), and those the platform made none for, made as before.
    pub(crate) dma_buf: u64,
    pub(crate) no_dma_buf: u64,
    /// Caches made with their surface's first plane's byte placed for textures in place
    /// ([`CacheMaker::make`], [`aligned_byte`]).
    pub(crate) aligned: u64,
    /// Caches made laid out at the GPU's pitch ([`Repitched`]).
    pub(crate) repitched: u64,
    /// Decodes into a cache's buffer whose coded rows below a plane's own its copies then moved
    /// that they did not before ([`Caches::decoded_rows`]).
    pub(crate) coded_rows: u64,
    /// Synchronizes of a texture over a surface whose cache's write was copied into its pages in
    /// the guest's blit encoder ([`Caches::synchronize`]).
    pub(crate) synchronized: u64,
    /// Wide homes made (the module doc, "Wider than the plane"): over the pages' view, and
    /// stand-ins; and the copies of texels between a cache and its wide home, at a command
    /// buffer's begin or an encoder's end.
    pub(crate) wide_homes: u64,
    pub(crate) wide_stand_ins: u64,
    pub(crate) wide_copies: u64,
    /// The GPU's time in the fills' command buffers, and in the copies' into the pages, in
    /// nanoseconds, where the platform gave it ([`CopyGpu`]).
    pub(crate) fill_gpu_ns: u64,
    pub(crate) out_gpu_ns: u64,
    /// Blocks given no cache past the caches' budget, which lie in place in their pages, and
    /// their surfaces' bytes (the module doc, "Within a budget"); the most bytes every cache held
    /// at once.
    pub(crate) past_budget: u64,
    pub(crate) past_budget_bytes: u64,
    pub(crate) held_most: u64,
    /// The bytes held when they were the most held ([`SurfaceCaches::hold_bytes`]): in caches of
    /// surfaces a live guest texture's shape references, in those of surfaces none does, and in
    /// caches for the host's video ([`SurfaceCache::life`]), whose decoders' pictures bound them.
    pub(crate) held_referenced: u64,
    pub(crate) held_kept: u64,
    pub(crate) held_video: u64,
    /// The most bytes the per-shape form's bound held at once over the caches not for the
    /// host's video: each referenced shape, and the [`shapes::UNREFERENCED_KEPT`] unreferenced
    /// ones of each cache used last, by their texels ([`shapes::ShapeKey::bytes`]); the shadow
    /// shapes' in the default form ([`SurfaceCaches::shadow_shape`]), the images' in the
    /// per-shape form.
    pub(crate) shape_bound_most: u64,
    /// Releases whose copy into the pages waited for its turn behind another release's
    /// ([`ReleasePace`]), the microseconds they waited in all, and the most one waited.
    pub(crate) paced: u64,
    pub(crate) paced_us: u64,
    pub(crate) paced_most_us: u64,
    /// What the per-shape form's shapes did ([`shapes`]).
    pub(crate) shapes: ShapeCounts,
}

/// One cache's pages, host addresses in the guest's RAM, and how many times a device of the host
/// wrote over them ([`device_writes`]): a fill reads the writes counted when it is made
/// ([`SurfaceCache::host_read`]).
struct Pages {
    runs: Vec<Range<u64>>,
    writes: u64,
}

/// Each cache's [`Pages`], by block. Its lock is a leaf.
#[derive(Default)]
struct Watched(Mutex<HashMap<u64, Pages>>);

impl Watched {
    /// The writes of the host's devices over the block's pages so far.
    fn writes(&self, block: u64) -> u64 {
        self.0.lock().get(&block).map_or(0, |p| p.writes)
    }

    /// [`Self::writes`], with the lock tried: `None` where it is busy.
    fn try_writes(&self, block: u64) -> Option<u64> {
        Some(self.0.try_lock()?.get(&block).map_or(0, |p| p.writes))
    }
}

impl Watcher for Watched {
    fn wrote(&self, runs: &[Range<u64>]) {
        for pages in self.0.lock().values_mut() {
            if device_writes::overlap(&pages.runs, runs) {
                pages.writes += 1;
            }
        }
    }
}

/// The GPU's time in the caches' copies, summed as each copy's command buffer completes
/// ([`CompletedInfo::gpu_times_ns`]): the fills', and the copies' into the pages (downloads,
/// releases and early copies). Diagnostics only ([`CacheCounts`]'s `fill_gpu_ns` and
/// `out_gpu_ns`).
#[derive(Debug, Default)]
struct CopyGpu {
    fills: AtomicU64,
    out: AtomicU64,
}

impl CopyGpu {
    /// Adds a command buffer's GPU times, where the platform gave them, to `to`.
    fn add(to: &AtomicU64, gpu: Option<(u64, u64)>) {
        if let Some((start, end)) = gpu {
            to.fetch_add(end.saturating_sub(start), Ordering::Relaxed);
        }
    }
}

/// The device caches of the blocks the kext marked cached, by block offset.
pub(crate) struct SurfaceCaches<P: Platform> {
    /// Whether the transfer queue and the end events are made with the command queues
    /// ([`Caches::queue_made`]): on a host whose GPU has memory of its own, where the kext caches
    /// every surface it may; not on one whose GPU shares the CPU's memory, where a surface takes a
    /// cache only where its textures cannot lie in place over its pages, and the first copy
    /// makes them ([`Self::make_transfer`], [`Self::after`]), so a guest none of whose surfaces
    /// takes one costs no queue.
    early: bool,
    by_block: HashMap<u64, SurfaceCache<P>>,
    transfer: Option<Transfer<P>>,
    /// The transfer queue's command buffers encoded whole under the caches' lock and not yet
    /// committed, in the order encoded: committed once the lock is let go of ([`Commits`]).
    owed_commits: Vec<P::CommandBuffer>,
    /// Each command queue's end event, by the queue's id, and the last value signalled: made with
    /// the queue ([`Caches::queue_made`]), or at its first buffer that uses a cache where it was
    /// not; let go of once the queue is gone and no cache names it any more
    /// ([`Self::queue_ended`]). A shared event, which the CPU reads and waits on too: the host's
    /// video waits there for the buffers that used its cache ([`Caches::wait_users_ended`]).
    ends: HashMap<u64, (P::SharedEvent, u64)>,
    /// The queues gone whose end event a cache still names, for a later copy of it to wait for:
    /// each let go of once none does ([`Self::sweep_gone`]).
    gone: HashSet<u64>,
    /// The caches' pages, watched for the host's devices' writes while this lives.
    watched: Arc<Watched>,
    counts: CacheCounts,
    /// By block: the command buffers begun and not finished that use its cache ([`Caches`]).
    pending: HashMap<u64, Users>,
    /// By block: the copies of its cache asked while command buffers they follow were begun and
    /// not finished, in the order they were asked, each made in the finish of the last of them
    /// ([`Self::run_deferred`]): a fill follows every use counted before it was asked, and a copy
    /// out (a download, a release) every one of them that may write the cache.
    deferred: HashMap<u64, VecDeque<Deferred<P>>>,
    /// The number the next use of a cache is counted under.
    next_user: u64,
    /// The command buffers committed and finished that wait on the GPU for a deferred copy not
    /// yet made, each still counted among its blocks' users, and among those that may write
    /// them, until the last of those copies is ([`Self::leave`]): a copy behind one, made first
    /// on the transfer queue, would wait there for its end, and so for a copy committed behind
    /// it on that queue, which would never run.
    parked: Vec<Parked>,
    /// The deferred copy being made ([`Self::make_deferred`]): its event and number, for the
    /// command buffer its copy commits, if any, to signal ([`Self::fill`], [`Self::write_back`]).
    signal_with: Option<(P::SharedEvent, u64)>,
    /// A deferred fill made nothing, and the presents waiting for one are to be told
    /// ([`Self::take_tell`]).
    tell: bool,
    /// What a fill tells as it finishes, the [`Caches`]' own.
    on_fill_done: Arc<OnceLock<FillHook>>,
    /// The bytes deferred blocks' caches may hold at once (the device's `DEFERRED_BUDGET`), and the
    /// bytes they hold.
    deferred_budget: u64,
    deferred_bytes: u64,
    /// The bytes every cache may hold at once, deferred or not, which the device sets at its make
    /// ([`Self::set_cache_budget`]; the module doc, "Within a budget"), `None` until it does; the
    /// bytes every cache holds, and the most they held at once.
    cache_budget: Option<u64>,
    cache_bytes: u64,
    cache_bytes_most: u64,
    /// The device offers `SURFACE_DEFERRED_ASK`: a deferred block asks with its surface's layout
    /// ([`Self::set_deferred_asks`]).
    deferred_asks: bool,
    /// Whether a deferral may carry its surface's resident pages, as the device offers
    /// `SURFACE_DEFERRED_CARRY` ([`Self::set_deferred_carries`]).
    deferred_carries: bool,
    /// The copies of caches into pages asked and not yet landed ([`Self::copies_into`]), those
    /// landed let go of as each is added.
    into_pages: Vec<IntoPages>,
    /// Whether caches of surfaces of two planes are made exportable, for the host's video to
    /// import ([`Caches::set_exportable`]).
    exportable: bool,
    /// The blocks whose caches owe their first fill ([`SurfaceCache::first_fill`]).
    owed: Owed,
    /// The blocks of the begins answered before the fills they make ([`Caches::before_answering`]),
    /// from the answer until those fills are made: no other begin counts a use of one meanwhile.
    answering: HashSet<u64>,
    /// The GPU's time in the caches' copies so far ([`CopyGpu`]).
    copy_gpu: Arc<CopyGpu>,
    /// Whether laid-out caches of two planes are made with their memory a dma-buf, for the host's
    /// video to decode into ([`Caches::set_dma_buf`]).
    dma_buf: bool,
    /// The draws that write the host's video's pictures into Direct3D 11 textures, where laid-out
    /// caches of two planes take their planes over such textures ([`Caches::set_drawn`]).
    #[cfg(windows)]
    drawn: Option<Arc<reims_vgpu_video::vaapi::PlaneDraw>>,
    /// The device's recoveries the caches were last looked at for ([`Self::after_recovery`]),
    /// told to begins outside the lock too ([`Unlocked::recoveries`]).
    recoveries: u64,
    /// What a begin reads of the caches without their lock ([`Unlocked`]).
    unlocked: Arc<Unlocked>,
    /// The fence each encoder that wrote a laid-out cache or its wide home updates as it ends,
    /// once one did, which every copy between a cache and its home waits for
    /// ([`Self::writes_fence`]).
    fence: Option<P::Fence>,
    /// The copy into its pages the last release made ([`Self::released`]), until the release's
    /// turn takes it ([`ReleasePace`]).
    release_copy: Option<Arc<Landing>>,
    /// The per-shape form ([`shapes`]; [`Caches::set_shapes`]): no cache is laid out at the
    /// GPU's pitch, and none is refused past the caches' budget, which trims unreferenced shapes.
    shaped: bool,
    /// The shapes' clock, a tick a use: what orders their last uses ([`ShapeTable::sweep`]); in
    /// the per-shape form at least the platform's clock in nanoseconds ([`Self::tick_shapes`]).
    shape_clock: u64,
    /// The platform's clock, which the shapes' clock follows in the per-shape form, for the age
    /// rule ([`shapes::UNREFERENCED_FOR`]; [`Caches::set_shapes`]).
    shape_now: Option<Now>,
    /// What each new cache's shapes tell as one comes to wait for the age rule: its timer's nudge
    /// ([`Caches::start_age_timer`]), where it runs.
    shape_idle: Option<shapes::Idle>,
    /// The shapes' clock at the last pass of the age rule ([`Self::age_shapes`]), and the images
    /// a pass at a use took out, let go of once the lock is let go of ([`Locked`]).
    aged_at: u64,
    aged: Vec<P::Texture>,
    /// Where every cache's copies are staged (the module doc, "Staged copies";
    /// [`Caches::set_staged`]), the platform's clock, which times the host's CPU's part of each.
    staged: Option<Now>,
    /// The staged copies' kept pieces (the module doc, "Staged copies").
    spares: Arc<Spares<P>>,
    /// Pieces taken or made for a block's next staged copy with the caches' lock let go of, by
    /// block (the module doc, "Staged copies"): the copy takes them before an idle kept piece,
    /// and gives back what it leaves ([`Spares::pieces_from`]).
    reserved: HashMap<u64, Vec<Piece<P>>>,
    /// The pieces a staged copy took from those reserved for its block and left
    /// ([`Spares::pieces_from`]), by block: the next copy of the block under the same hold of the
    /// lock takes them first, as named again its copy out and its fill; the rest are given back
    /// as the lock is let go of ([`Locked`]).
    left_over: HashMap<u64, Vec<Piece<P>>>,
    /// The scratch pieces given back under the lock ([`Self::give_back`]), let go of once it is
    /// let go of ([`Locked`]).
    let_go: Vec<P::Buffer>,
    /// The threads that move a staged download's bytes into its pages and land it
    /// ([`INTO_PAGES_THREADS`]), a block's in the order their command buffers completed.
    lands_out: Arc<Worker>,
    /// How a fill since it was last taken failed its command buffer: the platform refused a
    /// cache's buffer its memory ([`Self::fill`], [`Self::fill_shapes`]), or a command of the
    /// fill or of a copy into a wide home ([`Self::home_in`], the module doc, "Refused copies").
    /// A begin's fails its command buffer so ([`Begin::failure`]).
    failed: Failure,
    /// The command buffers finished that used a cache and wait on the GPU for a buffer of another
    /// queue that had not finished then, each as the cache's users name it: by its queue and the
    /// value of its end event. Those finished since are let go of as another is kept
    /// ([`Self::after`]).
    held: Vec<HeldUser>,
    /// The command buffer whose begin asks the fill being made or asked now
    /// ([`Caches::before_answering`]), taken by that fill ([`Self::fill`], [`Self::fill_shapes`],
    /// [`Self::defer_fill`], [`Self::defer_shapes_fill`]); `None` for any other fill.
    asker: Option<Asker>,
}

/// A command buffer whose begin asks a cache's fill ([`Caches::before_answering`]): its queue,
/// the queue's marks in the surface order, and its seqno ([`CacheCounts::behind_later`]).
#[derive(Clone)]
pub(crate) struct Asker {
    pub(crate) queue: u64,
    pub(crate) marks: Arc<Marks>,
    pub(crate) seqno: u64,
}

/// A command buffer that used a cache and, when it was finished, waited on the GPU for a buffer
/// of another queue not yet finished ([`SurfaceCaches::held`]).
struct HeldUser {
    /// Its queue, and the value of the queue's end event it signals.
    queue: u64,
    end: u64,
    /// The queue it waits for, with its marks, and the seqno.
    on: u64,
    marks: Arc<Marks>,
    seqno: u64,
}

impl HeldUser {
    /// Whether it waits, still, for `by`'s buffer or a later one of its queue.
    fn behind(&self, by: &Asker) -> bool {
        Arc::ptr_eq(&self.marks, &by.marks)
            && self.seqno >= by.seqno
            && !self.marks.finished(self.seqno)
    }
}

/// What a cache's fill waited for on the GPU ([`SurfaceCaches::fill`],
/// [`SurfaceCaches::fill_shapes`]): for the log of a wait for it ([`Caches::waits_named`]).
#[derive(Default)]
struct FillWaited {
    /// The command buffer whose begin asked it, where one did: its queue and seqno.
    by: Option<(u64, u64)>,
    /// The cache's users then, each queue with the value of its end event, by queue.
    users: Vec<(u64, u64)>,
    /// It waited for the cache's copy into its pages still landing.
    out: bool,
}

/// The name of the threads, `<name>-<i>`, that carry out a staged copy out of a cache once its
/// command buffer has completed (the module doc, "Staged copies"): the host's CPU's copy of the
/// staging buffer into the pages, then the copy's landing and the answers waiting for it, which
/// raise the guest's interrupt there. A block's are its key ([`Worker`]).
pub(crate) const INTO_PAGES_THREADS: &str = "reims-vgpu.graphics-into-pages";

/// Fills `length` bytes of `cache` with zeros on `transfer`'s queue, its command buffer owed to
/// `owed_commits` ([`SurfaceCaches::zero`]): the transfer event's value at which it is done,
/// `None` where the platform made no command buffer or encoder for it, or refused a command of it
/// (the module doc, "Refused copies").
fn zero_on<P: Platform>(
    transfer: &mut Transfer<P>,
    owed_commits: &mut Vec<P::CommandBuffer>,
    cache: &P::Buffer,
    length: u64,
) -> RaiseResult<Option<u64>> {
    let Some(cb) = transfer.queue.command_buffer(ON)? else {
        return Ok(None);
    };
    let Some(blit) = cb.blit_encoder(ON)? else {
        return Ok(None);
    };
    let range = NsRange::new(0, length);
    let filled = blit.encode(
        ON,
        BlitCmd::FillBuffer {
            buffer: cache,
            range,
            value: 0,
        },
    )?;
    let ended = blit.encode(ON, BlitCmd::EndEncoding)?;
    // Refused, the fill is not made, its command buffer not committed (the module doc, "Refused
    // copies").
    if !filled.recorded() || !ended.recorded() {
        copy_refused(format_args!("a device cache's fill with zeros"));
        return Ok(None);
    }
    transfer.signalled += 1;
    let value = transfer.signalled;
    cb.encode_signal(Some(EventRef::Event(&transfer.event)), value)?;
    let fills = Arc::clone(&transfer.fills);
    // Told as the platform sees the fill done, with no handler thread woken between.
    cb.add_completion_seen_handler(ON, Box::new(move |_: CompletedInfo| fills.finished(value)))?;
    owed_commits.push(cb);
    Ok(Some(value))
}

/// What a command that names a cache's buffer itself finds of its memory
/// ([`Caches::memory_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryOf {
    /// It holds its memory, made now or before.
    Made,
    /// The platform refused it its memory: the command is dropped, and its command buffer fails
    /// with Metal's `MTLCommandBufferErrorOutOfMemory` (the module doc, "Deferred memory").
    Refused,
    /// It lacks the pages its shapes took, its memory unmade, with no begin having readied it:
    /// the command is dropped, and its command buffer fails with Metal's
    /// `MTLCommandBufferErrorInternal`, where it read the zeros of the memory's make before
    /// (the module doc, "Straight fills").
    Lacks,
}

/// Makes the memory of `buffer`, a cache's, for `made_for`, where it was made deferred and its
/// memory is not made yet (the module doc, "Deferred memory"): whether it holds its memory, `false`
/// where the platform refused it.
fn memory_of<P: Platform>(buffer: &P::Buffer, made_for: MemoryFor) -> bool {
    buffer.memory_made() || buffer.make_memory(made_for)
}

/// The command buffers begun and not finished that use one block's cache, by the number each was
/// counted under, oldest first.
#[derive(Default)]
struct Users {
    all: BTreeSet<u64>,
    /// Those that may write it.
    writers: BTreeSet<u64>,
}

/// A queue's latest marks in a cache's [`SurfaceCache::ended`] (for the tests): the values of the
/// queue's end event at which its latest committed command buffer that used the cache and held
/// no video op ends, and its latest such writer; 0 for none.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct EndMarks {
    pub(crate) any: u64,
    pub(crate) writes: u64,
}

/// A queue's marks in a cache's [`SurfaceCache::ended`]: one for each of its committed command
/// buffers that used the cache and held no video op whose end its end event had not reached when
/// last looked at, in their commit order, which is the order of their end values.
#[derive(Debug, Clone, Default)]
struct QueueEnds(Vec<EndMark>);

/// A committed command buffer's mark in [`QueueEnds`].
#[derive(Debug, Clone, Copy)]
struct EndMark {
    /// The number its use of the cache was counted under ([`Count`]).
    number: u64,
    /// The value of its queue's end event at which it has ended.
    value: u64,
    /// It may write the cache.
    writes: bool,
}

impl QueueEnds {
    /// Lets go of the marks the queue's end event reached at `reached`: whether any is left.
    fn reached(&mut self, reached: u64) -> bool {
        self.0.retain(|m| m.value > reached);
        !self.0.is_empty()
    }

    /// The value a wait of a use counted under `below` looks for: the latest mark of a use
    /// counted before it, or where `writers` of such a writer; 0 for none. A buffer counted from
    /// `below` on was begun after the waiting buffer, and may wait on the GPU for what follows
    /// it ([`Caches::wait_users_ended`]).
    fn of(&self, writers: bool, below: u64) -> u64 {
        (self.0.iter().rev())
            .find(|m| m.number < below && (m.writes || !writers))
            .map_or(0, |m| m.value)
    }

    /// The latest end value it marks; 0 for none.
    fn last(&self) -> u64 {
        self.0.last().map_or(0, |m| m.value)
    }

    /// Its latest marks (for the tests).
    #[cfg(test)]
    fn latest(&self) -> EndMarks {
        let writes = (self.0.iter().rev()).find(|m| m.writes);
        EndMarks {
            any: self.last(),
            writes: writes.map_or(0, |m| m.value),
        }
    }
}

/// A command buffer's count among a block's users ([`SurfaceCaches::hold`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Count {
    block: u64,
    /// The number it was counted under: the uses of every cache are numbered in the order they
    /// are counted.
    number: u64,
    /// It may write the cache.
    writes: bool,
}

/// A command buffer finished while a deferred copy it follows is not yet made
/// ([`SurfaceCaches::parked`]).
struct Parked {
    /// Its counts among the blocks' users.
    counts: Vec<Count>,
    /// The deferred copies it follows, each by block and number ([`SurfaceCache::asked`]).
    follows: Vec<(u64, u64)>,
}

/// A copy out of a block's cache, made on the caches ([`Caches::after_writers`]).
type CopyOut<P> = Box<dyn FnOnce(&mut SurfaceCaches<P>) + Send>;

/// A copy of a block's cache asked while command buffers it follows were begun and not finished
/// ([`SurfaceCaches::deferred`]), made in the finish of the last of them.
struct Deferred<P: Platform> {
    /// It follows every use counted below this number; where `writers`, only those that may
    /// write the cache.
    upto: u64,
    writers: bool,
    copy: Asked<P>,
    /// Its number among the cache's deferred copies ([`SurfaceCache::asked`]), which it signals
    /// the cache's event to once made, where `event` holds it.
    number: u64,
    event: Option<P::SharedEvent>,
    /// The device it is made on.
    device: P::Device,
    /// What the uses counted from `upto` on did to the cache while it waits, the cache's own once
    /// it is made.
    since: Since,
}

/// What a deferred copy does.
enum Asked<P: Platform> {
    /// A fill, as of CPU generation `generation`, which the uses counted after it read, and of
    /// the host's devices' writes over the pages counted when it was asked (`host`); `filled` is
    /// told what it made ([`DeferredFill`]).
    Fill {
        generation: u64,
        host: u64,
        filled: Arc<DeferredFill>,
        /// Of the shapes alone ([`SurfaceCaches::fill_shapes`]): the generation and the host's
        /// writes are those the cache holds when it is asked.
        shapes: bool,
        /// The command buffer whose begin asked it ([`SurfaceCaches::asker`]).
        by: Option<Asker>,
    },
    /// A copy out of the cache.
    Out(CopyOut<P>),
}

/// The uses of a cache counted after a deferred copy was asked, while it waits: the queues whose
/// command buffers used it, each with the end value of the latest; whether one that may write it
/// was committed; how many such were counted (the cache's [`ReadBack::writes`]); and the shapes
/// they wrote.
#[derive(Default)]
struct Since {
    users: HashMap<u64, u64>,
    written: bool,
    writes: u32,
    /// The shapes their walks saw written ([`SurfaceCaches::shapes_written`]), marked dirty once
    /// the copy is made.
    dirty: Vec<u64>,
    /// The storage shapes their unseen writes were taken as ([`SurfaceCaches::unseen_writes`]),
    /// each taken so once the copy is made ([`shapes::ShapeTable::take_unseen`]).
    unseen: Vec<u64>,
    /// A video command buffer among them wrote the buffer: every shape owes a fill from it once
    /// the copy is made ([`SurfaceCaches::unseen_writes`]).
    owed: bool,
    /// Its decodes landed in the cache's surface, not the buffer: the plane shapes hold the
    /// picture, and the others owe the fill ([`exported::owe_video`]).
    planes: bool,
    /// One that may write the cache holds video work, whose decodes write the buffer itself, or
    /// named an object over the buffer itself ([`SurfaceCaches::over_written`]): any of its bytes
    /// may differ from the pages once the copy is made ([`SurfaceCache::changed`]).
    all: bool,
}

/// What a use's [`RGFX_SURFACE_USE_REFILL`] asks of its block's cache
/// ([`SurfaceCaches::refill`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refill {
    /// No refill: the use asks none, or the cache holds another generation than the use's.
    None,
    /// The cache is filled again at the generation it holds.
    Fill,
    /// The cache is kept: it holds a command buffer's write its pages lack.
    Kept,
}

/// A fill made: its transfer queue's fills, and the value at which it is done.
type FillMade = (Arc<Fills>, u64);

/// A deferred fill ([`Asked::Fill`]) until it is made: the transfer value its fill signals, a
/// present's wait for it ([`FillWait`]) and a decode's ([`Caches::wait_filled`]).
pub(crate) struct DeferredFill {
    /// `None` until it is made; then its fill, `None` where it made none.
    made: Mutex<Option<Option<FillMade>>>,
    moved: Condvar,
}

impl DeferredFill {
    fn new() -> Arc<Self> {
        Arc::new(DeferredFill {
            made: Mutex::new(None),
            moved: Condvar::new(),
        })
    }

    /// It was made: `fill` is the wait for the fill it committed, `None` where it committed
    /// none.
    fn set(&self, fill: Option<FillMade>) {
        *self.made.lock() = Some(fill);
        self.moved.notify_all();
    }

    /// Whether it was made and its fill has finished.
    fn done(&self) -> bool {
        match &*self.made.lock() {
            None => false,
            Some(None) => true,
            Some(Some((fills, value))) => fills.reached(*value),
        }
    }

    /// Waits, with no lock of the caches' held, until it is made, in slices of
    /// [`FILL_WAIT_SLICE`] each woken at once by its make, or `over` answers true after a slice
    /// it was not made in ([`Over`]): the wait for its fill once made, `None` where it was not.
    fn wait_made(&self, over: Over<'_>) -> Option<Option<FillMade>> {
        let mut made = self.made.lock();
        loop {
            if let Some(fill) = &*made {
                return Some(fill.clone());
            }
            if self.moved.wait_for(&mut made, FILL_WAIT_SLICE).timed_out()
                && made.is_none()
                && MutexGuard::unlocked(&mut made, &mut *over)
            {
                return None;
            }
        }
    }
}

impl<P: Platform> SurfaceCaches<P> {
    /// No caches, each fill telling `on_fill_done` as it finishes, and what a begin reads without
    /// their lock telling `unlocked`.
    fn new(on_fill_done: Arc<OnceLock<FillHook>>, unlocked: Arc<Unlocked>) -> Self {
        let watched = Arc::new(Watched::default());
        let watcher: Arc<dyn Watcher> = Arc::clone(&watched) as Arc<dyn Watcher>;
        device_writes::watch(&watcher);
        SurfaceCaches {
            early: true,
            by_block: HashMap::default(),
            transfer: None,
            owed_commits: Vec::new(),
            ends: HashMap::default(),
            gone: HashSet::default(),
            watched,
            counts: CacheCounts::default(),
            pending: HashMap::default(),
            deferred: HashMap::default(),
            next_user: 0,
            parked: Vec::new(),
            signal_with: None,
            tell: false,
            on_fill_done,
            deferred_budget: 0,
            deferred_bytes: 0,
            cache_budget: None,
            cache_bytes: 0,
            cache_bytes_most: 0,
            deferred_asks: false,
            deferred_carries: false,
            into_pages: Vec::new(),
            exportable: false,
            owed: Owed {
                blocks: HashSet::default(),
                unlocked: Arc::clone(&unlocked),
            },
            answering: HashSet::default(),
            copy_gpu: Arc::default(),
            dma_buf: false,
            #[cfg(windows)]
            drawn: None,
            recoveries: 0,
            unlocked,
            fence: None,
            release_copy: None,
            shaped: false,
            shape_clock: 0,
            shape_now: None,
            shape_idle: None,
            aged_at: 0,
            aged: Vec::new(),
            staged: None,
            spares: Arc::new(Spares::new(SPARE_BYTES, PIECE)),
            reserved: HashMap::default(),
            left_over: HashMap::default(),
            let_go: Vec::new(),
            lands_out: Arc::new(Worker::new(INTO_PAGES_THREADS)),
            failed: Failure::None,
            held: Vec::new(),
            asker: None,
        }
    }

    /// Another reference to the buffer of the block's cache where `copies` holds of it and the
    /// caches take the per-shape form, whose buffers' memory is made at their first copy (the
    /// module doc, "Deferred memory"): for [`Caches::make_memory`], with the lock let go of, for
    /// `made_for`, which the cache keeps as what made its memory where it is not made yet
    /// ([`BufferMemory::asked`]).
    fn deferred_buffer(
        &mut self,
        block: u64,
        made_for: MemoryFor,
        copies: impl FnOnce(&SurfaceCache<P>) -> bool,
    ) -> Option<P::Buffer> {
        let cache = self.by_block.get_mut(&block).filter(|_| self.shaped)?;
        if !copies(cache) {
            return None;
        }
        if !cache.device.memory_made() {
            cache.memory.asked = Some(made_for);
        }
        Some(cache.device.clone_ref())
    }

    /// Where the device recovered since the caches last looked ([`GpuDevice::recoveries`]): the
    /// platform carries each cache's buffer with its contents lost (a `Private` buffer reads
    /// zero), while its pages hold what the CPU wrote and what the last copies out brought, so
    /// the pages are the surface. Each cache with pages, then, holds nothing a buffer wrote
    /// ([`SurfaceCache::written`]), so no download, release or early copy copies it into its
    /// pages; waits for none of its users, whose work went with the lost device (a copy would
    /// wait on the GPU for an end value a buffer that failed there may never signal); and is
    /// filled again from its pages whole, before what reads it next, as a
    /// cache named again over the same pages is ([`Self::fill_whole`]), as of the generation it
    /// held. A cache whose first fill is still owed, or whose decode's picture is still to land
    /// ([`SurfaceCache::zeros`]), keeps those; a deferred block's cache whose pages are not named
    /// keeps nothing, as a `Private` buffer's contents. A cache made for the host's video
    /// ([`SurfaceCache::life`]) lies in exportable memory, which the platform carries over that
    /// memory with what it holds ([`GpuDevice::recoveries`]): it is not filled from its pages, and
    /// keeps what a buffer or a decode wrote of it for the next copy out; only its users go. A fill the
    /// platform raises at (a cache the recovery left) is logged, and the cache is filled at its
    /// next use that needs one. A deferred copy being made keeps its signal
    /// ([`Self::signal_with`]) for its own command buffer.
    ///
    /// Looked at wherever a cache is filled or copied into its pages: a command buffer's begin, a
    /// present's fill, a download, a release, an early copy and a block named again. A command
    /// buffer the new device runs between its recovery and that look (the runtime announces the
    /// recovery once the new device serves) may meet a cache before its fill, as it may a texture
    /// of the hung work's.
    fn after_recovery(&mut self, device: &P::Device) {
        let now = device.recoveries();
        if self.recoveries == now {
            return;
        }
        self.recoveries = now;
        self.unlocked.recoveries.store(now, Ordering::Release);
        // Each shape's image lost what it held: it is filled from its buffer again, by the fill
        // below where the buffer is, else before what uses it next ([`Self::fill_shapes`]), its
        // platform's clear lost with it.
        for shape in self.by_block.values_mut().flat_map(|c| c.shapes.iter_mut()) {
            shape.owed = true;
            shape.clean();
            shape.cleared = false;
        }
        // The lost device's buffers hold nothing known; a fill made again empties a record.
        for cache in self.by_block.values_mut() {
            cache.changed = Changed::All;
        }
        // A cache made for the host's video keeps its bytes over its own memory: only its users,
        // whose work went with the lost device, go.
        let mut video = 0usize;
        for cache in (self.by_block.values_mut()).filter(|c| c.life.is_some()) {
            cache.users.clear();
            cache.ended.clear();
            video += 1;
        }
        let blocks = self.refilled();
        let signal_with = self.signal_with.take();
        let mut refused = 0usize;
        for &(block, generation) in &blocks {
            if let Some(cache) = self.by_block.get_mut(&block) {
                cache.written = false;
                cache.users.clear();
                cache.ended.clear();
            }
            if let Err(raise) = refusing(|| self.fill_whole(device, block, generation)) {
                refused += 1;
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = raise;
                    "the device recovered: the IOSurface block at {block:#x}'s device cache was \
                     not filled again from its pages, the platform raised ({raise:?})"
                );
            }
        }
        self.signal_with = signal_with;
        if !self.by_block.is_empty() {
            log::info!(
                target: "reims_vgpu::graphics",
                "the device recovered: {} IOSurface device caches are filled again from their \
                 pages, {refused} of them refused; {video} made for the host's video keep their \
                 bytes; {} more keep their owed first fill or hold nothing",
                blocks.len(),
                self.by_block.len() - blocks.len() - video
            );
        }
    }

    /// The caches a recovery of the device fills again from their pages
    /// ([`Self::after_recovery`]), each by block, with the generation it is filled as of.
    fn refilled(&self) -> Vec<(u64, u64)> {
        (self.by_block.iter())
            .filter(|(_, c)| c.life.is_none())
            .filter(|(_, c)| c.pages.is_some() && c.first_fill.is_none() && !c.zeros)
            .map(|(&block, c)| (block, c.generation.unwrap_or(0)))
            .collect()
    }

    /// The staged fills a recovery of `device` not yet seen would make ([`Self::after_recovery`]),
    /// by block and way; none where none is.
    fn refills(&self, device: &P::Device) -> Vec<(u64, Way)> {
        if self.recoveries == device.recoveries() {
            return Vec::new();
        }
        (self.refilled().into_iter())
            .map(|(block, _)| (block, Way::In))
            .collect()
    }

    /// What the caches hold now ([`CachesLive`]), the buffers' memory made since the budget last
    /// looked counted first ([`Self::count_made`]).
    pub(crate) fn live(&mut self) -> CachesLive {
        self.count_made();
        let mut live = CachesLive {
            caches: self.by_block.len() as u64,
            cache_bytes: self.cache_bytes,
            ..CachesLive::default()
        };
        for (&block, cache) in &self.by_block {
            live.buffer_bytes += cache.bytes;
            live.buffer_made_bytes += cache.buffer_held();
            let (fill, download, other) = cache.memory.once(cache.bytes);
            live.once_fill_bytes += fill;
            live.once_download_bytes += download;
            live.once_other_bytes += other;
            live.video += u64::from(cache.life.is_some());
            live.view_buffers += u64::from(matches!(cache.pages, Some(CachePages::View(_))));
            live.wide += u64::from(cache.wide.is_some());
            let shapes = cache.shapes.live();
            let held = cache.held();
            if shapes.shapes != 0 && shapes.referenced == 0 {
                live.unreferenced += 1;
                live.unreferenced_bytes += held;
            }
            live.past_bound += u64::from(shapes.past_bound != 0);
            live.shapes.add(&shapes);
            live.offer(CacheLive {
                block,
                held,
                buffer_bytes: cache.bytes,
                buffer_made_bytes: cache.buffer_held(),
                video: cache.life.is_some(),
                shapes,
            });
        }
        live
    }

    /// What the caches did so far, the buffers' memory made since the budget last looked counted
    /// first ([`Self::count_made`]).
    pub(crate) fn counts(&mut self) -> CacheCounts {
        self.count_made();
        CacheCounts {
            fill_gpu_ns: self.copy_gpu.fills.load(Ordering::Relaxed),
            out_gpu_ns: self.copy_gpu.out.load(Ordering::Relaxed),
            held_most: self.cache_bytes_most,
            ..self.counts
        }
    }

    /// Whether the block at `block` keeps the cache it has as its pages are named again: one of
    /// `length` bytes over the same pages, `host_pages` ([`Caches::make`]).
    fn keeps(&self, block: u64, length: u64, host_pages: &[Range<u64>]) -> bool {
        (self.by_block.get(&block)).is_some_and(|cache| {
            cache.length == length
                && (self.watched.0.lock().get(&block)).is_some_and(|p| p.runs == host_pages)
        })
    }

    /// The cache the block at `block` keeps ([`Self::keeps`]), what a buffer wrote of it copied
    /// into its pages first, filled again from them as of `generation`
    /// ([`Self::fill_named_again`]), as the kext's generations of the surface may count anew.
    fn named_again(
        &mut self,
        device: &P::Device,
        block: u64,
        generation: u64,
    ) -> RaiseResult<bool> {
        // A copy the platform refuses leaves the pages without the cache's write, which the fill
        // after it then drops: the pages are the surface's from its naming on.
        if self.written_since_host(block) {
            self.write_back(device, block, CopyAnswers::none(), None)?;
        }
        self.fill_named_again(device, block, generation)?;
        Ok(true)
    }

    /// [`Caches::make`] under the caches' lock, of a cache of `length` bytes, its surface laid
    /// out as `layout` where the kext's ask gave it: a block that keeps its cache
    /// ([`Self::keeps`]) has it filled again ([`Self::named_again`]) and takes nothing of `made`;
    /// any other cache it had goes as at a release ([`SurfaceCaches::released`]), and the cache
    /// `made` with the lock let go of ([`CacheMaker::make`]) is taken, its first fill owed as of
    /// `generation`. What is not taken stays in `made`, for the caller to let go of with the lock
    /// let go of. Past the caches' budget ([`Self::cache_room`]), `made` being `None` as the
    /// make was not tried, or a cache made larger than the room, nothing is taken and the block
    /// has no cache, counted: its buffers lie over its pages.
    #[allow(clippy::too_many_arguments)] // make's, and what was made
    fn make_with(
        &mut self,
        device: &P::Device,
        block: u64,
        length: u64,
        host_pages: Vec<Range<u64>>,
        generation: u64,
        layout: Option<Vec<PagesPlane>>,
        made: &mut Option<RaiseResult<Made<P>>>,
    ) -> RaiseResult<bool> {
        self.after_recovery(device);
        if self.keeps(block, length, &host_pages) {
            return self.named_again(device, block, generation);
        }
        if self.by_block.contains_key(&block) {
            self.released(device, block, 0, None, None, CopyAnswers::none(), None)?;
        }
        // Past the caches' budget the block lies in place in its pages, as where the platform
        // makes no cache: the make was not tried, or its cache is let go of by the caller.
        let room = self.cache_room(block);
        let past = match made.as_ref() {
            None => true,
            Some(Ok(m)) => m.cache.bytes_or(length) > room,
            Some(Err(_)) => false,
        };
        if past {
            self.counts.past_budget += 1;
            self.counts.past_budget_bytes += length;
            return Ok(false);
        }
        let Some(made) = made.take() else {
            return Ok(false);
        };
        let Made { cache, pages } = made?;
        let video = cache.video_memory();
        let Some((cache, life, repitched)) = cache.take(&mut self.counts) else {
            return Ok(false);
        };
        // The budget counts the buffers' memory made: a deferred buffer's none yet.
        self.count_made();
        let made_bytes = if cache.memory_made() { length } else { 0 };
        if self.shaped
            && let Some(budget) = self.cache_budget
            && self.cache_bytes.saturating_add(made_bytes) > budget
        {
            self.counts.shapes.past_budget += 1;
        }
        let Some(pages) = pages else {
            return Ok(false);
        };
        let bytes = repitched.as_deref().map_or(length, Repitched::length);
        let outside = video.is_some_and(exported::VideoMemory::written_outside);
        let Some(filled_at) = self.zeros_of_new(device, &cache, outside, bytes)? else {
            return Ok(false);
        };
        if matches!(pages, CachePages::Runs { .. }) {
            self.counts.by_runs += 1;
        }
        let memory = BufferMemory::new(cache.memory_made());
        self.by_block.insert(
            block,
            SurfaceCache {
                device: cache,
                pages: Some(pages),
                carried: None,
                length,
                bytes,
                repitched,
                planes: layout.as_ref().map_or(0, Vec::len),
                texels: layout.as_deref().map(texel_spans),
                surface: exported::CacheSurface::new(video, layout.as_deref()),
                layout,
                generation: None,
                host_read: 0,
                written: false,
                // Its make's zeros, not its pages' bytes, until its first fill.
                changed: Changed::All,
                raw: !self.shaped || life.is_some(),
                staged: false,
                filled_at,
                first_fill: Some(generation),
                owner: None,
                zeros: false,
                users: HashMap::default(),
                ended: HashMap::default(),
                fill_waited: FillWaited::default(),
                asked: 0,
                made: 0,
                event: None,
                deferred: None,
                read_back: ReadBack::default(),
                out: None,
                life,
                wide: None,
                shapes: ShapeTable::with_idle(self.shape_idle.clone()),
                shadow: ShapeTable::default(),
                promote: Vec::new(),
                waited: VecDeque::new(),
                promoted: VecDeque::new(),
                memory,
                lacks: false,
                unshaped: Arc::default(),
            },
        );
        let pages = Pages {
            runs: host_pages,
            writes: 0,
        };
        self.watched.0.lock().insert(block, pages);
        self.owed.insert(block);
        self.hold_bytes(if memory.counted { bytes } else { 0 });
        self.counts.made += 1;
        Ok(true)
    }

    /// The first fill the block at `block`'s cache owes since its make
    /// ([`SurfaceCache::first_fill`]), made before what reads the cache next, as of the
    /// generation it was made at: at once where no command buffer begun and not finished uses the
    /// cache and no copy of it waits, else in the finish of the last of them
    /// ([`Self::defer_fill`]). Nothing where none is owed, or the block has no cache.
    fn fill_owed(&mut self, device: &P::Device, block: u64) -> RaiseResult<()> {
        let Some(generation) = (self.by_block.get(&block)).and_then(|c| c.first_fill) else {
            return Ok(());
        };
        self.fill_whole(device, block, generation)
    }

    /// The cache of the block at `block` filled from its pages as of CPU generation
    /// `generation`, its first fill or one as a new cache's, whatever it holds: at once where no
    /// command buffer begun and not finished uses it and no copy of it waits, else in the finish
    /// of the last of them ([`Self::defer_fill`]), as a use's fill is.
    fn fill_whole(&mut self, device: &P::Device, block: u64, generation: u64) -> RaiseResult<()> {
        if let Some(cache) = self.by_block.get_mut(&block) {
            cache.generation = None;
        }
        if self.pending(block, false) > 0 || self.deferring(block) {
            self.defer_fill(device, block, generation);
        } else {
            self.fill(device, block, generation)?;
        }
        Ok(())
    }

    /// A fill of the block at `block`'s cache asked ([`Self::fill`], [`Self::defer_fill`]): it
    /// copies the whole surface before anything later reads the cache, so no first fill is owed
    /// any more; one that was is counted made ([`CacheCounts::made_fills`]).
    fn owes_none(&mut self, block: u64) {
        if let Some(cache) = self.by_block.get_mut(&block) {
            if cache.first_fill.take().is_some() {
                self.counts.made_fills += 1;
            }
            cache.owner = None;
            cache.zeros = false;
        }
        self.owed.remove(&block);
    }

    /// The first fills owed of the caches whose first buffer context `context` made
    /// ([`SurfaceCache::owner`]), before a command buffer of its with render, compute or blit
    /// work, which may reach a texture over the surface with no use named.
    /// `cb` waits on the GPU for each fill; whether it waits for one.
    fn fill_reached(
        &mut self,
        device: &P::Device,
        cb: &P::CommandBuffer,
        context: Option<u32>,
    ) -> RaiseResult<bool> {
        let mut waits = false;
        for block in self.reached(context) {
            self.fill_owed(device, block)?;
            waits |= self.wait_last_fill(cb, block)?;
        }
        Ok(waits)
    }

    /// The blocks whose first fills owed [`Self::fill_reached`] makes for a command buffer of
    /// `context`'s.
    fn reached(&self, context: Option<u32>) -> Vec<u64> {
        if self.owed.is_empty() {
            return Vec::new();
        }
        (self.owed.iter())
            .copied()
            .filter(|block| (self.by_block.get(block)).is_some_and(|c| c.owner == Some(context)))
            .collect()
    }

    /// Whether [`Self::buffer_made`] of a buffer over the block at `block` made in `context` makes
    /// the first fill its cache owes now.
    fn buffer_made_fills(&self, block: u64, context: Option<u32>) -> bool {
        (self.by_block.get(&block)).is_some_and(|cache| {
            cache.first_fill.is_some() && cache.owner.is_some_and(|owner| owner != context)
        })
    }

    /// Whether [`Self::decoded`] of the block at `block`'s surface, `picture` answered or not,
    /// makes the first fill its cache took as met.
    fn decoded_fills(&self, block: u64, picture: bool) -> bool {
        !picture && (self.by_block.get(&block)).is_some_and(|cache| cache.zeros)
    }

    /// A buffer over the block at `block` made in `context` (`BUFFER_OVER_SURFACE_PAGES`), its
    /// cache the buffer: the first such context, while the cache owes its first fill, is the
    /// cache's owner ([`SurfaceCache::owner`]); another context's buffer makes the fill at
    /// once, as that context may reach the cache in ways a decode of the owner's does not order.
    fn buffer_made(
        &mut self,
        device: &P::Device,
        block: u64,
        context: Option<u32>,
    ) -> RaiseResult<()> {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Ok(());
        };
        if cache.first_fill.is_none() {
            return Ok(());
        }
        match cache.owner {
            None => cache.owner = Some(context),
            Some(owner) if owner == context => {}
            Some(_) => return self.fill_owed(device, block),
        }
        Ok(())
    }

    /// The picture of a decode into the block at `block`'s surface answered (`picture`), or none
    /// (a picture the stream's random access skips): where a decode took the cache's first fill
    /// as met ([`SurfaceCache::zeros`]), a picture lands over the zeros, and none makes the fill,
    /// before what reads the cache next, as [`Self::fill_owed`] makes one, on `device`; where
    /// none is given (the platform's command buffer named none), it is logged and not made.
    fn decoded(
        &mut self,
        device: Option<&P::Device>,
        block: u64,
        picture: bool,
    ) -> RaiseResult<()> {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Ok(());
        };
        exported::skipped(&mut cache.surface, picture);
        // The decode wrote the buffer itself ([`Self::follow`] marks it so at the begin of a
        // buffer that names the block written).
        cache.changed = Changed::All;
        if !std::mem::take(&mut cache.zeros) || picture {
            return Ok(());
        }
        let Some(device) = device else {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {block:#x}: a decode into its new device cache answered \
                 no picture, and its command buffer named no device to fill the cache on: it \
                 holds zeros"
            );
            return Ok(());
        };
        // The first fill it took as met is owed again, and made now.
        let generation = cache.generation.unwrap_or(0);
        cache.first_fill = Some(generation);
        self.fill_whole(device, block, generation)
    }

    /// The cache of the block at `block`, named again over the same pages, filled from them as of
    /// CPU generation `generation`, as a new cache's first fill is ([`Self::fill_owed`]), after
    /// the copy of what a buffer wrote of it into them: a use the guest names no
    /// `RGFX_OP_SURFACE_USE` of reads the pages as they were then, not what the cache held before
    /// the naming. The kext's generations of the surface may count anew, so the cache holds none
    /// but this fill's, and a named use of a newer generation fills again. Filled as a use's fill
    /// is ([`Self::fill_whole`]).
    fn fill_named_again(
        &mut self,
        device: &P::Device,
        block: u64,
        generation: u64,
    ) -> RaiseResult<()> {
        self.counts.made_fills += 1;
        self.fill_whole(device, block, generation)
    }

    /// A cache of zeros for the deferred block at `block` (the module doc), of `length` bytes,
    /// at the CPU's generation 0, its block `block_size` bytes, its surface laid out as `layout`
    /// where its ask gave it (a device that shares the CPU's memory: [`Caches::make`]'s caches
    /// of a layout): the cache `made` with the caches' lock let go of ([`Caches::make_deferred`]),
    /// as zeros ([`Self::zeros_of_new`]). Where it `carried` pages (their host addresses in the
    /// guest's RAM `host_pages`), it owes a first fill of them at generation 0, as a new cache
    /// owes one of its pages ([`Caches::make`]), which lands over the zeros, and their pages are
    /// watched until the block's are named. `Ok(false)`, with no cache, where the deferred
    /// caches' budget has no room for it now (what was made then stays in `made`, for the caller
    /// to let go of with the lock let go of), or the platform made no buffer or no transfer queue
    /// for it. A cache the block had goes first, as at a release ([`SurfaceCaches::released`]).
    #[allow(clippy::too_many_arguments)] // the deferral's, its carried pages, and what was made
    fn make_deferred(
        &mut self,
        device: &P::Device,
        block: u64,
        length: u64,
        block_size: u64,
        layout: Option<Vec<PagesPlane>>,
        carried: Option<CarriedPages>,
        host_pages: Vec<Range<u64>>,
        made: &mut Option<RaiseResult<NewCache<P>>>,
    ) -> RaiseResult<bool> {
        if self.by_block.contains_key(&block) {
            self.released(device, block, 0, None, None, CopyAnswers::none(), None)?;
        }
        let room = self.deferred_room(block);
        let mut video = None;
        let made =
            match made.take_if(|new| new.as_ref().map_or(length, |n| n.bytes_or(length)) <= room) {
                Some(new) => {
                    let new = new?;
                    video = new.video_memory();
                    new.take(&mut self.counts)
                }
                None => None,
            };
        let bytes = (made.as_ref())
            .and_then(|(_, _, repitched)| repitched.as_deref())
            .map_or(length, Repitched::length);
        let zeroed = match &made {
            Some((cache, _, _)) => {
                let outside = video.is_some_and(exported::VideoMemory::written_outside);
                self.zeros_of_new(device, cache, outside, bytes)?
            }
            None => None,
        };
        let (Some((cache, life, repitched)), Some(filled_at)) = (made, zeroed) else {
            self.counts.deferred_refused += 1;
            return Ok(false);
        };
        let carries = carried.is_some();
        let memory = BufferMemory::new(cache.memory_made());
        self.by_block.insert(
            block,
            SurfaceCache {
                device: cache,
                pages: None,
                carried: carried.map(Arc::new),
                length,
                bytes,
                repitched,
                planes: layout.as_ref().map_or(0, Vec::len),
                texels: layout.as_deref().map(texel_spans),
                surface: exported::CacheSurface::new(video, layout.as_deref()),
                layout,
                // A carrying block holds no generation until its first fill, as a new cache.
                generation: (!carries).then_some(0),
                host_read: 0,
                written: false,
                // Its make's zeros, and what it carried, until its first copy with its pages
                // named.
                changed: Changed::All,
                raw: !self.shaped || life.is_some(),
                staged: false,
                filled_at,
                first_fill: carries.then_some(0),
                owner: None,
                zeros: false,
                users: HashMap::default(),
                ended: HashMap::default(),
                fill_waited: FillWaited::default(),
                asked: 0,
                made: 0,
                event: None,
                deferred: Some(block_size),
                read_back: ReadBack::default(),
                out: None,
                life,
                wide: None,
                shapes: ShapeTable::with_idle(self.shape_idle.clone()),
                shadow: ShapeTable::default(),
                promote: Vec::new(),
                waited: VecDeque::new(),
                promoted: VecDeque::new(),
                memory,
                lacks: false,
                unshaped: Arc::default(),
            },
        );
        if carries {
            let pages = Pages {
                runs: host_pages,
                writes: 0,
            };
            self.watched.0.lock().insert(block, pages);
            self.owed.insert(block);
            self.counts.carried += 1;
        }
        self.deferred_bytes += bytes;
        self.hold_bytes(if memory.counted { bytes } else { 0 });
        self.counts.made += 1;
        self.counts.deferred += 1;
        Ok(true)
    }

    /// The transfer event's value at which the new `cache`, of `length` bytes, is zeros, for its
    /// uses to wait for (the module doc, "Fill"): 0, none to wait for, where its memory is the
    /// platform's alone, as its bytes are `newBufferWithLength:options:`'s, zeros before any work
    /// of the platform's reads them (a drawn cache's too, whose planes' pictures land in textures
    /// of their own); where the host's video writes it itself (`outside`: exportable, or a
    /// dma-buf, [`exported::VideoMemory::written_outside`]), with no work of the platform's, the
    /// value at which [`Self::zero`]'s fill is done. A cache whose memory is not made yet
    /// ("Deferred memory") is zeroed so as the host's video first uses its memory
    /// ([`Self::zero_for_video`]), its make's value 0. `None`, the cache refused, where the
    /// platform made no transfer queue for its copies, or no command buffer or encoder for that
    /// fill.
    fn zeros_of_new(
        &mut self,
        device: &P::Device,
        cache: &P::Buffer,
        outside: bool,
        length: u64,
    ) -> RaiseResult<Option<u64>> {
        if outside && cache.memory_made() {
            return self.zero(device, cache, length);
        }
        Ok(self.make_transfer(device)?.then_some(0))
    }

    /// Fills `length` bytes of `cache` with zeros on the transfer queue: the transfer event's
    /// value at which it is done, `None` where the platform made no queue, command buffer or
    /// encoder for it.
    fn zero(
        &mut self,
        device: &P::Device,
        cache: &P::Buffer,
        length: u64,
    ) -> RaiseResult<Option<u64>> {
        if !self.make_transfer(device)? {
            return Ok(None);
        }
        let Some(transfer) = self.transfer.as_mut() else {
            return Ok(None);
        };
        zero_on::<P>(transfer, &mut self.owed_commits, cache, length)
    }

    /// The memory of the block at `block`'s cache, made since the cache's make
    /// ("Deferred memory") for a use of the host's video, which writes it itself
    /// ([`exported::VideoMemory::written_outside`]), filled with zeros on the transfer queue
    /// where nothing put zeros or bytes of the platform's work in it yet
    /// ([`BufferMemory::zeroed`]), as [`Self::zeros_of_new`] fills a cache whose memory its make
    /// made: the platform's own zeros come ahead of its next work, which a write of the host's
    /// video does not wait for. The cache's uses wait for the fill as for its last
    /// ([`Self::last_fill`]). A command of the guest's that made the memory (`Caches::memory_of`)
    /// is no work of the caches', and its writes, were there any, would take these zeros over
    /// them; the bundle names no such buffer.
    /// Nothing for any other cache, and where the caches have no transfer queue or the platform
    /// made no command buffer or encoder for the fill, or refused it: the zeros are then owed at
    /// the video's next use.
    pub(super) fn zero_for_video(&mut self, block: u64) -> RaiseResult<()> {
        let (Some(transfer), Some(cache)) = (self.transfer.as_mut(), self.by_block.get_mut(&block))
        else {
            return Ok(());
        };
        if !cache.surface.written_outside() || !cache.device.memory_made() || cache.memory.zeroed {
            return Ok(());
        }
        let Some(value) =
            zero_on::<P>(transfer, &mut self.owed_commits, &cache.device, cache.bytes)?
        else {
            return Ok(());
        };
        cache.filled_at = cache.filled_at.max(value);
        cache.memory.zeroed = true;
        self.counts.shapes.video_zeroed += 1;
        Ok(())
    }

    /// The pages of the deferred block at `block`, `named` by a view or by their runs, whose host
    /// addresses in the guest's RAM are `host_pages` ([`Caches::make`]), taken for its cache, which
    /// keeps its bytes, its generation and whether a buffer wrote it: `Some(true)`; `Some(false)`
    /// where they are fewer than the cache's bytes or the platform made no buffer over the view,
    /// the block keeping none; `None` where the block has no deferred cache whose pages are not
    /// named. Where the caches' copies are staged, the pages are taken copied, with no buffer
    /// over the view (the module doc, "Staged copies").
    pub(crate) fn attach(
        &mut self,
        device: &P::Device,
        block: u64,
        named: Named<P>,
        host_pages: Vec<Range<u64>>,
    ) -> RaiseResult<Option<bool>> {
        let Some(length) = self.unattached(block) else {
            return Ok(None);
        };
        let ends = match named {
            // Staged, the pages are copied whichever way they are named.
            _ if self.staged.is_some() => match named.copied(length) {
                Some(copied) => CachePages::Copied(Arc::new(copied)),
                None => return Ok(Some(false)),
            },
            Named::View(view) if view.length() >= length => {
                let over = || buffer_over(device, &view, 0, length, 0, None);
                match super::unkept::Kind::CacheView.making(over)? {
                    Some(pages) => CachePages::View(pages),
                    None => return Ok(Some(false)),
                }
            }
            Named::Runs(runs, unmade) if unmade.length() >= length => {
                CachePages::Runs { runs, unmade }
            }
            Named::View(_) | Named::Runs(..) => return Ok(Some(false)),
        };
        if let Some(cache) = self.by_block.get_mut(&block) {
            cache.pages = Some(ends);
            cache.carried = None;
            cache.changed = Changed::All;
        }
        let pages = Pages {
            runs: host_pages,
            writes: 0,
        };
        self.watched.0.lock().insert(block, pages);
        self.counts.attached += 1;
        Ok(Some(true))
    }

    /// The pages of the deferred block at `block`, `copied` from the guest's RAM, whose host
    /// addresses are `host_pages` ([`Caches::make`]), taken for its cache where the host made no
    /// view of them or no buffer over it (`CachePages::Copied`), as [`Self::attach`] takes them:
    /// `Some(true)`; `Some(false)` where they hold fewer bytes than the cache; `None` where the
    /// block has no deferred cache whose pages are not named.
    pub(crate) fn attach_copied(
        &mut self,
        block: u64,
        copied: &[(HostPtr, u64)],
        host_pages: Vec<Range<u64>>,
    ) -> Option<bool> {
        let length = self.unattached(block)?;
        let Some(copied) = CopiedPages::new(copied, length, None) else {
            return Some(false);
        };
        if let Some(cache) = self.by_block.get_mut(&block) {
            cache.pages = Some(CachePages::Copied(Arc::new(copied)));
            cache.carried = None;
            cache.changed = Changed::All;
        }
        let pages = Pages {
            runs: host_pages,
            writes: 0,
        };
        self.watched.0.lock().insert(block, pages);
        self.counts.attached += 1;
        self.counts.attached_copied += 1;
        Some(true)
    }

    /// The bytes of the deferred block at `block`'s cache, where its pages are not named yet.
    pub(crate) fn unattached(&self, block: u64) -> Option<u64> {
        (self.by_block.get(&block))
            .filter(|c| c.deferred.is_some() && c.pages.is_none())
            .map(|c| c.length)
    }

    /// The cache of the block `m` names where the block has no view: a deferred block's while its
    /// pages are not named, or where they are copied, and a cache made with its pages copied
    /// ([`Caches::make_copied`]); where the block's size holds the `m.block_size` bytes `m` names
    /// and the cache at least `m.length` bytes, as a view's are checked
    /// ([`super::surface_pages::SurfaceViews::view_for`]).
    pub(crate) fn unviewed_buffer(&self, m: &RgfxBufferOverSurfacePages) -> Option<&P::Buffer> {
        (self.by_block.get(&m.block_offset))
            .filter(|c| {
                let size = match &c.pages {
                    Some(CachePages::View(_)) => None,
                    Some(CachePages::Copied(copied)) => copied.block_size.or(c.deferred),
                    Some(CachePages::Runs { .. }) | None => c.deferred,
                };
                size.is_some_and(|size| m.block_size <= size)
                    && m.length != 0
                    && m.length <= c.length
            })
            .map(|c| &c.device)
    }

    /// Sets the bytes deferred blocks' caches may hold at once.
    pub(crate) fn set_deferred_budget(&mut self, budget: u64) {
        self.deferred_budget = budget;
    }

    /// Sets the bytes every cache may hold at once, deferred or not (the module doc, "Within a
    /// budget").
    pub(crate) fn set_cache_budget(&mut self, budget: u64) {
        self.cache_budget = Some(budget);
    }

    /// The bytes every cache may hold at once, as the device set them (for the tests).
    #[cfg(test)]
    pub(crate) fn cache_budget(&self) -> Option<u64> {
        self.cache_budget
    }

    /// The room the caches' budget has for the block at `block`'s cache, the cache the block has
    /// going first ([`Self::make_with`], [`Self::make_deferred`]): all there is where the device
    /// sets no budget ([`Self::set_cache_budget`]).
    ///
    /// In the per-shape form every block keeps its cache past the budget, which trims its
    /// unreferenced shapes instead ([`Self::sweep_shapes`]): all there is, a make past it counted.
    fn cache_room(&self, block: u64) -> u64 {
        let Some(budget) = self.cache_budget.filter(|_| !self.shaped) else {
            return u64::MAX;
        };
        let going = self.by_block.get(&block).map_or(0, SurfaceCache::held);
        budget.saturating_sub(self.cache_bytes.saturating_sub(going))
    }

    /// `bytes` taken by a cache, its buffer's made or a shape's image: the bytes every cache
    /// holds, the buffers' memory made since counted first ([`Self::count_made`]), and the most
    /// they held, split at each new most by what holds them ([`CacheCounts::held_referenced`]).
    fn hold_bytes(&mut self, bytes: u64) {
        self.count_made();
        self.cache_bytes += bytes;
        self.note_most();
    }

    /// The caches' buffers whose memory was made since the budget last looked, by a copy through
    /// each or by a command or a texture of the guest's over it (the module doc, "Deferred
    /// memory"): their bytes counted from now ([`BufferMemory::counted`]), and the most the caches
    /// held noted.
    fn count_made(&mut self) {
        let mut counted = 0;
        for cache in self.by_block.values_mut() {
            if cache.memory.counted || !cache.device.memory_made() {
                continue;
            }
            cache.memory.counted = true;
            cache.memory.seen();
            counted += cache.bytes;
        }
        if counted != 0 {
            self.cache_bytes += counted;
            self.note_most();
        }
    }

    /// The bytes every cache holds noted where more than the most they held, split by what holds
    /// them ([`CacheCounts::held_referenced`]).
    fn note_most(&mut self) {
        if self.cache_bytes <= self.cache_bytes_most {
            return;
        }
        self.cache_bytes_most = self.cache_bytes;
        let (mut referenced, mut kept, mut video) = (0, 0, 0);
        for cache in self.by_block.values() {
            let into = if cache.life.is_some() {
                &mut video
            } else if cache.shapes.any_referenced() || cache.shadow.any_referenced() {
                &mut referenced
            } else {
                &mut kept
            };
            *into += cache.held();
        }
        self.counts.held_referenced = referenced;
        self.counts.held_kept = kept;
        self.counts.held_video = video;
    }

    /// The bytes the per-shape form's bound holds now over the caches not for the host's video,
    /// kept as the most it held where more ([`CacheCounts::shape_bound_most`]).
    fn note_shape_bound(&mut self) {
        let bound: u64 = (self.by_block.values())
            .filter(|cache| cache.life.is_none())
            .map(|cache| cache.shapes.bytes() + cache.shadow.bytes())
            .sum();
        let most = &mut self.counts.shape_bound_most;
        *most = (*most).max(bound);
    }

    /// The block at `block`'s surface was used: its cache's referenced shapes, and in the default
    /// form its shadow's, count as used now ([`ShapeTable::touch`]).
    fn touch_shapes(&mut self, block: u64) {
        let now = self.tick_shapes();
        let Some(cache) = self.by_block.get_mut(&block) else {
            return;
        };
        cache.shapes.touch(now);
        cache.shadow.touch(now);
    }

    /// The shapes' clock at a use ([`tick`]). In the per-shape form, a period after the age
    /// rule's last pass, the rule takes out every cache's unreferenced shapes unused for the
    /// period ([`Self::take_aged`]), so a guest that makes no new shape gives them back at its
    /// next use of any (`shapes`' module doc, "The bound"), as the rule's timer does while it
    /// uses none ([`Self::age_on_timer`]).
    fn tick_shapes(&mut self) -> u64 {
        let now = tick(&mut self.shape_clock, self.shape_now.as_ref());
        if self.shape_now.is_none() || now.saturating_sub(self.aged_at) < AGE_PERIOD {
            return now;
        }
        self.take_aged();
        now
    }

    /// The age rule's pass ([`Self::age_shapes`]): the shapes taken out leave the caches' bytes,
    /// counted, and their images are let go of once the lock is let go of ([`Locked`]).
    fn take_aged(&mut self) {
        let aged = self.age_shapes();
        let bytes: u64 = aged.iter().map(|shape| shape.bytes).sum();
        self.cache_bytes = self.cache_bytes.saturating_sub(bytes);
        let counts = &mut self.counts.shapes;
        counts.dropped += aged.len() as u64;
        counts.dropped_bytes += bytes;
        self.aged
            .extend(aged.into_iter().flat_map(shapes::Shape::into_images));
    }

    /// The age rule's run on its timer ([`AgeTimer`]), in the per-shape form: where an
    /// unreferenced shape that is not dirty was unused for [`shapes::UNREFERENCED_FOR`], the
    /// rule's pass ([`Self::take_aged`]). When the next such shape ages, on the shapes' clock,
    /// the platform's in nanoseconds, where one waits to; `None` where none does, and in the
    /// default form.
    fn age_on_timer(&mut self) -> Option<u64> {
        self.shape_now.as_ref()?;
        let now = tick(&mut self.shape_clock, self.shape_now.as_ref());
        if self
            .oldest_unused()
            .is_some_and(|used| used < now.saturating_sub(AGE_PERIOD))
        {
            self.take_aged();
        }
        let next = self.oldest_unused()?;
        Some(next.saturating_add(AGE_PERIOD).saturating_add(1))
    }

    /// The shapes' clock at the last use of the least recently used unreferenced shape that is
    /// not dirty, of any cache ([`ShapeTable::oldest_unreferenced`]): the next the age rule
    /// takes out.
    fn oldest_unused(&self) -> Option<u64> {
        (self.by_block.values())
            .filter_map(|cache| cache.shapes.oldest_unreferenced())
            .map(|(used, _)| used)
            .min()
    }

    /// Every cache's unreferenced shapes unused for [`shapes::UNREFERENCED_FOR`], taken out in
    /// the per-shape form ([`ShapeTable::age_out`]), the pass's time noted: none in the default
    /// form, whose clock is ticks alone.
    fn age_shapes(&mut self) -> Vec<shapes::Shape<P::Texture>> {
        if self.shape_now.is_none() {
            return Vec::new();
        }
        self.aged_at = self.shape_clock;
        let before = self.shape_clock.saturating_sub(AGE_PERIOD);
        let counts = &mut self.counts.shapes;
        (self.by_block.values_mut())
            .flat_map(|cache| cache.shapes.age_out(before, counts))
            .collect()
    }

    /// In the default form, a reference to the shape `key` the per-shape form would make over
    /// the block at `block`'s cache for a texture made over its buffer, kept in the cache's
    /// shadow ([`SurfaceCache::shadow`]) under the per-shape form's bound, for the counts of the
    /// bytes that bound would hold ([`Self::note_shape_bound`]). `None` in the per-shape form, and
    /// where the block has no cache or its cache is for the host's video.
    fn shadow_shape(&mut self, block: u64, key: &ShapeKey) -> Option<shapes::ShapeRef> {
        if self.shaped {
            return None;
        }
        let now = self.tick_shapes();
        let cache = self.by_block.get_mut(&block).filter(|c| c.life.is_none())?;
        if let Some((reference, _)) = cache.shadow.find(key, now) {
            return Some(reference);
        }
        let (reference, _) = cache.shadow.insert(*key, (), false, now);
        drop(cache.shadow.sweep(&mut ShapeCounts::default()));
        self.note_shape_bound();
        Some(reference)
    }

    /// Has a deferred block ask with its surface's layout from now on, as the device offers
    /// `SURFACE_DEFERRED_ASK` (a device whose GPU shares the CPU's memory).
    pub(crate) fn set_deferred_asks(&mut self) {
        self.deferred_asks = true;
    }

    /// Has a deferral carry its surface's resident pages where it has some from now on, as the
    /// device offers `SURFACE_DEFERRED_CARRY`.
    pub(crate) fn set_deferred_carries(&mut self) {
        self.deferred_carries = true;
    }

    /// Whether a deferral may carry pages ([`Self::set_deferred_carries`]).
    pub(crate) fn deferred_carries(&self) -> bool {
        self.deferred_carries
    }

    /// Whether a deferred block asks with its surface's layout ([`Self::set_deferred_asks`]).
    pub(crate) fn deferred_asks(&self) -> bool {
        self.deferred_asks
    }

    /// A deferred block's ask refused, its surface's textures possibly lying in place over the
    /// pages it comes to have.
    pub(crate) fn deferred_in_place(&mut self) {
        self.counts.deferred_in_place += 1;
    }

    /// The cache of the block at `block`, which its buffers are.
    pub(crate) fn buffer(&self, block: u64) -> Option<&P::Buffer> {
        self.by_block.get(&block).map(|c| &c.device)
    }

    /// The view of the pages of the block at `block` that its cache copies from, where it has
    /// one.
    #[cfg(test)]
    pub(crate) fn pages_view(&self, block: u64) -> Option<&P::Buffer> {
        match &self.by_block.get(&block)?.pages {
            Some(CachePages::View(pages)) => Some(pages),
            _ => None,
        }
    }

    /// The layout at the GPU's pitch of the block at `block`'s cache, where it lays its surface
    /// out so ([`Repitched`]).
    pub(crate) fn repitched(&self, block: u64) -> Option<Arc<Repitched>> {
        self.by_block.get(&block)?.repitched.clone()
    }

    /// The bytes of the cache of the block at `block`.
    #[cfg(test)]
    pub(crate) fn length(&self, block: u64) -> Option<u64> {
        self.by_block.get(&block).map(|c| c.length)
    }

    /// The identity of the cache of the block at `block`, which lives as long as the cache: the
    /// host's video keeps what it makes of the cache's memory by it ([`SurfaceCache::life`]).
    /// `None` where the block has no cache, or one whose memory was not made for the host's
    /// video.
    pub(crate) fn identity(&self, block: u64) -> Option<MemoryIdentity> {
        let life = self.by_block.get(&block)?.life.as_ref()?;
        Some(life.identity())
    }

    /// How a new cache's buffer is made as the caches are set now ([`CacheMaker::make`]), with
    /// their lock let go of.
    fn maker(&self) -> CacheMaker {
        CacheMaker {
            exportable: self.exportable,
            dma_buf: self.dma_buf,
            #[cfg(windows)]
            drawn: self.drawn.is_some(),
            shaped: self.shaped,
        }
    }

    /// The room the deferred caches' budget has for the deferred block at `block`'s cache, the
    /// cache the block has going first ([`Self::make_deferred`]), within the room the caches'
    /// budget has ([`Self::cache_room`]).
    fn deferred_room(&self, block: u64) -> u64 {
        let going = (self.by_block.get(&block))
            .filter(|cache| cache.deferred.is_some())
            .map_or(0, |cache| cache.bytes);
        let held = self.deferred_bytes.saturating_sub(going);
        self.deferred_budget
            .saturating_sub(held)
            .min(self.cache_room(block))
    }

    /// Whether the block at `block` has a cache.
    pub(crate) fn has(&self, block: u64) -> bool {
        self.by_block.contains_key(&block)
    }

    /// The wait for the block at `block`'s last fill: a deferred one where one was asked, else
    /// the transfer event's value at which the last made is done; `None` where it has no cache
    /// or no fill.
    fn last_fill(&self, block: u64) -> Option<FillWait> {
        if let Some(filled) = self.last_deferred_fill(block) {
            return Some(FillWait::Deferred(filled));
        }
        let (cache, t) = (self.by_block.get(&block)?, self.transfer.as_ref()?);
        (cache.filled_at != 0).then(|| FillWait::At {
            fills: Arc::clone(&t.fills),
            value: cache.filled_at,
        })
    }

    /// [`Caches::waits_named`] under the lock.
    pub(crate) fn waits_named(&self, block: u64) -> String {
        use std::fmt::Write as _;

        let Some(cache) = self.by_block.get(&block) else {
            return "nothing: the block has no device cache".to_owned();
        };
        let mut named = String::new();
        if self.fill_deferred(block) {
            let _ = write!(
                named,
                "its fill, asked behind the command buffers begun and not finished that use the \
                 cache ({} now) and not yet made",
                self.pending(block, false)
            );
        } else if let Some(t) = self.transfer.as_ref()
            && cache.filled_at != 0
            && !t.fills.reached(cache.filled_at)
        {
            let waited = &cache.fill_waited;
            let _ = write!(named, "its fill at transfer value {}", cache.filled_at);
            if let Some((queue, seqno)) = waited.by {
                let _ = write!(named, ", asked by queue {queue:#x}'s buffer {seqno}");
            }
            named.push_str(", which waits on the GPU for");
            if waited.users.is_empty() {
                named.push_str(" no command buffer's end");
            }
            for (i, &(queue, end)) in waited.users.iter().enumerate() {
                let sep = if i == 0 { "" } else { "," };
                let _ = write!(named, "{sep} queue {queue:#x}'s end at {end}");
                for h in (self.held.iter()).filter(|h| h.queue == queue && h.end <= end) {
                    let (taken, committed, done) = h.marks.progress();
                    if done >= h.seqno {
                        continue;
                    }
                    let after = (waited.by).is_some_and(|(q, s)| h.on == q && h.seqno >= s);
                    let _ = write!(
                        named,
                        " (its buffer at end {} waits on the GPU for queue {:#x}'s buffer {}, \
                         which the host took through {taken} and committed through \
                         {committed}{})",
                        h.end,
                        h.on,
                        h.seqno,
                        if after {
                            ", ordered after the buffer that asked the fill"
                        } else {
                            ""
                        }
                    );
                }
            }
            if waited.out {
                named.push_str(", and the cache's copy into its pages");
            }
        }
        let landing = (cache.read_back.copy.as_ref()).is_some_and(|c| !c.landing.landed());
        if landing {
            if !named.is_empty() {
                named.push_str("; ");
            }
            named.push_str("its early copy into its pages, still landing");
        }
        if named.is_empty() {
            named.push_str("nothing of the caches' now");
        }
        named
    }

    /// Whether a fill of the block at `block`'s cache is asked and not yet made: there is a
    /// [`Self::last_deferred_fill`], found without taking it.
    fn fill_deferred(&self, block: u64) -> bool {
        (self.deferred.get(&block))
            .is_some_and(|q| q.iter().any(|d| matches!(d.copy, Asked::Fill { .. })))
    }

    /// The wait for the block at `block`'s last fill asked before the uses counted from `below`
    /// on ([`Begin::counted`]): [`Self::last_fill`], but of the deferred fills only one asked
    /// while fewer than `below` uses were counted. A fill asked since follows the buffer whose
    /// begin counted up to `below`, or buffers begun after it, and is made at their finish: that
    /// buffer's walk waiting for it would wait for itself. The last fill made, if no deferred
    /// one is, was made before it or follows only buffers it follows.
    fn last_fill_below(&self, block: u64, below: u64) -> Option<FillWait> {
        let deferred = (self.deferred.get(&block).into_iter().flatten().rev())
            .filter(|d| d.upto < below)
            .find_map(|d| match &d.copy {
                Asked::Fill { filled, .. } => Some(Arc::clone(filled)),
                Asked::Out(_) => None,
            });
        if let Some(filled) = deferred {
            return Some(FillWait::Deferred(filled));
        }
        let (cache, t) = (self.by_block.get(&block)?, self.transfer.as_ref()?);
        (cache.filled_at != 0).then(|| FillWait::At {
            fills: Arc::clone(&t.fills),
            value: cache.filled_at,
        })
    }

    /// The last fill of the block at `block`'s cache asked and not yet made.
    fn last_deferred_fill(&self, block: u64) -> Option<Arc<DeferredFill>> {
        (self.deferred.get(&block)?.iter().rev()).find_map(|d| match &d.copy {
            Asked::Fill { filled, .. } => Some(Arc::clone(filled)),
            Asked::Out(_) => None,
        })
    }

    /// What the block at `block`'s cache holds once the fills asked of it are made: the CPU's
    /// generation of the surface, and the host's devices' writes over its pages counted when the
    /// last was asked ([`Watched::writes`]); `None` where it has no cache.
    fn will_hold(&self, block: u64) -> Option<(Option<u64>, u64)> {
        let cache = self.by_block.get(&block)?;
        let asked = (self.deferred.get(&block)).and_then(|q| {
            q.iter().rev().find_map(|d| match &d.copy {
                Asked::Fill {
                    generation, host, ..
                } => Some((Some(*generation), *host)),
                Asked::Out(_) => None,
            })
        });
        Some(asked.unwrap_or((cache.generation, cache.host_read)))
    }

    /// Whether a use or a present of the block at `block` at CPU generation `generation` needs
    /// a fill of its cache first: the cache holds, or will hold once the fills asked of it are
    /// made ([`Self::will_hold`]), an older generation than that, or none, or a device of the
    /// host wrote its pages since; or one of its shapes ([`Self::owes_shape_fill`]). False for a
    /// block with no cache.
    fn needs_fill_at(&self, block: u64, generation: u64) -> bool {
        self.fills_at(block, generation) || self.owes_shape_fill(block)
    }

    /// Whether a shape of the block at `block`'s cache holds a write the buffer lacks, or will
    /// once the deferred copies asked of it are made ([`Self::dirty_since`]): a command buffer
    /// whose work is video alone has them copied into the buffer first ([`Self::fill_shapes`]).
    fn writes_back_first(&self, block: u64) -> bool {
        (self.by_block.get(&block)).is_some_and(|cache| cache.shapes.iter().any(|s| s.dirty))
            || !self.dirty_since(block).is_empty()
    }

    /// Whether a guest texture over the block at `block`'s cache's buffer itself lives
    /// ([`SurfaceCache::unshaped_live`]).
    fn unshaped_live(&self, block: u64) -> bool {
        (self.by_block.get(&block)).is_some_and(|cache| cache.unshaped_live())
    }

    /// Whether a command buffer whose decodes write the block at `block`'s surface whole
    /// (`decoded`) writes it into its cache's surface ([`exported::decodes_into`]).
    fn decodes_into_surface(&self, block: u64, decoded: Option<&[PagesPlane; 2]>) -> bool {
        (self.by_block.get(&block))
            .is_some_and(|cache| exported::decodes_into(&cache.surface, decoded.is_some()))
    }

    /// Whether the block at `block`'s cache's buffer lacks the pages ([`SurfaceCache::lacks`]): a
    /// fill of its shapes, and a copy through it, copy the pages in staged pieces.
    fn lacks(&self, block: u64) -> bool {
        (self.by_block.get(&block)).is_some_and(|cache| cache.lacks)
    }

    /// Whether a shape of the block at `block`'s cache owes a fill from the buffer that no fill
    /// asked and not made will make ([`shapes::Shape::owed`]): a fill of the cache refills every
    /// shape, and one of the shapes fills those that owe one as it is made.
    fn owes_shape_fill(&self, block: u64) -> bool {
        (self.by_block.get(&block)).is_some_and(|cache| cache.shapes.owes())
            && !self.fill_deferred(block)
    }

    /// Whether the use `u` fills its block's cache from its pages as its command buffer begins,
    /// at once or deferred ([`Self::before_one`]): [`Self::fills_at`] its generation, or the use
    /// asks a refill that is made.
    fn fills(&self, u: &RgfxOpSurfaceUse) -> bool {
        self.fills_at(u.block_offset, u.cpu_gen) || self.refill(u) == Refill::Fill
    }

    /// Whether a need of the block at `block`'s cache at `generation` fills it from its pages:
    /// the cache holds an older generation, or a device of the host's wrote the pages since its
    /// last fill. Not a fill of its shapes alone ([`Self::needs_fill_at`]).
    fn fills_at(&self, block: u64, generation: u64) -> bool {
        self.will_hold(block).is_some_and(|(held, host)| {
            held.is_none_or(|held| generation > held) || self.watched.writes(block) > host
        })
    }

    /// Whether the use `u` needs a fill of its block's cache first: [`Self::needs_fill_at`] of its
    /// block and generation, or a refill it asks that is made ([`Self::refill`]).
    fn needs_fill(&self, u: &RgfxOpSurfaceUse) -> bool {
        self.needs_fill_at(u.block_offset, u.cpu_gen) || self.refill(u) == Refill::Fill
    }

    /// What the use `u` asks with [`RGFX_SURFACE_USE_REFILL`]: the guest saw the unlock of the
    /// read-write lock that moved the surface to `u`'s generation come since the generation was
    /// last settled, so the cache, which holds that generation, or will once the fills asked of
    /// it are made ([`Self::will_hold`]), may hold the pages as they were mid-write. It is
    /// filled again ([`Refill::Fill`]), unless a command buffer that may write it was committed
    /// since its last copy into the pages ([`Refill::Kept`]): a fill would lose that buffer's
    /// writes, which the pages lack, and the cache stays as at an equal generation without the
    /// flag. [`Refill::None`] where the use asks none, its block has no cache, or the cache
    /// holds another generation: an older one is filled whatever the flag, and a newer one was
    /// filled from the pages after a later lock.
    fn refill(&self, u: &RgfxOpSurfaceUse) -> Refill {
        if u.flags & RGFX_SURFACE_USE_REFILL == 0 {
            return Refill::None;
        }
        let block = u.block_offset;
        if self.will_hold(block).and_then(|(held, _)| held) != Some(u.cpu_gen) {
            return Refill::None;
        }
        let written = (self.by_block.get(&block)).is_some_and(|cache| cache.written)
            || (self.deferred.get(&block)).is_some_and(|q| q.iter().any(|d| d.since.written));
        if written { Refill::Kept } else { Refill::Fill }
    }

    /// The use `u` of a block with a cache, before command buffer `cb` runs: its count among the
    /// cache's users ([`Self::hold`]), `None` for a block with no cache; and what `cb` waits for
    /// of the cache ([`Self::follow`]). The cache is filled first where the use needs it
    /// ([`Self::needs_fill`]): at once where no command buffer begun and not finished uses it and
    /// no copy of it waits, else in the finish of the last command buffer begun before it that
    /// uses it ([`Self::defer_fill`]), the use waiting for it on the GPU.
    ///
    /// Where `decoded` gives the planes the buffer's decodes write whole of the block's surface
    /// ([`Reach::decoded`]), the first fill the cache owes is taken as met instead, where it is of
    /// the use's generation or a newer one and no device of the host wrote the pages since the
    /// make ([`Self::take_decoded`]): the use reads nothing of the cache, which the picture
    /// lands over. Where the buffer's work is `video` alone, which reads and writes the buffer,
    /// not the shapes' images, a shape's write the buffer lacks is copied into it first, as a
    /// shape's fill copies it ([`Self::writes_back_first`]); and so it is where a guest texture
    /// over the cache's buffer itself lives ([`SurfaceCache::unshaped_live`]), which the buffer's
    /// work may read it through. Where the buffer's video ops read or
    /// write the cache's buffer (`named`, [`Reach::named`]) and it lacks the pages, it takes them
    /// first, as a fill of the shapes makes it take them (the module doc, "Straight fills").
    fn before_one(
        &mut self,
        device: &P::Device,
        cb: &P::CommandBuffer,
        u: &RgfxOpSurfaceUse,
        (decoded, video, decodes, named): (Option<&[PagesPlane; 2]>, bool, bool, bool),
    ) -> (Option<Count>, RaiseResult<(bool, Option<u64>)>) {
        let block = u.block_offset;
        if let Some(planes) = decoded {
            self.take_decoded(block, u.cpu_gen, planes);
        }
        let Some((held, host)) = self.will_hold(block) else {
            return (None, Ok((false, None)));
        };
        let older = held.is_none_or(|held| u.cpu_gen > held);
        let host_wrote = self.watched.writes(block) > host;
        let refill = self.refill(u);
        if refill == Refill::Kept {
            self.counts.refills_kept += 1;
            // The CPU wrote the pages under the cache: a copy out moves all of its texels, as
            // before the record.
            if let Some(cache) = self.by_block.get_mut(&block) {
                cache.changed = Changed::All;
            }
        }
        let waits = self.pending(block, false) > 0 || self.deferring(block);
        // A fill asked and not made takes the pages into the buffer as it is made, its memory
        // made now.
        let takes_pages = named && self.lacks(block) && !self.fill_deferred(block);
        let mut filled = Ok(());
        if older || host_wrote || refill == Refill::Fill {
            if !older && host_wrote {
                self.counts.host_writes += 1;
            } else if !older {
                self.counts.refills += 1;
            }
            if waits {
                self.defer_fill(device, block, u.cpu_gen);
            } else {
                filled = self.fill(device, block, u.cpu_gen).map(|_| ());
            }
        } else if self.owes_shape_fill(block)
            || (video
                && !self.decodes_into_surface(block, decoded)
                && self.writes_back_first(block))
            || (self.unshaped_live(block) && self.writes_back_first(block))
            || takes_pages
        {
            self.counts.buffer_refills_named += u64::from(takes_pages);
            if waits {
                self.defer_shapes_fill(device, block);
            } else {
                filled = self.fill_shapes(device, block).map(|_| ());
            }
        }
        let count = self.hold(block, u.flags & RGFX_SURFACE_USE_WRITES != 0);
        self.touch_shapes(block);
        let follows = filled
            .and_then(|()| self.follow(cb, count, decodes))
            .and_then(|follows| self.home_in(cb, block).map(|()| follows));
        (Some(count), follows)
    }

    /// The block at `block`'s wide home, where it lacks texels its cache holds
    /// ([`WideHome::stale`]), takes them first in command buffer `cb`, after what `cb` waits for:
    /// the cache's texel rows copied into it, the bytes beside them left as the home holds them.
    /// A home over the pages takes them only while the cache holds a write the pages lack
    /// ([`SurfaceCache::written`]): a download since copied the cache into them, and a write of
    /// the host's devices since made the pages the newer.
    fn home_in(&mut self, cb: &P::CommandBuffer, block: u64) -> RaiseResult<()> {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Ok(());
        };
        let written = cache.holds_write();
        let Some(home) = cache.wide.as_mut().filter(|h| h.stale) else {
            return Ok(());
        };
        home.stale = false;
        if home.pages && !written {
            return Ok(());
        }
        match encode_home::<P>(cb, cache, Way::Out, self.fence.as_ref())? {
            Some(copied) if copied.recorded() => self.counts.wide_copies += 1,
            // Refused, the home lacks the texels still, and the command buffer fails (the module
            // doc, "Refused copies").
            Some(_) => {
                if let Some(home) = cache.wide.as_mut() {
                    home.stale = true;
                }
                self.failed = self.failed.max(Failure::Internal);
                copy_refused(format_args!(
                    "the IOSurface block at {block:#x}: a copy of its cache into its wide home"
                ));
            }
            None => {}
        }
        Ok(())
    }

    /// A command buffer's encoder, just ended in `cb`, may have written the surface at `block`
    /// through the textures over its wide home (`from_home`) or over its cache: the side it
    /// wrote is copied into the other in `cb`, its texel rows alone, so the encoders after it
    /// read the write through either, as Metal's do (the module doc, "Wider than the plane").
    /// Nothing where the block has no wide home. How the command buffer fails: with the
    /// internal error where the platform refused the copy (the module doc, "Refused copies"),
    /// a home it was to copy into lacking the cache's texels still.
    pub(crate) fn reconcile(
        &mut self,
        cb: &P::CommandBuffer,
        block: u64,
        from_home: bool,
    ) -> RaiseResult<Failure> {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Ok(Failure::None);
        };
        let Some(home) = cache.wide.as_mut() else {
            return Ok(Failure::None);
        };
        home.stale = false;
        let way = if from_home { Way::In } else { Way::Out };
        match encode_home::<P>(cb, cache, way, self.fence.as_ref())? {
            Some(copied) if copied.recorded() => self.counts.wide_copies += 1,
            Some(_) => {
                if let Some(home) = cache.wide.as_mut().filter(|_| !from_home) {
                    home.stale = true;
                }
                copy_refused(format_args!(
                    "the IOSurface block at {block:#x}: a copy between its cache and its wide home"
                ));
                return Ok(Failure::Internal);
            }
            None => {}
        }
        Ok(Failure::None)
    }

    /// The fence an encoder that may have written a laid-out cache or its wide home updates as it
    /// ends, made the first time one does: the copies between the caches and their homes wait
    /// for it ([`Self::reconcile`], [`Self::home_in`]), so they follow the writer's work whatever
    /// its resources' hazard tracking. A writer through Untracked textures orders its readers
    /// with fences of its own, which a copy the host adds between them does not wait for, and
    /// the device may run that copy beside the writer: oracle_surftex
    /// `alias.narrow-clear.wide.fence` on RADV read none of a render pass's writes through the
    /// other texture. The runtime keys a fence on its identity alone, waits across queues for
    /// an update on another, and keeps it past a recovery. `None` where the platform made no
    /// fence.
    pub(crate) fn writes_fence(&mut self, device: &P::Device) -> RaiseResult<Option<P::Fence>> {
        if self.fence.is_none() {
            self.fence = device.new_fence()?;
        }
        Ok(self.fence.as_ref().map(|f| f.clone_ref()))
    }

    /// The command buffer whose counts among the caches' users are `counts`, which ended with
    /// uses that may write the blocks `written`, wrote them in ways its walk did not see
    /// ([`Self::reconcile`]): through an argument buffer with no use named, or by a video op. A
    /// block among them with a wide home has its home copied into again by the next command
    /// buffer that uses it ([`Self::home_in`]). Where its work is `video` alone, its decodes wrote
    /// the buffer, which the shapes' images lack: every shape of the block owes a fill from it,
    /// made before what reads it next ([`Self::fill_shapes`]), from now or, where the buffer was
    /// counted after a deferred copy of the cache was asked, once that copy is made ([`Since`]).
    /// Else, where the block has one storage shape alone and the walk named none of its views
    /// (`named`, whose access the walk judged), the write is taken as its: it is dirty,
    /// and the other shapes of its plane owe a fill from the buffer, from now or once the copy is
    /// made ([`shapes::ShapeTable::take_unseen`], counted [`shapes::ShapeCounts::unseen_taken`]);
    /// with none or several, the write is no known shape's, counted
    /// ([`shapes::ShapeCounts::unseen`]).
    pub(crate) fn unseen_writes(
        &mut self,
        counts: &[Count],
        written: &[u64],
        video: bool,
        named: &[(u64, u64)],
    ) {
        for block in written {
            if let Some(home) = (self.by_block.get_mut(block)).and_then(|c| c.wide.as_mut()) {
                home.stale = true;
            }
            if !(self.by_block.get(block)).is_some_and(|c| c.shapes.iter().next().is_some()) {
                continue;
            }
            if !video {
                let storage: Vec<u64> = (self.by_block.get(block).into_iter())
                    .flat_map(|c| c.shapes.iter())
                    .filter(|s| s.key.storage)
                    .map(|s| s.id())
                    .collect();
                let [id] = storage[..] else {
                    self.counts.shapes.unseen += 1;
                    continue;
                };
                if named.contains(&(*block, id)) {
                    self.counts.shapes.unseen += 1;
                    continue;
                }
                self.counts.shapes.unseen_taken += 1;
                let number = counts.iter().find(|c| c.block == *block).map(|c| c.number);
                if let Some(since) = number.and_then(|number| self.since_mut(*block, number)) {
                    since.unseen.push(id);
                    since.written = true;
                } else if let Some(cache) = self.by_block.get_mut(block) {
                    cache.written |= cache.shapes.take_unseen(id);
                }
                continue;
            }
            // Where its decodes landed in the cache's surface, the plane shapes hold the picture
            // ([`exported`]); where they answered none, nothing was written.
            let landed = (self.by_block.get_mut(block))
                .map_or(Some(false), |c| exported::take_landed(&mut c.surface));
            let Some(landed) = landed else {
                continue;
            };
            let number = counts.iter().find(|c| c.block == *block).map(|c| c.number);
            if let Some(since) = number.and_then(|number| self.since_mut(*block, number)) {
                since.owed = true;
                since.planes = landed;
            } else if let Some(cache) = self.by_block.get_mut(block) {
                exported::owe_video(&mut cache.shapes, landed, &mut self.counts.shapes);
            }
        }
    }

    /// The command buffer whose counts among the caches' users are `counts` wrote the shapes
    /// `written` its walk saw, each by its block: each is dirty from now, or, where the buffer was
    /// counted after a deferred copy of the cache was asked, once that copy is made ([`Since`]),
    /// as the buffer's write follows it. A shape of a block it named no use of is dirty from now.
    /// The cache is written as a shape is, whatever its use named, so a download copies it out.
    fn shapes_written(&mut self, counts: &[Count], written: &[(u64, shapes::ShapeRef)]) {
        for (block, shape) in written {
            let number = counts.iter().find(|c| c.block == *block).map(|c| c.number);
            if let Some(since) = number.and_then(|number| self.since_mut(*block, number)) {
                since.dirty.push(shape.id());
                since.written = true;
            } else if let Some(cache) = self.by_block.get_mut(block) {
                cache.written |= cache.shapes.mark_dirty(shape.id());
            }
        }
    }

    /// The command buffer whose counts among the caches' users are `counts` named objects over
    /// the caches' buffers of the blocks `over` themselves ([`Uses::saw_over_cache`]): its work
    /// through them may have written any byte of a cache's buffer it may write, so the cache's
    /// record of its written bytes is whole from now, or, where the buffer was counted after a
    /// deferred copy of the cache was asked, once that copy is made ([`Since`]). A block it named
    /// no use of takes the same, as nothing says what its work did there; one it named only
    /// reads of keeps its record. Each such cache is marked named by a command of the guest's
    /// ([`BufferMemory::commanded`]), read or written.
    fn over_written(&mut self, counts: &[Count], over: &[u64]) {
        for block in over {
            if let Some(cache) = self.by_block.get_mut(block) {
                cache.memory.commanded = true;
            }
            let count = counts.iter().find(|c| c.block == *block);
            if count.is_some_and(|c| !c.writes) {
                continue;
            }
            if let Some(since) = count.and_then(|c| self.since_mut(*block, c.number)) {
                since.all = true;
            } else if let Some(cache) = self.by_block.get_mut(block) {
                cache.changed = Changed::All;
            }
        }
    }

    /// The shapes of the block at `block`'s cache that command buffers counted behind a deferred
    /// copy of it wrote, marked dirty once the copy is made ([`Since`]).
    fn dirty_since(&self, block: u64) -> Vec<u64> {
        (self.deferred.get(&block).into_iter().flatten())
            .flat_map(|d| d.since.dirty.iter().copied())
            .collect()
    }

    /// Whether [`Self::reconcile_shapes`] of the shapes `written` of the block at `block`'s cache
    /// copies a write through the cache's buffer: another shape of a written one's plane takes
    /// it, or a guest texture over the buffer itself lives, which reads it there, or the encoder
    /// may have written the buffer through one.
    fn reconciles_through_buffer(&self, block: u64, written: &[u64]) -> bool {
        let Some(cache) = self.by_block.get(&block) else {
            return false;
        };
        if cache.unshaped_live() {
            return true;
        }
        let since = self.dirty_since(block);
        written.iter().any(|&id| {
            let Some(key) = cache.shapes.iter().find(|s| s.id() == id).map(|s| s.key) else {
                return false;
            };
            (cache.shapes.iter()).any(|s| {
                s.id() != id
                    && s.key.same_plane(&key)
                    && (s.plane || s.referenced() || s.dirty || since.contains(&s.id()))
            })
        })
    }

    /// Whether a shape of `written`, each by its block, shares its plane with another shape of
    /// its cache that takes its write at the end of the encoder (rule 1,
    /// [`Self::reconcile_shapes`]): one a guest texture references or that holds a write of its
    /// own, as `dirty_since` names one too; or lies in a cache whose buffer takes it, as a guest
    /// texture over the buffer itself lives ([`SurfaceCache::unshaped_live`]).
    fn shares_plane(&self, written: &[(u64, shapes::ShapeRef)]) -> bool {
        written.iter().any(|(block, shape)| {
            let Some(cache) = self.by_block.get(block) else {
                return false;
            };
            if cache.unshaped_live() {
                return true;
            }
            let id = shape.id();
            let Some(key) = cache.shapes.iter().find(|s| s.id() == id).map(|s| s.key) else {
                return false;
            };
            let since = self.dirty_since(*block);
            (cache.shapes.iter()).any(|s| {
                s.id() != id
                    && s.key.same_plane(&key)
                    && (s.referenced() || s.dirty || since.contains(&s.id()))
            })
        })
    }

    /// The encoder just ended in `cb` may have written the shapes `written` of the block at
    /// `block`'s cache, in the order its walk last noted them (rule 1, [`shapes`]): each other
    /// shape of a written shape's plane takes the write in `cb`, after the writers' fence
    /// ([`Self::writes_fence`]), so the encoders after it read the write through any texture over
    /// the plane, as the Macs' next encoders read one made through another texture over the same
    /// memory (docs/graphics-kext/dgpu-oracle.md, Q37); an unreferenced one that holds no write
    /// of its own (not dirty, and marked dirty by no command buffer behind a deferred copy) is
    /// dropped instead. An encoder that may have written two shapes of one plane is refused
    /// ([`shapes::UNORDERED_WRITES`]), and the one noted last is taken as the plane's write.
    ///
    /// While a guest texture over the cache's buffer itself lives
    /// ([`SurfaceCache::unshaped_live`]), each written shape's whole extent goes into the buffer
    /// too, counted ([`shapes::ShapeCounts::unshaped_out`]), so the encoders after it read the
    /// write through that texture. Where the encoder may have written the buffer through one,
    /// over the bytes `over`, the shapes those bytes overlap take them from the buffer after the
    /// copies above, each that a guest texture references or that holds a write of its own,
    /// counted ([`shapes::ShapeCounts::unshaped_in`]); the others are dropped (the module doc of
    /// [`shapes`], "Textures over the buffer"). What goes, for the caller to let go of with the
    /// lock let go of.
    fn reconcile_shapes(
        &mut self,
        cb: &P::CommandBuffer,
        block: u64,
        (written, over): (&[u64], &[std::ops::Range<u64>]),
        failed: &mut Failure,
    ) -> RaiseResult<Vec<P::Texture>> {
        let since = self.dirty_since(block);
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Ok(Vec::new());
        };
        let to_buffer = cache.unshaped_live();
        let keys: Vec<(u64, ShapeKey)> = (written.iter())
            .filter_map(|&id| Some((id, cache.shapes.iter().find(|s| s.id() == id)?.key)))
            .collect();
        let mut gone = Vec::new();
        let mut done: Vec<ShapeKey> = Vec::new();
        // Each plane once, from its shape noted last.
        for (at, &(source, key)) in keys.iter().enumerate().rev() {
            if done.iter().any(|k| k.same_plane(&key)) {
                continue;
            }
            done.push(key);
            if keys[..at].iter().any(|(_, k)| k.same_plane(&key)) {
                self.counts.shapes.unordered += 1;
                reims_vgpu_vulkan::answer::count_kind(shapes::UNORDERED_WRITES);
                if !UNORDERED_LOGGED.swap(true, Ordering::Relaxed) {
                    log::warn!(
                        target: "reims_vgpu::graphics", kind:% = shapes::UNORDERED_WRITES;
                        "the IOSurface block at {block:#x}: an encoder may have written two \
                         textures of different shapes over its plane {}, whose writes the \
                         per-shape form cannot order; the one bound last is taken as the \
                         plane's write ({}; the rest are counted)",
                        key.plane,
                        shapes::UNORDERED_WRITES
                    );
                }
            }
            let others: Vec<(u64, bool)> = (cache.shapes.iter())
                .filter(|s| s.id() != source && s.key.same_plane(&key))
                .map(|s| {
                    let id = s.id();
                    (
                        id,
                        s.plane || s.referenced() || s.dirty || since.contains(&id),
                    )
                })
                .collect();
            let into: Vec<u64> = (others.iter()).filter(|o| o.1).map(|o| o.0).collect();
            // The source's overlap goes into the buffer on the way: within its extent, or the
            // whole of it while a texture over the buffer lives. Where the platform refuses the
            // buffer's memory, no copy is made, and `failed` fails the command buffer with
            // OutOfMemory (the module doc, "Deferred memory"); where it refuses a command of the
            // copy, with the internal error ("Refused copies").
            let through = !into.is_empty() || to_buffer;
            if through && !cache.copy_through(MemoryFor::Reconcile) {
                *failed = Failure::OutOfMemory;
            } else {
                if through {
                    cache.changed.add(key.span());
                }
                let copied = shapes::copy_overlaps::<P>(
                    cb,
                    &cache.device,
                    &cache.shapes,
                    (source, &into, to_buffer),
                    self.fence.as_ref(),
                    &mut self.counts.shapes,
                )?;
                if to_buffer && copied.recorded() {
                    self.counts.shapes.unshaped_out += 1;
                }
                if !copied.recorded() {
                    *failed = (*failed).max(Failure::Internal);
                    copy_refused(format_args!(
                        "the IOSurface block at {block:#x}: a write's copy into the other shapes \
                         of its plane"
                    ));
                }
            }
            for (id, _) in others.iter().filter(|o| !o.1) {
                let Some(shape) = cache.shapes.take_id(*id) else {
                    continue;
                };
                self.cache_bytes = self.cache_bytes.saturating_sub(shape.bytes);
                let counts = &mut self.counts.shapes;
                counts.dropped += 1;
                counts.dropped_bytes += shape.bytes;
                counts.overlap_dropped += 1;
                gone.extend(shape.into_images());
            }
        }
        if !over.is_empty() {
            gone.extend(self.take_unshaped_write(cb, block, over, &since, failed)?);
        }
        Ok(gone)
    }

    /// An encoder just ended in `cb` may have written the bytes `over` of the block at `block`'s
    /// cache's buffer through guest textures over the buffer itself: each shape that overlaps
    /// them and that a guest texture references, or that holds a write of its own (dirty, or
    /// marked dirty by a command buffer behind a deferred copy, `since`), or that is a plane
    /// shape, takes the buffer's bytes in `cb`, after the writers' fence ([`Self::writes_fence`]),
    /// so the encoders after it read the write through any texture over the plane; the other
    /// shapes that overlap them go. Every write a shape held is in the buffer by then: the
    /// buffer's begin copied the dirty shapes into it ([`Self::before_one`]), and each encoder's
    /// end before it the shapes it wrote ([`Self::reconcile_shapes`]). Where the platform refused
    /// the buffer's memory or the copy, `failed` fails the command buffer with OutOfMemory or the
    /// internal error (the module doc, "Deferred memory" and "Refused copies"), and the shapes owe
    /// a fill from the buffer. What goes, for the caller to let go of with the lock let go of.
    fn take_unshaped_write(
        &mut self,
        cb: &P::CommandBuffer,
        block: u64,
        over: &[std::ops::Range<u64>],
        since: &[u64],
        failed: &mut Failure,
    ) -> RaiseResult<Vec<P::Texture>> {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Ok(Vec::new());
        };
        let overlaps = |key: &ShapeKey| {
            let span = key.span();
            over.iter()
                .any(|o| o.start < span.end && span.start < o.end)
        };
        let keep = |s: &shapes::Shape<P::Texture>| {
            s.plane || s.referenced() || s.dirty || since.contains(&s.id())
        };
        let taking: Vec<u64> = (cache.shapes.iter())
            .filter(|s| overlaps(&s.key) && keep(s))
            .map(|s| s.id())
            .collect();
        if !taking.is_empty() && !cache.copy_through(MemoryFor::Reconcile) {
            *failed = Failure::OutOfMemory;
            for shape in (cache.shapes.iter_mut()).filter(|s| taking.contains(&s.id())) {
                shape.owed = true;
                shape.clean();
            }
        } else if !taking.is_empty() {
            let copied = shapes::fill_after::<P>(
                cb,
                &cache.device,
                &mut cache.shapes,
                |s| taking.contains(&s.id()),
                self.fence.as_ref(),
                &mut self.counts.shapes,
            )?;
            self.counts.shapes.unshaped_in += taking.len() as u64;
            if !copied.recorded() {
                *failed = (*failed).max(Failure::Internal);
                for shape in (cache.shapes.iter_mut()).filter(|s| taking.contains(&s.id())) {
                    shape.owed = true;
                    shape.clean();
                }
                copy_refused(format_args!(
                    "the IOSurface block at {block:#x}: a write through a texture over its \
                     cache's buffer, copied into its shapes"
                ));
            }
        }
        let dropping: Vec<u64> = (cache.shapes.iter())
            .filter(|s| overlaps(&s.key) && !keep(s))
            .map(|s| s.id())
            .collect();
        let mut gone = Vec::new();
        for id in dropping {
            let Some(shape) = cache.shapes.take_id(id) else {
                continue;
            };
            self.cache_bytes = self.cache_bytes.saturating_sub(shape.bytes);
            let counts = &mut self.counts.shapes;
            counts.dropped += 1;
            counts.dropped_bytes += shape.bytes;
            counts.overlap_dropped += 1;
            gone.extend(shape.into_images());
        }
        Ok(gone)
    }

    /// The shape `key` of the block at `block`'s cache, where the cache holds it: a reference to
    /// it and its image. `None` where the block has no cache; `Some(None)` where it holds no such
    /// shape.
    fn find_shape(&mut self, block: u64, key: &ShapeKey) -> Option<Option<Held<P::Texture>>> {
        let now = self.tick_shapes();
        let cache = self.by_block.get_mut(&block)?;
        let found = cache.shapes.find(key, now);
        if let Some((_, shape)) = &found {
            self.counts.shapes.found += 1;
            if shape.promoted() {
                reims_vgpu_vulkan::answer::count_kind(shapes::PROMOTED_MAKES);
            }
        }
        Some(found.map(|(reference, shape)| (reference, shape.image.clone_ref())))
    }

    /// Adds the shape `key` of the block at `block`'s cache, its image `image` made with the lock
    /// let go of, the platform's own image which it cleared at its make where `cleared`
    /// ([`shapes::Shape::cleared`]), where the cache holds no such shape yet: it owes its fill
    /// from the buffer, made before the next command buffer that uses the block runs
    /// ([`Self::fill_shapes`]). Then the
    /// shapes past the bound and the caches' budget go ([`Self::sweep_shapes`]). A shape made
    /// over a plane holding one of the other kind, plain or storage, is counted
    /// ([`ShapeCounts::order_case`]). A reference to the shape and its image, `None` where the
    /// block has no cache; and what goes, `image` among it where the cache held the shape
    /// already, for the caller to let go of with the lock let go of.
    fn add_shape(
        &mut self,
        block: u64,
        key: ShapeKey,
        image: P::Texture,
        cleared: bool,
    ) -> (Option<Held<P::Texture>>, Vec<P::Texture>) {
        match self.find_shape(block, &key) {
            None => return (None, vec![image]),
            Some(Some(found)) => return (Some(found), vec![image]),
            Some(None) => {}
        }
        let Some(cache) = self.by_block.get_mut(&block) else {
            return (None, vec![image]);
        };
        let made = image.clone_ref();
        let order_case = cache.shapes.holds_other_kind(&key);
        let (reference, again) = match cleared {
            true => (cache.shapes).insert_cleared(key, image, true, self.shape_clock),
            false => cache.shapes.insert(key, image, true, self.shape_clock),
        };
        let bytes = key.bytes();
        self.counts.shapes.made += 1;
        self.counts.shapes.made_bytes += bytes;
        self.counts.shapes.again += u64::from(again != shapes::Again::No);
        self.counts.shapes.aged_again += u64::from(again == shapes::Again::Aged);
        if order_case {
            self.counts.shapes.order_case += 1;
            reims_vgpu_vulkan::answer::count_kind(shapes::ORDER_CASE);
            if !ORDER_CASE_LOGGED.swap(true, Ordering::Relaxed) {
                log::info!(
                    target: "reims_vgpu::graphics", kind:% = shapes::ORDER_CASE;
                    "the IOSurface block at {block:#x}: a {} shape made over its plane {}, which \
                     holds a {} one; rule 1 keeps the two current ({}; the rest are counted)",
                    if key.storage { "storage" } else { "plain" },
                    key.plane,
                    if key.storage { "plain" } else { "storage" },
                    shapes::ORDER_CASE
                );
            }
        }
        self.hold_bytes(bytes);
        let gone = self.sweep_shapes(block);
        self.note_shape_bound();
        (Some((reference, made)), gone)
    }

    /// Asks the promotion of the plain shape of the block at `block`'s cache beside the storage
    /// shape of `key`, a storage shape's, where the cache holds both ([`shapes`]' "Promotion"):
    /// made now where the cache is idle ([`Self::promote_ready`]), else owed, counted; none while
    /// the process records (`reims_vgpu_vulkan::recorder`), whose stream holds no retarget, so
    /// the two shapes stay, rule 1 keeping them current as it records, counted
    /// ([`shapes::PROMOTIONS_UNRECORDED`]).
    fn ask_promotion(&mut self, device: &P::Device, block: u64, key: ShapeKey) {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return;
        };
        if cache.shapes.promotable(&key).is_none() {
            return;
        }
        if reims_vgpu_vulkan::recorder::on() {
            self.counts.shapes.promotions_unrecorded += 1;
            reims_vgpu_vulkan::answer::count_kind(shapes::PROMOTIONS_UNRECORDED);
            return;
        }
        let asked = !cache.promote.iter().any(|(owed, _)| *owed == key);
        if asked {
            let now = self.shape_now.as_ref().map_or(0, |now| now().as_nanos());
            if let Some(cache) = self.by_block.get_mut(&block) {
                cache.promote.push((key, now));
            }
        }
        self.promote_ready(device, block);
        let owed = (self.by_block.get(&block))
            .is_some_and(|cache| cache.promote.iter().any(|(owed, _)| *owed == key));
        if asked && owed {
            self.counts.shapes.promotions_owed += 1;
            reims_vgpu_vulkan::answer::count_kind(shapes::PROMOTIONS_OWED);
        }
    }

    /// Whether a promotion of the block at `block`'s cache is owed ([`Self::ask_promotion`]).
    fn promotion_owed(&self, block: u64) -> bool {
        (self.by_block.get(&block)).is_some_and(|cache| !cache.promote.is_empty())
    }

    /// Whether the block at `block`'s cache is idle for a promotion ([`shapes`]' "Promotion"):
    /// no command buffer begun and not finished uses it, no copy of it is deferred, and each
    /// committed one that used it has ended on the GPU. Else what keeps it, where that is a
    /// committed one alone: its queue's end event and the value it ends at.
    fn promotion_idle(&mut self, block: u64) -> Result<(), Option<(P::SharedEvent, u64)>> {
        if self.pending(block, false) > 0 || self.deferring(block) {
            return Err(None);
        }
        match self.unended(block, false, 0, u64::MAX) {
            None => Ok(()),
            Some((_, event, value, _)) => Err(Some((event, value))),
        }
    }

    /// Makes the promotions the block at `block`'s cache owes where it is idle
    /// ([`Self::promotion_idle`]), each of a plain shape it still holds beside its storage shape.
    fn promote_ready(&mut self, device: &P::Device, block: u64) {
        if !self.promotion_owed(block) || self.promotion_idle(block).is_err() {
            return;
        }
        let keys = match self.by_block.get_mut(&block) {
            Some(cache) => std::mem::take(&mut cache.promote),
            None => return,
        };
        let now = self.shape_now.as_ref().map_or(0, |now| now().as_nanos());
        for (key, asked) in keys {
            let held = (self.by_block.get(&block)).and_then(|c| c.shapes.promotable(&key));
            let Some((plain, storage)) = held else {
                continue;
            };
            if !self.promote(device, block, (plain, storage), &key) {
                continue;
            }
            // How long it was owed: none where it was made at its ask.
            let owed = now.saturating_sub(asked);
            let counts = &mut self.counts.shapes;
            counts.promotion_owed_ns += owed;
            let rise = owed.saturating_sub(counts.promotion_owed_most_ns);
            counts.promotion_owed_most_ns += rise;
            reims_vgpu_vulkan::answer::count_kind_by(shapes::PROMOTION_OWED_NS, owed);
            reims_vgpu_vulkan::answer::count_kind_by(shapes::PROMOTION_OWED_NS_MOST, rise);
        }
    }

    /// The plain images the block at `block`'s cache holds since their promotion that no texture
    /// made over them before it references any more ([`ShapeTable::let_go_of_held`]): their bytes
    /// leave the caches', counted; the images, for the caller to let go of with the lock let go
    /// of.
    fn let_go_of_held(&mut self, block: u64) -> Vec<P::Texture> {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Vec::new();
        };
        let held = cache.shapes.let_go_of_held();
        let mut gone = Vec::with_capacity(held.len());
        for (image, bytes) in held {
            self.cache_bytes = self.cache_bytes.saturating_sub(bytes);
            self.counts.shapes.promoted_let_go += 1;
            self.counts.shapes.promoted_let_go_bytes += bytes;
            gone.push(image);
        }
        gone
    }

    /// Promotes the plain shape `plain` of the block at `block`'s cache into the storage shape
    /// `storage` of its extent `key` ([`shapes`]' "Promotion"), the cache idle: the plain image
    /// copied into the storage image where the storage shape owes its fill and the plain one
    /// does not ([`Self::copy_promoted`]), the plain image's views made the storage image's,
    /// and the plain shape taken out, its references the storage shape's and its image held by
    /// the storage shape, its bytes still the caches', until no texture made over it before now
    /// lives ([`ShapeTable::promote`], [`Self::let_go_of_held`]), its extent kept as promoted.
    /// Whether it was made: not where the platform refused the copy or the retarget, counted,
    /// both shapes left: a storage shape the copy reached owes its fill still, which takes the
    /// plain shape's write through the buffer.
    fn promote(
        &mut self,
        device: &P::Device,
        block: u64,
        (plain, storage): (u64, u64),
        key: &ShapeKey,
    ) -> bool {
        let Some(cache) = self.by_block.get(&block) else {
            return false;
        };
        let Some((from, onto, copy)) = cache.shapes.promoting(plain, storage) else {
            return false;
        };
        let (from, onto) = (from.clone_ref(), onto.clone_ref());
        let copied = !copy
            || matches!(
                self.copy_promoted(device, block, (&from, &onto), key),
                Ok(true)
            );
        if !copied || from.retarget_views(&onto).is_none() {
            self.counts.shapes.promotions_refused += 1;
            reims_vgpu_vulkan::answer::count_kind(shapes::PROMOTIONS_REFUSED);
            if !PROMOTION_REFUSED_LOGGED.swap(true, Ordering::Relaxed) {
                log::info!(
                    target: "reims_vgpu::graphics", kind:% = shapes::PROMOTIONS_REFUSED;
                    "the IOSurface block at {block:#x}: the platform refused a plain shape's \
                     promotion over plane {} ({}); rule 1 keeps both shapes current ({}; the \
                     rest are counted)",
                    key.plane,
                    if copied { "the views' retarget" } else { "the copy of its image" },
                    shapes::PROMOTIONS_REFUSED
                );
            }
            return false;
        }
        let Some(cache) = self.by_block.get_mut(&block) else {
            return false;
        };
        if cache.shapes.promote(plain, storage, copy).is_none() {
            return false;
        }
        cache.promoted.retain(|k| k != key);
        if cache.promoted.len() == shapes::PROMOTED_KEPT {
            cache.promoted.pop_front();
        }
        cache.promoted.push_back(*key);
        let counts = &mut self.counts.shapes;
        counts.promotions += 1;
        reims_vgpu_vulkan::answer::count_kind(shapes::PROMOTIONS);
        if copy {
            counts.promotion_bytes += key.bytes();
            reims_vgpu_vulkan::answer::count_kind_by(shapes::PROMOTION_BYTES, key.bytes());
        }
        true
    }

    /// Copies `from`, a plain shape's image of the block at `block`'s cache, into `onto`, the
    /// storage shape's of its extent `key`, at its promotion ([`Self::promote`]): on the
    /// transfer queue as a fill of the shapes is ([`Self::fill_shapes`]), after the cache's
    /// users, its value the cache's last fill, which every later use waits for on the GPU.
    /// Whether it was recorded.
    fn copy_promoted(
        &mut self,
        device: &P::Device,
        block: u64,
        (from, onto): (&P::Texture, &P::Texture),
        key: &ShapeKey,
    ) -> RaiseResult<bool> {
        use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
        if !self.make_transfer(device)? {
            return Ok(false);
        }
        let (Some(transfer), Some(cache)) = (self.transfer.as_mut(), self.by_block.get_mut(&block))
        else {
            return Ok(false);
        };
        let Some(cb) = transfer.queue.command_buffer(ON)? else {
            return Ok(false);
        };
        wait_for_users::<P>(&cb, &self.ends, cache)?;
        let Some(blit) = cb.blit_encoder(ON)? else {
            return Ok(false);
        };
        let mut whole = blit.encode(
            ON,
            BlitCmd::CopyTextureRegion {
                source_texture: from,
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::default(),
                source_size: MtlSize::new(key.width, key.height, 1),
                destination_texture: onto,
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::default(),
            },
        )?;
        fold(&mut whole, blit.encode(ON, BlitCmd::EndEncoding)?);
        if !whole.recorded() {
            return Ok(false);
        }
        transfer.signalled += 1;
        let value = transfer.signalled;
        cb.encode_signal(Some(EventRef::Event(&transfer.event)), value)?;
        let fills = Arc::clone(&transfer.fills);
        cb.add_completion_seen_handler(
            ON,
            Box::new(move |_: CompletedInfo| fills.finished(value)),
        )?;
        self.owed_commits.push(cb);
        cache.filled_at = value;
        cache.users.clear();
        Ok(true)
    }

    /// Whether a plain texture of the shape `key` over the block at `block`'s cache takes the
    /// storage shape of its extent at its make, the cache having promoted a plain shape of it
    /// ([`shapes`]' "Promotion"): counted where it does.
    fn promoted_at_make(&mut self, block: u64, key: &ShapeKey) -> bool {
        let storage = key.as_storage();
        let promoted = !key.storage
            && (self.by_block.get(&block)).is_some_and(|c| c.promoted.contains(&storage));
        if promoted {
            self.counts.shapes.promoted_at_make += 1;
            reims_vgpu_vulkan::answer::count_kind(shapes::PROMOTED_AT_MAKE);
        }
        promoted
    }

    /// Whether the shape numbered `id` of the block at `block`'s cache owes its fill; `None` where
    /// the cache holds no such shape.
    fn shape_owes(&self, block: u64, id: u64) -> Option<bool> {
        let cache = self.by_block.get(&block)?;
        (cache.shapes.iter()).find(|s| s.id() == id).map(|s| s.owed)
    }

    /// Takes the shape numbered `id` out of the block at `block`'s cache as though it was never
    /// made ([`Caches::placed_shape`]), its bytes out of the caches' and its make out of the
    /// counts: its image, for the caller to let go of with the lock let go of.
    fn unmake_shape(&mut self, block: u64, id: u64) -> Option<P::Texture> {
        let shape = self.by_block.get_mut(&block)?.shapes.take_id(id)?;
        self.cache_bytes = self.cache_bytes.saturating_sub(shape.bytes);
        let counts = &mut self.counts.shapes;
        counts.made = counts.made.saturating_sub(1);
        counts.made_bytes = counts.made_bytes.saturating_sub(shape.bytes);
        Some(shape.image)
    }

    /// The shapes that go: in the per-shape form every block's unreferenced ones unused for
    /// [`shapes::UNREFERENCED_FOR`] ([`Self::age_shapes`]), then the block at `block`'s past the
    /// bound ([`ShapeTable::sweep`]), then, past the caches' budget, the unreferenced ones of any
    /// block least recently used first, until the caches hold no more than the budget or no
    /// unreferenced shape is left. A dirty one stays until a copy out of
    /// its cache writes it back (rule 3). Their images, and the block's plain images promoted that
    /// no texture made over them before their promotion references any more
    /// ([`Self::let_go_of_held`]), for the caller to let go of with the lock let go of.
    fn sweep_shapes(&mut self, block: u64) -> Vec<P::Texture> {
        let held = self.let_go_of_held(block);
        let mut gone = self.age_shapes();
        let counts = &mut self.counts.shapes;
        if let Some(cache) = self.by_block.get_mut(&block) {
            gone.extend(cache.shapes.sweep(counts));
        }
        let swept: u64 = gone.iter().map(|shape| shape.bytes).sum();
        self.cache_bytes = self.cache_bytes.saturating_sub(swept);
        // Each shape the budget trims gives its bytes back at once, so the trims stop as soon as
        // the caches fit.
        while let Some(budget) = self.cache_budget
            && self.cache_bytes > budget
        {
            let oldest = (self.by_block.iter())
                .filter_map(|(&at, c)| Some((c.shapes.oldest_unreferenced()?, at)))
                .min();
            let Some(((_, id), at)) = oldest else {
                break;
            };
            let Some(shape) = (self.by_block.get_mut(&at)).and_then(|c| c.shapes.take_id(id))
            else {
                break;
            };
            self.cache_bytes = self.cache_bytes.saturating_sub(shape.bytes);
            gone.push(shape);
        }
        for shape in &gone {
            self.counts.shapes.dropped += 1;
            self.counts.shapes.dropped_bytes += shape.bytes;
        }
        (gone.into_iter().flat_map(shapes::Shape::into_images))
            .chain(held)
            .collect()
    }

    /// The block at `block`'s wide home's buffer, and whether it lies over the pages (for the
    /// tests).
    #[cfg(test)]
    pub(crate) fn wide_buffer(&self, block: u64) -> Option<(&P::Buffer, bool)> {
        let home = self.by_block.get(&block)?.wide.as_ref()?;
        Some((&home.buffer, home.pages))
    }

    /// The block at `block`'s wide home (the module doc, "Wider than the plane"), made where it
    /// has none: the cache's buffer over the pages' view, the view made now for a cache that
    /// copies by the pages' runs, which copies through it from then on, as a copy by runs the
    /// platform refuses does; else a Private stand-in of the surface's bytes, made as zeros.
    /// The buffer, and whether it lies over the pages; `None` where the block has no cache laid
    /// out at the GPU's pitch, or the platform made no stand-in.
    pub(crate) fn wide_home(
        &mut self,
        device: &P::Device,
        block: u64,
    ) -> RaiseResult<Option<(P::Buffer, bool)>> {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Ok(None);
        };
        if cache.repitched.is_none() {
            return Ok(None);
        }
        if let Some(home) = &cache.wide {
            return Ok(Some((home.buffer.clone_ref(), home.pages)));
        }
        if let Some(CachePages::Runs { unmade, .. }) = &cache.pages {
            match imported(unmade, device)? {
                Ok(import) => {
                    log::info!(
                        target: "reims_vgpu::graphics",
                        "the IOSurface block at {block:#x}: a texture passes its plane's texels in \
                         its device cache laid out at the GPU's pitch; it lies over a view of the \
                         pages, made now, which the cache copies through from now on"
                    );
                    cache.pages = Some(CachePages::View(import));
                }
                Err(why) => log::warn!(
                    target: "reims_vgpu::graphics", kind:? = why;
                    "the IOSurface block at {block:#x}: no view of its pages was made for a \
                     texture past its plane's texels ({why:?})"
                ),
            }
        }
        let home: WideHome<P> = match &cache.pages {
            Some(CachePages::View(pages)) => WideHome {
                buffer: pages.clone_ref(),
                pages: true,
                stale: cache.written,
            },
            _ => {
                let Some(buffer) =
                    device.new_buffer_of_length(ON, cache.length, STORAGE_PRIVATE)?
                else {
                    return Ok(None);
                };
                log::warn!(
                    target: "reims_vgpu::graphics",
                    "the IOSurface block at {block:#x}: a texture passes its plane's texels in its \
                     device cache laid out at the GPU's pitch, and the block has no view of its \
                     pages; it lies over a stand-in of the surface's layout, whose bytes beside \
                     the texels are its own, zeros at first, as an x86 Mac's GPU keeps them"
                );
                self.counts.wide_stand_ins += 1;
                WideHome {
                    buffer,
                    pages: false,
                    stale: true,
                }
            }
        };
        let answer = (home.buffer.clone_ref(), home.pages);
        cache.wide = Some(home);
        self.counts.wide_homes += 1;
        Ok(Some(answer))
    }

    /// The first fill the block at `block`'s cache owes taken as met by a decode that writes the
    /// whole of `planes`, the surface's two (the module doc, "Fill"), named by a use of CPU
    /// generation `generation`: where the fill owed is of that generation or a newer one, and no
    /// device of the host wrote the pages since the make. The cache holds that generation, its
    /// zeros until the picture lands ([`SurfaceCache::zeros`]), and copies into the pages only
    /// the planes' rows where the kext gave no layout ([`SurfaceCache::texels`]). Where the cache
    /// has its surface, its plane shapes' fills are taken as met too, as the picture lands over
    /// them (`exported::take_plane_fills`).
    fn take_decoded(&mut self, block: u64, generation: u64, planes: &[PagesPlane; 2]) {
        let host = self.watched.writes(block);
        let Some(cache) = self.by_block.get_mut(&block) else {
            return;
        };
        let Some(owed) = cache.first_fill.filter(|&owed| generation <= owed) else {
            return;
        };
        if host > cache.host_read {
            return;
        }
        cache.generation = Some(owed);
        cache.first_fill = None;
        cache.owner = None;
        cache.zeros = true;
        exported::take_plane_fills(&cache.surface, &mut cache.shapes, &mut self.counts.shapes);
        if cache.texels.is_none() {
            cache.texels = Some(texel_spans(planes));
            cache.planes = planes.len();
            cache.layout = Some(planes.to_vec());
        }
        self.owed.remove(&block);
        self.counts.decode_firsts += 1;
    }

    /// The use `count` of the block's cache, just counted, before command buffer `cb` runs: a use
    /// that may write the cache marks it written, for the copy out that follows (the cache's own
    /// mark, or the deferred copy's before it, [`Since`]), and waits on the GPU for an early copy
    /// still reading the cache. `cb` waits on the GPU for the cache's last fill not yet done, and
    /// for the last deferred copy of the cache the use follows: the last fill, which it reads,
    /// and, where it may write the cache, the last copy out too, which must not copy its write.
    /// It waits for that copy on the cache's event, which [`Caches::before_answering`] gave the cache
    /// before counting the use, or, where the platform made none, waited for the copy instead.
    /// Where `cb` holds `video` work, a use that may write the cache makes any of its bytes differ
    /// from the pages from then on ([`SurfaceCache::changed`]): a decode writes the buffer
    /// itself, not a shape's image. Whether `cb` waits on the GPU for a copy of the cache; and
    /// the number of the deferred copy it follows ([`SurfaceCache::asked`]).
    fn follow(
        &mut self,
        cb: &P::CommandBuffer,
        count: Count,
        video: bool,
    ) -> RaiseResult<(bool, Option<u64>)> {
        let block = count.block;
        if count.writes {
            match self.since_mut(block, count.number) {
                Some(since) => {
                    since.written = true;
                    since.writes = since.writes.saturating_add(1);
                    since.all |= video;
                }
                None => {
                    if let Some(cache) = self.by_block.get_mut(&block) {
                        cache.written = true;
                        cache.read_back.writes = cache.read_back.writes.saturating_add(1);
                        if video {
                            cache.changed = Changed::All;
                        }
                    }
                }
            }
            if let Some(cache) = self.by_block.get_mut(&block) {
                let read_back = &mut cache.read_back;
                // An early copy that no download followed: the surface no longer reads back.
                if std::mem::take(&mut read_back.unread) {
                    read_back.on = false;
                    self.counts.early_unread += 1;
                }
                // An early copy still reading the cache: the write waits for it on the GPU, as for
                // a buffer of another queue (a decode, whose picture lands off the buffer, waits
                // for it on the CPU, [`Caches::wait_copied_out`]).
                if let Some(copy) = &read_back.copy
                    && !copy.landing.landed()
                    && let Some((event, _)) = self.ends.get(&copy.queue)
                {
                    cb.encode_wait(Some(EventRef::Shared(event)), copy.value)?;
                }
                // So does a copy into the pages on the transfer queue, asked before the write:
                // the pages take the cache as it was then.
                if let Some(out) = &cache.out
                    && !out.landing.landed()
                    && let Some(t) = &self.transfer
                {
                    out.wait(cb, &t.event)?;
                }
            }
        }
        let follows = (self.deferred.get(&block))
            .and_then(|q| match count.writes {
                true => q.back(),
                false => q
                    .iter()
                    .rev()
                    .find(|d| matches!(d.copy, Asked::Fill { .. })),
            })
            .map(|d| d.number);
        let mut waits = false;
        if let Some(number) = follows
            && let Some(event) = (self.by_block.get(&block)).and_then(|c| c.event.as_ref())
        {
            cb.encode_wait(Some(EventRef::Shared(event)), number)?;
            waits = true;
        }
        waits |= self.wait_last_fill(cb, block)?;
        Ok((waits, follows))
    }

    /// Has `cb` wait on the GPU for the block at `block`'s last fill made, where it is not yet
    /// done; whether it waits.
    fn wait_last_fill(&self, cb: &P::CommandBuffer, block: u64) -> RaiseResult<bool> {
        if let (Some(t), Some(cache)) = (&self.transfer, self.by_block.get(&block))
            && !t.fills.reached(cache.filled_at)
        {
            cb.encode_wait(Some(EventRef::Event(&t.event)), cache.filled_at)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Whether the use `u` follows a copy of its block's cache that waits for command buffers
    /// begun before it ([`Self::follow`]): a fill it needs that must wait so, or a deferred copy
    /// asked before it.
    fn follows_deferred(&self, u: &RgfxOpSurfaceUse) -> bool {
        let block = u.block_offset;
        let writes = u.flags & RGFX_SURFACE_USE_WRITES != 0;
        let asked = (self.deferred.get(&block))
            .is_some_and(|q| writes || q.iter().any(|d| matches!(d.copy, Asked::Fill { .. })));
        asked || (self.needs_fill(u) && (self.pending(block, false) > 0 || self.deferring(block)))
    }

    /// Whether the use `u` waits on the GPU for no copy of its block's cache where it is begun
    /// now ([`Self::before_one`]): the block has no cache, or its cache needs no fill for it,
    /// no copy of it asked and not made is one it follows, and its last fill is done. `None`
    /// where the lock of the pages' watch is busy: a doorbell's thread tries it
    /// ([`Caches::waits_for_nothing`]).
    fn waits_for_nothing(&self, u: &RgfxOpSurfaceUse) -> Option<bool> {
        let block = u.block_offset;
        let (Some(cache), Some((held, host))) = (self.by_block.get(&block), self.will_hold(block))
        else {
            return Some(true);
        };
        let host_writes = self.watched.try_writes(block)?;
        let fills = held.is_none_or(|held| u.cpu_gen > held)
            || host_writes > host
            || self.refill(u) == Refill::Fill
            || self.owes_shape_fill(block);
        let writes = u.flags & RGFX_SURFACE_USE_WRITES != 0;
        let follows = (self.deferred.get(&block))
            .is_some_and(|q| writes || q.iter().any(|d| matches!(d.copy, Asked::Fill { .. })));
        let filled = (self.transfer.as_ref()).is_none_or(|t| t.fills.reached(cache.filled_at));
        Some(!fills && !follows && filled)
    }

    /// Whether the block at `block`'s cache has its event, which the command buffers that follow
    /// a deferred copy of it wait on ([`SurfaceCache::event`]).
    fn has_event(&self, block: u64) -> bool {
        (self.by_block.get(&block)).is_some_and(|c| c.event.is_some())
    }

    /// The block at `block`'s cache takes `event`, made with no lock held, where it has none: set
    /// on the CPU to the number of the last of its deferred copies made, whose signals no event
    /// took, and held by each deferred copy asked of it; `event` back where it has one, or no
    /// cache, for the caller to let go of with no lock held.
    fn give_event(&mut self, block: u64, event: P::SharedEvent) -> Option<P::SharedEvent> {
        let cache = self.by_block.get_mut(&block)?;
        if cache.event.is_some() {
            return Some(event);
        }
        if let Err(raise) = event.set_signaled_value(cache.made) {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "the IOSurface block at {block:#x}: the platform raised at the set of its device \
                 cache's new event ({raise:?}); its deferred copies are waited for on the CPU"
            );
            return Some(event);
        }
        for d in self.deferred.get_mut(&block).into_iter().flatten() {
            if d.event.is_none() {
                d.event = Some(event.clone_ref());
            }
        }
        cache.event = Some(event);
        None
    }

    /// The number of the last deferred copy of the block at `block`'s cache made; `u64::MAX` for
    /// a block with no cache, whose copies are all done with.
    fn made_through(&self, block: u64) -> u64 {
        self.by_block.get(&block).map_or(u64::MAX, |c| c.made)
    }

    /// How many command buffers begun and not finished use the block at `block`'s cache; where
    /// `writers`, only those that may write it.
    fn pending(&self, block: u64, writers: bool) -> usize {
        (self.pending.get(&block)).map_or(0, |u| match writers {
            true => u.writers.len(),
            false => u.all.len(),
        })
    }

    /// Whether a command buffer begun and not finished, counted below `upto`, uses the block at
    /// `block`'s cache; where `writers`, one that may write it.
    fn pending_below(&self, block: u64, upto: u64, writers: bool) -> bool {
        let oldest = (self.pending.get(&block)).and_then(|u| match writers {
            true => u.writers.first(),
            false => u.all.first(),
        });
        oldest.is_some_and(|&number| number < upto)
    }

    /// Counts a command buffer's use of the block at `block`'s cache among those begun and not
    /// finished, where it may write it as a writer too, under a number of its own: its count.
    fn hold(&mut self, block: u64, writes: bool) -> Count {
        let number = self.next_user;
        self.next_user += 1;
        (self.unlocked.counted).store(self.next_user, Ordering::Release);
        let users = self.pending.entry(block).or_default();
        users.all.insert(number);
        if writes {
            users.writers.insert(number);
        }
        Count {
            block,
            number,
            writes,
        }
    }

    /// Whether a copy of the block at `block`'s cache waits for command buffers begun before it.
    fn deferring(&self, block: u64) -> bool {
        self.deferred.contains_key(&block)
    }

    /// What the uses of the block at `block`'s cache counted under `number` did to it while the
    /// deferred copy asked before it waits ([`Since`]): the last one asked at or below
    /// `number`'s; `None` where none was, and the use's are the cache's own.
    fn since_mut(&mut self, block: u64, number: u64) -> Option<&mut Since> {
        (self.deferred.get_mut(&block)?.iter_mut().rev())
            .find(|d| d.upto <= number)
            .map(|d| &mut d.since)
    }

    /// [`Self::since_mut`] is `Some`.
    fn behind_deferred(&self, block: u64, number: u64) -> bool {
        (self.deferred.get(&block)).is_some_and(|q| q.iter().any(|d| d.upto <= number))
    }

    /// Whether a download of the block at `block` asked now would commit its copy at once
    /// ([`Self::download`]): no command buffer begun and not finished may write its cache, no
    /// copy of it waits for one, and one wrote it since its last copy. A download that
    /// would then copy nothing all the same (the pages a device of the host's wrote, or the
    /// CPU's generation past the cache's) is counted as one that copies.
    fn copies_now(&self, block: u64) -> bool {
        if self.pending(block, true) > 0 || self.deferring(block) {
            return false;
        }
        self.by_block
            .get(&block)
            .is_some_and(SurfaceCache::holds_write)
    }

    /// Runs `op` on the caches once every command buffer begun and not finished that may write
    /// the block at `block`'s cache has finished, and after the copies of it deferred before it:
    /// at once where none is, else in the finish of the last of them ([`Self::run_deferred`]).
    fn after_writers(&mut self, device: &P::Device, block: u64, op: CopyOut<P>) {
        if self.pending(block, true) == 0 && !self.deferring(block) {
            op(self);
            return;
        }
        self.defer(device, block, true, Asked::Out(op));
    }

    /// Asks a fill of the block at `block`'s cache, as of CPU generation `generation` or the
    /// newer one it will hold, of command buffers begun and not finished that use it, or behind
    /// a copy of it that waits for such: made in the finish of the last of them, after their
    /// whole use as under one lock, and waited for on the GPU by the uses counted after it. What
    /// it made, once it is.
    fn defer_fill(&mut self, device: &P::Device, block: u64, generation: u64) -> Arc<DeferredFill> {
        let held = self.will_hold(block).and_then(|(held, _)| held);
        let generation = held.map_or(generation, |held| held.max(generation));
        let filled = DeferredFill::new();
        let fill = Asked::Fill {
            generation,
            host: self.watched.writes(block),
            filled: Arc::clone(&filled),
            shapes: false,
            by: self.asker.take(),
        };
        self.defer(device, block, false, fill);
        self.owes_none(block);
        self.counts.fills_deferred += 1;
        filled
    }

    /// Asks a fill of the block at `block`'s shapes that owe one ([`Self::fill_shapes`]) of
    /// command buffers begun and not finished that use it, or behind a copy of it that waits for
    /// such, as [`Self::defer_fill`] asks one of the cache: made in the finish of the last of
    /// them, once their walks marked the shapes they wrote dirty, and waited for on the GPU by
    /// the uses counted after it. What it made, once it is.
    fn defer_shapes_fill(&mut self, device: &P::Device, block: u64) -> Arc<DeferredFill> {
        let (held, host) = self.will_hold(block).unwrap_or((None, 0));
        let filled = DeferredFill::new();
        let fill = Asked::Fill {
            generation: held.unwrap_or(0),
            host,
            filled: Arc::clone(&filled),
            shapes: true,
            by: self.asker.take(),
        };
        self.defer(device, block, false, fill);
        self.counts.shapes.fills_deferred += 1;
        filled
    }

    /// Asks `copy` of the block at `block`'s cache, made once every command buffer counted before
    /// now that uses it (`writers`: that may write it) has finished, after the copies asked before
    /// it ([`Self::run_deferred`]).
    fn defer(&mut self, device: &P::Device, block: u64, writers: bool, copy: Asked<P>) {
        let (number, event) = match self.by_block.get_mut(&block) {
            Some(cache) => {
                cache.asked += 1;
                (cache.asked, cache.event.as_ref().map(Handle::clone_ref))
            }
            None => (0, None),
        };
        (self.deferred.entry(block).or_default()).push_back(Deferred {
            upto: self.next_user,
            writers,
            copy,
            number,
            event,
            device: device.clone_ref(),
            since: Since::default(),
        });
    }

    /// Makes the copies of the block at `block`'s cache whose command buffers have all finished,
    /// in the order they were asked ([`Self::carry_out`]).
    fn run_deferred(&mut self, block: u64) {
        loop {
            let Some(front) = self.deferred.get(&block).and_then(VecDeque::front) else {
                return;
            };
            if self.pending_below(block, front.upto, front.writers) {
                return;
            }
            let Some(queue) = self.deferred.get_mut(&block) else {
                return;
            };
            let deferred = queue.pop_front();
            if queue.is_empty() {
                self.deferred.remove(&block);
            }
            if let Some(deferred) = deferred {
                self.carry_out(block, deferred);
            }
        }
    }

    /// Makes the deferred copy `deferred` of the block at `block`'s cache: its copy, which
    /// signals its event to its number in the command buffer it commits, where it has an event
    /// ([`Self::signal_with`]), or else in one of its own ([`Self::signal_alone`]); then what the
    /// uses counted after it did becomes the cache's own ([`Since`]). A fill the platform raises
    /// at is logged and left unmade, as are the uses that read it then.
    fn carry_out(&mut self, block: u64, deferred: Deferred<P>) {
        let Deferred {
            copy,
            number,
            event,
            device,
            since,
            ..
        } = deferred;
        self.signal_with = event.as_ref().map(|e| (e.clone_ref(), number));
        match copy {
            Asked::Out(op) => op(self),
            Asked::Fill {
                generation,
                filled,
                shapes,
                by,
                ..
            } => {
                self.asker = by;
                let made = match refusing(|| match shapes {
                    true => self.fill_shapes(&device, block),
                    false => self.fill(&device, block, generation),
                }) {
                    Ok(made) => made,
                    Err(raise) => {
                        log::warn!(
                            target: "reims_vgpu::graphics", kind:% = raise;
                            "the IOSurface block at {block:#x}: the platform raised at a fill of \
                             its device cache made behind the command buffers it waited for \
                             ({raise:?}); it is not made"
                        );
                        None
                    }
                };
                self.asker = None;
                let fills = self.transfer.as_ref().map(|t| Arc::clone(&t.fills));
                filled.set(made.zip(fills).map(|(value, fills)| (fills, value)));
                // A present waiting for it is told as for a fill that finished.
                self.tell |= made.is_none();
            }
        }
        if let Some(cache) = self.by_block.get_mut(&block) {
            cache.made = cache.made.max(number);
            for (queue, value) in since.users {
                let latest = cache.users.entry(queue).or_insert(value);
                *latest = (*latest).max(value);
            }
            cache.written |= since.written;
            let read_back = &mut cache.read_back;
            read_back.writes = read_back.writes.saturating_add(since.writes);
            for id in since.dirty {
                cache.shapes.mark_dirty(id);
            }
            for id in since.unseen {
                cache.shapes.take_unseen(id);
            }
            if since.owed {
                exported::owe_video(&mut cache.shapes, since.planes, &mut self.counts.shapes);
            }
            if since.all {
                cache.changed = Changed::All;
            }
        }
        if let Some((event, number)) = self.signal_with.take() {
            self.signal_alone(&device, block, &event, number);
        }
    }

    /// The deferred copy numbered `number` of the block at `block`'s cache committed no command
    /// buffer that signals its event (it copied nothing): a command buffer of the transfer queue
    /// signals it alone, after the copy before it and after a copy of the cache into its pages
    /// still in flight (an early copy, or one on the transfer queue), which a use that may write
    /// the cache must not write under. Where the platform makes no such command buffer, the
    /// event is set on the CPU, logged.
    fn signal_alone(
        &mut self,
        device: &P::Device,
        block: u64,
        event: &P::SharedEvent,
        number: u64,
    ) {
        let signalled = refusing(|| {
            if !self.make_transfer(device)? {
                return Ok(None);
            }
            let Some(transfer) = self.transfer.as_ref() else {
                return Ok(None);
            };
            let Some(cb) = transfer.queue.command_buffer(ON)? else {
                return Ok(None);
            };
            if number > 1 {
                cb.encode_wait(Some(EventRef::Shared(event)), number - 1)?;
            }
            let early = (self.by_block.get(&block))
                .and_then(|c| c.read_back.copy.as_ref())
                .filter(|copy| !copy.landing.landed());
            if let Some(copy) = early
                && let Some((end, _)) = self.ends.get(&copy.queue)
            {
                cb.encode_wait(Some(EventRef::Shared(end)), copy.value)?;
            }
            if let Some(out) = (self.by_block.get(&block)).and_then(|c| c.out.as_ref())
                && !out.landing.landed()
            {
                out.wait(&cb, &transfer.event)?;
            }
            cb.encode_signal(Some(EventRef::Shared(event)), number)?;
            Ok(Some(cb))
        });
        let signalled = signalled.map(|cb| cb.map(|cb| self.owed_commits.push(cb)).is_some());
        if !matches!(signalled, Ok(true)) {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {block:#x}: no command buffer signalled its device cache's \
                 deferred copy {number} ({signalled:?}); its event is set on the CPU"
            );
            if let Err(raise) = event.set_signaled_value(number) {
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = raise;
                    "the IOSurface block at {block:#x}: the platform raised at the set of its \
                     device cache's event ({raise:?})"
                );
            }
        }
    }

    /// Whether a deferred fill made nothing since this was last asked: the presents waiting for
    /// one are told, as for a fill that finished, by the caller with the caches' lock let go.
    fn take_tell(&mut self) -> bool {
        std::mem::take(&mut self.tell)
    }

    /// The command buffer whose counts are `counts`, committed, is finished: it leaves them where
    /// every deferred copy it follows (`follows`, each by block and number) is made
    /// ([`Self::unhold`]); else it stays among their users, and among those that may write them,
    /// until the last of those copies is ([`Self::parked`]).
    fn leave(&mut self, counts: &[Count], follows: &[(u64, u64)]) {
        if self.all_made(follows) {
            self.unhold(counts);
            return;
        }
        for c in counts {
            if let Some(users) = self.pending.get_mut(&c.block) {
                users.writers.insert(c.number);
            }
        }
        self.parked.push(Parked {
            counts: counts.to_vec(),
            follows: follows.to_vec(),
        });
    }

    /// Whether each deferred copy of `follows`, by block and number, is made.
    fn all_made(&self, follows: &[(u64, u64)]) -> bool {
        (follows.iter()).all(|&(block, number)| self.made_through(block) >= number)
    }

    /// The command buffer whose counts are `counts` leaves them, and the copies of their caches
    /// that waited for it alone are made ([`Self::run_deferred`]); then so does each parked
    /// buffer whose copies are now all made ([`Self::parked`]), in turn.
    fn unhold(&mut self, counts: &[Count]) {
        self.let_go_of(counts);
        while let Some(at) = (self.parked.iter()).position(|p| self.all_made(&p.follows)) {
            let parked = self.parked.swap_remove(at);
            self.let_go_of(&parked.counts);
        }
    }

    /// `counts` leave their blocks' users ([`Self::forget`]), and the copies of their caches that
    /// waited for them alone are made ([`Self::run_deferred`]).
    fn let_go_of(&mut self, counts: &[Count]) {
        self.forget(counts);
        for c in counts {
            self.run_deferred(c.block);
        }
    }

    /// `counts` leave their blocks' users.
    fn forget(&mut self, counts: &[Count]) {
        for c in counts {
            if let Some(users) = self.pending.get_mut(&c.block) {
                users.all.remove(&c.number);
                users.writers.remove(&c.number);
                if users.all.is_empty() {
                    self.pending.remove(&c.block);
                }
            }
        }
    }

    /// Ends command buffer `cb` of queue `queue`, whose counts among the caches' users are
    /// `counts`: it signals the queue's end event, which a later copy of each cache waits for,
    /// the cache's next or, where the buffer was counted after a deferred copy of it was asked,
    /// the next after that copy ([`Since`]). Where it waits on the GPU for buffers of other
    /// queues not yet finished (`holds`, [`Uses::waits_on`]), it is kept among [`Self::held`].
    pub(crate) fn after(
        &mut self,
        device: &P::Device,
        queue: u64,
        cb: &P::CommandBuffer,
        counts: &[Count],
        holds: &[(u64, Arc<Marks>, u64)],
    ) -> RaiseResult<Option<u64>> {
        if counts.is_empty() {
            return Ok(None);
        }
        let value = {
            let (event, value) = match self.ends.entry(queue) {
                Entry::Occupied(end) => end.into_mut(),
                Entry::Vacant(end) => match device.new_shared_event() {
                    Some(event) => end.insert((event, 0)),
                    None => return Ok(None),
                },
            };
            *value += 1;
            cb.encode_signal(Some(EventRef::Shared(event)), *value)?;
            *value
        };
        if !holds.is_empty() {
            (self.held).retain(|h| !h.marks.finished(h.seqno) && !h.marks.commit.has_ended());
            for (on, marks, seqno) in holds {
                if !marks.finished(*seqno) {
                    self.held.push(HeldUser {
                        queue,
                        end: value,
                        on: *on,
                        marks: Arc::clone(marks),
                        seqno: *seqno,
                    });
                }
            }
        }
        for c in counts {
            match self.since_mut(c.block, c.number) {
                Some(since) => {
                    since.users.insert(queue, value);
                }
                None => {
                    if let Some(cache) = self.by_block.get_mut(&c.block) {
                        cache.users.insert(queue, value);
                    }
                }
            }
        }
        Ok(Some(value))
    }

    /// Command buffer `cb`'s end value `value` on queue `queue`, whose counts among the caches'
    /// users are `counts`, once it is committed with no video op: each cache it used notes it
    /// among its CPU's marks, and among its writers' where it may write the cache
    /// ([`SurfaceCache::ended`]). A queue's marks the event has reached go first.
    fn note_ended(&mut self, queue: u64, value: u64, counts: &[Count]) {
        let Some((event, _)) = self.ends.get(&queue) else {
            return;
        };
        let reached = event.signaled_value();
        for c in counts {
            if let Some(cache) = self.by_block.get_mut(&c.block) {
                let ends = cache.ended.entry(queue).or_default();
                ends.reached(reached);
                ends.0.push(EndMark {
                    number: c.number,
                    value,
                    writes: c.writes,
                });
            }
        }
    }

    /// The first mark of the block's cache ([`SurfaceCache::ended`]) the end events have not
    /// reached, of a use counted before `below`, or where `writers` of such a writer's
    /// ([`QueueEnds::of`]): its queue, that queue's end event and the value, and how many such
    /// marks the other queues than `own` hold; marks reached go, and an entry with none left.
    fn unended(
        &mut self,
        block: u64,
        writers: bool,
        own: u64,
        below: u64,
    ) -> Option<(u64, P::SharedEvent, u64, u64)> {
        let ends = &self.ends;
        let cache = self.by_block.get_mut(&block)?;
        cache.ended.retain(|queue, marks| {
            let Some((event, _)) = ends.get(queue) else {
                return false;
            };
            marks.reached(event.signaled_value())
        });
        let mut first = None;
        let mut others = 0;
        for (&queue, marks) in &cache.ended {
            let value = marks.of(writers, below);
            if value == 0 {
                continue;
            }
            if queue != own {
                others += 1;
            }
            if first.is_none() || queue == own {
                first = Some((queue, value));
            }
        }
        let (queue, value) = first?;
        let (event, _) = ends.get(&queue)?;
        Some((queue, event.clone_ref(), value, others))
    }

    /// The early copies behind command buffer `writer`, just committed on queue `queue`, whose
    /// counts among the caches' users are `counts` (the module doc): each cache it may write
    /// whose surface reads back ([`ReadBack`]), where its write is the only one since the cache's
    /// last copy and no device of the host wrote the pages since its last fill, is copied into
    /// its pages by a command buffer of the host's. Where the writer holds a video encoder that
    /// buffer is committed on `on`, the writer's own queue, right behind it, so the copy starts as
    /// the writer's work ends, waiting for nothing else, and signals that queue's end event next.
    /// Any other writer's is committed on the host's read-back queue ([`Transfer::read_back`]),
    /// waiting on the GPU for the writer's end value, so the writer's queue goes on behind the
    /// writer, and signals the read-back queue's end event ([`READ_BACK`]). Later copies of the
    /// cache wait for that value, and so does a later writer; the cache's write is the pages'
    /// once the copy lands ([`Landing`]).
    fn early_copies(
        &mut self,
        device: &P::Device,
        queue: u64,
        on: Option<&P::CommandQueue>,
        counts: &[Count],
    ) -> RaiseResult<()> {
        // The copies' queue, the end event they signal, and the writer's end it waits for there.
        let (copies_on, signals) = match on {
            Some(on) => (on, queue),
            None => match self.transfer.as_ref().and_then(|t| t.read_back.as_ref()) {
                Some(read_back) => (read_back, READ_BACK),
                None => return Ok(()),
            },
        };
        for c in counts {
            // A writer counted after a deferred copy of the cache was asked takes none: its
            // write is copied out by the download that follows.
            if !c.writes || self.behind_deferred(c.block, c.number) {
                continue;
            }
            let block = c.block;
            let (Some(cache), Some((event, value))) =
                (self.by_block.get_mut(&block), self.ends.get(&signals))
            else {
                continue;
            };
            if self.watched.writes(block) > cache.host_read {
                continue;
            }
            // Off the writer's queue, the copy waits for the writer's end, which it signalled.
            let after = if signals == queue {
                None
            } else {
                match self.ends.get(&queue) {
                    Some((writer, end)) => Some((writer, *end)),
                    None => continue,
                }
            };
            let read_back = &cache.read_back;
            if !read_back.on || read_back.writes != 1 || !cache.written {
                continue;
            }
            // Pages in a buffer, or by their runs: a deferred block's not named yet have none,
            // and copied pages ([`CachePages::Copied`]) take no early copy.
            if matches!(cache.pages, Some(CachePages::Copied(_)) | None) {
                continue;
            }
            // The buffer's memory first, as for every copy through it ("Deferred memory").
            let Some(cb) = (copies_on.command_buffer(ON)?)
                .filter(|_| cache.copy_through(MemoryFor::EarlyCopy))
            else {
                continue;
            };
            if let Some((writer, end)) = after {
                cb.encode_wait(Some(EventRef::Shared(writer)), end)?;
            }
            // A buffer that lacks the pages takes them first ("Straight fills"), through the
            // view, which needs no piece. A copy not made, its command buffer not committed,
            // leaves it lacking them still.
            let (lacks, changed) = (cache.lacks, cache.changed.clone());
            let staging = (None, &self.spares, &mut Vec::new());
            let mut whole = refill::<P>(device, &cb, cache, block, &mut self.counts, staging)?;
            let view = match &cache.pages {
                Some(CachePages::View(pages)) => Some(pages),
                _ => None,
            };
            // The dirty shapes first, the writer's (rule 3); made clean once the copy is
            // committed, so one not committed leaves them dirty.
            let mut back = Vec::new();
            if whole.recorded() {
                (back, whole) =
                    shapes::write_back::<P>(&cb, &cache.device, &cache.shapes, |s| s.dirty)?;
            }
            let blit = match whole.recorded() {
                true => cb.blit_encoder(ON)?,
                false => None,
            };
            // A copy by runs the platform refuses encodes nothing: the download that follows
            // copies, through the view it makes then (`copy`). One the platform refused a
            // command or the encoder of is not made either (the module doc, "Refused copies").
            let out = match &blit {
                Some(blit) => {
                    let out = encode_out::<P>(blit, cache, view)?;
                    fold(&mut whole, blit.encode(ON, BlitCmd::EndEncoding)?);
                    out
                }
                None => None,
            };
            if blit.is_none() {
                whole = Encoded::REFUSED;
            }
            if let Some(out) = out {
                fold(&mut whole, out);
            }
            if out.is_none() || !whole.recorded() {
                (cache.lacks, cache.changed) = (lacks, changed);
                if !whole.recorded() {
                    copy_refused(format_args!(
                        "the IOSurface block at {block:#x}: an early copy of its cache into its \
                         pages"
                    ));
                }
                continue;
            }
            let landing = Landing::new();
            // The answers waiting go as the platform sees the copy done, on its thread, with no
            // wake of a handler thread between; the buffers live until its completed handler,
            // past the cache's own end at a release.
            let lands = Arc::clone(&landing);
            let gpu = Arc::clone(&self.copy_gpu);
            cb.add_completion_seen_handler(
                ON,
                Box::new(move |info: CompletedInfo| {
                    CopyGpu::add(&gpu.out, info.gpu_times_ns);
                    lands.land_timed(info.gpu_times_ns, std::time::Duration::ZERO);
                }),
            )?;
            let held = (
                cache.device.clone_ref(),
                view.map(|pages| pages.clone_ref()),
            );
            cb.add_completed_handler(ON, Box::new(move |_: CompletedInfo| drop(held)))?;
            // The queue's next end value, the queue's once the buffer is committed.
            let next = value + 1;
            cb.encode_signal(Some(EventRef::Shared(event)), next)?;
            cb.commit(ON)?;
            let length = cache.moved(Way::Out);
            if let Some((_, value)) = self.ends.get_mut(&signals) {
                *value = next;
            }
            if let Some(cache) = self.by_block.get_mut(&block) {
                cache.written = false;
                // Its texels all went out, the shapes' written back among them.
                cache.changed = Changed::none();
                cache.shapes.written_back(&back, &mut self.counts.shapes);
                cache.users.insert(signals, next);
                let read_back = &mut cache.read_back;
                read_back.writes = 0;
                read_back.unread = true;
                read_back.copies.retain(|(_, landing)| !landing.landed());
                read_back.copies.push((c.number, Arc::clone(&landing)));
                read_back.copy = Some(EarlyCopy {
                    queue: signals,
                    value: next,
                    landing,
                });
            }
            self.counts.early += 1;
            self.counts.early_bytes += length;
            if signals == READ_BACK {
                self.counts.early_aside += 1;
            }
        }
        Ok(())
    }

    /// Fills the cache of the block at `block` from the surface's pages, as of CPU generation
    /// `generation` or the newer one it holds, on the transfer queue, after every command buffer
    /// that used it before, reading the host's devices' writes over the pages so far; where a
    /// deferred copy is being made ([`Self::carry_out`]), the fill's command buffer signals its
    /// event. The transfer event's value at which it is done; `None` where it made none. A fill
    /// the platform refused a command of, or made no transfer queue or command buffer for, fails
    /// the command buffer whose begin asked it (the module doc, "Refused copies";
    /// [`Self::fill_not_made`]).
    fn fill(
        &mut self,
        device: &P::Device,
        block: u64,
        generation: u64,
    ) -> RaiseResult<Option<u64>> {
        let asker = self.asker.take();
        self.touch_shapes(block);
        // A deferred block's pages, not named yet, hold nothing the cache does not but those it
        // carried: the CPU has not locked the surface for writing.
        let fills = (self.by_block.get(&block))
            .is_some_and(|cache| cache.pages.is_some() || cache.carried.is_some());
        if !fills {
            return Ok(None);
        }
        const WHAT: &str = "a fill of its cache from its pages";
        if !self.make_transfer(device)? {
            self.fill_not_made(block, WHAT, "no transfer queue");
            return Ok(None);
        }
        let host = self.watched.writes(block);
        let signal =
            (self.signal_with.as_ref()).map(|(event, number)| (event.clone_ref(), *number));
        let (Some(transfer), Some(cache)) = (self.transfer.as_mut(), self.by_block.get_mut(&block))
        else {
            return Ok(None);
        };
        // A buffer with no memory makes none for a fill its shapes take straight from the pages
        // ("Straight fills"); else the buffer's memory first, as for every copy through it
        // ("Deferred memory").
        let straight = self.shaped && cache.fills_straight(self.spares.piece);
        let Some(cb) = transfer.queue.command_buffer(ON)? else {
            self.fill_not_made(block, WHAT, "no command buffer");
            return Ok(None);
        };
        if !straight && !cache.copy_through(MemoryFor::Fill) {
            self.failed = Failure::OutOfMemory;
            return Ok(None);
        }
        wait_before::<P>(&cb, signal.as_ref())?;
        wait_for_users::<P>(&cb, &self.ends, cache)?;
        note_fill_waits(cache, asker, &self.held, &mut self.counts);
        let timed = self.staged.as_ref();
        let mut reserve = self.reserved.remove(&block).unwrap_or_default();
        reserve.extend(self.left_over.remove(&block).unwrap_or_default());
        let every: &dyn Fn(&shapes::Shape<P::Texture>) -> bool = &|_| true;
        let staged = copy::<P>(
            device,
            &cb,
            cache,
            (Way::In, block, straight.then_some(every)),
            &mut self.counts,
            (timed, &self.spares, &mut reserve),
            None,
        );
        if !reserve.is_empty() {
            self.left_over.insert(block, reserve);
        }
        let (staged, copied) = staged?;
        if let Some(staged) = staged {
            cb.add_completed_handler(ON, Box::new(move |_: CompletedInfo| staged.done()))?;
        }
        // Every shape takes the CPU's bytes the buffer took, its own writes not copied out
        // overwritten as the buffer's are (the module doc of `shapes`); a straight fill gave
        // them the pages' bytes already. A buffer whose fill was refused gives them none.
        let mut whole = copied;
        if straight {
            self.counts.straight += 1;
        } else if copied.recorded() {
            let (buffer, table) = (&cache.device, &mut cache.shapes);
            let filled = shapes::fill::<P>(&cb, buffer, table, |_| true, &mut self.counts.shapes);
            fold(&mut whole, filled?);
        }
        #[cfg(windows)]
        exported::planes_filled(&cache.surface);
        transfer.signalled += 1;
        let value = transfer.signalled;
        cb.encode_signal(Some(EventRef::Event(&transfer.event)), value)?;
        signal_after::<P>(&cb, signal.as_ref())?;
        let fills = Arc::clone(&transfer.fills);
        let gpu = Arc::clone(&self.copy_gpu);
        // Told as the platform sees the fill done, with no handler thread woken between: the
        // presents and decodes waiting for it go on then.
        cb.add_completion_seen_handler(
            ON,
            Box::new(move |info: CompletedInfo| {
                CopyGpu::add(&gpu.fills, info.gpu_times_ns);
                fills.finished(value)
            }),
        )?;
        self.owed_commits.push(cb);
        if signal.is_some() {
            self.signal_with = None;
        }
        let length = cache.moved(Way::In);
        if let Some(cache) = self.by_block.get_mut(&block) {
            cache.filled_at = value;
            cache.users.clear();
            // A fill refused leaves the cache at its older generation, for the next use to fill
            // again; a shape whose own copy was refused owes it still (the module doc, "Refused
            // copies").
            if copied.recorded() {
                cache.generation = Some(cache.generation.map_or(generation, |g| g.max(generation)));
                cache.host_read = host;
                // A stand-in home lacks the pages' texels the fill brought; a home over the
                // pages holds them.
                if let Some(home) = cache.wide.as_mut().filter(|home| !home.pages) {
                    home.stale = true;
                }
            }
        }
        if !whole.recorded() {
            self.failed = self.failed.max(Failure::Internal);
            copy_refused(format_args!(
                "the IOSurface block at {block:#x}: a fill of its cache from its pages"
            ));
        }
        if !copied.recorded() {
            return Ok(Some(value));
        }
        self.owes_none(block);
        self.counts.fills += 1;
        self.counts.filled_bytes += length;
        Ok(Some(value))
    }

    /// A fill of the block at `block`'s cache from its pages, or of its shapes (`what`), that the
    /// platform made no transfer queue or command buffer for (`why`): none is made, and the cache
    /// holds its older generation, or its shapes owe their fill still, as where the platform
    /// refused a command of the fill. Counted under [`COPY_REFUSED`], and the command buffer
    /// whose begin asked it fails with Metal's `MTLCommandBufferErrorInternal`, where it went
    /// on before over the cache's older bytes, or its shapes' (the module doc, "Refused
    /// copies").
    fn fill_not_made(&mut self, block: u64, what: &str, why: &str) {
        self.failed = self.failed.max(Failure::Internal);
        copy_refused(format_args!(
            "the IOSurface block at {block:#x}: {what} ({why})"
        ));
    }

    /// Fills the block at `block`'s shapes that owe a fill from its cache's buffer on the transfer
    /// queue, after every command buffer that used the cache before, each dirty shape copied into
    /// the buffer first, so the new ones take its writes (rule 2; the module doc of `shapes`);
    /// signalled as [`Self::fill`] signals, so the uses counted after it wait for it on the GPU
    /// ([`Self::wait_last_fill`]). The shapes the cache's zeros fill take none first
    /// ([`Self::take_zeros`]). A fill that would copy the cache's buffer's zeros
    /// ([`SurfaceCache::fills_zeros`]) into plane shapes alone, each taking a clear
    /// ([`shapes::clears_fit`]) and its surface holding that clear (`exported`'s
    /// `CacheSurface::clear_of`), clears their images instead, with the buffer's memory left
    /// unmade (the module doc of `shapes`, "Zeros"; [`shapes::fill_clears`]); a fill that owes
    /// another shape copies through the buffer, its memory made. The transfer event's value at
    /// which it is done; `None` where it made none, as where nothing was left to fill. A shape
    /// whose fill the platform refused owes it still, and the command buffer whose begin asked
    /// it fails (the module doc, "Refused copies").
    fn fill_shapes(&mut self, device: &P::Device, block: u64) -> RaiseResult<Option<u64>> {
        let asker = self.asker.take();
        self.touch_shapes(block);
        if self.take_zeros(block) || !self.by_block.contains_key(&block) {
            return Ok(None);
        }
        const WHAT: &str = "a fill of its cache's shapes";
        if !self.make_transfer(device)? {
            self.fill_not_made(block, WHAT, "no transfer queue");
            return Ok(None);
        }
        let signal =
            (self.signal_with.as_ref()).map(|(event, number)| (event.clone_ref(), *number));
        let (Some(transfer), Some(cache)) = (self.transfer.as_mut(), self.by_block.get_mut(&block))
        else {
            return Ok(None);
        };
        // A cache whose buffer lacks the pages and holds no memory fills its new shapes straight
        // from them, where no shape holds a write the buffer lacks ("Straight fills"); else the
        // buffer's memory first, as for every copy through it ("Deferred memory").
        let straight = cache.lacks
            && cache.fills_straight(self.spares.piece)
            && !cache.shapes.iter().any(|s| s.dirty && !s.owed);
        // A buffer that holds no memory and would fill its shapes with its zeros clears them
        // instead, where each is a plane of the surface's that takes a clear ("Zeros").
        let clearing = !straight
            && cache.fills_zeros()
            && shapes::clears_fit::<P>(&cache.shapes, |s| s.owed)
            && (cache.shapes.iter())
                .filter(|s| s.owed)
                .all(|s| cache.surface.clear_of(&s.key).is_some());
        let Some(cb) = transfer.queue.command_buffer(ON)? else {
            self.fill_not_made(block, WHAT, "no command buffer");
            return Ok(None);
        };
        if !straight && !clearing && !cache.copy_through(MemoryFor::FillShapes) {
            self.failed = Failure::OutOfMemory;
            return Ok(None);
        }
        wait_before::<P>(&cb, signal.as_ref())?;
        wait_for_users::<P>(&cb, &self.ends, cache)?;
        note_fill_waits(cache, asker, &self.held, &mut self.counts);
        #[cfg(windows)]
        let planes = cache.shapes.iter().any(|s| s.plane && s.owed);
        let timed = self.staged.as_ref();
        let mut reserve = self.reserved.remove(&block).unwrap_or_default();
        reserve.extend(self.left_over.remove(&block).unwrap_or_default());
        let owed: &dyn Fn(&shapes::Shape<P::Texture>) -> bool = &|s| s.owed;
        let mut filled = || -> RaiseResult<(Vec<u64>, Encoded)> {
            if clearing {
                let (surface, counts) = (&cache.surface, &mut self.counts.shapes);
                let pass_of = |s: &shapes::Shape<P::Texture>| Ok(surface.clear_of(&s.key));
                let cleared =
                    shapes::fill_clears::<P>(pass_of, &cb, &mut cache.shapes, owed, counts)?;
                return Ok((Vec::new(), cleared));
            }
            let staging = (timed, &self.spares, &mut reserve);
            if straight {
                let way = (Way::In, block, Some(owed));
                let (staged, copied) =
                    copy::<P>(device, &cb, cache, way, &mut self.counts, staging, None)?;
                if let Some(staged) = staged {
                    cb.add_completed_handler(ON, Box::new(move |_: CompletedInfo| staged.done()))?;
                }
                return Ok((Vec::new(), copied));
            }
            // A buffer that lacks the pages takes them first, the dirty shapes' writes over them,
            // and the shapes owed take the buffer once it holds both: none from a buffer whose
            // refill or write-back was refused (the module doc, "Refused copies").
            let refilled = refill::<P>(device, &cb, cache, block, &mut self.counts, staging)?;
            if !refilled.recorded() {
                return Ok((Vec::new(), refilled));
            }
            let (buffer, table) = (&cache.device, &mut cache.shapes);
            let (back, mut whole) =
                shapes::write_back::<P>(&cb, buffer, table, |s| s.dirty && !s.owed)?;
            if whole.recorded() {
                let filled = shapes::fill::<P>(&cb, buffer, table, owed, &mut self.counts.shapes);
                fold(&mut whole, filled?);
            }
            Ok((back, whole))
        };
        let filled = filled();
        if !reserve.is_empty() {
            self.left_over.insert(block, reserve);
        }
        let (back, whole) = filled?;
        #[cfg(windows)]
        if planes {
            exported::planes_filled(&cache.surface);
        }
        transfer.signalled += 1;
        let value = transfer.signalled;
        cb.encode_signal(Some(EventRef::Event(&transfer.event)), value)?;
        signal_after::<P>(&cb, signal.as_ref())?;
        let fills = Arc::clone(&transfer.fills);
        let gpu = Arc::clone(&self.copy_gpu);
        cb.add_completion_seen_handler(
            ON,
            Box::new(move |info: CompletedInfo| {
                CopyGpu::add(&gpu.fills, info.gpu_times_ns);
                fills.finished(value)
            }),
        )?;
        self.owed_commits.push(cb);
        if signal.is_some() {
            self.signal_with = None;
        }
        if let Some(cache) = self.by_block.get_mut(&block) {
            cache.filled_at = value;
            cache.users.clear();
            // The dirty shapes went into the buffer, with no copy out behind them.
            cache.wrote_shapes(&back);
            cache.shapes.written_back(&back, &mut self.counts.shapes);
        }
        if !whole.recorded() {
            self.failed = self.failed.max(Failure::Internal);
            copy_refused(format_args!(
                "the IOSurface block at {block:#x}: a fill of its shapes"
            ));
        }
        self.counts.shapes.fills_made += 1;
        Ok(Some(value))
    }

    /// The block at `block`'s cache's buffer, where it lacks the pages ([`SurfaceCache::lacks`])
    /// and no fill asked and not made will bring them, takes them for a texture about to be made
    /// over it ([`Caches::texture_over`]), its memory made already: by a fill of its shapes,
    /// which copies the dirty shapes into it after the pages, as every copy through it does, at
    /// once where no command buffer begun and not finished uses the cache and no copy of it
    /// waits, else in the finish of the last one ([`Self::defer_shapes_fill`]); the uses
    /// counted after it wait for it on the GPU either way.
    fn take_pages(&mut self, device: &P::Device, block: u64) -> RaiseResult<()> {
        if !self.lacks(block) || self.fill_deferred(block) {
            return Ok(());
        }
        self.counts.buffer_refills_named += 1;
        if self.pending(block, false) > 0 || self.deferring(block) {
            self.defer_shapes_fill(device, block);
            return Ok(());
        }
        self.fill_shapes(device, block).map(|_| ())
    }

    /// Whether the block at `block`'s cache's buffer lacks the pages as a command names it, its
    /// memory not made ([`Caches::memory_of`]): counted, for the command dropped
    /// ([`shapes::LACKING_NAMED`]).
    fn named_lacking(&mut self, block: u64) -> bool {
        let lacking = self.lacks(block);
        self.counts.lacking_named += u64::from(lacking);
        lacking
    }

    /// The zeros of the block at `block`'s cache (the module doc of `shapes`, "Zeros"), looked at
    /// as its shapes' fill is made, under the caches' lock, never from an earlier look: where a
    /// fill would copy zeros ([`SurfaceCache::fills_zeros`]), each shape that owes its fill and
    /// whose image the platform cleared ([`shapes::Shape::cleared`]) holds them already: it owes
    /// none, with no copy, counted. A placed image owes its fill still. Whether nothing is left
    /// to fill: no shape owes one, and none is to be written back.
    fn take_zeros(&mut self, block: u64) -> bool {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return false;
        };
        if !cache.fills_zeros() {
            return false;
        }
        let counts = &mut self.counts.shapes;
        for shape in (cache.shapes.iter_mut()).filter(|s| s.owed && s.cleared) {
            shape.owed = false;
            counts.zero_taken += 1;
            counts.zero_taken_bytes += shape.bytes;
            reims_vgpu_vulkan::answer::count_kind(shapes::ZERO_TAKEN);
        }
        !cache.shapes.owes()
    }

    /// Fills the cache of the block at `block` where it holds, or will hold once the fills asked
    /// of it are made, an older generation than `generation`, or a device of the host wrote its
    /// pages since ([`Self::needs_fill_at`]): a present of the surface shows the pages as of that
    /// generation; else its shapes that owe a fill, the present's texture's among them
    /// ([`Self::fill_shapes`]). Filled at once where no command buffer begun and not finished uses
    /// the cache and no copy of it waits, else in the finish of the last of them
    /// ([`Self::defer_fill`], [`Self::defer_shapes_fill`]). The wait for the cache's last fill,
    /// which the present makes in the present queue; `None` where nothing was filled.
    fn fill_now(
        &mut self,
        device: &P::Device,
        block: u64,
        generation: u64,
    ) -> RaiseResult<Option<FillWait>> {
        let Some((held, host)) = self.will_hold(block) else {
            return Ok(None);
        };
        let older = held.is_none_or(|held| generation > held);
        let host_wrote = self.watched.writes(block) > host;
        let waits = self.pending(block, false) > 0 || self.deferring(block);
        if !older && !host_wrote {
            // A shape that owes its fill, the present's texture's among them, takes it.
            if !self.owes_shape_fill(block) {
                return Ok(None);
            }
            if waits {
                let filled = self.defer_shapes_fill(device, block);
                return Ok(Some(FillWait::Deferred(filled)));
            }
            self.fill_shapes(device, block)?;
            return Ok(self.last_fill(block));
        }
        if !older {
            self.counts.host_writes += 1;
        }
        if waits {
            let filled = self.defer_fill(device, block, generation);
            return Ok(Some(FillWait::Deferred(filled)));
        }
        self.fill(device, block, generation)?;
        Ok(self.last_fill(block))
    }

    /// Whether a `SURFACE_DOWNLOAD` of the block at `block` asked now is carried out at once with
    /// nothing to copy and nothing to wait for ([`Self::download`] after [`Self::after_writers`]):
    /// no command buffer begun and not finished may write its cache, no copy out of it waits for
    /// one, and it has no cache, or one no command buffer wrote since its last copy whose last
    /// early copy, if any, and last copy on the transfer queue, if any, have landed (their locks
    /// tried). Where so, the download's counts are kept as `download` keeps them; where not,
    /// nothing is changed, and a cache a command buffer wrote is left to `download`, whatever a
    /// device of the host wrote of its pages. Allocates and frees nothing.
    fn downloaded_now(&mut self, block: u64) -> bool {
        if self.pending(block, true) > 0 || self.deferring(block) {
            return false;
        }
        let Some(cache) = self.by_block.get_mut(&block) else {
            return true;
        };
        if cache.holds_write()
            || (cache.out.as_ref()).is_some_and(|out| out.landing.try_landed() != Some(true))
        {
            return false;
        }
        let read_back = &mut cache.read_back;
        match read_back.copy.as_ref() {
            Some(copy) => {
                if copy.landing.try_landed() != Some(true) {
                    return false;
                }
                if std::mem::take(&mut read_back.unread) {
                    self.counts.early_read += 1;
                }
            }
            None => self.counts.clean += 1,
        }
        true
    }

    /// `SURFACE_DOWNLOAD` of the block at `block`: the pages written from its cache, after every
    /// command buffer that used it, where one that may write it was committed since its last copy,
    /// no device of the host wrote the pages since its last fill, and the CPU's generation `cpu`
    /// of the surface, as the copy is made, is not past the cache's ([`Self::behind_the_cpu`]);
    /// `answers` done once the pages hold it, at once where nothing is to copy, or failed where
    /// the platform refused a command of the copy, its own or one in flight it waits for (the
    /// module doc, "Refused copies").
    pub(crate) fn download(
        &mut self,
        device: &P::Device,
        block: u64,
        cpu: Option<u64>,
        answers: CopyAnswers,
        trace: Option<&CopyTrace>,
    ) -> RaiseResult<()> {
        self.after_recovery(device);
        if let Some(trace) = trace {
            trace.cache(&self.by_block, block);
        }
        let written = self.written_since_host(block);
        if !written || self.behind_the_cpu(block, cpu, "SURFACE_DOWNLOAD") {
            // An early copy, landed or not, holds the cache's last write: answered as it lands.
            // So does a copy on the transfer queue not yet landed, which an earlier download whose
            // answer the kext stopped waiting for, or a block named again, asked.
            let early = (self.by_block.get_mut(&block)).and_then(|cache| {
                let read_back = &mut cache.read_back;
                let copy = read_back.copy.as_ref()?;
                if std::mem::take(&mut read_back.unread) {
                    self.counts.early_read += 1;
                }
                Some(Arc::clone(&copy.landing))
            });
            let landings: Vec<Arc<Landing>> =
                early.into_iter().chain(self.out_copy(block)).collect();
            if landings.is_empty() && !written && self.by_block.contains_key(&block) {
                self.counts.clean += 1;
            }
            if let Some(trace) = trace {
                trace.behind(&landings);
            }
            after_landings(landings, answers);
            return Ok(());
        }
        // The CPU reads back a write that was the only one since the cache's last copy: the next
        // such writer is copied out as it ends ([`Self::early_copies`]).
        if let Some(cache) = self.by_block.get_mut(&block) {
            let read_back = &mut cache.read_back;
            read_back.on = read_back.writes == 1;
            read_back.unread = false;
        }
        if self.unattached(block).is_some() {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {block:#x}: a SURFACE_DOWNLOAD of a deferred block whose \
                 pages are not named; nothing is copied"
            );
        }
        self.write_back(device, block, answers, trace)
    }

    /// The block at `block` went (its `BLOCK_RELEASE`, of `RGFX_BLOCK_RELEASE_*` `flags`): its
    /// cache goes once the pages hold what a buffer wrote of it, unless a device of the host wrote
    /// them since its last fill, or the CPU's generation `cpu` of the surface, as the copy is
    /// made, is past the cache's ([`Self::behind_the_cpu`]); `answers` done then, at once where
    /// nothing is to copy, or failed where the platform refused a command of the copy (the
    /// module doc, "Refused copies"). A release whose surface had no client left (`RGFX_BLOCK_RELEASE_NO_CLIENT`) copies
    /// too: a surface with no client can still be looked up again, from a mach port or an XPC
    /// object that holds it (how one process hands a surface it drew to another), and the process
    /// that looks it up then reads the pages. One whose surface nothing but the kext held
    /// (`RGFX_BLOCK_RELEASE_UNHELD`) copies nothing, no process holding the surface to read the
    /// pages, where `clients`, the count of the surface's clients in the block's header as the
    /// copy is made, is still 0; past 0, a process took the surface again before the answer
    /// (the kext marks it so), and the cache is copied. The cache is returned, for the caller to
    /// let go of.
    #[allow(clippy::too_many_arguments)] // the release's, and its trace
    pub(crate) fn released(
        &mut self,
        device: &P::Device,
        block: u64,
        flags: u32,
        cpu: Option<u64>,
        clients: Option<u32>,
        answers: CopyAnswers,
        trace: Option<&CopyTrace>,
    ) -> RaiseResult<Option<SurfaceCache<P>>> {
        self.after_recovery(device);
        if let Some(trace) = trace {
            trace.cache(&self.by_block, block);
        }
        let written = self.written_since_host(block);
        let flagged = flags & RGFX_BLOCK_RELEASE_UNHELD != 0;
        let unheld = written && flagged && clients == Some(0);
        if flagged {
            self.counts.unheld_released += 1;
        }
        if unheld {
            let length = (self.by_block.get(&block)).map_or(0, |cache| cache.length);
            self.counts.unheld += 1;
            self.counts.unheld_bytes += length;
        }
        if !written || unheld || self.behind_the_cpu(block, cpu, "BLOCK_RELEASE") {
            // The pages are let go of once a copy into them still in flight lands: an early copy,
            // or one on the transfer queue.
            let early = (self.by_block.get(&block))
                .and_then(|cache| cache.read_back.copy.as_ref())
                .map(|copy| Arc::clone(&copy.landing));
            let landings: Vec<Arc<Landing>> =
                early.into_iter().chain(self.out_copy(block)).collect();
            if let Some(trace) = trace {
                trace.behind(&landings);
            }
            after_landings(landings, answers);
        } else {
            if flags & RGFX_BLOCK_RELEASE_NO_CLIENT != 0 {
                self.counts.unread += 1;
            }
            if flagged {
                self.counts.retaken += 1;
            }
            self.write_back(device, block, answers, trace)?;
            self.release_copy = self.out_copy(block);
        }
        let gone = self.by_block.remove(&block);
        self.owed.remove(&block);
        if let Some(cache) = &gone {
            self.cache_bytes = self.cache_bytes.saturating_sub(cache.held());
        }
        if let Some(cache) = gone.as_ref().filter(|c| c.deferred.is_some()) {
            self.deferred_bytes = self.deferred_bytes.saturating_sub(cache.bytes);
            if cache.pages.is_none() {
                self.counts.unattached += 1;
            }
        }
        self.watched.0.lock().remove(&block);
        if let Some(reserve) = self.reserved.remove(&block) {
            self.give_back(reserve);
        }
        Ok(gone)
    }

    /// The landing of the block's last copy into its pages on the transfer queue, where it has
    /// not landed ([`SurfaceCache::out`]).
    fn out_copy(&self, block: u64) -> Option<Arc<Landing>> {
        let out = self.by_block.get(&block)?.out.as_ref()?;
        (!out.landing.landed()).then(|| Arc::clone(&out.landing))
    }

    /// The pieces a staged copy `way` of the block at `block`'s cache, of all of the bytes it may
    /// move, would make for want of a piece reserved for the block or a spare, the spares that
    /// serve it taken into the block's reserve ([`Self::reserve_spares`]): their lengths, and
    /// whether it is the cache's first staged copy; `None` where its copies that way are not
    /// staged, or it would make none. A copy out that moves fewer bytes (the record narrows it)
    /// lays them in no more pieces, none longer.
    fn lacking(&mut self, block: u64, way: Way) -> Option<(Vec<u64>, bool)> {
        let (_, lacking, first) = self.reserve_spares(&[(block, way)]).pop()?;
        Some((lacking, first))
    }

    /// The lengths of the pieces a staged copy `way` of the block at `block`'s cache lays all of
    /// the bytes it may move in, a copy out's fill of a buffer that lacks the pages first
    /// ([`refill`], none where the copy moves none, [`SurfaceCache::moves_none_out`]), and
    /// whether it is the cache's first staged copy; `None` where its copies that way are not
    /// staged.
    fn staged_lens(&self, block: u64, way: Way) -> Option<(Vec<u64>, bool)> {
        let cache = self.by_block.get(&block)?;
        self.staged.as_ref()?;
        let lens = match (&cache.pages, way, &cache.carried) {
            (Some(CachePages::Copied(_)), _, _) => {
                pack(std::iter::once(0..cache.length), self.spares.piece).lens
            }
            (None, Way::In, Some(carried)) => {
                let runs = (carried.runs.iter()).map(|&(at, _, bytes)| at..at + bytes);
                pack(runs, self.spares.piece).lens
            }
            _ => return None,
        };
        // A copy out longer than the pieces it circulates takes those alone, where the platform
        // made the rounds' queue ([`Rounds`]).
        let rounds = (self.transfer.as_ref()).is_some_and(|t| t.rounds.is_some());
        let lens = match (&cache.pages, way) {
            (Some(CachePages::Copied(_)), Way::Out) if rounds && lens.len() > ROUND_PIECES => {
                circulated(&lens)
            }
            _ => lens,
        };
        // A copy out of a buffer that lacks the pages fills it from them first, in pieces of its
        // own ([`refill`]), but for one that moves none of its bytes.
        let lens = match (&cache.pages, way) {
            (Some(CachePages::Copied(_)), Way::Out) if cache.lacks && !cache.moves_none_out() => {
                let mut both = pack(std::iter::once(0..cache.length), self.spares.piece).lens;
                both.extend(lens);
                both
            }
            _ => lens,
        };
        Some((lens, !cache.staged))
    }

    /// Gives `pieces` back under the caches' lock ([`Piece::give_back`]): the kept ones to the
    /// idle kept pieces now, the scratch ones let go of once the lock is let go of
    /// ([`Self::let_go`]).
    fn give_back(&mut self, pieces: Vec<Piece<P>>) {
        for piece in pieces {
            self.let_go.extend(piece.give_back());
        }
    }

    /// [`Self::lacking`] of each staged copy of `wants`, by block and way, by block: the copies of
    /// one block taken together, as each takes what the one before it left of the pieces reserved
    /// for it ([`Self::left_over`]). None for a block whose copies would make none. Each piece is
    /// served as the copy serves it ([`Spares::pieces_from`]): by the shortest piece reserved for
    /// the block that holds it, else by an idle kept piece, which is taken into the block's
    /// reserve ([`Self::reserved`]) now, counted as taken as a copy counts it ([`piece_taken`]).
    /// So the kept pieces counted for a copy are its own while the lock is let go of to make what
    /// they lack: no other copy takes them meanwhile, and no other block's reservation counts
    /// them.
    fn reserve_spares(&mut self, wants: &[(u64, Way)]) -> Vec<(u64, Vec<u64>, bool)> {
        let mut by_block: Vec<(u64, Vec<u64>, bool)> = Vec::new();
        for &(block, way) in wants {
            let Some((lens, first)) = self.staged_lens(block, way) else {
                continue;
            };
            match by_block.iter_mut().find(|(b, _, _)| *b == block) {
                Some((_, all, _)) => all.extend(lens),
                None => by_block.push((block, lens, first)),
            }
        }
        let mut lacking = Vec::new();
        for (block, lens, first) in by_block {
            let mut reserved: Vec<u64> = (self.reserved.get(&block).into_iter().flatten())
                .map(|b| b.length())
                .collect();
            let (mut taken, mut short) = (Vec::new(), Vec::new());
            for length in lens {
                let at = (reserved.iter().enumerate())
                    .filter(|&(_, &l)| l >= length)
                    .min_by_key(|&(_, &l)| l)
                    .map(|(at, _)| at);
                if let Some(at) = at {
                    reserved.swap_remove(at);
                    continue;
                }
                let at = self.staged.as_ref().map(|now| now());
                match self.spares.take(length) {
                    Some(piece) => {
                        if let (Some(now), Some(at)) = (&self.staged, at) {
                            piece_taken(true, now().saturating_duration_since(at));
                        }
                        taken.push(piece);
                    }
                    None => short.push(length),
                }
            }
            if !taken.is_empty() {
                self.reserved.entry(block).or_default().extend(taken);
            }
            if !short.is_empty() {
                lacking.push((block, short, first));
            }
        }
        lacking
    }

    /// The staged copies the finish of a command buffer whose counts are `counts` may make: those
    /// deferred of their blocks' caches ([`Self::run_deferred`]), by block and way. A fill of the
    /// shapes alone stages nothing but where the buffer lacks the pages ([`Self::lacks`]), nor
    /// does a copy out of a cache that would copy nothing ([`Self::release_may_copy`]).
    fn deferred_ways(&self, counts: &[Count]) -> Vec<(u64, Way)> {
        let mut ways = Vec::new();
        let mut seen = HashSet::default();
        for c in counts.iter().filter(|c| seen.insert(c.block)) {
            for deferred in self.deferred.get(&c.block).into_iter().flatten() {
                match &deferred.copy {
                    Asked::Fill { shapes: false, .. } => ways.push((c.block, Way::In)),
                    Asked::Fill { shapes: true, .. } if self.lacks(c.block) => {
                        ways.push((c.block, Way::In));
                    }
                    Asked::Fill { shapes: true, .. } => {}
                    Asked::Out(_) => {
                        if self.release_may_copy(c.block, false) {
                            ways.push((c.block, Way::Out));
                        }
                    }
                }
            }
        }
        ways
    }

    /// The device the first copy deferred of one of the blocks of `counts` is made on, where one
    /// is ([`Self::deferred_ways`]).
    fn deferred_device(&self, counts: &[Count]) -> Option<P::Device> {
        (counts.iter())
            .find_map(|c| self.deferred.get(&c.block).and_then(VecDeque::front))
            .map(|deferred| deferred.device.clone_ref())
    }

    /// The staged copies [`Caches::make`] of the block at `block`, of a cache of `length` bytes
    /// over `host_pages`, may make under the lock, by block and way: a copy out of the cache it has
    /// ([`Self::release_may_copy`]), and its fill where it keeps it ([`Self::named_again`]).
    fn remade_ways(&self, block: u64, length: u64, host_pages: &[Range<u64>]) -> Vec<(u64, Way)> {
        if !self.by_block.contains_key(&block) {
            return Vec::new();
        }
        let mut ways = Vec::new();
        if self.release_may_copy(block, false) {
            ways.push((block, Way::Out));
        }
        if self.keeps(block, length, host_pages) {
            ways.push((block, Way::In));
        }
        ways
    }

    /// Whether a release of the block at `block` asked now may copy its cache into its pages
    /// ([`Self::released`]), and so waits for its turn ([`ReleasePace`]): its cache lies over
    /// named pages, and a buffer wrote it since its last copy, or one begun and not finished, or a
    /// copy deferred behind one, may still. Not one the kext flags unheld whose header counts no
    /// client (`unheld`), which drops the cache uncopied. A release that copies nothing all the
    /// same (a device of the host wrote the pages, or the CPU's generation moved) gives its turn
    /// back at once.
    fn release_may_copy(&self, block: u64, unheld: bool) -> bool {
        let Some(cache) = self.by_block.get(&block) else {
            return false;
        };
        !unheld
            && cache.pages.is_some()
            && (cache.holds_write() || self.pending(block, true) > 0 || self.deferring(block))
    }

    /// Notes a copy into the pages of host addresses `runs` asked and not yet landed, letting go of
    /// those that have.
    fn note_into(&mut self, runs: Vec<Range<u64>>, landing: &Arc<Landing>) {
        self.into_pages.retain(|c| !c.landing.landed());
        if !runs.is_empty() {
            self.into_pages.push(IntoPages {
                runs,
                landing: Arc::clone(landing),
            });
        }
    }

    /// The copies of caches into pages among host addresses `runs` ([`device_writes::sorted`])
    /// asked and not yet landed: a release's from its ask, or one on the transfer queue.
    fn copies_into(&self, runs: &[Range<u64>]) -> Vec<Arc<Landing>> {
        (self.into_pages.iter())
            .filter(|c| !c.landing.landed() && device_writes::overlap(&c.runs, runs))
            .map(|c| Arc::clone(&c.landing))
            .collect()
    }

    /// Whether the block's cache holds a command buffer's write the pages do not: one was
    /// committed since its last copy, and no device of the host wrote the pages since its last
    /// fill. Where one did, its write is the newer, and the cache's is dropped. A last copy
    /// that landed short is taken back first ([`SurfaceCache::take_refused_out`]).
    fn written_since_host(&mut self, block: u64) -> bool {
        let host = self.watched.writes(block);
        let Some(cache) = self.by_block.get_mut(&block) else {
            return false;
        };
        cache.take_refused_out();
        if cache.written && host > cache.host_read {
            cache.written = false;
            self.counts.host_writes += 1;
        }
        cache.written
    }

    /// Whether the CPU's generation `cpu` of the surface whose block is at `block`, read from the
    /// block's header as a copy out of its cache is made (`message`'s), is past the cache's: then
    /// a read-write lock moved it that this copy never ordered (it gave up waiting for the copy's
    /// answer, the kext's `kDownloadAnswerMs`, or for the block's release, and went on), and the
    /// pages hold the CPU's writes under that lock, which the copy would land over. They are
    /// newer than what the cache holds, as for a fill ([`Self::needs_fill`]), so nothing is
    /// copied: the next use fills the cache from them. Counted and logged; false where the block
    /// has no cache or its header was not read.
    fn behind_the_cpu(&mut self, block: u64, cpu: Option<u64>, message: &str) -> bool {
        let (Some(cache), Some(cpu)) = (self.by_block.get(&block), cpu) else {
            return false;
        };
        let held = cache.generation.unwrap_or(0);
        if held >= cpu {
            return false;
        }
        self.counts.behind += 1;
        log::warn!(
            target: "reims_vgpu::graphics", kind:% = message;
            "the IOSurface block at {block:#x}: a {message} of its device cache, of CPU \
             generation {held}, copies nothing: the CPU's generation moved to {cpu} under a lock \
             that did not wait for the copy"
        );
        true
    }

    /// Copies the cache of the block at `block` into the surface's pages on the transfer queue,
    /// after every command buffer that used it; `answers` done once the copy has finished, at
    /// once where the block has no cache or no pages to copy into. Where the platform refuses a
    /// command of the copy, its encoder, or a later round of a copy that circulates its pieces,
    /// failed once the copy's command buffers have finished: the copy lands short, the cache
    /// stays written, and its shapes whose write-back was refused stay dirty (the module doc,
    /// "Refused copies"). Where it makes no transfer queue or command buffer for the copy, or
    /// refuses the cache's buffer its memory, no copy is made ([`Self::not_copied_out`]). The
    /// copy signals the transfer event, which a use that writes the cache waits for on the GPU
    /// while it is in flight, and lands for the downloads and releases that copy nothing behind
    /// it ([`SurfaceCache::out`]), and for the `SURFACE_PAGES` of a block over the same pages
    /// ([`Self::copies_into`]).
    fn write_back(
        &mut self,
        device: &P::Device,
        block: u64,
        answers: CopyAnswers,
        trace: Option<&CopyTrace>,
    ) -> RaiseResult<()> {
        // A deferred block whose pages are not named has nowhere to copy to.
        if self.unattached(block).is_some() {
            answers.done();
            return Ok(());
        }
        if !self.make_transfer(device)? {
            self.not_copied_out(block, answers, "no transfer queue");
            return Ok(());
        }
        let signal =
            (self.signal_with.as_ref()).map(|(event, number)| (event.clone_ref(), *number));
        let (Some(transfer), Some(cache)) = (self.transfer.as_mut(), self.by_block.get_mut(&block))
        else {
            answers.done();
            return Ok(());
        };
        if cache.pages.is_none() {
            answers.done();
            return Ok(());
        }
        // The buffer's memory first, as for every copy through it ("Deferred memory"); none for
        // a copy that moves none of its bytes, which reads nothing of the buffer.
        let moves_none = cache.moves_none_out();
        let Some(cb) = transfer.queue.command_buffer(ON)? else {
            self.not_copied_out(block, answers, "no command buffer");
            return Ok(());
        };
        if !moves_none && !cache.copy_through(MemoryFor::WriteBack) {
            self.not_copied_out(block, answers, "its buffer's memory refused");
            return Ok(());
        }
        wait_before::<P>(&cb, signal.as_ref())?;
        let users = wait_for_users::<P>(&cb, &self.ends, cache)?;
        let timed = self.staged.as_ref();
        let mut reserve = self.reserved.remove(&block).unwrap_or_default();
        reserve.extend(self.left_over.remove(&block).unwrap_or_default());
        // A buffer that lacks the pages takes them first ("Straight fills"), so the copy moves
        // the pages' own bytes beside the shapes' writes; not for a copy that moves none.
        let staging = (timed, &self.spares, &mut reserve);
        let refilled = if moves_none {
            Ok(Encoded::RECORDED)
        } else {
            refill::<P>(device, &cb, cache, block, &mut self.counts, staging)
        };
        let refilled = match refilled {
            Ok(refilled) => refilled,
            Err(raise) => {
                if !reserve.is_empty() {
                    self.left_over.insert(block, reserve);
                }
                return Err(raise);
            }
        };
        // The dirty shapes go into the buffer first, which takes them on to the pages (rule 3):
        // none into a buffer whose refill was refused, which would land over them as it is made
        // again, and no copy out of a buffer that lacks the pages or a shape's write (the module
        // doc, "Refused copies").
        let back = match refilled.recorded() {
            true => shapes::write_back::<P>(&cb, &cache.device, &cache.shapes, |s| s.dirty),
            false => Ok((Vec::new(), Encoded::REFUSED)),
        };
        let (back, mut whole) = match back {
            Ok(back) => back,
            Err(raise) => {
                if !reserve.is_empty() {
                    self.left_over.insert(block, reserve);
                }
                return Err(raise);
            }
        };
        cache.wrote_shapes(&back);
        let staged = match whole.recorded() {
            true => copy::<P>(
                device,
                &cb,
                cache,
                (Way::Out, block, None),
                &mut self.counts,
                (timed, &self.spares, &mut reserve),
                (transfer.rounds.as_ref()).map(|rounds| (&transfer.queue, rounds)),
            ),
            false => Ok((None, Encoded::REFUSED)),
        };
        if !reserve.is_empty() {
            self.left_over.insert(block, reserve);
        }
        let (mut staged, copied) = staged?;
        fold(&mut whole, copied);
        let whole = whole.recorded();
        // A copy that circulates its pieces commits its second round after `cb`, and each later
        // one as the host has moved the round before it in its piece out ([`Rounds`]); the last
        // signals the deferred copy's number, and the copy's own event stands for a value of
        // the transfer event.
        let (mut second, mut own) = (None, None);
        match staged.as_mut().and_then(|staged| staged.rounds.as_mut()) {
            Some(rounds) => {
                second = rounds.second.take();
                own = Some(rounds.own.clone_ref());
                rounds.signal =
                    (signal.as_ref()).map(|(event, number)| (event.clone_ref(), *number));
            }
            None => signal_after::<P>(&cb, signal.as_ref())?,
        }
        // The buffers live until the copy is done, past the cache's own end at a release.
        let view = match &cache.pages {
            Some(CachePages::View(pages)) => Some(pages.clone_ref()),
            Some(CachePages::Runs { .. } | CachePages::Copied(_)) | None => None,
        };
        let held = (cache.device.clone_ref(), view);
        let now = trace.and_then(|trace| trace.now.clone());
        let value = match &own {
            Some(_) => ROUNDS_DRAINED,
            None => {
                transfer.signalled += 1;
                let value = transfer.signalled;
                cb.encode_signal(Some(EventRef::Event(&transfer.event)), value)?;
                value
            }
        };
        let landing = Landing::new();
        let lands = Arc::clone(&landing);
        let gpu = Arc::clone(&self.copy_gpu);
        match (staged, &second) {
            // Each round's bytes move into the pages as its command buffer completes, on the
            // caches' own threads, in order, the block's turn, and the round after it in its
            // piece is committed then; the last round's lands the copy, its GPU times and the
            // CPU's time those of the last round ([`Circulation`]).
            (Some(staged), Some(second)) => {
                let end: CopyEnd = Box::new(move |gpu_times, took, all| {
                    drop(held);
                    if !all {
                        lands.refuse();
                    }
                    lands.land_timed(gpu_times, took);
                    answers.landed(all);
                });
                let circulation = Arc::new(Circulation {
                    block,
                    staged: Mutex::new(Some(staged)),
                    end: Mutex::new(Some(end)),
                    now,
                    gpu,
                    lands_out: Arc::clone(&self.lands_out),
                });
                cb.add_completed_handler(ON, round_ended(Arc::clone(&circulation), 0))?;
                second.add_completed_handler(ON, round_ended(circulation, 1))?;
            }
            // A copied cache's pages take the staging pieces' bytes on the host's CPU, before
            // `done`: on the caches' own threads, as the copy would hold the platform's thread
            // that sees every queue's completions (the module doc, "Staged copies").
            (Some(staged), None) => {
                let lands_out = Arc::clone(&self.lands_out);
                cb.add_completed_handler(
                    ON,
                    Box::new(move |info: CompletedInfo| {
                        let gpu_times = info.gpu_times_ns;
                        CopyGpu::add(&gpu.out, gpu_times);
                        let lands_now = move || {
                            let at = now.as_ref().map(|now| now());
                            staged.done();
                            drop(held);
                            let took = (now.as_ref().zip(at))
                                .map_or(std::time::Duration::ZERO, |(now, at)| {
                                    now().saturating_duration_since(at)
                                });
                            if !whole {
                                lands.refuse();
                            }
                            lands.land_timed(gpu_times, took);
                            answers.landed(whole);
                        };
                        lands_out.submit_waitless(block, Box::new(lands_now));
                    }),
                )?;
            }
            // Else answered as the platform sees the copy done, with no handler thread woken
            // between, as an early copy's landing is; the buffers go in the completed handler.
            (None, _) => {
                cb.add_completion_seen_handler(
                    ON,
                    Box::new(move |info: CompletedInfo| {
                        CopyGpu::add(&gpu.out, info.gpu_times_ns);
                        if !whole {
                            lands.refuse();
                        }
                        lands.land_timed(info.gpu_times_ns, std::time::Duration::ZERO);
                        answers.landed(whole);
                    }),
                )?;
                cb.add_completed_handler(ON, Box::new(move |_: CompletedInfo| drop(held)))?;
            }
        }
        self.owed_commits.push(cb);
        self.owed_commits.extend(second);
        if let Some(trace) = trace {
            trace.made(users, &landing);
        }
        if signal.is_some() {
            self.signal_with = None;
        }
        let length = cache.moved(Way::Out);
        if let Some(cache) = self.by_block.get_mut(&block) {
            cache.users.clear();
            cache.shapes.written_back(&back, &mut self.counts.shapes);
            // A copy refused leaves the cache written, for the next download or release to copy
            // again (the module doc, "Refused copies").
            if whole {
                cache.written = false;
                // A home over the pages takes the cache's texels with them.
                if let Some(home) = cache.wide.as_mut().filter(|home| home.pages) {
                    home.stale = false;
                }
                cache.read_back.writes = 0;
            }
            // This copy is the cache's last: an early copy before it is waited for on the GPU.
            cache.read_back.copy = None;
            cache.read_back.copies.clear();
            cache.out = Some(OutCopy {
                value,
                landing: Arc::clone(&landing),
                own,
            });
        }
        let runs = (self.watched.0.lock().get(&block)).map_or_else(Vec::new, |p| p.runs.clone());
        self.note_into(runs, &landing);
        if !whole {
            copy_refused(format_args!(
                "the IOSurface block at {block:#x}: a copy of its cache into its pages"
            ));
            return Ok(());
        }
        self.counts.downloads += 1;
        self.counts.downloaded_bytes += length;
        Ok(())
    }

    /// `synchronizeResource:` or `synchronizeTexture:slice:level:` of a texture over the block at
    /// `block`'s surface, an op of the guest's blit encoder `blit` (the module doc, "Synchronized
    /// surfaces"): the cache's write the pages lack is copied into them there, in `blit`, after
    /// the guest's work before the op and before its work after it. The shapes holding a write
    /// (dirty, or `written` by the command buffer's walk so far) go into the buffer first, which
    /// takes the pages first where it lacks them ([`refill`]); then the buffer goes into the pages
    /// by the copy a download makes: through their view, by their runs, or through staging pieces
    /// whose bytes the CPU moves into the pages once the command buffer completes, before its
    /// completion is posted (the stagings answered, [`SyncLanding`]). The cache's record of what
    /// it may hold that the pages lack is kept as it was, so the next download copies all of it
    /// again. Nothing where the block's pages are not named, it has no cache, or the pages hold all
    /// the cache holds. With the staging, how the command buffer fails ([`Failure`]): with Metal's
    /// out-of-memory error where the platform refused the buffer its memory, with its internal
    /// error where it refused a command, counted under [`COPY_REFUSED`] (the module doc, "Refused
    /// copies").
    fn synchronize(
        &mut self,
        device: &P::Device,
        blit: &P::BlitEncoder,
        block: u64,
        written: &[u64],
    ) -> RaiseResult<(Failure, Vec<Staging<P>>)> {
        if self.unattached(block).is_some() {
            return Ok((Failure::None, Vec::new()));
        }
        let Some(cache) = self.by_block.get_mut(&block) else {
            return Ok((Failure::None, Vec::new()));
        };
        let pick = |s: &shapes::Shape<P::Texture>| s.dirty || written.contains(&s.id());
        let shaped = cache.shapes.iter().any(pick);
        let holds = shaped || (cache.holds_write() && !cache.pages_hold_all());
        if cache.pages.is_none() || !holds {
            return Ok((Failure::None, Vec::new()));
        }
        if !cache.copy_through(MemoryFor::WriteBack) {
            copy_refused(format_args!(
                "the IOSurface block at {block:#x}: a synchronize's copy of its device cache into \
                 its pages, whose buffer's memory the platform refused"
            ));
            return Ok((Failure::OutOfMemory, Vec::new()));
        }
        let timed = self.staged.as_ref();
        let mut reserve = self.reserved.remove(&block).unwrap_or_default();
        reserve.extend(self.left_over.remove(&block).unwrap_or_default());
        let mut stagings = Vec::new();
        let mut whole = Encoded::RECORDED;
        // The buffer takes the pages first where it lacks them, so the copy moves the pages' own
        // bytes beside the shapes' writes ("Straight fills").
        let mut copied = Ok(());
        if cache.lacks {
            // A fill leaves the record whole where it copies nothing, as [`copy`]'s does.
            cache.changed = Changed::All;
            let ways = (Way::In, block, None);
            let staging = (timed, &self.spares, &mut reserve);
            match copy_on::<P>(
                device,
                blit,
                cache,
                ways,
                &mut self.counts,
                staging,
                (None, false),
            ) {
                Ok((staged, refilled)) => {
                    stagings.extend(staged);
                    fold(&mut whole, refilled);
                    if !cache.lacks {
                        self.counts.buffer_refills += 1;
                        self.counts.buffer_refilled_bytes += cache.moved(Way::In);
                    }
                }
                Err(raise) => copied = Err(raise),
            }
        }
        // The shapes' writes into the buffer, which takes them on to the pages (rule 3); none
        // into a buffer whose refill was refused, nor a copy out of one that lacks the pages.
        if copied.is_ok() && whole.recorded() {
            match shapes::write_back_on::<P>(blit, &cache.device, &cache.shapes, pick) {
                Ok((back, wrote)) => {
                    fold(&mut whole, wrote);
                    cache.wrote_shapes(&back);
                }
                Err(raise) => copied = Err(raise),
            }
        }
        if copied.is_ok() && whole.recorded() {
            let changed = cache.changed.clone();
            let ways = (Way::Out, block, None);
            let staging = (timed, &self.spares, &mut reserve);
            match copy_on::<P>(
                device,
                blit,
                cache,
                ways,
                &mut self.counts,
                staging,
                (None, false),
            ) {
                Ok((staged, out)) => {
                    stagings.extend(staged);
                    fold(&mut whole, out);
                }
                Err(raise) => copied = Err(raise),
            }
            cache.changed = changed;
        }
        if !reserve.is_empty() {
            self.left_over.insert(block, reserve);
        }
        copied?;
        self.counts.synchronized += 1;
        if whole.recorded() {
            return Ok((Failure::None, stagings));
        }
        copy_refused(format_args!(
            "the IOSurface block at {block:#x}: a synchronize's copy of its device cache into its \
             pages"
        ));
        Ok((Failure::Internal, stagings))
    }

    /// A copy of the block at `block`'s cache into its pages that the platform made no transfer
    /// queue or command buffer for, or whose cache's buffer it refused its memory (`why`): none
    /// is made. Where the pages hold all the cache holds all the same
    /// ([`SurfaceCache::pages_hold_all`]), `answers` done once the copies into them in flight
    /// land, as for a cache nothing wrote; else failed (`RGFX_STATUS_REFUSED` for a
    /// `SURFACE_DOWNLOAD`), counted under [`COPY_REFUSED`], the cache left written for the next
    /// download or release to copy (the module doc, "Refused copies"). Where it answered done
    /// before, the pages lacked the cache's writes.
    fn not_copied_out(&self, block: u64, answers: CopyAnswers, why: &str) {
        let Some(cache) = self.by_block.get(&block) else {
            answers.done();
            return;
        };
        if cache.pages_hold_all() {
            let early = (cache.read_back.copy.as_ref()).map(|copy| Arc::clone(&copy.landing));
            let landings: Vec<Arc<Landing>> =
                early.into_iter().chain(self.out_copy(block)).collect();
            after_landings(landings, answers);
            return;
        }
        copy_refused(format_args!(
            "the IOSurface block at {block:#x}: a copy of its cache into its pages ({why})"
        ));
        answers.failed(copy_refused_raise());
    }

    /// Makes the transfer queue where the first command queue's make did not
    /// ([`Caches::queue_made`]); whether there is one.
    fn make_transfer(&mut self, device: &P::Device) -> RaiseResult<bool> {
        if self.transfer.is_none() {
            self.transfer = Transfer::new(device, &self.on_fill_done)?;
        }
        Ok(self.transfer.is_some())
    }

    /// Queue `queue` is gone: the end events to let go of, its own where no cache names it
    /// ([`Self::sweep_gone`]), so no copy waits for it any more. One a cache still names stays,
    /// for that cache's next copy, which waits for the queue's last buffer that used it, and goes
    /// at a later sweep once the cache's copy, or its release, names it no more.
    fn queue_ended(&mut self, queue: u64) -> Vec<P::SharedEvent> {
        if self.ends.contains_key(&queue) {
            self.gone.insert(queue);
        }
        self.sweep_gone()
    }

    /// Whether a cache names queue `queue`: a command buffer of it used the cache since the
    /// cache's last copy, or since a deferred copy of it was asked, which the next copy waits
    /// for, or the cache's early copy ran on it, or the cache keeps a mark of its buffers' ends
    /// for the CPU's waits ([`SurfaceCache::ended`]).
    fn names_queue(&self, queue: u64) -> bool {
        let used = (self.by_block.values()).any(|cache| {
            cache.users.contains_key(&queue)
                || cache.ended.contains_key(&queue)
                || (cache.read_back.copy.as_ref()).is_some_and(|copy| copy.queue == queue)
        });
        used || (self.deferred.values().flatten()).any(|d| d.since.users.contains_key(&queue))
    }

    /// The end events of the queues gone that no cache names any more, taken out to be let go
    /// of: a queue's buffers that used a cache name its queue until the cache's next copy, which
    /// waits for them, or its release, so each gone queue's event is looked at again at each
    /// queue's make and end. Kept until the device's reset, they piled up one a queue that ever
    /// used a cache, as processes came and went.
    fn sweep_gone(&mut self) -> Vec<P::SharedEvent> {
        if self.gone.is_empty() {
            return Vec::new();
        }
        // A gone queue's marks its end event has reached name it no more.
        let reached: Vec<(u64, u64)> = (self.gone.iter())
            .filter_map(|&queue| Some((queue, self.ends.get(&queue)?.0.signaled_value())))
            .collect();
        for cache in self.by_block.values_mut() {
            for &(queue, value) in &reached {
                if cache
                    .ended
                    .get(&queue)
                    .is_some_and(|marks| marks.last() <= value)
                {
                    cache.ended.remove(&queue);
                }
            }
        }
        let unnamed: Vec<u64> = (self.gone.iter().copied())
            .filter(|&queue| !self.names_queue(queue))
            .collect();
        let mut events = Vec::with_capacity(unnamed.len());
        for queue in unnamed {
            self.gone.remove(&queue);
            if let Some((event, _)) = self.ends.remove(&queue) {
                events.push(event);
            }
        }
        events
    }

    /// The device's reset: every block's cache goes uncopied, as its surface's pages are the
    /// rebooted guest's again, and so do the queues' end events, each buffer and event let go of
    /// in a refusal scope, and every copy of a cache still deferred is dropped unmade, its
    /// answer owed to no one (no command buffer is begun across the reset, so none waits on the
    /// CPU), its event set to its number for the command buffers that wait for it on the GPU
    /// and its present told, and the buffers parked behind them leave their counts. The host's
    /// transfer queue stays, and so do the counts.
    pub(crate) fn reset(&mut self) {
        let caches = std::mem::take(&mut self.by_block);
        let ends = std::mem::take(&mut self.ends);
        let deferred = std::mem::take(&mut self.deferred);
        for parked in std::mem::take(&mut self.parked) {
            self.forget(&parked.counts);
        }
        self.gone.clear();
        self.owed.clear();
        self.deferred_bytes = 0;
        self.cache_bytes = 0;
        self.watched.0.lock().clear();
        // What waits for a deferred copy, on the GPU or for a present, waits for it no more.
        for d in deferred.values().flatten() {
            if let Some(event) = &d.event {
                let _ = event.set_signaled_value(d.number);
            }
            if let Asked::Fill { filled, .. } = &d.copy {
                filled.set(None);
                self.tell = true;
            }
        }
        if let Err(refusal) = refusals::refusing(move || drop((caches, ends, deferred))) {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "the IOSurface device caches were let go of at the device's reset, and a release \
                 was refused: {refusal}"
            );
        }
    }

    /// The block at `block`'s cache's marks for the CPU's waits ([`SurfaceCache::ended`]), by
    /// queue, in the queues' order (for the tests).
    #[cfg(test)]
    pub(crate) fn end_marks(&self, block: u64) -> Vec<(u64, EndMarks)> {
        let mut marks: Vec<(u64, EndMarks)> = (self.by_block.get(&block))
            .map(|cache| cache.ended.iter().map(|(&q, m)| (q, m.latest())).collect())
            .unwrap_or_default();
        marks.sort_unstable_by_key(|&(queue, _)| queue);
        marks
    }

    /// How many blocks have a cache (for the tests).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.by_block.len()
    }

    /// The threads that carry out staged copies out of the caches ([`INTO_PAGES_THREADS`]), for
    /// the tests to hold and wait for.
    #[cfg(test)]
    pub(crate) fn lands_out(&self) -> Arc<Worker> {
        Arc::clone(&self.lands_out)
    }
}

/// The blocks whose caches owe their first fill ([`SurfaceCache::first_fill`]), whose
/// emptiness a begin reads without the caches' lock ([`Unlocked::owed`]): each change, made under
/// that lock, tells it.
struct Owed {
    blocks: HashSet<u64>,
    unlocked: Arc<Unlocked>,
}

impl Owed {
    fn insert(&mut self, block: u64) {
        self.blocks.insert(block);
        self.told();
    }

    fn remove(&mut self, block: &u64) {
        self.blocks.remove(block);
        self.told();
    }

    fn clear(&mut self) {
        self.blocks.clear();
        self.told();
    }

    fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    fn iter(&self) -> impl Iterator<Item = &u64> {
        self.blocks.iter()
    }

    /// Whether any cache owes its first fill, told with the change, under the caches' lock.
    fn told(&self) {
        (self.unlocked.owed).store(!self.blocks.is_empty(), Ordering::Release);
    }
}

/// What a command buffer's begin reads of the caches without their lock
/// ([`Caches::before_answering`]): whether any cache owes its first fill, and the device's
/// recoveries the caches last looked at ([`SurfaceCaches::after_recovery`]). Each is stored with
/// `Release` under the caches' lock as what it tells changes there, and loaded with `Acquire`:
/// a begin that loads them sees the caches as a hold of the lock at that moment would, and what
/// made a fill owed before the buffer was taken (its process's `BUFFER_OVER_SURFACE_PAGES` on
/// ring 0, carried out before the buffer's begin) is seen.
#[derive(Default)]
struct Unlocked {
    /// Some cache owes its first fill ([`SurfaceCaches::owed`]).
    owed: AtomicBool,
    /// The uses of caches counted so far ([`SurfaceCaches::next_user`]): a begin that counts
    /// none takes it as its [`Begin::counted`].
    counted: AtomicU64,
    /// The device's recoveries the caches were last looked at for.
    recoveries: AtomicU64,
}

impl Unlocked {
    /// Whether a buffer with work that names no use finds nothing to do under the caches' lock:
    /// no cache owes its first fill, which its work might reach ([`SurfaceCaches::fill_reached`]),
    /// and the device has not recovered since the caches last looked
    /// ([`SurfaceCaches::after_recovery`]). The lock, which every queue's begin and every walk's
    /// end of a use takes, took 0.49 µs of a Super Resolution buffer's begin on the Iris Xe host
    /// to find that (**measured** 2026-11-14, laps of the begin, gpre m3-max-31335).
    /// `recoveries` is the device's count now ([`GpuDevice::recoveries`]).
    fn nothing_to_do(&self, recoveries: u64) -> bool {
        !self.owed.load(Ordering::Acquire) && self.recoveries.load(Ordering::Acquire) == recoveries
    }
}

/// The device caches behind their lock, and the order of their copies against the command buffers
/// that use them. A command buffer counts among a block's users from its begin to its finish
/// ([`Uses`]), each use under a number of its own in the order they are counted: where its use is
/// the walk's alone, between them, a copy follows it.
///
/// - **A copy into a cache** (a fill, at a command buffer's begin or a present) follows every
///   command buffer begun and not finished that uses the cache. **A copy out of a cache** (a
///   download, a release, the block's pages named again) follows every one of them that may
///   write it.
/// - **Where they are made.** A copy no such buffer holds up, and no copy asked before it, is made
///   at once. Any other is made in the finish of the last buffer it follows
///   ([`SurfaceCaches::run_deferred`]), on that buffer's thread, after its commit and its early
///   copies, in the order the copies were asked, so the thread that asked waits for none of them:
///   a fill at a begin, a present's fill, and a download and a release, which ring 0 asks for (a
///   download on its block's lane, or on the control thread where it commits no copy then,
///   [`Caches::try_download`]; a release on its context's lane) and are answered when their copy
///   is done. The block's pages named again, which the buffers over the block made on ring 0 after
///   it lie over, waits there for the buffers that may write the cache and for the copies asked.
/// - **What follows a deferred copy.** A use counted after a deferred copy was asked is ordered
///   after it on the GPU: its command buffer waits for the cache's event, which the copy's
///   command buffer signals to the copy's number ([`SurfaceCache::event`]), where the use reads
///   what the copy writes (a fill), or may write what the copy reads (any copy). It holds its
///   queue, as a buffer that waits for an event does, where a fill made at once holds nothing
///   ([`Caches::before_answering`]). Its marks of the cache (written) and its end
///   value are kept apart until the copy is made ([`Since`]), so the copy follows none of them.
///   A use that only reads follows no copy out, which leaves the cache as it is.
/// - **A buffer finished before a copy it follows is made** stays counted among the users of
///   every block it used, and among those that may write them, until the copy is made
///   ([`SurfaceCaches::parked`]). The copies are committed on one queue, the transfer queue, in
///   the order they are made, and one made behind such a buffer would wait there for its end,
///   which waits for the copy it follows, committed behind it on that queue: neither would run.
///
/// So a copy comes before or after each such buffer's whole use, as under one lock, and the
/// queues' end events order it on the GPU after the buffers committed before it
/// ([`SurfaceCaches::after`]); the cache's event orders the buffers committed before it after it.
/// A buffer's uses are counted together, after those of every buffer begun before it
/// ([`Self::before_answering`]); a copy follows only buffers begun before it was asked, and a buffer waits
/// only for copies asked before it was begun, and is let go of only once they are made, so no
/// two wait for each other, on the CPU or on the GPU, and the transfer queue runs its copies in
/// an order that waits for nothing committed after them. No begin, no present and no ring-0
/// message waits on the CPU for another buffer's walk, but where the platform makes no event
/// (then the begin waits there for the copy before counting its uses, as it did for the
/// buffers), a decode of the host's for its output's fill ([`Self::wait_filled`]), and the
/// block's pages named again. Nor does one wait for a cache's make: a new cache's buffer, and the
/// buffer over its pages, are made with the lock let go of ([`CacheMaker`]), and only taken under
/// it.
pub(crate) struct Caches<P: Platform> {
    state: Mutex<SurfaceCaches<P>>,
    /// The transfer queue's commits, made with `state`'s lock let go of ([`Locked`]).
    commits: Commits<P>,
    /// What a begin reads of `state` without its lock ([`Self::before_answering`]).
    unlocked: Arc<Unlocked>,
    /// The turns of the releases' copies into their pages ([`ReleasePace`]).
    pace: Arc<ReleasePace<P>>,
    moved: Condvar,
    /// What each fill tells as it finishes ([`Self::on_fill_done`]).
    on_fill_done: Arc<OnceLock<FillHook>>,
    /// A wide home was made ([`Self::wide_home`]): until then no walk notes its encoders' uses
    /// of textures over laid-out caches, nor takes the caches' lock at their ends.
    homes: AtomicBool,
    /// What makes a shape's image, in the per-shape form ([`Self::set_shapes`]).
    shape_maker: OnceLock<ShapeMaker<P>>,
    /// The shape maker places images ([`Self::set_shapes`], [`shapes`]'s "Placed images").
    shapes_placed: AtomicBool,
    /// The age rule's timer, where it runs ([`Self::start_age_timer`]), stopped as the caches go.
    age_timer: OnceLock<AgeStop>,
    /// Every cache's copies are staged ([`Self::set_staged`]).
    staged: AtomicBool,
    /// The spare surfaces over Direct3D 11 textures made ahead ([`Self::set_drawn`], `exported`).
    #[cfg(windows)]
    drawn_spares: OnceLock<exported::DrawnSpares<P>>,
}

/// Lets go of `gone`, shapes' images of the block at `block` that went, with no lock held, a
/// refusal logged.
fn let_go_of_shapes<T: Send + 'static>(block: u64, gone: Vec<T>) {
    if gone.is_empty() {
        return;
    }
    if let Err(refusal) = refusals::refusing(move || drop(gone)) {
        log::warn!(
            target: "reims_vgpu::graphics", kind:% = refusal;
            "the IOSurface block at {block:#x}'s shapes past their bound were let go of, and a \
             release was refused: {refusal}"
        );
    }
}

/// The promotions the block at `block`'s cache owes, at a begin that uses it, before its use is
/// counted ([`shapes`]' "Promotion"): where only committed users not ended keep the cache from
/// idle, and no begin waited for one of these promotions before, the first is waited for on the
/// CPU, with the lock let go of, at most [`shapes::PROMOTION_WAIT`], counted with its time; then
/// each is made where the cache is idle ([`SurfaceCaches::promote_ready`]). First the plain
/// images promoted before that no texture made over them before their promotion references any
/// more go ([`SurfaceCaches::let_go_of_held`]): those images, for the caller to let go of with
/// the lock let go of.
fn promote_at_begin<P: Platform>(
    state: &mut Locked<'_, P>,
    device: &P::Device,
    block: u64,
) -> Vec<P::Texture> {
    let gone = state.let_go_of_held(block);
    if !state.promotion_owed(block) {
        return gone;
    }
    // A plane's promotion is waited for once in the cache's life: a begin past that wait makes
    // it only where it finds the cache idle.
    let unwaited: Vec<ShapeKey> = match state.by_block.get(&block) {
        Some(cache) => (cache.promote.iter())
            .map(|&(key, _)| key)
            .filter(|key| !cache.waited.contains(key))
            .collect(),
        None => Vec::new(),
    };
    if !unwaited.is_empty()
        && let Err(Some((event, value))) = state.promotion_idle(block)
    {
        if let Some(cache) = state.by_block.get_mut(&block) {
            for key in unwaited {
                if cache.waited.len() == shapes::PROMOTED_KEPT {
                    cache.waited.pop_front();
                }
                cache.waited.push_back(key);
            }
        }
        let now = state.shape_now.clone();
        let start = now.as_ref().map(|now| now());
        let bound = u64::try_from(shapes::PROMOTION_WAIT.as_millis()).unwrap_or(u64::MAX);
        let ended = state.unlocked(|| event.wait_until_signaled_value(value, bound));
        let waited = match (now, start) {
            (Some(now), Some(start)) => now().saturating_duration_since(start),
            _ => std::time::Duration::ZERO,
        };
        let ns = u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX);
        let counts = &mut state.counts.shapes;
        counts.promotion_waits += 1;
        counts.promotion_wait_ns += ns;
        let rise = ns.saturating_sub(counts.promotion_wait_most_ns);
        counts.promotion_wait_most_ns += rise;
        counts.promotion_waits_over += u64::from(!ended);
        reims_vgpu_vulkan::answer::count_kind(shapes::PROMOTION_WAITS);
        reims_vgpu_vulkan::answer::count_kind_by(shapes::PROMOTION_WAIT_NS, ns);
        reims_vgpu_vulkan::answer::count_kind_by(shapes::PROMOTION_WAIT_NS_MOST, rise);
    }
    state.promote_ready(device, block);
    gone
}

/// What makes a shape's image ([`shapes`]): a texture of the descriptor on the device, of the
/// platform's own, at no resource index the guest names (`ApiPlatform::shape_image`), or, where
/// asked (`true`), one placed in memory whose bytes are as they are
/// (`ApiPlatform::placed_shape_image`, [`shapes`]'s "Placed images"); `None` where the platform
/// makes none.
pub(crate) type ShapeMaker<P> = Arc<
    dyn Fn(&<P as Platform>::Device, &TextureDesc, bool) -> Option<<P as Platform>::Texture>
        + Send
        + Sync,
>;

/// How a new cache's buffer is made ([`SurfaceCaches::maker`]): read under the caches' lock and
/// used with it let go of, as a new block of the device's memory may take tens of milliseconds
/// (**measured** 2026-11-09, a macOS 26.7.2 guest's Safari scroll on a Radeon 780M: each 64 MiB
/// block of 7.125 MiB dma-buf caches, every 8th cache, took 8 to 28 ms), and every queue's begin
/// takes that lock ([`Caches::before_answering`]). Made under the lock, those makes held 11 of
/// the scroll's begins for 14 to 25 ms each; made outside it, none of the same scroll's begins
/// took 2 ms or more for its caches (**measured** 2026-11-09, the same guest and host).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    windows,
    expect(
        dead_code,
        reason = "Windows makes no exportable or dma-buf buffer: `make_laid` reads these on Unix"
    )
)]
struct CacheMaker {
    /// Caches of surfaces of two planes are made exportable, for the host's video to import
    /// ([`Caches::set_exportable`]).
    exportable: bool,
    /// Laid-out caches of two planes are made with their memory a dma-buf
    /// ([`Caches::set_dma_buf`]).
    dma_buf: bool,
    /// Laid-out caches of two planes are made for the host's video, their planes over
    /// Direct3D 11 textures it draws its pictures into ([`Caches::set_drawn`]).
    #[cfg(windows)]
    drawn: bool,
    /// The per-shape form: no cache is laid out at the GPU's pitch, as no texture lies over it
    /// ([`shapes`]).
    shaped: bool,
}

impl CacheMaker {
    /// A new cache's buffer of `length` bytes, Private: where `layout` gives the surface's
    /// planes and they are two, as the host's video's output (NV12, P010) has, exportable where
    /// the host's video imports caches ([`Caches::set_exportable`]) and the platform makes one;
    /// else, where they are two and the host's video decodes into caches
    /// ([`Caches::set_dma_buf`]), whether the kext's ask gave them or a GPU of its own memory's
    /// block carried them, one whose memory is also a dma-buf, laid as the next is, where the
    /// platform makes one; else, where `layout` is given (the kext's ask,
    /// or on a GPU of its own memory a cached or deferred block's own `SURFACE_PAGES`, gave the
    /// surface's planes, so the cache's copies into the pages take its texels alone:
    /// [`SurfaceCache::texels`]), one that declares the bytes between a texture's rows
    /// unobserved, which a texture over the cache whose rows lie with bytes between them may hold
    /// and change in place, with its first plane's first byte placed where the platform's
    /// textures over its memory may start in place where that is past the surface's first
    /// ([`aligned_byte`]), so that textures over its surface's planes lie in it rather than in
    /// copies of their own ([`GpuDevice::new_buffer_of_length_padding_unobserved`]), but in the
    /// per-shape form, where no texture lies over it, one whose memory the platform makes at its
    /// first use ([`GpuDevice::new_deferred_buffer_of_length`], "Deferred memory"); else as any
    /// other buffer. An exportable cache places that byte alike
    /// (`GpuDevice::new_exportable_buffer_of_length`), and in the per-shape form its memory, and
    /// a dma-buf cache's, is made at its first use too, exported as it is made
    /// (`GpuDevice::new_deferred_exportable_buffer_of_length`). With the buffer, the cache's life
    /// where it was made for the host's video, exportable or a dma-buf ([`SurfaceCache::life`]).
    fn make<P: Platform>(
        self,
        device: &P::Device,
        length: u64,
        layout: Option<&[PagesPlane]>,
    ) -> RaiseResult<NewCache<P>> {
        let repitched = layout.filter(|_| !self.shaped).and_then(|planes| {
            Repitched::of(planes, length, |row_bytes, rows| {
                device.linear_rows_pitch(row_bytes, rows)
            })
        });
        let made = self.make_laid::<P>(device, length, layout, repitched.as_ref())?;
        Ok(NewCache {
            repitched: made
                .made
                .is_some()
                .then_some(repitched)
                .flatten()
                .map(Arc::new),
            ..made
        })
    }

    /// [`Self::make`]'s buffer, of the surface's `length` bytes, or of `repitched`'s where it
    /// lays the cache out at the GPU's pitch, whose first plane lies from the buffer's first
    /// byte, so on the boundary, with no byte placed.
    fn make_laid<P: Platform>(
        self,
        device: &P::Device,
        length: u64,
        layout: Option<&[PagesPlane]>,
        repitched: Option<&Repitched>,
    ) -> RaiseResult<NewCache<P>> {
        let aligned = match repitched {
            Some(_) => None,
            None => layout.and_then(aligned_byte),
        };
        let length = repitched.map_or(length, Repitched::length);
        let two_planes = layout.is_some_and(|planes| planes.len() == 2);
        let mut counts = MakerCounts::default();
        let life = || Some(MemoryLife::new());
        // In the per-shape form the guest's textures over a video cache are views of its shapes'
        // images, its planes' in its surface where it takes one, and the buffer's memory, exported
        // as the host's video takes it, is made at its first use alone ("Deferred memory").
        #[cfg(unix)]
        let video_made = |handle| match self.shaped {
            true => device.new_deferred_exportable_buffer_of_length(
                ON,
                length,
                STORAGE_PRIVATE,
                aligned,
                handle,
            ),
            false => match handle {
                SurfaceHandle::OpaqueFd => {
                    device.new_exportable_buffer_of_length(ON, length, STORAGE_PRIVATE, aligned)
                }
                SurfaceHandle::DmaBuf => device.new_dma_buf_buffer_of_length_padding_unobserved(
                    ON,
                    length,
                    STORAGE_PRIVATE,
                    aligned,
                ),
            },
        };
        #[cfg(unix)]
        if self.exportable && two_planes {
            let made = video_made(SurfaceHandle::OpaqueFd)?;
            if let Some(cache) = made {
                counts.exportable = true;
                counts.aligned = aligned.is_some();
                return Ok(NewCache::new(Some((cache, life())), counts));
            }
            counts.unexportable = true;
        }
        #[cfg(unix)]
        if self.dma_buf && two_planes {
            let made = video_made(SurfaceHandle::DmaBuf)?;
            if let Some(cache) = made {
                counts.dma_buf = true;
                counts.aligned = aligned.is_some();
                return Ok(NewCache::new(Some((cache, life())), counts));
            }
            counts.no_dma_buf = true;
        }
        // In the per-shape form no texture lies over the buffer, which holds its memory from its
        // first use alone ("Deferred memory").
        let made = match layout {
            _ if self.shaped => {
                device.new_deferred_buffer_of_length(ON, length, STORAGE_PRIVATE)?
            }
            Some(_) => {
                let made = device.new_buffer_of_length_padding_unobserved(
                    ON,
                    length,
                    STORAGE_PRIVATE,
                    aligned,
                )?;
                counts.aligned = aligned.is_some() && made.is_some();
                made
            }
            None => device.new_buffer_of_length(ON, length, STORAGE_PRIVATE)?,
        };
        // A laid-out cache of two planes for the host's video on Windows is a buffer as any
        // other's, whose surface's planes lie over the textures its pictures are drawn into
        // (`graphics::drawn`).
        #[cfg(windows)]
        if self.drawn && two_planes {
            counts.drawn = made.is_some();
            return Ok(NewCache::new(made.map(|cache| (cache, life())), counts));
        }
        Ok(NewCache::new(made.map(|cache| (cache, None)), counts))
    }
}

/// What a cache's make counts ([`CacheCounts`]'s `exportable`, `unexportable`, `dma_buf`,
/// `no_dma_buf` and `aligned`), added as the cache is taken ([`NewCache::take`]).
#[derive(Clone, Copy, Debug, Default)]
struct MakerCounts {
    exportable: bool,
    unexportable: bool,
    dma_buf: bool,
    no_dma_buf: bool,
    aligned: bool,
    /// A cache for the host's video whose planes lie over Direct3D 11 textures
    /// ([`CacheMaker::drawn`]).
    #[cfg(windows)]
    drawn: bool,
}

/// A new cache's buffer made with the caches' lock let go of ([`CacheMaker::make`]), with its
/// life where its memory was made for the host's video, and what its make counts. One the caches
/// do not take is let go of by the caller once it has let go of their lock.
pub(crate) struct NewCache<P: Platform> {
    made: Option<(P::Buffer, Option<MemoryLife>)>,
    counts: MakerCounts,
    /// The cache's layout at the GPU's pitch, where it has one ([`Repitched`]).
    repitched: Option<Arc<Repitched>>,
}

/// A new cache's buffer, its life where its memory was made for the host's video, and its layout
/// at the GPU's pitch where it has one ([`NewCache::take`]).
type TakenCache<P> = (
    <P as Platform>::Buffer,
    Option<MemoryLife>,
    Option<Arc<Repitched>>,
);

impl<P: Platform> NewCache<P> {
    fn new(made: Option<(P::Buffer, Option<MemoryLife>)>, counts: MakerCounts) -> Self {
        NewCache {
            made,
            counts,
            repitched: None,
        }
    }

    /// How the cache made shares its memory with the host's video, where it was made for it
    /// ([`exported::VideoMemory`]).
    fn video_memory(&self) -> Option<exported::VideoMemory> {
        let made = self.made.as_ref().is_some_and(|(_, life)| life.is_some());
        #[cfg(windows)]
        if made && self.counts.drawn {
            return Some(exported::VideoMemory::Drawn);
        }
        made.then(|| exported::VideoMemory::of(self.counts.exportable, self.counts.dma_buf))
            .flatten()
    }

    /// The bytes of the cache made, where its layout at the GPU's pitch gives them, else `surface`'s.
    fn bytes_or(&self, surface: u64) -> u64 {
        self.repitched.as_deref().map_or(surface, Repitched::length)
    }

    /// The buffer, its life and its layout, `None` where the platform made none; its make
    /// counted into `counts`.
    fn take(self, counts: &mut CacheCounts) -> Option<TakenCache<P>> {
        let made = self.counts;
        counts.exportable += u64::from(made.exportable);
        counts.unexportable += u64::from(made.unexportable);
        counts.dma_buf += u64::from(made.dma_buf);
        counts.no_dma_buf += u64::from(made.no_dma_buf);
        counts.aligned += u64::from(made.aligned);
        let (buffer, life) = self.made?;
        counts.repitched += u64::from(self.repitched.is_some());
        Some((buffer, life, self.repitched))
    }
}

/// A new cache made with the caches' lock let go of ([`Caches::make`]): its buffer, and the other
/// end of its copies, made where the buffer was.
pub(crate) struct Made<P: Platform> {
    cache: NewCache<P>,
    pages: Option<CachePages<P>>,
}

/// The blocks a begin answered before its fills holds ([`Caches::before_answering`]), let go of as
/// it is dropped, with the caches' lock not held, and the begins waiting for them woken.
struct Answering<'a, P: Platform> {
    caches: &'a Caches<P>,
    blocks: Vec<u64>,
}

impl<P: Platform> Drop for Answering<'_, P> {
    fn drop(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        let mut state = self.caches.lock();
        for block in &self.blocks {
            state.answering.remove(block);
        }
        drop(state);
        self.caches.moved.notify_all();
    }
}

/// What a command buffer's work reaches of the device caches besides the uses it names
/// ([`Caches::before_answering`]).
#[derive(Debug, Default)]
pub(crate) struct Reach {
    /// The context it was committed in.
    pub(crate) context: Option<u32>,
    /// It holds render, compute or blit work, which may reach a texture over a surface with no
    /// use named (through an argument buffer).
    pub(crate) work: bool,
    /// It holds a video encoder, whose decodes write the caches' buffers and whose encodes read
    /// them, not the images of a cache's shapes.
    pub(crate) video: bool,
    /// Where its work is decodes alone: the blocks of the surfaces its decodes write whole, each
    /// with the two planes they write, its luma's and its chroma's, as laid out in the surface's
    /// bytes.
    pub(crate) decoded: Vec<(u64, [PagesPlane; 2])>,
    /// The blocks whose caches' buffers its video ops name, each once: the surfaces its decodes
    /// write and its encodes read, each with whether an encode reads it. Each buffer a video op
    /// reads or writes holds its memory and the pages before the buffer runs (the module doc,
    /// "Straight fills").
    pub(crate) named: Vec<(u64, bool)>,
}

/// What a command buffer's begin readied of the caches ([`Caches::before_answering`]).
pub(crate) struct Begin<P: Platform> {
    /// It waits on the GPU for a copy of a cache.
    pub(crate) waits: bool,
    /// It follows a deferred copy of a cache ([`Uses`]'s `follows`).
    pub(crate) follows: bool,
    /// How a fill or a copy the begin made fails the command buffer ([`Failure`]): the platform
    /// refused a cache's buffer its memory (the module doc, "Deferred memory"), or a command of
    /// it ("Refused copies").
    pub(crate) failure: Failure,
    /// Its count among the users of the blocks it uses.
    pub(crate) uses: Option<Uses<P>>,
    /// The uses of caches counted when its begin ended, its own among them
    /// ([`SurfaceCaches::next_user`]): a copy of a cache asked from then on follows it, or
    /// buffers begun after it, so its walk's waits on the CPU wait for none
    /// ([`Caches::wait_filled`]).
    pub(crate) counted: u64,
}

/// A command buffer's count among the users of the blocks it uses ([`Caches`]), until its finish
/// ([`Caches::finish`]) or its drop.
pub(crate) struct Uses<P: Platform> {
    caches: Arc<Caches<P>>,
    /// Its count among each block's users.
    blocks: Vec<Count>,
    /// The deferred copies it waits for on the GPU, each by block and number.
    follows: Vec<(u64, u64)>,
    /// The blocks its walk saw written through textures over a laid-out cache or its wide home
    /// ([`Self::saw_written`]), or through a shape's views ([`Self::saw_shapes_written`]); a use
    /// that may write another block's cache wrote it unseen
    /// ([`SurfaceCaches::unseen_writes`]).
    seen: Vec<u64>,
    /// The shapes its walk saw written, each by its block, held until its finish marks them
    /// dirty ([`SurfaceCaches::shapes_written`]): a shape held so stays past the bound.
    shapes: Vec<(u64, shapes::ShapeRef)>,
    /// The shapes, by block and id, whose views its walk named ([`Self::saw_named`]).
    named: Vec<(u64, u64)>,
    /// The blocks whose caches' buffers its walk named an object over ([`Self::saw_over_cache`]).
    over: Vec<u64>,
    /// Its work is video alone ([`Reach::video`]): its uses' writes are its decodes', into the
    /// caches' buffers ([`SurfaceCaches::unseen_writes`]).
    video: bool,
    /// What it waits for on the GPU of other queues' buffers ([`Self::waits_on`]).
    holds: Vec<(u64, Arc<Marks>, u64)>,
}

impl<P: Platform> Uses<P> {
    /// The command buffer waits on the GPU for `holds`, buffers of other queues, each its queue,
    /// the queue's marks and the value of its surface timeline waited for
    /// ([`super::surface_order::OrderWait::held`]): kept where they have not finished as it is
    /// finished, so a later fill of a cache it used finds what its end waits for
    /// ([`SurfaceCaches::held`]).
    pub(crate) fn waits_on(&mut self, holds: impl IntoIterator<Item = (u64, Arc<Marks>, u64)>) {
        self.holds.extend(holds);
    }

    /// The command buffer's walk saw `blocks` written through textures over their caches or
    /// their wide homes, and copied each write into the other side ([`Caches::reconcile`]).
    pub(crate) fn saw_written(&mut self, blocks: impl IntoIterator<Item = u64>) {
        self.seen.extend(blocks);
    }

    /// The command buffer's walk saw the shapes `written` written, each by its block, through
    /// views of their images ([`shapes`]).
    pub(crate) fn saw_shapes_written(
        &mut self,
        written: impl IntoIterator<Item = (u64, shapes::ShapeRef)>,
    ) {
        for (block, shape) in written {
            self.seen.push(block);
            self.shapes.push((block, shape));
        }
    }

    /// The command buffer's walk named objects over the caches' buffers of `blocks` themselves,
    /// not through a shape's image: where it may write such a block, its work may have written
    /// any byte of the cache's buffer ([`SurfaceCaches::over_written`]).
    pub(crate) fn saw_over_cache(&mut self, blocks: impl IntoIterator<Item = u64>) {
        self.over.extend(blocks);
    }

    /// The command buffer's walk named views of the shapes `named`, each by its block and id,
    /// written or not: their access is the walk's to judge, and a write it did not see is not
    /// taken as theirs ([`SurfaceCaches::unseen_writes`]).
    pub(crate) fn saw_named(&mut self, named: impl IntoIterator<Item = (u64, u64)>) {
        self.named.extend(named);
    }
}

impl<P: Platform> Drop for Uses<P> {
    fn drop(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        let tell = {
            let mut state = self.caches.lock();
            // As at a finish ([`Caches::finish`]): the pieces of the copies deferred behind the
            // buffer are made with the lock let go of first.
            if let Some(device) = state.deferred_device(&self.blocks) {
                let deferred = state.deferred_ways(&self.blocks);
                reserve_ahead(&mut state, &device, &deferred);
            }
            state.unhold(&self.blocks);
            state.take_tell()
        };
        self.caches.moved.notify_all();
        self.caches.tell(tell);
    }
}

/// The blocks of `uses` that have caches, each once, in block order, with the first use of each.
fn by_block<'u>(
    caches: &SurfaceCaches<impl Platform>,
    uses: &'u [RgfxOpSurfaceUse],
) -> Vec<&'u RgfxOpSurfaceUse> {
    let mut out: Vec<&RgfxOpSurfaceUse> =
        uses.iter().filter(|u| caches.has(u.block_offset)).collect();
    // Stable: the first use of a block stays first.
    out.sort_by_key(|u| u.block_offset);
    out.dedup_by_key(|u| u.block_offset);
    out
}

/// The transfer queue's command buffers, committed with the caches' lock let go of: each one a
/// copy encodes whole under the lock is owed its commit ([`SurfaceCaches::owed_commits`]), handed
/// here in the order encoded as the lock is let go of ([`Locked`]), and committed then, in that
/// order, by the first thread to take [`Self::committing`], so the transfer event's values are
/// signalled in order. A commit runs the platform's work at it, a sync of the guest's pages it
/// imported as copies among it (2.4 ms a commit and up to 9.4 ms on the Radeon 780M host, at most
/// 0.1 ms of it rt's own commit: **measured** 2026-11-19, a macOS guest's desktop walk, job
/// m3-max-55211), which under the lock held every begin of a buffer that uses a cache.
struct Commits<P: Platform> {
    /// Owed, in the order encoded.
    owed: Mutex<VecDeque<P::CommandBuffer>>,
    /// Held while committing, so the commits are made in the order owed.
    committing: Mutex<()>,
}

thread_local! {
    /// Whether this thread is committing the transfer queue's command buffers
    /// ([`Commits::commit_owed`]): a handler a commit runs on it that lets go of the caches' lock
    /// leaves what it owes to that commit's loop, which takes it next.
    static COMMITTING: Cell<bool> = const { Cell::new(false) };
}

/// Marks this thread committing ([`COMMITTING`]) until dropped.
struct CommittingHere;

impl CommittingHere {
    fn mark() -> CommittingHere {
        COMMITTING.set(true);
        CommittingHere
    }
}

impl Drop for CommittingHere {
    fn drop(&mut self) {
        COMMITTING.set(false);
    }
}

impl<P: Platform> Commits<P> {
    fn new() -> Self {
        Commits {
            owed: Mutex::new(VecDeque::new()),
            committing: Mutex::new(()),
        }
    }

    /// Hands over `owed`, encoded under the caches' lock, which the caller holds: after those
    /// handed over before it.
    fn owe(&self, owed: Vec<P::CommandBuffer>) {
        if !owed.is_empty() {
            self.owed.lock().extend(owed);
        }
    }

    /// Commits every command buffer owed, in order, once a commit on another thread ends: those
    /// it hands over meanwhile among them. A refusal is logged where it was returned. Nothing on
    /// a thread already committing them.
    fn commit_owed(&self) {
        if COMMITTING.get() || self.owed.lock().is_empty() {
            return;
        }
        let _turn = self.committing.lock();
        let _here = CommittingHere::mark();
        loop {
            let next = self.owed.lock().pop_front();
            let Some(cb) = next else {
                break;
            };
            if let Err(raise) = cb.commit(ON) {
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = raise;
                    "a copy of the IOSurface device caches on the transfer queue was not \
                     committed: the platform raised at its commit ({raise:?})"
                );
            }
        }
    }
}

/// The caches' lock, held ([`Caches::lock`]). As it is let go of, the transfer queue's command
/// buffers encoded under it are handed over and committed ([`Commits`]); so are they before a
/// wait on it ([`Self::wait`]) and before work with it let go of ([`Self::unlocked`]), so
/// nothing waits for a copy its own thread owes.
pub(crate) struct Locked<'a, P: Platform> {
    /// `None` only as it is let go of.
    guard: Option<MutexGuard<'a, SurfaceCaches<P>>>,
    commits: &'a Commits<P>,
}

impl<P: Platform> Deref for Locked<'_, P> {
    type Target = SurfaceCaches<P>;

    fn deref(&self) -> &SurfaceCaches<P> {
        match &self.guard {
            Some(guard) => guard,
            None => unreachable!("the caches' lock is held until let go of"),
        }
    }
}

impl<P: Platform> DerefMut for Locked<'_, P> {
    fn deref_mut(&mut self) -> &mut SurfaceCaches<P> {
        match &mut self.guard {
            Some(guard) => guard,
            None => unreachable!("the caches' lock is held until let go of"),
        }
    }
}

/// What [`Locked::hand_over`] gives to let go of once the lock is let go of: the scratch pieces,
/// and the images of the shapes the age rule took out at a use ([`SurfaceCaches::aged`]).
type LetGo<P> = (Vec<<P as Platform>::Buffer>, Vec<<P as Platform>::Texture>);

impl<P: Platform> Locked<'_, P> {
    /// Hands over the command buffers owed their commits under the lock, and gives back the
    /// pieces left over ([`SurfaceCaches::left_over`]); whether any commits were owed, and what
    /// to let go of once the lock is let go of ([`LetGo`]).
    fn hand_over(&mut self) -> (bool, LetGo<P>) {
        for (_, left) in std::mem::take(&mut self.left_over) {
            self.give_back(left);
        }
        let gone = (
            std::mem::take(&mut self.let_go),
            std::mem::take(&mut self.aged),
        );
        let owed = std::mem::take(&mut self.owed_commits);
        let any = !owed.is_empty();
        self.commits.owe(owed);
        (any, gone)
    }

    /// `f` with the lock let go of, the commits owed made first ([`Commits::commit_owed`]).
    pub(crate) fn unlocked<R>(&mut self, f: impl FnOnce() -> R) -> R {
        let (_, gone) = self.hand_over();
        let commits = self.commits;
        match &mut self.guard {
            Some(guard) => MutexGuard::unlocked(guard, || {
                drop(gone);
                commits.commit_owed();
                f()
            }),
            None => unreachable!("the caches' lock is held until let go of"),
        }
    }

    /// Waits on `moved` with the lock let go of, as `Condvar::wait`, and may wake without
    /// cause, as it does; where this thread owes commits, or holds scratch pieces to let go of,
    /// makes or lets go of them with the lock let go of instead, and returns.
    fn wait(&mut self, moved: &Condvar) {
        let (owed, gone) = self.hand_over();
        if owed || !gone.0.is_empty() || !gone.1.is_empty() {
            self.unlocked(|| drop(gone));
            return;
        }
        match &mut self.guard {
            Some(guard) => moved.wait(guard),
            None => unreachable!("the caches' lock is held until let go of"),
        }
    }
}

impl<P: Platform> Drop for Locked<'_, P> {
    fn drop(&mut self) {
        let (_, gone) = self.hand_over();
        drop(self.guard.take());
        drop(gone);
        self.commits.commit_owed();
    }
}

impl<P: Platform> Caches<P> {
    /// No caches.
    pub(crate) fn new() -> Self {
        let on_fill_done = Arc::default();
        let unlocked = Arc::new(Unlocked::default());
        Caches {
            state: Mutex::new(SurfaceCaches::new(
                Arc::clone(&on_fill_done),
                Arc::clone(&unlocked),
            )),
            commits: Commits::new(),
            unlocked,
            pace: Arc::new(ReleasePace::new()),
            moved: Condvar::new(),
            on_fill_done,
            homes: AtomicBool::new(false),
            shape_maker: OnceLock::new(),
            shapes_placed: AtomicBool::new(false),
            age_timer: OnceLock::new(),
            staged: AtomicBool::new(false),
            #[cfg(windows)]
            drawn_spares: OnceLock::new(),
        }
    }

    /// Takes the per-shape form from now on ([`shapes`]), each shape's image made by `maker`,
    /// which places one where `places` ([`shapes`]'s "Placed images"), the shapes' clock
    /// following `now`, the platform's, for their age rule ([`shapes`]'s "The bound"): set once,
    /// at the device's make, before any cache; a second is ignored.
    pub(crate) fn set_shapes(&self, maker: ShapeMaker<P>, places: bool, now: Now) {
        if self.shape_maker.set(maker).is_ok() {
            self.shapes_placed.store(places, Ordering::Release);
            let mut state = self.lock();
            state.shaped = true;
            state.shape_now = Some(now);
        }
    }

    /// Whether the caches take the per-shape form ([`Self::set_shapes`]).
    pub(crate) fn shaped(&self) -> bool {
        self.shape_maker.get().is_some()
    }

    /// Runs the age rule on its timer from now on ([`AgeTimer`]), on a thread of its own that
    /// waits on `platform`'s clock, beside its pass at a use: in the per-shape form, set once,
    /// after [`Self::set_shapes`] and before any cache, whose shapes alone tell the timer as they
    /// come to wait; a second is ignored. Where the thread cannot be made the rule runs at the
    /// uses alone, logged.
    pub(crate) fn start_age_timer(self: &Arc<Self>, platform: Arc<P>) {
        let Some(now) = self.lock().shape_now.clone() else {
            return;
        };
        let timer = Arc::new(AgeTimer::new(now));
        if self.age_timer.set(AgeStop(Arc::clone(&timer))).is_err() {
            return;
        }
        let spawned = {
            let caches = Arc::downgrade(self);
            let timer = Arc::clone(&timer);
            std::thread::Builder::new()
                .name(SHAPE_AGE_THREAD.into())
                .spawn(move || {
                    reims_vgpu_vulkan::pacing::name_this_thread();
                    timer.run(&caches, &platform)
                })
        };
        if let Err(error) = spawned {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = "shape-age";
                "the shapes' age rule has no timer ({error}): it runs at the surfaces' uses alone"
            );
            return;
        }
        let timer = Arc::downgrade(&timer);
        let idle: shapes::Idle = Arc::new(move || {
            if let Some(timer) = timer.upgrade() {
                timer.idle();
            }
        });
        self.lock().shape_idle = Some(idle);
    }

    /// The age rule's timer's deadline, and the passes it ran, where it runs
    /// ([`Self::start_age_timer`]).
    #[cfg(test)]
    pub(crate) fn age_timer(&self) -> Option<(Option<u64>, u64)> {
        let timer = &self.age_timer.get()?.0;
        let due = timer.state.lock().due;
        Some((due, timer.passes.load(Ordering::Relaxed)))
    }

    /// Stages every cache's copies from now on (the module doc, "Staged copies"), the host's
    /// CPU's part of each timed by `now`: set once, at the device's make, before any cache.
    pub(crate) fn set_staged(&self, now: Now) {
        let spares = Arc::new(Spares::new(SPARE_BYTES, PIECE));
        let mut state = self.lock();
        state.staged = Some(now);
        let was = std::mem::replace(&mut state.spares, spares);
        drop(state);
        drop(was);
        self.staged.store(true, Ordering::Release);
    }

    /// Lays the staged copies' bytes in pieces of `piece` bytes from now on, two of them kept
    /// spare, in place of rt's unit ([`PIECE`]): a test's surfaces are shorter than it.
    #[cfg(test)]
    pub(crate) fn set_staging_piece(&self, piece: u64) {
        let mut state = self.lock();
        let was = std::mem::replace(&mut state.spares, Arc::new(Spares::new(2 * piece, piece)));
        drop(state);
        drop(was);
    }

    /// Whether every cache's copies are staged ([`Self::set_staged`]).
    pub(crate) fn staged(&self) -> bool {
        self.staged.load(Ordering::Acquire)
    }

    /// The guest presented a surface: counted where the caches' copies are staged
    /// ([`PRESENTS`]), which the staged copies' share of a frame falls out of.
    pub(crate) fn count_present(&self) {
        if self.staged() {
            reims_vgpu_vulkan::answer::count_kind(PRESENTS);
        }
    }

    /// The shape `key` of the block at `block`'s cache, its image made of `desc` where the cache
    /// holds none yet, with the lock let go of, and added ([`SurfaceCaches::add_shape`]): a
    /// reference to it and its image. A video cache's plane is its surface's, whose fill at its
    /// make may clear by `platform`'s render passes ([`Self::plane_shape`]). Its image is placed
    /// where its first fill is made with its make ([`Self::placed_shape`]), in a block taken now,
    /// where its fill would copy more than zeros ([`Self::fills_zeros`]); else it is the
    /// platform's own as before. `None` where the caches take the default form, the block has no
    /// cache, or the platform made no image (counted). What goes is let go of with no lock held,
    /// a refusal logged. A storage shape beside a plain shape of its extent asks the plain one's
    /// promotion ([`SurfaceCaches::ask_promotion`]).
    pub(crate) fn shape(
        &self,
        platform: &P,
        device: &P::Device,
        block: u64,
        key: ShapeKey,
        desc: &TextureDesc,
    ) -> Option<Held<P::Texture>> {
        let held = self.shape_of(platform, device, block, key, desc)?;
        if key.storage {
            self.lock().ask_promotion(device, block, key);
        }
        Some(held)
    }

    /// Whether a plain texture of the shape `key` over the block at `block`'s cache takes the
    /// storage shape of its extent at its make, the cache having promoted a plain shape of it
    /// ([`shapes`]' "Promotion"), counted where it does.
    pub(crate) fn promoted_at_make(&self, block: u64, key: &ShapeKey) -> bool {
        self.lock().promoted_at_make(block, key)
    }

    /// [`Self::shape`]'s shape, before the promotion it asks.
    fn shape_of(
        &self,
        platform: &P,
        device: &P::Device,
        block: u64,
        key: ShapeKey,
        desc: &TextureDesc,
    ) -> Option<Held<P::Texture>> {
        let maker = self.shape_maker.get()?;
        match self.lock().find_shape(block, &key) {
            None => return None,
            Some(Some(found)) => return Some(found),
            Some(None) => {}
        }
        // A video cache's plane takes its surface's ([`exported`]).
        if let Some(found) = self.plane_shape(platform, device, block, &key) {
            return Some(found);
        }
        if self.shapes_placed.load(Ordering::Acquire)
            && self.fills_at_once(block)
            && !self.fills_zeros(block)
            && let Some(image) = maker(device, desc, true)
            && let Some(placed) = self.placed_shape(device, block, key, image)
        {
            return placed;
        }
        let Some(image) = maker(device, desc, false) else {
            self.lock().counts.shapes.images_refused += 1;
            return None;
        };
        let (shape, gone) = self.lock().add_shape(block, key, image, true);
        let_go_of_shapes(block, gone);
        shape
    }

    /// Whether a new shape of the block at `block`'s cache would fill from zeros now
    /// ([`shapes`]'s "Zeros"): its buffer holds no memory yet and no shape holds a write the
    /// buffer lacks. Its image is then not placed: the platform's own takes its zeros from the
    /// platform's clear, its fill taken as made ([`SurfaceCaches::take_zeros`]). Counted where so
    /// ([`ShapeCounts::unplaced_zeros`]). Looked at again as its fill is made, which a use may
    /// make otherwise meanwhile: the shape is then filled from the buffer as any.
    fn fills_zeros(&self, block: u64) -> bool {
        let mut st = self.lock();
        let zeros = (st.by_block.get(&block)).is_some_and(SurfaceCache::fills_zeros);
        if zeros {
            st.counts.shapes.unplaced_zeros += 1;
            reims_vgpu_vulkan::answer::count_kind(shapes::UNPLACED_ZEROS);
        }
        zeros
    }

    /// Whether a new shape of the block at `block`'s cache would take its first fill with its
    /// make ([`shapes`]'s "Placed images"): the cache is the block's, and no command buffer begun
    /// and not finished uses it and no copy of it waits, so a use now would fill its shapes at
    /// once. Counted where not ([`ShapeCounts::unplaced_busy`]).
    fn fills_at_once(&self, block: u64) -> bool {
        let mut st = self.lock();
        if !st.by_block.contains_key(&block) {
            return false;
        }
        let at_once = st.pending(block, false) == 0 && !st.deferring(block);
        if !at_once {
            st.counts.shapes.unplaced_busy += 1;
            reims_vgpu_vulkan::answer::count_kind(shapes::UNPLACED_BUSY);
        }
        at_once
    }

    /// The shape `key` of the block at `block`'s cache on `image`, an image the platform placed
    /// ([`shapes`]'s "Placed images"), added and filled at once from the cache's buffer
    /// ([`SurfaceCaches::fill_shapes`]), where no command buffer begun and not finished
    /// uses the cache and no copy of it waits: the shape, `None` within where the block has no
    /// cache. Where it is not filled so, as a command buffer was begun since
    /// ([`Self::fills_at_once`]) or the fill was not made or did not fill it, the shape goes and
    /// its image with it, counted ([`ShapeCounts::unplaced_busy`],
    /// [`ShapeCounts::unplaced_unfilled`]), so that nothing reads the image's bytes as they
    /// were: `None`, for the caller to make the shape as before. A cache that held the shape
    /// meanwhile answers its own, `image` let go of.
    fn placed_shape(
        &self,
        device: &P::Device,
        block: u64,
        key: ShapeKey,
        image: P::Texture,
    ) -> Option<Option<Held<P::Texture>>> {
        let mut st = self.lock();
        let bytes = key.bytes();
        match st.find_shape(block, &key) {
            None => {
                drop(st);
                let_go_of_shapes(block, vec![image]);
                return Some(None);
            }
            Some(Some(found)) => {
                drop(st);
                let_go_of_shapes(block, vec![image]);
                return Some(Some(found));
            }
            Some(None) => {}
        }
        if st.pending(block, false) > 0 || st.deferring(block) {
            st.counts.shapes.unplaced_busy += 1;
            reims_vgpu_vulkan::answer::count_kind(shapes::UNPLACED_BUSY);
            drop(st);
            let_go_of_shapes(block, vec![image]);
            return None;
        }
        let (shape, mut gone) = st.add_shape(block, key, image, false);
        let Some((reference, made)) = shape else {
            drop(st);
            let_go_of_shapes(block, gone);
            return Some(None);
        };
        if let Err(raise) = st.fill_shapes(device, block) {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "the IOSurface block at {block:#x}: the platform raised at a placed shape's first \
                 fill ({raise:?}); the shape takes the platform's own image"
            );
        }
        let id = reference.id();
        if st.shape_owes(block, id) == Some(false) {
            st.counts.shapes.placed += 1;
            st.counts.shapes.placed_bytes += bytes;
            drop(st);
            let_go_of_shapes(block, gone);
            return Some(Some((reference, made)));
        }
        drop(reference);
        gone.extend(st.unmake_shape(block, id));
        gone.push(made);
        st.counts.shapes.unplaced_unfilled += 1;
        reims_vgpu_vulkan::answer::count_kind(shapes::UNPLACED_UNFILLED);
        drop(st);
        let_go_of_shapes(block, gone);
        None
    }

    /// A count of the per-shape form's, `count` picking it ([`ShapeCounts`]).
    pub(crate) fn count_shapes(&self, count: impl FnOnce(&mut ShapeCounts)) {
        count(&mut self.lock().counts.shapes);
    }

    /// In the default form, a reference to the shape `key` the per-shape form would make over the
    /// block at `block`'s cache ([`SurfaceCaches::shadow_shape`]), for the counts alone.
    pub(crate) fn shadow_shape(&self, block: u64, key: &ShapeKey) -> Option<shapes::ShapeRef> {
        self.lock().shadow_shape(block, key)
    }

    /// Whether the transfer queue and the end events are made with the command queues
    /// ([`Self::queue_made`]): not where the host's GPU shares the CPU's memory, whose first copy
    /// makes them.
    pub(crate) fn set_early(&self, early: bool) {
        self.lock().early = early;
    }

    /// Has each fill tell `hook` as it finishes, after the threads waiting for it are woken: the
    /// host's presents that wait for a fill ([`Self::fill_now`]). Set once; a second is ignored.
    pub(crate) fn on_fill_done(&self, hook: FillHook) {
        let _ = self.on_fill_done.set(hook);
    }

    /// Command queue `queue` was made: its end event is made now, and the transfer queue too
    /// where there is none yet, each with no lock held, where they are made early
    /// ([`Self::set_early`]). A command buffer's begin and finish, under the caches' lock, then
    /// make neither ([`SurfaceCaches::after`], [`SurfaceCaches::make_transfer`]): every other
    /// queue's buffers that use a cache would wait for the creation, which the platform's other
    /// threads' work on the device's memory and semaphores can stretch to milliseconds (measured
    /// on the RTX 5080 Laptop GPU host: 0.5 to 3 ms an end event at a queue's first buffer in a
    /// guest's boot, against 0.1 ms where no other thread makes or frees the device's memory or
    /// semaphores).
    pub(crate) fn queue_made(&self, device: &P::Device, queue: u64) -> RaiseResult<()> {
        let (early, transfer, read_back) = {
            let state = self.lock();
            (
                state.early,
                state.transfer.is_some(),
                state.ends.contains_key(&READ_BACK),
            )
        };
        if !early {
            return Ok(());
        }
        let mut end = device.new_shared_event();
        let mut made = match transfer {
            true => None,
            false => Transfer::new(device, &self.on_fill_done)?,
        };
        // The read-back queue's end event, made again after a reset let go of it.
        let mut read_back_end = match read_back {
            true => None,
            false => device.new_shared_event(),
        };
        let swept = {
            let mut state = self.lock();
            // A queue of the same id is the queue's again, whose event it takes on.
            state.gone.remove(&queue);
            // Kept only where no buffer's begin or finish made the same meanwhile; else let go of
            // below.
            for (key, made_end) in [(queue, &mut end), (READ_BACK, &mut read_back_end)] {
                if let Some(event) = made_end.take() {
                    match state.ends.entry(key) {
                        Entry::Vacant(slot) => {
                            slot.insert((event, 0));
                        }
                        Entry::Occupied(_) => *made_end = Some(event),
                    }
                }
            }
            if state.transfer.is_none() {
                state.transfer = made.take();
            }
            // And the gone queues' events no cache names any more ([`SurfaceCaches::sweep_gone`]).
            state.sweep_gone()
        };
        if (end.is_some() || made.is_some() || read_back_end.is_some() || !swept.is_empty())
            && let Err(refusal) =
                refusals::refusing(move || drop((end, made, read_back_end, swept)))
        {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "queue {queue:#x}'s spare end event or transfer queue, or a gone queue's end \
                 event, was let go of, and its release was refused: {refusal}"
            );
        }
        Ok(())
    }

    /// Command queue `queue` is gone (its destroy, or its context's close): its end event goes
    /// once no cache names it, and so do the other gone queues' that none names any more
    /// ([`SurfaceCaches::queue_ended`]), let go of with no lock held. A refusal is logged.
    pub(crate) fn queue_ended(&self, queue: u64) {
        let ends = self.lock().queue_ended(queue);
        if ends.is_empty() {
            return;
        }
        if let Err(refusal) = refusals::refusing(move || drop(ends)) {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "queue {queue:#x}'s end event, or another gone queue's, was let go of, and its \
                 release was refused: {refusal}"
            );
        }
    }

    /// The caches, locked: for what orders nothing against command buffers' uses. The transfer
    /// queue's command buffers encoded under the lock are committed as it is let go of
    /// ([`Locked`]).
    pub(crate) fn lock(&self) -> Locked<'_, P> {
        Locked {
            guard: Some(self.state.lock()),
            commits: &self.commits,
        }
    }

    /// [`Self::lock`] where no other thread holds the lock; `None` where one does.
    fn try_lock(&self) -> Option<Locked<'_, P>> {
        Some(Locked {
            guard: Some(self.state.try_lock()?),
            commits: &self.commits,
        })
    }

    /// The memory of the block at `block`'s cache zeroed for a use of the host's video where its
    /// first use since the cache's make made it ([`SurfaceCaches::zero_for_video`]); the use waits
    /// for it as for the cache's last fill ([`Self::wait_filled`]).
    pub(crate) fn zero_for_video(&self, block: u64) -> RaiseResult<()> {
        self.lock().zero_for_video(block)
    }

    /// The identity of the cache of the block at `block` ([`SurfaceCaches::identity`]).
    pub(crate) fn identity(&self, block: u64) -> Option<MemoryIdentity> {
        self.lock().identity(block)
    }

    /// Whether the block at `block` has a cache.
    pub(crate) fn has(&self, block: u64) -> bool {
        self.lock().has(block)
    }

    /// In the per-shape form, the hold of a guest texture that lies over the buffer of the block
    /// at `block`'s cache itself, covering `span` of it, its usage letting a shader write it where
    /// `writes` ([`Unshaped`]); `None` in the default form and where the block has no cache.
    pub(crate) fn unshaped(
        &self,
        block: u64,
        writes: bool,
        span: std::ops::Range<u64>,
    ) -> Option<Unshaped> {
        if !self.shaped() {
            return None;
        }
        let state = self.lock();
        let cache = state.by_block.get(&block)?;
        Some(Unshaped {
            block,
            writes,
            span,
            live: Arc::clone(&cache.unshaped),
        })
    }

    /// Whether the block at `block`'s cache has its surface ([`exported`]): a decode that shows
    /// its planes whole lands its picture there rather than in the cache's buffer
    /// (`surface_targets`, on Windows `drawn_targets`, which count the landing; this does not).
    pub(crate) fn has_surface(&self, block: u64) -> bool {
        let state = self.state.lock();
        (state.by_block.get(&block)).is_some_and(|cache| cache.surface.is_made())
    }

    /// The plane of the block at `block`'s cache's surface whose image the shape `reference`
    /// names is, where it is one of the cache's plane shapes ([`exported`]); `None` for any other.
    pub(crate) fn video_plane(&self, block: u64, reference: &shapes::ShapeRef) -> Option<u64> {
        let state = self.lock();
        state.by_block.get(&block)?.shapes.plane_of(reference.id())
    }

    /// Whether the shape `reference` names is a drawn plane shape of the block at `block`'s
    /// cache, its image rt's import of a Direct3D 11 texture ([`exported`],
    /// `shapes::ShapeTable::insert_drawn_plane`).
    pub(crate) fn drawn_plane(&self, block: u64, reference: &shapes::ShapeRef) -> bool {
        let state = self.lock();
        (state.by_block.get(&block)).is_some_and(|cache| cache.shapes.drawn_plane(reference.id()))
    }

    /// Adds the drawn plane shape `key` of the block at `block`'s cache on `image`, owing its
    /// fill, as a surface over Direct3D 11 textures adds its planes on Windows ([`exported`]),
    /// with no surface: the per-shape form's tests on every host.
    #[cfg(test)]
    pub(crate) fn add_drawn_plane(&self, block: u64, key: shapes::ShapeKey, image: P::Texture) {
        let mut state = self.lock();
        let cache = state.by_block.get_mut(&block).expect("the block's cache");
        drop(cache.shapes.insert_drawn_plane(key, image, true, 0));
    }

    /// The block at `block`'s cache's layout at the GPU's pitch, where it lays its surface out so
    /// ([`SurfaceCaches::repitched`]).
    pub(crate) fn repitched(&self, block: u64) -> Option<Arc<Repitched>> {
        self.lock().repitched(block)
    }

    /// A decode into the buffer of the block at `block`'s cache may write `rows` rows of the
    /// plane whose rows hold the surface's byte `place.0`, `place.1` apart, from that byte's row
    /// on: the cache's copies move them from now on, as far as the surface holds rows for the
    /// plane ([`SurfaceCache::decoded_rows`]). Counted where they move more rows than before
    /// ([`CacheCounts::coded_rows`]).
    pub(crate) fn decoded_rows(&self, block: u64, place: (u64, u64), rows: u64) {
        let mut state = self.lock();
        let more = (state.by_block.get_mut(&block)).is_some_and(|c| c.decoded_rows(place, rows));
        state.counts.coded_rows += u64::from(more);
    }

    /// `synchronizeResource:` or `synchronizeTexture:slice:level:` of a texture over the block at
    /// `block`'s surface, an op of the guest's blit encoder `blit` on `device`, after a walk that
    /// saw the block's shapes `written` so far: the cache's write goes into the pages there
    /// ([`SurfaceCaches::synchronize`]). How the command buffer fails, and what lands a staged
    /// copy's bytes in the pages once it completes, before its completion is posted.
    pub(crate) fn synchronize(
        &self,
        device: &P::Device,
        blit: &P::BlitEncoder,
        block: u64,
        written: &[u64],
    ) -> RaiseResult<(Failure, Option<SyncLanding>)> {
        let mut state = self.lock();
        let (failure, stagings) = state.synchronize(device, blit, block, written)?;
        let landing = (!stagings.is_empty()).then(|| SyncLanding {
            worker: Arc::clone(&state.lands_out),
            block,
            land: Box::new(move || stagings.into_iter().for_each(Staging::done)),
        });
        Ok((failure, landing))
    }

    /// The block at `block`'s wide home, made where it has none ([`SurfaceCaches::wide_home`]).
    pub(crate) fn wide_home(
        &self,
        device: &P::Device,
        block: u64,
    ) -> RaiseResult<Option<(P::Buffer, bool)>> {
        let mut state = self.lock();
        recover(&mut state, device);
        let home = state.wide_home(device, block)?;
        if home.is_some() {
            self.homes.store(true, Ordering::Release);
        }
        Ok(home)
    }

    /// Whether a wide home was ever made ([`Self::wide_home`]).
    pub(crate) fn any_home(&self) -> bool {
        self.homes.load(Ordering::Acquire)
    }

    /// The fence an encoder that may have written a laid-out cache or its wide home updates as
    /// it ends ([`SurfaceCaches::writes_fence`]).
    pub(crate) fn writes_fence(&self, device: &P::Device) -> RaiseResult<Option<P::Fence>> {
        let mut state = self.lock();
        recover(&mut state, device);
        state.writes_fence(device)
    }

    /// An encoder just ended in command buffer `cb` that may have written the surfaces of
    /// `written`, each by its block and whether through a texture over its wide home: each side
    /// written is copied into the other in `cb` ([`SurfaceCaches::reconcile`]). How the command
    /// buffer fails: with the internal error where the platform refused a copy (the module doc,
    /// "Refused copies").
    pub(crate) fn reconcile(
        &self,
        cb: &P::CommandBuffer,
        written: &[(u64, bool)],
    ) -> RaiseResult<Failure> {
        let mut state = self.lock();
        let mut failure = Failure::None;
        for &(block, from_home) in written {
            failure = failure.max(state.reconcile(cb, block, from_home)?);
        }
        Ok(failure)
    }

    /// Whether the encoder being walked, which may have written the shapes `written`, each by its
    /// block, wrote one whose plane has another shape ([`SurfaceCaches::shares_plane`]): it then
    /// updates the writers' fence as it ends, which rule 1's copies wait for
    /// ([`Self::reconcile_shapes`]).
    pub(crate) fn shares_plane(&self, written: &[(u64, shapes::ShapeRef)]) -> bool {
        !written.is_empty() && self.lock().shares_plane(written)
    }

    /// An encoder just ended in command buffer `cb` that may have written the shapes `written`,
    /// each by its block, in the order its walk last noted them, and the bytes `over` of caches'
    /// buffers, each by its block, through guest textures over the buffers themselves: each other
    /// shape of their planes takes the write in `cb`, and a buffer a guest texture lies over
    /// takes the shapes' writes and gives its own to the shapes
    /// ([`SurfaceCaches::reconcile_shapes`]). What goes is let go of with
    /// no lock held, a refusal logged. A cache's buffer the copy goes through has its memory made
    /// with the lock let go of first ([`Self::make_memory`]). How the command buffer fails
    /// ([`Failure`]): with OutOfMemory where the platform refused one its memory (the module
    /// doc, "Deferred memory"), with the internal error where it refused a command of a copy
    /// ("Refused copies").
    pub(crate) fn reconcile_shapes(
        &self,
        cb: &P::CommandBuffer,
        written: &[(u64, shapes::ShapeRef)],
        over: &[(u64, std::ops::Range<u64>)],
    ) -> RaiseResult<Failure> {
        let mut blocks: Vec<u64> = (written.iter().map(|(block, _)| *block))
            .chain(over.iter().map(|(block, _)| *block))
            .collect();
        blocks.sort_unstable();
        blocks.dedup();
        #[allow(clippy::type_complexity)] // each block's shapes and bytes
        let by_block: Vec<(u64, Vec<u64>, Vec<std::ops::Range<u64>>)> = (blocks.into_iter())
            .map(|block| {
                let ids = (written.iter())
                    .filter(|(b, _)| *b == block)
                    .map(|(_, s)| s.id())
                    .collect();
                let spans = (over.iter())
                    .filter(|(b, _)| *b == block)
                    .map(|(_, span)| span.clone())
                    .collect();
                (block, ids, spans)
            })
            .collect();
        let mut gone = Vec::new();
        let mut failure = Failure::None;
        {
            let mut state = self.lock();
            // A write another shape takes goes through the cache's buffer.
            let buffers: Vec<P::Buffer> = (by_block.iter())
                .filter_map(|(block, ids, spans)| {
                    if spans.is_empty() && !state.reconciles_through_buffer(*block, ids) {
                        return None;
                    }
                    state.deferred_buffer(*block, MemoryFor::Reconcile, |_| true)
                })
                .collect();
            if !buffers.is_empty() {
                drop(state);
                self.make_memory(buffers, MemoryFor::Reconcile);
                state = self.lock();
            }
            for (block, ids, spans) in &by_block {
                gone.extend(state.reconcile_shapes(cb, *block, (ids, spans), &mut failure)?);
            }
        }
        if !gone.is_empty()
            && let Err(refusal) = refusals::refusing(move || drop(gone))
        {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "IOSurface shapes another shape's write left behind were let go of, and a \
                 release was refused: {refusal}"
            );
        }
        Ok(failure)
    }

    /// The device's reset is under way, on the thread that resets it, before it waits for the
    /// GPU work committed before it (`GraphicsControl::settle_for_reset`): each copy of a cache
    /// still deferred sets its event to its number, as the reset's drop of the copy does
    /// ([`SurfaceCaches::reset`]), so a command buffer that waits for one on the GPU completes.
    /// The copies stay listed until the reset drops them. The caches' lock is waited for until
    /// `within` answers no time left ([`super::taken_within`]): false, nothing set, where it was
    /// not taken by then.
    pub(crate) fn release_deferred_waits(&self, within: &dyn Fn() -> std::time::Duration) -> bool {
        let Some(guard) = super::taken_within(within, |d| self.state.try_lock_for(d)) else {
            return false;
        };
        let state = Locked {
            guard: Some(guard),
            commits: &self.commits,
        };
        for d in state.deferred.values().flatten() {
            if let Some(event) = &d.event {
                let _ = event.set_signaled_value(d.number);
            }
        }
        true
    }

    /// The device's reset ([`SurfaceCaches::reset`]), which no command buffer is begun across:
    /// the guest's messages carried out before it have ended.
    pub(crate) fn reset(&self) {
        let tell = {
            let mut state = self.lock();
            state.reset();
            state.take_tell()
        };
        self.moved.notify_all();
        self.tell(tell);
    }

    /// Tells the presents waiting for a fill, where a deferred fill made nothing
    /// ([`SurfaceCaches::take_tell`]), as a fill that finished tells them; called with no lock of
    /// the caches' held.
    fn tell(&self, tell: bool) {
        if tell && let Some(hook) = self.on_fill_done.get() {
            hook();
        }
    }

    /// Makes each cache of a surface a layout gives two planes from now on exportable where the
    /// platform makes one, for the host's video to import and write its pictures into on its own
    /// GPU work (`graphics::nvidia`): set once, at the device's make, before any cache, where the
    /// device's video imports caches. The video writes only two-plane surfaces (NV12, P010), so
    /// a cache of one plane, or of a surface no layout gave, is made as any other cache.
    pub(crate) fn set_exportable(&self) {
        self.lock().exportable = true;
    }

    /// Makes each laid-out cache of two planes from now on with its memory a dma-buf where the
    /// platform makes one, for the host's video to decode its pictures into (`graphics::vaapi`):
    /// set once, at the device's make, before any cache, where the device's video decodes into
    /// caches. The video decodes only into two-plane surfaces (NV12, P010), so a cache of one
    /// plane is made as any other laid-out cache. Made dma-bufs, one-plane caches had the
    /// runtime make their blocks on the thread that makes them, with the kernel's compaction of
    /// memory under it 19 to 23 times a scroll (300 to 570 ms in all), and their exports waited
    /// 47 to 155 ms a scroll behind imports that wait for the lock of the process's GPU address
    /// space, which a block being made holds; made as other laid-out caches, neither (**measured**
    /// 2026-11-09, a macOS 12.7.6 guest's Safari scroll on a Radeon 780M, whose caches all have
    /// one plane).
    pub(crate) fn set_dma_buf(&self) {
        self.lock().dma_buf = true;
    }

    /// Makes each laid-out cache of two planes from now on a cache for the host's video whose
    /// planes may lie over Direct3D 11 textures that `draw` writes its pictures into
    /// (`graphics::drawn`): set once, at the device's make, before any cache, where the device's
    /// video lands its pictures so. The video lands pictures only in two-plane surfaces (NV12,
    /// P010), so a cache of one plane is made as any other laid-out cache. The surfaces' spares
    /// are made ahead under the device's reset `gate` held shared, an ask's wait for one timed by
    /// `now` (`exported`).
    #[cfg(windows)]
    pub(crate) fn set_drawn(
        &self,
        draw: Arc<reims_vgpu_video::vaapi::PlaneDraw>,
        gate: Arc<parking_lot::RwLock<()>>,
        now: Now,
    ) {
        drop(self.drawn_spares.set(exported::drawn_spares(gate, now)));
        self.lock().drawn = Some(draw);
    }

    /// The draws of the host's video's pictures into Direct3D 11 textures, where they were set
    /// ([`Self::set_drawn`]).
    #[cfg(windows)]
    fn drawn(&self) -> Option<Arc<reims_vgpu_video::vaapi::PlaneDraw>> {
        self.lock().drawn.clone()
    }

    /// Sets the bytes deferred blocks' caches may hold at once (the device's `DEFERRED_BUDGET`,
    /// read once at its start); 0, as at the caches' make, defers none.
    pub(crate) fn set_deferred_budget(&self, budget: u64) {
        self.lock().set_deferred_budget(budget);
    }

    /// Sets the bytes every cache may hold at once, deferred or not, on any GPU (the module doc,
    /// "Within a budget"): set once, at the device's make.
    pub(crate) fn set_cache_budget(&self, budget: u64) {
        self.lock().set_cache_budget(budget);
    }

    /// Has a deferred block ask with its surface's layout from now on
    /// ([`SurfaceCaches::set_deferred_asks`]): set once, at the device's make.
    pub(crate) fn set_deferred_asks(&self) {
        self.lock().set_deferred_asks();
    }

    /// Has a deferral carry its surface's resident pages from now on
    /// ([`SurfaceCaches::set_deferred_carries`]): set once, at the device's make.
    pub(crate) fn set_deferred_carries(&self) {
        self.lock().set_deferred_carries();
    }

    /// Waits, letting the lock go meanwhile, while a command buffer begun and not finished that
    /// may write the block at `block`'s cache is, or a copy of it asked waits for command buffers
    /// ([`SurfaceCaches::deferred`]): for the block's pages named again, whose buffers made on
    /// ring 0 after it lie over what it leaves.
    fn wait_copies(&self, state: &mut Locked<'_, P>, block: u64) {
        while state.pending(block, true) > 0 || state.deferring(block) {
            state.wait(&self.moved);
        }
    }

    /// The tests' [`Self::before_answering`] with no answer: whether `cb` waits on the GPU for a
    /// copy of a cache, and its uses.
    #[cfg(test)]
    pub(crate) fn before(
        self: &Arc<Self>,
        device: &P::Device,
        cb: &P::CommandBuffer,
        uses: &[RgfxOpSurfaceUse],
        reach: &Reach,
    ) -> RaiseResult<(bool, Option<Uses<P>>)> {
        let begin = self.before_answering(device, cb, uses, (reach, None), None)?;
        Ok((begin.waits, begin.uses))
    }

    /// The blocks `uses` names that have caches, before command buffer `cb` runs, and its count
    /// among their users ([`SurfaceCaches::before_one`]): each filled where it needs it
    /// ([`SurfaceCaches::needs_fill`]), at once or after every command buffer begun and not
    /// finished that uses it; `cb` made to wait on the GPU for each one's last fill not yet done,
    /// and for the deferred copies of it the use follows; and whether it waits for one. A use that
    /// may write marks its cache written.
    ///
    /// Every use is counted with the lock held throughout, so a buffer's counts are numbered
    /// together, after those of every buffer begun before it: a copy follows only buffers begun
    /// before it was asked, and a buffer only copies asked before it, so no two wait for each
    /// other. First, with nothing counted, each cache whose deferred copy the buffer would follow
    /// gets its event, made with the lock let go; where the platform makes none, the copy is
    /// waited for on the CPU, counted ([`CacheCounts::cpu_waits`]).
    ///
    /// Before any of that, a buffer whose `reach` holds render, compute or blit work has the first
    /// fills its context's caches owe made, and waits for them on the GPU
    /// ([`SurfaceCaches::fill_reached`]); a use of a block its decodes write whole takes the first
    /// fill as met ([`SurfaceCaches::before_one`]).
    ///
    /// It answers too whether `cb` follows a deferred copy of a cache ([`Uses`]'s `follows`),
    /// which holds its queue; and, where `answer` is given and `cb` would follow none, `answer` is
    /// called first, before the fills the begin makes, with no lock held: so a buffer's
    /// `CB_SUBMITTED` is posted before the host copies its surfaces' pages into their caches (a
    /// new surface's first fill, at its first use, takes milliseconds), as a fill made at once
    /// waits on the GPU for nothing of the guest's still to come. A copy follows `cb` only where
    /// it waits for buffers begun before it ([`SurfaceCaches::follows_deferred`]); from the answer
    /// until the fills are made, the blocks of `cb`'s uses are held ([`SurfaceCaches::answering`])
    /// and another begin that names one waits for them, so none counts a use of one between and
    /// turns a fill decided at once into one that waits for its buffer. A buffer that follows a
    /// deferred copy is not answered here: its copy waits for buffers begun before it, which may
    /// wait for the guest.
    pub(crate) fn before_answering(
        self: &Arc<Self>,
        device: &P::Device,
        cb: &P::CommandBuffer,
        uses: &[RgfxOpSurfaceUse],
        (reach, asker): (&Reach, Option<&Asker>),
        answer: Option<&mut dyn FnMut()>,
    ) -> RaiseResult<Begin<P>> {
        if uses.is_empty() && (!reach.work || self.unlocked.nothing_to_do(device.recoveries())) {
            if let Some(answer) = answer {
                answer();
            }
            let (waits, follows, failure) = (false, false, Failure::None);
            return Ok(Begin {
                waits,
                follows,
                failure,
                uses: None,
                counted: self.unlocked.counted.load(Ordering::Acquire),
            });
        }
        let mut state = self.lock();
        while (uses.iter()).any(|u| state.answering.contains(&u.block_offset)) {
            state.wait(&self.moved);
        }
        // Let go of as the begin ends, however it ends (a raise, or a panic its caller catches),
        // so no later begin waits for good.
        let mut answered = Answering {
            caches: self,
            blocks: Vec::new(),
        };
        if let Some(answer) = answer {
            let picked = by_block(&state, uses);
            if !picked.iter().any(|u| state.follows_deferred(u)) {
                answered.blocks = picked.iter().map(|u| u.block_offset).collect();
                state.answering.extend(answered.blocks.iter().copied());
                drop(state);
                answer();
                state = self.lock();
            }
        }
        let before = self.before_locked(state, device, cb, uses, (reach, asker));
        drop(answered);
        let (waits, failure, uses, counted) = before?;
        let follows = uses.as_ref().is_some_and(|u| !u.follows.is_empty());
        Ok(Begin {
            waits,
            follows,
            failure,
            uses,
            counted,
        })
    }

    /// [`Self::before_answering`] from its lock on, `state`, which it lets go of: whether `cb`
    /// waits on the GPU for a copy of a cache, how a fill or a copy it made fails `cb`
    /// ([`Begin::failure`]), its uses, and the uses counted as it lets go of the lock
    /// ([`Begin::counted`]).
    fn before_locked<'a>(
        self: &'a Arc<Self>,
        mut state: Locked<'a, P>,
        device: &P::Device,
        cb: &P::CommandBuffer,
        uses: &[RgfxOpSurfaceUse],
        (reach, asker): (&Reach, Option<&Asker>),
    ) -> RaiseResult<(bool, Failure, Option<Uses<P>>, u64)> {
        // The pieces the first fills the buffer's work reaches, and a recovery's refills, would
        // make for want of a spare are made with the lock let go of, and reserved for their
        // blocks (the module doc, "Staged copies").
        let reached: Vec<(u64, Way)> = match reach.work {
            true => (state.reached(reach.context).into_iter())
                .map(|block| (block, Way::In))
                .collect(),
            false => Vec::new(),
        };
        reserve_ahead(&mut state, device, &reached);
        state.after_recovery(device);
        // What this begin's fills find refused, alone.
        state.failed = Failure::None;
        let reached = match reach.work {
            true => state.fill_reached(device, cb, reach.context)?,
            false => false,
        };
        let mut failure = std::mem::take(&mut state.failed);
        if uses.is_empty() {
            return Ok((reached, failure, None, state.next_user));
        }
        // The promotions its uses' caches owe are made before its uses are counted, where they are
        // idle, so its walk encodes against the storage images ([`shapes`]' "Promotion").
        for u in uses {
            let gone = promote_at_begin(&mut state, device, u.block_offset);
            if !gone.is_empty() {
                state.unlocked(|| let_go_of_shapes(u.block_offset, gone));
            }
        }
        let picked: Vec<RgfxOpSurfaceUse> = by_block(&state, uses).into_iter().copied().collect();
        let decoded_of = |block: u64| {
            (reach.decoded.iter())
                .find(|(b, _)| *b == block)
                .map(|(_, planes)| planes)
        };
        // The caches' buffers its video ops read or write, all but those of a decode that lands
        // in its cache's surface, hold their memory before its uses' fills, made with the lock
        // let go of, so none of those fills goes straight into the shapes alone, and a buffer
        // that lacks the pages takes them (the module doc, "Straight fills"). The memory of one
        // the host's video writes itself is zeroed for it first, ahead of those fills.
        let named: Vec<u64> = (reach.named.iter())
            .filter(|&&(block, encoded)| {
                encoded || !state.decodes_into_surface(block, decoded_of(block))
            })
            .map(|&(block, _)| block)
            .collect();
        let (made, unmade): (Vec<u64>, Vec<P::Buffer>) = (named.iter())
            .filter_map(|&block| {
                let unmade =
                    state.deferred_buffer(block, MemoryFor::Command, |c| !c.device.memory_made());
                unmade.map(|buffer| (block, buffer))
            })
            .unzip();
        if !unmade.is_empty() {
            state.unlocked(|| self.make_memory(unmade, MemoryFor::Command));
        }
        for block in made {
            state.zero_for_video(block)?;
        }
        // The pieces the uses' staged fills would make for want of a spare are made with the
        // lock let go of, once, and reserved for their blocks (the module doc, "Staged copies").
        let fills: Vec<(u64, Way)> = (picked.iter())
            .filter(|u| {
                let block = u.block_offset;
                let shapes = state.owes_shape_fill(block) || named.contains(&block);
                state.fills(u) || (state.lacks(block) && shapes)
            })
            .map(|u| (u.block_offset, Way::In))
            .collect();
        let lacking = state.reserve_spares(&fills);
        reserve_unlocked(&mut state, device, lacking);
        let mut spare = Vec::new();
        let mut no_event = HashSet::default();
        let mut waited = false;
        loop {
            let lacking: Vec<u64> = (picked.iter())
                .filter(|u| state.follows_deferred(u) && !state.has_event(u.block_offset))
                .map(|u| u.block_offset)
                .collect();
            if lacking.is_empty() {
                break;
            }
            let make: Vec<u64> = (lacking.into_iter())
                .filter(|block| !no_event.contains(block))
                .collect();
            if make.is_empty() {
                // No event to wait for a copy with on the GPU: it is waited for here.
                if !std::mem::replace(&mut waited, true) {
                    state.counts.cpu_waits += 1;
                }
                state.wait(&self.moved);
                continue;
            }
            drop(state);
            let made: Vec<_> = (make.into_iter())
                .map(|block| (block, device.new_shared_event()))
                .collect();
            state = self.lock();
            for (block, event) in made {
                if let Some(event) = event
                    && let Some(event) = state.give_event(block, event)
                {
                    spare.push(event);
                }
                if !state.has_event(block) {
                    no_event.insert(block);
                }
            }
        }
        let mut held = Uses {
            caches: Arc::clone(self),
            blocks: Vec::new(),
            follows: Vec::new(),
            seen: Vec::new(),
            shapes: Vec::new(),
            named: Vec::new(),
            over: Vec::new(),
            video: reach.video && !reach.work,
            holds: Vec::new(),
        };
        let mut waits = reached;
        let mut raised = None;
        state.failed = Failure::None;
        for u in &picked {
            let decoded = decoded_of(u.block_offset);
            let video = reach.video && !reach.work;
            let named = named.contains(&u.block_offset);
            let reaches = (decoded, video, reach.video, named);
            // The fill the use makes or asks, if any, takes it ([`SurfaceCaches::asker`]).
            state.asker = asker.cloned();
            let (count, follows) = state.before_one(device, cb, u, reaches);
            state.asker = None;
            // Counted at once, so a later copy of the block follows this buffer.
            held.blocks.extend(count);
            match follows {
                Ok((w, followed)) => {
                    waits |= w;
                    held.follows
                        .extend(followed.map(|number| (u.block_offset, number)));
                }
                Err(raise) => {
                    raised = Some(raise);
                    break;
                }
            }
        }
        failure = failure.max(std::mem::take(&mut state.failed));
        let counted = state.next_user;
        drop(state);
        if !spare.is_empty()
            && let Err(refusal) = refusals::refusing(move || drop(spare))
        {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "a device cache's spare event was let go of, and its release was refused: \
                 {refusal}"
            );
        }
        if let Some(raise) = raised {
            return Err(raise);
        }
        Ok((
            waits,
            failure,
            (!held.blocks.is_empty()).then_some(held),
            counted,
        ))
    }

    /// Whether a command buffer whose `SURFACE_USE` ops are `uses` waits for no copy of a cache
    /// at its begin ([`Self::before_answering`]), so it gets its `CB_SUBMITTED` at its take: no block of
    /// them that has a cache needs a fill ([`SurfaceCaches::needs_fill`]), or follows a copy of
    /// its cache asked and not yet made ([`SurfaceCaches::follow`]), and each one's last fill is
    /// done. Answered waiting for nothing and allocating nothing (a doorbell's thread), each lock
    /// tried: `None` where one is busy.
    pub(crate) fn waits_for_nothing(
        &self,
        mut uses: impl Iterator<Item = RgfxOpSurfaceUse>,
    ) -> Option<bool> {
        let mut state = self.try_lock()?;
        let (mut cached, mut busy) = (false, false);
        let none = uses.all(|u| {
            cached |= state.has(u.block_offset);
            match state.waits_for_nothing(&u) {
                Some(none) => none,
                None => {
                    busy = true;
                    false
                }
            }
        });
        if busy {
            return None;
        }
        // Counted where a block of them has a cache: a use of one with none waits for nothing.
        if cached {
            match none {
                true => state.counts.doorbell_free += 1,
                false => state.counts.doorbell_waits += 1,
            }
        }
        Some(none)
    }

    /// Ends command buffer `cb` of queue `queue`, which `uses` counted among the users of caches
    /// ([`SurfaceCaches::after`]), and `commit`s it with the lock let go; then, with the lock
    /// taken again and the buffer still among their users, commits the early copies behind it on
    /// `on`, its queue, where it has one ([`SurfaceCaches::early_copies`]), and it leaves their
    /// users, the copies of their caches that waited for it alone made there
    /// ([`SurfaceCaches::run_deferred`]), or, while a deferred copy it waits for on the GPU is
    /// not yet made, stays among them until it is ([`SurfaceCaches::leave`]). An early copy the
    /// platform refuses is logged and left unmade: the cache stays written, for the download that
    /// follows.
    ///
    /// The platform's commit call can take milliseconds (a long buffer's recording, a driver's
    /// submit), and under the caches' one lock every other queue's begin of a buffer that uses a
    /// cache waited for it, and so did a doorbell's look at the caches, a present's fill and
    /// ring 0's copies. What a copy needs of the buffer still holds with the lock let go: the
    /// buffer counts among the blocks' users until it leaves them here, after its commit and its
    /// early copies, so a fill of one of them, a copy out after a writer, a block named again and
    /// a present's fill follow both. A copy out of a block the buffer only reads, asked
    /// meanwhile, may be committed first, waiting on the GPU for the buffer's end event's value,
    /// as a wait for a signal committed later on another queue does: Metal's GPU waits for it,
    /// and metal2vulkan's scheduler holds the copy until the signal is submitted (its
    /// `event_timeline.rs`, "What the scheduler knows"). Neither copy writes what the buffer uses,
    /// so no order by commit crosses that wait. The queue's later buffers sign their end values
    /// after it, as each is finished after its commit in turn.
    ///
    /// An early copy needs nothing more of the lock: it is committed on the buffer's own queue
    /// right behind the buffer, as the queue's next buffer is committed only once this one has
    /// finished, and only this queue's finish moves the queue's end value. A writer of the block
    /// begun meanwhile on another queue counts a second write, so the block takes no early copy
    /// and its download copies it, as where that writer began before the buffer's commit.
    pub(crate) fn finish(
        &self,
        device: &P::Device,
        queue: u64,
        on: Option<&P::CommandQueue>,
        cb: &P::CommandBuffer,
        mut uses: Uses<P>,
        commit: impl FnOnce() -> RaiseResult<()>,
    ) -> RaiseResult<()> {
        #[cfg(windows)]
        let mut undrawn = Vec::new();
        let signalled = {
            let mut state = self.lock();
            #[cfg(windows)]
            undrawn.extend(state.undrawn(&uses.blocks));
            let unseen: Vec<u64> = (uses.blocks.iter())
                .filter(|c| c.writes && !uses.seen.contains(&c.block))
                .map(|c| c.block)
                .collect();
            state.unseen_writes(&uses.blocks, &unseen, uses.video, &uses.named);
            state.shapes_written(&uses.blocks, &uses.shapes);
            state.over_written(&uses.blocks, &uses.over);
            // An early copy goes through the cache's buffer: one whose CPU reads its writes back,
            // its pages in a buffer or by their runs, as copied pages take none
            // ([`SurfaceCaches::early_copies`]).
            let buffers = (uses.blocks.iter())
                .filter(|c| c.writes)
                .filter_map(|c| {
                    let early = MemoryFor::EarlyCopy;
                    state.deferred_buffer(c.block, early, |cache| {
                        let copied = matches!(cache.pages, Some(CachePages::Copied(_)) | None);
                        cache.read_back.on && !copied
                    })
                })
                .collect();
            (
                state.after(device, queue, cb, &uses.blocks, &uses.holds),
                buffers,
            )
        };
        let (signalled, buffers) = signalled;
        // Textures no picture is drawn into are cleared to the zeros they owe before the commit,
        // with the lock let go of, and said written to their surfaces' memory, so every later
        // use of their caches reads them (`exported::undrawn`).
        #[cfg(windows)]
        for (drawn, memory) in undrawn {
            drawn.unwritten(&*memory);
        }
        let done = signalled.and_then(|value| commit().map(|()| value));
        if done.is_ok() {
            self.make_memory(buffers, MemoryFor::EarlyCopy);
        }
        let mut state = self.lock();
        // Committed with no video op, its end is a mark the CPU's waits of the host's video find
        // in each cache it used ([`SurfaceCache::ended`]).
        if let Ok(Some(value)) = done
            && !uses.video
        {
            state.note_ended(queue, value, &uses.blocks);
        }
        let done = done.map(|_| ());
        // The pieces the copies its finish makes (those deferred behind it), and a recovery's
        // refills, would make for want of a spare are made with the lock let go of, and reserved
        // for their blocks (the module doc, "Staged copies").
        let deferred = state.deferred_ways(&uses.blocks);
        reserve_ahead(&mut state, device, &deferred);
        state.after_recovery(device);
        // The read-back queue runs its copies in order, so one behind a buffer that waits for a
        // deferred copy not yet made would hold every copy after it there, one of which that
        // deferred copy may wait for: such a buffer's write is copied out by the download that
        // follows instead. One on its own queue, behind it, holds nothing of another's.
        let early = on.is_some() || state.all_made(&uses.follows);
        if done.is_ok()
            && early
            && let Err(raise) = refusing(|| state.early_copies(device, queue, on, &uses.blocks))
        {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "queue {queue:#x}: the platform raised at an early copy of a device cache into \
                 its pages ({raise:?}); the lock that follows downloads it"
            );
        }
        if done.is_ok() {
            state.leave(&uses.blocks, &uses.follows);
        } else {
            // Never run, so nothing waits behind it.
            state.unhold(&uses.blocks);
        }
        uses.blocks.clear();
        let tell = state.take_tell();
        drop(state);
        self.moved.notify_all();
        self.tell(tell);
        done
    }

    /// Fills the cache of the block at `block` where a present of it at `generation` needs it
    /// ([`SurfaceCaches::fill_now`]), after every command buffer begun and not finished that uses
    /// it, waiting for none: the wait for the fill, which the caller hands to the present, waiting
    /// for nothing on the GPU; `None` where the present waits for no fill.
    pub(crate) fn fill_now(
        &self,
        device: &P::Device,
        block: u64,
        generation: u64,
    ) -> RaiseResult<Option<FillWait>> {
        let mut state = self.lock();
        recover(&mut state, device);
        state.touch_shapes(block);
        if !state.needs_fill_at(block, generation) {
            return Ok(None);
        }
        // The pieces its staged fill would make for want of a spare are made with the lock let
        // go of, and reserved for the block (the module doc, "Staged copies").
        if state.fills_at(block, generation)
            && let Some((lens, first)) = state.lacking(block, Way::In)
        {
            reserve_unlocked(&mut state, device, vec![(block, lens, first)]);
            if !state.needs_fill_at(block, generation) {
                return Ok(None);
            }
        }
        state.fill_now(device, block, generation)
    }

    /// `SURFACE_DOWNLOAD` of the block at `block` ([`SurfaceCaches::download`]), after every
    /// command buffer begun and not finished that may write it, waiting for none
    /// ([`Self::after_writers`]), `ran` as it is carried out then, and what it waited for then in
    /// `trace`: `done` once the pages hold the cache, or `failed` where the platform raised at
    /// the copy or refused a command of it (the module doc, "Refused copies").
    #[allow(clippy::too_many_arguments)] // the download's, and its trace
    pub(crate) fn download(
        &self,
        device: &P::Device,
        block: u64,
        region: Arc<Region>,
        ran: Answer,
        trace: Arc<CopyTrace>,
        done: Box<dyn FnOnce() + Send>,
        failed: Box<dyn FnOnce(Raise) + Send>,
    ) {
        // A written cache's copy goes through its buffer, but for one that moves none of its
        // bytes ([`SurfaceCache::moves_none_out`]).
        let buffer = self
            .lock()
            .deferred_buffer(block, MemoryFor::Download, |c| {
                c.holds_write() && !c.moves_none_out()
            });
        self.make_memory(buffer.into_iter().collect(), MemoryFor::Download);
        let mut state = self.lock();
        // The pieces a staged copy of its cache, and a recovery's refills, would make for want of
        // a spare are made with the lock let go of, and reserved for their blocks (the module
        // doc, "Staged copies").
        let wants = match state.release_may_copy(block, false) {
            true => vec![(block, Way::Out)],
            false => Vec::new(),
        };
        reserve_ahead(&mut state, device, &wants);
        let op = download_op(device, block, region, ran, trace, done, failed);
        state.after_writers(device, block, op);
        drop(state);
        self.moved.notify_all();
    }

    /// [`Self::download`] where it waits for no lock and commits no copy now: the caches' lock
    /// is tried, and the download asked only where it copies nothing at once
    /// ([`SurfaceCaches::copies_now`]): its cache nothing wrote since its last copy (an early
    /// copy, landed or not, holds the write), or a command buffer still walked may write it, in
    /// whose finish it is made. Whether it was asked; where not, `done` and `failed` are dropped
    /// ungiven.
    #[allow(clippy::too_many_arguments)] // the download's, and its trace
    pub(crate) fn try_download(
        &self,
        device: &P::Device,
        block: u64,
        region: Arc<Region>,
        ran: Answer,
        trace: Arc<CopyTrace>,
        done: Box<dyn FnOnce() + Send>,
        failed: Box<dyn FnOnce(Raise) + Send>,
    ) -> bool {
        let Some(mut state) = self.try_lock() else {
            return false;
        };
        if state.copies_now(block) {
            return false;
        }
        state.after_writers(
            device,
            block,
            download_op(device, block, region, ran, trace, done, failed),
        );
        drop(state);
        self.moved.notify_all();
        true
    }

    /// [`Self::try_download`] on a doorbell's thread, the guest's vCPU: whether the download is
    /// carried out at once with nothing to copy and nothing to wait for
    /// ([`SurfaceCaches::downloaded_now`]), the caches' lock tried, which the caller then answers.
    /// Allocates and frees nothing.
    pub(crate) fn try_downloaded(&self, block: u64) -> bool {
        let Some(mut state) = self.try_lock() else {
            return false;
        };
        let done = state.downloaded_now(block);
        drop(state);
        if done {
            self.moved.notify_all();
        }
        done
    }

    /// The block at `block` went, its `BLOCK_RELEASE` ([`SurfaceCaches::released`]), after every
    /// command buffer begun and not finished that may write its cache, waiting for none
    /// ([`Self::after_writers`]), `ran` as it is carried out then: `done` once the pages hold the
    /// cache, or `failed` where the platform raised at the copy or refused a command of it (the
    /// module doc, "Refused copies"), and the cache handed to
    /// `let_go`, which lets go of it on a thread of its own, with no lock of the caches' held.
    /// A release that may copy its cache waits for its turn first ([`ReleasePace`]), timed by
    /// `now`, the platform's monotonic clock. Nothing names the block until it is answered: the
    /// kext gives it out again only then.
    #[allow(clippy::too_many_arguments)] // the release, its answers, what the copy reads, a clock
    pub(crate) fn release(
        self: &Arc<Self>,
        device: &P::Device,
        block: u64,
        flags: u32,
        region: Arc<Region>,
        ran: Answer,
        trace: Arc<CopyTrace>,
        done: Box<dyn FnOnce() + Send>,
        failed: Box<dyn FnOnce(Raise) + Send>,
        let_go: Box<dyn FnOnce(SurfaceCache<P>) + Send>,
        now: Now,
    ) {
        let on = device.clone_ref();
        let unheld =
            flags & RGFX_BLOCK_RELEASE_UNHELD != 0 && surface_clients(&region, block) == Some(0);
        // Its copy into the pages lands with its answer, which a `SURFACE_PAGES` over the same
        // pages waits for from here, while the copy waits for the buffers that write the cache,
        // and for its turn.
        let (done, failed, may_copy, reserve, buffer) = {
            let mut state = self.lock();
            let may_copy = state.release_may_copy(block, unheld);
            let buffer = state.deferred_buffer(block, MemoryFor::Release, |c| {
                may_copy && !c.moves_none_out()
            });
            let lacking = may_copy.then(|| state.lacking(block, Way::Out)).flatten();
            let reserve = lacking.map(|(lens, first)| Reserve {
                spares: Arc::clone(&state.spares),
                lens,
                first,
                timed: state.staged.clone(),
            });
            let runs = (state.by_block.contains_key(&block))
                .then(|| (state.watched.0.lock().get(&block)).map(|p| p.runs.clone()))
                .flatten();
            match runs {
                Some(runs) => {
                    let landing = Landing::new();
                    state.note_into(runs, &landing);
                    let lands = Arc::clone(&landing);
                    let done: Box<dyn FnOnce() + Send> = Box::new(move || {
                        lands.land();
                        done();
                    });
                    let failed: Box<dyn FnOnce(Raise) + Send> = Box::new(move |raise| {
                        landing.land();
                        failed(raise);
                    });
                    (done, failed, may_copy, reserve, buffer)
                }
                None => (done, failed, may_copy, reserve, buffer),
            }
        };
        self.make_memory(buffer.into_iter().collect(), MemoryFor::Release);
        let op: PacedOp<P> = Box::new(move |state, turn| {
            ran();
            let device = on;
            let cpu = cpu_generation(&region, block);
            let clients = surface_clients(&region, block);
            let answers = CopyAnswers::new(done, failed);
            let asked = answers.clone();
            let released = refusing(|| {
                state.released(&device, block, flags, cpu, clients, asked, Some(&trace))
            });
            let copy = state.release_copy.take();
            if let Some(turn) = turn {
                turn.made(state, block, copy);
            }
            match released {
                Ok(Some(cache)) => let_go(cache),
                Ok(None) => {}
                Err(raise) => answers.failed(raise),
            }
        });
        if !may_copy {
            self.after_writers(device, block, Box::new(move |state| op(state, None)));
            return;
        }
        // A copy that lacks pieces has them made on the pace's thread first.
        let turn = reserve
            .is_none()
            .then(|| self.pace.turn_now(&now))
            .flatten();
        match turn {
            Some(turn) => {
                self.after_writers(device, block, Box::new(move |state| op(state, Some(turn))));
            }
            None => ReleasePace::wait_turn(self, device, block, op, now, reserve),
        }
    }

    /// Runs `op` on the caches once every command buffer begun and not finished that may write
    /// the block at `block`'s cache has finished, after the copies of it asked before: here
    /// where none is, else in the last one's finish, on its thread, waiting for nothing here. A
    /// command buffer begun meanwhile whose use may write the cache waits for it on the GPU
    /// ([`SurfaceCaches::follow`]), as one begun after the copy, which the ring-0 thread that
    /// asked for it made before going on, was ordered after it.
    fn after_writers(&self, device: &P::Device, block: u64, op: CopyOut<P>) {
        let mut state = self.lock();
        state.after_writers(device, block, op);
        drop(state);
        self.moved.notify_all();
    }

    /// Makes the memory of `buffer`, the buffer of the block at `block`'s cache itself, that a
    /// command buffer's walk names (`super::GraphicsDecoder::require_buffer`), where it is not
    /// made yet (the module doc, "Deferred memory"): whether it holds its memory
    /// ([`MemoryOf::Made`]), the platform refused it ([`MemoryOf::Refused`]), or it lacks the
    /// pages, which nothing can copy into it before the command ([`MemoryOf::Lacks`]).
    ///
    /// A buffer whose memory is not made may lack the pages, which a fill copied into its shapes
    /// alone (the module doc, "Straight fills"), where no begin readied it: the begin of a buffer
    /// whose video ops name it makes its memory and has it take the pages
    /// ([`Reach::named`]), and a texture made over it has it take them as it is made
    /// ([`Self::texture_over`]). Any other command that names it is met inside its encoder, where
    /// no copy can go before it: it would read the zeros of the memory's make, not the pages. Its
    /// memory is left unmade, the command dropped and its command buffer failed with Metal's
    /// internal error by the caller, counted ([`shapes::LACKING_NAMED`],
    /// [`CacheCounts::lacking_named`]), its first logged. The bundle never names such a buffer:
    /// its id goes out only in `TEXTURE_FROM_IOSURFACE` creates, and `RgfxTexture.buffer` is nil
    /// for an IOSurface texture, so no render, compute or blit op of the guest's names it.
    pub(crate) fn memory_of(&self, block: Option<u64>, buffer: &P::Buffer) -> MemoryOf {
        if !buffer.memory_made()
            && let Some(block) = block
            && self.lock().named_lacking(block)
        {
            reims_vgpu_vulkan::answer::count_kind(shapes::LACKING_NAMED);
            if !LACKING_LOGGED.swap(true, Ordering::Relaxed) {
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = shapes::LACKING_NAMED;
                    "a command names the buffer of the IOSurface block at {block:#x}'s device \
                     cache, which lacks the pages its shapes took: the command is dropped, and \
                     its command buffer fails with the internal error ({}; the rest are counted)",
                    shapes::LACKING_NAMED
                );
            }
            return MemoryOf::Lacks;
        }
        match memory_of::<P>(buffer, MemoryFor::Command) {
            true => MemoryOf::Made,
            false => MemoryOf::Refused,
        }
    }

    /// A texture is about to be made over the buffer of the block at `block`'s cache itself: a
    /// buffer that lacks the pages its shapes took (the module doc, "Straight fills") has its
    /// memory made, and the pieces of its fill, with the caches' lock let go of, and takes the
    /// pages and the dirty shapes' writes on the transfer queue ([`SurfaceCaches::take_pages`]),
    /// so the texture reads the surface and not the make's zeros; the uses of the block counted
    /// after it wait for it on the GPU. Nothing for any other buffer.
    pub(crate) fn texture_over(&self, device: &P::Device, block: u64) -> RaiseResult<()> {
        let buffer = self
            .lock()
            .deferred_buffer(block, MemoryFor::Texture, |c| c.lacks);
        let Some(buffer) = buffer else {
            return Ok(());
        };
        self.make_memory(vec![buffer], MemoryFor::Texture);
        let mut state = self.lock();
        reserve_ahead(&mut state, device, &[(block, Way::In)]);
        let taken = state.take_pages(device, block);
        drop(state);
        self.moved.notify_all();
        taken
    }

    /// Makes the memory of `buffers`, caches' buffers in the per-shape form
    /// ([`SurfaceCaches::deferred_buffer`]), with the caches' lock let go of, as [`CacheMaker`]'s
    /// makes are: the copy through each that follows then makes none under it (the module doc,
    /// "Deferred memory"), for `made_for`. Each reference is let go of here. One the platform
    /// refuses is asked again at the copy, which then copies nothing.
    fn make_memory(&self, buffers: Vec<P::Buffer>, made_for: MemoryFor) {
        if buffers.is_empty() {
            return;
        }
        for buffer in &buffers {
            memory_of::<P>(buffer, made_for);
        }
        if let Err(refusal) = refusals::refusing(move || drop(buffers)) {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "a reference to a device cache's buffer was let go of, and its release was \
                 refused: {refusal}"
            );
        }
    }

    /// The block at `block` named again without a cache, or over other pages, loses it
    /// ([`SurfaceCaches::released`]), after every command buffer begun and not finished that may
    /// write it and the copies of it asked, waiting for them here: the buffers made over the
    /// block after it lie over its pages. The cache is returned, for the caller to let go of
    /// with the lock let go. `done` once the pages hold it; a copy the platform refused a
    /// command of gives none, counted (the module doc, "Refused copies").
    pub(crate) fn released(
        &self,
        device: &P::Device,
        block: u64,
        done: Box<dyn FnOnce() + Send>,
    ) -> RaiseResult<Option<SurfaceCache<P>>> {
        let mut state = self.lock();
        self.wait_copies(&mut state, block);
        let wants = match state.release_may_copy(block, false) {
            true => vec![(block, Way::Out)],
            false => Vec::new(),
        };
        if reserve_ahead(&mut state, device, &wants) {
            self.wait_copies(&mut state, block);
        }
        let answers = CopyAnswers::new(done, Box::new(|_| {}));
        state.released(device, block, 0, None, None, answers, None)
    }

    /// A cache for the block at `block`, whose surface's pages `view` maps: `Ok(false)` where
    /// the platform made no buffer for it, and the block keeps its view. `host_pages` are the
    /// pages' host addresses in the guest's RAM, [`device_writes::sorted`], which the host's
    /// devices' writes are watched over. A new cache is made as zeros
    /// ([`SurfaceCaches::zeros_of_new`]), and owes its first fill from the pages as of
    /// `generation`, the CPU's generation of the surface in the block's header (the module doc,
    /// "Fill"); `Ok(false)` too where the platform made no transfer queue for its copies, or no
    /// command buffer for the zeros of a cache the host's video writes itself, as for no buffer:
    /// no cache holds what the GPU's memory held before.
    ///
    /// A block that has a cache keeps it where its pages are the same, filled again from them as
    /// of `generation` ([`SurfaceCaches::fill_named_again`]), as the kext's generations of the
    /// surface may count anew; any other goes as at a release ([`SurfaceCaches::released`]).
    /// Either way what a buffer wrote of the cache is copied into the pages first. (The kext names
    /// a block's pages once, before any process holds it, and a block's offset is given out again
    /// only once its release is answered.)
    ///
    /// It follows every command buffer begun and not finished that may write the cache the block
    /// had, and the copies of it asked. The cache's buffer, and the buffer over `view` its copies
    /// take, are made with the caches' lock let go of ([`CacheMaker`]), and taken under it
    /// ([`SurfaceCaches::make_with`]). Where the caches' copies are staged, they take no buffer
    /// over `view`: the cache copies its pages (the module doc, "Staged copies").
    pub(crate) fn make(
        &self,
        device: &P::Device,
        block: u64,
        view: &Arc<SurfaceView<P>>,
        host_pages: Vec<Range<u64>>,
        generation: u64,
        layout: CacheLayout,
    ) -> RaiseResult<bool> {
        let length = view.length();
        if self.staged() {
            let pages = || Ok(CopiedPages::of_view(view, length).map(staged_pages));
            return self.make_with(device, block, length, host_pages, generation, layout, pages);
        }
        let pages = || {
            let over = || buffer_over(device, view, 0, length, 0, None);
            (super::unkept::Kind::CacheView.making(over)).map(|b| b.map(CachePages::View))
        };
        self.make_with(device, block, length, host_pages, generation, layout, pages)
    }

    /// [`Self::make`] of a cache of `length` bytes whose copies' other end `pages` makes, placed
    /// and laid out as `layout` says ([`CacheLayout`]): a block that keeps its cache
    /// has it filled again under the lock ([`SurfaceCaches::keeps`]); for any other the cache's
    /// buffer, and then `pages`, are made with the lock let go of and taken under it, and what was
    /// not taken is let go of once the lock is let go of again.
    #[allow(clippy::too_many_arguments)] // make's, and what makes the pages
    fn make_with(
        &self,
        device: &P::Device,
        block: u64,
        length: u64,
        host_pages: Vec<Range<u64>>,
        generation: u64,
        layout: CacheLayout,
        pages: impl FnOnce() -> RaiseResult<Option<CachePages<P>>>,
    ) -> RaiseResult<bool> {
        let mut state = self.lock();
        self.wait_copies(&mut state, block);
        // The pieces its copies under the lock (out of the cache it has, and its fill where it
        // keeps it), and a recovery's refills, would make for want of a spare are made with the
        // lock let go of, and reserved for their blocks (the module doc, "Staged copies").
        let remade = state.remade_ways(block, length, &host_pages);
        if reserve_ahead(&mut state, device, &remade) {
            self.wait_copies(&mut state, block);
        }
        if state.keeps(block, length, &host_pages) {
            return state.named_again(device, block, generation);
        }
        let (room, maker) = (state.cache_room(block), state.maker());
        drop(state);
        let layout = layout.into_planes();
        // None past the caches' budget, which the make under the lock counts.
        let mut made = (length <= room).then(|| {
            let made = maker.make::<P>(device, length, layout.as_deref());
            made.and_then(|cache| {
                let pages = match cache.made.is_some() {
                    true => pages()?,
                    false => None,
                };
                Ok(Made { cache, pages })
            })
        });
        let mut state = self.lock();
        self.wait_copies(&mut state, block);
        let remade = state.remade_ways(block, length, &host_pages);
        if reserve_ahead(&mut state, device, &remade) {
            self.wait_copies(&mut state, block);
        }
        let taken = state.make_with(
            device, block, length, host_pages, generation, layout, &mut made,
        );
        drop(state);
        drop(made);
        taken
    }

    /// A cache of zeros for the deferred block at `block` ([`SurfaceCaches::make_deferred`]),
    /// carrying `carried` where given, after every command buffer begun and not finished that may
    /// write the cache it had, and the copies of it asked. Its buffer is made with the caches'
    /// lock let go of ([`CacheMaker`]), where the deferred caches' budget has room for it then
    /// ([`SurfaceCaches::deferred_room`]), and taken under the lock where the budget still has
    /// room for it: one made while other deferrals took that room is refused as a deferral
    /// without room is, and its buffer let go of once the lock is let go of.
    #[allow(clippy::too_many_arguments)] // the deferral's, and its carried pages
    pub(crate) fn make_deferred(
        &self,
        device: &P::Device,
        block: u64,
        length: u64,
        block_size: u64,
        layout: CacheLayout,
        carried: Option<CarriedPages>,
        host_pages: Vec<Range<u64>>,
    ) -> RaiseResult<bool> {
        let (room, maker) = {
            let state = self.lock();
            (state.deferred_room(block), state.maker())
        };
        let layout = layout.into_planes();
        let mut made = (length <= room).then(|| maker.make::<P>(device, length, layout.as_deref()));
        let mut state = self.lock();
        self.wait_copies(&mut state, block);
        let taken = state.make_deferred(
            device, block, length, block_size, layout, carried, host_pages, &mut made,
        );
        drop(state);
        drop(made);
        taken
    }

    /// The deferred block at `block`'s pages taken for its cache ([`SurfaceCaches::attach`]),
    /// which copies nothing, so waits for no command buffer.
    pub(crate) fn attach(
        &self,
        device: &P::Device,
        block: u64,
        named: Named<P>,
        host_pages: Vec<Range<u64>>,
    ) -> RaiseResult<Option<bool>> {
        self.lock().attach(device, block, named, host_pages)
    }

    /// A cache of `length` bytes for the block of `block_size` bytes at `block`, named cached,
    /// whose pages the host made no view of, or no buffer over (`super::surface_shapes`): its
    /// pages `copied` from the guest's RAM, each run's host address and bytes in the surface's
    /// order, as a deferred block's are taken ([`CachePages::Copied`], the module doc, "Deferred
    /// blocks"), each fill and download going through a Shared buffer the host's CPU fills from
    /// them or empties into them; and the buffers over the block, which has no view, are the
    /// cache ([`SurfaceCaches::unviewed_buffer`]). Else as [`Self::make`]; `Ok(false)` too where
    /// the pages hold fewer than `length` bytes.
    #[allow(clippy::too_many_arguments)] // make's, and the block's size
    pub(crate) fn make_copied(
        &self,
        device: &P::Device,
        block: u64,
        length: u64,
        block_size: u64,
        copied: &[(HostPtr, u64)],
        host_pages: Vec<Range<u64>>,
        generation: u64,
        layout: CacheLayout,
    ) -> RaiseResult<bool> {
        let Some(copied) = CopiedPages::new(copied, length, Some(block_size)) else {
            return Ok(false);
        };
        let pages = || Ok(Some(CachePages::Copied(Arc::new(copied))));
        self.make_with(device, block, length, host_pages, generation, layout, pages)
    }

    /// A cache for the block at `block`, named by its pages' runs with no view
    /// ([`super::surface_pages`]): `runs` in the surface's order, and `unmade`, which makes the
    /// view where the platform refuses a copy by them, or which holds the guest RAM's mapping of
    /// them where the caches' copies are staged, the cache copying the pages of `runs` (the module
    /// doc, "Staged copies"); else as [`Self::make`].
    #[allow(clippy::too_many_arguments)] // make's, and the runs
    pub(crate) fn make_by_runs(
        &self,
        device: &P::Device,
        block: u64,
        runs: Vec<Range<u64>>,
        unmade: Arc<Unmade<P>>,
        host_pages: Vec<Range<u64>>,
        generation: u64,
        layout: CacheLayout,
    ) -> RaiseResult<bool> {
        let length = unmade.length();
        if self.staged() {
            let pages = || Ok(CopiedPages::of_runs(&runs, unmade, length).map(staged_pages));
            return self.make_with(device, block, length, host_pages, generation, layout, pages);
        }
        let pages = || Ok(Some(CachePages::Runs { runs, unmade }));
        self.make_with(device, block, length, host_pages, generation, layout, pages)
    }

    /// A buffer over the block at `block` made in `context`, its cache the buffer
    /// ([`SurfaceCaches::buffer_made`]): the first fill the cache owes is made now where another
    /// context than its owner's made it.
    pub(crate) fn buffer_made(
        &self,
        device: &P::Device,
        block: u64,
        context: Option<u32>,
    ) -> RaiseResult<()> {
        let mut state = self.lock();
        // The pieces its fill would make for want of a spare are made with the lock let go of,
        // and reserved for the block (the module doc, "Staged copies").
        if state.buffer_made_fills(block, context) {
            reserve_ahead(&mut state, device, &[(block, Way::In)]);
        }
        state.buffer_made(device, block, context)
    }

    /// A decode into the block at `block`'s surface answered its picture (`picture`) or none
    /// ([`SurfaceCaches::decoded`]), the fill for none made on `device`.
    pub(crate) fn decoded(
        &self,
        device: Option<&P::Device>,
        block: u64,
        picture: bool,
    ) -> RaiseResult<()> {
        let mut state = self.lock();
        // The pieces its fill would make for want of a spare are made with the lock let go of,
        // and reserved for the block (the module doc, "Staged copies").
        if let Some(device) = device
            && state.decoded_fills(block, picture)
        {
            reserve_ahead(&mut state, device, &[(block, Way::In)]);
        }
        state.decoded(device, block, picture)
    }

    /// A decode into the block at `block`'s surface failed, answering no picture: where it took
    /// the cache's first fill as met ([`SurfaceCache::zeros`]), the fill is made, on `device`, as
    /// [`Self::decoded`] makes it for a decode that answers none; else nothing.
    pub(crate) fn decode_failed(&self, device: Option<&P::Device>, block: u64) -> RaiseResult<()> {
        let zeros = (self.lock().by_block.get(&block)).is_some_and(|cache| cache.zeros);
        if !zeros {
            return Ok(());
        }
        self.decoded(device, block, false)
    }

    /// The deferred block at `block`'s pages taken copied ([`SurfaceCaches::attach_copied`]),
    /// which copies nothing, so waits for no command buffer.
    pub(crate) fn attach_copied(
        &self,
        block: u64,
        copied: &[(HostPtr, u64)],
        host_pages: Vec<Range<u64>>,
    ) -> Option<bool> {
        self.lock().attach_copied(block, copied, host_pages)
    }

    /// Waits, on the calling thread, for the last fill of the block at `block`'s cache to be done,
    /// with no lock held, woken as the platform sees the fill done: for work the host starts
    /// outside a command buffer that writes the cache, which a command buffer's wait does not
    /// order. A deferred fill is waited for until it is made, as a begin waited for the command
    /// buffers before it (counted, [`CacheCounts::cpu_waits`]), and then as a fill made is; each
    /// until `over` answers true ([`Over`]). Of the deferred fills, only one asked before the
    /// uses counted from `below` on ([`SurfaceCaches::last_fill_below`]): a video op of a command
    /// buffer's walk passes its buffer's [`Begin::counted`], and a fill asked since follows the
    /// buffer, made at its finish; `u64::MAX` waits for the last fill asked. True where it is
    /// done, or the block has no cache or no such fill. A wait that finds the fill not done is
    /// counted, with the longest, timed on `now`, the platform's monotonic clock
    /// ([`shapes::ShapeCounts::video_fill_waits`]): a video op's.
    pub(crate) fn wait_filled(
        &self,
        block: u64,
        below: u64,
        over: Over<'_>,
        now: &dyn Fn() -> MonoTime,
    ) -> bool {
        let fill = {
            let mut state = self.lock();
            let fill = state.last_fill_below(block, below);
            if let Some(FillWait::Deferred(filled)) = &fill
                && !filled.done()
            {
                state.counts.cpu_waits += 1;
            }
            fill
        };
        let Some(fill) = fill.filter(|fill| !fill.done()) else {
            return true;
        };
        let start = now();
        let done = fill.wait(over);
        let waited = now().saturating_duration_since(start);
        reims_vgpu_vulkan::core::long_waits::waited("video-fill", waited);
        let waited = waited.as_micros();
        let waited = u64::try_from(waited).unwrap_or(u64::MAX);
        let mut state = self.lock();
        let counts = &mut state.counts.shapes;
        counts.video_fill_waits += 1;
        counts.video_fill_wait_max_us = counts.video_fill_wait_max_us.max(waited);
        done
    }

    /// What a video op's wait for the block at `block`'s cache waits on now ([`Self::wait_filled`],
    /// [`Self::wait_copied_out`]), for its log: the cache's last fill, asked and not yet made, or
    /// made and not done, with the command buffer whose begin asked it and the ends of the
    /// queues it waits for on the GPU, each with what that queue's buffers wait for of other
    /// queues not yet finished ([`SurfaceCaches::held`]); and its copy into its pages still
    /// landing.
    pub(crate) fn waits_named(&self, block: u64) -> String {
        self.lock().waits_named(block)
    }

    /// Waits, on the calling thread, for the command buffers committed before it that used the
    /// block at `block`'s cache with no video op to end ([`SurfaceCache::ended`]): each queue's
    /// latest, or where `writers` each queue's latest that may write the cache, by the value of
    /// the queue's end event, until `over` answers true ([`Over`]), with no lock held. Only
    /// buffers whose use was counted before `below`, the waiting buffer's [`Begin::counted`]
    /// (`u64::MAX`: every one): a buffer begun after it may wait on the GPU for a copy that
    /// follows it, made at its finish, after this wait ([`QueueEnds::of`]). For the
    /// host's video, whose work runs off the queues: a decode waits so for every use of its
    /// output, its own queue's among them, which the queue's order of GPU work does not hold for
    /// it, as a Mac's queue runs its buffers' work on a surface in their order; an encode, which
    /// only reads its source, for the writers alone. True where none is left, or the block has no
    /// cache. A wait that finds a mark not reached is counted, with the longest, timed on `now`,
    /// and so are the marks of queues other than `own`, the waiting buffer's, it found not
    /// reached ([`CacheCounts::user_waits`]).
    pub(crate) fn wait_users_ended(
        &self,
        block: u64,
        writers: bool,
        own: u64,
        below: u64,
        over: Over<'_>,
        now: &dyn Fn() -> MonoTime,
    ) -> bool {
        let mut start = None;
        let mut others = 0;
        let done = loop {
            let Some((_, event, value, other)) = self.lock().unended(block, writers, own, below)
            else {
                break true;
            };
            if start.is_none() {
                start = Some(now());
                others = other;
            }
            let slice = u64::try_from(FILL_WAIT_SLICE.as_millis()).unwrap_or(u64::MAX);
            if !event.wait_until_signaled_value(value, slice) && over() {
                break false;
            }
        };
        if let Some(start) = start {
            let waited = now().saturating_duration_since(start);
            reims_vgpu_vulkan::core::long_waits::waited("video-users", waited);
            let waited = u64::try_from(waited.as_micros()).unwrap_or(u64::MAX);
            let counts = &mut self.lock().counts;
            counts.user_waits += 1;
            counts.user_wait_longest_us = counts.user_wait_longest_us.max(waited);
            counts.user_waits_other_queues += others;
        }
        done
    }

    /// Waits, on the calling thread, for an early copy of the block at `block`'s cache into its
    /// pages still in flight to land ([`SurfaceCaches::early_copies`]), until `over` answers true
    /// ([`Over`]), with no lock held, woken as it lands: for work the host starts outside a
    /// command buffer that writes the cache, which a command buffer's wait does not order, so the
    /// copy never reads what it writes. The last copy behind a writer whose use was counted
    /// before `below`, the waiting buffer's [`Begin::counted`] (`u64::MAX`: the last copy): a
    /// writer begun after the waiting buffer may wait on the GPU for that buffer, and its copy
    /// with it, which would land only after this wait ([`ReadBack::copies`]). True where it
    /// landed, or the block has no cache or no such copy in flight.
    pub(crate) fn wait_copied_out(&self, block: u64, below: u64, over: Over<'_>) -> bool {
        let landing = (self.lock().by_block.get(&block)).and_then(|cache| {
            (cache.read_back.copies.iter().rev())
                .find(|&&(writer, _)| writer < below)
                .map(|(_, landing)| Arc::clone(landing))
        });
        landing.is_none_or(|landing| landing.wait(over))
    }

    /// Waits, on the calling thread, for every copy of a cache into the pages of host addresses
    /// `runs` ([`device_writes::sorted`]) asked and not yet landed
    /// ([`SurfaceCaches::copies_into`]), each `timeout` at most, with no lock held: for a
    /// `SURFACE_PAGES` over pages a released block's cache still copies into, whose new block's
    /// buffers the copy would land over. True where none is left.
    pub(crate) fn wait_copies_into(
        &self,
        runs: &[Range<u64>],
        timeout: std::time::Duration,
    ) -> bool {
        let landings = self.lock().copies_into(runs);
        (landings.iter()).all(|landing| landing.wait(&mut after(timeout)))
    }
}

/// A `SURFACE_DOWNLOAD` of the block at `block` as a copy out of its cache
/// ([`SurfaceCaches::download`]), reading the CPU's generation in the block's header in `region`
/// as it is made, `ran` first: `done` once the pages hold the cache, or `failed` where the
/// platform raised.
/// Makes the pieces each `(block, lens, first)` of `lacking` names ([`SurfaceCaches::lacking`])
/// with the caches' lock, `state`, let go of, and reserves them for their blocks
/// ([`SurfaceCaches::reserved`]), so no copy makes them under it (the module doc, "Staged
/// copies"). Pieces the platform raises at are left to their copy, which raises.
fn reserve_unlocked<P: Platform>(
    state: &mut Locked<'_, P>,
    device: &P::Device,
    lacking: Vec<(u64, Vec<u64>, bool)>,
) {
    if lacking.is_empty() {
        return;
    }
    let (spares, timed) = (Arc::clone(&state.spares), state.staged.clone());
    let made: Vec<(u64, Vec<Piece<P>>)> = state.unlocked(|| {
        (lacking.into_iter())
            .filter_map(|(block, lens, first)| {
                let pieces = spares.pieces(device, &lens, first, timed.as_ref());
                pieces.ok().flatten().map(|pieces| (block, pieces))
            })
            .collect()
    });
    for (block, pieces) in made {
        state.reserved.entry(block).or_default().extend(pieces);
    }
}

/// The pieces the staged copies `wants` names (by block and way) would make for want of a piece
/// reserved for their blocks or a spare ([`SurfaceCaches::reserve_spares`]), with those of the
/// refills of a recovery of `device` not yet seen ([`SurfaceCaches::refills`]), made with the
/// caches' lock let go of and reserved for their blocks ([`reserve_unlocked`]), so the copies the
/// holder makes next take them under it (the module doc, "Staged copies"). Whether it let go of
/// the lock.
fn reserve_ahead<P: Platform>(
    state: &mut Locked<'_, P>,
    device: &P::Device,
    wants: &[(u64, Way)],
) -> bool {
    let mut wants = wants.to_vec();
    wants.extend(state.refills(device));
    let lacking = state.reserve_spares(&wants);
    let any = !lacking.is_empty();
    reserve_unlocked(state, device, lacking);
    any
}

/// The caches after a recovery of `device` ([`SurfaceCaches::after_recovery`]), the pieces their
/// refills lack made first with the lock let go of ([`reserve_ahead`]).
fn recover<P: Platform>(state: &mut Locked<'_, P>, device: &P::Device) {
    reserve_ahead(state, device, &[]);
    state.after_recovery(device);
}

fn download_op<P: Platform>(
    device: &P::Device,
    block: u64,
    region: Arc<Region>,
    ran: Answer,
    trace: Arc<CopyTrace>,
    done: Box<dyn FnOnce() + Send>,
    failed: Box<dyn FnOnce(Raise) + Send>,
) -> CopyOut<P> {
    let device = device.clone_ref();
    Box::new(move |state| {
        ran();
        let cpu = cpu_generation(&region, block);
        let answers = CopyAnswers::new(done, failed);
        let asked = answers.clone();
        if let Err(raise) = refusing(|| state.download(&device, block, cpu, asked, Some(&trace))) {
            answers.failed(raise);
        }
    })
}

/// Notes in `cache` what its fill, asked by `asker` where a command buffer's begin asked it,
/// waits for on the GPU ([`wait_for_users`]), for the log of a wait for it
/// ([`Caches::waits_named`]); counted in `counts` where one of the cache's users waits on the GPU,
/// as `held` says, for `asker`'s buffer or a later one of its queue
/// ([`CacheCounts::behind_later`]).
fn note_fill_waits<P: Platform>(
    cache: &mut SurfaceCache<P>,
    asker: Option<Asker>,
    held: &[HeldUser],
    counts: &mut CacheCounts,
) {
    let mut users: Vec<(u64, u64)> = cache.users.iter().map(|(&q, &v)| (q, v)).collect();
    users.sort_unstable();
    let behind = asker.as_ref().is_some_and(|by| {
        (held.iter()).any(|h| {
            h.behind(by) && (users.iter()).any(|&(queue, end)| queue == h.queue && end >= h.end)
        })
    });
    counts.behind_later += u64::from(behind);
    let out = (cache.out.as_ref()).is_some_and(|out| out.own.is_some() && !out.landing.landed());
    cache.fill_waited = FillWaited {
        by: asker.map(|a| (a.queue, a.seqno)),
        users,
        out,
    };
}

/// Makes `cb` wait for the latest command buffer of each queue that used `cache`; how many it
/// waits for. A copy on the transfer queue also waits for the cache's copy out that circulates
/// its pieces, until it lands, as its later rounds go on a queue of their own ([`Rounds`]):
/// not counted.
fn wait_for_users<P: Platform>(
    cb: &P::CommandBuffer,
    ends: &HashMap<u64, (P::SharedEvent, u64)>,
    cache: &SurfaceCache<P>,
) -> RaiseResult<usize> {
    let mut waits = 0;
    for (queue, &value) in &cache.users {
        if let Some((event, _)) = ends.get(queue) {
            cb.encode_wait(Some(EventRef::Shared(event)), value)?;
            waits += 1;
        }
    }
    if let Some(out) = &cache.out
        && let Some(own) = &out.own
        && !out.landing.landed()
    {
        cb.encode_wait(Some(EventRef::Shared(own)), out.value)?;
    }
    Ok(waits)
}

/// Has `cb`, the command buffer of a deferred copy being made ([`SurfaceCaches::carry_out`]),
/// wait on the GPU for the copy before it, which signals its number on the cache's event, where
/// `signal` is the copy's event and number.
fn wait_before<P: Platform>(
    cb: &P::CommandBuffer,
    signal: Option<&(P::SharedEvent, u64)>,
) -> RaiseResult<()> {
    if let Some((event, number)) = signal
        && *number > 1
    {
        cb.encode_wait(Some(EventRef::Shared(event)), number - 1)?;
    }
    Ok(())
}

/// Has `cb`, as [`wait_before`], signal the copy's number on the cache's event as it ends: the
/// command buffers that follow the copy go on then.
fn signal_after<P: Platform>(
    cb: &P::CommandBuffer,
    signal: Option<&(P::SharedEvent, u64)>,
) -> RaiseResult<()> {
    if let Some((event, number)) = signal {
        cb.encode_signal(Some(EventRef::Shared(event)), *number)?;
    }
    Ok(())
}

/// Which way a copy goes: from the pages into the cache, or back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    In,
    Out,
}

/// What a new cache knows of its surface's layout ([`Caches::make`], [`Caches::make_deferred`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum CacheLayout {
    /// Nothing: the cache's first byte where the platform puts it, and its copies into the pages
    /// the surface's bytes whole, as of a block named cached with no layout.
    #[default]
    Unknown,
    /// The planes a cached or deferred block's own `SURFACE_PAGES` carries on a device that asks
    /// nothing (its GPU keeps its own memory): the cache places its first plane's byte, and its
    /// copies into the pages take the surface's texels alone, as [`Self::Asked`]'s do.
    Carried(Vec<PagesPlane>),
    /// The planes the kext's ask gave (on a GPU that shares the CPU's memory): the cache places
    /// its first plane's first byte where that is past the surface's first ([`aligned_byte`]),
    /// where the platform's textures over its memory may start in place, and its copies into the
    /// pages take the surface's texels alone ([`SurfaceCache::texels`]).
    Asked(Vec<PagesPlane>),
}

impl CacheLayout {
    /// The surface's planes, where a layout gave them.
    fn into_planes(self) -> Option<Vec<PagesPlane>> {
        match self {
            CacheLayout::Unknown => None,
            CacheLayout::Carried(planes) | CacheLayout::Asked(planes) => Some(planes),
        }
    }
}

/// The bytes of a surface laid out as `planes` that its texels are: each plane's rows'
/// `row_bytes` from each row's start, in the surface's order, merged where one ends where the
/// next starts, so a plane whose rows follow on with no bytes between them is one span. The
/// planes lie in the surface's bytes (`surface_pages::layout_planes`).
pub(crate) fn texel_spans(planes: &[PagesPlane]) -> Vec<Range<u64>> {
    let mut rows: Vec<Range<u64>> = Vec::new();
    for p in planes {
        for row in 0..p.rows {
            let start = p.offset.saturating_add(row.saturating_mul(p.bytes_per_row));
            rows.push(start..start.saturating_add(p.row_bytes));
        }
    }
    rows.sort_by_key(|r| r.start);
    let mut spans: Vec<Range<u64>> = Vec::new();
    for r in rows.into_iter().filter(|r| !r.is_empty()) {
        match spans.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => spans.push(r),
        }
    }
    spans
}

/// The byte of a cache of a surface laid out as `planes` that the platform places where its
/// textures over the cache's memory may start in place: its first plane's first byte, where that
/// is past the surface's first (CoreVideo lays a frame's planes 32 bytes into their surface), for
/// a texture over the plane, and over each plane that follows it a multiple of the platform's
/// boundary on, to lie in the cache's memory rather than in a copy of its own; `None` where the
/// plane starts at the surface's first byte, which lies on the boundary in any buffer, or the
/// surface has no plane. The platform decides the boundary: on the Vulkan platform the runtime's
/// (`BufferDescriptor::with_aligned_byte`), a multiple of 256 bytes, the largest linear image's
/// alignment measured (RADV's 256 on an RX 550; 128 on an RTX 5080 Laptop GPU, whose 4K NV12
/// plane textures over its caches 32 bytes in were the runtime's shadows).
pub(crate) fn aligned_byte(planes: &[PagesPlane]) -> Option<u64> {
    let first = planes.first()?.offset;
    (first != 0).then_some(first)
}

/// Where a plane of a cache laid out at the GPU's pitch ([`Repitched`]) lies in the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CachePlane {
    /// The plane as the surface lays it out.
    pub(crate) surface: PagesPlane,
    /// Its first byte in the cache.
    pub(crate) offset: u64,
    /// Bytes from one of its rows to the next in the cache.
    pub(crate) bytes_per_row: u64,
    /// The rows the cache holds for it, before the next plane's: the rows the surface holds for
    /// it ([`held_rows`]), its own and those below them.
    pub(crate) rows: u64,
    /// The rows its copies move from its first, at most [`Self::rows`]: its own, and the coded
    /// rows below them a decode into the cache may write ([`Repitched::decoded`]).
    pub(crate) moved: u64,
}

/// The rows the surface of `length` bytes laid out as `planes` holds for `plane`, one of them,
/// from its first: its own, and those below whose bytes lie before the next plane's first byte
/// or the surface's end, where a decoder writes a picture's coded rows past its crop's
/// (CoreVideo's extended pixels: a 1080p `420v` surface's 1088 luma rows and 544 chroma rows).
fn held_rows(planes: &[PagesPlane], plane: &PagesPlane, length: u64) -> u64 {
    let next = (planes.iter())
        .map(|p| p.offset)
        .filter(|&offset| offset > plane.offset)
        .fold(length, u64::min);
    let past_first = next
        .checked_sub(plane.offset)
        .and_then(|bytes| bytes.checked_sub(plane.row_bytes));
    match (past_first, plane.bytes_per_row) {
        (Some(bytes), pitch) if pitch != 0 => (bytes / pitch + 1).max(plane.rows),
        _ => plane.rows,
    }
}

/// Where a texture over a cache laid out at the GPU's pitch lies in it ([`Repitched::place`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    /// Its first byte in the cache.
    pub(crate) offset: u64,
    /// Bytes from one of its rows to the next there.
    pub(crate) bytes_per_row: u64,
    /// The bytes of its plane's texels in its first row from its first byte on, and its plane's
    /// rows from its first on: what its texels may take and lie in the plane.
    pub(crate) room: (u64, u64),
}

/// What a plane of a laid-out cache starts on, from the cache's first byte: a multiple of every
/// linear image's alignment measured (256 bytes on RADV, the largest; `aligned_byte`), so a
/// texture over the plane's first byte lies on the device's boundary as one over the first
/// plane's does, a buffer's first byte lying on it.
const PLANE_START: u64 = 4096;

/// A cache that lays its surface's planes out at the GPU's own pitch rather than the surface's
/// ([`CacheMaker::make`]): each plane's rows the bytes apart the device's own linear images lay
/// them ([`GpuDevice::linear_rows_pitch`]), the first plane from the cache's first byte, each
/// next on the [`PLANE_START`] boundary after the last row of the one before. A texture over a
/// plane of the surface lies over the same row and byte of the same plane of the cache, at its
/// pitch ([`Self::place`]), so it is the device's image over the cache's memory rather than the
/// runtime's copy of its own, which the guest's rows (CoreAnimation's at multiples of 64 bytes,
/// RADV's at 256) would make it. The cache holds its planes' texels alone: its copies move each
/// row between its place in the pages and its place in the cache ([`Self::cut`]), the bytes
/// between rows and outside the planes staying the guest's CPU's in the pages, as no texture's
/// texel lies there. Each plane has the room there for the rows the surface holds below its own
/// ([`held_rows`]), so that a decode into the cache writes a picture's coded rows past its crop's
/// (`VideoPlane::rows_room`), as it does in the surface's own layout; its copies move those a
/// decode into the cache may write, from that decode on ([`Self::decoded`]), and no others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Repitched {
    /// The planes, in the surface's plane order.
    planes: Vec<CachePlane>,
    /// The cache's bytes: up to the boundary after its last plane's last row.
    length: u64,
}

impl Repitched {
    /// The layout of a cache of a surface of `length` bytes laid out as `planes`, where `pitch`
    /// answers each plane's rows' pitch from its row's bytes and its rows
    /// ([`GpuDevice::linear_rows_pitch`]), each plane with the room for the rows the surface
    /// holds for it ([`held_rows`]); `None` where each plane's rows already lie at it (the cache
    /// then keeps the pages' layout), where it answers none for a plane or one short of the
    /// plane's row, and where the planes overlap in the surface, as two planes' rows in one byte
    /// would be two bytes of the cache.
    pub(crate) fn of(
        planes: &[PagesPlane],
        length: u64,
        pitch: impl Fn(u64, u64) -> Option<u64>,
    ) -> Option<Self> {
        let mut laid = Vec::with_capacity(planes.len());
        let (mut at, mut moved) = (0u64, false);
        for p in planes {
            if p.rows == 0 || p.row_bytes == 0 || p.row_bytes > p.bytes_per_row {
                return None;
            }
            let rows = pitch(p.row_bytes, p.rows).filter(|&rows| rows >= p.row_bytes)?;
            moved |= rows != p.bytes_per_row;
            let held = held_rows(planes, p, length);
            laid.push(CachePlane {
                surface: *p,
                offset: at,
                bytes_per_row: rows,
                rows: held,
                moved: p.rows,
            });
            at = at
                .checked_add(rows.checked_mul(held)?)?
                .checked_next_multiple_of(PLANE_START)?;
        }
        let mut spans: Vec<Range<u64>> = (planes.iter())
            .map(|p| Some(p.offset..p.end()?))
            .collect::<Option<_>>()?;
        spans.sort_by_key(|s| s.start);
        let apart = spans.windows(2).all(|w| w[0].end <= w[1].start);
        (moved && apart && !laid.is_empty()).then_some(Repitched {
            planes: laid,
            length: at,
        })
    }

    /// The cache's bytes.
    pub(crate) fn length(&self) -> u64 {
        self.length
    }

    /// The bytes of the surface's texels, which the cache holds, with the coded rows below them
    /// its copies move ([`CachePlane::moved`]).
    fn texel_bytes(&self) -> u64 {
        (self.planes.iter())
            .map(|c| c.moved * c.surface.row_bytes)
            .sum()
    }

    /// The copies of the plane whose rows start at the surface's byte `offset`, `bytes_per_row`
    /// apart, move its first `rows` rows from now on, where that is more than they moved, as far
    /// as the cache holds the plane's rows ([`CachePlane::rows`]): those a decode into the cache
    /// may write, its picture's coded rows past its crop's ([`SurfaceCache::decoded_rows`]).
    fn decoded(&mut self, offset: u64, bytes_per_row: u64, rows: u64) {
        let plane = (self.planes.iter_mut())
            .find(|c| c.surface.offset == offset && c.surface.bytes_per_row == bytes_per_row);
        if let Some(c) = plane {
            c.moved = c.moved.max(rows.min(c.rows));
        }
    }

    /// The planes, in the surface's plane order.
    #[cfg(test)]
    pub(crate) fn planes(&self) -> &[CachePlane] {
        &self.planes
    }

    /// Where a texture whose first byte is `offset` of the surface, its rows `bytes_per_row`
    /// apart, lies in the cache: at the same byte of the same row of the plane whose rows lie
    /// that far apart and whose texels hold `offset`, its rows at the plane's pitch in the
    /// cache; `None` where no plane's do.
    pub(crate) fn place(&self, offset: u64, bytes_per_row: u64) -> Option<Placed> {
        let (c, row, byte) = self.locate(offset, bytes_per_row)?;
        let p = &c.surface;
        Some(Placed {
            offset: c.offset + row * c.bytes_per_row + byte,
            bytes_per_row: c.bytes_per_row,
            room: (p.row_bytes - byte, p.rows - row),
        })
    }

    /// The plane whose texels hold the surface's byte `offset` in rows `bytes_per_row` apart, and
    /// the row and byte of it there; `None` where no plane's do.
    fn locate(&self, offset: u64, bytes_per_row: u64) -> Option<(&CachePlane, u64, u64)> {
        self.planes.iter().find_map(|c| {
            let p = &c.surface;
            let from = offset.checked_sub(p.offset)?;
            if bytes_per_row != p.bytes_per_row {
                return None;
            }
            let (row, byte) = (from / p.bytes_per_row, from % p.bytes_per_row);
            (row < p.rows && byte < p.row_bytes).then_some((c, row, byte))
        })
    }

    /// The rows the cache holds for the plane of a texture whose first byte is `offset` of the
    /// surface, its rows `bytes_per_row` apart, from the texture's first row on, past which the
    /// next plane's lie in the cache: the plane's own and the room below them
    /// ([`CachePlane::rows`]); `None` where no plane's texels hold that byte at that pitch
    /// ([`Self::place`]).
    pub(crate) fn rows_from(&self, offset: u64, bytes_per_row: u64) -> Option<u64> {
        let (c, row, _) = self.locate(offset, bytes_per_row)?;
        Some(c.rows - row)
    }

    /// Each row of the surface's planes its copies move ([`CachePlane::moved`]): its texels'
    /// bytes in the surface and its first byte in the cache, in the surface's order.
    fn rows(&self) -> Vec<(Range<u64>, u64)> {
        let mut rows: Vec<(Range<u64>, u64)> = (self.planes.iter())
            .flat_map(|c| {
                let p = c.surface;
                (0..c.moved).map(move |row| {
                    let start = p.offset + row * p.bytes_per_row;
                    (start..start + p.row_bytes, c.offset + row * c.bytes_per_row)
                })
            })
            .collect();
        rows.sort_by_key(|(s, _)| s.start);
        rows
    }

    /// `pieces`, each bytes of the surface and its first byte at the copy's other end (a host
    /// address of the pages, or a byte of a buffer that keeps the surface's layout), in the
    /// surface's order and apart, cut to the surface's rows: each part in a row, as its byte at
    /// the other end, its byte in the cache and its bytes, those that follow on at both ends
    /// merged. Bytes of no row are no part.
    pub(crate) fn cut(
        &self,
        pieces: impl IntoIterator<Item = (Range<u64>, u64)>,
    ) -> Vec<(u64, u64, u64)> {
        let rows = self.rows();
        let mut parts: Vec<(u64, u64, u64)> = Vec::new();
        let mut first = 0;
        for (bytes, other) in pieces {
            while rows
                .get(first)
                .is_some_and(|(row, _)| row.end <= bytes.start)
            {
                first += 1;
            }
            for (row, cache) in rows[first..]
                .iter()
                .take_while(|(row, _)| row.start < bytes.end)
            {
                let (from, to) = (bytes.start.max(row.start), bytes.end.min(row.end));
                if from >= to {
                    continue;
                }
                let part = (
                    other + (from - bytes.start),
                    cache + (from - row.start),
                    to - from,
                );
                match parts.last_mut() {
                    Some(last) if last.0 + last.2 == part.0 && last.1 + last.2 == part.1 => {
                        last.2 += part.2;
                    }
                    _ => parts.push(part),
                }
            }
        }
        parts
    }

    /// The parts of [`Self::cut`] of the surface's pages by their runs `runs`, host addresses in
    /// the surface's order: each a byte of the cache and the host addresses it moves.
    fn runs(&self, runs: &[Range<u64>]) -> Vec<(u64, Range<u64>)> {
        let mut at = 0u64;
        let pieces = runs.iter().map(|run| {
            let bytes = at..at + (run.end - run.start);
            at = bytes.end;
            (bytes, run.start)
        });
        (self.cut(pieces).into_iter())
            .map(|(host, cache, bytes)| (cache, host..host + bytes))
            .collect()
    }
}

/// The runs of `runs`, host addresses of a surface's bytes in its order, that its bytes `spans`
/// lie in, cut to them, each with its first byte of the surface: in one pass, `spans` ascending
/// and apart, as [`texel_spans`] makes them.
fn runs_at(runs: &[Range<u64>], spans: &[Range<u64>]) -> Vec<(u64, Range<u64>)> {
    let mut out = Vec::new();
    let (mut next, mut at) = (0, 0u64);
    for span in spans {
        while let Some(run) = runs.get(next) {
            let end = at.saturating_add(run.end.saturating_sub(run.start));
            let (from, to) = (span.start.max(at), span.end.min(end));
            if from < to {
                out.push((from, run.start + (from - at)..run.start + (to - at)));
            }
            if end > span.end {
                // The run goes on past the span, into the next one's bytes.
                break;
            }
            (next, at) = (next + 1, end);
        }
    }
    out
}

/// Encodes on `blit` the copy of `cache` out into its pages: of its texels alone where its
/// surface's layout is known ([`SurfaceCache::texels`]), else of all its bytes; into `view`
/// where given, else by the pages' runs where the cache has them, in one copy. False where the
/// platform refuses the copy by runs, with nothing encoded.
fn encode_out<P: Platform>(
    blit: &P::BlitEncoder,
    cache: &SurfaceCache<P>,
    view: Option<&P::Buffer>,
) -> RaiseResult<Option<Encoded>> {
    let whole = 0..cache.length;
    let spans = (cache.texels.as_deref()).unwrap_or(std::slice::from_ref(&whole));
    match (view, &cache.pages) {
        (Some(pages), _) => {
            let parts = cache.moves(spans.iter().map(|span| (span.clone(), span.start)));
            between::<P>(blit, (&cache.device, pages), &parts, Way::Out).map(Some)
        }
        (None, Some(CachePages::Runs { runs, .. })) => {
            let runs = match &cache.repitched {
                Some(laid) => laid.runs(runs),
                None => runs_at(runs, spans),
            };
            let by_runs = blit.copy_to_guest_ram(ON, &cache.device, &runs)?;
            Ok(by_runs.then_some(Encoded::RECORDED))
        }
        (None, _) => Ok(None),
    }
}

/// Encodes on `blit` a copy of each of `parts` between `cache` and `other`, a buffer that keeps
/// the surface's layout (its view, or a copy's staging): each its byte of `other`, its byte of
/// the cache and its bytes ([`SurfaceCache::moves`]), into the cache for [`Way::In`], out of it
/// for [`Way::Out`]. Refused where the platform refused one (the module doc, "Refused copies").
fn between<P: Platform>(
    blit: &P::BlitEncoder,
    (cache, other): (&P::Buffer, &P::Buffer),
    parts: &[(u64, u64, u64)],
    way: Way,
) -> RaiseResult<Encoded> {
    let mut whole = Encoded::RECORDED;
    for &(at, in_cache, size) in parts {
        let (source, source_offset, destination, destination_offset) = match way {
            Way::In => (other, at, cache, in_cache),
            Way::Out => (cache, in_cache, other, at),
        };
        let encoded = blit.encode(
            ON,
            BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(source),
                source_offset,
                destination_buffer: Some(destination),
                destination_offset,
                size,
            },
        )?;
        fold(&mut whole, encoded);
    }
    Ok(whole)
}

/// Encodes in `cb`, in a blit encoder of its own, a copy of `cache`'s texel rows between the
/// cache and its wide home ([`WideHome`]): into the cache for [`Way::In`], out of it into the home
/// for [`Way::Out`]. Each row moves between its place in the cache, at the GPU's pitch, and its
/// place in the surface's layout, which the home keeps ([`Repitched::cut`]), after the encoder
/// waits for `fence`, the writers' ([`SurfaceCaches::writes_fence`]). `None`, with nothing
/// encoded, where the cache has no home; refused where the platform made no encoder or refused
/// a command (the module doc, "Refused copies"), with no copy after a wait it refused.
fn encode_home<P: Platform>(
    cb: &P::CommandBuffer,
    cache: &SurfaceCache<P>,
    way: Way,
    fence: Option<&P::Fence>,
) -> RaiseResult<Option<Encoded>> {
    let Some(home) = &cache.wide else {
        return Ok(None);
    };
    let Some(blit) = cb.blit_encoder(ON)? else {
        return Ok(Some(Encoded::REFUSED));
    };
    let mut whole = Encoded::RECORDED;
    if let Some(fence) = fence {
        fold(
            &mut whole,
            blit.encode(ON, BlitCmd::WaitForFence { fence })?,
        );
    }
    if whole.recorded() {
        let parts = cache.moves([(0..cache.length, 0)]);
        fold(
            &mut whole,
            between::<P>(&blit, (&cache.device, &home.buffer), &parts, way)?,
        );
    }
    fold(&mut whole, blit.encode(ON, BlitCmd::EndEncoding)?);
    Ok(Some(whole))
}

/// The longest piece of a staged copy (the module doc, "Staged copies"): metal2vulkan-runtime's
/// unit, the length of each allocation its pool makes ([`MemoryClass::block_len`]), so a piece is
/// carved from the pool's free ranges, or is the start of one unit's allocation where none fits,
/// and never takes an allocation of a surface's length.
///
/// [`MemoryClass::block_len`]: metal2vulkan_runtime::MemoryClass::block_len
const PIECE: u64 = metal2vulkan_runtime::MemoryClass::Shared.block_len();

/// A staged copy's last piece's length is a multiple of this, up to a whole piece: the granule
/// metal2vulkan-runtime rounds a block's length up to (`Device::take_block`), so the rounding takes
/// no byte the pool would not hold anyway, and a spare piece serves more of the copies after.
const PIECE_GRANULE: u64 = 64 << 10;

/// A staged copy's bytes as it lays them in its pieces ([`pack`]): its ranges of the surface's
/// bytes back to back, a range that crosses a piece's end split at it.
#[derive(Debug, PartialEq, Eq)]
struct Packed {
    /// The pieces' lengths: each a whole piece but the last, which is the bytes it holds rounded
    /// up to [`PIECE_GRANULE`], no longer than a piece.
    lens: Vec<u64>,
    /// Each range, or each part of one split at a piece's end, in the ranges' order.
    places: Vec<Place>,
}

/// Where some of a staged copy's bytes lie in its pieces ([`Packed`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Place {
    /// The surface's bytes.
    bytes: Range<u64>,
    /// The piece they lie in.
    piece: usize,
    /// The offset of their first byte in it.
    at: u64,
    /// The index of the range of [`pack`]'s they are of.
    of: usize,
}

/// `ranges` of a surface's bytes, laid in pieces of at most `piece` bytes ([`Packed`]): the
/// first range's first byte at the first piece's, each range's after the one before it, and a
/// range that crosses a piece's end split there, its rest at the next piece's first byte. Empty
/// ranges take no place.
fn pack(ranges: impl IntoIterator<Item = Range<u64>>, piece: u64) -> Packed {
    let mut places = Vec::new();
    let (mut index, mut at) = (0usize, 0u64);
    for (of, range) in ranges.into_iter().enumerate() {
        let mut start = range.start;
        while start < range.end {
            if at == piece {
                (index, at) = (index + 1, 0);
            }
            let bytes = (range.end - start).min(piece - at);
            places.push(Place {
                bytes: start..start + bytes,
                piece: index,
                at,
                of,
            });
            (start, at) = (start + bytes, at + bytes);
        }
    }
    let lens = match places.last() {
        None => Vec::new(),
        Some(last) => (0..=last.piece)
            .map(|i| match i == last.piece {
                true => at.next_multiple_of(PIECE_GRANULE).min(piece),
                false => piece,
            })
            .collect(),
    };
    Packed { lens, places }
}

/// Of `spans`, ascending and apart, the parts that lie in each of `places`, in their order, as
/// [`pack`] made them: each with the place's piece and the offset there of its first byte, and
/// the index in `spans` of the span it is of.
fn placed(spans: &[Range<u64>], places: &[Place]) -> Vec<Place> {
    let mut out = Vec::new();
    let mut first = 0;
    for place in places {
        while spans.get(first).is_some_and(|s| s.end <= place.bytes.start) {
            first += 1;
        }
        for (of, span) in spans.iter().enumerate().skip(first) {
            if span.start >= place.bytes.end {
                break;
            }
            let (from, to) = (
                span.start.max(place.bytes.start),
                span.end.min(place.bytes.end),
            );
            if from < to {
                out.push(Place {
                    bytes: from..to,
                    piece: place.piece,
                    at: place.at + (from - place.bytes.start),
                    of,
                });
            }
        }
    }
    out
}

/// `places` each with the address in `pieces` of its first byte, for [`CopiedPages::copy`].
fn addresses<P: Platform>(places: &[Place], pieces: &[Piece<P>]) -> Vec<(Range<u64>, *mut u8)> {
    (places.iter())
        .map(|place| {
            let base = pieces[place.piece].contents().as_ptr::<u8>();
            (place.bytes.clone(), base.wrapping_add(place.at.to_usize()))
        })
        .collect()
}

/// What lands the staged copies of a synchronize into the pages ([`Caches::synchronize`]): the
/// CPU's copy of each one's pieces into its pages, and the pieces given back, once the guest's
/// command buffer that holds the copies has completed, on the caches' own threads, in the block's
/// turn with its other copies into the pages, before the buffer's completion is posted.
pub(crate) struct SyncLanding {
    worker: Arc<Worker>,
    block: u64,
    land: Job,
}

impl SyncLanding {
    /// `landings`, a command buffer's, as one, landed in the turn of the first one's block;
    /// `None` for none.
    pub(crate) fn join(landings: Vec<SyncLanding>) -> Option<SyncLanding> {
        let first = landings.first()?;
        let (worker, block) = (Arc::clone(&first.worker), first.block);
        let lands: Vec<Job> = landings.into_iter().map(|l| l.land).collect();
        Some(SyncLanding {
            worker,
            block,
            land: Box::new(move || lands.into_iter().for_each(|land| land())),
        })
    }

    /// Lands the copies, then runs `then`, on the caches' own threads: the command buffer has
    /// completed.
    pub(crate) fn then(self, then: Job) {
        let land = self.land;
        (self.worker).submit_waitless(
            self.block,
            Box::new(move || {
                land();
                then();
            }),
        );
    }
}

/// A copied cache's Shared pieces for one copy ([`CachePages::Copied`], [`pack`]), which live
/// until the copy's command buffer completes; for a copy out of the cache, with the pages its
/// bytes go into then and the surface's bytes it moves into them, each at its place in the
/// pieces: its texels alone where its layout is known ([`SurfaceCache::texels`]), as every copy
/// out of the cache does, else all its bytes, of those the copy moved.
struct Staging<P: Platform> {
    pieces: Vec<Piece<P>>,
    into: Option<(Arc<CopiedPages>, Vec<Place>)>,
    /// Where the caches' copies are staged, the clock that times the copy into the pages
    /// ([`DOWNLOADS`]).
    timed: Option<Now>,
    /// Where a copy out circulates its pieces, its rounds.
    rounds: Option<Rounds<P>>,
}

impl<P: Platform> Staging<P> {
    /// The copy's command buffer has completed: a copy out of the cache moves the bytes its GPU
    /// copy wrote into the pages, the spans alone; then the pieces are given back
    /// ([`Piece::give_back`]): the kept ones to the idle kept pieces, the scratch ones let go of.
    fn done(self) {
        if let Some((pages, spans)) = &self.into {
            let at = self.timed.as_ref().map(|now| now());
            let spans = addresses::<P>(spans, &self.pieces);
            // SAFETY: each span's bytes of its piece's Shared bytes, which hold them and which
            // the copy into them, now done, was the last GPU work to use; the pages are named,
            // so wired.
            unsafe { pages.copy(&spans, true) };
            if let (Some(now), Some(at)) = (&self.timed, at) {
                DOWNLOADS.took(now, at);
            }
        }
        give_back(self.pieces);
    }

    /// Round `round` of a copy out that circulates its pieces ([`Rounds`]) has completed on the
    /// GPU: the bytes it wrote into its piece move into the pages, the spans alone.
    fn drain(&self, round: usize) {
        if let Some((pages, spans)) = &self.into
            && let Some(piece) = self.pieces.get(round % ROUND_PIECES)
        {
            let at = self.timed.as_ref().map(|now| now());
            let base = piece.contents().as_ptr::<u8>();
            let spans: Vec<(Range<u64>, *mut u8)> = (spans.iter())
                .filter(|span| span.piece == round)
                .map(|span| (span.bytes.clone(), base.wrapping_add(span.at.to_usize())))
                .collect();
            // SAFETY: each span's bytes of its round's piece's Shared bytes, which hold them and
            // which the round's copy into them, now done, was the last GPU work to use: the
            // round that takes the piece next is committed only after this; the pages are named,
            // so wired.
            unsafe { pages.copy(&spans, true) };
            if let (Some(now), Some(at)) = (&self.timed, at) {
                DOWNLOADS.took(now, at);
            }
        }
    }
}

/// How many pieces a staged copy out longer than they hold circulates ([`Rounds`]): as many as
/// the caches keep ([`SPARE_BYTES`], two whole ones).
const ROUND_PIECES: usize = 2;

/// The value of a circulating copy's own event once its first [`ROUND_PIECES`] rounds are done
/// on the GPU, which each later round waits for ([`Rounds`]).
const ROUNDS_BEGUN: u64 = 1;

/// The value the host sets a circulating copy's own event to once its last round's bytes are in
/// the pages, which a later use of the cache waits for ([`OutCopy`]).
const ROUNDS_DRAINED: u64 = 2;

/// A staged copy out whose bytes take more pieces than [`ROUND_PIECES`] (the module doc, "Staged
/// copies"): it takes that many pieces and moves its bytes in rounds, round `k` the bytes
/// [`pack`] laid in its piece `k`, into piece `k % ROUND_PIECES`. Its first two rounds are
/// committed with the copy on the transfer queue, the second signalling `own` at
/// [`ROUNDS_BEGUN`] as it ends. Each later round goes on `queue`, the rounds' own
/// ([`Transfer::rounds`]), committed by the host once the round before it in its piece has
/// completed and its bytes are in the pages ([`Circulation`]), and waits on the GPU for `own` at
/// [`ROUNDS_BEGUN`], so it reads the cache after what the first round waited for. The GPU copies
/// one round while the CPU moves the one before it, the transfer queue's other copies go on
/// between the rounds, and the copy makes no piece past the ones it circulates. Once the last
/// round's bytes are in the pages the host sets `own` to [`ROUNDS_DRAINED`], which a later use
/// of the cache waits for ([`OutCopy`]).
struct Rounds<P: Platform> {
    /// The second round's command buffer, its encoder ended, until the caller takes it to commit
    /// after the first's ([`SurfaceCaches::write_back`]).
    second: Option<P::CommandBuffer>,
    /// Each later round's parts, from the third on, as [`between`] copies them.
    later: Vec<Vec<(u64, u64, u64)>>,
    queue: P::CommandQueue,
    own: P::SharedEvent,
    /// The cache's buffer, which the later rounds copy out of.
    cache: P::Buffer,
    /// The deferred copy's event and number the last round signals ([`signal_after`]).
    signal: Option<(P::SharedEvent, u64)>,
    /// How many rounds the copy makes: fewer than its pieces' where the platform made a later
    /// round not ([`Circulation::round_done`]).
    count: usize,
}

/// The lengths of the pieces a copy circulates for pieces of `lens` ([`Rounds`]): each the
/// longest of the lengths whose rounds it takes.
fn circulated(lens: &[u64]) -> Vec<u64> {
    (0..ROUND_PIECES.min(lens.len()))
        .map(|piece| {
            (lens.iter().skip(piece).step_by(ROUND_PIECES))
                .copied()
                .max()
                .unwrap_or(0)
        })
        .collect()
}

/// A circulating copy as it begins ([`rounds`]): its own event, the rounds' queue, and the
/// second round's command buffer with its blit encoder open.
type Begun<P> = (
    <P as Platform>::SharedEvent,
    <P as Platform>::CommandQueue,
    <P as Platform>::CommandBuffer,
    <P as Platform>::BlitEncoder,
);

/// The own event of a copy that circulates its pieces ([`Rounds`]), made on `device`, the
/// rounds' queue of `queues`, and its second round's command buffer, made on the transfer queue
/// of `queues`, with its blit encoder open; `None` where the platform makes any of them not.
fn rounds<P: Platform>(
    device: &P::Device,
    (transfer, queue): (&P::CommandQueue, &P::CommandQueue),
) -> RaiseResult<Option<Begun<P>>> {
    let Some(own) = device.new_shared_event() else {
        return Ok(None);
    };
    let Some(cb) = transfer.command_buffer(ON)? else {
        return Ok(None);
    };
    let Some(blit) = cb.blit_encoder(ON)? else {
        return Ok(None);
    };
    Ok(Some((own, queue.clone_ref(), cb, blit)))
}

/// Ends the encoder of a circulating copy begun and not used ([`rounds`]); its command buffer
/// goes uncommitted.
fn end_rounds<P: Platform>(begun: Option<Begun<P>>) -> RaiseResult<()> {
    if let Some((_, _, _, encoder)) = begun {
        encoder.encode(ON, BlitCmd::EndEncoding)?.go_on();
    }
    Ok(())
}

/// Lands a copy out ([`Circulation`]), given its last command buffer's GPU times, the CPU's time
/// of its last move into the pages, and whether it made every round (the module doc, "Refused
/// copies").
type CopyEnd = Box<dyn FnOnce(Option<(u64, u64)>, std::time::Duration, bool) + Send>;

/// A copy out that circulates its pieces ([`Rounds`]), as its rounds' completed handlers share
/// it.
struct Circulation<P: Platform> {
    block: u64,
    /// The copy's pieces, its pages and its rounds, until its last round lands.
    staged: Mutex<Option<Staging<P>>>,
    end: Mutex<Option<CopyEnd>>,
    /// The clock that times the last round's move into the pages, where the copy is traced.
    now: Option<Now>,
    gpu: Arc<CopyGpu>,
    lands_out: Arc<Worker>,
}

/// The completed handler of round `round` of `circulation`'s copy: its GPU time counted, its
/// bytes moved into the pages on the caches' own threads, the block's turn
/// ([`Circulation::round_done`]).
fn round_ended<P: Platform>(
    circulation: Arc<Circulation<P>>,
    round: usize,
) -> reims_vgpu_vulkan::core::platform::command::CompletedHandler {
    Box::new(move |info: CompletedInfo| {
        let gpu_times = info.gpu_times_ns;
        CopyGpu::add(&circulation.gpu.out, gpu_times);
        let (lands_out, block) = (Arc::clone(&circulation.lands_out), circulation.block);
        let job = move || circulation.round_done(round, gpu_times);
        lands_out.submit_waitless(block, Box::new(job));
    })
}

impl<P: Platform> Circulation<P> {
    /// Round `round` has completed on the GPU, with `gpu_times`: its bytes move into the pages
    /// ([`Staging::drain`]), then the round after it in its piece, where there is one, is
    /// committed. After the last round the host sets the copy's own event to
    /// [`ROUNDS_DRAINED`], gives the pieces back and lands the copy. Where the platform makes a
    /// round not, or refuses a command of it, counted and logged ([`COPY_REFUSED`]), the copy
    /// ends with the round before it, short (the module doc, "Refused copies"), and the
    /// deferred copy's number that round would have signalled is set on the CPU.
    fn round_done(self: &Arc<Self>, round: usize, gpu_times: Option<(u64, u64)>) {
        let at = self.now.as_ref().map(|now| now());
        let mut staged = self.staged.lock();
        let Some(staging) = staged.as_mut() else {
            return;
        };
        staging.drain(round);
        let Some(rounds) = staging.rounds.as_ref() else {
            return;
        };
        let next = round + ROUND_PIECES;
        let mut cut = false;
        if next < rounds.count {
            let made = refusing(|| self.commit_round(&staging.pieces, rounds, next));
            if !matches!(made, Ok(true)) {
                copy_refused(format_args!(
                    "the IOSurface block at {:#x}: round {next} of its staged copy out \
                     ({made:?}), the copy ending with the rounds before it",
                    self.block
                ));
                cut = true;
            }
        }
        if let Some(rounds) = staging.rounds.as_mut()
            && cut
        {
            rounds.count = next;
        }
        if staging
            .rounds
            .as_ref()
            .is_some_and(|rounds| round + 1 < rounds.count)
        {
            return;
        }
        let Some(staging) = staged.take() else {
            return;
        };
        drop(staged);
        let all = (staging.rounds.as_ref())
            .is_none_or(|rounds| rounds.count == rounds.later.len() + ROUND_PIECES);
        if let Some(rounds) = &staging.rounds {
            let mut sets = vec![(&rounds.own, ROUNDS_DRAINED)];
            if rounds.count < rounds.later.len() + ROUND_PIECES
                && let Some((event, number)) = &rounds.signal
            {
                sets.push((event, *number));
            }
            for (event, value) in sets {
                if let Err(raise) = event.set_signaled_value(value) {
                    log::warn!(
                        target: "reims_vgpu::graphics", kind:% = raise;
                        "the IOSurface block at {:#x}: the platform raised at the set of its \
                         staged copy out's event to {value} ({raise:?})",
                        self.block
                    );
                }
            }
        }
        give_back(staging.pieces);
        let took = (self.now.as_ref().zip(at)).map_or(std::time::Duration::ZERO, |(now, at)| {
            now().saturating_duration_since(at)
        });
        if let Some(end) = self.end.lock().take() {
            end(gpu_times, took, all);
        }
    }

    /// Commits round `round` on the rounds' queue: a copy of its parts out of the cache into its
    /// piece of `pieces`, after the copy's first rounds, its completion handled as each round's
    /// ([`round_ended`]); the last round signals the deferred copy's number. False where the
    /// platform made its command buffer or its encoder not, or refused a command of it, which
    /// is then not committed.
    fn commit_round(
        self: &Arc<Self>,
        pieces: &[Piece<P>],
        rounds: &Rounds<P>,
        round: usize,
    ) -> RaiseResult<bool> {
        let (Some(parts), Some(piece)) = (
            rounds.later.get(round - ROUND_PIECES),
            pieces.get(round % ROUND_PIECES),
        ) else {
            return Ok(false);
        };
        let Some(cb) = rounds.queue.command_buffer(ON)? else {
            return Ok(false);
        };
        cb.encode_wait(Some(EventRef::Shared(&rounds.own)), ROUNDS_BEGUN)?;
        let Some(blit) = cb.blit_encoder(ON)? else {
            return Ok(false);
        };
        let copied = between::<P>(&blit, (&rounds.cache, &**piece), parts, Way::Out)?;
        let ended = blit.encode(ON, BlitCmd::EndEncoding)?;
        if !copied.recorded() || !ended.recorded() {
            return Ok(false);
        }
        if round + 1 == rounds.count {
            signal_after::<P>(&cb, rounds.signal.as_ref())?;
        }
        cb.add_completed_handler(ON, round_ended(Arc::clone(self), round))?;
        cb.commit(ON)?;
        Ok(true)
    }
}

/// The bytes of the staged copies' kept pieces ([`Spares`]): two whole pieces, what the steady
/// state's repeated copies take, where a copy longer than they hold makes the rest.
const SPARE_BYTES: u64 = 2 * PIECE;

/// The staged copies' kept pieces (the module doc, "Staged copies"): `cap` bytes of whole pieces,
/// `piece` bytes each, which circulate. A copy takes an idle one for each piece it needs, of any
/// length up to `piece`, and gives it back to the idle ones once its command buffer has completed
/// and its CPU copy is done ([`Piece::give_back`]), so a copy in flight never shares one. The
/// first copies that find none idle while fewer than the cap's are kept make them, whole, each on
/// its own thread; nothing makes one after, and none is let go of while the spares last. A copy
/// that finds none idle once all are kept makes a scratch piece of the length it needs on its own
/// thread, let go of once its copy is done, counted ([`spare_let_go`]).
struct Spares<P: Platform> {
    kept: Arc<Mutex<Kept<P>>>,
    /// How many whole pieces are kept at most: the cap's bytes of them.
    most: usize,
    /// The longest piece a copy lays its bytes in ([`PIECE`]; shorter in the tests).
    piece: u64,
}

/// The kept pieces no copy holds, and how many are kept in all: idle, held by a copy, or being
/// made.
struct Kept<P: Platform> {
    idle: Vec<P::Buffer>,
    all: usize,
}

/// A staged copy's piece ([`Spares`]): a kept one, which goes back to the idle kept pieces once
/// given back, or a scratch one, the copy's own, let go of then, counted ([`spare_let_go`]). One
/// dropped without being given back (a copy that ended before its command buffer was committed)
/// is let go of: a kept one so leaves the kept pieces, counted ([`SPARES_DROPPED`]), and the next
/// copy that finds none idle makes a whole one in its place.
struct Piece<P: Platform> {
    /// `None` only as it goes.
    buffer: Option<P::Buffer>,
    /// The kept pieces it goes back to: `None` for a scratch piece.
    home: Option<Weak<Mutex<Kept<P>>>>,
}

impl<P: Platform> Deref for Piece<P> {
    type Target = P::Buffer;

    fn deref(&self) -> &P::Buffer {
        match &self.buffer {
            Some(buffer) => buffer,
            None => unreachable!("a piece's buffer is taken only as it goes"),
        }
    }
}

impl<P: Platform> Piece<P> {
    /// The piece's copy is done, or did not use it: a kept piece goes back to the idle kept
    /// pieces; a scratch one is let go of, counted ([`spare_let_go`]), returned for the caller to
    /// drop where it holds no lock.
    fn give_back(mut self) -> Option<P::Buffer> {
        let buffer = self.buffer.take()?;
        let Some(home) = self.home.take() else {
            spare_let_go(buffer.length());
            return Some(buffer);
        };
        // Its spares gone (a test's pieces set again): let go of with them.
        let Some(kept) = home.upgrade() else {
            return Some(buffer);
        };
        let held = {
            let mut kept = kept.lock();
            kept.idle.push(buffer);
            kept.idle.iter().map(|b| b.length()).sum::<u64>()
        };
        spares_held(held);
        None
    }
}

impl<P: Platform> Drop for Piece<P> {
    /// A piece not given back is let go of: a kept one leaves the kept pieces, counted
    /// ([`SPARES_DROPPED`]), a scratch one is let go of, counted ([`spare_let_go`]).
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        match &self.home {
            None => spare_let_go(buffer.length()),
            Some(home) => {
                if let Some(kept) = home.upgrade() {
                    let mut kept = kept.lock();
                    kept.all = kept.all.saturating_sub(1);
                    drop(kept);
                    spare_dropped(buffer.length());
                }
            }
        }
    }
}

impl<P: Platform> Spares<P> {
    fn new(cap: u64, piece: u64) -> Self {
        Spares {
            kept: Arc::new(Mutex::new(Kept {
                idle: Vec::new(),
                all: 0,
            })),
            most: (cap / piece).to_usize(),
            piece,
        }
    }

    /// An idle kept piece for a piece of `length` bytes, taken; `None` where none is idle.
    fn take(&self, length: u64) -> Option<Piece<P>> {
        if length > self.piece {
            return None;
        }
        let buffer = self.kept.lock().idle.pop()?;
        Some(Piece {
            buffer: Some(buffer),
            home: Some(Arc::downgrade(&self.kept)),
        })
    }

    /// A piece for a piece of `length` bytes made on `device`, the host's own, unzeroed: a whole
    /// kept one where fewer than the most are kept, counted where the copies are `timed`
    /// ([`spare_made`]); else a scratch one of `length` bytes. `None` where the platform made
    /// none.
    fn make(
        &self,
        device: &P::Device,
        length: u64,
        timed: Option<&Now>,
    ) -> RaiseResult<Option<Piece<P>>> {
        let keeps = {
            let mut kept = self.kept.lock();
            let keeps = kept.all < self.most;
            kept.all += usize::from(keeps);
            keeps
        };
        if !keeps {
            let made = device.new_scratch_buffer_of_length(ON, length, STORAGE_SHARED)?;
            return Ok(made.map(|buffer| Piece {
                buffer: Some(buffer),
                home: None,
            }));
        }
        let at = timed.map(|now| now());
        match device.new_scratch_buffer_of_length(ON, self.piece, STORAGE_SHARED) {
            Ok(Some(buffer)) => {
                if let (Some(now), Some(at)) = (timed, at) {
                    spare_made(now().saturating_duration_since(at), self.piece);
                }
                Ok(Some(Piece {
                    buffer: Some(buffer),
                    home: Some(Arc::downgrade(&self.kept)),
                }))
            }
            made => {
                let mut kept = self.kept.lock();
                kept.all = kept.all.saturating_sub(1);
                made.map(|_| None)
            }
        }
    }

    /// A piece of each of `lens`' lengths, for a copy of a cache, its `first` staged copy where
    /// so: an idle kept piece, else one made on `device` ([`Self::make`]). Counted where the
    /// copies are `timed` ([`piece_taken`], [`piece_made`]): each taken, with the nanoseconds its
    /// take or make took, those kept, and those made with the nanoseconds each make took, apart
    /// for a cache's first staged copy and those after it. `None` where one is not made, the
    /// pieces taken given back.
    fn pieces(
        &self,
        device: &P::Device,
        lens: &[u64],
        first: bool,
        timed: Option<&Now>,
    ) -> RaiseResult<Option<Vec<Piece<P>>>> {
        self.pieces_from(device, &mut Vec::new(), lens, (first, false), timed)
    }

    /// [`Self::pieces`] for a copy made under the caches' lock (`locked`), each piece the shortest
    /// of `reserve`, those reserved for the copy's block ([`SurfaceCaches::reserved`]), that holds
    /// it before an idle kept one: a piece taken from `reserve` was counted as it was reserved. A
    /// make under the caches' lock is counted ([`PIECE_MAKES_LOCKED`]). `None` where one is not
    /// made, the pieces taken given back.
    fn pieces_from(
        &self,
        device: &P::Device,
        reserve: &mut Vec<Piece<P>>,
        lens: &[u64],
        (first, locked): (bool, bool),
        timed: Option<&Now>,
    ) -> RaiseResult<Option<Vec<Piece<P>>>> {
        let mut pieces: Vec<Piece<P>> = Vec::with_capacity(lens.len());
        for &length in lens {
            let reserved = (reserve.iter().enumerate())
                .filter(|(_, b)| b.length() >= length)
                .min_by_key(|(_, b)| b.length())
                .map(|(at, _)| at);
            if let Some(at) = reserved {
                pieces.push(reserve.swap_remove(at));
                continue;
            }
            let at = timed.map(|now| now());
            let kept = self.take(length);
            let from_kept = kept.is_some();
            let piece = match kept {
                Some(piece) => Some(piece),
                None => {
                    let made = match self.make(device, length, timed) {
                        Ok(made) => made,
                        Err(raise) => {
                            give_back(pieces);
                            return Err(raise);
                        }
                    };
                    if let (Some(now), Some(at), Some(made)) = (timed, at, &made) {
                        piece_made(first, now().saturating_duration_since(at), made.length());
                        if locked {
                            reims_vgpu_vulkan::answer::count_kind(PIECE_MAKES_LOCKED);
                        }
                    }
                    made
                }
            };
            let Some(piece) = piece else {
                give_back(pieces);
                return Ok(None);
            };
            if let (Some(now), Some(at)) = (timed, at) {
                piece_taken(from_kept, now().saturating_duration_since(at));
            }
            pieces.push(piece);
        }
        Ok(Some(pieces))
    }

    /// The lengths of the idle kept pieces, and how many are kept in all (tests only).
    #[cfg(test)]
    fn held(&self) -> (Vec<u64>, usize) {
        let kept = self.kept.lock();
        let mut lengths: Vec<u64> = kept.idle.iter().map(|b| b.length()).collect();
        lengths.sort_unstable();
        (lengths, kept.all)
    }
}

/// Gives each of `pieces`, which no command buffer uses, back ([`Piece::give_back`]), on this
/// thread.
fn give_back<P: Platform>(pieces: Vec<Piece<P>>) {
    for piece in pieces {
        drop(piece.give_back());
    }
}

/// The counts of one way of the staged copies (the module doc, "Staged copies"), by the kind of
/// their pages' buffers had they been imported (`cache-view`): how many, their KiB, and the
/// nanoseconds the host's CPU spent on them.
struct StagedCodes {
    copies: &'static str,
    kib: &'static str,
    cpu_ns: &'static str,
}

/// The staged fills: the host's CPU reads the pages into a Shared buffer the GPU copies into the
/// cache.
const FILLS: StagedCodes = StagedCodes {
    copies: "rt-fills-cache-view",
    kib: "rt-fills-cache-view-kib",
    cpu_ns: "rt-fills-cache-view-cpu-ns",
};

/// The staged downloads: the GPU copies the cache into a Shared buffer the host's CPU then
/// writes into the pages.
const DOWNLOADS: StagedCodes = StagedCodes {
    copies: "rt-downloads-cache-view",
    kib: "rt-downloads-cache-view-kib",
    cpu_ns: "rt-downloads-cache-view-cpu-ns",
};

/// The surfaces the guest presented while the caches' copies were staged, which the staged
/// copies' per-frame share falls out of ([`Caches::count_present`]).
const PRESENTS: &str = "rt-presents";

/// The KiB of texels the staged downloads left as the pages hold them, as no copy of the host's
/// into the cache wrote them since its last copy out or fill (the module doc, "Written
/// ranges").
const UNWRITTEN_KIB: &str = "rt-downloads-cache-view-unwritten-kib";

/// The staged downloads that moved nothing: no copy of the host's wrote the cache since.
const UNWRITTEN_NONE: &str = "rt-downloads-cache-view-unwritten";

/// The staged copies' pieces taken ([`Spares::pieces`]), and of them those a kept piece served.
const PIECES_TAKEN: &str = "rt-staging-pieces";
const PIECES_SPARED: &str = "rt-staging-pieces-spared";

/// The nanoseconds the staged copies took to get their pieces ([`PIECES_TAKEN`]), each a kept
/// piece's take or a make ([`Spares::pieces`], [`SurfaceCaches::reserve_spares`]), and the
/// longest of them.
const PIECE_GETS: (&str, &str) = ("rt-staging-piece-get-ns", "rt-staging-piece-get-max-ns");

/// The longest get of [`PIECE_GETS`] so far, which its code's count rises to.
static PIECE_GET_MAX_NS: AtomicU64 = AtomicU64::new(0);

/// The staged copies' pieces made on the copy's thread ([`Spares::pieces`]), for a cache's
/// first staged copy and for the copies after it: how many, the nanoseconds their makes took,
/// and the longest of them; and their KiB ([`PIECE_MAKES_KIB`]).
const PIECE_MAKES: [(&str, &str, &str); 2] = [
    (
        "rt-staging-piece-makes-first",
        "rt-staging-piece-makes-first-ns",
        "rt-staging-piece-makes-first-max-ns",
    ),
    (
        "rt-staging-piece-makes-repeat",
        "rt-staging-piece-makes-repeat-ns",
        "rt-staging-piece-makes-repeat-max-ns",
    ),
];

/// The KiB of [`PIECE_MAKES`]' pieces, of each.
const PIECE_MAKES_KIB: [&str; 2] = [
    "rt-staging-piece-makes-first-kib",
    "rt-staging-piece-makes-repeat-kib",
];

/// The longest make of [`PIECE_MAKES`] so far, of each, which its code's count rises to.
static PIECE_MAKE_MAX_NS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The kept pieces the first copies that found none idle made, whole ([`Spares::make`]): how
/// many, the nanoseconds their makes took, and the longest of them; and their KiB
/// ([`SPARES_MADE_KIB`]).
const SPARES_MADE: (&str, &str, &str) = (
    "rt-staging-spares-made",
    "rt-staging-spares-made-ns",
    "rt-staging-spares-made-max-ns",
);
const SPARES_MADE_KIB: &str = "rt-staging-spares-made-kib";

/// The longest make of [`SPARES_MADE`] so far, which its code's count rises to.
static SPARES_MADE_MAX_NS: AtomicU64 = AtomicU64::new(0);

/// The scratch pieces let go of ([`Piece`]), each made by a copy that found no kept piece idle,
/// once its copy was done: how many, and their KiB.
const SPARES_LET_GO: (&str, &str) = ("rt-staging-spares-let-go", "rt-staging-spares-let-go-kib");

/// The kept pieces let go of as dropped without being given back ([`Piece`]), each leaving the
/// kept pieces: how many, and their KiB.
const SPARES_DROPPED: (&str, &str) = ("rt-staging-spares-dropped", "rt-staging-spares-dropped-kib");

/// The most KiB of idle kept pieces at once ([`SPARES_HELD_MOST`]), which its count rises to.
const SPARES_HELD_KIB: &str = "rt-staging-spares-held-most-kib";

/// The most bytes of idle kept pieces at once, of every device's.
static SPARES_HELD_MOST: AtomicU64 = AtomicU64::new(0);

/// One kept piece of `length` bytes made, in `took` ([`SPARES_MADE`]).
fn spare_made(took: std::time::Duration, length: u64) {
    let (made, ns, longest) = SPARES_MADE;
    let took = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
    reims_vgpu_vulkan::answer::count_kind(made);
    reims_vgpu_vulkan::answer::count_kind_by(ns, took);
    reims_vgpu_vulkan::answer::count_kind_by(SPARES_MADE_KIB, length.div_ceil(1024));
    let was = SPARES_MADE_MAX_NS.fetch_max(took, Ordering::Relaxed);
    reims_vgpu_vulkan::answer::count_kind_by(longest, took.saturating_sub(was));
}

/// One scratch piece of `length` bytes let go of ([`SPARES_LET_GO`]).
fn spare_let_go(length: u64) {
    reims_vgpu_vulkan::answer::count_kind(SPARES_LET_GO.0);
    reims_vgpu_vulkan::answer::count_kind_by(SPARES_LET_GO.1, length.div_ceil(1024));
}

/// One kept piece of `length` bytes dropped without being given back ([`SPARES_DROPPED`]).
fn spare_dropped(length: u64) {
    reims_vgpu_vulkan::answer::count_kind(SPARES_DROPPED.0);
    reims_vgpu_vulkan::answer::count_kind_by(SPARES_DROPPED.1, length.div_ceil(1024));
}

/// The idle kept pieces hold `held` bytes now ([`SPARES_HELD_KIB`]).
fn spares_held(held: u64) {
    let was = SPARES_HELD_MOST.fetch_max(held, Ordering::Relaxed);
    if held > was {
        let rise = held.div_ceil(1024) - was.div_ceil(1024);
        reims_vgpu_vulkan::answer::count_kind_by(SPARES_HELD_KIB, rise);
    }
}

/// Of the pieces made for staged copies ([`PIECE_MAKES`]), those made with the caches' lock held:
/// a copy found neither a piece reserved for its block nor an idle kept one (the module doc,
/// "Staged copies").
const PIECE_MAKES_LOCKED: &str = "rt-staging-piece-makes-locked";

/// One piece taken for a staged copy, a kept one where `spared` ([`PIECES_TAKEN`]), its take or
/// make in `took` ([`PIECE_GETS`]).
fn piece_taken(spared: bool, took: std::time::Duration) {
    reims_vgpu_vulkan::answer::count_kind(PIECES_TAKEN);
    if spared {
        reims_vgpu_vulkan::answer::count_kind(PIECES_SPARED);
    }
    let (ns, longest) = PIECE_GETS;
    let took = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
    reims_vgpu_vulkan::answer::count_kind_by(ns, took);
    let was = PIECE_GET_MAX_NS.fetch_max(took, Ordering::Relaxed);
    reims_vgpu_vulkan::answer::count_kind_by(longest, took.saturating_sub(was));
}

/// One piece of `length` bytes made for a staged copy, a cache's `first`, in `took`
/// ([`PIECE_MAKES`]).
fn piece_made(first: bool, took: std::time::Duration, length: u64) {
    let kind = usize::from(!first);
    let (made, ns, longest) = PIECE_MAKES[kind];
    let took = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
    reims_vgpu_vulkan::answer::count_kind(made);
    reims_vgpu_vulkan::answer::count_kind_by(ns, took);
    reims_vgpu_vulkan::answer::count_kind_by(PIECE_MAKES_KIB[kind], length.div_ceil(1024));
    let was = PIECE_MAKE_MAX_NS[kind].fetch_max(took, Ordering::Relaxed);
    reims_vgpu_vulkan::answer::count_kind_by(longest, took.saturating_sub(was));
}

impl StagedCodes {
    /// One copy of `bytes` bytes.
    fn copied(&self, bytes: u64) {
        reims_vgpu_vulkan::answer::count_kind(self.copies);
        reims_vgpu_vulkan::answer::count_kind_by(self.kib, bytes.div_ceil(1024));
    }

    /// The host's CPU's part of one, from `at` to `now`.
    fn took(&self, now: &Now, at: MonoTime) {
        let took = now().saturating_duration_since(at).as_nanos();
        let took = u64::try_from(took).unwrap_or(u64::MAX);
        reims_vgpu_vulkan::answer::count_kind_by(self.cpu_ns, took);
    }
}

/// Encodes on `cb` a copy of `cache`'s bytes `way`, between the cache and its pages, of the block
/// at `block`: by the pages' runs where the cache has them and the platform copies by them, else
/// through the view, which a refused copy by runs makes now (the module doc; counted in
/// `counts`); or, for copied pages, through Shared pieces of the copy's own ([`pack`]), which the
/// host's CPU fills from the pages now for a copy in, and which the caller keeps until the
/// command buffer completes, then empties into the pages for a copy out ([`Staging::done`]). A
/// deferred block's carried pages, its pages not named, are copied in the same way, each run to
/// its own bytes of the cache, the rest left as it is; nothing is copied out of such a cache.
/// Where no view or piece can be made, nothing is copied, as where no encoder is.
///
/// A fill given `straight` copies the pages into the shapes it picks instead, from the view or
/// the pieces, with nothing copied into the buffer ([`shapes::fill_from`], the module doc,
/// "Straight fills"): the buffer then lacks the pages ([`SurfaceCache::lacks`]), as a fill into
/// it ends that.
///
/// A staged copy out moves only the bytes the cache's record holds may differ from the pages
/// ([`SurfaceCache::changed`], the module doc, "Written ranges"), and none, with no piece
/// taken, where it holds none. A copy encoded between the cache and its named pages leaves the
/// record empty: the two then hold the same bytes. A fill of them that copies nothing leaves it
/// whole, the cache's bytes unknown against the pages'.
///
/// A staged copy out whose bytes take more pieces than [`ROUND_PIECES`] circulates that many
/// where `rounds_on`, the transfer queue and the rounds' own, are given ([`Rounds`]): `cb` holds
/// its first round, a command buffer of its own on the transfer queue its second, which the
/// caller commits after `cb`, and the copy keeps each later round's parts for the host to
/// commit on the rounds' queue. Where the platform makes no event, command buffer or encoder
/// for the second round, it takes a piece for each piece's length as any other copy does.
///
/// With the staging, whether every command was recorded: refused where the platform made no
/// encoder or refused a command, or no view or piece was made, so nothing was copied (the module
/// doc, "Refused copies"). A refused copy leaves the record and [`SurfaceCache::lacks`] as they
/// were, moves no piece's bytes into the pages, and makes no later round.
fn copy<P: Platform>(
    device: &P::Device,
    cb: &P::CommandBuffer,
    cache: &mut SurfaceCache<P>,
    (way, block, straight): (Way, u64, Straight<'_, P>),
    counts: &mut CacheCounts,
    (timed, spares, reserve): (Option<&Now>, &Arc<Spares<P>>, &mut Vec<Piece<P>>),
    rounds_on: Option<(&P::CommandQueue, &P::CommandQueue)>,
) -> RaiseResult<(Option<Staging<P>>, Encoded)> {
    if way == Way::In && cache.pages.is_some() {
        cache.changed = Changed::All;
    }
    let Some(blit) = cb.blit_encoder(ON)? else {
        return Ok((None, Encoded::REFUSED));
    };
    let ways = (way, block, straight);
    let staging = (timed, spares, reserve);
    copy_on::<P>(
        device,
        &blit,
        cache,
        ways,
        counts,
        staging,
        (rounds_on, true),
    )
}

/// The transfer queue and the rounds' own, which a staged copy out of many pieces circulates them
/// on ([`Rounds`]).
type RoundsOn<'a, P> = Option<(
    &'a <P as Platform>::CommandQueue,
    &'a <P as Platform>::CommandQueue,
)>;

/// [`copy`]'s commands, encoded on `blit`, an encoder already open, which the copy ends where
/// `end` (its own encoder) and leaves open for the caller's commands after it otherwise (the
/// guest's blit encoder, [`Caches::synchronize`]): with the staging, whether every command was
/// recorded, as [`copy`] answers.
fn copy_on<P: Platform>(
    device: &P::Device,
    blit: &P::BlitEncoder,
    cache: &mut SurfaceCache<P>,
    (way, block, straight): (Way, u64, Straight<'_, P>),
    counts: &mut CacheCounts,
    (timed, spares, reserve): (Option<&Now>, &Arc<Spares<P>>, &mut Vec<Piece<P>>),
    (rounds_on, end): (RoundsOn<'_, P>, bool),
) -> RaiseResult<(Option<Staging<P>>, Encoded)> {
    let mut whole = Encoded::RECORDED;
    let by_runs = match (&cache.pages, way) {
        (Some(CachePages::Runs { runs, .. }), Way::In) => match &cache.repitched {
            Some(laid) => blit.copy_from_guest_ram_at(ON, &laid.runs(runs), &cache.device)?,
            None => blit.copy_from_guest_ram(ON, runs, &cache.device, 0)?,
        },
        (Some(CachePages::Runs { .. }), Way::Out) => match encode_out::<P>(blit, cache, None)? {
            Some(out) => {
                fold(&mut whole, out);
                true
            }
            None => false,
        },
        (Some(CachePages::View(_) | CachePages::Copied(_)) | None, _) => false,
    };
    let mut moved = by_runs;
    let mut staged = None;
    if !by_runs {
        if let Some(CachePages::Runs { unmade, .. }) = &cache.pages {
            counts.runs_refused += 1;
            match imported(unmade, device)? {
                Ok(import) => {
                    log::warn!(
                        target: "reims_vgpu::graphics",
                        "the IOSurface block at {block:#x}: the platform refused a copy by its \
                         pages' runs; its device cache copies through a view of them from now on"
                    );
                    cache.pages = Some(CachePages::View(import));
                }
                Err(why) => log::warn!(
                    target: "reims_vgpu::graphics", kind:? = why;
                    "the IOSurface block at {block:#x}: the platform refused a copy by its pages' \
                     runs, and no view of them was made ({why:?}); the copy is not made"
                ),
            }
        }
        if let Some(CachePages::View(pages)) = &cache.pages {
            match way {
                // A fill copies all of the surface's bytes the cache holds: those beside its
                // texels are the cache's own to change.
                Way::In => match straight {
                    Some(pick) => {
                        let sources = [(pages, 0..cache.length, 0)];
                        let table = &mut cache.shapes;
                        let counts = &mut counts.shapes;
                        let filled = shapes::fill_from::<P>(blit, &sources, table, pick, counts);
                        fold(&mut whole, filled?);
                    }
                    None => {
                        let parts = cache.moves([(0..cache.length, 0)]);
                        let copied = between::<P>(blit, (&cache.device, pages), &parts, Way::In);
                        fold(&mut whole, copied?);
                    }
                },
                Way::Out => {
                    let out = encode_out::<P>(blit, cache, Some(pages))?;
                    fold(&mut whole, out.unwrap_or(Encoded::REFUSED));
                }
            }
            moved = true;
        }
        let at = timed.map(|now| now());
        // A staged copy out's bytes, the CPU's and the GPU's ([`SurfaceCache::out_bytes`]).
        let out = match (&cache.pages, way) {
            (Some(CachePages::Copied(_)), Way::Out) => Some(cache.out_bytes(counts, timed)),
            _ => None,
        };
        // Nothing of the cache differs from its pages: the copy is made with nothing to move,
        // and no buffer.
        let nothing = out.as_ref().is_some_and(|(cpu, _)| cpu.is_empty());
        moved |= nothing;
        // The bytes the copy moves, laid back to back in pieces of at most rt's unit ([`pack`]):
        // a fill's, all of the surface's; a copy out's the record narrows, the record's alone,
        // else all of them. Each piece is one reserved for the block or an idle kept one, else
        // one made, unzeroed: what its CPU copy reads of it, its GPU copy writes first, and the
        // other way round.
        let first = !cache.staged;
        let packed = match (&cache.pages, way, &cache.carried) {
            (Some(CachePages::Copied(_)), _, _) if !nothing => {
                match out.as_ref().and_then(|(_, gpu)| gpu.as_deref()) {
                    Some(spans) => Some(pack(spans.iter().cloned(), spares.piece)),
                    None => Some(pack(std::iter::once(0..cache.length), spares.piece)),
                }
            }
            (None, Way::In, Some(carried)) => Some(pack(
                (carried.runs.iter()).map(|&(at, _, bytes)| at..at + bytes),
                spares.piece,
            )),
            _ => None,
        };
        // A copy out longer than the pieces it circulates takes those alone ([`Rounds`]).
        let mut rounds = match (rounds_on, &packed, &cache.pages, way) {
            (Some(queues), Some(packed), Some(CachePages::Copied(_)), Way::Out)
                if packed.lens.len() > ROUND_PIECES =>
            {
                rounds::<P>(device, queues)?
            }
            _ => None,
        };
        let mut pieces = match &packed {
            Some(packed) => {
                let lens = match &rounds {
                    Some(_) => circulated(&packed.lens),
                    None => packed.lens.clone(),
                };
                spares.pieces_from(device, reserve, &lens, (first, true), timed)?
            }
            None => None,
        };
        if pieces.is_none() {
            end_rounds::<P>(rounds.take())?;
        }
        if let Some(CachePages::Copied(copied)) = &cache.pages
            && let Some(packed) = &packed
            && let Some(pieces) = pieces.take()
        {
            if way == Way::In {
                let spans = addresses::<P>(&packed.places, &pieces);
                // SAFETY: each place's bytes of its new piece's Shared bytes, which no GPU work
                // uses yet; the pages are named, so wired.
                unsafe { copied.copy(&spans, false) };
            }
            // A straight fill's shapes take their bytes from the pieces, the buffer none.
            let into_shapes = straight.filter(|_| way == Way::In);
            if let Some(pick) = into_shapes {
                let sources: Vec<shapes::Source<'_, P::Buffer>> = (packed.places.iter())
                    .map(|p| (&*pieces[p.piece], p.bytes.clone(), p.at))
                    .collect();
                let table = &mut cache.shapes;
                let filled =
                    shapes::fill_from::<P>(blit, &sources, table, pick, &mut counts.shapes);
                fold(&mut whole, filled?);
            }
            // The GPU's copy moves each place's bytes the cache holds between its piece and the
            // cache, the CPU's the surface's between it and the pages; a copy out's CPU copy
            // takes the texels of those bytes. A circulating copy's round `k` goes into piece
            // `k % ROUND_PIECES`: its second on the second round's command buffer, each later
            // one kept for its own.
            let mut later = vec![Vec::new(); packed.lens.len().saturating_sub(ROUND_PIECES)];
            for place in (packed.places.iter()).filter(|_| into_shapes.is_none()) {
                let parts = cache.moves([(place.bytes.clone(), place.at)]);
                match (&rounds, place.piece) {
                    (Some(_), round) if round >= ROUND_PIECES => {
                        later[round - ROUND_PIECES].extend(parts);
                    }
                    (Some((_, _, _, second)), 1) => {
                        let copied =
                            between::<P>(second, (&cache.device, &*pieces[1]), &parts, way);
                        fold(&mut whole, copied?);
                    }
                    _ => {
                        let piece = &*pieces[place.piece];
                        let copied = between::<P>(blit, (&cache.device, piece), &parts, way);
                        fold(&mut whole, copied?);
                    }
                }
            }
            // The rounds past the last whose piece holds bytes it moves make no command buffer: a
            // copy that moves fewer bytes than its pieces were laid for ends with that round.
            while later.last().is_some_and(Vec::is_empty) {
                later.pop();
            }
            let rounds = match rounds.take() {
                Some((own, queue, second, encoder)) => {
                    fold(&mut whole, encoder.encode(ON, BlitCmd::EndEncoding)?);
                    second.encode_signal(Some(EventRef::Shared(&own)), ROUNDS_BEGUN)?;
                    Some(Rounds {
                        second: Some(second),
                        count: later.len() + ROUND_PIECES,
                        later,
                        queue,
                        own,
                        cache: cache.device.clone_ref(),
                        signal: None,
                    })
                }
                None => None,
            };
            let into = out.map(|(cpu, _)| (Arc::clone(copied), placed(&cpu, &packed.places)));
            moved = true;
            cache.staged = true;
            if let (Some(now), Some(at)) = (timed, at) {
                let codes = match &into {
                    Some((_, spans)) => {
                        DOWNLOADS.copied(spans.iter().map(|s| s.bytes.end - s.bytes.start).sum());
                        &DOWNLOADS
                    }
                    None => {
                        FILLS.copied(cache.length);
                        &FILLS
                    }
                };
                codes.took(now, at);
            }
            let timed = timed.cloned();
            staged = Some(Staging {
                pieces,
                into,
                timed,
                rounds,
            });
        }
        // Pieces as a staged copy's, unzeroed: the CPU copy writes each of their bytes, the
        // carried runs back to back, before the GPU's copy reads them.
        if cache.pages.is_none()
            && way == Way::In
            && let Some(carried) = &cache.carried
            && let Some(packed) = &packed
            && let Some(pieces) = pieces.take()
        {
            let mut from = 0u64;
            for place in &packed.places {
                let (run, host, _) = carried.runs[place.of];
                let bytes = place.bytes.end - place.bytes.start;
                // SAFETY: `bytes` of the new piece's Shared bytes from the place's offset, which
                // no GPU work uses yet, and of the run's from the place's first byte; the carried
                // pages are the kext's, wired until their block's pages are named, which drops
                // them from the cache first.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        host.as_ptr::<u8>()
                            .add((place.bytes.start - run).to_usize()),
                        (pieces[place.piece].contents().as_ptr::<u8>()).add(place.at.to_usize()),
                        bytes.to_usize(),
                    );
                }
                let parts = cache.moves([(place.bytes.clone(), place.at)]);
                let copied = between::<P>(
                    blit,
                    (&cache.device, &*pieces[place.piece]),
                    &parts,
                    Way::In,
                );
                fold(&mut whole, copied?);
                from += bytes;
            }
            moved = true;
            cache.staged = true;
            if let (Some(now), Some(at)) = (timed, at) {
                FILLS.copied(from);
                FILLS.took(now, at);
            }
            staged = Some(Staging {
                pieces,
                into: None,
                timed: None,
                rounds: None,
            });
        }
        end_rounds::<P>(rounds)?;
    }
    if end {
        fold(&mut whole, blit.encode(ON, BlitCmd::EndEncoding)?);
    }
    // Nothing copied, no view or piece made, is no copy made.
    if !moved {
        whole = Encoded::REFUSED;
    }
    if !whole.recorded() {
        // A refused copy's pieces hold bytes no GPU copy wrote: none go into the pages, and no
        // later round is made, the second's command buffer let go of uncommitted.
        if let Some(staging) = staged.as_mut() {
            staging.into = None;
            staging.rounds = None;
        }
        return Ok((staged, whole));
    }
    if cache.pages.is_some() {
        cache.changed = Changed::none();
        if way == Way::In {
            cache.lacks = straight.is_some();
        }
    }
    Ok((staged, whole))
}

/// Where `cache`'s buffer lacks the pages' bytes its shapes took ([`SurfaceCache::lacks`]),
/// encodes on `cb` its fill from them, before a copy through it in `cb` reads it (the module doc,
/// "Straight fills"): of the block at `block`, as [`copy`] fills it, through `staging`, its
/// pieces kept until `cb` completes; counted in `counts`. The buffer then holds the pages as they
/// are now, not as the straight fill read them. Its memory is made already. Nothing where it
/// lacks none; where nothing was copied, it lacks them still, refused (the module doc, "Refused
/// copies").
fn refill<P: Platform>(
    device: &P::Device,
    cb: &P::CommandBuffer,
    cache: &mut SurfaceCache<P>,
    block: u64,
    counts: &mut CacheCounts,
    staging: (Option<&Now>, &Arc<Spares<P>>, &mut Vec<Piece<P>>),
) -> RaiseResult<Encoded> {
    if !cache.lacks {
        return Ok(Encoded::RECORDED);
    }
    let (staged, whole) = copy::<P>(
        device,
        cb,
        cache,
        (Way::In, block, None),
        counts,
        staging,
        None,
    )?;
    if let Some(staged) = staged {
        cb.add_completed_handler(ON, Box::new(move |_: CompletedInfo| staged.done()))?;
    }
    if !cache.lacks {
        counts.buffer_refills += 1;
        counts.buffer_refilled_bytes += cache.moved(Way::In);
    }
    Ok(whole)
}

/// Where a fill goes straight from the pages into the shapes ([`copy`]), the shapes it fills.
type Straight<'a, P> = Option<&'a dyn Fn(&shapes::Shape<<P as Platform>::Texture>) -> bool>;

#[cfg(test)]
mod costs;

#[cfg(test)]
pub(super) mod tests {
    use std::sync::atomic::AtomicBool;

    use reims_vgpu_graphics::ops::{
        RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_SUBMITTED, RGFX_OP_SURFACE_USE, RgfxCommandBuffer,
        RgfxOpHeader,
    };
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_COMMAND_BUFFER, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_QUEUE_CREATE,
        RGFX_PAGE_RUN_ZEROS, RGFX_STATUS_CACHE, RGFX_STATUS_INVALID_ARGUMENT, RGFX_STATUS_OK,
        RGFX_STATUS_REFUSED, RGFX_SURFACE_PAGES_ASK_CACHE, RGFX_SURFACE_PAGES_ATTACH,
        RGFX_SURFACE_PAGES_CACHED, RGFX_SURFACE_PAGES_DEFERRED, RgfxMsgHeader, RgfxObjectDestroy,
        RgfxPageRun, RgfxQueueCreate, RgfxSurfacePages, RgfxSurfacePagesLayout,
    };
    use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::testkit::calllog::{Arg, Call};
    use reims_vgpu_vulkan::core::testkit::faults::Fault;
    use reims_vgpu_vulkan::core::testkit::impls::device::{SCRATCH_BUFFER, SCRATCH_MARKER};
    use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;
    use reims_vgpu_vulkan::core::testkit::script::HeldCall;
    use zerocopy::IntoBytes;

    use super::super::surface_pages::tests::{BLOCK, RAM, Rig, rig};
    use super::super::{DecodeError, no_raise};
    use super::*;

    const COPY: &str = "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";
    const WAIT: &str = "encodeWaitForEvent:value:";
    const SIGNAL: &str = "encodeSignalEvent:value:";
    /// A command buffer's begin that reaches nothing beyond the uses it names.
    pub(crate) const NO_REACH: Reach = Reach {
        context: None,
        work: false,
        video: false,
        decoded: Vec::new(),
        named: Vec::new(),
    };

    /// A rig whose block at [`BLOCK`] is two pages of a surface, marked cached, with command
    /// queues 1 and 2.
    pub(crate) fn cached() -> Rig {
        let mut r = rig(8);
        let page = r.page;
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        r
    }

    /// Command buffer `cb_obj_id` on queue `queue`, which uses each (block, generation, writes)
    /// of `uses` and does nothing else.
    pub(crate) fn use_surfaces(r: &mut Rig, queue: u64, cb_obj_id: u64, uses: &[(u64, u64, bool)]) {
        use_surfaces_asking(r, queue, cb_obj_id, uses, false);
    }

    /// [`use_surfaces`], whose buffer asks for its `CB_SUBMITTED` where it `asks`.
    fn use_surfaces_asking(
        r: &mut Rig,
        queue: u64,
        cb_obj_id: u64,
        uses: &[(u64, u64, bool)],
        asks: bool,
    ) {
        let message = surfaces_message(queue, cb_obj_id, uses, asks);
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
    }

    /// The `COMMAND_BUFFER` message of [`use_surfaces_asking`], at seqno `cb_obj_id`.
    fn surfaces_message(
        queue: u64,
        cb_obj_id: u64,
        uses: &[(u64, u64, bool)],
        asks: bool,
    ) -> Vec<u8> {
        let flagged: Vec<_> = (uses.iter())
            .map(|&(block, generation, writes)| {
                let flags = if writes { RGFX_SURFACE_USE_WRITES } else { 0 };
                (block, generation, flags)
            })
            .collect();
        flagged_message(queue, cb_obj_id, &flagged, asks)
    }

    /// Command buffer `cb_obj_id` on queue `queue`, which uses each (block, generation,
    /// `RGFX_SURFACE_USE_*` flags) of `uses` and does nothing else.
    fn use_flagged(r: &mut Rig, queue: u64, cb_obj_id: u64, uses: &[(u64, u64, u32)]) {
        let message = flagged_message(queue, cb_obj_id, uses, false);
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
    }

    /// The `COMMAND_BUFFER` message of [`use_flagged`], asking for its `CB_SUBMITTED` where it
    /// `asks`.
    fn flagged_message(
        queue: u64,
        cb_obj_id: u64,
        uses: &[(u64, u64, u32)],
        asks: bool,
    ) -> Vec<u8> {
        let mut ops = Vec::new();
        for &(block_offset, cpu_gen, flags) in uses {
            let body = RgfxOpSurfaceUse {
                block_offset,
                cpu_gen,
                flags,
                reserved_14: 0,
            };
            let header = RgfxOpHeader {
                tag: RGFX_OP_SURFACE_USE,
                flags: 0,
                len: (8 + size_of::<RgfxOpSurfaceUse>()) as u32,
            };
            ops.extend_from_slice(header.as_bytes());
            ops.extend_from_slice(body.as_bytes());
        }
        if asks {
            let header = RgfxOpHeader {
                tag: RGFX_OP_SUBMITTED,
                flags: 0,
                len: 8,
            };
            ops.extend_from_slice(header.as_bytes());
        }
        let m = RgfxCommandBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_COMMAND_BUFFER,
                size: (RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len()) as u32,
                seqno: cb_obj_id,
            },
            queue_obj_id: queue,
            cb_obj_id,
            op_bytes: ops.len() as u64,
        };
        let mut message = m.as_bytes().to_vec();
        message.extend_from_slice(&ops);
        message
    }

    /// The (event, value) of each call to `sel` in `calls`.
    fn events(calls: &[Call], sel: &str) -> Vec<(u64, u64)> {
        (calls.iter())
            .filter(|c| c.sel == sel)
            .map(|c| {
                let event = c.args[0].as_obj().map_or(0, |o| o.0);
                (event, c.args[1].as_u64().unwrap_or(0))
            })
            .collect()
    }

    /// The (source, destination) of each copy in `calls`.
    pub(crate) fn copies(calls: &[Call]) -> Vec<(u64, u64)> {
        (calls.iter())
            .filter(|c| c.sel == COPY)
            .map(|c| {
                let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
                (id(&c.args[0]), id(&c.args[2]))
            })
            .collect()
    }

    /// The id of the block's cache.
    pub(crate) fn cache_id(r: &Rig) -> u64 {
        let caches = r.dec.caches();
        let cache = caches.buffer(BLOCK).unwrap();
        Arg::obj(cache).as_obj().unwrap().0
    }

    /// The id of the view of the block's pages that its cache copies from.
    pub(crate) fn pages_id(r: &Rig) -> u64 {
        let caches = r.dec.caches();
        let pages = caches.pages_view(BLOCK).unwrap();
        Arg::obj(pages).as_obj().unwrap().0
    }

    /// A block marked cached gets a device cache, which each of its buffers is, on a GPU of its
    /// own memory or one that shares the CPU's alike; a block not marked gets none
    #[test]
    fn a_cached_blocks_buffers_are_its_device_cache() {
        let mut r = cached();
        let page = r.page;
        assert_eq!(r.dec.caches().len(), 1);
        let mark = r.p.call_log().mark();
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        assert_eq!(r.buffer(11, BLOCK, page), Ok(()));
        assert!(
            r.p.call_log().sels_since(mark).is_empty(),
            "no buffer made: each is the cache"
        );
        assert!(r.dec.span_in_use(BLOCK, 0x1000));
        assert_eq!(r.pages(BLOCK + 0x8000, &[(3, 1)], page), RGFX_STATUS_OK);
        assert_eq!(r.dec.caches().len(), 1, "a block not marked");
        r.dec.set_unified_memory(true);
        assert_eq!(
            r.pages_cached(BLOCK + 0x10000, &[(4, 1)], page, true),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.caches().len(), 2, "a GPU of the CPU's memory");
    }

    /// The zero fills in `calls`: each one's buffer, and the range it zeroes.
    fn zeroed(calls: &[Call]) -> Vec<(u64, Arg)> {
        (calls.iter())
            .filter(|c| c.sel == "fillBuffer:range:value:" && c.args[2] == Arg::U8(0))
            .map(|c| (c.args[0].as_obj().map_or(0, |o| o.0), c.args[1].clone()))
            .collect()
    }

    /// A new cache is the platform's new buffer, zeros as it is made, with no work of the host's
    /// at its make: no zero fill and no copy from the pages. Its first fill, as of the CPU's
    /// generation in the block's header, is owed. The first named use of that generation makes
    /// it, and waits for it on the GPU; a use of that generation after it fills nothing more, and
    /// one of a newer generation fills again, once
    #[test]
    fn a_new_cache_is_zeros_until_its_first_use_fills_it() {
        let mut r = rig(8);
        let page = r.page;
        queues(&mut r);
        // The kext's generation in the header, past 0: two read-write locks before the naming.
        assert!(
            r.dec
                .region
                .write(BLOCK + CPU_GEN_OFFSET, &2u64.to_le_bytes())
        );
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "no fill at the make");
        assert!(zeroed(&calls).is_empty(), "no zeros of the host's");
        assert!(
            !calls.iter().any(|c| c.sel == "commit"),
            "no command buffer at the make"
        );
        let counts = r.dec.caches().counts();
        assert_eq!((counts.fills, counts.made_fills), (0, 0));
        // The first named use, of the header's generation: the owed fill, waited for.
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        let calls = r.p.call_log().since(mark);
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1, "the first fill");
        assert_eq!(filled[0].1, cache, "into the cache");
        let transfer = events(&calls, SIGNAL)[0];
        assert!(
            events(&calls, WAIT).contains(&transfer),
            "the buffer waits for its fill"
        );
        let counts = r.dec.caches().counts();
        assert_eq!((counts.fills, counts.made_fills), (1, 1));
        // The same generation again fills nothing; a newer one fills again.
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 2, false)]);
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 3, false)]);
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1);
        assert_eq!(r.dec.caches().counts().fills, 2);
    }

    /// On the Vulkan platform a new cache whose memory is the platform's alone, which the host
    /// does not zero (the module doc, "Fill"), reads zero before its first write: through a copy
    /// of its bytes and through a texture over it, as the guest's first use of a fresh surface
    /// reads it, both as a cache of no layout and as one laid out at the GPU's pitch. Each is
    /// made right after one of its length whose bytes were set to 0xa5, read back so, and let go
    /// of, so that it may lie in that memory: a runtime that left a new buffer's bytes as its
    /// memory held them fails here, not in a guest.
    #[test]
    fn on_vulkan_a_fresh_cache_reads_zero_before_its_first_write() {
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::values::TextureDesc;

        use crate::platform::ApiPlatform as _;
        type V = reims_vgpu_vulkan::RtPlatform;
        // A WebGL canvas's surface, 2648 texels wide: rows of 10592 bytes, 10624 apart.
        let plane = PagesPlane {
            offset: 0,
            bytes_per_row: 10624,
            row_bytes: 2648 * 4,
            rows: 64,
        };
        let length = plane.bytes_per_row * plane.rows;
        let platform = V::process();
        let device = platform.metal_device(None).unwrap();
        let queue = device.new_command_queue().unwrap();
        let maker = CacheMaker {
            exportable: false,
            dma_buf: false,
            #[cfg(windows)]
            drawn: false,
            shaped: false,
        };
        let desc = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80, // BGRA8Unorm
            width: plane.row_bytes / 4,
            height: plane.rows,
            usage: 0x5, // shader read, render target
            resource_options: Some(STORAGE_PRIVATE),
            ..TextureDesc::default()
        });
        for layout in [None, Some(&[plane][..])] {
            let make = || {
                let mut counts = CacheCounts::default();
                let made = maker.make::<V>(&device, length, layout).unwrap();
                let (cache, life, repitched) = made.take(&mut counts).unwrap();
                assert!(life.is_none(), "the platform's memory alone");
                let bytes = repitched.as_deref().map_or(length, Repitched::length);
                (cache, bytes)
            };
            let (dirty, bytes) = make();
            let range = NsRange::new(0, bytes);
            on_vulkan_blit::<V>(
                &queue,
                BlitCmd::FillBuffer {
                    buffer: &dirty,
                    range,
                    value: 0xa5,
                },
            );
            let read = on_vulkan_read_buffer::<V>(&device, &queue, &dirty, bytes);
            assert!(
                read.iter().all(|&b| b == 0xa5),
                "{layout:?}: the fill read back"
            );
            drop(dirty);
            let (cache, bytes) = make();
            let read = on_vulkan_read_buffer::<V>(&device, &queue, &cache, bytes);
            assert!(
                read.iter().all(|&b| b == 0),
                "{layout:?}: the buffer's bytes read zero"
            );
            let pitch = (device.linear_rows_pitch(plane.row_bytes, plane.rows))
                .unwrap_or(plane.bytes_per_row);
            let pitch = if layout.is_some() {
                pitch
            } else {
                plane.bytes_per_row
            };
            let texture = cache.new_texture(ON, &desc, 0, pitch).unwrap().unwrap();
            let out = device
                .new_buffer_of_length(ON, plane.row_bytes * plane.rows, 0)
                .unwrap();
            let out = out.unwrap();
            on_vulkan_blit::<V>(
                &queue,
                BlitCmd::CopyTextureToBuffer {
                    source_texture: &texture,
                    source_slice: 0,
                    source_level: 0,
                    source_origin: reims_vgpu_vulkan::core::platform::types::MtlOrigin::new(
                        0, 0, 0,
                    ),
                    source_size: reims_vgpu_vulkan::core::platform::types::MtlSize::new(
                        plane.row_bytes / 4,
                        plane.rows,
                        1,
                    ),
                    destination_buffer: &out,
                    destination_offset: 0,
                    destination_bytes_per_row: plane.row_bytes,
                    destination_bytes_per_image: plane.row_bytes * plane.rows,
                },
            );
            // SAFETY: the Shared buffer's bytes, which no command writes any more.
            let texels = unsafe {
                std::slice::from_raw_parts(
                    out.contents().as_ptr::<u8>(),
                    (plane.row_bytes * plane.rows).to_usize(),
                )
            };
            assert!(
                texels.iter().all(|&b| b == 0),
                "{layout:?}: the texture's texels read zero"
            );
        }
    }

    /// `cmd` in a blit encoder of a command buffer of its own of `queue`, waited for.
    fn on_vulkan_blit<P: Platform>(queue: &P::CommandQueue, cmd: BlitCmd<'_, P>) {
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        let blit = cb.blit_encoder(ON).unwrap().unwrap();
        blit.encode(ON, cmd).unwrap().go_on();
        blit.encode(ON, BlitCmd::EndEncoding).unwrap().go_on();
        cb.commit(ON).unwrap();
        cb.wait_until_completed(ON).unwrap();
    }

    /// The first `length` bytes of `buffer`, copied on the GPU through `queue` into a Shared
    /// buffer of `device`'s.
    fn on_vulkan_read_buffer<P: Platform>(
        device: &P::Device,
        queue: &P::CommandQueue,
        buffer: &P::Buffer,
        length: u64,
    ) -> Vec<u8> {
        let out = device.new_buffer_of_length(ON, length, 0).unwrap().unwrap();
        on_vulkan_blit::<P>(
            queue,
            BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(buffer),
                source_offset: 0,
                destination_buffer: Some(&out),
                destination_offset: 0,
                size: length,
            },
        );
        // SAFETY: the Shared buffer's bytes, which no command writes any more.
        unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), length.to_usize()) }
            .to_vec()
    }

    /// The answer of a new cache's `SURFACE_PAGES` takes no fill and commits nothing: a command
    /// buffer that uses the surface, issued right after the answer, waits for the block to settle
    /// before it is decoded, then makes the first fill and waits for it on the GPU, on the
    /// transfer event, so it reads the pages, not zeros
    #[test]
    fn a_use_right_after_the_answer_makes_the_first_fill() {
        let mut r = rig(8);
        let page = r.page;
        queues(&mut r);
        let runs = [RgfxPageRun {
            address: RAM + page,
            length: 2 * page,
        }];
        let m = RgfxSurfacePages {
            header: RgfxMsgHeader {
                r#type: reims_vgpu_graphics::wire::RGFX_CMD_SURFACE_PAGES,
                size: size_of::<RgfxSurfacePages>() as u32,
                seqno: 0,
            },
            context: 0,
            run_count: 1,
            block_offset: BLOCK,
            block_size: 0x2000,
            runs_offset: BLOCK + 0x1000,
            length: 2 * page,
        };
        let mark = r.p.call_log().mark();
        let settle = r.dec.begin_surface_pages(BLOCK);
        let status = (r.dec).carry_out_surface_pages(
            &r.device,
            &m,
            &runs,
            RGFX_SURFACE_PAGES_CACHED,
            None,
            &settle,
        );
        assert_eq!(status, Some(RGFX_STATUS_OK), "the answer");
        assert_eq!(r.dec.caches().len(), 1, "the cache made before the answer");
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "no fill before the answer"
        );
        let message = surfaces_message(1, 0x100, &[(BLOCK, 0, false)], false);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            // A lane's decoder, as the context's own messages take.
            let mut dec = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            scope.spawn(move || tx.send(dec.decode(&device, &message).unwrap()).unwrap());
            assert!(
                rx.recv_timeout(std::time::Duration::from_millis(200))
                    .is_err(),
                "the use waits for the block to settle"
            );
            drop(settle);
            assert_eq!(rx.recv().unwrap(), Ok(()), "decoded once the block settled");
        });
        let calls = r.p.call_log().since(mark);
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1, "the first fill alone");
        assert_eq!(filled[0].1, cache_id(&r), "into the cache");
        // The transfer event's signals: the fill alone, the make having signalled none.
        let signals = events(&calls, SIGNAL);
        let fill = *signals.iter().rfind(|s| s.0 == signals[0].0).unwrap();
        assert_eq!(fill.1, 1, "the transfer queue's first work");
        assert!(
            events(&calls, WAIT).contains(&fill),
            "the use waits on the GPU for the first fill"
        );
        let counts = r.dec.caches().counts();
        assert_eq!((counts.fills, counts.made_fills), (1, 1));
    }

    /// The `COMMAND_BUFFER` `cb_obj_id` on queue 1 that names no use and holds an empty blit
    /// encoder: work that may reach a texture over a surface with no use named.
    fn blit_work(cb_obj_id: u64) -> Vec<u8> {
        let mut ops = Vec::new();
        for tag in [
            reims_vgpu_graphics::ops::RGFX_OP_ENCODER_BEGIN_BLIT,
            reims_vgpu_graphics::ops::RGFX_OP_ENCODER_END,
        ] {
            let header = RgfxOpHeader {
                tag,
                flags: 0,
                len: 8,
            };
            ops.extend_from_slice(header.as_bytes());
        }
        let m = RgfxCommandBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_COMMAND_BUFFER,
                size: (RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len()) as u32,
                seqno: cb_obj_id,
            },
            queue_obj_id: 1,
            cb_obj_id,
            op_bytes: ops.len() as u64,
        };
        let mut message = m.as_bytes().to_vec();
        message.extend_from_slice(&ops);
        message
    }

    /// A command buffer of blit work that names no use, in the context of the first buffer over a
    /// new cache, makes the cache's first fill and waits for it on the GPU, as its work may reach
    /// a texture over the surface through an argument buffer; one before any buffer over the
    /// block, which no context reaches yet, fills nothing
    #[test]
    fn work_in_the_context_of_a_new_cache_s_buffer_fills_it() {
        let mut r = cached();
        let page = r.page;
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &blit_work(0x100)).unwrap(), Ok(()));
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "no buffer over it yet"
        );
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &blit_work(0x101)).unwrap(), Ok(()));
        let calls = r.p.call_log().since(mark);
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1, "the first fill");
        assert_eq!(filled[0].1, cache_id(&r), "into the cache");
        let transfer = events(&calls, SIGNAL)[0];
        assert!(
            events(&calls, WAIT).contains(&transfer),
            "the buffer waits for the fill"
        );
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &blit_work(0x102)).unwrap(), Ok(()));
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "filled once"
        );
        assert_eq!(r.dec.caches().counts().made_fills, 1);
    }

    /// A command buffer of work that names no use, begun while no cache owes its first fill,
    /// takes nothing of the caches; one begun after another thread made a cache that owes it, and
    /// the first buffer over it, in its context, makes that fill and waits for it on the GPU, as
    /// a begin under the caches' lock would: the begin reads what the other thread told
    /// ([`Unlocked`])
    #[test]
    fn work_begun_after_another_thread_owed_a_fill_makes_it() {
        let mut r = rig(8);
        queues(&mut r);
        let page = r.page;
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &blit_work(0x100)).unwrap(), Ok(()));
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "no cache yet"
        );
        std::thread::scope(|scope| {
            let mut dec = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            scope
                .spawn(move || {
                    let runs = [RgfxPageRun {
                        address: RAM + page,
                        length: 2 * page,
                    }];
                    let m = RgfxSurfacePages {
                        header: RgfxMsgHeader {
                            r#type: reims_vgpu_graphics::wire::RGFX_CMD_SURFACE_PAGES,
                            size: 0,
                            seqno: 0,
                        },
                        context: 0,
                        run_count: 1,
                        block_offset: BLOCK,
                        block_size: 0x2000,
                        runs_offset: BLOCK + 0x1000,
                        length: 2 * page,
                    };
                    let status = dec.surface_pages_laid_out(
                        &device,
                        &m,
                        &runs,
                        RGFX_SURFACE_PAGES_CACHED,
                        None,
                    );
                    assert_eq!(status, RGFX_STATUS_OK, "the cache made");
                    let buffer = RgfxBufferOverSurfacePages {
                        header: RgfxMsgHeader {
                            r#type: reims_vgpu_graphics::wire::RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
                            size: 0,
                            seqno: 0,
                        },
                        obj_id: 10,
                        block_offset: BLOCK,
                        block_size: 0x1000,
                        length: 2 * page,
                        options: 0,
                        reserved_34: 0,
                    };
                    assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
                })
                .join()
                .unwrap();
        });
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &blit_work(0x101)).unwrap(), Ok(()));
        let calls = r.p.call_log().since(mark);
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1, "the first fill");
        assert_eq!(filled[0].1, cache_id(&r), "into the cache");
        let transfer = events(&calls, SIGNAL)[0];
        assert!(
            events(&calls, WAIT).contains(&transfer),
            "the buffer waits for the fill"
        );
        assert_eq!(r.dec.caches().counts().made_fills, 1);
    }

    /// A command buffer of work that names no use, begun past a recovery of the device, has the
    /// caches look at the recovery first: a cache with pages is filled again from them, as a
    /// begin that uses it would have it
    #[test]
    fn work_begun_past_a_recovery_fills_the_caches_again() {
        let mut r = cached();
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &blit_work(0x101)).unwrap(), Ok(()));
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "no recovery: nothing to fill"
        );
        r.p.world().recover();
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &blit_work(0x102)).unwrap(), Ok(()));
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "filled again: {filled:?}");
        assert_eq!(filled[0].1, cache, "from the pages, into the cache");
    }

    /// A buffer over a new cache made in another context than the first's makes the cache's
    /// first fill at once, as that context may reach it in ways the first's decodes do not
    /// order; one made again in the first's fills nothing
    #[test]
    fn a_buffer_over_a_new_cache_in_another_context_fills_it() {
        let mut r = cached();
        let page = r.page;
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        let caches = Arc::clone(&r.dec.surface_caches);
        let mark = r.p.call_log().mark();
        caches.buffer_made(&r.device, BLOCK, None).unwrap();
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "the same context"
        );
        caches.buffer_made(&r.device, BLOCK, Some(7)).unwrap();
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "another context's");
        assert_eq!(filled[0].1, cache_id(&r), "into the cache");
        assert_eq!(r.dec.caches().counts().made_fills, 1);
    }

    /// A use of a newer generation than the cache's, or of any where it holds none (a new cache,
    /// owing its first fill), fills the cache from the pages; one of the generation the cache
    /// holds, or an older one, fills nothing. A buffer behind a fill that has not finished waits
    /// for it
    #[test]
    fn a_use_fills_the_cache_once_a_generation() {
        let mut r = cached();
        let cache = cache_id(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        let calls = r.p.call_log().since(mark);
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1);
        assert_eq!(filled[0].1, cache, "into the cache");
        let transfer = events(&calls, SIGNAL)[0];
        assert_eq!(
            transfer.1, 1,
            "the transfer queue's first work, the make having none"
        );
        assert!(
            events(&calls, WAIT).contains(&transfer),
            "the buffer waits for its fill"
        );
        for (generation, fills) in [(1, 0), (0, 0), (3, 1), (2, 0), (3, 0)] {
            let mark = r.p.call_log().mark();
            use_surfaces(&mut r, 1, 0x101 + generation, &[(BLOCK, generation, false)]);
            assert_eq!(
                copies(&r.p.call_log().since(mark)).len(),
                fills,
                "generation {generation}"
            );
        }
        assert_eq!(r.dec.caches().counts().fills, 2, "1's, the first, and 3's");
    }

    /// A use that carries `RGFX_SURFACE_USE_REFILL` at the generation the cache holds fills it
    /// again from the pages: the CPU wrote them after the lock that moved the generation, whose
    /// first use filled the cache mid-write. The same use without the flag, as an older guest
    /// sends it, fills nothing, nor does one of a flag bit the host does not know.
    #[test]
    fn a_refill_at_the_cache_s_generation_fills_it_again() {
        let mut r = cached();
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x101, &[(BLOCK, 1, 0)]);
        use_flagged(&mut r, 1, 0x102, &[(BLOCK, 1, 1 << 2)]);
        assert_eq!(copies(&r.p.call_log().since(mark)), [], "no flag asks none");
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x103, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        let calls = r.p.call_log().since(mark);
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1, "{filled:?}");
        assert_eq!(filled[0].1, cache, "into the cache");
        let transfer = events(&calls, SIGNAL)[0];
        assert!(
            events(&calls, WAIT).contains(&transfer),
            "the buffer waits for its refill"
        );
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.refills, counts.refills_kept),
            (2, 1, 0)
        );
        // Each use that carries it fills again: the guest sets it once for each unlock it sees.
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x104, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1);
        assert_eq!(r.dec.caches().counts().refills, 2);
    }

    /// A refill asks nothing of a cache of another generation: an older use's cache was filled
    /// from the pages after a later lock, and a newer use's is filled whatever the flag, counted
    /// as a fill of a newer generation, not as a refill.
    #[test]
    fn a_refill_of_another_generation_asks_nothing_more() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 3, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x101, &[(BLOCK, 2, RGFX_SURFACE_USE_REFILL)]);
        assert_eq!(copies(&r.p.call_log().since(mark)), [], "older");
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x102, &[(BLOCK, 4, RGFX_SURFACE_USE_REFILL)]);
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1, "newer");
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.refills, counts.refills_kept),
            (2, 0, 0)
        );
    }

    /// A refill keeps a cache that a command buffer may have written since its last copy into
    /// the pages, as at an equal generation without the flag: a fill would lose the write, which
    /// the pages lack. Once a download copied the cache into the pages, a refill fills again. A
    /// writer begun and not finished keeps it too, as does one that uses the cache behind a fill
    /// asked of it.
    #[test]
    fn a_refill_keeps_a_cache_a_command_buffer_wrote() {
        let mut r = cached();
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, true)]);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 2, 0x101, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        assert_eq!(
            copies(&r.p.call_log().since(mark)),
            [],
            "the writer is running"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x102, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        assert_eq!(copies(&r.p.call_log().since(mark)), [], "written");
        let counts = r.dec.caches().counts();
        assert_eq!((counts.refills, counts.refills_kept), (0, 2));
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
        use_flagged(&mut r, 1, 0x103, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        let copied = copies(&r.p.call_log().since(mark));
        assert_eq!(copied.len(), 2, "{copied:?}");
        let pages = copied[0].1;
        assert_eq!(
            copied,
            [(cache, pages), (pages, cache)],
            "the download, then the refill"
        );
        assert_eq!(r.dec.caches().counts().refills, 1);
        // A buffer begun and not finished that uses the cache defers the refill to its finish,
        // and a writer counted behind the deferred fill keeps the next refill: once the fill is
        // made, the writer's write lies in the cache alone.
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let use_of = |flags| {
            [RgfxOpSurfaceUse {
                block_offset: BLOCK,
                cpu_gen: 1,
                flags,
                reserved_14: 0,
            }]
        };
        let begin = |flags| {
            let cb = queue.command_buffer(ON).unwrap().unwrap();
            let (waits, uses) = (r.dec.surface_caches)
                .before(&r.device, &cb, &use_of(flags), &NO_REACH)
                .unwrap();
            (waits, (uses, cb))
        };
        let (_, read) = begin(0);
        let mark = r.p.call_log().mark();
        let (waits, refilled) = begin(RGFX_SURFACE_USE_REFILL);
        assert!(waits, "waits for its refill");
        assert_eq!(copies(&r.p.call_log().since(mark)), [], "deferred");
        let (_, written) = begin(RGFX_SURFACE_USE_WRITES);
        let (_, kept) = begin(RGFX_SURFACE_USE_REFILL);
        let counts = r.dec.caches().counts();
        assert_eq!((counts.refills, counts.refills_kept), (2, 3));
        let mark = r.p.call_log().mark();
        drop(read);
        assert_eq!(
            copies(&r.p.call_log().since(mark)).len(),
            1,
            "made at the reader's finish"
        );
        assert_eq!(r.dec.caches().counts().fills_deferred, 1);
        drop((refilled, written, kept));
        r.p.world().complete_all(CompleteOn::Caller);
    }

    /// A buffer that asks for its `CB_SUBMITTED` and uses a cache its begin fills at once (no
    /// buffer begun and not finished uses it, no copy of it waits) gets it as the host takes it,
    /// before the fill's copy and its own commit: the fill waits for nothing of the guest's to
    /// come. Once the fill is done, a buffer of the same generation fills nothing and gets it as
    /// it is taken too.
    #[test]
    fn a_buffer_whose_begin_fills_a_cache_is_submitted_before_the_fill() {
        let mut r = cached();
        let at = Arc::new(Mutex::new(Vec::new()));
        let (log, marks) = (Arc::clone(&r.p), Arc::clone(&at));
        r.dec.set_submitted_sink(Arc::new(move |m| {
            marks.lock().push((m.cb_obj_id, log.call_log().mark()));
        }));
        // The first call to `sel` since `from`.
        let first = |r: &Rig, from, sel: &str| {
            (r.p.call_log().since(from).iter())
                .filter(|c| c.sel == sel)
                .map(|c| c.seq)
                .min()
                .unwrap()
        };
        let mark = r.p.call_log().mark();
        use_surfaces_asking(&mut r, 1, 0x100, &[(BLOCK, 1, false)], true);
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1, "a fill");
        let (cb, posted) = at.lock()[0];
        assert_eq!(cb, 0x100);
        assert!(posted <= first(&r, mark, COPY), "before the fill");
        assert!(posted <= first(&r, mark, "commit"), "as it is taken");
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_surfaces_asking(&mut r, 1, 0x101, &[(BLOCK, 1, false)], true);
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        let (cb, posted) = at.lock()[1];
        assert_eq!(cb, 0x101);
        assert!(posted <= first(&r, mark, "commit"), "as it is taken");
    }

    /// A buffer that asks for its `CB_SUBMITTED` and needs a fill of a cache that a buffer begun
    /// and not finished uses follows the fill, deferred to that buffer's finish
    /// ([`SurfaceCaches::defer_fill`]), which may wait for the guest: it gets its `CB_SUBMITTED`
    /// at its scheduling, after its commit, not as the host takes it.
    #[test]
    fn a_buffer_behind_a_deferred_fill_is_submitted_at_its_scheduling() {
        let mut r = cached();
        let at = Arc::new(Mutex::new(Vec::new()));
        let (log, marks) = (Arc::clone(&r.p), Arc::clone(&at));
        r.dec.set_submitted_sink(Arc::new(move |m| {
            marks.lock().push((m.cb_obj_id, log.call_log().mark()));
        }));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let reader = queue.command_buffer(ON).unwrap().unwrap();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 1), &NO_REACH)
            .unwrap();
        let mark = r.p.call_log().mark();
        use_surfaces_asking(&mut r, 1, 0x101, &[(BLOCK, 2, false)], true);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "the fill deferred");
        let commit = (calls.iter())
            .filter(|c| c.sel == "commit")
            .map(|c| c.seq)
            .max()
            .unwrap();
        drop(uses);
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(r.dec.caches().counts().fills_deferred, 1);
        let (cb, posted) = at.lock()[0];
        assert_eq!(cb, 0x101);
        assert!(posted > commit, "at its scheduling");
    }

    /// A begin answered before its fills holds its uses' blocks from the answer until the fills
    /// are made: another begin over one of them waits meanwhile, so it counts no use the answered
    /// begin's fill, decided at once, would then wait for. It goes on once they are made, and
    /// waits for the fill on the GPU, which is made once.
    #[test]
    fn a_begin_waits_while_another_answered_before_its_fills_makes_them() {
        let r = cached();
        let caches = Arc::clone(&r.dec.surface_caches);
        let queue = r.device.new_command_queue().unwrap();
        let answered = queue.command_buffer(ON).unwrap().unwrap();
        let other = queue.command_buffer(ON).unwrap().unwrap();
        std::thread::scope(|scope| {
            let mut begin = None;
            let mut answer = || {
                begin = Some(scope.spawn(|| {
                    (caches.before(&r.device, &other, &reading(BLOCK, 1), &NO_REACH))
                        .map(|(waits, uses)| (waits, uses.is_some()))
                        .map_err(|_| ())
                }));
                std::thread::sleep(std::time::Duration::from_millis(50));
                assert!(
                    !begin.as_ref().unwrap().is_finished(),
                    "a begin counted a use of a block answered before its fill"
                );
            };
            let Begin {
                waits,
                follows,
                uses,
                ..
            } = (caches)
                .before_answering(
                    &r.device,
                    &answered,
                    &reading(BLOCK, 1),
                    (&NO_REACH, None),
                    Some(&mut answer as &mut dyn FnMut()),
                )
                .unwrap();
            assert!(begin.is_some(), "answered");
            assert!(
                waits && !follows && uses.is_some(),
                "waits for its fill alone"
            );
            assert_eq!(
                begin.unwrap().join().unwrap(),
                Ok((true, true)),
                "counted after the fill, waiting for it"
            );
        });
        let counts = r.dec.caches().counts();
        assert_eq!((counts.fills, counts.fills_deferred), (1, 0));
    }

    /// A wait for a cache's fill, as a decode that writes the cache outside a command buffer
    /// takes, lasts while a use's fill runs and ends once it is done; a new cache, whose zeros
    /// are the platform's, and a block with no cache wait for nothing
    #[test]
    fn a_wait_for_a_fill_ends_once_it_is_done() {
        let mut r = cached();
        // A slice's wait.
        let mut short = || true;
        let now = || MonoTime::from_nanos(0);
        assert!(
            r.dec
                .surface_caches
                .wait_filled(BLOCK, u64::MAX, &mut short, &now),
            "a new cache: no fill of the make's"
        );
        assert!(
            r.dec
                .surface_caches
                .wait_filled(BLOCK + 0x8000, u64::MAX, &mut short, &now),
            "no cache"
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        assert!(
            !r.dec
                .surface_caches
                .wait_filled(BLOCK, u64::MAX, &mut short, &now),
            "the fill runs"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(
            r.dec
                .surface_caches
                .wait_filled(BLOCK, u64::MAX, &mut short, &now),
            "the fill is done"
        );
    }

    /// A present's fill is committed where the present is taken, which waits for nothing on the
    /// GPU: the present gets the wait for it, done once the fill has finished, which tells the
    /// hook (the host's presents) as it does. A present of a generation the cache holds fills
    /// nothing and waits for nothing
    #[test]
    fn a_present_s_fill_is_waited_for_by_the_present_not_where_it_is_asked() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let told = Arc::new(AtomicU64::new(0));
        let tell = Arc::clone(&told);
        r.dec.on_fill_done(Arc::new(move || {
            tell.fetch_add(1, Ordering::SeqCst);
        }));
        let mark = r.p.call_log().mark();
        let caches = Arc::clone(&r.dec.surface_caches);
        let wait = std::thread::scope(|scope| {
            let asked = scope.spawn(|| caches.fill_now(&r.device, BLOCK, 2).unwrap());
            crate::graphics::tests::eventually(|| asked.is_finished());
            assert!(
                asked.is_finished(),
                "the present's fill was waited for where it was asked"
            );
            asked.join().unwrap()
        });
        let wait = wait.expect("a wait for the fill");
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1, "one fill");
        assert!(!wait.done(), "done before the GPU ran it");
        assert_eq!(told.load(Ordering::SeqCst), 0);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(wait.done());
        assert_eq!(told.load(Ordering::SeqCst), 1, "the hook was told once");
        assert!(
            r.dec
                .surface_caches
                .fill_now(&r.device, BLOCK, 2)
                .unwrap()
                .is_none(),
            "the cache holds the present's generation"
        );
    }

    /// Two queues' buffers of one generation take one fill, whichever the host takes first, and
    /// the other waits for it; a download waits for the latest buffer of each queue that used
    /// the cache, copies the cache into the pages, and is answered once that copy is done
    #[test]
    fn two_queues_take_one_fill_and_a_download_waits_for_both() {
        let mut r = cached();
        let cache = cache_id(&r);
        // Queue 2's buffer is taken first, though queue 1's may have been committed first.
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x200, &[(BLOCK, 1, false)]);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls).len(), 1, "one fill");
        let signals = events(&calls, SIGNAL);
        let fill = signals[0];
        assert_eq!(
            events(&calls, WAIT),
            [fill, fill],
            "both buffers wait for the fill"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        use_surfaces(&mut r, 2, 0x201, &[(BLOCK, 1, true)]);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty());
        assert!(events(&calls, WAIT).is_empty(), "the fill is done");
        let mut latest = events(&calls, SIGNAL);
        assert_eq!(latest.len(), 2, "each buffer signals its queue's end");
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        let mark = r.p.call_log().mark();
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        let calls = r.p.call_log().since(mark);
        let mut waited = events(&calls, WAIT);
        waited.sort_unstable();
        latest.sort_unstable();
        assert_eq!(waited, latest, "after the latest buffer of each queue");
        assert_eq!(copies(&calls)[0].0, cache, "out of the cache");
        assert!(
            !done.load(Ordering::SeqCst),
            "answered once the copy is done"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
    }

    /// A download of a cache nothing wrote since its last copy copies nothing and is answered at
    /// once; a release of a written cache copies it into the pages first, and is done once the
    /// copy is
    #[test]
    fn only_a_written_cache_is_copied_back() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        let mark = r.p.call_log().mark();
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        assert!(done.load(Ordering::SeqCst), "at once");
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        assert_eq!(r.dec.caches().counts().clean, 1);
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, true)]);
        let released = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&released);
        let mark = r.p.call_log().mark();
        r.dec.block_released(
            &r.device,
            BLOCK,
            0,
            || (),
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1);
        assert_eq!(r.dec.caches().len(), 0);
        assert!(!released.load(Ordering::SeqCst));
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(released.load(Ordering::SeqCst));
        assert_eq!(r.dec.caches().counts().downloads, 1);
    }

    /// A released block's device cache is let go of on the let-go worker, off the surface
    /// worker's threads: a `SURFACE_PAGES` handed to the surface worker while the caches' drops
    /// wait for a thread is carried out without waiting for them, and the caches go once the
    /// let-go worker runs. A session's video caches go together at its end, a Direct3D 11 target
    /// pair's flushes each; behind them on the surface worker the next session's first
    /// `SURFACE_PAGES` waited about half a second for a thread
    #[test]
    fn a_pages_job_made_while_released_caches_wait_to_go_does_not_wait_for_them() {
        let r = cached();
        let cache = reims_vgpu_vulkan::core::platform::ObjId(cache_id(&r));
        r.dec.let_go_worker().hold();
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        assert_eq!(r.dec.caches().len(), 0, "the cache went with its block");
        let (tx, rx) = std::sync::mpsc::channel();
        r.dec.hand_off_surface_pages(BLOCK + 0x8000, move |settle| {
            let _ = tx.send(());
            drop(settle);
            None
        });
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("the SURFACE_PAGES is carried out while the cache's drop waits");
        assert!(
            r.p.world().find(cache).is_some(),
            "the cache's drop still waits"
        );
        r.dec.let_go_worker().release();
        r.dec.let_go_worker().flush();
        assert!(r.p.world().find(cache).is_none(), "let go of");
    }

    /// A release of a written cache whose surface had no client left (its `BLOCK_RELEASE`'s
    /// `RGFX_BLOCK_RELEASE_NO_CLIENT`) still copies the cache into the pages, and is done once
    /// the copy is: a mach port or an XPC object holds such a surface, and the process that
    /// looks it up reads the pages, or fills a new block's cache from them. Dropping the cache
    /// there left the pages as they were before the GPU's write: a Dock icon showed the bytes the
    /// pages held before (another app's icon) until it was drawn again
    #[test]
    fn a_release_with_no_client_left_copies_what_was_written() {
        let mut r = cached();
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let released = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&released);
        let mark = r.p.call_log().mark();
        r.dec.block_released(
            &r.device,
            BLOCK,
            RGFX_BLOCK_RELEASE_NO_CLIENT,
            || (),
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        let copied = copies(&r.p.call_log().since(mark));
        assert_eq!(copied.len(), 1, "the written cache is copied back");
        assert_eq!(
            copied[0].0, cache,
            "out of the device cache, into the pages"
        );
        assert_eq!(r.dec.caches().len(), 0, "the cache goes with the block");
        assert!(
            !released.load(Ordering::SeqCst),
            "the release waits for the copy"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(released.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!((counts.downloads, counts.unread), (1, 1));
    }

    /// A release with no client left of a cache nothing wrote copies nothing, as any release of
    /// one does, and counts nothing
    #[test]
    fn a_release_with_no_client_left_of_an_unwritten_cache_copies_nothing() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let released = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&released);
        let mark = r.p.call_log().mark();
        r.dec.block_released(
            &r.device,
            BLOCK,
            RGFX_BLOCK_RELEASE_NO_CLIENT,
            || (),
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        assert!(released.load(Ordering::SeqCst), "done at once");
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        let counts = r.dec.caches().counts();
        assert_eq!((counts.downloads, counts.unread), (0, 0));
    }

    /// A release of a written cache whose surface nothing but the kext held
    /// (`RGFX_BLOCK_RELEASE_UNHELD`, the header counting no client) drops the cache uncopied and
    /// is answered at once: no process holds the surface to read its pages, which the kext frees
    /// or gives out again only once answered, zero-filled by the kernel. Each control copies: an
    /// old kext's release of the same surface (no client, the bit unset), a release whose bits
    /// the host does not know (as a host that does not know this one), and a release flagged
    /// unheld whose header counts a client, as the kext writes it where a process took the
    /// surface again before the host's copy
    #[test]
    fn an_unheld_release_drops_a_written_cache_uncopied() {
        use reims_vgpu_graphics::wire::RGFX_BLOCK_RELEASE_UNHELD;
        let release_written = |flags: u32, clients: u32| {
            let mut r = cached();
            let cache = cache_id(&r);
            assert!(
                r.dec
                    .region
                    .write(BLOCK + CLIENTS_OFFSET, &clients.to_le_bytes())
            );
            use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, true)]);
            r.p.world().complete_all(CompleteOn::Caller);
            let released = Arc::new(AtomicBool::new(false));
            let set = Arc::clone(&released);
            let mark = r.p.call_log().mark();
            r.dec.block_released(
                &r.device,
                BLOCK,
                flags,
                || (),
                Box::new(move || set.store(true, Ordering::SeqCst)),
                no_raise(),
            );
            let copied = copies(&r.p.call_log().since(mark));
            assert!(copied.iter().all(|&(from, _)| from == cache));
            let at_once = released.load(Ordering::SeqCst);
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(released.load(Ordering::SeqCst), "answered");
            assert_eq!(r.dec.caches().len(), 0, "the cache goes with the block");
            (copied.len(), at_once, r.dec.caches().counts())
        };
        let unheld = RGFX_BLOCK_RELEASE_NO_CLIENT | RGFX_BLOCK_RELEASE_UNHELD;
        let (copied, at_once, counts) = release_written(unheld, 0);
        assert_eq!(
            (copied, at_once),
            (0, true),
            "dropped uncopied, answered at once"
        );
        assert_eq!((counts.unheld, counts.downloads, counts.retaken), (1, 0, 0));
        assert_eq!(counts.unheld_bytes, 2 * cached().page, "the cache's bytes");
        assert_eq!(counts.unheld_released, 1);
        let (copied, at_once, counts) = release_written(RGFX_BLOCK_RELEASE_NO_CLIENT, 0);
        assert_eq!((copied, at_once), (1, false), "an old kext's: copied");
        assert_eq!((counts.unheld, counts.downloads, counts.unread), (0, 1, 1));
        assert_eq!(counts.unheld_released, 0);
        let (copied, _, counts) = release_written(RGFX_BLOCK_RELEASE_NO_CLIENT | 1 << 31, 0);
        assert_eq!(
            (copied, counts.unheld),
            (1, 0),
            "a bit the host does not know: copied"
        );
        let (copied, at_once, counts) = release_written(unheld, 1);
        assert_eq!((copied, at_once), (1, false), "taken again: copied");
        assert_eq!((counts.unheld, counts.retaken, counts.downloads), (0, 1, 1));
        assert_eq!(
            counts.unheld_released, 1,
            "counted among the unheld all the same"
        );
    }

    /// Every release the kext flags unheld is counted, as the kext counts them, so the two logs'
    /// counts of them agree: of a cache nothing wrote, which drops nothing, and of a deferred
    /// block's written cache whose pages were never named, which drops the GPU's write uncopied as
    /// an attached cache's is, and counts among the drops and their bytes
    #[test]
    fn every_unheld_release_is_counted_and_every_written_one_dropped() {
        use reims_vgpu_graphics::wire::RGFX_BLOCK_RELEASE_UNHELD;
        let unheld = RGFX_BLOCK_RELEASE_NO_CLIENT | RGFX_BLOCK_RELEASE_UNHELD;
        let released = |r: &Rig| {
            let done = Arc::new(AtomicBool::new(false));
            let set = Arc::clone(&done);
            r.dec.block_released(
                &r.device,
                BLOCK,
                unheld,
                || (),
                Box::new(move || set.store(true, Ordering::SeqCst)),
                no_raise(),
            );
            done
        };
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(released(&r).load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.unheld_released, counts.unheld, counts.downloads),
            (1, 0, 0),
            "unwritten: counted, nothing dropped"
        );

        let mut r = deferring(8);
        let page = r.page;
        assert_eq!(defer(&mut r, BLOCK, 2 * page), RGFX_STATUS_OK);
        assert!(
            r.dec
                .region
                .write(BLOCK + CLIENTS_OFFSET, &0u32.to_le_bytes())
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        assert!(released(&r).load(Ordering::SeqCst), "at once");
        assert!(copies(&r.p.call_log().since(mark)).is_empty(), "no pages");
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.unheld_released, counts.unheld, counts.unattached),
            (1, 1, 1),
            "a written cache never named: dropped uncopied"
        );
        assert_eq!(counts.unheld_bytes, 2 * page);
    }

    /// Polls `done` for up to 5 s of the host's time: what the releases' pace's thread does.
    fn eventually(mut done: impl FnMut() -> bool) -> bool {
        for _ in 0..2500 {
            if done() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        done()
    }

    /// A burst of releases of written caches (a decoder's process letting its output surfaces'
    /// blocks go together, past the kext's caps) copies them into their pages one at a time
    /// ([`ReleasePace`]): a release asked while another's copy is in flight makes its own only
    /// once that one landed, on the pace's thread, and is answered once its own lands, counted
    /// as paced. A release that copies nothing takes no turn, and is answered at once. Made back
    /// to back, 61 such copies of 12.4 MB kept an RTX 3090 busy for 400 ms, and NVDEC failed
    /// decodes of another session meanwhile
    #[test]
    fn a_burst_of_releases_copies_one_at_a_time() {
        let mut r = cached();
        let page = r.page;
        let (other, unwritten) = (BLOCK + 0x10000, BLOCK + 0x20000);
        assert_eq!(r.pages_cached(other, &[(4, 1)], page, true), RGFX_STATUS_OK);
        assert_eq!(
            r.pages_cached(unwritten, &[(6, 1)], page, true),
            RGFX_STATUS_OK
        );
        let uses = [(BLOCK, 0, true), (other, 0, true), (unwritten, 0, false)];
        use_surfaces(&mut r, 1, 0x101, &uses);
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        let first = release(&r, BLOCK);
        assert_eq!(
            copies(&r.p.call_log().since(mark)).len(),
            1,
            "no other release's copy in flight: copied at once"
        );
        let mark = r.p.call_log().mark();
        let second = release(&r, other);
        let third = release(&r, unwritten);
        assert!(
            third.load(Ordering::SeqCst),
            "nothing to copy: answered at once, behind no turn"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "the second's copy waits for the first's"
        );
        assert!(!second.load(Ordering::SeqCst));

        r.p.world().complete_all(CompleteOn::Caller);
        assert!(first.load(Ordering::SeqCst));
        assert!(
            eventually(|| copies(&r.p.call_log().since(mark)).len() == 1),
            "the second copies once the first landed"
        );
        assert!(!second.load(Ordering::SeqCst), "answered as its copy lands");
        // The pace's thread commits the copy's command buffer after it encodes the copy, which
        // the log shows first: what completes it waits for that commit.
        assert!(
            eventually(|| r.p.world().complete_all(CompleteOn::Caller) > 0),
            "the second's copy committed"
        );
        assert!(second.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!((counts.downloads, counts.paced), (2, 1));
        assert_eq!(r.dec.caches().len(), 0, "each cache goes with its block");
    }

    /// A release waits for its turn at most [`RELEASE_TURN_MOST`] of the platform's clock: past
    /// it, its copy is made beside the one in flight, so its answer comes well within the 10 s
    /// the kext waits for it at a lock of its surface before reading pages the copy may not have
    /// reached
    #[test]
    fn a_release_waits_for_its_turn_at_most_its_bound() {
        let mut r = cached();
        let page = r.page;
        let other = BLOCK + 0x10000;
        assert_eq!(r.pages_cached(other, &[(4, 1)], page, true), RGFX_STATUS_OK);
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, true), (other, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let first = release(&r, BLOCK);
        let mark = r.p.call_log().mark();
        let second = release(&r, other);
        let short = RELEASE_TURN_MOST - std::time::Duration::from_millis(1);
        r.p.virtual_clock().advance(short);
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "within its bound: waits for the first's copy"
        );
        r.p.virtual_clock()
            .advance(std::time::Duration::from_millis(1));
        assert!(
            eventually(|| copies(&r.p.call_log().since(mark)).len() == 1),
            "past it: copied with the first's still in flight"
        );
        // The pace's thread commits the copy's command buffer after it encodes the copy, which
        // the log shows first: what completes it waits for that commit.
        assert!(
            eventually(|| {
                r.p.world().complete_all(CompleteOn::Caller);
                first.load(Ordering::SeqCst) && second.load(Ordering::SeqCst)
            }),
            "each answered as its copy lands"
        );
    }

    /// A release's turn comes once no other's is out and the last release's copy landed as long
    /// ago as its command buffer held the GPU, so the releases' copies take at most half the
    /// GPU's time: at once where no copy was made, or the platform gave no GPU times
    #[test]
    fn a_release_turn_comes_its_copy_s_gpu_time_after_the_last_landed() {
        use std::time::Duration;
        let at = MonoTime::from_nanos;
        assert_eq!(turn_at(0, None, at(5)), TurnAt::Now);
        assert_eq!(turn_at(1, None, at(5)), TurnAt::Later, "a turn out");
        let copy = Landing::new();
        copy.land_timed(Some((1_000_000, 9_000_000)), Duration::ZERO);
        let mut last = LastCopy { copy, landed: None };
        assert_eq!(turn_at(0, Some(&last), at(5)), TurnAt::Later, "in flight");
        last.landed = Some(at(100));
        let gap = 8_000_000;
        assert_eq!(turn_at(0, Some(&last), at(100)), TurnAt::At(at(100 + gap)));
        assert_eq!(turn_at(0, Some(&last), at(100 + gap)), TurnAt::Now);
        assert_eq!(turn_at(1, Some(&last), at(100 + gap)), TurnAt::Later);
        let untimed = Landing::new();
        untimed.land();
        let last = LastCopy {
            copy: untimed,
            landed: Some(at(100)),
        };
        assert_eq!(turn_at(0, Some(&last), at(100)), TurnAt::Now);
    }

    /// A download asked while the cache's last copy into its pages is still in flight on the
    /// transfer queue (the kext stopped waiting for its answer, and a lock asks again) is answered
    /// once that copy lands, not at once over pages the copy has not reached; so is a release of
    /// the block then. A buffer that writes the cache meanwhile waits for the copy on the GPU, so
    /// the copy takes the cache as it was asked
    #[test]
    fn a_download_or_release_behind_a_copy_in_flight_waits_for_it() {
        for second in ["download", "release"] {
            let mut r = cached();
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
            r.p.world().complete_all(CompleteOn::Caller);
            let mark = r.p.call_log().mark();
            let first = download(&r, BLOCK);
            let calls = r.p.call_log().since(mark);
            assert_eq!(copies(&calls).len(), 1, "the first copies");
            let signalled = events(&calls, SIGNAL);
            assert_eq!(signalled.len(), 1, "its copy signals the transfer event");
            assert!(!first.load(Ordering::SeqCst), "in flight");

            let mark = r.p.call_log().mark();
            let then = if second == "download" {
                download(&r, BLOCK)
            } else {
                release(&r, BLOCK)
            };
            assert!(
                copies(&r.p.call_log().since(mark)).is_empty(),
                "{second}: nothing new to copy"
            );
            assert!(
                !then.load(Ordering::SeqCst),
                "{second}: waits for the copy in flight"
            );
            if second == "download" {
                let mark = r.p.call_log().mark();
                use_surfaces(&mut r, 2, 0x200, &[(BLOCK, 0, true)]);
                assert!(
                    events(&r.p.call_log().since(mark), WAIT).contains(&signalled[0]),
                    "a writer waits for the copy on the GPU"
                );
            }
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(first.load(Ordering::SeqCst) && then.load(Ordering::SeqCst));
        }
    }

    /// A download or a release answered [`SLOW_ANSWER`](super::super::SLOW_ANSWER) or more after
    /// it was asked, its copy into the pages that long in flight, is counted as slow (and logged,
    /// with where it waited); one answered sooner is not
    #[test]
    fn a_download_or_release_answered_late_is_counted_slow() {
        let mut r = cached();
        let late = super::super::SLOW_ANSWER;
        for (n, second) in ["download", "release"].into_iter().enumerate() {
            use_surfaces(&mut r, 1, 0x100 + n as u64, &[(BLOCK, 0, true)]);
            r.p.world().complete_all(CompleteOn::Caller);
            let soon = download(&r, BLOCK);
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(soon.load(Ordering::SeqCst));
            assert_eq!(r.dec.slow_answers(), n as u64, "{second}: answered at once");

            // The writer, and the copy of its write into the pages, in flight.
            use_surfaces(&mut r, 1, 0x200 + n as u64, &[(BLOCK, 0, true)]);
            let then = if second == "download" {
                download(&r, BLOCK)
            } else {
                release(&r, BLOCK)
            };
            assert!(!then.load(Ordering::SeqCst), "{second}: its copy in flight");
            r.p.virtual_clock().advance(late);
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(then.load(Ordering::SeqCst));
            assert_eq!(
                r.dec.slow_answers(),
                n as u64 + 1,
                "{second}: answered late"
            );
        }
    }

    /// A slow answer's copy phase is split by its copy's GPU times: the GPU's run of the copy,
    /// and the rest before it (the GPU's wait for the command buffers that used the cache, and the
    /// transfer queue's work before it), with the cache's planes and bytes, how the copy reaches
    /// the pages, and the queues it waited for; with no GPU times from the platform, the phase
    /// stays whole
    #[test]
    fn a_slow_answer_s_copy_phase_is_split_by_its_copy_s_gpu_times() {
        let late = super::super::SLOW_ANSWER;
        let transfer = std::time::Duration::from_millis(30);
        for timed in [true, false] {
            let mut r = cached();
            let length = r.dec.caches().length(BLOCK).unwrap();
            use_surfaces(&mut r, 1, 0x200, &[(BLOCK, 0, true)]);
            let mark = r.p.call_log().mark();
            let answered = download(&r, BLOCK);
            let calls = r.p.call_log().since(mark);
            let commits: Vec<&Call> = calls.iter().filter(|c| c.sel == "commit").collect();
            assert_eq!(commits.len(), 1, "its own copy, on the transfer queue");
            if timed {
                let start = 7_000_000_000;
                let end = start + transfer.as_nanos() as u64;
                assert!(r.p.world().set_gpu_times(commits[0].obj, start, end));
            }
            r.p.virtual_clock().advance(late);
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(answered.load(Ordering::SeqCst));
            let split = r.dec.last_slow_copy().expect("answered late");
            assert_eq!(split.cache, Some((0, length)), "no layout named its planes");
            assert_eq!(
                (split.users, split.copies),
                (Some(1), 1),
                "after queue 1's buffer"
            );
            assert_eq!(split.staged, std::time::Duration::ZERO, "its pages a view");
            match timed {
                true => {
                    assert_eq!(split.transfer, Some(transfer));
                    assert_eq!(split.wait, Some(late - transfer));
                }
                false => assert_eq!((split.transfer, split.wait), (None, None)),
            }
        }
    }

    /// The caches sum the GPU's time in their fills, and in their copies into the pages, as each
    /// copy's command buffer completes with its times: the log's measure of what they cost. The
    /// guest's own buffers count for neither.
    #[test]
    fn the_gpu_s_time_in_the_caches_fills_and_copies_out_is_summed() {
        let ms = 1_000_000;
        // Every buffer committed and not completed takes `took` of the GPU's time.
        let time_all = |r: &Rig, took: u64| {
            for (at, id) in r.p.world().committed().into_iter().enumerate() {
                let start = 1_000 * ms * (at as u64 + 1);
                assert!(r.p.world().set_gpu_times(id, start, start + took));
            }
        };
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x200, &[(BLOCK, 1, true)]);
        time_all(&r, 3 * ms);
        r.p.world().complete_all(CompleteOn::Caller);
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.fill_gpu_ns, counts.out_gpu_ns),
            (1, 3 * ms, 0),
            "the fill's alone"
        );
        let answered = download(&r, BLOCK);
        time_all(&r, 5 * ms);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(answered.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!((counts.fill_gpu_ns, counts.out_gpu_ns), (3 * ms, 5 * ms));
    }

    /// A `SURFACE_PAGES` of a new block over the pages of a released block whose cache is still
    /// to be copied into them (its release waits for a buffer still walked that writes the
    /// cache, as when the kext stopped waiting for its answer and made the new block anyway)
    /// waits for that copy to land before it is carried out: the new block's buffers lie over the
    /// pages, and the copy would land over what they write
    #[test]
    fn a_surface_pages_over_pages_a_release_still_copies_into_waits_for_it() {
        let mut r = cached();
        let page = r.page;
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let writer = queue.command_buffer(ON).unwrap().unwrap();
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &writer, &writes, &NO_REACH)
            .unwrap();
        let released = release(&r, BLOCK);
        assert!(!released.load(Ordering::SeqCst), "behind the writer");
        let other = BLOCK + 0x4000;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            // A decoder of its own, as a lane's is.
            let dec = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            scope.spawn(move || {
                let runs = [RgfxPageRun {
                    address: RAM + page,
                    length: 2 * page,
                }];
                let m = RgfxSurfacePages {
                    header: RgfxMsgHeader {
                        r#type: reims_vgpu_graphics::wire::RGFX_CMD_SURFACE_PAGES,
                        size: size_of::<RgfxSurfacePages>() as u32,
                        seqno: 0,
                    },
                    context: 0,
                    run_count: 1,
                    block_offset: other,
                    block_size: 0x2000,
                    runs_offset: other + 0x1000,
                    length: 2 * page,
                };
                tx.send(dec.surface_pages(&device, &m, &runs, 0)).unwrap();
            });
            assert!(
                rx.recv_timeout(std::time::Duration::from_millis(200))
                    .is_err(),
                "waits for the release's copy"
            );
            (r.dec.surface_caches)
                .finish(&r.device, 1, None, &writer, uses.unwrap(), || {
                    writer.commit(ON)
                })
                .unwrap();
            assert!(!released.load(Ordering::SeqCst), "copied, in flight");
            assert!(
                rx.recv_timeout(std::time::Duration::from_millis(200))
                    .is_err(),
                "waits for the copy to land"
            );
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(released.load(Ordering::SeqCst));
            assert_eq!(
                rx.recv_timeout(std::time::Duration::from_secs(5)),
                Ok(RGFX_STATUS_OK)
            );
        });
    }

    /// A release flagged unheld behind a writer still running is decided as its copy is made, at
    /// the writer's finish: a process that took the surface again meanwhile (the kext counting
    /// it in the header) has the cache copied into the pages before the answer, which its lock
    /// waits for, so it reads the GPU's write; with none taken, nothing is copied
    #[test]
    fn an_unheld_release_copies_where_the_surface_is_taken_again_before_its_copy() {
        use reims_vgpu_graphics::wire::RGFX_BLOCK_RELEASE_UNHELD;
        for taken in [true, false] {
            let mut r = cached();
            let cache = cache_id(&r);
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
            r.p.world().complete_all(CompleteOn::Caller);
            let queue = r.device.new_command_queue().unwrap();
            let writer = queue.command_buffer(ON).unwrap().unwrap();
            let writes = [RgfxOpSurfaceUse {
                flags: RGFX_SURFACE_USE_WRITES,
                ..reading(BLOCK, 0)[0]
            }];
            let (_, uses) = (r.dec.surface_caches)
                .before(&r.device, &writer, &writes, &NO_REACH)
                .unwrap();
            let released = Arc::new(AtomicBool::new(false));
            let set = Arc::clone(&released);
            let mark = r.p.call_log().mark();
            r.dec.block_released(
                &r.device,
                BLOCK,
                RGFX_BLOCK_RELEASE_NO_CLIENT | RGFX_BLOCK_RELEASE_UNHELD,
                || (),
                Box::new(move || set.store(true, Ordering::SeqCst)),
                no_raise(),
            );
            assert!(!released.load(Ordering::SeqCst), "behind the writer");
            if taken {
                assert!(
                    r.dec
                        .region
                        .write(BLOCK + CLIENTS_OFFSET, &1u32.to_le_bytes())
                );
            }
            (r.dec.surface_caches)
                .finish(&r.device, 1, None, &writer, uses.unwrap(), || {
                    writer.commit(ON)
                })
                .unwrap();
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(released.load(Ordering::SeqCst), "answered");
            let copied = copies(&r.p.call_log().since(mark));
            assert_eq!(
                copied.len(),
                usize::from(taken),
                "copied only where taken again"
            );
            assert!(
                copied.iter().all(|&(from, _)| from == cache),
                "out of the cache"
            );
        }
    }

    /// The header's count of a surface's clients lies where the kext writes it
    #[test]
    fn the_clients_offset_is_the_kext_s() {
        let abi = include_str!("../../../../../guest/kext/src/RgfxUserClientABI.hpp");
        let line = format!("kRgfxSurfaceClientsOffset = {CLIENTS_OFFSET},");
        assert!(abi.contains(&line), "the kext's header has no `{line}`");
    }

    /// A block named again over the same pages keeps its cache, filled from the pages again as it
    /// is named, as of the generation in the block's header, once what a buffer wrote of the cache
    /// went into them: the next use of that generation fills nothing more, and one of a newer
    /// generation fills again. One named over other pages, or not cached, loses it, what a buffer
    /// wrote of it going into its pages first, and the new cache over other pages owes its first
    /// fill, which its first use makes. Nothing else is copied
    #[test]
    fn a_block_named_again_keeps_its_cache_filled_from_its_pages() {
        let mut r = cached();
        let page = r.page;
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        // The kext's generation in the header as the block is named again: the use's.
        assert!(
            r.dec
                .region
                .write(BLOCK + CPU_GEN_OFFSET, &1u64.to_le_bytes())
        );
        for (round, out) in [(0, 1), (1, 0)] {
            let mark = r.p.call_log().mark();
            assert_eq!(
                r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
                RGFX_STATUS_OK
            );
            let copied = copies(&r.p.call_log().since(mark));
            assert_eq!(copied.len(), out + 1, "round {round}");
            assert!(
                copied[..out].iter().all(|&(from, _)| from == cache),
                "out of the cache first, round {round}"
            );
            assert_eq!(copied[out].1, cache, "then filled, round {round}");
            assert_eq!(cache_id(&r), cache, "kept, round {round}");
            // The next naming waits for the copies into the pages to land.
            r.p.world().complete_all(CompleteOn::Caller);
        }
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "the generation the naming filled"
        );
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 2, true)]);
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "a newer generation fills again");
        assert_eq!(filled[0].1, cache);
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(BLOCK, &[(3, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        let back = copies(&r.p.call_log().since(mark));
        let other = cache_id(&r);
        assert_ne!(other, cache, "a new cache");
        assert_eq!(
            back.len(),
            1,
            "the old cache copied out, the new one owing its first fill"
        );
        assert_eq!(back[0].0, cache, "the old cache, into its pages");
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 1, true)]);
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(
            filled.len(),
            1,
            "the new cache's first fill, at its first use"
        );
        assert_eq!(filled[0].1, other, "the new cache, filled from its pages");
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        assert_eq!(r.pages(BLOCK, &[(5, 1)], page), RGFX_STATUS_OK);
        let back = copies(&r.p.call_log().since(mark));
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].0, other);
        assert_eq!(r.dec.caches().len(), 0, "not cached");
        r.p.world().complete_all(CompleteOn::Caller);
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.made, counts.made_fills, counts.downloads),
            (2, 4, 3),
            "two made, each filled at its first use, and filled at the two namings; three \
             copies out"
        );
    }

    /// After a recovery of the device a cache holds nothing a buffer wrote: its pages are the
    /// surface. A download asked past the recovery copies nothing out of it, and the cache is
    /// filled again from its pages before it, as of the generation it held, so the next use of
    /// that generation fills nothing more; a write after the recovery is copied out once, as
    /// before. With no recovery, the same download copies the write out, and the later write
    /// takes its early copy, the surface read back
    #[test]
    fn a_recovery_fills_each_cache_again_from_its_pages_and_copies_none_out() {
        for recovered in [false, true] {
            let mut r = cached();
            let cache = cache_id(&r);
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, true)]);
            r.p.world().complete_all(CompleteOn::Caller);
            if recovered {
                r.p.world().recover();
            }
            let mark = r.p.call_log().mark();
            let downloaded = download(&r, BLOCK);
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(
                downloaded.load(Ordering::SeqCst),
                "answered, recovered {recovered}"
            );
            let copied = copies(&r.p.call_log().since(mark));
            assert_eq!(copied.len(), 1, "recovered {recovered}: {copied:?}");
            match recovered {
                true => assert_eq!(copied[0].1, cache, "filled from the pages, none out"),
                false => assert_eq!(copied[0].0, cache, "the write, out of the cache"),
            }
            let mark = r.p.call_log().mark();
            use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(
                copies(&r.p.call_log().since(mark)).is_empty(),
                "the generation the cache holds, recovered {recovered}"
            );
            let mark = r.p.call_log().mark();
            use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 1, true)]);
            r.p.world().complete_all(CompleteOn::Caller);
            let downloaded = download(&r, BLOCK);
            r.p.world().complete_all(CompleteOn::Caller);
            assert!(downloaded.load(Ordering::SeqCst));
            let copied = copies(&r.p.call_log().since(mark));
            assert_eq!(copied.len(), 1, "recovered {recovered}: {copied:?}");
            assert_eq!(copied[0].0, cache, "the later write, out of the cache");
        }
    }

    /// A command buffer begun past a recovery has its cache filled again from its pages before
    /// its use, as of the generation the cache held: one fill, and nothing copied out
    #[test]
    fn a_begin_past_a_recovery_fills_its_cache_before_its_use() {
        let mut r = cached();
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        r.p.world().recover();
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let copied = copies(&r.p.call_log().since(mark));
        assert_eq!(copied.len(), 1, "{copied:?}");
        assert_eq!(copied[0].1, cache, "filled from the pages");
    }

    /// A cache made for the host's video keeps its bytes across a recovery, as the platform
    /// carries it over its own memory: a use past the recovery fills nothing into it, and a
    /// download copies what a buffer wrote of it before the recovery out of it, not its pages
    /// into it
    #[cfg(unix)]
    #[test]
    fn a_recovery_keeps_a_video_caches_bytes_and_copies_its_write_out() {
        use reims_vgpu_graphics::wire::{
            RGFX_STATUS_CACHE, RgfxSurfacePagesLayout, RgfxSurfacePlaneLayout,
        };
        use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
        use reims_vgpu_vulkan::core::testkit::impls::device::DMA_BUF_BUFFER;
        // NV12 as CoreVideo lays it in four pages: luma from 0x20, chroma after its rows.
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 2,
            ..Default::default()
        };
        layout.planes[0] = RgfxSurfacePlaneLayout {
            offset: 0x20,
            bytes_per_row: 512,
            row_bytes: 480,
            rows: 16,
        };
        layout.planes[1] = RgfxSurfacePlaneLayout {
            offset: 0x20 + 16 * 512,
            bytes_per_row: 512,
            row_bytes: 480,
            rows: 8,
        };
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        r.dec.set_dma_buf_caches();
        (r.p.world()).answer_surface_pages(PagesInPlace::No("off the device's alignment".into()));
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_asking(BLOCK, &[(1, 4)], 4 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 4)], 4 * page, true),
            RGFX_STATUS_OK
        );
        assert!(
            r.p.call_log().sels_since(mark).contains(&DMA_BUF_BUFFER),
            "a cache made for the host's video"
        );
        queues(&mut r);
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        r.p.world().recover();

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let copied = copies(&r.p.call_log().since(mark));
        assert!(copied.is_empty(), "nothing filled into it: {copied:?}");

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
        let copied = copies(&r.p.call_log().since(mark));
        assert!(!copied.is_empty(), "the write copied out");
        assert!(
            copied
                .iter()
                .all(|&(from, to)| from == cache && to != cache),
            "out of the cache alone: {copied:?}"
        );
    }

    /// A block named again over the same pages while a command buffer begun and not finished uses
    /// its cache is filled in that buffer's finish, as a use's fill is: the buffer reads what the
    /// cache held
    #[test]
    fn a_block_named_again_behind_a_walk_is_filled_in_its_finish() {
        let mut r = cached();
        let page = r.page;
        let cache = cache_id(&r);
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let reader = queue.command_buffer(ON).unwrap().unwrap();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 0), &NO_REACH)
            .unwrap();
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "filled under the walk"
        );
        drop(uses);
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "made in the finish");
        assert_eq!(filled[0].1, cache);
        assert_eq!(r.dec.caches().counts().cpu_waits, 0);
    }

    /// A use of `block` at generation `cpu_gen` that only reads it.
    pub(crate) fn reading(block_offset: u64, cpu_gen: u64) -> [RgfxOpSurfaceUse; 1] {
        [RgfxOpSurfaceUse {
            block_offset,
            cpu_gen,
            flags: 0,
            reserved_14: 0,
        }]
    }

    /// The transfer queue is made with the first command queue, once, and unshared: a present of
    /// a surface waits for its fill. The read-back queue is made with it, plain, and the queue of
    /// the long copies' later rounds, unshared. The fills make no queue
    #[test]
    fn the_transfer_queue_is_made_unshared_with_the_first_queue() {
        use reims_vgpu_vulkan::core::testkit::impls::device::UNSHARED_QUEUE;
        let mut r = cached();
        let (unshared, plain) = (
            r.p.call_log().count(UNSHARED_QUEUE),
            r.p.call_log().count("newCommandQueue"),
        );
        assert_eq!(
            (unshared, plain),
            (2, 3),
            "made with queue 1, beside queues 1 and 2 and the read-back queue, with the rounds' queue"
        );
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1, "a fill");
        r.p.world().complete_all(CompleteOn::Caller);
        use_surfaces(&mut r, 2, 0x101, &[(BLOCK, 2, false)]);
        assert_eq!(
            copies(&r.p.call_log().since(mark)).len(),
            2,
            "a second fill"
        );
        assert_eq!(r.p.call_log().count(UNSHARED_QUEUE), unshared);
        assert_eq!(r.p.call_log().count("newCommandQueue"), plain);
    }

    /// A queue's end event is made with the queue, so its first command buffer that uses a cache
    /// makes no event as it fills the cache and signals the end event; at the queue's destroy, the
    /// end event goes where no cache names the queue, and stays where one does, for the cache's
    /// next copy, which waits for the queue's last buffer that used it
    #[test]
    fn a_queues_end_event_is_made_with_it_and_its_first_buffer_makes_none() {
        let mut r = cached();
        let end = |r: &Rig, queue: u64| {
            (r.dec.caches().ends.get(&queue)).map(|(event, _)| Arg::obj(event).as_obj().unwrap().0)
        };
        let one = end(&r, 1).expect("queue 1's end event, made with it");
        assert!(end(&r, 2).is_some(), "queue 2's");
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls).len(), 1, "a fill");
        assert!(
            events(&calls, SIGNAL).contains(&(one, 1)),
            "its end event signalled"
        );
        assert!(
            !calls
                .iter()
                .any(|c| c.sel == "newEvent" || c.sel == "newSharedEvent"),
            "no event made at the buffer"
        );
        for queue in [1, 2] {
            let destroy = RgfxObjectDestroy {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_OBJECT_DESTROY,
                    size: size_of::<RgfxObjectDestroy>() as u32,
                    seqno: 0,
                },
                obj_id: queue,
            };
            assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        }
        assert_eq!(end(&r, 1), Some(one), "signalled: kept");
        assert_eq!(end(&r, 2), None, "never signalled: let go of");
    }

    /// A gone queue's end event goes once no cache names it: at the queue's end where every
    /// cache it used was copied since, else at a later queue's make or end, once the cache's copy
    /// or its release names it no more. Kept until the device's reset, one piled up for each
    /// queue that ever used a cache, as processes came and went
    #[test]
    fn a_gone_queues_end_event_goes_once_no_cache_names_it() {
        let mut r = cached();
        let has_end = |r: &Rig, queue: u64| r.dec.caches().ends.contains_key(&queue);
        let destroy = |r: &mut Rig, obj_id: u64| {
            let destroy = RgfxObjectDestroy {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_OBJECT_DESTROY,
                    size: size_of::<RgfxObjectDestroy>() as u32,
                    seqno: 0,
                },
                obj_id,
            };
            assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        };
        // Queue 1 writes the cache, which a download then copies: no cache names queue 1.
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let downloaded = download(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
        destroy(&mut r, 1);
        assert!(!has_end(&r, 1), "named by no cache: let go of at its end");
        // Queue 2 reads the cache, which names it still at its end, for its next copy.
        use_surfaces(&mut r, 2, 0x101, &[(BLOCK, 0, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        destroy(&mut r, 2);
        assert!(has_end(&r, 2), "named by the cache: kept");
        // The block's release lets the cache go; the next queue's make looks again.
        let released = release(&r, BLOCK);
        assert!(released.load(Ordering::SeqCst));
        assert!(has_end(&r, 2), "not looked at again yet");
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_QUEUE_CREATE,
                size: size_of::<RgfxQueueCreate>() as u32,
                seqno: 0,
            },
            obj_id: 3,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(r.dec.decode(&r.device, queue.as_bytes()).unwrap(), Ok(()));
        assert!(!has_end(&r, 2), "let go of at queue 3's make");
        assert!(has_end(&r, 3), "queue 3's own, made with it");
    }

    /// The id of the block's cache's event, which the command buffers that follow a deferred copy
    /// of it wait on.
    fn event_id(r: &Rig) -> u64 {
        let caches = r.dec.caches();
        let event = caches.by_block[&BLOCK]
            .event
            .as_ref()
            .expect("the cache's event");
        Arg::obj(event).as_obj().unwrap().0
    }

    /// A fill of a cache follows every command buffer begun and not finished that uses it, and
    /// is made once the last of them has finished, as one made after their whole use under one
    /// lock would be (docs/graphics-kext/design.md, "What a walk sees"), in that buffer's finish:
    /// the buffer that asked it is begun at once and waits for it on the GPU, on the cache's
    /// event, which the fill's command buffer signals.
    #[test]
    fn a_fill_follows_the_buffers_using_the_cache() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let reader = queue.command_buffer(ON).unwrap().unwrap();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 1), &NO_REACH)
            .unwrap();
        assert!(uses.is_some(), "counted among its users");
        let filler = queue.command_buffer(ON).unwrap().unwrap();
        let mark = r.p.call_log().mark();
        let (waits, filling) = (r.dec.surface_caches)
            .before(&r.device, &filler, &reading(BLOCK, 2), &NO_REACH)
            .unwrap();
        assert!(waits, "waits for the fill");
        assert!(filling.is_some());
        let event = event_id(&r);
        let calls = r.p.call_log().since(mark);
        assert!(
            copies(&calls).is_empty(),
            "filled under a buffer using the cache"
        );
        assert_eq!(events(&calls, WAIT), [(event, 1)], "the fill, on the GPU");
        assert_eq!(r.dec.caches().counts().cpu_waits, 0);
        let mark = r.p.call_log().mark();
        drop(uses);
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls).len(), 1, "filled once its user finished");
        assert!(
            events(&calls, SIGNAL).contains(&(event, 1)),
            "the fill signals the buffers that follow it"
        );
        assert_eq!(r.dec.caches().counts().fills_deferred, 1);
    }

    /// The wait the ledger measured (R048, R197b): a buffer of one queue whose walk is long holds
    /// a cache, and another queue's buffer that needs the cache filled is begun. That begin waits
    /// on the CPU for nothing, whether the long walk reads the cache or writes it: its fill is
    /// asked, the buffer waits for it on the GPU, and the fill is made in the long walk's finish,
    /// after its commit, waiting on the GPU for its end. A third buffer of the newer generation,
    /// begun meanwhile, takes the same fill.
    #[test]
    fn a_begin_waits_on_the_cpu_for_no_other_queue_s_long_walk() {
        for writes in [false, true] {
            let mut r = cached();
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
            r.p.world().complete_all(CompleteOn::Caller);
            let (long_queue, other_queue) = (
                r.device.new_command_queue().unwrap(),
                r.device.new_command_queue().unwrap(),
            );
            let long = long_queue.command_buffer(ON).unwrap().unwrap();
            let use_of = [RgfxOpSurfaceUse {
                flags: if writes { RGFX_SURFACE_USE_WRITES } else { 0 },
                ..reading(BLOCK, 1)[0]
            }];
            let (_, walking) = (r.dec.surface_caches)
                .before(&r.device, &long, &use_of, &NO_REACH)
                .unwrap();
            let caches = Arc::clone(&r.dec.surface_caches);
            let (asking, taking) = (
                other_queue.command_buffer(ON).unwrap().unwrap(),
                other_queue.command_buffer(ON).unwrap().unwrap(),
            );
            let mark = r.p.call_log().mark();
            let (begun_at_once, asked, taken) = std::thread::scope(|scope| {
                let begin = scope.spawn(|| {
                    let asked = caches.before(&r.device, &asking, &reading(BLOCK, 2), &NO_REACH);
                    let taken = caches.before(&r.device, &taking, &reading(BLOCK, 2), &NO_REACH);
                    (asked.map_err(|_| ()), taken.map_err(|_| ()))
                });
                let at_once = crate::graphics::tests::eventually(|| begin.is_finished());
                // The long walk ends: its commit, then its finish.
                (r.dec.surface_caches)
                    .finish(&r.device, 1, None, &long, walking.unwrap(), || {
                        long.commit(ON)
                    })
                    .unwrap();
                let (asked, taken) = begin.join().unwrap();
                (at_once, asked.unwrap(), taken.unwrap())
            });
            let counts = r.dec.caches().counts();
            assert!(
                begun_at_once,
                "a begin waited for another queue's walk ({writes})"
            );
            assert_eq!(counts.cpu_waits, 0, "waits on the CPU ({writes})");
            assert!(asked.0 && taken.0, "both wait for the fill on the GPU");
            assert_eq!(counts.fills_deferred, 1, "one fill for both");
            let event = event_id(&r);
            let calls = r.p.call_log().since(mark);
            assert_eq!(
                events(&calls, WAIT)
                    .iter()
                    .filter(|&&e| e == (event, 1))
                    .count(),
                2,
                "both buffers wait for the fill"
            );
            // The fill comes after the long walk's commit, and waits for its end on the GPU.
            let commit = calls.iter().position(|c| c.sel == "commit").unwrap();
            let copied = calls.iter().position(|c| c.sel == COPY).unwrap();
            assert!(commit < copied, "filled before the long walk's commit");
            let end = events(&calls, SIGNAL)[0];
            assert!(
                events(&calls[commit..], WAIT).contains(&end),
                "the fill waits for the long walk's end"
            );
            drop((asked, taken));
        }
    }

    /// A present's fill of a cache a command buffer begun and not finished uses is asked where
    /// the present is, waiting for nothing there: the present gets a wait that is done once the
    /// fill, made in that buffer's finish, has finished, and the hook is told then
    #[test]
    fn a_present_s_fill_behind_a_walk_is_made_in_its_finish() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let told = Arc::new(AtomicU64::new(0));
        let tell = Arc::clone(&told);
        r.dec.on_fill_done(Arc::new(move || {
            tell.fetch_add(1, Ordering::SeqCst);
        }));
        let queue = r.device.new_command_queue().unwrap();
        let reader = queue.command_buffer(ON).unwrap().unwrap();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 1), &NO_REACH)
            .unwrap();
        let mark = r.p.call_log().mark();
        let wait = (r.dec.surface_caches)
            .fill_now(&r.device, BLOCK, 2)
            .unwrap()
            .expect("a wait for the fill");
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        assert!(!wait.done(), "done before its fill was made");
        drop(uses);
        assert_eq!(
            copies(&r.p.call_log().since(mark)).len(),
            1,
            "made in the finish"
        );
        assert!(!wait.done(), "done before the GPU ran it");
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(wait.done());
        assert_eq!(told.load(Ordering::SeqCst), 1, "the hook was told once");
        assert_eq!(r.dec.caches().counts().cpu_waits, 0);
    }

    /// A buffer begun while a download waits for a writer of the cache waits for nothing where it
    /// only reads the cache, on the CPU or on the GPU; one whose use may write it waits for the
    /// download on the GPU, so the download copies the first writer's write and not its own, and
    /// its write is still the cache's for the next download, which copies it
    #[test]
    fn a_begin_behind_a_download_waits_on_the_gpu_only_where_it_writes() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let writes = |generation| {
            [RgfxOpSurfaceUse {
                flags: RGFX_SURFACE_USE_WRITES,
                ..reading(BLOCK, generation)[0]
            }]
        };
        let first = queue.command_buffer(ON).unwrap().unwrap();
        let (_, first_uses) = (r.dec.surface_caches)
            .before(&r.device, &first, &writes(1), &NO_REACH)
            .unwrap();
        let downloaded = download(&r, BLOCK);
        let (reader, writer) = (
            queue.command_buffer(ON).unwrap().unwrap(),
            queue.command_buffer(ON).unwrap().unwrap(),
        );
        let mark = r.p.call_log().mark();
        let (reads, read_uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 1), &NO_REACH)
            .unwrap();
        assert!(!reads, "a reader waits for the download");
        assert!(events(&r.p.call_log().since(mark), WAIT).is_empty());
        let (written, write_uses) = (r.dec.surface_caches)
            .before(&r.device, &writer, &writes(1), &NO_REACH)
            .unwrap();
        assert!(written, "a writer waits for the download");
        let event = event_id(&r);
        assert_eq!(events(&r.p.call_log().since(mark), WAIT), [(event, 1)]);
        assert_eq!(r.dec.caches().counts().cpu_waits, 0);
        // The first writer ends: the download is made, signalling the writer behind it.
        let mark = r.p.call_log().mark();
        (r.dec.surface_caches)
            .finish(&r.device, 1, None, &first, first_uses.unwrap(), || {
                first.commit(ON)
            })
            .unwrap();
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls).len(), 1, "the download's copy");
        assert!(events(&calls, SIGNAL).contains(&(event, 1)));
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
        // The second writer's write was kept apart from the download, and reaches the pages: by
        // an early copy behind it (the surface reads back since the download) or by the next
        // download.
        let mark = r.p.call_log().mark();
        drop(read_uses);
        (r.dec.surface_caches)
            .finish(&r.device, 1, None, &writer, write_uses.unwrap(), || {
                writer.commit(ON)
            })
            .unwrap();
        let again = download(&r, BLOCK);
        let copied = copies(&r.p.call_log().since(mark));
        assert_eq!(copied.len(), 1, "the second write copied out once");
        assert_eq!(copied[0].0, cache_id(&r), "out of the cache");
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(again.load(Ordering::SeqCst));
    }

    /// A buffer that waits on the GPU for a deferred copy of one cache, and is finished before
    /// that copy is made, stays among the users of every cache it used until it is: a copy of
    /// another of its caches asked behind it is made after the copy it waits for. Made at its
    /// finish, that copy would go first on the transfer queue and wait there for the buffer's
    /// end, and so for the copy behind it on that queue, and neither would run. Nor does it take
    /// an early copy of a surface that reads back, which would go first on the read-back queue:
    /// the download copies its write out
    #[test]
    fn a_copy_behind_a_buffer_waiting_for_a_copy_is_made_after_that_copy() {
        let mut r = cached();
        let other = BLOCK + 0x10000;
        let page = r.page;
        assert_eq!(r.pages_cached(other, &[(4, 1)], page, true), RGFX_STATUS_OK);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false), (other, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        // The other block's surface reads back: a download copied its write.
        let read = download(&r, other);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(read.load(Ordering::SeqCst));
        let (long_queue, queue) = (
            r.device.new_command_queue().unwrap(),
            r.device.new_command_queue().unwrap(),
        );
        // A long walk reads the block's cache.
        let long = long_queue.command_buffer(ON).unwrap().unwrap();
        let (_, walking) = (r.dec.surface_caches)
            .before(&r.device, &long, &reading(BLOCK, 1), &NO_REACH)
            .unwrap();
        // A buffer reads a newer generation of it, whose fill waits for the long walk, and writes
        // the other block's cache, whose download is asked behind it.
        let buffer = queue.command_buffer(ON).unwrap().unwrap();
        let uses = [
            reading(BLOCK, 2)[0],
            RgfxOpSurfaceUse {
                flags: RGFX_SURFACE_USE_WRITES,
                ..reading(other, 0)[0]
            },
        ];
        let (waits, using) = (r.dec.surface_caches)
            .before(&r.device, &buffer, &uses, &NO_REACH)
            .unwrap();
        assert!(waits, "waits for the fill");
        let downloaded = download(&r, other);
        let mark = r.p.call_log().mark();
        (r.dec.surface_caches)
            .finish(&r.device, 2, None, &buffer, using.unwrap(), || {
                buffer.commit(ON)
            })
            .unwrap();
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "a copy (the download, or an early copy) was made ahead of the fill the buffer waits \
             for"
        );
        (r.dec.surface_caches)
            .finish(&r.device, 1, None, &long, walking.unwrap(), || {
                long.commit(ON)
            })
            .unwrap();
        let (cache, other_cache) = {
            let caches = r.dec.caches();
            let id = |block| Arg::obj(caches.buffer(block).unwrap()).as_obj().unwrap().0;
            (id(BLOCK), id(other))
        };
        let copied = copies(&r.p.call_log().since(mark));
        assert_eq!(copied.len(), 2, "the fill, then the download");
        assert_eq!(copied[0].1, cache, "the fill first");
        assert_eq!(copied[1].0, other_cache, "then the download");
        let counts = r.dec.caches().counts();
        assert_eq!((counts.cpu_waits, counts.early), (0, 0));
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
    }

    /// A buffer that uses a device cache is answered `CB_SUBMITTED` at its doorbell, before its
    /// queue's thread takes it, where it would get it at its take: its cache's last fill is done,
    /// it needs no fill, and no copy asked of the cache is one it follows (R184, R224: it was
    /// refused for using a cache at all). Not while the cache owes its first fill, nor while that
    /// fill runs, nor where the buffer's generation is newer than the cache's, nor for a writer
    /// behind a download that waits for another writer, which a reader is not behind; nor while
    /// the caches' lock is busy.
    #[test]
    fn a_buffer_using_a_cache_is_answered_at_its_doorbell_where_it_waits_for_no_copy() {
        let mut r = cached();
        let answered = |r: &Rig, message: &[u8]| {
            let yes = (r.dec.decoders()).answer_at_doorbell(0, message, |_| true);
            // What the answer took, let go of, as a begin would take it.
            let took = r
                .dec
                .queue_counts(1)
                .unwrap()
                .answered
                .lock()
                .take()
                .is_some();
            assert_eq!(took, yes, "kept on its queue where answered");
            yes
        };
        let reads = |cb, generation| surfaces_message(1, cb, &[(BLOCK, generation, false)], true);
        let writes = |cb, generation| surfaces_message(1, cb, &[(BLOCK, generation, true)], true);
        assert!(!answered(&r, &reads(0x300, 0)), "the first fill owed");
        // Its begin makes the fill.
        assert_eq!(r.dec.decode(&r.device, &reads(0x300, 0)).unwrap(), Ok(()));
        assert!(!answered(&r, &reads(0x2ff, 0)), "the first fill runs");
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(
            answered(&r, &reads(0x301, 0)),
            "a reader of the cache's generation"
        );
        assert!(answered(&r, &writes(0x302, 0)), "a writer of it");
        assert!(
            !answered(&r, &reads(0x303, 1)),
            "a newer generation, which fills"
        );
        // A writer begun, and a download asked behind it.
        let queue = r.device.new_command_queue().unwrap();
        let writer = queue.command_buffer(ON).unwrap().unwrap();
        let use_of = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &writer, &use_of, &NO_REACH)
            .unwrap();
        let downloaded = download(&r, BLOCK);
        assert!(
            !answered(&r, &writes(0x304, 0)),
            "a writer behind the download"
        );
        assert!(answered(&r, &reads(0x305, 0)), "a reader is not behind it");
        {
            let _held = r.dec.caches();
            assert!(!answered(&r, &reads(0x306, 0)), "the caches' lock busy");
        }
        (r.dec.surface_caches)
            .finish(&r.device, 1, None, &writer, uses.unwrap(), || {
                writer.commit(ON)
            })
            .unwrap();
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
        assert!(
            answered(&r, &writes(0x307, 0)),
            "the download made and done"
        );
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.doorbell_free, counts.doorbell_waits),
            (4, 4),
            "the looks with the lock free"
        );
    }

    /// A download and a release asked while a command buffer that may write the cache is begun
    /// and not finished are not waited for where they are asked: each is made, in the order
    /// asked, in that buffer's finish, after its commit, and a buffer begun meanwhile that only
    /// reads the cache waits for neither. Here the download copies the buffer's write out, and
    /// the release then has nothing more to copy: the cache goes, and the release is answered as
    /// the download's copy lands
    #[test]
    fn a_copy_out_of_a_cache_is_made_as_its_writers_finish() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let writer = queue.command_buffer(ON).unwrap().unwrap();
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 1)[0]
        }];
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &writer, &writes, &NO_REACH)
            .unwrap();
        let downloaded = Arc::new(AtomicBool::new(false));
        let released = Arc::new(AtomicBool::new(false));
        let mark = r.p.call_log().mark();
        let set = Arc::clone(&downloaded);
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        let set = Arc::clone(&released);
        r.dec.block_released(
            &r.device,
            BLOCK,
            0,
            || (),
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "copied while the writer is begun"
        );
        assert!(!downloaded.load(Ordering::SeqCst) && !released.load(Ordering::SeqCst));
        let later = queue.command_buffer(ON).unwrap().unwrap();
        let (waits, reading_uses) = (r.dec.surface_caches)
            .before(&r.device, &later, &reading(BLOCK, 1), &NO_REACH)
            .unwrap();
        assert!(
            !waits && reading_uses.is_some(),
            "begun before the copies were made"
        );
        (r.dec.surface_caches)
            .finish(&r.device, 1, Some(&queue), &writer, uses.unwrap(), || {
                writer.commit(ON)
            })
            .unwrap();
        drop(reading_uses);
        let calls = r.p.call_log().since(mark);
        let commit = calls.iter().position(|c| c.sel == "commit").unwrap();
        let copied = calls.iter().position(|c| c.sel == COPY).unwrap();
        assert!(commit < copied, "copied after the writer's commit");
        assert_eq!(copies(&calls).len(), 1, "the download's copy alone");
        assert!(
            !released.load(Ordering::SeqCst),
            "nothing more to copy: answered as the download's copy lands"
        );
        assert_eq!(r.dec.caches().len(), 0);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst) && released.load(Ordering::SeqCst));
    }

    /// A command buffer's commit is made with the caches' lock let go: while the platform's
    /// commit call takes, another buffer that uses the cache is begun and the doorbell's look at
    /// the caches is answered; a download asked meanwhile, behind the committing buffer's write,
    /// is still made after the commit, and so is a fill asked at another begin, which waits for
    /// nothing there, as the buffer counts among the cache's users until its commit returns
    #[test]
    fn a_commit_is_made_with_the_caches_lock_let_go() {
        let mut r = cached();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let writer = queue.command_buffer(ON).unwrap().unwrap();
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 1)[0]
        }];
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &writer, &writes, &NO_REACH)
            .unwrap();
        let caches = Arc::clone(&r.dec.surface_caches);
        let reader = queue.command_buffer(ON).unwrap().unwrap();
        let filler = queue.command_buffer(ON).unwrap().unwrap();
        let mark = r.p.call_log().mark();
        let (in_commit, committing) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let (go, wait_go) = std::sync::mpsc::channel::<()>();
            let finish = scope.spawn(|| {
                let writer = &writer;
                caches
                    .finish(&r.device, 1, None, writer, uses.unwrap(), move || {
                        in_commit.send(()).unwrap();
                        let _ = wait_go.recv();
                        writer.commit(ON)
                    })
                    .map_err(|_| ())
            });
            committing.recv().unwrap();
            let begin = scope.spawn(|| {
                (caches.before(&r.device, &reader, &reading(BLOCK, 1), &NO_REACH))
                    .map(|(_, uses)| uses.is_some())
                    .map_err(|_| ())
            });
            // The writer's commit is held until `go`: a begin that waited for it never ends here.
            assert!(
                crate::graphics::tests::eventually(|| begin.is_finished()),
                "a begin waited for another buffer's commit"
            );
            assert_eq!(begin.join().unwrap(), Ok(true));
            assert!(
                caches
                    .waits_for_nothing(reading(BLOCK, 1).into_iter())
                    .is_some(),
                "the doorbell's look found the caches' lock held"
            );
            let downloaded = download(&r, BLOCK);
            let fill = scope.spawn(|| {
                (caches.before(&r.device, &filler, &reading(BLOCK, 2), &NO_REACH))
                    .map(|_| ())
                    .map_err(|_| ())
            });
            assert!(
                crate::graphics::tests::eventually(|| fill.is_finished()),
                "a begin waited for another buffer's commit"
            );
            assert!(
                !downloaded.load(Ordering::SeqCst),
                "downloaded before the commit"
            );
            assert!(
                copies(&r.p.call_log().since(mark)).is_empty(),
                "copied while the writer commits"
            );
            go.send(()).unwrap();
            assert!(finish.join().unwrap().is_ok());
            assert!(fill.join().unwrap().is_ok());
        });
        let calls = r.p.call_log().since(mark);
        let commit = calls.iter().position(|c| c.sel == "commit").unwrap();
        let copied = calls.iter().position(|c| c.sel == COPY).unwrap();
        assert!(commit < copied, "copied after the writer's commit");
        assert_eq!(
            copies(&calls).len(),
            2,
            "the download's copy and the fill's"
        );
    }

    /// A device of the host's write over a cache's pages has the cache's next use fill it again,
    /// though of the generation it holds, and once; a write beside them does nothing. A cache a
    /// buffer wrote is not copied over such a write, at a download or at a release
    #[test]
    fn a_host_devices_write_over_the_pages_refills_the_cache_and_is_not_overwritten() {
        let mut r = cached();
        let page = r.page;
        let cache = cache_id(&r);
        // The block's surface is guest pages 1 and 2.
        let first = r.ram.host_addr(RAM + page).unwrap().addr().to_u64();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        device_writes::wrote(&[first - page..first, first + 2 * page..first + 3 * page]);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "beside the pages"
        );

        // Every run lies in the rig's own RAM: the watchers are the process's, and a run past
        // it would mark the caches of other tests running beside this one written.
        device_writes::wrote(&[
            first + page + 8..first + page + 16,
            first + 5 * page..first + 7 * page,
        ]);
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        let mark = r.p.call_log().mark();
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        assert!(done.load(Ordering::SeqCst), "answered at once");
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "the cache is not copied over the host's write"
        );
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 1, false)]);
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "filled again, of the same generation");
        assert_eq!(filled[0].1, cache);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 1, true)]);
        assert!(copies(&r.p.call_log().since(mark)).is_empty(), "once");

        device_writes::wrote(&[first..first + 1, first + 5 * page..first + 7 * page]);
        let released = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&released);
        let mark = r.p.call_log().mark();
        r.dec.block_released(
            &r.device,
            BLOCK,
            0,
            || (),
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        assert!(released.load(Ordering::SeqCst), "done at once");
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.downloads, counts.host_writes),
            (2, 0, 3),
            "generation 1's, the first, and the host's write's"
        );
    }

    /// A buffer's write that a read-write CPU lock waited for is in the pages before the newer
    /// generation's fill: the lock's download copies it out of the cache, and the fill, after it
    /// on the transfer queue, copies the pages and the CPU's writes back in. A write the kext did
    /// not download before the lock (a commit racing the lock on another thread) is filled over,
    /// the CPU's writes winning, and the cache, still written, is copied out at its next download.
    /// Two writes come before the first download, so the block does not read back: one that does
    /// takes the raced write's early copy, which the fill waits for
    /// (`a_read_back_queue_s_copy_in_flight_holds_the_next_writer`)
    #[test]
    fn a_newer_generation_fills_after_the_download_of_a_write() {
        let mut r = cached();
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x0ff, &[(BLOCK, 0, true)]);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        let copied = copies(&r.p.call_log().since(mark));
        assert_eq!(copied.len(), 2, "{copied:?}");
        let pages = copied[0].1;
        assert_eq!(
            copied,
            [(cache, pages), (pages, cache)],
            "the download, then the fill"
        );
        // A write at generation 1, then a buffer of generation 2 with no download between.
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 1, true)]);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 2, false)]);
        assert_eq!(
            copies(&r.p.call_log().since(mark)),
            [(pages, cache)],
            "filled over"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
        assert_eq!(
            copies(&r.p.call_log().since(mark)),
            [(cache, pages)],
            "still written"
        );
    }

    /// A copy out of a cache that waited for a writer begun before it is not made where the CPU's
    /// generation moved past the cache's meanwhile: the kext's read-write lock gave up waiting for
    /// its answer (2 s), moved the generation and let the CPU write the pages, which the copy
    /// would land over. The download and the release made at the writer's finish copy nothing,
    /// and are answered; the next use of the newer generation fills the cache from the pages. One
    /// whose generation did not move copies, as before
    #[test]
    fn a_copy_out_after_the_cpu_s_generation_moved_copies_nothing() {
        let mut r = cached();
        let cache = cache_id(&r);
        let at = BLOCK + CPU_GEN_OFFSET;
        let set_gen = |r: &Rig, generation: u64| {
            assert!(r.dec.region.write(at, &generation.to_le_bytes()));
        };
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        // A writer of generation 0, begun and not finished (its walk held up, past the kext's
        // wait for the download's answer).
        let begin_writer = |r: &Rig| {
            let queue = r.device.new_command_queue().unwrap();
            let writer = queue.command_buffer(ON).unwrap().unwrap();
            let writes = [RgfxOpSurfaceUse {
                flags: RGFX_SURFACE_USE_WRITES,
                ..reading(BLOCK, 0)[0]
            }];
            let (_, uses) = (r.dec.surface_caches)
                .before(&r.device, &writer, &writes, &NO_REACH)
                .unwrap();
            (writer, uses.unwrap())
        };
        let (writer, uses) = begin_writer(&r);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        // The lock gives up, moves the generation, and the CPU writes the pages; then the writer
        // finishes.
        set_gen(&r, 1);
        (r.dec.surface_caches)
            .finish(&r.device, 1, None, &writer, uses, || writer.commit(ON))
            .unwrap();
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst), "answered");
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "the download copied over the CPU's writes"
        );
        assert_eq!(r.dec.caches().counts().behind, 1);
        // The next use, of generation 1, fills the cache from the pages.
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, true)]);
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1);
        assert_eq!(filled[0].1, cache, "into the cache");
        r.p.world().complete_all(CompleteOn::Caller);
        // A release behind a writer, the generation moved meanwhile: nothing is copied.
        let (writer, uses) = begin_writer(&r);
        let mark = r.p.call_log().mark();
        let released = release(&r, BLOCK);
        set_gen(&r, 2);
        (r.dec.surface_caches)
            .finish(&r.device, 1, None, &writer, uses, || writer.commit(ON))
            .unwrap();
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(released.load(Ordering::SeqCst), "answered");
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "the release copied over the CPU's writes"
        );
        assert_eq!(r.dec.caches().counts().behind, 2);
        assert_eq!(r.dec.caches().len(), 0, "the cache went");
    }

    /// The control of [`a_copy_out_after_the_cpu_s_generation_moved_copies_nothing`]: a download
    /// behind a writer, the CPU's generation in the block's header still the cache's, copies the
    /// cache into the pages at the writer's finish
    #[test]
    fn a_copy_out_of_the_cache_s_generation_copies() {
        let mut r = cached();
        let cache = cache_id(&r);
        assert!(
            r.dec
                .region
                .write(BLOCK + CPU_GEN_OFFSET, &1u64.to_le_bytes())
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let queue = r.device.new_command_queue().unwrap();
        let writer = queue.command_buffer(ON).unwrap().unwrap();
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 1)[0]
        }];
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &writer, &writes, &NO_REACH)
            .unwrap();
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        (r.dec.surface_caches)
            .finish(&r.device, 1, None, &writer, uses.unwrap(), || {
                writer.commit(ON)
            })
            .unwrap();
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(downloaded.load(Ordering::SeqCst));
        let copied = copies(&r.p.call_log().since(mark));
        assert_eq!(copied.len(), 1);
        assert_eq!(copied[0].0, cache, "out of the cache");
        assert_eq!(r.dec.caches().counts().behind, 0);
    }

    /// The CPU generation's place in a cached block's header is the kext's
    #[test]
    fn the_cpu_generation_s_offset_is_the_kext_s() {
        let abi = include_str!("../../../../../guest/kext/src/RgfxUserClientABI.hpp");
        let line = format!("kRgfxSurfaceCpuGenOffset = {CPU_GEN_OFFSET},");
        assert!(abi.contains(&line), "the kext's header has no `{line}`");
    }

    /// The guest pages of a surface by runs: scattered and out of order, (page, pages) of the
    /// rig's RAM, as the guest's are.
    const SCATTERED: [(u64, u64); 3] = [(5, 1), (1, 2), (0, 1)];

    /// A rig on a device that copies the guest's RAM by its runs, its RAM holding a pattern
    /// (each byte its own), whose block at [`BLOCK`] is [`SCATTERED`]'s four pages of a surface,
    /// marked cached, with command queues 1 and 2.
    fn cached_by_runs() -> Rig {
        let mut r = rig(8);
        let page = r.page;
        r.p.world().copy_guest_ram(true);
        let pattern: Vec<u8> = (0..8 * page).map(|i| (i * 7 + i / page) as u8).collect();
        let at = r.ram.host_addr(RAM).unwrap();
        // SAFETY: the rig's RAM, 8 pages from `at`, which nothing else uses now.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), at.as_ptr::<u8>(), pattern.len())
        };
        assert_eq!(
            r.pages_cached(BLOCK, &SCATTERED, 4 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        r
    }

    /// The runs each call to `sel` in `calls` copies by, its argument `at`.
    fn copied_runs(calls: &[Call], sel: &str, at: usize) -> Vec<Vec<Range<u64>>> {
        (calls.iter())
            .filter(|c| c.sel == sel)
            .map(|c| match &c.args[at] {
                Arg::U64s(ends) => ends.chunks(2).map(|e| e[0]..e[1]).collect(),
                other => panic!("runs logged as {other:?}"),
            })
            .collect()
    }

    /// The bytes at `runs`, host addresses, in order.
    fn gathered(runs: &[Range<u64>]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for run in runs {
            // SAFETY: the rig's RAM, which the runs lie in, mapped while the rig lives.
            let at = std::ptr::with_exposed_provenance::<u8>(run.start.to_usize());
            bytes.extend_from_slice(unsafe {
                std::slice::from_raw_parts(at, (run.end - run.start).to_usize())
            });
        }
        bytes
    }

    /// Writes `bytes` at `runs`, host addresses, in order.
    fn scatter(runs: &[Range<u64>], bytes: &[u8]) {
        let mut from = 0;
        for run in runs {
            let n = (run.end - run.start).to_usize();
            // SAFETY: the rig's RAM, which the runs lie in, mapped while the rig lives and used
            // by nothing else now.
            unsafe {
                let at = std::ptr::with_exposed_provenance_mut::<u8>(run.start.to_usize());
                std::ptr::copy_nonoverlapping(bytes[from..].as_ptr(), at, n);
            }
            from += n;
        }
        assert_eq!(from, bytes.len());
    }

    /// The bytes a view of [`SCATTERED`]'s pages holds: an uncached block's, at `block`.
    fn view_bytes(r: &mut Rig, block: u64) -> Vec<u8> {
        let page = r.page;
        assert_eq!(r.pages(block, &SCATTERED, 4 * page), RGFX_STATUS_OK);
        let view = r.view(block);
        // SAFETY: the view's mapping, `length` bytes, which lives while `view` does.
        unsafe { std::slice::from_raw_parts(view.base().as_ptr::<u8>(), view.length().to_usize()) }
            .to_vec()
    }

    /// On a device that copies the guest's RAM by its runs, a cached block takes no view, and its
    /// cache copies by its pages' runs, in the surface's order, both ways: those runs hold, byte
    /// for byte, what a view of the block's pages holds, and what is written through them is
    /// what the view then holds, as the guest's pages lie scattered and out of order
    #[test]
    fn a_cached_block_by_runs_copies_the_bytes_its_view_holds() {
        use reims_vgpu_vulkan::core::testkit::impls::blit::{
            BUFFER_TO_GUEST_RAM, GUEST_RAM_TO_BUFFER,
        };
        let mut r = cached_by_runs();
        let page = r.page;
        assert_eq!(
            r.dec.views_of_surfaces().len(),
            (0, 0),
            "no view, none cached"
        );
        assert_eq!(r.dec.views_of_surfaces().counts().by_runs, 1);
        assert_eq!(r.dec.caches().counts().by_runs, 1);
        assert_eq!(
            r.buffer(10, BLOCK, 4 * page),
            Ok(()),
            "its buffer is its cache"
        );
        let cache = cache_id(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "no copy through a view");
        let fills = copied_runs(&calls, GUEST_RAM_TO_BUFFER, 0);
        assert_eq!(fills.len(), 1);
        let filled = (calls.iter())
            .find(|c| c.sel == GUEST_RAM_TO_BUFFER)
            .unwrap();
        assert_eq!(filled.args[1].as_obj().map(|o| o.0), Some(cache));
        assert_eq!(filled.args[2].as_u64(), Some(0));
        // Pages 5, then 1 and 2, which follow each other, then 0: three runs.
        assert_eq!(fills[0].len(), 3);
        let filled_bytes = gathered(&fills[0]);
        assert_eq!(filled_bytes.len(), (4 * page).to_usize());
        assert!(
            filled_bytes == view_bytes(&mut r, BLOCK + 0x4000),
            "the view's bytes"
        );

        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, true)]);
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        let mark = r.p.call_log().mark();
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "no copy through a view");
        let downloads = copied_runs(&calls, BUFFER_TO_GUEST_RAM, 2);
        assert_eq!(downloads, fills, "the same runs, both ways");
        let out = (calls.iter())
            .find(|c| c.sel == BUFFER_TO_GUEST_RAM)
            .unwrap();
        assert_eq!(out.args[0].as_obj().map(|o| o.0), Some(cache));
        assert_eq!(
            out.args[1],
            Arg::U64s(vec![0, page, 3 * page]),
            "one copy, each run from its byte of the cache"
        );
        let written: Vec<u8> = (0..4 * page).map(|i| (i * 3 + 1) as u8).collect();
        scatter(&downloads[0], &written);
        // The fake's views copy the RAM at their mapping, and take its writes at a sync.
        r.p.fake_vm().sync();
        assert!(
            written == view_bytes(&mut r, BLOCK + 0x8000),
            "what the view holds"
        );
        assert!(!done.load(Ordering::SeqCst));
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.downloads, counts.runs_refused),
            (1, 1, 0),
            "generation 1's, the first"
        );
    }

    /// A copy into a cache by runs that the platform refuses makes the block's view there and
    /// then and fills the cache through it, and the cache copies through the view from then on,
    /// both ways: what a command buffer wrote of the cache still reaches the pages
    #[test]
    fn a_refused_fill_by_runs_fills_through_a_view_from_then_on() {
        use reims_vgpu_vulkan::core::testkit::Step;
        use reims_vgpu_vulkan::core::testkit::impls::blit::{
            BUFFER_TO_GUEST_RAM, GUEST_RAM_TO_BUFFER,
        };
        let mut r = cached_by_runs();
        let cache = cache_id(&r);
        r.p.script().push(GUEST_RAM_TO_BUFFER, Step::value(false));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        let calls = r.p.call_log().since(mark);
        let sels: Vec<&str> = (calls.iter())
            .map(|c| c.sel)
            .filter(|s| [GUEST_RAM_TO_BUFFER, "newBufferWithDescriptor:", COPY].contains(s))
            .collect();
        assert_eq!(
            sels,
            [GUEST_RAM_TO_BUFFER, "newBufferWithDescriptor:", COPY]
        );
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1);
        let (view, into) = filled[0];
        assert_eq!(into, cache);
        assert_eq!(r.dec.caches().counts().runs_refused, 1);

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 2, true)]);
        let calls = r.p.call_log().since(mark);
        assert!(
            copied_runs(&calls, GUEST_RAM_TO_BUFFER, 0).is_empty(),
            "by the view now"
        );
        assert_eq!(copies(&calls), [(view, cache)]);

        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        let mark = r.p.call_log().mark();
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        let calls = r.p.call_log().since(mark);
        assert!(
            copied_runs(&calls, BUFFER_TO_GUEST_RAM, 2).is_empty(),
            "by the view now"
        );
        assert_eq!(
            copies(&calls),
            [(cache, view)],
            "the write reaches the pages"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.downloads, counts.runs_refused),
            (2, 1, 1),
            "the first fill, refused by runs and made through the view, then generation 2's"
        );
    }

    /// A cache made for a block that asked with its surface's layout has the platform place its
    /// first plane's first byte where its textures may start in place, where the plane starts
    /// past the surface's first byte, as CoreVideo's planes start 32 bytes into their surface (or
    /// 256 bytes in, which the platform places alike), so textures over the planes lie in the
    /// cache rather than in copies of their own; a cache made with no layout is made as any other
    /// buffer
    #[test]
    fn an_asked_cache_places_its_first_planes_byte() {
        use reims_vgpu_graphics::wire::{
            RGFX_STATUS_CACHE, RgfxSurfacePagesLayout, RgfxSurfacePlaneLayout,
        };
        use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
        use reims_vgpu_vulkan::core::testkit::impls::device::PADDING_UNOBSERVED_BUFFER;
        const NEW_BUFFER: &str = "newBufferWithLength:options:";
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        let world = Arc::clone(r.p.world());
        world.answer_surface_pages(PagesInPlace::No("off the device's alignment".into()));
        // NV12 as CoreVideo lays it in four pages: luma from 0x20, chroma after its rows.
        let planes = |first: u64| {
            let mut layout = RgfxSurfacePagesLayout {
                plane_count: 2,
                ..Default::default()
            };
            layout.planes[0] = RgfxSurfacePlaneLayout {
                offset: first,
                bytes_per_row: 512,
                row_bytes: 480,
                rows: 16,
            };
            layout.planes[1] = RgfxSurfacePlaneLayout {
                offset: first + 16 * 512,
                bytes_per_row: 512,
                row_bytes: 480,
                rows: 8,
            };
            layout
        };
        let made = |r: &mut Rig, block: u64, first: u64, layout: Option<RgfxSurfacePagesLayout>| {
            let mark = r.p.call_log().mark();
            if layout.is_some() {
                assert_eq!(
                    r.pages_asking(block, &[(first, 4)], 4 * page, layout),
                    RGFX_STATUS_CACHE
                );
            }
            assert_eq!(
                r.pages_cached(block, &[(first, 4)], 4 * page, true),
                RGFX_STATUS_OK
            );
            let calls = r.p.call_log().since(mark);
            let made: Vec<(&str, Vec<Arg>)> = (calls.iter())
                .filter(|c| [NEW_BUFFER, PADDING_UNOBSERVED_BUFFER].contains(&c.sel))
                .map(|c| (c.sel, c.args.clone()))
                .collect();
            assert_eq!(made.len(), 1, "one cache");
            made.into_iter().next().unwrap()
        };
        let (sel, args) = made(&mut r, BLOCK, 1, Some(planes(0x20)));
        assert_eq!(sel, PADDING_UNOBSERVED_BUFFER, "a laid-out cache");
        assert_eq!(args.get(2), Some(&Arg::U64(0x20)), "the first plane's byte");
        assert_eq!(args[0], Arg::U64(4 * page));
        assert_eq!(r.dec.caches().counts().aligned, 1);

        let (sel, args) = made(&mut r, BLOCK + 0x10000, 5, Some(planes(0x100)));
        assert_eq!(sel, PADDING_UNOBSERVED_BUFFER, "a laid-out cache");
        assert_eq!(
            args.get(2),
            Some(&Arg::U64(0x100)),
            "a plane 256 bytes in: the platform's to place"
        );
        let (sel, args) = made(&mut r, BLOCK + 0x20000, 9, None);
        assert_eq!(
            (sel, args.len()),
            (NEW_BUFFER, 2),
            "no layout: as any other buffer"
        );
        assert_eq!(r.dec.caches().counts().aligned, 2);
    }

    /// A cached block's own `SURFACE_PAGES` that carries its surface's layout, on a device that
    /// asks nothing (its GPU keeps its own memory), lays the block's cache out by it, as an
    /// asked one is: the cache's buffer declares the bytes between a texture's rows unobserved,
    /// with its first plane's byte placed where the platform's textures may start in place, where
    /// the plane starts past the surface's first byte (CoreVideo's 32), and its copies into the
    /// pages take the surface's texels alone, each plane's rows' bytes, a fill still copying every
    /// byte in; a deferred block's message lays its cache out alike. A first plane at the
    /// surface's first byte places nothing; a layout that does not lie in the surface's bytes and
    /// a message with none make the cache as any other buffer; every one is answered as with none
    #[test]
    fn a_cached_blocks_layout_lays_its_cache_out() {
        use reims_vgpu_graphics::wire::{RgfxSurfacePagesLayout, RgfxSurfacePlaneLayout};
        use reims_vgpu_vulkan::core::testkit::impls::device::PADDING_UNOBSERVED_BUFFER;
        const NEW_BUFFER: &str = "newBufferWithLength:options:";
        let mut r = rig(24);
        r.dec.set_deferred_budget(16 * r.page);
        queues(&mut r);
        let page = r.page;
        // NV12 as CoreVideo lays it in four pages, its luma plane `first` bytes in.
        let planes = |first: u64, rows: u64| {
            let mut layout = RgfxSurfacePagesLayout {
                plane_count: 2,
                ..Default::default()
            };
            layout.planes[0] = RgfxSurfacePlaneLayout {
                offset: first,
                bytes_per_row: 512,
                row_bytes: 480,
                rows,
            };
            layout.planes[1] = RgfxSurfacePlaneLayout {
                offset: first + rows * 512,
                bytes_per_row: 512,
                row_bytes: 480,
                rows: rows / 2,
            };
            layout
        };
        let cached = RGFX_SURFACE_PAGES_CACHED;
        let deferred = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        // The cache each message makes: its maker and arguments.
        let made = |r: &mut Rig, block: u64, at: u64, flags: u32, layout| {
            let mark = r.p.call_log().mark();
            let runs: &[(u64, u64)] = if flags == deferred { &[] } else { &[(at, 4)] };
            assert_eq!(
                r.pages_laid_out(block, 0, runs, 4 * page, flags, layout),
                RGFX_STATUS_OK,
                "answered as with no layout"
            );
            let calls = r.p.call_log().since(mark);
            let made: Vec<(&str, Vec<Arg>)> = (calls.iter())
                .filter(|c| [NEW_BUFFER, PADDING_UNOBSERVED_BUFFER].contains(&c.sel))
                .map(|c| (c.sel, c.args.clone()))
                .collect();
            assert_eq!(made.len(), 1, "one cache");
            made.into_iter().next().unwrap()
        };
        let (sel, args) = made(&mut r, BLOCK + 0x10000, 1, cached, Some(planes(0x20, 16)));
        assert_eq!(
            (sel, args.get(2)),
            (PADDING_UNOBSERVED_BUFFER, Some(&Arg::U64(0x20))),
            "laid out: the bytes between rows unobserved, the first plane's byte placed"
        );
        assert_eq!(args[0], Arg::U64(4 * page));
        let (sel, args) = made(&mut r, BLOCK + 0x20000, 0, deferred, Some(planes(0x20, 16)));
        assert_eq!(
            (sel, args.get(2)),
            (PADDING_UNOBSERVED_BUFFER, Some(&Arg::U64(0x20))),
            "a deferred block's cache laid out alike"
        );
        assert_eq!(r.dec.caches().counts().aligned, 2);
        let (sel, args) = made(&mut r, BLOCK + 0x30000, 5, cached, Some(planes(0, 16)));
        assert_eq!(
            (sel, args.get(2)),
            (PADDING_UNOBSERVED_BUFFER, Some(&Arg::U64(0))),
            "a first plane at the first byte: laid out, nothing placed"
        );
        for (block, at, layout, why) in [
            (
                BLOCK + 0x40000,
                9,
                Some(planes(0x20, 4096)),
                "a layout past the surface's bytes",
            ),
            (BLOCK + 0x50000, 13, None, "no layout"),
        ] {
            let (sel, args) = made(&mut r, block, at, cached, layout);
            assert_eq!(
                (sel, args.len()),
                (NEW_BUFFER, 2),
                "{why}: made as any other"
            );
        }
        assert_eq!(r.dec.caches().counts().aligned, 2);

        // The laid-out cache's first fill copies every byte in, and a download each plane's
        // rows' texels alone: 16 rows of luma from 0x20 and 8 of chroma after them, 480 bytes of
        // each 512.
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK + 0x10000, 0, true)]);
        assert_eq!(
            offsets(&r.p.call_log().since(mark)),
            [(0, 0, 4 * page)],
            "the first fill copies every byte in"
        );
        let mark = r.p.call_log().mark();
        (r.dec).surface_download(&r.device, BLOCK + 0x10000, Box::new(|| {}), no_raise());
        let rows: Vec<(u64, u64, u64)> = (0..24)
            .map(|row| (0x20 + row * 512, 0x20 + row * 512, 480))
            .collect();
        assert_eq!(
            offsets(&r.p.call_log().since(mark)),
            rows,
            "the download copies each row's texels out"
        );
    }

    /// Only a cache whose memory was made for the host's video gives the video its identity
    /// (`VideoPlane::cache`), so that no decode takes for an import a cache the platform made as
    /// any other buffer: where the host's video decodes into caches, a laid-out cache is made a
    /// dma-buf and gives it; a deferred block's, whose ask carries no layout, is made as any
    /// other buffer and gives none, as does a laid-out cache where the video decodes into none
    #[cfg(unix)]
    #[test]
    fn only_a_cache_made_for_the_hosts_video_gives_it_its_identity() {
        use reims_vgpu_graphics::wire::{
            RGFX_STATUS_CACHE, RgfxSurfacePagesLayout, RgfxSurfacePlaneLayout,
        };
        use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
        use reims_vgpu_vulkan::core::testkit::impls::device::DMA_BUF_BUFFER;
        // NV12 as CoreVideo lays it in four pages: luma from 0x20, chroma after its rows.
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 2,
            ..Default::default()
        };
        layout.planes[0] = RgfxSurfacePlaneLayout {
            offset: 0x20,
            bytes_per_row: 512,
            row_bytes: 480,
            rows: 16,
        };
        layout.planes[1] = RgfxSurfacePlaneLayout {
            offset: 0x20 + 16 * 512,
            bytes_per_row: 512,
            row_bytes: 480,
            rows: 8,
        };
        // Whether a laid-out cache was made a dma-buf, and whether it gives its identity.
        let laid_out = |dma_buf: bool| {
            let mut r = rig(16);
            let page = r.page;
            r.dec.set_unified_memory(true);
            if dma_buf {
                r.dec.set_dma_buf_caches();
            }
            let world = Arc::clone(r.p.world());
            world.answer_surface_pages(PagesInPlace::No("off the device's alignment".into()));
            let mark = r.p.call_log().mark();
            assert_eq!(
                r.pages_asking(BLOCK, &[(1, 4)], 4 * page, Some(layout)),
                RGFX_STATUS_CACHE
            );
            assert_eq!(
                r.pages_cached(BLOCK, &[(1, 4)], 4 * page, true),
                RGFX_STATUS_OK
            );
            let made = r.p.call_log().sels_since(mark).contains(&DMA_BUF_BUFFER);
            assert_eq!(r.dec.caches().len(), 1);
            (made, r.dec.caches().identity(BLOCK).is_some())
        };
        assert_eq!(laid_out(true), (true, true), "a dma-buf cache: given");
        assert_eq!(
            laid_out(false),
            (false, false),
            "a cache as any other: none"
        );

        let mut r = deferring(8);
        let page = r.page;
        r.dec.set_dma_buf_caches();
        let mark = r.p.call_log().mark();
        assert_eq!(defer(&mut r, BLOCK, 2 * page), RGFX_STATUS_OK);
        assert!(
            !r.p.call_log().sels_since(mark).contains(&DMA_BUF_BUFFER),
            "no layout: no dma-buf"
        );
        assert_eq!(r.dec.caches().counts().deferred, 1);
        assert!(
            r.dec.caches().identity(BLOCK).is_none(),
            "a deferred cache: none"
        );
    }

    /// Where the host's video decodes into caches, only a laid-out cache of two planes, as the
    /// video's NV12 and P010 output is, is made a dma-buf and gives the video its identity; a
    /// laid-out cache of one plane is made as any other laid-out cache, its bytes between rows
    /// unobserved, and gives none, as the video writes no surface of one plane
    #[cfg(unix)]
    #[test]
    fn only_a_two_plane_cache_is_made_a_dma_buf_for_the_hosts_video() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_graphics::wire::{
            RGFX_STATUS_CACHE, RgfxSurfacePagesLayout, RgfxSurfacePlaneLayout,
        };
        use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
        use reims_vgpu_vulkan::core::testkit::impls::device::{
            DMA_BUF_BUFFER, PADDING_UNOBSERVED_BUFFER,
        };
        // Two planes as CoreVideo lays them from 0x20: `sample` bytes a texel, the chroma
        // plane's rows after the luma's, interleaved and half as many.
        let two_planes = |sample: u64| {
            let mut layout = RgfxSurfacePagesLayout {
                plane_count: 2,
                ..Default::default()
            };
            layout.planes[0] = RgfxSurfacePlaneLayout {
                offset: 0x20,
                bytes_per_row: 256 * sample,
                row_bytes: 240 * sample,
                rows: 16,
            };
            layout.planes[1] = RgfxSurfacePlaneLayout {
                offset: 0x20 + 16 * 256 * sample,
                bytes_per_row: 256 * sample,
                row_bytes: 240 * sample,
                rows: 8,
            };
            layout
        };
        // The buffer a laid-out cache was made as, and whether it gives its identity.
        let made = |layout: RgfxSurfacePagesLayout| {
            let mut r = rig(16);
            let page = r.page;
            r.dec.set_unified_memory(true);
            r.dec.set_dma_buf_caches();
            let world = Arc::clone(r.p.world());
            world.answer_surface_pages(PagesInPlace::No("off the device's alignment".into()));
            let mark = r.p.call_log().mark();
            assert_eq!(
                r.pages_asking(BLOCK, &[(1, 4)], 4 * page, Some(layout)),
                RGFX_STATUS_CACHE
            );
            assert_eq!(
                r.pages_cached(BLOCK, &[(1, 4)], 4 * page, true),
                RGFX_STATUS_OK
            );
            let sels = r.p.call_log().sels_since(mark);
            let made: Vec<&str> = (sels.iter().copied())
                .filter(|sel| [DMA_BUF_BUFFER, PADDING_UNOBSERVED_BUFFER].contains(sel))
                .collect();
            assert_eq!(r.dec.caches().len(), 1);
            (made, r.dec.caches().identity(BLOCK).is_some())
        };
        assert_eq!(
            made(two_planes(1)),
            (vec![DMA_BUF_BUFFER], true),
            "NV12: a dma-buf, given"
        );
        assert_eq!(
            made(two_planes(2)),
            (vec![DMA_BUF_BUFFER], true),
            "P010: a dma-buf, given"
        );
        assert_eq!(
            made(one_plane(1024, 960, 16)),
            (vec![PADDING_UNOBSERVED_BUFFER], false),
            "one plane: as any other laid-out cache, none"
        );
    }

    /// On Windows, where the host's video draws its pictures into Direct3D 11 textures under a
    /// laid-out two-plane cache's planes (`graphics::drawn`), the cache's buffer is the
    /// platform's alone, as a plain laid-out cache's is, in the per-shape form or not: it is made
    /// by the same call as a plain cache's, whose bytes read zero before any write
    /// (`on_vulkan_a_fresh_cache_reads_zero_before_its_first_write`), and its make zeroes nothing
    /// on the transfer queue, so a decode's wait for the cache's fill waits for none of the
    /// make's. The cache still gives the video its identity.
    #[cfg(windows)]
    #[test]
    fn a_drawn_caches_make_zeroes_nothing_as_a_plain_caches() {
        use reims_vgpu_graphics::wire::RgfxSurfacePlaneLayout;
        use reims_vgpu_vulkan::core::testkit::impls::device::{
            DEFERRED_BUFFER, PADDING_UNOBSERVED_BUFFER,
        };

        use crate::platform::ApiPlatform as _;
        // NV12 as CoreVideo lays it from 0x20: the chroma plane's rows after the luma's,
        // interleaved and half as many.
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 2,
            ..Default::default()
        };
        layout.planes[0] = RgfxSurfacePlaneLayout {
            offset: 0x20,
            bytes_per_row: 256,
            row_bytes: 240,
            rows: 16,
        };
        layout.planes[1] = RgfxSurfacePlaneLayout {
            offset: 0x20 + 16 * 256,
            bytes_per_row: 256,
            row_bytes: 240,
            rows: 8,
        };
        let draw =
            Arc::new(reims_vgpu_video::vaapi::PlaneDraw::new(None).expect("the Direct3D 11 draws"));
        // The make's buffer (its call and arguments) and zero fills, whether the cache gives the
        // video its identity, and whether a wait for its fill that gives up at once ends.
        let made = |drawn: bool, shaped: bool| {
            let mut r = rig(16);
            let page = r.page;
            r.dec.set_unified_memory(true);
            if drawn {
                r.dec.set_drawn_caches(Arc::clone(&draw), Arc::default());
            }
            if shaped {
                let p = Arc::clone(&r.p);
                r.dec.set_surface_shapes(
                    Arc::new(
                        move |device: &<FakePlatform as Platform>::Device,
                              desc: &TextureDesc,
                              _placed: bool| p.own_texture(device, desc),
                    ),
                    false,
                );
            }
            let world = Arc::clone(r.p.world());
            world.answer_surface_pages(PagesInPlace::No("off the device's alignment".into()));
            let mark = r.p.call_log().mark();
            assert_eq!(
                r.pages_asking(BLOCK, &[(1, 4)], 4 * page, Some(layout)),
                RGFX_STATUS_CACHE
            );
            assert_eq!(
                r.pages_cached(BLOCK, &[(1, 4)], 4 * page, true),
                RGFX_STATUS_OK
            );
            let calls = r.p.call_log().since(mark);
            let buffers: Vec<(&str, Vec<Arg>)> = (calls.iter())
                .filter(|c| [PADDING_UNOBSERVED_BUFFER, DEFERRED_BUFFER].contains(&c.sel))
                .map(|c| (c.sel, c.args.clone()))
                .collect();
            assert_eq!(buffers.len(), 1, "one buffer made");
            let mut short = || true;
            let now = || MonoTime::from_nanos(0);
            let waited = r
                .dec
                .surface_caches
                .wait_filled(BLOCK, u64::MAX, &mut short, &now);
            let given = r.dec.caches().identity(BLOCK).is_some();
            (buffers, zeroed(&calls).len(), given, waited)
        };
        for shaped in [false, true] {
            let (plain, plain_zeroed, plain_given, plain_waited) = made(false, shaped);
            let (drawn, drawn_zeroed, drawn_given, drawn_waited) = made(true, shaped);
            assert_eq!(drawn, plain, "shaped {shaped}: the plain cache's make");
            assert_eq!(
                (drawn_zeroed, drawn_waited),
                (0, true),
                "shaped {shaped}: no zeros of the host's, no fill to wait for"
            );
            assert_eq!(
                (plain_zeroed, plain_waited),
                (0, true),
                "shaped {shaped}: a plain cache's alike"
            );
            assert_eq!(
                (drawn_given, plain_given),
                (true, false),
                "shaped {shaped}: the video's cache gives its identity"
            );
        }
    }

    /// Where the host's video imports caches (NVDEC, on a GPU of its own memory, where the kext
    /// caches the blocks and a cached block's pages carry its surface's layout), only the cache
    /// of a surface whose layout gives two planes, as the video's NV12 and P010 output has, is
    /// made exportable and gives the video its identity; a cache of a surface of one plane, or
    /// of one whose pages carry no layout, is made as any other cache and gives none, as the
    /// video writes no such surface
    #[cfg(unix)]
    #[test]
    fn only_a_two_plane_cache_is_made_exportable_for_the_hosts_video() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_graphics::wire::RgfxSurfacePlaneLayout;
        use reims_vgpu_vulkan::core::testkit::impls::device::EXPORTABLE_BUFFER;
        // Two planes as CoreVideo lays them from 0x20: `sample` bytes a texel, the chroma
        // plane's rows after the luma's, interleaved and half as many.
        let two_planes = |sample: u64| {
            let mut layout = RgfxSurfacePagesLayout {
                plane_count: 2,
                ..Default::default()
            };
            layout.planes[0] = RgfxSurfacePlaneLayout {
                offset: 0x20,
                bytes_per_row: 256 * sample,
                row_bytes: 240 * sample,
                rows: 16,
            };
            layout.planes[1] = RgfxSurfacePlaneLayout {
                offset: 0x20 + 16 * 256 * sample,
                bytes_per_row: 256 * sample,
                row_bytes: 240 * sample,
                rows: 8,
            };
            layout
        };
        // How many exportable buffers a cached block's pages made, and whether its cache gives
        // its identity.
        let made = |layout: Option<RgfxSurfacePagesLayout>| {
            let mut r = rig(16);
            let page = r.page;
            r.dec.set_exportable_caches();
            let mark = r.p.call_log().mark();
            let flags = RGFX_SURFACE_PAGES_CACHED;
            assert_eq!(
                r.pages_laid_out(BLOCK, 0, &[(1, 4)], 4 * page, flags, layout),
                RGFX_STATUS_OK
            );
            let sels = r.p.call_log().sels_since(mark);
            let exportable = sels.iter().filter(|&&sel| sel == EXPORTABLE_BUFFER).count();
            assert_eq!(r.dec.caches().len(), 1);
            (exportable, r.dec.caches().identity(BLOCK).is_some())
        };
        assert_eq!(
            made(Some(two_planes(1))),
            (1, true),
            "NV12: exportable, given"
        );
        assert_eq!(
            made(Some(two_planes(2))),
            (1, true),
            "P010: exportable, given"
        );
        assert_eq!(
            made(Some(one_plane(1024, 960, 16))),
            (0, false),
            "one plane: as any other cache, none"
        );
        assert_eq!(
            made(None),
            (0, false),
            "no layout: as any other cache, none"
        );
    }

    /// Where the host's video decodes into caches (VA-API) on a GPU of its own memory, where the
    /// kext caches the blocks and a cached block's pages carry its surface's layout, the cache of
    /// a surface whose layout gives two planes, as the video's NV12 and P010 output has, is made
    /// a dma-buf and gives the video its identity, as an asked layout's is on a GPU that shares
    /// the CPU's memory; a cache of a surface of one plane, or of one whose pages carry no
    /// layout, is made as any other cache and gives none
    #[cfg(unix)]
    #[test]
    fn a_carried_two_plane_layouts_cache_is_made_a_dma_buf_for_the_hosts_video() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_graphics::wire::RgfxSurfacePlaneLayout;
        use reims_vgpu_vulkan::core::testkit::impls::device::DMA_BUF_BUFFER;
        // Two planes as CoreVideo lays them from 0x20: `sample` bytes a texel, the chroma
        // plane's rows after the luma's, interleaved and half as many.
        let two_planes = |sample: u64| {
            let mut layout = RgfxSurfacePagesLayout {
                plane_count: 2,
                ..Default::default()
            };
            layout.planes[0] = RgfxSurfacePlaneLayout {
                offset: 0x20,
                bytes_per_row: 256 * sample,
                row_bytes: 240 * sample,
                rows: 16,
            };
            layout.planes[1] = RgfxSurfacePlaneLayout {
                offset: 0x20 + 16 * 256 * sample,
                bytes_per_row: 256 * sample,
                row_bytes: 240 * sample,
                rows: 8,
            };
            layout
        };
        // How many dma-buf buffers a cached block's pages made, and whether its cache gives
        // its identity.
        let made = |layout: Option<RgfxSurfacePagesLayout>| {
            let mut r = rig(16);
            let page = r.page;
            r.dec.set_dma_buf_caches();
            let mark = r.p.call_log().mark();
            let flags = RGFX_SURFACE_PAGES_CACHED;
            assert_eq!(
                r.pages_laid_out(BLOCK, 0, &[(1, 4)], 4 * page, flags, layout),
                RGFX_STATUS_OK
            );
            let sels = r.p.call_log().sels_since(mark);
            let dma_bufs = sels.iter().filter(|&&sel| sel == DMA_BUF_BUFFER).count();
            assert_eq!(r.dec.caches().len(), 1);
            (dma_bufs, r.dec.caches().identity(BLOCK).is_some())
        };
        assert_eq!(
            made(Some(two_planes(1))),
            (1, true),
            "NV12: a dma-buf, given"
        );
        assert_eq!(
            made(Some(two_planes(2))),
            (1, true),
            "P010: a dma-buf, given"
        );
        assert_eq!(
            made(Some(one_plane(1024, 960, 16))),
            (0, false),
            "one plane: as any other cache, none"
        );
        assert_eq!(
            made(None),
            (0, false),
            "no layout: as any other cache, none"
        );
    }

    /// A cache made for a block the device answered a cache with its surface's layout copies
    /// out its texels alone: a download of a surface whose rows hold bytes between them copies
    /// each row's texels into the pages, so the pages' bytes between rows, and those past the
    /// last row, stay as the guest's CPU wrote them however the cache's own were scribbled; a
    /// fill still copies all of the surface's bytes in
    #[test]
    fn a_download_of_a_laid_out_cache_leaves_the_bytes_between_rows() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_graphics::wire::RGFX_STATUS_CACHE;
        use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        let world = Arc::clone(r.p.world());
        world.answer_surface_pages(PagesInPlace::No("the rows end inside a line".into()));
        // Three rows a page apart of 48 bytes fewer texels, in four pages.
        let (pitch, texels) = (page, page - 48);
        let layout = one_plane(pitch, texels, 3);
        assert_eq!(
            r.pages_asking(BLOCK, &[(1, 4)], 4 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 4)], 4 * page, true),
            RGFX_STATUS_OK
        );
        assert!(
            offsets(&r.p.call_log().since(mark)).is_empty(),
            "its fill owed"
        );
        queues(&mut r);
        let cache = cache_id(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let fill: Vec<(u64, u64, u64)> = offsets(&r.p.call_log().since(mark));
        assert_eq!(
            fill,
            [(0, 0, 4 * page)],
            "the first fill copies every byte in"
        );
        let mark = r.p.call_log().mark();
        r.dec
            .surface_download(&r.device, BLOCK, Box::new(|| {}), no_raise());
        let calls = r.p.call_log().since(mark);
        let out = copies(&calls);
        assert!(!out.is_empty() && out.iter().all(|&(from, _)| from == cache));

        // The pages as the copies leave them: the CPU's bytes (1) where no copy lands, the
        // cache's (0xee, every byte of it scribbled) where one does.
        let mut pages = vec![1u8; (4 * page).to_usize()];
        for (from, to, size) in offsets(&calls) {
            assert_eq!(from, to, "each byte into its own place");
            pages[from.to_usize()..(from + size).to_usize()].fill(0xee);
        }
        for row in 0..4u64 {
            let at = (row * pitch).to_usize();
            let (texel, rest) = pages[at..at + pitch.to_usize()].split_at(texels.to_usize());
            let want = if row < 3 { 0xee } else { 1 };
            assert!(texel.iter().all(|&b| b == want), "row {row}'s texels");
            assert!(
                rest.iter().all(|&b| b == 1),
                "the bytes after row {row}'s texels"
            );
        }
        assert_eq!(
            offsets(&calls),
            [
                (0, 0, texels),
                (pitch, pitch, texels),
                (2 * pitch, 2 * pitch, texels)
            ]
        );
    }

    /// A laid-out cache of a surface whose block names its pages to the end of the last one, as
    /// an arm64 guest's kext names them under `PAGES_16K` (a 1920 x 1080 surface of 8 bytes a
    /// texel, 0xfd2000 bytes, in 16 KiB pages to 0xfd4000), lands no byte past the surface's own
    /// in the pages: its fill reads the whole block's bytes, and neither a download after a GPU
    /// write nor the block's release after another copies past the last row's texels
    #[test]
    fn a_laid_out_cache_writes_nothing_past_its_surface_in_its_last_page() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_graphics::wire::RGFX_STATUS_CACHE;
        use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        let world = Arc::clone(r.p.world());
        world.answer_surface_pages(PagesInPlace::No("the rows end inside a line".into()));
        // Five rows of half a page, no bytes between them: the surface's own bytes end half way
        // through the third page, and the block names all three.
        let (pitch, rows) = (page / 2, 5);
        let own = pitch * rows;
        let layout = one_plane(pitch, pitch, rows);
        assert_eq!(
            r.pages_asking(BLOCK, &[(1, 3)], 3 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 3)], 3 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        assert_eq!(
            offsets(&r.p.call_log().since(mark)),
            [(0, 0, 3 * page)],
            "the fill reads every byte the block names"
        );
        // Every copy into the pages lands inside the surface's own bytes.
        let inside = |calls: &[Call], what: &str| {
            let out = offsets(calls);
            assert!(!out.is_empty(), "{what}: copies");
            for (from, to, size) in out {
                assert_eq!(from, to, "{what}: each byte into its own place");
                assert!(
                    to + size <= own,
                    "{what}: {size:#x} bytes at {to:#x} pass {own:#x}"
                );
            }
        };
        let mark = r.p.call_log().mark();
        r.dec
            .surface_download(&r.device, BLOCK, Box::new(|| {}), no_raise());
        r.p.world().complete_all(CompleteOn::Caller);
        inside(&r.p.call_log().since(mark), "the download");
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, true)]);
        let mark = r.p.call_log().mark();
        r.dec
            .block_released(&r.device, BLOCK, 0, || (), Box::new(|| {}), no_raise());
        r.p.world().complete_all(CompleteOn::Caller);
        inside(&r.p.call_log().since(mark), "the release");
    }

    /// A laid-out cache on a device that copies the guest's RAM by its runs copies its rows'
    /// texels out in one copy: each row cut to the runs its bytes lie in, a run two rows lie in
    /// cut for each, every one from its own byte of the cache
    #[test]
    fn a_laid_out_cache_by_runs_copies_its_rows_out_in_one_copy() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_graphics::wire::RGFX_STATUS_CACHE;
        use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
        use reims_vgpu_vulkan::core::testkit::impls::blit::BUFFER_TO_GUEST_RAM;
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        r.p.world().copy_guest_ram(true);
        let world = Arc::clone(r.p.world());
        world.answer_surface_pages(PagesInPlace::No("the rows end inside a line".into()));
        // Three rows a page apart of 48 bytes fewer texels, in SCATTERED's four pages.
        let (pitch, texels) = (page, page - 48);
        let layout = one_plane(pitch, texels, 3);
        assert_eq!(
            r.pages_asking(BLOCK, &SCATTERED, 4 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        assert_eq!(
            r.pages_cached(BLOCK, &SCATTERED, 4 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let mark = r.p.call_log().mark();
        r.dec
            .surface_download(&r.device, BLOCK, Box::new(|| {}), no_raise());
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "no copy through a view");
        let out: Vec<&Call> = (calls.iter())
            .filter(|c| c.sel == BUFFER_TO_GUEST_RAM)
            .collect();
        assert_eq!(out.len(), 1, "one copy for every row");
        assert_eq!(out[0].args[0].as_obj().map(|o| o.0), Some(cache));
        assert_eq!(out[0].args[1], Arg::U64s(vec![0, pitch, 2 * pitch]));
        // Row 0 in RAM page 5, rows 1 and 2 in pages 1 and 2, one run of the RAM.
        let host = |p: u64| r.ram.host_addr(RAM + p * page).unwrap().addr().to_u64();
        assert_eq!(
            copied_runs(&calls, BUFFER_TO_GUEST_RAM, 2),
            [vec![
                host(5)..host(5) + texels,
                host(1)..host(1) + texels,
                host(2)..host(2) + texels,
            ]]
        );
    }

    /// A cache made for a block the device answered a cache with its surface's layout is a buffer
    /// that declares the bytes between a texture's rows unobserved, as its copies into the pages
    /// take the texels alone, so a texture over it whose rows lie with bytes between them lies in
    /// place; a cache of a block named cached with no layout is made as any other buffer
    #[test]
    fn a_laid_out_caches_buffer_declares_the_bytes_between_rows_unobserved() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_graphics::wire::RGFX_STATUS_CACHE;
        use reims_vgpu_vulkan::core::platform::values::PagesInPlace;
        use reims_vgpu_vulkan::core::testkit::impls::device::PADDING_UNOBSERVED_BUFFER;
        const NEW_BUFFER: &str = "newBufferWithLength:options:";
        let mut r = rig(16);
        let page = r.page;
        r.dec.set_unified_memory(true);
        let world = Arc::clone(r.p.world());
        world.answer_surface_pages(PagesInPlace::No("the rows end inside a line".into()));
        let made = |r: &Rig, mark: u64| {
            let calls = r.p.call_log().since(mark);
            let count = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
            (count(PADDING_UNOBSERVED_BUFFER), count(NEW_BUFFER))
        };
        let layout = one_plane(page, page - 48, 3);
        assert_eq!(
            r.pages_asking(BLOCK, &[(1, 4)], 4 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 4)], 4 * page, true),
            RGFX_STATUS_OK
        );
        assert_eq!(made(&r, mark), (1, 0), "laid out: declared");

        let other = BLOCK + 0x8000;
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(other, &[(8, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().has(other));
        assert_eq!(made(&r, mark), (0, 1), "no layout: as any other buffer");
    }

    /// The (source offset, destination offset, size) of each copy in `calls`.
    fn offsets(calls: &[Call]) -> Vec<(u64, u64, u64)> {
        (calls.iter())
            .filter(|c| c.sel == COPY)
            .map(|c| {
                let at = |i: usize| c.args[i].as_u64().unwrap_or(u64::MAX);
                (at(1), at(3), at(4))
            })
            .collect()
    }

    /// A cache's record of its written bytes keeps them sorted and apart: a span that overlaps
    /// or touches others joins them into one, one between others takes its place among them,
    /// and an empty span adds nothing; a whole record takes no span
    #[test]
    #[allow(clippy::single_range_in_vec_init)] // records of one span
    fn a_written_record_joins_the_spans_it_is_given() {
        let spans = |c: &Changed| match c {
            Changed::Spans(spans) => spans.clone(),
            Changed::All => panic!("whole"),
        };
        let mut c = Changed::none();
        c.add(100..200);
        c.add(400..500);
        assert_eq!(spans(&c), [100..200, 400..500]);
        c.add(250..300);
        assert_eq!(spans(&c), [100..200, 250..300, 400..500], "between, apart");
        c.add(200..250);
        assert_eq!(spans(&c), [100..300, 400..500], "touching both sides");
        c.add(50..450);
        assert_eq!(spans(&c), [50..500], "over all of them");
        c.add(600..600);
        assert_eq!(spans(&c), [50..500], "an empty span");
        c.add(0..10);
        assert_eq!(spans(&c), [0..10, 50..500], "before all");
        let mut all = Changed::All;
        all.add(0..10);
        assert_eq!(all, Changed::All);
    }

    /// Bytes are cut to a record's spans: each range keeps only what lies in them, in its order
    #[test]
    #[allow(clippy::single_range_in_vec_init)] // lists of one range
    fn bytes_are_clipped_to_the_written_spans() {
        let spans = [100..200, 300..400];
        assert_eq!(clip(&spans, &[0..1000]), [100..200, 300..400]);
        assert_eq!(clip(&spans, &[150..350]), [150..200, 300..350]);
        assert_eq!(
            clip(&spans, &[0..100, 200..300, 400..500]),
            Vec::<Range<u64>>::new()
        );
        assert_eq!(clip(&spans, &[120..130, 390..450]), [120..130, 390..400]);
        assert_eq!(clip(&[], &[0..1000]), Vec::<Range<u64>>::new());
    }

    /// The bytes of each plane's rows' texels, merged where rows follow on, in the surface's
    /// order: two planes of rows with bytes between, one whose rows follow on, and rows of no
    /// texels
    #[test]
    #[allow(clippy::single_range_in_vec_init)] // spans of one range
    fn texel_spans_are_each_plane_s_rows() {
        let plane = |offset, bytes_per_row, row_bytes, rows| PagesPlane {
            offset,
            bytes_per_row,
            row_bytes,
            rows,
        };
        assert_eq!(
            texel_spans(&[plane(4096, 64, 48, 2), plane(0, 256, 200, 2)]),
            [0..200, 256..456, 4096..4144, 4160..4208]
        );
        assert_eq!(texel_spans(&[plane(0, 64, 64, 4)]), [0..256]);
        assert_eq!(texel_spans(&[plane(0, 64, 0, 4)]), []);
    }

    /// The runs the spans of a surface's bytes lie in, cut to them, each with its first byte of
    /// the surface: a run that two spans lie in is cut for each, and a run no span reaches is left
    /// out
    #[test]
    #[allow(clippy::single_range_in_vec_init)] // spans of one range
    fn runs_at_spans_are_cut_to_them() {
        let runs = [0x1000..0x2000, 0x8000..0x9000, 0x4000..0x5000];
        assert_eq!(
            runs_at(&runs, &[0x800..0x1800]),
            [(0x800, 0x1800..0x2000), (0x1000, 0x8000..0x8800)]
        );
        assert_eq!(
            runs_at(&runs, &[0x2000..0x2100]),
            [(0x2000, 0x4000..0x4100)]
        );
        assert_eq!(runs_at(&runs, &[0..0x1000]), [(0, 0x1000..0x2000)]);
        assert_eq!(
            runs_at(&runs, &[0x100..0x200, 0x300..0x1100, 0x2f00..0x3000]),
            [
                (0x100, 0x1100..0x1200),
                (0x300, 0x1300..0x2000),
                (0x1000, 0x8000..0x8100),
                (0x2f00, 0x4f00..0x5000),
            ]
        );
        assert_eq!(
            runs_at(&runs, &[0x2f00..0x3100]),
            [(0x2f00, 0x4f00..0x5000)]
        );
        assert_eq!(runs_at(&runs, &[]), []);
    }

    /// A plane of `rows` rows of `row_bytes` texel bytes `bytes_per_row` apart, from `offset`.
    fn plane(offset: u64, bytes_per_row: u64, row_bytes: u64, rows: u64) -> PagesPlane {
        PagesPlane {
            offset,
            bytes_per_row,
            row_bytes,
            rows,
        }
    }

    /// The pitch of a device whose linear images lay rows at multiples of `align` bytes, whatever
    /// their format (RADV's 256).
    fn rows_at(align: u64) -> impl Fn(u64, u64) -> Option<u64> {
        move |row_bytes, _| Some(row_bytes.next_multiple_of(align))
    }

    /// [`Repitched::of`] of a surface that ends with its planes' last row.
    fn laid_at(
        planes: &[PagesPlane],
        pitch: impl Fn(u64, u64) -> Option<u64>,
    ) -> Option<Repitched> {
        let length = (planes.iter())
            .filter_map(PagesPlane::end)
            .max()
            .unwrap_or(0);
        Repitched::of(planes, length, pitch)
    }

    /// `420v` 100 x 10 as CoreVideo lays it, 32 bytes into its surface: luma rows of 100 bytes
    /// 128 apart, then chroma's 5 rows of 50 two-byte pairs.
    fn yuv() -> [PagesPlane; 2] {
        [plane(0x20, 128, 100, 10), plane(0x520, 128, 100, 5)]
    }

    /// A surface whose rows lie at another pitch than the GPU's is laid out at the GPU's in its
    /// cache: each plane's rows that pitch apart, the first plane from the cache's first byte and
    /// each next on the 4 KiB boundary past the last's rows, the cache ending on the next: an
    /// `RGBA16Float` surface 88 texels wide in CoreAnimation's rows 704 bytes apart takes RADV's
    /// 768, and `420v`'s planes RADV's 256. A surface at the GPU's pitch, a plane with no pitch or
    /// one short of its row, and planes that overlap are laid out as their pages
    #[test]
    fn a_surface_off_the_gpus_pitch_is_laid_out_at_it() {
        let laid = laid_at(&[plane(0, 704, 704, 3)], rows_at(256)).unwrap();
        assert_eq!(
            laid.planes(),
            [CachePlane {
                surface: plane(0, 704, 704, 3),
                offset: 0,
                bytes_per_row: 768,
                rows: 3,
                moved: 3,
            }]
        );
        assert_eq!(laid.length(), 4096);
        let laid = laid_at(&yuv(), rows_at(256)).unwrap();
        let laid_out: Vec<(u64, u64)> = (laid.planes().iter())
            .map(|c| (c.offset, c.bytes_per_row))
            .collect();
        assert_eq!(laid_out, [(0, 256), (4096, 256)]);
        assert_eq!(laid.length(), 8192);
        assert_eq!(laid.texel_bytes(), 15 * 100);

        for (planes, why) in [
            (vec![plane(0, 768, 704, 3)], "at the GPU's pitch"),
            (
                vec![plane(0, 256, 100, 10), plane(0x1000, 256, 100, 5)],
                "both at it",
            ),
            (
                vec![plane(0, 128, 100, 10), plane(0x100, 128, 100, 5)],
                "overlapping planes",
            ),
            (vec![plane(0, 704, 0, 3)], "no texels"),
        ] {
            assert_eq!(laid_at(&planes, rows_at(256)), None, "{why}");
        }
        let one = [plane(0, 704, 704, 3)];
        assert_eq!(laid_at(&one, |_, _| None), None, "no pitch");
        assert_eq!(laid_at(&one, |_, _| Some(512)), None, "short of the row");
    }

    /// A texture over a plane of a laid-out cache's surface lies at the same byte of the same row
    /// of the same plane in the cache, at the cache's pitch, with the room its plane leaves it: a
    /// plane's first byte, chroma's, and a byte inside a plane, as a texture at an origin inside
    /// it (the bundle's `textureWithDescriptor:iosurface:plane:origin:`) starts. A byte between
    /// rows, past a plane's rows, or at another pitch than a plane's lies in none
    #[test]
    fn a_texture_over_a_laid_out_cache_lies_at_its_row_and_byte() {
        let laid = laid_at(&yuv(), rows_at(256)).unwrap();
        let placed = |offset, bytes_per_row, room| Placed {
            offset,
            bytes_per_row,
            room,
        };
        assert_eq!(laid.place(0x20, 128), Some(placed(0, 256, (100, 10))));
        assert_eq!(laid.place(0x520, 128), Some(placed(4096, 256, (100, 5))));
        assert_eq!(
            laid.place(0x20 + 3 * 128 + 8, 128),
            Some(placed(3 * 256 + 8, 256, (92, 7))),
            "8 bytes into row 3"
        );
        assert_eq!(
            laid.place(0x520 + 4 * 128 + 98, 128),
            Some(placed(4096 + 4 * 256 + 98, 256, (2, 1))),
            "chroma's last pair"
        );
        for (offset, bytes_per_row, why) in [
            (0x20 + 3 * 128 + 100, 128, "between rows"),
            (0x520 + 5 * 128, 128, "past chroma's rows"),
            (0x10, 128, "before the first plane"),
            (0x20, 256, "another pitch"),
        ] {
            assert_eq!(laid.place(offset, bytes_per_row), None, "{why}");
        }
    }

    /// A decode's plane in a laid-out cache holds its plane's rows there from its first row on,
    /// and no more: the next plane's lie past them. A byte in no plane's texels holds none
    #[test]
    fn a_plane_in_a_laid_out_cache_holds_its_rows_there() {
        let laid = laid_at(&yuv(), rows_at(256)).unwrap();
        assert_eq!(laid.rows_from(0x20, 128), Some(10));
        assert_eq!(laid.rows_from(0x520, 128), Some(5));
        assert_eq!(laid.rows_from(0x20 + 3 * 128, 128), Some(7), "from row 3");
        assert_eq!(laid.rows_from(0x20 + 100, 128), None, "between rows");
        assert_eq!(laid.rows_from(0x20, 256), None, "another pitch");
    }

    /// A plane of a laid-out cache has the room for the rows its surface holds below its own,
    /// before the next plane's, which its copies do not move: a 1080p `420v` surface as a guest's
    /// VideoToolbox decode lays it (32 bytes in, rows of 1920 bytes, its planes extended below by
    /// 8 and 4 rows, chroma at 2088992 of its 3136352 bytes) laid out at RADV's 256 holds 1088
    /// luma rows, chroma past them on the 4 KiB boundary, and 545 chroma rows to the surface's
    /// end, room for the coded 1920x1088 picture; its copies move its 1080 and 540 rows alone
    #[test]
    fn a_laid_out_plane_has_room_for_the_surfaces_rows_below_it() {
        let planes = [
            plane(32, 1920, 1920, 1080),
            plane(2_088_992, 1920, 1920, 540),
        ];
        let laid = Repitched::of(&planes, 3_136_352, rows_at(256)).unwrap();
        let laid_out: Vec<(u64, u64, u64)> = (laid.planes().iter())
            .map(|c| (c.offset, c.bytes_per_row, c.rows))
            .collect();
        assert_eq!(laid_out, [(0, 2048, 1088), (1088 * 2048, 2048, 545)]);
        assert_eq!(
            laid.length(),
            (1088 + 545_u64)
                .checked_mul(2048)
                .unwrap()
                .next_multiple_of(4096)
        );
        assert_eq!(laid.rows_from(32, 1920), Some(1088));
        assert_eq!(laid.rows_from(2_088_992, 1920), Some(545));
        assert_eq!(laid.texel_bytes(), (1080 + 540) * 1920);
        // A texture over a plane still has its plane's own rows for room.
        assert_eq!(
            laid.place(2_088_992, 1920).map(|p| p.room),
            Some((1920, 540))
        );
        // A surface that ends with its planes' rows leaves them none.
        let tight = laid_at(&planes, rows_at(256)).unwrap();
        assert_eq!(tight.rows_from(2_088_992, 1920), Some(540));
    }

    /// A laid-out plane's copies move the coded rows a decode into the cache may write below its
    /// own, from that decode on, as far as the cache holds rows for the plane: the 1080p `420v`
    /// surface's move 1088 luma rows and 544 chroma rows once a decode's are recorded, each coded
    /// row to its place; a record past the plane's room moves its room's rows, and one of fewer
    /// rows than its copies move leaves them as they were
    #[test]
    fn a_laid_out_planes_copies_move_the_coded_rows_a_decode_may_write() {
        let planes = [
            plane(32, 1920, 1920, 1080),
            plane(2_088_992, 1920, 1920, 540),
        ];
        let mut laid = Repitched::of(&planes, 3_136_352, rows_at(256)).unwrap();
        let moved = |laid: &Repitched| laid.planes().iter().map(|c| c.moved).collect::<Vec<_>>();
        assert_eq!(moved(&laid), [1080, 540], "the planes' own rows");
        laid.decoded(32, 1920, 1088);
        laid.decoded(2_088_992, 1920, 544);
        assert_eq!(moved(&laid), [1088, 544]);
        assert_eq!(laid.texel_bytes(), (1088 + 544) * 1920);
        let last = 32 + 1087 * 1920;
        assert_eq!(
            laid.cut([(last..last + 1920, 0)]),
            [(0, 1087 * 2048, 1920)],
            "the last coded luma row, to its place"
        );
        laid.decoded(32, 1920, 2000);
        laid.decoded(2_088_992, 1920, 100);
        assert_eq!(moved(&laid), [1088, 544], "the luma plane's room; no fewer");
        laid.decoded(2_088_992 + 1920, 1920, 1000);
        assert_eq!(
            moved(&laid),
            [1088, 544],
            "a byte at no plane's first: none"
        );
    }

    /// A laid-out cache's copies move each row's texels between its place in the surface and its
    /// place in the cache, and nothing else: a copy of all of the surface's bytes is cut to its
    /// rows, those that follow on at both ends merged, and the pages' runs are cut where a row
    /// crosses from one to the next, each part at its own byte of the cache
    #[test]
    fn a_laid_out_caches_copies_move_each_row_to_its_place() {
        let laid = laid_at(&[plane(0, 704, 704, 3)], rows_at(256)).unwrap();
        assert_eq!(
            laid.cut([(0..3 * 704, 0)]),
            [(0, 0, 704), (704, 768, 704), (1408, 1536, 704)]
        );
        assert_eq!(
            laid.cut([(0..3 * 704, 0x9000)]),
            [
                (0x9000, 0, 704),
                (0x9000 + 704, 768, 704),
                (0x9000 + 1408, 1536, 704)
            ],
            "each at its byte of the other end"
        );
        assert_eq!(
            laid.cut([(100..800, 0)]),
            [(0, 100, 604), (604, 768, 96)],
            "a piece cut to the rows it lies in"
        );
        // Chroma's rows follow on in the surface and at its pitch in the cache: one part.
        let laid = laid_at(
            &[plane(0, 704, 704, 2), plane(0x1000, 256, 256, 2)],
            rows_at(256),
        )
        .unwrap();
        assert_eq!(
            laid.cut([(0..0x1200, 0)]),
            [(0, 0, 704), (704, 768, 704), (0x1000, 4096, 512)]
        );
        // The rows of three 704-byte rows in two runs, the second row crossing from one to the
        // next 300 bytes in.
        let runs = [0x10000..0x10000 + 1004, 0x40000..0x40000 + 1108];
        assert_eq!(
            laid_one(&laid_rows()).runs(&runs),
            [
                (0, 0x10000..0x10000 + 704),
                (768, 0x10000 + 704..0x10000 + 1004),
                (768 + 300, 0x40000..0x40000 + 404),
                (1536, 0x40000 + 404..0x40000 + 1108),
            ]
        );
    }

    /// Three rows of 704 texel bytes 704 apart, as CoreAnimation lays an `RGBA16Float` surface
    /// 88 texels wide.
    fn laid_rows() -> [PagesPlane; 1] {
        [plane(0, 704, 704, 3)]
    }

    /// `planes` laid out at RADV's pitch.
    fn laid_one(planes: &[PagesPlane]) -> Repitched {
        laid_at(planes, rows_at(256)).unwrap()
    }

    /// On a device whose linear images lay rows at another pitch than the surface's, a cached
    /// block whose message carries its layout gets a cache laid out at the device's pitch, made
    /// of its plane's rows and the room for those the surface holds below them, with no byte
    /// placed and the bytes between its rows unobserved: its fill and its download through the
    /// block's view move each of the plane's rows between its place in the pages and its place
    /// in the cache, the bytes between the pages' rows left as the guest's CPU wrote them
    #[test]
    fn a_cache_off_the_gpus_pitch_copies_each_row_to_its_place() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_vulkan::core::testkit::impls::device::PADDING_UNOBSERVED_BUFFER;
        let mut r = rig(16);
        let page = r.page;
        r.p.world().lay_linear_rows(Some(256));
        queues(&mut r);
        let mark = r.p.call_log().mark();
        let layout = one_plane(704, 704, 3);
        assert_eq!(
            r.pages_laid_out(
                BLOCK,
                0,
                &[(1, 1)],
                page,
                RGFX_SURFACE_PAGES_CACHED,
                Some(layout)
            ),
            RGFX_STATUS_OK
        );
        let calls = r.p.call_log().since(mark);
        let made: Vec<&Call> = (calls.iter())
            .filter(|c| c.sel == PADDING_UNOBSERVED_BUFFER)
            .collect();
        assert_eq!(made.len(), 1);
        // The surface is one host page long: the plane's three rows and the rows below them
        // whose bytes end in it, 5 at 4 KiB pages and 23 at 16 KiB.
        let held = (page - 704) / 704 + 1;
        assert_eq!(
            (made[0].args[0].clone(), made[0].args[2].clone()),
            (Arg::U64((held * 768).next_multiple_of(4096)), Arg::U64(0)),
            "the rows the surface holds for the plane 768 apart, to the 4 KiB boundary, no byte \
             placed"
        );
        assert_eq!(r.dec.caches().counts().repitched, 1);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        assert_eq!(
            offsets(&r.p.call_log().since(mark)),
            [(0, 0, 704), (704, 768, 704), (1408, 1536, 704)],
            "the fill moves each row in"
        );
        let mark = r.p.call_log().mark();
        (r.dec).surface_download(&r.device, BLOCK, Box::new(|| {}), no_raise());
        assert_eq!(
            offsets(&r.p.call_log().since(mark)),
            [(0, 0, 704), (768, 704, 704), (1536, 1408, 704)],
            "the download moves each row out"
        );
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.filled_bytes, counts.downloaded_bytes),
            (3 * 704, 3 * 704),
            "the texels' bytes moved"
        );

        // A surface whose rows lie at the device's pitch keeps the pages' layout.
        let other = BLOCK + 0x10000;
        let layout = one_plane(768, 704, 3);
        assert_eq!(
            r.pages_laid_out(
                other,
                0,
                &[(4, 1)],
                page,
                RGFX_SURFACE_PAGES_CACHED,
                Some(layout)
            ),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.caches().counts().repitched, 1);
        assert!(r.dec.caches().repitched(other).is_none());
    }

    /// On a device that copies the guest's RAM by its runs, a laid-out cache is filled and
    /// downloaded each in one copy by runs, each part of a row at its own byte of the cache: a
    /// row that crosses from one of the pages' runs into the next is cut in two
    #[test]
    fn a_cache_off_the_gpus_pitch_by_runs_moves_its_rows_in_one_copy() {
        use super::super::surface_pages::tests::one_plane;
        use reims_vgpu_vulkan::core::testkit::impls::blit::{
            BUFFER_TO_GUEST_RAM, GUEST_RAM_RUNS_TO_BUFFER, GUEST_RAM_TO_BUFFER,
        };
        let mut r = rig(8);
        let page = r.page;
        r.p.world().copy_guest_ram(true);
        r.p.world().lay_linear_rows(Some(256));
        queues(&mut r);
        // Eight rows of 704 bytes 704 apart from the surface's first byte, in SCATTERED's pages:
        // row 5 crosses from the first page into the second.
        let layout = one_plane(704, 704, 8);
        assert_eq!(
            r.pages_laid_out(
                BLOCK,
                0,
                &SCATTERED,
                4 * page,
                RGFX_SURFACE_PAGES_CACHED,
                Some(layout)
            ),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        assert!(copied_runs(&calls, GUEST_RAM_TO_BUFFER, 0).is_empty());
        let fill: Vec<&Call> = (calls.iter())
            .filter(|c| c.sel == GUEST_RAM_RUNS_TO_BUFFER)
            .collect();
        assert_eq!(fill.len(), 1, "one copy");
        assert_eq!(fill[0].args[0].as_obj().map(|o| o.0), Some(cache));
        let host = |p: u64| r.ram.host_addr(RAM + p * page).unwrap().addr().to_u64();
        // The surface's bytes from 0 in RAM page 5, from `page` in page 1.
        let at = |byte: u64| match byte < page {
            true => host(5) + byte,
            false => host(1) + byte - page,
        };
        let mut want_at = Vec::new();
        let mut want_runs = Vec::new();
        for row in 0..8u64 {
            let (start, end) = (row * 704, row * 704 + 704);
            let cut = if start < page && end > page {
                page
            } else {
                end
            };
            want_at.push(row * 768);
            want_runs.push(at(start)..at(start) + (cut - start));
            if cut != end {
                want_at.push(row * 768 + (cut - start));
                want_runs.push(at(cut)..at(cut) + (end - cut));
            }
        }
        assert_eq!(fill[0].args[1], Arg::U64s(want_at.clone()));
        assert_eq!(
            copied_runs(&calls, GUEST_RAM_RUNS_TO_BUFFER, 2),
            [want_runs.clone()]
        );

        let mark = r.p.call_log().mark();
        (r.dec).surface_download(&r.device, BLOCK, Box::new(|| {}), no_raise());
        let calls = r.p.call_log().since(mark);
        let out: Vec<&Call> = (calls.iter())
            .filter(|c| c.sel == BUFFER_TO_GUEST_RAM)
            .collect();
        assert_eq!(out.len(), 1, "one copy");
        assert_eq!(out[0].args[1], Arg::U64s(want_at));
        assert_eq!(copied_runs(&calls, BUFFER_TO_GUEST_RAM, 2), [want_runs]);
    }

    /// The decoder places each texture over a buffer over a laid-out cache at the same byte of
    /// the same row of the same plane in the cache, at the cache's pitch, and a two-plane
    /// texture's chroma alike: a texture over a plane's first byte, one at an origin inside a
    /// plane, and one over chroma's; the place a video op writes a picture through is the
    /// cache's, and the place a decode's planes are read from the surface's
    #[test]
    fn textures_over_a_cache_off_the_gpus_pitch_lie_at_its_rows() {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_TEXTURE_FROM_IOSURFACE, RGFX_SURFACE_FACTS_OFFSET, RGFX_SURFACE_NO_WRITERS,
            RgfxSurfaceFacts, RgfxSurfacePlaneLayout, RgfxTextureDescriptor,
            RgfxTextureFromIOSurface,
        };
        use reims_vgpu_vulkan::core::platform::values::SurfaceFacts;
        const SEL: &str = "newTextureWithDescriptor:iosurface:plane:";
        let mut r = rig(16);
        let page = r.page;
        r.p.world().lay_linear_rows(Some(256));
        r.dec.hold_resource_ids(0, 1);
        queues(&mut r);
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 2,
            ..Default::default()
        };
        for (k, p) in yuv().into_iter().enumerate() {
            layout.planes[k] = RgfxSurfacePlaneLayout {
                offset: p.offset,
                bytes_per_row: p.bytes_per_row,
                row_bytes: p.row_bytes,
                rows: p.rows,
            };
        }
        assert_eq!(
            r.pages_laid_out(
                BLOCK,
                0,
                &[(1, 1)],
                page,
                RGFX_SURFACE_PAGES_CACHED,
                Some(layout)
            ),
            RGFX_STATUS_OK
        );
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        let facts = RgfxSurfaceFacts {
            surface_pixel_format: u32::from_be_bytes(*b"420v"),
            plane_count: 2,
            width: 100,
            height: 10,
            chroma_offset: 0x520,
            chroma_bytes_per_row: 128,
            ..RgfxSurfaceFacts::default()
        };
        // Texture `obj_id` of `width` x `height` R8Unorm (10) or RG8Unorm (30) texels over
        // plane `plane` from the surface's byte `offset`, its rows 128 apart.
        let texture = |obj_id: u64, plane: u32, offset: u64, format: u32, size: (u32, u32)| {
            let m = RgfxTextureFromIOSurface {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                    size: (RGFX_SURFACE_FACTS_OFFSET as usize + size_of::<RgfxSurfaceFacts>())
                        as u32,
                    seqno: 0,
                },
                obj_id,
                resource_id: 0x40 + obj_id,
                buffer_obj_id: 10,
                offset,
                bytes_per_row: 128,
                iosurface_id: 0x77,
                plane,
                desc: RgfxTextureDescriptor {
                    pixel_format: format,
                    texture_type: 2,
                    width: size.0,
                    height: size.1,
                    depth: 1,
                    mipmap_level_count: 1,
                    array_length: 1,
                    sample_count: 1,
                    usage: 1,
                    ..RgfxTextureDescriptor::default()
                },
                writers_offset: RGFX_SURFACE_NO_WRITERS,
            };
            let mut bytes = m.as_bytes().to_vec();
            bytes.extend_from_slice(facts.as_bytes());
            bytes
        };
        // What the platform was asked for each texture: its offset and pitch in the buffer, and
        // the facts' chroma place.
        let asked = |r: &Rig, mark: u64| {
            let calls = r.p.call_log().since(mark);
            let made: Vec<&Call> = calls.iter().filter(|c| c.sel == SEL).collect();
            assert_eq!(made.len(), 1);
            (
                made[0].args[2].clone(),
                made[0].args[3].clone(),
                made[0].args[5].clone(),
            )
        };
        let chroma_at = |offset, bytes_per_row| {
            let facts = SurfaceFacts {
                pixel_format: facts.surface_pixel_format,
                plane_count: 2,
                width: 100,
                height: 10,
                chroma_offset: offset,
                chroma_bytes_per_row: bytes_per_row,
                ycbcr_matrix: None,
            };
            Arg::val(&Some(facts))
        };
        // Each texture's rows inside its plane's texels, in R8's bytes.
        r8_texels(&r);
        for (obj_id, plane, offset, format, size, at, why) in [
            (11, 0, 0x20, 10, (100, 10), 0, "luma"),
            (12, 1, 0x520, 30, (50, 5), 4096, "chroma"),
            (
                13,
                0,
                0x20 + 3 * 128 + 8,
                10,
                (40, 4),
                3 * 256 + 8,
                "at (8, 3) in luma",
            ),
        ] {
            let mark = r.p.call_log().mark();
            let message = texture(obj_id, plane, offset, format, size);
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()), "{why}");
            assert_eq!(
                asked(&r, mark),
                (Arg::U64(at), Arg::U64(256), chroma_at(4096, 256)),
                "{why}"
            );
            let place = r.dec.entry(obj_id).and_then(|e| e.place).unwrap();
            assert_eq!(
                (place.offset, place.bytes_per_row, place.in_surface),
                (at, 256, (offset, 128)),
                "{why}"
            );
        }
    }

    /// Where a texture over a plane of a cache laid out at the GPU's pitch lies (`laid_plane`):
    /// over the cache, at the plane's place there, where its texels lie in the plane's; nowhere
    /// in the cache where they pass them. An L008 surface 64 wide in rows 128 bytes apart: R8 of
    /// the plane's own size lies in the cache; RG8 of its whole rows (oracle_surftex's
    /// `l008.fmt.rg8`) passes the plane wider than a cache pitch of 64, and inside one of 256 past
    /// the texels; a texture a row taller, or one whose first byte lies past a row's texels, does
    /// too
    #[test]
    fn a_texture_past_its_planes_texels_lies_in_no_place_of_the_cache() {
        use reims_vgpu_vulkan::core::platform::values::SurfacePlane;
        let surface = SurfacePlane {
            plane: 0,
            offset: 0,
            bytes_per_row: 128,
            planar: false,
            facts: None,
        };
        let at = |offset| SurfacePlane { offset, ..surface };
        for (pitch, why) in [(64, "a cache pitch of 64"), (256, "a cache pitch of 256")] {
            let laid = laid_at(&[plane(0, 128, 64, 64)], rows_at(pitch)).unwrap();
            let fits = super::super::laid_plane(&laid, surface, 64, 64).expect(why);
            assert_eq!((fits.offset, fits.bytes_per_row), (0, pitch), "{why}");
            let row = super::super::laid_plane(&laid, at(3 * 128 + 8), 56, 4).expect(why);
            assert_eq!(
                (row.offset, row.bytes_per_row),
                (3 * pitch + 8, pitch),
                "{why}"
            );
            for (offset, row_bytes, rows, case) in [
                (0, 128, 64, "RG8 of the whole rows"),
                (0, 65, 64, "one byte past the texels"),
                (0, 64, 65, "a row taller"),
                (64, 32, 4, "its first byte past a row's texels"),
            ] {
                assert_eq!(
                    super::super::laid_plane(&laid, at(offset), row_bytes, rows),
                    None,
                    "{case}, {why}"
                );
            }
        }
    }

    /// A rig whose block at [`BLOCK`] is a cached L008 surface 64 wide, 8 rows 128 bytes apart,
    /// on a device that lays linear rows at multiples of `pitch` bytes, with buffer 10 over it
    /// and textures over its plane 0: 11, R8 of the plane's own size, and 12, R8 of the
    /// surface's whole rows (128 texels, the bytes of oracle_surftex's RG8 64 wide); `runs`
    /// copies the guest's RAM by its runs. Each texture's usage is ShaderRead.
    fn wide_rig(pitch: u64, runs: bool) -> Rig {
        use super::super::surface_pages::tests::one_plane;
        let mut r = rig(16);
        let page = r.page;
        r.p.world().lay_linear_rows(Some(pitch));
        r.p.world().copy_guest_ram(runs);
        r.dec.hold_resource_ids(0, 1);
        queues(&mut r);
        assert_eq!(
            r.pages_laid_out(
                BLOCK,
                0,
                &[(1, 1)],
                page,
                RGFX_SURFACE_PAGES_CACHED,
                Some(one_plane(128, 64, 8))
            ),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().repitched(BLOCK).is_some());
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        r8_texels(&r);
        for (obj_id, width) in [(11, 64), (12, 128)] {
            let message = surface_texture(obj_id, 10, 10, (width, 8));
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        }
        r
    }

    /// The `TEXTURE_FROM_IOSURFACE` of texture `obj_id` over plane 0 of surface 0x77, at its
    /// first byte and rows 128 bytes apart, in buffer `buffer`: `format` (10 R8Unorm), `size`
    /// texels, usage ShaderRead.
    pub(crate) fn surface_texture(
        obj_id: u64,
        buffer: u64,
        format: u32,
        size: (u32, u32),
    ) -> Vec<u8> {
        surface_texture_as(obj_id, buffer, format, size, (1, 0))
    }

    /// [`surface_texture`]'s message with `(usage, options)` its descriptor's usage and resource
    /// options.
    pub(crate) fn surface_texture_as(
        obj_id: u64,
        buffer: u64,
        format: u32,
        size: (u32, u32),
        (usage, options): (u32, u32),
    ) -> Vec<u8> {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_TEXTURE_FROM_IOSURFACE, RGFX_SURFACE_NO_WRITERS, RgfxTextureDescriptor,
            RgfxTextureFromIOSurface,
        };
        RgfxTextureFromIOSurface {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                size: size_of::<RgfxTextureFromIOSurface>() as u32,
                seqno: 0,
            },
            obj_id,
            resource_id: 0x40 + obj_id,
            buffer_obj_id: buffer,
            offset: 0,
            bytes_per_row: 128,
            iosurface_id: 0x77,
            plane: 0,
            desc: RgfxTextureDescriptor {
                pixel_format: format,
                texture_type: 2,
                width: size.0,
                height: size.1,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage,
                options,
                ..RgfxTextureDescriptor::default()
            },
            writers_offset: RGFX_SURFACE_NO_WRITERS,
        }
        .as_bytes()
        .to_vec()
    }

    /// `message`, a `TEXTURE_FROM_IOSURFACE`, carrying the facts of a two-plane 4:2:0 surface
    /// `width` by `height` pixels whose plane 1 lies at `chroma` (its first byte and pitch), as a
    /// decoder's output's texture's message does: a texture of its plane's size shows the plane
    /// whole (`video::whole_plane`).
    pub(crate) fn with_facts(
        mut message: Vec<u8>,
        (width, height): (u32, u32),
        chroma: (u64, u64),
    ) -> Vec<u8> {
        use reims_vgpu_graphics::wire::{
            RGFX_SURFACE_FACTS_OFFSET, RGFX_YCBCR_MATRIX_ITU_R_709_2, RgfxSurfaceFacts,
        };
        let facts = RgfxSurfaceFacts {
            surface_pixel_format: u32::from_be_bytes(*b"420v"),
            plane_count: 2,
            width,
            height,
            chroma_offset: chroma.0,
            chroma_bytes_per_row: chroma.1,
            ycbcr_matrix: RGFX_YCBCR_MATRIX_ITU_R_709_2,
            reserved_24: 0,
        };
        message.resize(RGFX_SURFACE_FACTS_OFFSET as usize, 0);
        message.extend_from_slice(facts.as_bytes());
        let size = std::mem::offset_of!(RgfxMsgHeader, size);
        let length = u32::try_from(message.len()).unwrap_or(u32::MAX);
        message[size..size + 4].copy_from_slice(&length.to_le_bytes());
        message
    }

    /// The buffer each `newTextureWithDescriptor:iosurface:plane:` in `calls` was made over, and
    /// its offset and pitch there.
    pub(crate) fn surface_textures(calls: &[Call]) -> Vec<(u64, u64, u64)> {
        (calls.iter())
            .filter(|c| c.sel == "newTextureWithDescriptor:iosurface:plane:")
            .map(|c| {
                let at = |i: usize| c.args[i].as_u64().unwrap_or(u64::MAX);
                (c.obj.0, at(2), at(3))
            })
            .collect()
    }

    /// The id of buffer `buffer`.
    fn id_of(buffer: &<FakePlatform as Platform>::Buffer) -> u64 {
        Arg::obj(buffer).as_obj().unwrap().0
    }

    /// The rig's device describes every pixel format as R8Unorm's, one byte a texel, where the
    /// fake's own answer is four.
    fn r8_texels(r: &Rig) {
        use reims_vgpu_vulkan::core::platform::types::PixelFormatInfo;
        use reims_vgpu_vulkan::core::testkit::Step;
        let r8 = PixelFormatInfo {
            name: Some("MTLPixelFormatR8Unorm".to_owned()),
            block_bytes: 1,
            block_width: 1,
            block_height: 1,
            block_depth: 1,
            ..PixelFormatInfo::default()
        };
        (r.p.script()).always("MTLPixelFormatGetInfoForDevice()", Step::value(r8));
    }

    /// Over a cache laid out at the GPU's pitch, a texture of its plane's own size lies over the
    /// cache, at the cache's pitch, in place; one past the plane's texels there, wider than the
    /// cache's pitch (128-byte rows at a pitch of 64, as MoltenVK lays an L008 surface 64 wide)
    /// or inside it past the texels (at RADV's 256), lies over the block's view of its
    /// pages at the surface's own place and pitch, a Shared texture, where it raised `RowPitch` or
    /// read the cache's own bytes past the texels
    #[test]
    fn a_texture_past_its_planes_texels_lies_over_the_pages_at_their_pitch() {
        for pitch in [64, 256] {
            let mut r = wide_rig(pitch, false);
            let cache = cache_id(&r);
            let mark = r.p.call_log().mark();
            for (obj_id, width) in [(21, 64), (22, 128)] {
                let message = surface_texture(obj_id, 10, 10, (width, 8));
                assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            }
            let mut caches = r.dec.caches();
            let (home, pages) = caches.wide_buffer(BLOCK).expect("a wide home");
            assert!(pages, "over the pages");
            let home = id_of(home);
            assert_ne!(home, cache);
            assert_eq!(
                surface_textures(&r.p.call_log().since(mark)),
                [(cache, 0, pitch), (home, 0, 128)],
                "pitch {pitch}"
            );
            assert_eq!(
                (caches.counts().wide_homes, caches.counts().wide_stand_ins),
                (1, 0)
            );
            drop(caches);
            assert_eq!(
                r.dec.entry(22).and_then(|e| e.place),
                None,
                "no place for video"
            );
        }
    }

    /// A present's texture is one whose every write is the platform's work, on its queue
    /// (`SurfacePresent`'s `queued`), so that the window's draw of it gives the presents' answers
    /// back at its scheduling (`DrawnPresents::after`), only where it lies over its block's
    /// device cache, of a cache the host's video did not make: not over the block's view of its
    /// pages (a wide home there), nor over the pages of a block with no cache, which the guest's
    /// CPU writes, nor over a cache made for the host's video, which writes its pictures with no
    /// work on the queue
    #[test]
    fn a_present_is_queued_only_over_a_device_cache_of_its_own() {
        let queued = |r: &Rig| r.dec.surface_present(0x77).expect("a present").queued;
        let made = |r: &mut Rig, message: &[u8]| {
            assert_eq!(r.dec.decode(&r.device, message).unwrap(), Ok(()));
        };
        // Texture ids of context 0, and R8 texels, as `wide_rig`'s.
        let ready = |r: &mut Rig| {
            r.dec.hold_resource_ids(0, 1);
            r8_texels(r);
        };
        let mut r = cached();
        let page = r.page;
        ready(&mut r);
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        made(&mut r, &surface_texture(11, 10, 10, (32, 8)));
        assert!(queued(&r), "over the cache");

        let mut r = rig(8);
        ready(&mut r);
        assert_eq!(r.pages(BLOCK, &[(1, 2)], 2 * page), RGFX_STATUS_OK);
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        made(&mut r, &surface_texture(11, 10, 10, (32, 8)));
        assert!(!queued(&r), "over the pages of a block with no cache");

        // Texture 12 lies over the pages' view, a later one of the plane's size over the cache.
        let mut r = wide_rig(64, false);
        assert!(!queued(&r), "over the pages' view");
        made(&mut r, &surface_texture(13, 10, 10, (64, 8)));
        assert!(queued(&r), "over the cache again");

        #[cfg(unix)]
        {
            use reims_vgpu_graphics::wire::{RgfxSurfacePlaneLayout, RgfxTextureFromIOSurface};
            use zerocopy::FromBytes as _;
            // NV12 in four pages, as `only_a_cache_made_for_the_hosts_video_gives_it_its_identity`
            // lays it, and a texture over its luma plane.
            let mut layout = RgfxSurfacePagesLayout {
                plane_count: 2,
                ..Default::default()
            };
            layout.planes[0] = RgfxSurfacePlaneLayout {
                offset: 0x20,
                bytes_per_row: 512,
                row_bytes: 480,
                rows: 16,
            };
            layout.planes[1] = RgfxSurfacePlaneLayout {
                offset: 0x20 + 16 * 512,
                bytes_per_row: 512,
                row_bytes: 480,
                rows: 8,
            };
            let mut luma =
                RgfxTextureFromIOSurface::read_from_bytes(&surface_texture(11, 10, 10, (480, 16)))
                    .expect("a texture's message");
            (luma.offset, luma.bytes_per_row) = (0x20, 512);
            for video in [false, true] {
                let mut r = rig(16);
                r.dec.set_unified_memory(true);
                if video {
                    r.dec.set_dma_buf_caches();
                }
                ready(&mut r);
                let world = Arc::clone(r.p.world());
                world.answer_surface_pages(PagesInPlace::No("off the device's alignment".into()));
                assert_eq!(
                    r.pages_asking(BLOCK, &[(1, 4)], 4 * page, Some(layout)),
                    RGFX_STATUS_CACHE
                );
                assert_eq!(
                    r.pages_cached(BLOCK, &[(1, 4)], 4 * page, true),
                    RGFX_STATUS_OK
                );
                assert_eq!(r.dec.caches().identity(BLOCK).is_some(), video);
                assert_eq!(r.buffer(10, BLOCK, 4 * page), Ok(()));
                made(&mut r, luma.as_bytes());
                assert!(
                    (r.dec.entry(11)).is_some_and(|e| e.over_cache || e.shape.is_some()),
                    "over the cache or a shape of it, video {video}"
                );
                assert_eq!(
                    queued(&r),
                    !video,
                    "a cache made for the host's video: {video}"
                );
            }
        }
    }

    /// Command buffer `cb_obj_id` on queue 1 that uses [`BLOCK`] at generation 0, writing where
    /// `writes`, and holds one blit encoder of `op`'s.
    pub(crate) fn blit_with(r: &mut Rig, cb_obj_id: u64, writes: bool, op: (u16, Vec<u8>)) {
        blits_with(r, cb_obj_id, writes, &[op]);
    }

    /// [`blit_with`] of a blit encoder of the ops `ops`, in order.
    pub(crate) fn blits_with(r: &mut Rig, cb_obj_id: u64, writes: bool, ops: &[(u16, Vec<u8>)]) {
        use reims_vgpu_graphics::ops::RGFX_OP_ENCODER_BEGIN_BLIT;
        encoder_with(r, cb_obj_id, writes, RGFX_OP_ENCODER_BEGIN_BLIT, ops);
    }

    /// [`blit_with`] of one encoder that the op `begin` opens, with no body, of the ops `ops`, in
    /// order.
    pub(crate) fn encoder_with(
        r: &mut Rig,
        cb_obj_id: u64,
        writes: bool,
        begin: u16,
        ops: &[(u16, Vec<u8>)],
    ) {
        use reims_vgpu_graphics::ops::RGFX_OP_ENCODER_END;
        use zerocopy::FromBytes as _;
        let op_of = |tag: u16, body: &[u8]| {
            let mut v = RgfxOpHeader {
                tag,
                flags: 0,
                len: (8 + body.len()) as u32,
            }
            .as_bytes()
            .to_vec();
            v.extend_from_slice(body);
            v
        };
        let mut message = surfaces_message(1, cb_obj_id, &[(BLOCK, 0, writes)], false);
        let mut encoded = op_of(begin, &[]);
        for (tag, body) in ops {
            encoded.extend(op_of(*tag, body.as_slice()));
        }
        encoded.extend(op_of(RGFX_OP_ENCODER_END, &[]));
        let ops = encoded;
        let op_bytes = message.len() - RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len();
        message.extend_from_slice(&ops);
        let mut m = RgfxCommandBuffer::read_from_prefix(&message).unwrap().0;
        m.header.size = message.len() as u32;
        m.op_bytes = op_bytes as u64;
        message[..size_of::<RgfxCommandBuffer>()].copy_from_slice(m.as_bytes());
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
    }

    /// A blit copy of texture `from`'s slices into `to`'s.
    fn slices(from: u64, to: u64) -> (u16, Vec<u8>) {
        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_TEXTURE_SLICES, RgfxBlitOpCopyTextureSlices,
        };
        let m = RgfxBlitOpCopyTextureSlices {
            source_texture_obj_id: from,
            destination_texture_obj_id: to,
            slice_count: 1,
            level_count: 1,
            ..Default::default()
        };
        (RGFX_OP_BLIT_COPY_TEXTURE_SLICES, m.as_bytes().to_vec())
    }

    /// Each row of the wide rig's surface: its first byte in the surface, at the pages' pitch,
    /// and in the cache, at `pitch`, and its texels' bytes.
    fn wide_rows(pitch: u64) -> Vec<(u64, u64, u64)> {
        (0..8).map(|row| (row * 128, row * pitch, 64)).collect()
    }

    /// An encoder that writes a surface through a texture past its plane's texels, over the
    /// block's wide home, is followed in its command buffer by a copy of the home's texel rows
    /// into the cache, before the next encoder, so a texture over the cache reads the write
    /// there, as the Macs' next encoders read it (Q37); one that writes through a texture over
    /// the cache is followed by a copy of the cache's texel rows into the home; an encoder that
    /// writes neither (a copy out of the surface into another texture) copies nothing
    #[test]
    fn an_encoders_write_through_either_texture_reaches_the_other() {
        let mut r = wide_rig(256, false);
        let cache = cache_id(&r);
        let home = id_of(r.dec.caches().wide_buffer(BLOCK).unwrap().0);
        // A command buffer that makes the cache's first fill, before the marks.
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);

        let mark = r.p.call_log().mark();
        blit_with(&mut r, 0x101, true, slices(11, 12));
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            copies(&calls),
            vec![(home, cache); 8],
            "the home's rows into the cache"
        );
        let into_cache: Vec<(u64, u64, u64)> = wide_rows(256);
        assert_eq!(offsets(&calls), into_cache);

        let mark = r.p.call_log().mark();
        blit_with(&mut r, 0x102, true, slices(12, 11));
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            copies(&calls),
            vec![(cache, home); 8],
            "the cache's rows into the home"
        );
        let into_home: Vec<(u64, u64, u64)> = (wide_rows(256).into_iter())
            .map(|(surface, in_cache, bytes)| (in_cache, surface, bytes))
            .collect();
        assert_eq!(offsets(&calls), into_home);

        // An encoder that only synchronizes the wide texture writes neither side: nothing goes
        // between the home and the cache. The synchronize copies the cache's write into the
        // pages, its texel rows ("Synchronized surfaces").
        let pages = pages_id(&r);
        let mark = r.p.call_log().mark();
        blit_with(&mut r, 0x103, false, sync_texture(12));
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            copies(&calls),
            vec![(cache, pages); 8],
            "the cache's rows into the pages alone"
        );
        assert_eq!(r.dec.caches().counts().wide_copies, 2);
        assert_eq!(r.dec.caches().counts().synchronized, 1);
    }

    /// A view of a texture past its plane's texels lies over the wide home as its parent does:
    /// an encoder that writes through it is followed by a copy of the home's texel rows into
    /// the cache, as one that writes through its parent is
    #[test]
    fn a_write_through_a_view_of_a_wide_texture_reaches_the_cache() {
        use reims_vgpu_graphics::wire::{RGFX_CMD_TEXTURE_VIEW, RgfxTextureView};
        let mut r = wide_rig(256, false);
        let cache = cache_id(&r);
        let home = id_of(r.dec.caches().wide_buffer(BLOCK).unwrap().0);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        let view = RgfxTextureView {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_VIEW,
                size: size_of::<RgfxTextureView>() as u32,
                seqno: 0,
            },
            obj_id: 13,
            parent_obj_id: 12,
            resource_id: 0x40 + 13,
            pixel_format: 10,
            ..RgfxTextureView::default()
        };
        assert_eq!(r.dec.decode(&r.device, view.as_bytes()).unwrap(), Ok(()));
        let mark = r.p.call_log().mark();
        blit_with(&mut r, 0x101, true, slices(11, 13));
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls), vec![(home, cache); 8]);
        assert_eq!(offsets(&calls), wide_rows(256));
    }

    /// The wide rig's textures 11 and 12 made again Untracked (resource options 0x100), with usage
    /// ShaderRead and RenderTarget, as oracle_surftex's aliasing cases make them.
    fn untracked_wide_rig() -> Rig {
        let mut r = wide_rig(256, false);
        for (obj_id, width) in [(11, 64), (12, 128)] {
            let message = surface_texture_as(obj_id, 10, 10, (width, 8), (0x5, 0x100));
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        }
        r
    }

    /// An encoder that writes through a texture over a laid-out cache, Untracked, updates a fence
    /// as it ends, and the copy of its write into the wide home waits for that fence before its
    /// rows: so the copy follows the write, where it ran beside an Untracked writer and copied
    /// the rows from before it (oracle_surftex `alias.narrow-clear.wide.fence` on RADV)
    #[test]
    fn a_writing_encoder_updates_the_fence_its_copies_wait_for() {
        let mut r = untracked_wide_rig();
        let cache = cache_id(&r);
        let home = id_of(r.dec.caches().wide_buffer(BLOCK).unwrap().0);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        let mark = r.p.call_log().mark();
        blit_with(&mut r, 0x101, true, slices(12, 11));
        let calls = r.p.call_log().since(mark);
        let fences: Vec<(&str, Option<u64>)> = (calls.iter())
            .filter(|c| ["updateFence:", "waitForFence:", "endEncoding", COPY].contains(&c.sel))
            .map(|c| (c.sel, c.args.first().and_then(|a| a.as_obj()).map(|o| o.0)))
            .collect();
        let fence = fences
            .iter()
            .find(|(sel, _)| *sel == "updateFence:")
            .and_then(|(_, f)| *f)
            .expect("the writer updates a fence");
        let sels: Vec<&str> = fences.iter().map(|(sel, _)| *sel).collect();
        let mut want = vec!["updateFence:", "endEncoding", "waitForFence:"];
        want.extend([COPY; 8]);
        want.push("endEncoding");
        assert_eq!(sels, want);
        assert_eq!(
            fences[2].1,
            Some(fence),
            "the copy waits for the writer's fence"
        );
        assert_eq!(
            copies(&calls),
            vec![(cache, home); 8],
            "the cache's rows into the home"
        );
    }

    /// A blit that reads the texture past the plane's texels and writes the one of the plane's
    /// own size (or writes neither) is no write of the home, whatever the textures' usage: only
    /// the cache's rows go into the home, and nothing into the cache. Counted as a write by its
    /// RenderTarget usage, the home's rows from before the write were copied over the cache's
    /// write, which the surface then lost (oracle_surftex `alias.narrow-clear.wide.fence`). A
    /// synchronize of the wide texture copies the cache's rows into the pages alone
    /// ("Synchronized surfaces")
    #[test]
    fn a_blit_reading_the_wide_texture_copies_nothing_into_the_cache() {
        let mut r = untracked_wide_rig();
        let cache = cache_id(&r);
        let home = id_of(r.dec.caches().wide_buffer(BLOCK).unwrap().0);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        let mark = r.p.call_log().mark();
        blit_with(&mut r, 0x101, true, slices(12, 11));
        assert_eq!(
            copies(&r.p.call_log().since(mark)),
            vec![(cache, home); 8],
            "the narrow texture's write alone"
        );
        let pages = pages_id(&r);
        let mark = r.p.call_log().mark();
        blit_with(&mut r, 0x102, false, sync_texture(12));
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            copies(&calls),
            vec![(cache, pages); 8],
            "into the pages alone"
        );
        assert!(
            !calls.iter().any(|c| c.sel == "updateFence:"),
            "no write, no fence"
        );
    }

    /// A blit synchronizing texture `texture`, which writes nothing of it.
    fn sync_texture(texture: u64) -> (u16, Vec<u8>) {
        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE, RgfxBlitOpSynchronizeTexture,
        };
        let m = RgfxBlitOpSynchronizeTexture {
            texture_obj_id: texture,
            ..Default::default()
        };
        (RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE, m.as_bytes().to_vec())
    }

    /// On a device that copies the guest's RAM by its runs, the block's first texture past its
    /// plane's texels makes the block's view, which the texture lies over; the cache's copies
    /// go through the view from then on, never by runs beside a texture over the view
    #[test]
    fn a_wide_texture_over_a_cache_by_runs_makes_its_view() {
        use reims_vgpu_vulkan::core::testkit::impls::blit::{
            BUFFER_TO_GUEST_RAM, GUEST_RAM_RUNS_TO_BUFFER,
        };
        let mut r = wide_rig(64, true);
        let cache = cache_id(&r);
        let (home, pages) = r
            .dec
            .caches()
            .wide_buffer(BLOCK)
            .map(|(b, p)| (id_of(b), p))
            .unwrap();
        assert!(pages);
        assert_ne!(home, cache);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        (r.dec).surface_download(&r.device, BLOCK, Box::new(|| {}), no_raise());
        let calls = r.p.call_log().since(mark);
        assert!(
            !calls
                .iter()
                .any(|c| c.sel == GUEST_RAM_RUNS_TO_BUFFER || c.sel == BUFFER_TO_GUEST_RAM),
            "no copy by runs"
        );
        assert_eq!(
            copies(&calls).first(),
            Some(&(home, cache)),
            "the fill, through the view"
        );
        assert_eq!(
            copies(&calls).last(),
            Some(&(cache, home)),
            "the download, through it"
        );
    }

    /// A deferred block's cache laid out at the GPU's pitch, whose pages are not named, has no
    /// view: a texture past its plane's texels lies over a Private stand-in of the surface's
    /// layout, made as zeros, which the first command buffer that uses the block fills with the
    /// cache's texel rows before its work; a fill of the cache leaves the stand-in to take them
    /// again
    #[test]
    fn a_wide_texture_over_a_deferred_block_lies_over_a_stand_in() {
        use super::super::surface_pages::tests::one_plane;
        let mut r = rig(16);
        let page = r.page;
        r.p.world().lay_linear_rows(Some(64));
        r.dec.hold_resource_ids(0, 1);
        r.dec.set_deferred_budget(8 * page);
        queues(&mut r);
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        assert_eq!(
            r.pages_of_runs(BLOCK, 0, &[], page, flags, Some(one_plane(128, 64, 8))),
            RGFX_STATUS_OK
        );
        assert_eq!(r.buffer(10, BLOCK, page), Ok(()));
        let cache = cache_id(&r);
        let mark = r.p.call_log().mark();
        r8_texels(&r);
        let message = surface_texture(12, 10, 10, (128, 8));
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        let (home, pages) = r
            .dec
            .caches()
            .wide_buffer(BLOCK)
            .map(|(b, p)| (id_of(b), p))
            .unwrap();
        assert!(!pages, "a stand-in");
        assert_eq!(r.dec.caches().counts().wide_stand_ins, 1);
        assert_eq!(
            surface_textures(&r.p.call_log().since(mark)),
            [(home, 0, 128)]
        );
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            copies(&calls),
            vec![(cache, home); 8],
            "the cache's rows into it"
        );
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        assert!(copies(&r.p.call_log().since(mark)).is_empty(), "taken once");
    }

    /// A copy out of a cache by runs that the platform refuses, at a download, makes the block's
    /// view there and then and copies the cache into the pages through it, so the command
    /// buffer's write is not lost, and the release that follows has nothing more to copy
    #[test]
    fn a_refused_download_by_runs_copies_through_a_view() {
        use reims_vgpu_vulkan::core::testkit::Step;
        use reims_vgpu_vulkan::core::testkit::impls::blit::BUFFER_TO_GUEST_RAM;
        let mut r = cached_by_runs();
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.script().push(BUFFER_TO_GUEST_RAM, Step::value(false));
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        let mark = r.p.call_log().mark();
        r.dec.surface_download(
            &r.device,
            BLOCK,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        let calls = r.p.call_log().since(mark);
        let sels: Vec<&str> = (calls.iter())
            .map(|c| c.sel)
            .filter(|s| [BUFFER_TO_GUEST_RAM, "newBufferWithDescriptor:", COPY].contains(s))
            .collect();
        assert_eq!(
            sels,
            [BUFFER_TO_GUEST_RAM, "newBufferWithDescriptor:", COPY]
        );
        let out = copies(&calls);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, cache, "out of the cache, into the view");
        assert!(!done.load(Ordering::SeqCst));
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst), "once the pages hold the write");
        let released = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&released);
        let mark = r.p.call_log().mark();
        r.dec.block_released(
            &r.device,
            BLOCK,
            0,
            || (),
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        assert!(released.load(Ordering::SeqCst), "nothing more to copy");
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        let counts = r.dec.caches().counts();
        assert_eq!((counts.downloads, counts.runs_refused), (1, 1));
    }

    /// A copy of a cache into its pages that the platform refuses, here through the view its
    /// refused copy by runs made, leaves the cache as not copied: the download is answered
    /// refused, never done over the pages' older bytes, counted under its own code, and the next
    /// download copies the cache again and is answered done
    #[test]
    fn a_download_whose_copy_into_its_pages_the_platform_refuses_is_refused() {
        use reims_vgpu_vulkan::core::testkit::Step;
        use reims_vgpu_vulkan::core::testkit::impls::blit::BUFFER_TO_GUEST_RAM;
        let mut r = cached_by_runs();
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.script().push(BUFFER_TO_GUEST_RAM, Step::value(false));
        r.p.script().push(COPY, Step::Nil);
        let before = counted("surface-copy-refused");
        let (done, refused) = download_answered(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(refused.load(Ordering::SeqCst), "refused");
        assert!(!done.load(Ordering::SeqCst), "never done");
        assert_eq!(counted("surface-copy-refused"), before + 1);
        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        let out = copies(&r.p.call_log().since(mark));
        assert_eq!(out.len(), 1, "copied again");
        assert_eq!(out[0].0, cache);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
    }

    /// A block named by its runs that the platform makes no cache for takes its view then, and
    /// its buffers lie over the view
    #[test]
    fn a_block_by_runs_with_no_cache_takes_its_view() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let mut r = rig(8);
        let page = r.page;
        r.p.world().copy_guest_ram(true);
        r.p.script().push("newBufferWithLength:options:", Step::Nil);
        assert_eq!(
            r.pages_cached(BLOCK, &SCATTERED, 4 * page, true),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.caches().len(), 0);
        assert_eq!(r.dec.views_of_surfaces().len().0, 1, "its view");
        assert_eq!(r.buffer(10, BLOCK, 4 * page), Ok(()));
    }

    /// Each transfer command buffer's copies of the block's cache, as (copies by runs asked,
    /// copies through a view), from `commandBuffer` to its `commit`.
    fn copies_per_command_buffer(calls: &[Call]) -> Vec<(usize, usize)> {
        use reims_vgpu_vulkan::core::testkit::impls::blit::{
            BUFFER_TO_GUEST_RAM, GUEST_RAM_TO_BUFFER,
        };
        let mut out = Vec::new();
        let mut open: Option<(usize, usize)> = None;
        for c in calls {
            match c.sel {
                "commandBuffer" => open = Some((0, 0)),
                GUEST_RAM_TO_BUFFER | BUFFER_TO_GUEST_RAM => {
                    if let Some(o) = open.as_mut() {
                        o.0 += 1;
                    }
                }
                COPY => {
                    if let Some(o) = open.as_mut() {
                        o.1 += 1;
                    }
                }
                "commit" => out.extend(open.take().filter(|&o| o != (0, 0))),
                _ => {}
            }
        }
        out
    }

    /// A copy by runs and one through the view never share a command buffer, as the runtime
    /// orders the one against nothing over the other's mapping: a fill by runs has its own, a
    /// download whose copy by runs is refused copies through the view in its own, the refused
    /// copy having encoded nothing, and every copy after it goes through the view, each in its own
    #[test]
    fn a_copy_by_runs_and_one_through_the_view_never_share_a_command_buffer() {
        use reims_vgpu_vulkan::core::testkit::Step;
        use reims_vgpu_vulkan::core::testkit::impls::blit::BUFFER_TO_GUEST_RAM;
        let mut r = cached_by_runs();
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        r.p.script().push(BUFFER_TO_GUEST_RAM, Step::value(false));
        let done = download(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        use_surfaces(&mut r, 2, 0x101, &[(BLOCK, 2, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let done = download(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        assert_eq!(
            copies_per_command_buffer(&r.p.call_log().since(mark)),
            [(1, 0), (1, 1), (0, 1), (0, 1)],
            "a fill by runs; the refused download, through the view; a fill and a download \
             through it"
        );
        assert_eq!(r.dec.caches().counts().runs_refused, 1);
    }

    /// A deferred block's pages, named on a device that copies the guest's RAM by its runs, are
    /// taken by their runs, with no view: the cache keeps its bytes, and the download that
    /// follows copies the GPU's write out of it by them
    #[test]
    fn a_deferred_blocks_pages_are_taken_by_their_runs() {
        use reims_vgpu_vulkan::core::testkit::impls::blit::BUFFER_TO_GUEST_RAM;
        let mut r = deferring(8);
        let page = r.page;
        r.p.world().copy_guest_ram(true);
        assert_eq!(defer(&mut r, BLOCK, 4 * page), RGFX_STATUS_OK);
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            attach(&mut r, BLOCK, 3, &SCATTERED, 4 * page),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.views_of_surfaces().len(), (0, 0), "no view");
        assert_eq!(cache_id(&r), cache);
        assert_eq!(r.dec.caches().counts().attached, 1);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "no copy through a view");
        let out = copied_runs(&calls, BUFFER_TO_GUEST_RAM, 2);
        assert_eq!(out.len(), 1);
        let from = (calls.iter())
            .find(|c| c.sel == BUFFER_TO_GUEST_RAM)
            .unwrap();
        assert_eq!(from.args[0].as_obj().map(|o| o.0), Some(cache));
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
    }

    /// A use of a block with no cache does nothing
    #[test]
    fn a_use_of_a_block_without_a_cache_does_nothing() {
        let mut r = cached();
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK + 0x8000, 0, true)]);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty());
        assert!(events(&calls, SIGNAL).is_empty());
    }

    /// `fillBuffer:range:value:`.
    const FILL: &str = "fillBuffer:range:value:";

    /// A `SURFACE_PAGES` of the deferred block at `block`, of `length` bytes and no runs; its
    /// answer.
    fn defer(r: &mut Rig, block: u64, length: u64) -> u32 {
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        r.pages_flagged(block, 0, &[], length, flags)
    }

    /// A `SURFACE_PAGES` naming the pages of the deferred block at `block`, `runs` as
    /// [`Rig::pages`]'s, from context `context`; its answer.
    fn attach(r: &mut Rig, block: u64, context: u32, runs: &[(u64, u64)], length: u64) -> u32 {
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_ATTACH;
        r.pages_flagged(block, context, runs, length, flags)
    }

    /// A rig of [`rig`]'s with a deferred budget of `budget` pages, and command queues 1 and 2.
    fn deferring(budget: u64) -> Rig {
        let mut r = rig(8);
        r.dec.set_deferred_budget(budget * r.page);
        queues(&mut r);
        r
    }

    /// The `SURFACE_PAGES` of the deferred block at `block`, of `length` bytes and no runs, as
    /// [`defer`] sends it.
    fn deferral(block: u64, length: u64) -> RgfxSurfacePages {
        RgfxSurfacePages {
            header: RgfxMsgHeader {
                r#type: reims_vgpu_graphics::wire::RGFX_CMD_SURFACE_PAGES,
                size: size_of::<RgfxSurfacePages>() as u32,
                seqno: 0,
            },
            context: 0,
            run_count: 0,
            block_offset: block,
            block_size: 0x2000,
            runs_offset: block + 0x1000,
            length,
        }
    }

    /// Holds the next cache's buffer the platform is asked to make (one of no layout, made as
    /// any buffer), as the driver holds a make that takes a new block of the device's memory:
    /// the hold.
    fn hold_next_cache_make(r: &Rig) -> HeldCall {
        let made = HeldCall::new();
        r.p.faults().at(
            "MTLDevice",
            "newBufferWithLength:options:",
            0,
            Fault::Hold(made.clone()),
        );
        made
    }

    /// A cache's buffer is made with the caches' lock let go of: while the platform holds a
    /// deferred block's make, as a driver holds one that takes a new block of the device's
    /// memory (8 to 28 ms on a Radeon 780M), a command buffer that names another block's cache is
    /// decoded, rather than waiting for the make to end; the deferral then gets its cache
    #[test]
    fn a_begin_waits_for_no_cache_s_make() {
        let r = cached();
        let page = r.page;
        r.dec.set_deferred_budget(8 * page);
        let made = hold_next_cache_make(&r);
        let deferred = BLOCK + 0x8000;
        let m = deferral(deferred, 2 * page);
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        let message = surfaces_message(1, 0x100, &[(BLOCK, 0, false)], true);
        let (tx, rx) = std::sync::mpsc::channel();
        let answer = std::thread::scope(|scope| {
            let deferring = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            let deferral = scope
                .spawn(move || deferring.surface_pages_laid_out(&device, &m, &[], flags, None));
            assert!(
                made.reached(std::time::Duration::from_secs(5)),
                "the deferral's cache is being made"
            );
            let mut begin = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            scope.spawn(move || tx.send(begin.decode(&device, &message).unwrap()).unwrap());
            let decoded = rx.recv_timeout(std::time::Duration::from_secs(2));
            made.open();
            assert_eq!(decoded, Ok(Ok(())), "decoded while the make was held");
            deferral.join().unwrap()
        });
        assert_eq!(answer, RGFX_STATUS_OK, "the deferral's answer");
        let mut caches = r.dec.caches();
        assert!(caches.has(deferred), "its cache, taken once made");
        assert_eq!(caches.counts().deferred, 1);
    }

    /// A deferred block's cache is made where the deferred caches' budget has room for it, with
    /// the caches' lock let go of, and taken under it where the budget still has room: one whose
    /// room another deferral took while it was made is refused, as a deferral without room is,
    /// counted, and its buffer let go of; the other keeps its cache
    #[test]
    fn a_deferral_whose_room_went_while_its_cache_was_made_is_refused() {
        let r = deferring(2);
        let page = r.page;
        let buffers = r.p.world().live("MTLBuffer").len();
        let made = hold_next_cache_make(&r);
        let (first, second) = (BLOCK, BLOCK + 0x8000);
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        let (tx, rx) = std::sync::mpsc::channel();
        let answers = std::thread::scope(|scope| {
            let deferring = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            let m = deferral(first, 2 * page);
            let held = scope
                .spawn(move || deferring.surface_pages_laid_out(&device, &m, &[], flags, None));
            assert!(
                made.reached(std::time::Duration::from_secs(5)),
                "the first deferral's cache is being made"
            );
            // The second takes the budget's room meanwhile, its own make not held.
            let deferring = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            let m = deferral(second, 2 * page);
            scope.spawn(move || {
                let answer = deferring.surface_pages_laid_out(&device, &m, &[], flags, None);
                tx.send(answer).unwrap();
            });
            let second_answer = rx.recv_timeout(std::time::Duration::from_secs(2));
            made.open();
            (held.join().unwrap(), second_answer)
        });
        assert_eq!(answers, (RGFX_STATUS_REFUSED, Ok(RGFX_STATUS_OK)));
        let mut caches = r.dec.caches();
        assert!(!caches.has(first), "no cache for the refused deferral");
        assert!(caches.has(second));
        let counts = caches.counts();
        assert_eq!((counts.deferred, counts.deferred_refused), (1, 1));
        drop(caches);
        assert_eq!(
            r.p.world().live("MTLBuffer").len(),
            buffers + 1,
            "the second's cache alone: the refused one's buffer let go of"
        );
    }

    /// The transfer queue's command buffers are committed with the caches' lock let go of, in the
    /// order their copies were encoded: while the platform holds a fill's commit, as the Vulkan
    /// platform's commit holds it for its sync of the guest's copied pages (2.4 ms a commit, up to
    /// 9.4 ms, on a Radeon 780M), a command buffer on another queue that fills another block's
    /// cache is decoded and its fill encoded; its commit follows the held one, so the transfer
    /// event's values are signalled in order
    #[test]
    fn a_transfer_queues_commits_signal_in_value_order_with_the_caches_lock_let_go_of() {
        let mut r = cached();
        let page = r.page;
        let other = BLOCK + 0x8000;
        assert_eq!(
            r.pages_cached(other, &[(4, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        let held = HeldCall::new();
        (r.p.faults()).at("MTLCommandBuffer", "commit", 0, Fault::Hold(held.clone()));
        let mark = r.p.call_log().mark();
        let first = surfaces_message(1, 0x100, &[(BLOCK, 1, false)], false);
        let second = surfaces_message(2, 0x200, &[(other, 1, false)], false);
        let (encoded, decoded) = std::thread::scope(|scope| {
            let mut filling = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            let one = scope.spawn(move || filling.decode(&device, &first).unwrap());
            assert!(
                held.reached(std::time::Duration::from_secs(5)),
                "the first fill's commit is held"
            );
            let mut filling = r.dec.sender(None, super::super::Sinks::default());
            let device = r.device.clone_ref();
            let two = scope.spawn(move || filling.decode(&device, &second).unwrap());
            // The first's commit is held until it opens: a fill that waited for it never encodes
            // here.
            let encoded = crate::graphics::tests::eventually(|| {
                events(&r.p.call_log().since(mark), SIGNAL).len() >= 2
            });
            held.open();
            (encoded, (one.join().unwrap(), two.join().unwrap()))
        });
        assert_eq!(decoded, (Ok(()), Ok(())));
        assert!(
            encoded,
            "the second fill encoded while the first's commit was held"
        );
        let calls = r.p.call_log().since(mark);
        let transfer = events(&calls, SIGNAL)[0].0;
        let signalled: HashMap<_, u64> = (calls.iter())
            .filter(|c| c.sel == SIGNAL && c.args[0].as_obj().map(|o| o.0) == Some(transfer))
            .map(|c| (c.obj, c.args[1].as_u64().unwrap_or(0)))
            .collect();
        let committed: Vec<u64> = (calls.iter())
            .filter(|c| c.sel == "commit")
            .filter_map(|c| signalled.get(&c.obj).copied())
            .collect();
        assert_eq!(
            committed,
            [1, 2],
            "the transfer queue's commits, in value order"
        );
    }

    /// A rig whose caches' copies are staged, with command queues 1 and 2, and whose block at
    /// [`BLOCK`] is two pages of a surface, marked cached; the block's length.
    fn staged_cached() -> (Rig, u64) {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        queues(&mut r);
        let length = 2 * r.page;
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        (r, length)
    }

    /// Where the caches' copies are staged, a download asked while a writer of the cache is
    /// still walked, copied once the writer is done with (its finish, or its uses let go of
    /// unrun), has the pieces its copy lacks made by that thread with the caches' lock let go of,
    /// and reserved for its block: the copy takes them, and makes none under the lock
    /// ([`PIECE_MAKES_LOCKED`])
    #[test]
    fn a_copy_behind_a_writer_makes_its_pieces_with_the_caches_lock_let_go_of() {
        for finished in [true, false] {
            let (mut r, _) = staged_cached();
            // The use writes the cache, and its fill's piece stays in flight: no spare holds one.
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
            let queue = r.device.new_command_queue().unwrap();
            let cb = queue.command_buffer(ON).unwrap().unwrap();
            let writes = [RgfxOpSurfaceUse {
                flags: RGFX_SURFACE_USE_WRITES,
                ..reading(BLOCK, 0)[0]
            }];
            let caches = &r.dec.surface_caches;
            let (_, uses) = caches.before(&r.device, &cb, &writes, &NO_REACH).unwrap();
            let (asked, _) = try_download(&r, BLOCK);
            assert!(asked, "made once the writer is done with");
            let locked = counted(PIECE_MAKES_LOCKED);
            let mark = r.p.call_log().mark();
            match finished {
                true => (caches.finish(&r.device, 7, None, &cb, uses.unwrap(), || cb.commit(ON)))
                    .unwrap(),
                false => drop(uses),
            }
            let calls = r.p.call_log().since(mark);
            assert_eq!(copies(&calls).len(), 1, "finished {finished}: its copy");
            let here = std::thread::current().name().map(str::to_owned);
            assert!(
                (calls.iter())
                    .filter(|c| c.sel == SCRATCH_BUFFER)
                    .all(|c| c.thread == here),
                "finished {finished}: its pieces, made by the thread that let go of the writer"
            );
            assert_eq!(
                counted(PIECE_MAKES_LOCKED),
                locked,
                "finished {finished}: none made under the lock"
            );
        }
    }

    /// Where the caches' copies are staged, a block named again over the same pages, which
    /// copies what a buffer wrote of its cache into its pages and then fills the cache again
    /// under the caches' lock, has the pieces both copies lack made with the lock let go of, and
    /// reserved for its block: the copy out takes them, the fill what it left, and neither makes
    /// one under the lock ([`PIECE_MAKES_LOCKED`])
    #[test]
    fn a_block_named_again_makes_its_copies_pieces_with_the_caches_lock_let_go_of() {
        let (mut r, length) = staged_cached();
        // The use writes the cache, and its fill's piece stays in flight: no spare holds one.
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let locked = counted(PIECE_MAKES_LOCKED);
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            copies(&calls).len(),
            2,
            "its write copied out, then its fill"
        );
        let made = scratch_made(&calls);
        let lens = pack(std::iter::once(0..length), PIECE).lens;
        assert!(
            made.len() <= 2 * lens.len(),
            "{made:?}: one copy's pieces each"
        );
        assert_eq!(
            counted(PIECE_MAKES_LOCKED),
            locked,
            "none made under the lock"
        );
    }

    /// Where the caches' copies are staged, a first fill made under the caches' lock (one the
    /// work of a command buffer in the context of the first buffer over the cache reaches, or a
    /// buffer over it in another context makes) and a refill after a recovery of the device have
    /// the pieces they lack made with the lock let go of, and reserved for their blocks: the fill
    /// takes them, and makes none under the lock ([`PIECE_MAKES_LOCKED`])
    #[test]
    fn a_fill_made_under_the_lock_makes_its_pieces_with_the_lock_let_go_of() {
        for case in ["work", "another context", "recovery"] {
            let (mut r, length) = staged_cached();
            if case == "recovery" {
                // Its fill's piece stays in flight: no spare holds one.
                use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
                r.p.world().recover();
            } else {
                assert_eq!(r.buffer(10, BLOCK, length), Ok(()));
            }
            let locked = counted(PIECE_MAKES_LOCKED);
            let mark = r.p.call_log().mark();
            match case {
                "another context" => {
                    let caches = Arc::clone(&r.dec.surface_caches);
                    caches.buffer_made(&r.device, BLOCK, Some(7)).unwrap();
                }
                _ => assert_eq!(r.dec.decode(&r.device, &blit_work(0x101)).unwrap(), Ok(())),
            }
            let calls = r.p.call_log().since(mark);
            let filled = copies(&calls);
            assert_eq!(filled.len(), 1, "{case}: the fill");
            assert_eq!(filled[0].1, cache_id(&r), "{case}: into the cache");
            assert_eq!(
                counted(PIECE_MAKES_LOCKED),
                locked,
                "{case}: none made under the lock"
            );
        }
    }

    /// Command queues 1 and 2.
    pub(crate) fn queues(r: &mut Rig) {
        for obj_id in [1, 2] {
            let queue = RgfxQueueCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_QUEUE_CREATE,
                    size: size_of::<RgfxQueueCreate>() as u32,
                    seqno: 0,
                },
                obj_id,
                ..RgfxQueueCreate::default()
            };
            assert_eq!(r.dec.decode(&r.device, queue.as_bytes()).unwrap(), Ok(()));
        }
    }

    /// `SURFACE_DOWNLOAD` of the block at `block`, and whether it was answered.
    pub(crate) fn download(r: &Rig, block: u64) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        r.dec.surface_download(
            &r.device,
            block,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        done
    }

    /// A download of the block at `block`'s cache, as [`download`]: whether it was answered
    /// done, and whether refused (its `failed` given).
    pub(crate) fn download_answered(r: &Rig, block: u64) -> (Arc<AtomicBool>, Arc<AtomicBool>) {
        let (done, refused) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let (set, refuse) = (Arc::clone(&done), Arc::clone(&refused));
        r.dec.surface_download(
            &r.device,
            block,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            Box::new(move |_| refuse.store(true, Ordering::SeqCst)),
        );
        (done, refused)
    }

    /// Completes every command buffer in flight, then waits until the staged copies out of the
    /// caches they completed have landed in their pages ([`INTO_PAGES_THREADS`]); again while
    /// those landings commit more, the later rounds of a copy that circulates its pieces
    /// ([`Rounds`]).
    pub(crate) fn complete_staged(r: &Rig) {
        let lands_out = r.dec.caches().lands_out();
        for _ in 0..1000 {
            r.p.world().complete_all(CompleteOn::Caller);
            lands_out.flush();
            if r.p.world().committed().is_empty() {
                return;
            }
        }
        panic!("the staged copies' landings go on committing");
    }

    /// Completes the command buffer `id`, as the GPU ends it, with no wait for what its handlers
    /// hand the caches' own threads.
    fn complete_one(r: &Rig, id: reims_vgpu_vulkan::core::platform::ObjId) {
        use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
        let status = CommandBufferStatus::COMPLETED;
        assert!(
            (r.p.world()).complete(id, status, None, CompleteOn::Caller),
            "{id:?} in flight"
        );
    }

    /// Completes the command buffer `id`, one round of a staged copy out that circulates its
    /// pieces ([`Rounds`]), then waits until the bytes it moved have landed in their pages
    /// ([`INTO_PAGES_THREADS`]) and the round its landing commits, if any, is committed.
    pub(crate) fn complete_round(r: &Rig, id: reims_vgpu_vulkan::core::platform::ObjId) {
        complete_one(r, id);
        r.dec.caches().lands_out().flush();
    }

    /// The value the fake's event of id `id` holds, a plain or a shared one.
    fn event_now(r: &Rig, id: reims_vgpu_vulkan::core::platform::ObjId) -> u64 {
        use reims_vgpu_vulkan::core::testkit::objects::event_value;
        let event = r.p.world().find(id).expect("a live event");
        event_value(event.obj())
    }

    /// The (event, value) waits that command buffer `cb` encodes, of `calls`.
    fn waits_of(
        calls: &[Call],
        cb: reims_vgpu_vulkan::core::platform::ObjId,
    ) -> Vec<(reims_vgpu_vulkan::core::platform::ObjId, u64)> {
        (calls.iter())
            .filter(|c| c.obj == cb && c.sel == WAIT)
            .map(|c| {
                (
                    c.args[0].as_obj().expect("an event"),
                    c.args[1].as_u64().expect("a value"),
                )
            })
            .collect()
    }

    /// The (event, value) signals that command buffer `cb` encodes, of `calls`.
    fn signals_of(
        calls: &[Call],
        cb: reims_vgpu_vulkan::core::platform::ObjId,
    ) -> Vec<(reims_vgpu_vulkan::core::platform::ObjId, u64)> {
        (calls.iter())
            .filter(|c| c.obj == cb && c.sel == SIGNAL)
            .map(|c| {
                (
                    c.args[0].as_obj().expect("an event"),
                    c.args[1].as_u64().expect("a value"),
                )
            })
            .collect()
    }

    /// The values the host set the fake's event of id `event` to, of `calls`.
    fn sets_of(calls: &[Call], event: reims_vgpu_vulkan::core::platform::ObjId) -> Vec<u64> {
        (calls.iter())
            .filter(|c| c.obj == event && c.sel == "setSignaledValue:")
            .map(|c| c.args[0].as_u64().expect("a value"))
            .collect()
    }

    /// `BLOCK_RELEASE` of the block at `block`, and whether it was answered.
    pub(crate) fn release(r: &Rig, block: u64) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        r.dec.block_released(
            &r.device,
            block,
            0,
            || (),
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        done
    }

    /// A deferred block gets a device cache and no view: the platform's new buffer, zeros as made,
    /// with no zeroing of the host's for a use to wait for, at the CPU's generation 0, so a use of
    /// generation 0 fills nothing; its buffers are the cache. Its release, its pages never named,
    /// copies nothing
    #[test]
    fn a_deferred_block_is_a_cache_of_zeros_with_no_pages() {
        let mut r = deferring(8);
        let page = r.page;
        let mark = r.p.call_log().mark();
        assert_eq!(defer(&mut r, BLOCK, 2 * page), RGFX_STATUS_OK);
        let calls = r.p.call_log().since(mark);
        assert!(
            !calls.iter().any(|c| c.sel == FILL || c.sel == "commit"),
            "the platform's buffer, zeros as made: no work of the host's"
        );
        assert_eq!(r.dec.views_of_surfaces().len(), (0, 0), "no view");
        assert_eq!(r.dec.caches().counts().deferred, 1);
        assert_eq!(r.dec.caches().unattached(BLOCK), Some(2 * page));

        let mark = r.p.call_log().mark();
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        assert!(
            r.p.call_log().sels_since(mark).is_empty(),
            "no buffer made: it is the cache"
        );
        assert_eq!(
            r.buffer(11, BLOCK, 3 * page),
            Err(DecodeError::Refused),
            "past the cache"
        );
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "nothing to fill from");
        assert!(events(&calls, WAIT).is_empty(), "no zeroing to wait for");

        let mark = r.p.call_log().mark();
        let released = release(&r, BLOCK);
        assert!(released.load(Ordering::SeqCst), "at once");
        assert!(copies(&r.p.call_log().since(mark)).is_empty(), "no pages");
        assert_eq!(r.dec.caches().len(), 0);
        assert_eq!(r.dec.caches().counts().unattached, 1);
    }

    /// A deferred block's pages, named at the first CPU lock that needs them and from any
    /// context, are taken for its cache, which keeps its bytes and its generation: a use of
    /// generation 0 still fills nothing, and the download that follows copies the GPU's write
    /// from the same cache into the pages. A use after a CPU write's lock then fills the cache
    /// from them, as any cache's
    #[test]
    fn a_deferred_blocks_pages_keep_its_bytes_and_generation() {
        let mut r = deferring(8);
        let page = r.page;
        assert_eq!(defer(&mut r, BLOCK, 2 * page), RGFX_STATUS_OK);
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        assert_eq!(
            attach(&mut r, BLOCK, 7, &[(1, 2)], 2 * page),
            RGFX_STATUS_OK
        );
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "nothing copied"
        );
        assert_eq!(cache_id(&r), cache, "the same cache");
        assert_eq!(r.dec.caches().unattached(BLOCK), None);
        assert_eq!(r.dec.caches().counts().attached, 1);
        assert_eq!(r.dec.views_of_surfaces().len().0, 1, "its view");

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x101, &[(BLOCK, 0, false)]);
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "generation 0 still"
        );
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let out = copies(&r.p.call_log().since(mark));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, cache, "the GPU's write, out of the cache");
        assert_ne!(out[0].1, cache);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 1, false)]);
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(filled, vec![(out[0].1, cache)], "from the pages");
    }

    /// A `SURFACE_PAGES` of the deferred block at `block`, of `length` bytes and no runs, that
    /// asks with its surface's layout `layout`, as a kext does where the device answers which
    /// surfaces need a device cache; its answer.
    fn defer_asking(
        r: &mut Rig,
        block: u64,
        length: u64,
        layout: Option<RgfxSurfacePagesLayout>,
    ) -> u32 {
        let flags =
            RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED | RGFX_SURFACE_PAGES_ASK_CACHE;
        r.pages_laid_out(block, 0, &[], length, flags, layout)
    }

    /// A rig of [`deferring`]'s whose GPU shares the CPU's memory, its device answering which
    /// surfaces need a device cache and deferring the fresh ones that would whatever their pages,
    /// as `SURFACE_DEFERRED_ASK` has it.
    fn deferring_asking(budget: u64) -> Rig {
        let mut r = deferring(budget);
        r.dec.set_unified_memory(true);
        r.dec.set_deferred_asks();
        r
    }

    /// One plane of two rows of a page apart whose texels end 16 bytes short of the next row.
    fn short_rows(page: u64) -> (RgfxSurfacePagesLayout, Vec<PagesPlane>) {
        use super::super::surface_pages::tests::one_plane;
        let plane = PagesPlane {
            offset: 0,
            bytes_per_row: page,
            row_bytes: page - 16,
            rows: 2,
        };
        (one_plane(page, page - 16, 2), vec![plane])
    }

    /// On a GPU that shares the CPU's memory, a fresh block that asks to be deferred is asked of
    /// the device with its planes and its length alone, no page named: where textures over them
    /// would lie in place over no import of any pages, it is a cache of zeros with no view (the
    /// platform's new buffer, which the host zeroes no further), as a deferred block of a GPU of
    /// its own memory is. Where they may lie in place, it is refused with nothing made, counted,
    /// and its pages then ask whether it needs a cache as any block's do
    #[test]
    fn a_fresh_block_asking_is_deferred_only_where_it_would_need_a_cache() {
        let mut r = deferring_asking(8);
        let page = r.page;
        let world = Arc::clone(r.p.world());
        let (layout, planes) = short_rows(page);
        world.answer_fresh_surfaces(Some("the rows end inside a line".into()));
        let mark = r.p.call_log().mark();
        assert_eq!(
            defer_asking(&mut r, BLOCK, 2 * page, Some(layout)),
            RGFX_STATUS_OK
        );
        assert_eq!(world.fresh_surfaces_asked(), [planes]);
        assert_eq!(
            world.fresh_lengths_asked(),
            [2 * page],
            "the block's length"
        );
        let calls = r.p.call_log().since(mark);
        assert_eq!(r.dec.caches().len(), 1, "a cache");
        assert!(
            !calls.iter().any(|c| c.sel == FILL),
            "no zeros of the host's"
        );
        assert_eq!(r.dec.views_of_surfaces().len(), (0, 0), "no view");
        assert!(world.surface_pages_asked().is_empty(), "no page asked of");
        assert_eq!(r.dec.caches().unattached(BLOCK), Some(2 * page));
        assert_eq!(r.dec.caches().counts().deferred, 1);

        world.answer_fresh_surfaces(None);
        let second = BLOCK + 0x8000;
        let mark = r.p.call_log().mark();
        assert_eq!(
            defer_asking(&mut r, second, 2 * page, Some(layout)),
            RGFX_STATUS_REFUSED
        );
        assert!(r.p.call_log().sels_since(mark).is_empty(), "nothing made");
        assert!(!r.dec.caches().has(second));
        let counts = r.dec.caches().counts();
        assert_eq!((counts.deferred, counts.deferred_in_place), (1, 1));
        world.answer_surface_pages(PagesInPlace::Yes);
        assert_eq!(
            r.pages_asking(second, &[(5, 2)], 2 * page, Some(layout)),
            RGFX_STATUS_OK,
            "in place"
        );
        assert!(r.dec.views_of_surfaces().view(second).is_some());
        assert!(!r.dec.caches().has(second));
    }

    /// A deferral that asks fails safe at a full deferred budget: it is refused with nothing
    /// made, as a deferral of a GPU of its own memory is, and the block's pages then ask whether
    /// it needs a device cache as they do on a device that defers nothing: answered a cache, its
    /// cached `SURFACE_PAGES` makes one over them. The room a deferred block gave back takes the
    /// next
    #[test]
    fn a_full_deferred_budget_has_the_pages_ask_as_without_deferral() {
        let mut r = deferring_asking(2);
        let page = r.page;
        let world = Arc::clone(r.p.world());
        let (layout, _) = short_rows(page);
        world.answer_fresh_surfaces(Some("the rows end inside a line".into()));
        assert_eq!(
            defer_asking(&mut r, BLOCK, 2 * page, Some(layout)),
            RGFX_STATUS_OK
        );
        let second = BLOCK + 0x8000;
        assert_eq!(
            defer_asking(&mut r, second, 2 * page, Some(layout)),
            RGFX_STATUS_REFUSED,
            "past the budget"
        );
        assert!(!r.dec.caches().has(second));
        assert_eq!(r.dec.caches().counts().deferred_refused, 1);
        assert_eq!(r.dec.views_of_surfaces().len(), (0, 0), "no view");

        world.answer_surface_pages(PagesInPlace::No("the rows end inside a line".into()));
        assert_eq!(
            r.pages_asking(second, &[(5, 2)], 2 * page, Some(layout)),
            RGFX_STATUS_CACHE
        );
        assert_eq!(
            r.pages_cached(second, &[(5, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().has(second));
        assert_eq!(r.dec.caches().unattached(second), None, "over its pages");

        let released = release(&r, BLOCK);
        assert!(released.load(Ordering::SeqCst));
        let third = BLOCK + 0x10000;
        assert_eq!(
            defer_asking(&mut r, third, 2 * page, Some(layout)),
            RGFX_STATUS_OK,
            "the room is back"
        );
    }

    /// Where the device answers which surfaces need a device cache, a deferral that does not
    /// ask, or asks with no layout or one that does not lie in the surface's bytes, is an
    /// invalid argument, and asks the device nothing; where it does not answer them, one that
    /// asks is. Neither makes a cache
    #[test]
    fn a_deferral_asks_exactly_where_the_device_answers_asks() {
        use super::super::surface_pages::tests::one_plane;
        let mut r = deferring_asking(8);
        let page = r.page;
        let world = Arc::clone(r.p.world());
        let (layout, _) = short_rows(page);
        world.answer_fresh_surfaces(Some("the rows end inside a line".into()));
        let invalid = RGFX_STATUS_INVALID_ARGUMENT;
        assert_eq!(defer(&mut r, BLOCK, 2 * page), invalid, "no ask");
        let past = one_plane(page, page, 3);
        let empty = one_plane(page, 0, 2);
        for bad in [Some(past), Some(empty), None] {
            assert_eq!(defer_asking(&mut r, BLOCK, 2 * page, bad), invalid);
        }
        assert!(world.fresh_surfaces_asked().is_empty());
        assert!(!r.dec.caches().has(BLOCK));

        let mut r = deferring(8);
        assert_eq!(
            defer_asking(&mut r, BLOCK, 2 * page, Some(layout)),
            invalid,
            "asked of a device that answers no asks"
        );
        assert!(!r.dec.caches().has(BLOCK));
    }

    /// A deferred block that asked keeps the cache it was given through the CPU's first lock:
    /// the lock's pages are taken for the cache, which keeps its bytes and its generation, and
    /// the download that follows copies the GPU's write from the cache into the pages, the
    /// texels of each row alone, as an asked cache's downloads do; a use after a CPU write's lock
    /// fills the cache from them, as any cache's
    #[test]
    fn a_deferred_block_that_asked_is_read_and_written_through_its_pages() {
        let mut r = deferring_asking(8);
        let page = r.page;
        let (layout, _) = short_rows(page);
        r.p.world()
            .answer_fresh_surfaces(Some("the rows end inside a line".into()));
        assert_eq!(
            defer_asking(&mut r, BLOCK, 2 * page, Some(layout)),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        assert_eq!(
            attach(&mut r, BLOCK, 7, &[(1, 2)], 2 * page),
            RGFX_STATUS_OK
        );
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "nothing copied"
        );
        assert_eq!(cache_id(&r), cache, "the same cache");
        assert_eq!(r.dec.caches().unattached(BLOCK), None);
        assert_eq!(r.dec.caches().counts().attached, 1);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let out = copies(&r.p.call_log().since(mark));
        let pages = out[0].1;
        assert_ne!(pages, cache);
        assert_eq!(
            out,
            vec![(cache, pages); 2],
            "the GPU's write, out of the cache, each row's texels as the layout has them"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        let filled = copies(&r.p.call_log().since(mark));
        assert!(!filled.is_empty(), "filled");
        assert!(
            filled.iter().all(|&c| c == (pages, cache)),
            "from the pages: {filled:?}"
        );
    }

    /// Pages named for a block with no deferred cache whose pages are not named (none, one
    /// with pages, or a deferred one named already) are an invalid argument, and make no view
    /// and change no cache; so is a message with both flags, a deferred block's without `CACHED`
    /// or with runs
    #[test]
    fn a_stray_attach_is_an_invalid_argument() {
        let mut r = deferring(8);
        let page = r.page;
        let invalid = RGFX_STATUS_INVALID_ARGUMENT;
        assert_eq!(attach(&mut r, BLOCK, 0, &[(1, 2)], 2 * page), invalid);
        assert_eq!(r.dec.views_of_surfaces().len(), (0, 0));
        assert_eq!(r.dec.caches().len(), 0);

        let other = BLOCK + 0x8000;
        assert_eq!(r.pages_cached(other, &[(3, 1)], page, true), RGFX_STATUS_OK);
        let cache = r.dec.caches().buffer(other).map(Arg::obj);
        assert_eq!(attach(&mut r, other, 0, &[(4, 1)], page), invalid);
        assert_eq!(r.dec.caches().buffer(other).map(Arg::obj), cache);

        assert_eq!(defer(&mut r, BLOCK, 2 * page), RGFX_STATUS_OK);
        assert_eq!(
            attach(&mut r, BLOCK, 0, &[(1, 2)], 2 * page),
            RGFX_STATUS_OK
        );
        assert_eq!(
            attach(&mut r, BLOCK, 0, &[(5, 2)], 2 * page),
            invalid,
            "named already"
        );

        let both =
            RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED | RGFX_SURFACE_PAGES_ATTACH;
        let third = BLOCK + 0x10000;
        assert_eq!(r.pages_flagged(third, 0, &[], page, both), invalid);
        assert_eq!(
            r.pages_flagged(third, 0, &[], page, RGFX_SURFACE_PAGES_DEFERRED),
            invalid
        );
        let deferred = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        assert_eq!(
            r.pages_flagged(third, 0, &[(6, 1)], page, deferred),
            invalid
        );
        assert!(!r.dec.caches().has(third));
    }

    /// A rig of [`deferring`]'s whose device lets a deferral carry its surface's resident pages,
    /// as `SURFACE_DEFERRED_CARRY` has it.
    fn deferring_carrying(budget: u64) -> Rig {
        let r = deferring(budget);
        r.dec.set_deferred_carries();
        r
    }

    /// The runs of a carrying deferral of a surface of `pages` pages: each surface page of
    /// `carried` (the surface's page, a guest RAM page) that page of guest RAM, every other a
    /// run of zeros.
    fn carrying_runs(r: &Rig, pages: u64, carried: &[(u64, u64)]) -> Vec<RgfxPageRun> {
        (0..pages)
            .map(|at| RgfxPageRun {
                address: (carried.iter())
                    .find(|&&(page, _)| page == at)
                    .map_or(RGFX_PAGE_RUN_ZEROS, |&(_, ram)| RAM + ram * r.page),
                length: r.page,
            })
            .collect()
    }

    /// A `SURFACE_PAGES` of the deferred block at `block`, of `pages` pages, carrying `carried`
    /// ([`carrying_runs`]), asking with `layout` where given; its answer.
    fn defer_carrying(
        r: &mut Rig,
        block: u64,
        pages: u64,
        carried: &[(u64, u64)],
        layout: Option<RgfxSurfacePagesLayout>,
    ) -> u32 {
        let runs = carrying_runs(r, pages, carried);
        let ask = if layout.is_some() {
            RGFX_SURFACE_PAGES_ASK_CACHE
        } else {
            0
        };
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED | ask;
        r.pages_of_runs(block, 0, &runs, pages * r.page, flags, layout)
    }

    /// Each copy in `calls`: its source, source offset, destination, destination offset and size.
    fn copies_at(calls: &[Call]) -> Vec<(u64, u64, u64, u64, u64)> {
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        let at = |a: &Arg| a.as_u64().unwrap_or(u64::MAX);
        (calls.iter())
            .filter(|c| c.sel == COPY)
            .map(|c| {
                let a = &c.args;
                (id(&a[0]), at(&a[1]), id(&a[2]), at(&a[3]), at(&a[4]))
            })
            .collect()
    }

    /// A deferral that carries its surface's resident pages is a cache of zeros, with no view,
    /// that owes a first fill of those pages alone: nothing is copied at the deferral, and the
    /// first use that reads the cache, at the CPU's generation 0, copies each carried page in at
    /// its own bytes of the cache, through a Shared buffer of the fill's own, made unzeroed,
    /// which the host's CPU filled from the page as the fill was made, the rest of the cache left
    /// as the platform made it, zeros. The cache then holds generation 0, so a use after it
    /// fills nothing
    #[test]
    fn a_carrying_deferral_fills_its_pages_in_before_a_read() {
        let mut r = deferring_carrying(8);
        let page = r.page;
        let mark = r.p.call_log().mark();
        assert_eq!(
            defer_carrying(&mut r, BLOCK, 3, &[(1, 4)], None),
            RGFX_STATUS_OK
        );
        let calls = r.p.call_log().since(mark);
        let cache = cache_id(&r);
        assert!(
            !calls.iter().any(|c| c.sel == FILL),
            "no zeros of the host's"
        );
        assert!(copies(&calls).is_empty(), "nothing copied at the deferral");
        assert_eq!(r.dec.views_of_surfaces().len(), (0, 0), "no view");
        let counts = r.dec.caches().counts();
        assert_eq!((counts.deferred, counts.carried), (1, 1));
        assert_eq!(r.dec.caches().unattached(BLOCK), Some(3 * page));

        // The page as the fill finds it, written after the deferral.
        let ram = ram_bytes(&r, 4, page, Some(0x3c));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        let filled = copies_at(&calls);
        assert_eq!(filled.len(), 1, "the carried page alone: {filled:?}");
        let (staging, from, into, at, size) = filled[0];
        assert_ne!(staging, cache);
        assert_eq!(
            (from, into, at, size),
            (0, cache, page, page),
            "at its own bytes"
        );
        let made: Vec<_> = (calls.iter())
            .filter(|c| c.sel == SCRATCH_BUFFER)
            .map(|c| c.args[0].as_u64())
            .collect();
        assert_eq!(
            made,
            [Some(PIECE)],
            "unzeroed, a whole piece: the first made is kept"
        );
        // The fake made each byte of it its marker, not zero: the CPU's copy wrote them all.
        let staged = buffer_bytes(&r, staging, None);
        assert_eq!(staged[..ram.len()], ram, "the page's bytes");
        assert!(ram.iter().any(|&b| b != SCRATCH_MARKER));
        r.p.world().complete_all(CompleteOn::Caller);
        let counts = r.dec.caches().counts();
        assert_eq!((counts.fills, counts.made_fills), (1, 1));

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x101, &[(BLOCK, 0, true)]);
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "generation 0 held"
        );
    }

    /// A carrying deferral's pages that follow one another both in the surface and in guest RAM
    /// fill in with one copy, the host's guest pages of each run merged, and a page apart from the
    /// one before it in either with its own: surface pages 0 and 1 at RAM pages 2 and 3 are one
    /// copy, page 2 at RAM page 5 (apart in RAM) another, and page 4 at RAM page 6 (apart in the
    /// surface) a third, each at its own bytes of the cache and through its own bytes of the
    /// Shared buffer
    #[test]
    fn a_carrying_deferral_copies_each_run_of_its_pages_once() {
        let mut r = deferring_carrying(8);
        let page = r.page;
        assert_eq!(
            defer_carrying(&mut r, BLOCK, 5, &[(0, 2), (1, 3), (2, 5), (4, 6)], None),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        let mut ram = ram_bytes(&r, 2, 2 * page, Some(0x5a));
        ram.extend(ram_bytes(&r, 5, 2 * page, Some(0xa5)));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        let filled = copies_at(&r.p.call_log().since(mark));
        let staging = filled.first().map_or(0, |c| c.0);
        assert_eq!(
            filled,
            [
                (staging, 0, cache, 0, 2 * page),
                (staging, 2 * page, cache, 2 * page, page),
                (staging, 3 * page, cache, 4 * page, page)
            ],
            "one copy a run"
        );
        assert_eq!(
            buffer_bytes(&r, staging, None)[..ram.len()],
            ram,
            "the pages' bytes, in order"
        );
    }

    /// A carrying deferral that asks with its surface's layout fills its carried page in whole,
    /// as every fill copies every byte in, those beside the rows' texels among them. Its pages,
    /// named at a CPU lock, are taken for the cache, and the download that follows copies each
    /// row's texels alone, as an asked cache's downloads do
    #[test]
    fn a_carrying_deferral_that_asks_fills_its_pages_in_whole() {
        let mut r = deferring_carrying(8);
        r.dec.set_unified_memory(true);
        r.dec.set_deferred_asks();
        let page = r.page;
        let (layout, _) = short_rows(page);
        r.p.world()
            .answer_fresh_surfaces(Some("the rows end inside a line".into()));
        assert_eq!(
            defer_carrying(&mut r, BLOCK, 2, &[(0, 1)], Some(layout)),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        let ram = ram_bytes(&r, 1, page, Some(0x3c));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let filled = copies_at(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "{filled:?}");
        let (staging, from, into, at, size) = filled[0];
        assert_eq!(
            (from, into, at, size),
            (0, cache, 0, page),
            "the whole page, the bytes beside its row's texels too"
        );
        assert_eq!(buffer_bytes(&r, staging, None)[..ram.len()], ram);
        r.p.world().complete_all(CompleteOn::Caller);

        assert_eq!(
            attach(&mut r, BLOCK, 7, &[(1, 2)], 2 * page),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.caches().unattached(BLOCK), None);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let out = copies(&r.p.call_log().since(mark));
        let pages = out[0].1;
        assert_ne!(pages, cache);
        assert_eq!(out, vec![(cache, pages); 2], "each row's texels alone");
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
    }

    /// A carrying deferral whose pages are named before anything read its cache still owes its
    /// first fill, now of all its pages: the carried ones go with the naming, and the first use
    /// fills the cache from the pages' view, whole
    #[test]
    fn a_carrying_deferrals_naming_owes_its_first_fill_of_all_its_pages() {
        let mut r = deferring_carrying(8);
        let page = r.page;
        assert_eq!(
            defer_carrying(&mut r, BLOCK, 2, &[(0, 1)], None),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        assert_eq!(
            attach(&mut r, BLOCK, 0, &[(1, 2)], 2 * page),
            RGFX_STATUS_OK
        );
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        let filled = copies_at(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "{filled:?}");
        let (pages, from, into, at, size) = filled[0];
        assert_ne!(pages, cache);
        assert_eq!(
            (from, into, at, size),
            (0, cache, 0, 2 * page),
            "the whole surface, from its pages"
        );
    }

    /// A carrying deferral whose runs are not whole guest pages summing to its surface's bytes,
    /// lie outside the guest's RAM the host maps, or carry no page, is an invalid argument and
    /// makes nothing; so is a deferral with runs where the device lets none carry. One past the
    /// budget is refused with nothing made, as any deferral is, so the kext names its pages
    /// instead
    #[test]
    fn a_carrying_deferral_carries_whole_pages_of_its_surface_or_is_refused() {
        let mut r = deferring_carrying(8);
        let page = r.page;
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        let run = |address, length| RgfxPageRun { address, length };
        let zeros = RGFX_PAGE_RUN_ZEROS;
        let bad = [
            vec![run(RAM + page, page)],
            vec![run(RAM + page, page), run(zeros, page), run(zeros, page)],
            vec![run(zeros, page), run(zeros, page)],
            vec![
                run(RAM + page, page),
                run(zeros, page - 0x800),
                run(zeros, 0x800),
            ],
            vec![run(RAM + page + 0x800, page), run(zeros, page)],
            vec![run(RAM + 64 * page, page), run(zeros, page)],
            vec![run(RAM + page, page), run(zeros, 0), run(zeros, page)],
        ];
        for runs in bad {
            assert_eq!(
                r.pages_of_runs(BLOCK, 0, &runs, 2 * page, flags, None),
                RGFX_STATUS_INVALID_ARGUMENT,
                "{runs:?}"
            );
        }
        assert!(!r.dec.caches().has(BLOCK));
        assert_eq!(r.dec.caches().counts().deferred, 0);

        let mut plain = deferring(8);
        assert_eq!(
            defer_carrying(&mut plain, BLOCK, 2, &[(0, 1)], None),
            RGFX_STATUS_INVALID_ARGUMENT,
            "a device that lets no deferral carry"
        );
        assert!(!plain.dec.caches().has(BLOCK));

        let mut full = deferring_carrying(1);
        assert_eq!(
            defer_carrying(&mut full, BLOCK, 2, &[(0, 1)], None),
            RGFX_STATUS_REFUSED,
            "past the budget"
        );
        assert!(!full.dec.caches().has(BLOCK));
        assert_eq!(full.dec.caches().counts().deferred_refused, 1);
    }

    /// A deferred block the budget has no room for, or whose cache the platform does not make, is
    /// refused and leaves nothing behind, so the kext's
    /// `SURFACE_PAGES` of its pages that follows makes its cache as any block's. A release gives
    /// its room back
    #[test]
    fn a_deferred_block_not_made_is_refused_with_nothing_left() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let mut r = deferring(3);
        let page = r.page;
        let refused = RGFX_STATUS_REFUSED;
        assert_eq!(defer(&mut r, BLOCK, 2 * page), RGFX_STATUS_OK);
        let other = BLOCK + 0x8000;
        assert_eq!(defer(&mut r, other, 2 * page), refused, "past the budget");
        assert!(!r.dec.caches().has(other));
        assert_eq!(r.dec.views_of_surfaces().len(), (0, 0));
        assert_eq!(
            r.pages_cached(other, &[(3, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().has(other), "named as any block");
        assert_eq!(r.dec.caches().unattached(other), None);

        assert!(release(&r, BLOCK).load(Ordering::SeqCst));
        let third = BLOCK + 0x10000;
        r.p.script().push("newBufferWithLength:options:", Step::Nil);
        assert_eq!(defer(&mut r, third, 2 * page), refused, "no buffer");
        assert!(!r.dec.caches().has(third));
        assert_eq!(
            defer(&mut r, third, 2 * page),
            RGFX_STATUS_OK,
            "the room is back"
        );
        assert_eq!(r.dec.caches().counts().deferred_refused, 2);

        let mut none = deferring(0);
        assert_eq!(defer(&mut none, BLOCK, page), refused, "no budget");
    }

    /// Where the device sets a budget for every cache (a GPU that shares the CPU's memory), the
    /// caches fit it together, deferred or not: a cached block past it gets no cache, counted,
    /// and takes its view, its buffers lying over its pages as a block's whose cache the platform
    /// does not make; a deferral past it is refused, as past the deferred blocks' budget, so the
    /// kext names its pages. A release gives the room back. The most the caches held is counted
    #[test]
    fn every_cache_fits_the_caches_budget_where_the_device_sets_one() {
        let mut r = deferring(8);
        let page = r.page;
        r.p.world().copy_guest_ram(true);
        r.dec.set_cache_budget(3 * page);
        assert_eq!(
            r.pages_cached(BLOCK, &[(0, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().has(BLOCK), "within the budget");
        let other = BLOCK + 0x8000;
        assert_eq!(
            r.pages_cached(other, &[(4, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(!r.dec.caches().has(other), "past the budget");
        assert_eq!(r.dec.views_of_surfaces().len().0, 1, "its view");
        assert_eq!(r.buffer(10, other, 2 * page), Ok(()));
        let third = BLOCK + 0x10000;
        assert_eq!(
            defer(&mut r, third, 2 * page),
            RGFX_STATUS_REFUSED,
            "a deferral past the caches' budget"
        );
        assert!(!r.dec.caches().has(third));
        let counts = r.dec.caches().counts();
        assert_eq!(
            (
                counts.past_budget,
                counts.past_budget_bytes,
                counts.deferred_refused
            ),
            (1, 2 * page, 1)
        );

        assert!(release(&r, BLOCK).load(Ordering::SeqCst));
        assert_eq!(
            defer(&mut r, third, 2 * page),
            RGFX_STATUS_OK,
            "the room is back"
        );
        assert!(r.dec.caches().has(third));
        assert_eq!(r.dec.caches().counts().held_most, 2 * page);

        let mut unbounded = deferring(8);
        unbounded.p.world().copy_guest_ram(true);
        for (i, first) in [0, 2, 4].into_iter().enumerate() {
            let block = BLOCK + 0x8000 * i as u64;
            assert_eq!(
                unbounded.pages_cached(block, &[(first, 2)], 2 * page, true),
                RGFX_STATUS_OK
            );
            assert!(unbounded.dec.caches().has(block), "no budget set");
        }
        assert_eq!(unbounded.dec.caches().counts().past_budget, 0);
    }

    /// The live Shared buffer `id`'s bytes, each set to `with` first where given.
    pub(crate) fn buffer_bytes(r: &Rig, id: u64, with: Option<u8>) -> Vec<u8> {
        use reims_vgpu_vulkan::core::platform::ObjId;
        use reims_vgpu_vulkan::core::testkit::objects::kind;
        let buffer = (r.p.world().find(ObjId(id)))
            .and_then(|o| o.cast::<kind::Buffer>())
            .expect("a live buffer");
        let (contents, length) = (buffer.contents(), buffer.length());
        assert!(!contents.is_null(), "a Shared buffer");
        // SAFETY: a live Shared buffer's `length` bytes, which no work of the test's uses now.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(contents.as_ptr::<u8>(), length.to_usize()) };
        if let Some(value) = with {
            bytes.fill(value);
        }
        bytes.to_vec()
    }

    /// The `length` bytes of guest RAM from page `first`, read, or written with `with`.
    pub(crate) fn ram_bytes(r: &Rig, first: u64, length: u64, with: Option<u8>) -> Vec<u8> {
        let at = r
            .ram
            .host_addr(RAM + first * r.page)
            .unwrap()
            .as_ptr::<u8>();
        // SAFETY: the rig's RAM, `length` bytes from page `first` in it, which no work uses now.
        let bytes = unsafe { std::slice::from_raw_parts_mut(at, length.to_usize()) };
        if let Some(value) = with {
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = value ^ (i as u8);
            }
        }
        bytes.to_vec()
    }

    /// A deferred block's pages that the host makes no buffer over, at the CPU lock that names
    /// them, are taken copied, not refused: a download copies the cache into a Shared buffer of
    /// its own, whose bytes the host's CPU moves into the pages once that copy is done, before
    /// the answer; a fill after the CPU's write copies the pages into another such buffer, which
    /// the GPU copies into the cache; the block's buffers are its cache. Runs that are not the
    /// surface's bytes are refused still
    #[test]
    fn a_deferred_blocks_pages_with_no_view_are_copied() {
        use reims_vgpu_vulkan::core::testkit::Step;
        let mut r = deferring(8);
        let page = r.page;
        let length = 2 * page;
        assert_eq!(defer(&mut r, BLOCK, length), RGFX_STATUS_OK);
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);

        let before = ram_bytes(&r, 1, length, Some(0x5a));
        assert_eq!(
            attach(&mut r, BLOCK, 0, &[(1, 1)], length),
            RGFX_STATUS_REFUSED,
            "runs short of the surface are refused"
        );
        assert_eq!(r.dec.caches().unattached(BLOCK), Some(length));
        // The platform makes no buffer over the pages' view (`buffer_over`).
        r.p.script().push("newBufferWithDescriptor:", Step::Nil);
        let attached = r.p.call_log().mark();
        assert_eq!(
            attach(&mut r, BLOCK, 0, &[(1, 2)], length),
            RGFX_STATUS_OK,
            "no buffer over the view: copied, not refused"
        );
        assert_eq!(r.dec.caches().unattached(BLOCK), None);
        assert_eq!(r.dec.caches().counts().attached_copied, 1);
        assert_eq!(cache_id(&r), cache, "the same cache");
        // The view no buffer was made over goes, and its mapping with it on the surface worker
        // (`SurfaceView`'s drop): done before the next mark, which it would land after.
        r.dec.surface_worker().flush();
        assert!(
            r.p.call_log()
                .sels_since(attached)
                .contains(&"mach_vm_deallocate"),
            "the view's mapping is let go of"
        );
        let mark = r.p.call_log().mark();
        assert_eq!(r.buffer(0x300, BLOCK, length), Ok(()));
        assert!(
            r.p.call_log().sels_since(mark).is_empty(),
            "no buffer made: its buffers are the cache"
        );

        // The download: the GPU copies the cache into a staging buffer; the pages take it once
        // that copy is done, then the answer.
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let out = copies(&r.p.call_log().since(mark));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, cache, "out of the cache");
        assert_ne!(out[0].1, cache);
        assert!(!done.load(Ordering::SeqCst), "not before the copy is done");
        assert_eq!(
            ram_bytes(&r, 1, length, None),
            before,
            "the pages wait for it"
        );
        // As the GPU's copy would, the staging piece takes the cache's bytes: a whole piece, as
        // the first made is kept.
        assert_eq!(
            buffer_bytes(&r, out[0].1, Some(0xc3)).len(),
            PIECE.to_usize()
        );
        complete_staged(&r);
        assert!(
            done.load(Ordering::SeqCst),
            "answered once the pages hold it"
        );
        assert!(
            ram_bytes(&r, 1, length, None).iter().all(|&b| b == 0xc3),
            "the pages hold what the GPU copied out of the cache"
        );

        // The CPU writes the pages under a read-write lock: the next use fills the cache from
        // them, through a staging buffer the host's CPU filled.
        let written = ram_bytes(&r, 1, length, Some(0x11));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        let filled = copies(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1);
        assert_eq!(filled[0].1, cache, "into the cache");
        assert_eq!(
            filled[0].0, out[0].1,
            "the download's staging buffer, a spare once its command buffer completed"
        );
        assert_eq!(
            buffer_bytes(&r, filled[0].0, None)[..written.len()],
            written,
            "the CPU's write, in the fill's staging piece before the GPU copies it"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        let released = release(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(released.load(Ordering::SeqCst));
        assert_eq!(r.dec.caches().len(), 0);
    }

    /// A deferred block laid out by the layout its own `SURFACE_PAGES` carries, whose pages the
    /// host makes no buffer over at their naming (copied), has its download move the surface's
    /// texels alone into the pages: the staging buffer takes the whole cache, and the host's CPU
    /// copies each row's texels out of it, so the pages' bytes between rows and past the last
    /// stay as the guest's CPU wrote them
    #[test]
    fn a_copied_caches_download_moves_its_texels_alone() {
        use reims_vgpu_graphics::wire::{RgfxSurfacePagesLayout, RgfxSurfacePlaneLayout};
        use reims_vgpu_vulkan::core::testkit::Step;
        let mut r = deferring(8);
        let page = r.page;
        let length = 2 * page;
        // Three rows half a page apart of 48 bytes fewer texels.
        let (pitch, texels) = (page / 2, page / 2 - 48);
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 1,
            ..Default::default()
        };
        layout.planes[0] = RgfxSurfacePlaneLayout {
            offset: 0,
            bytes_per_row: pitch,
            row_bytes: texels,
            rows: 3,
        };
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        assert_eq!(
            r.pages_laid_out(BLOCK, 0, &[], length, flags, Some(layout)),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);

        let before = ram_bytes(&r, 1, length, Some(0x5a));
        // The platform makes no buffer over the pages' view (`buffer_over`).
        r.p.script().push("newBufferWithDescriptor:", Step::Nil);
        assert_eq!(attach(&mut r, BLOCK, 0, &[(1, 2)], length), RGFX_STATUS_OK);
        assert_eq!(r.dec.caches().counts().attached_copied, 1);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let out = copies(&r.p.call_log().since(mark));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, cache, "out of the cache");
        // As the GPU's copy would, the staging piece takes the cache's bytes, all of them: a
        // whole piece, as the first made is kept.
        assert_eq!(
            buffer_bytes(&r, out[0].1, Some(0xc3)).len(),
            PIECE.to_usize()
        );
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));
        let after = ram_bytes(&r, 1, length, None);
        for (at, (&now, &was)) in after.iter().zip(&before).enumerate() {
            let at = at as u64;
            let texel = at / pitch < 3 && at % pitch < texels;
            match texel {
                true => assert_eq!(now, 0xc3, "byte {at:#x}, a texel: the cache's"),
                false => assert_eq!(now, was, "byte {at:#x}, beside the texels: the CPU's"),
            }
        }
    }

    /// How many of the kind of code `code` the process counted ([`reims_vgpu_vulkan::answer`]).
    pub(crate) fn counted(code: &str) -> u64 {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|(c, _)| *c == code)
            .map_or(0, |(_, n)| n)
    }

    /// Where the caches' copies are staged, a cached block is named by its runs with no view,
    /// and its cache copies its pages through Shared buffers of each copy's own: its naming, its
    /// first fill and a download make no buffer over the pages, so no import of them, and no
    /// mapping of them. The fill's staging buffer holds the CPU's bytes before the GPU copies it
    /// into the cache; the download's lands in the pages once the GPU's copy is done, before the
    /// answer; each is counted, with its KiB (the module doc, "Staged copies")
    #[test]
    fn a_staged_caches_copies_make_no_import() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        queues(&mut r);
        let page = r.page;
        let length = 2 * page;
        let codes = [FILLS.copies, FILLS.kib, DOWNLOADS.copies, DOWNLOADS.kib];
        let before = codes.map(counted);
        let written = ram_bytes(&r, 1, length, Some(0x11));
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        assert!(
            r.dec.views_of_surfaces().by_runs(BLOCK).is_some(),
            "named by its runs, with no view"
        );

        // The first use fills the cache through a staging buffer the host's CPU filled.
        let filling = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let filled = copies(&r.p.call_log().since(filling));
        assert_eq!(filled.len(), 1);
        assert_eq!(filled[0].1, cache, "into the cache");
        assert_eq!(
            buffer_bytes(&r, filled[0].0, None)[..written.len()],
            written,
            "the CPU's bytes, in the fill's staging piece before the GPU copies it"
        );
        r.p.world().complete_all(CompleteOn::Caller);

        // The download: the GPU copies the cache into a staging buffer, the pages take it once
        // that copy is done, then the answer.
        let out_mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let out = copies(&r.p.call_log().since(out_mark));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, cache, "out of the cache");
        assert_eq!(
            out[0].1, filled[0].0,
            "the fill's staging buffer, a spare once its command buffer completed"
        );
        assert!(
            !(r.p.call_log().sels_since(out_mark)).contains(&SCRATCH_BUFFER),
            "no buffer made"
        );
        buffer_bytes(&r, out[0].1, Some(0xc3));
        assert!(!done.load(Ordering::SeqCst), "not before the copy is done");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));
        assert!(
            ram_bytes(&r, 1, length, None).iter().all(|&b| b == 0xc3),
            "the pages hold what the GPU copied out of the cache"
        );

        let sels = r.p.call_log().sels_since(mark);
        assert!(
            !sels.contains(&"newBufferWithDescriptor:"),
            "no buffer over the pages, so no import of them: {sels:?}"
        );
        assert!(!sels.contains(&"mach_vm_remap"), "no mapping of the pages");
        let after = codes.map(counted);
        let kib = length.div_ceil(1024);
        assert_eq!(
            [0, 1, 2, 3].map(|i| after[i] - before[i]),
            [1, kib, 1, kib],
            "one fill and one download, with their KiB"
        );
    }

    /// Where the caches' copies are staged, a deferred block's pages are taken copied at the CPU
    /// lock that names them, as their own way, not a refusal's (`attached_copied` stays 0): with
    /// no view, no buffer over them and no mapping; a download moves the cache into them through
    /// a staging buffer
    #[test]
    fn a_staged_deferred_blocks_pages_are_taken_copied_with_no_import() {
        let mut r = deferring(8);
        r.dec.set_staged_surface_copies();
        let page = r.page;
        let length = 2 * page;
        assert_eq!(defer(&mut r, BLOCK, length), RGFX_STATUS_OK);
        let cache = cache_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        assert_eq!(attach(&mut r, BLOCK, 0, &[(1, 2)], length), RGFX_STATUS_OK);
        assert_eq!(r.dec.caches().unattached(BLOCK), None);
        let counts = r.dec.caches().counts();
        assert_eq!((counts.attached, counts.attached_copied), (1, 0));
        assert_eq!(cache_id(&r), cache, "the same cache");
        let done = download(&r, BLOCK);
        let out = copies(&r.p.call_log().since(mark));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, cache, "out of the cache");
        buffer_bytes(&r, out[0].1, Some(0xc3));
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));
        assert!(
            ram_bytes(&r, 1, length, None).iter().all(|&b| b == 0xc3),
            "the pages hold what the GPU copied out of the cache"
        );
        let sels = r.p.call_log().sels_since(mark);
        assert!(
            !sels.contains(&"newBufferWithDescriptor:"),
            "no buffer over the pages, so no import of them: {sels:?}"
        );
        assert!(!sels.contains(&"mach_vm_remap"), "no mapping of the pages");
    }

    /// Writes `value` over the bytes `range` of the Shared buffer of id `id`.
    fn fill_buffer(r: &Rig, id: u64, range: Range<u64>, value: u8) {
        use reims_vgpu_vulkan::core::platform::ObjId;
        use reims_vgpu_vulkan::core::testkit::objects::kind;
        let buffer = (r.p.world().find(ObjId(id)))
            .and_then(|o| o.cast::<kind::Buffer>())
            .expect("a live buffer");
        assert!(range.end <= buffer.length() && !buffer.contents().is_null());
        // SAFETY: a live Shared buffer's bytes `range`, inside its length, which no work of the
        // test's uses now.
        unsafe {
            let at = buffer.contents().as_ptr::<u8>().add(range.start.to_usize());
            std::ptr::write_bytes(at, value, (range.end - range.start).to_usize());
        }
    }

    /// Where the caches' copies are staged, a copy's staging buffer goes back to the caches'
    /// spares only once its command buffer has completed and its CPU copy is done: a download
    /// asked while the fill before it is in flight stages through a buffer of its own. Once both
    /// completed, the next download of their length takes one of theirs and makes none
    #[test]
    fn a_staged_copy_in_flight_never_shares_its_buffer() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        queues(&mut r);
        let page = r.page;
        let length = 2 * page;
        ram_bytes(&r, 1, length, Some(0x11));
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);

        // The first use's fill, in flight, and a download behind it.
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let done = download(&r, BLOCK);
        let made = copies(&r.p.call_log().since(mark));
        assert_eq!(made.len(), 2, "{made:?}");
        assert_eq!(
            (made[0].1, made[1].0),
            (cache, cache),
            "a fill, then a download"
        );
        assert_ne!(
            made[1].1, made[0].0,
            "the download's buffer is not the fill's, whose copy is in flight"
        );
        buffer_bytes(&r, made[1].1, Some(0xc3));
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));

        // Both completed: the next download takes one of their buffers and makes none.
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let again = copies(&r.p.call_log().since(mark));
        assert_eq!(again.len(), 1, "{again:?}");
        assert_eq!(again[0].0, cache, "out of the cache");
        assert!(
            [made[0].0, made[1].1].contains(&again[0].1),
            "a spare: {again:?} of {made:?}"
        );
        assert!(
            !(r.p.call_log().sels_since(mark)).contains(&SCRATCH_BUFFER),
            "no buffer made"
        );
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));
    }

    /// Where the caches' copies are staged, a download's command buffer completes with the host's
    /// CPU copy of its staging buffer into the pages left to the caches' own threads
    /// ([`INTO_PAGES_THREADS`]), not run on the platform's thread that sees the completions:
    /// while that copy waits, another queue's command buffer that completes after the download's
    /// has its completed handler run, and the download is answered only once the pages hold the
    /// cache
    #[test]
    fn a_staged_downloads_copy_into_its_pages_holds_up_no_other_completion() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        queues(&mut r);
        let page = r.page;
        let length = 2 * page;
        let before = ram_bytes(&r, 1, length, Some(0x11));
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        complete_staged(&r);

        let lands_out = r.dec.caches().lands_out();
        lands_out.hold();
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let out = copies(&r.p.call_log().since(mark));
        assert_eq!(out.len(), 1, "{out:?}");
        buffer_bytes(&r, out[0].1, Some(0xc3));
        // Another queue's command buffer, committed after the download's.
        let queue = r.device.new_command_queue().expect("a queue");
        let cb = queue.command_buffer(ON).unwrap().expect("a command buffer");
        let other = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&other);
        cb.add_completed_handler(
            ON,
            Box::new(move |_: CompletedInfo| set.store(true, Ordering::SeqCst)),
        )
        .unwrap();
        cb.commit(ON).unwrap();
        r.p.world().complete_all(CompleteOn::Thread);
        assert!(
            other.load(Ordering::SeqCst),
            "the other queue's completion went through while the copy into the pages waits"
        );
        assert!(!done.load(Ordering::SeqCst), "not before the pages hold it");
        assert_eq!(
            ram_bytes(&r, 1, length, None),
            before,
            "the pages wait for the copy"
        );

        lands_out.release();
        lands_out.flush();
        assert!(
            done.load(Ordering::SeqCst),
            "answered once the pages hold it"
        );
        assert!(
            ram_bytes(&r, 1, length, None).iter().all(|&b| b == 0xc3),
            "the pages hold what the GPU copied out of the cache"
        );
    }

    /// Where the caches' copies are staged, a download of a cache laid out at the GPU's pitch
    /// moves into the pages only what its GPU copy wrote of its staging buffer, whose other
    /// bytes, made unzeroed or left there by an earlier copy, never reach the guest: each row's
    /// texels, not the padding between the surface's rows nor the bytes past the last row
    #[test]
    fn a_staged_download_moves_only_what_its_gpu_copy_wrote() {
        use super::super::surface_pages::tests::one_plane;
        let mut r = rig(16);
        r.dec.set_staged_surface_copies();
        r.p.world().lay_linear_rows(Some(256));
        queues(&mut r);
        let page = r.page;
        // Three rows 800 apart of 704 texel bytes, which the GPU lays 768 apart.
        let (pitch, texels, rows) = (800u64, 704u64, 3u64);
        assert_eq!(
            r.pages_laid_out(
                BLOCK,
                0,
                &[(1, 1)],
                page,
                RGFX_SURFACE_PAGES_CACHED,
                Some(one_plane(pitch, texels, rows))
            ),
            RGFX_STATUS_OK
        );
        assert_eq!(r.dec.caches().counts().repitched, 1);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let before = ram_bytes(&r, 1, page, Some(0x5a));

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        let out = copies(&calls);
        assert_eq!(out.len(), 3, "a copy a row: {out:?}");
        let staging = out[0].1;
        assert!(
            out.iter()
                .all(|&(from, to)| (from, to) == (out[0].0, staging))
        );
        let parts = offsets(&calls);
        assert_eq!(
            parts,
            [(0, 0, 704), (768, 800, 704), (1536, 1600, 704)],
            "each row from the GPU's pitch to the surface's"
        );
        // The buffer's bytes as made unzeroed or left by an earlier copy: a marker, then the
        // GPU's copy writes its parts.
        buffer_bytes(&r, staging, Some(0xee));
        for &(_, at, bytes) in &parts {
            fill_buffer(&r, staging, at..at + bytes, 0xc3);
        }
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));
        let after = ram_bytes(&r, 1, page, None);
        for (at, (&now, &was)) in after.iter().zip(&before).enumerate() {
            let at = at as u64;
            match at / pitch < rows && at % pitch < texels {
                true => assert_eq!(now, 0xc3, "byte {at:#x}, a texel: the GPU's copy's"),
                false => assert_eq!(
                    now, was,
                    "byte {at:#x}, padding or past the rows: the CPU's"
                ),
            }
        }
    }

    /// The staged copies' first two pieces made are whole and kept, whatever the length the copy
    /// needs, each made on the copy's own thread: a copy takes an idle one for each piece it
    /// needs, and gives it back to the idle ones; once both are kept, a copy that finds none idle
    /// makes a scratch piece of its own length, let go of as it is given back, counted. Nothing is
    /// made but by a copy, and a kept piece is never let go of as it comes back
    #[test]
    fn the_staged_copies_first_two_pieces_made_are_kept_whole_and_circulate() {
        let r = rig(8);
        let page = r.page;
        let piece = 2 * page;
        let spares = Spares::<FakePlatform>::new(2 * piece, piece);
        let tick = Arc::new(AtomicU64::new(0));
        let now: Now =
            Arc::new(move || MonoTime::from_nanos(tick.fetch_add(1000, Ordering::SeqCst)));
        let codes = [
            SPARES_MADE.0,
            SPARES_MADE_KIB,
            SPARES_LET_GO.0,
            SPARES_LET_GO.1,
            SPARES_DROPPED.0,
            PIECES_TAKEN,
            PIECES_SPARED,
        ];
        let before = codes.map(counted);
        let here = std::thread::current().name().map(str::to_owned);

        // The first copy needs a page: a whole piece, made on its thread and kept.
        let mark = r.p.call_log().mark();
        let first = (spares.pieces(&r.device, &[page], true, Some(&now)))
            .unwrap()
            .expect("a piece");
        let calls = r.p.call_log().since(mark);
        assert_eq!(scratch_made(&calls), [piece], "whole");
        assert!(
            (calls.iter())
                .filter(|c| c.sel == SCRATCH_BUFFER)
                .all(|c| c.thread == here),
            "on the copy's thread"
        );
        assert_eq!(spares.held(), (vec![], 1), "one kept, held by the copy");

        // A second, while the first is in flight: the second kept piece, then a scratch one.
        let mark = r.p.call_log().mark();
        let second = (spares.pieces(&r.device, &[page, page], false, Some(&now)))
            .unwrap()
            .expect("two pieces");
        assert_eq!(
            scratch_made(&r.p.call_log().since(mark)),
            [piece, page],
            "the second kept piece whole, then one of the copy's own length"
        );
        assert_eq!(spares.held(), (vec![], 2));

        // Given back: the kept pieces go idle, the scratch one is let go of.
        give_back(first);
        give_back(second);
        assert_eq!(spares.held(), (vec![piece, piece], 2), "both kept, idle");

        // A third copy takes both and makes only what it lacks, of its own length.
        let mark = r.p.call_log().mark();
        let mut third = (spares.pieces(&r.device, &[piece, page, page], false, Some(&now)))
            .unwrap()
            .expect("three pieces");
        assert_eq!(
            scratch_made(&r.p.call_log().since(mark)),
            [page],
            "the two kept taken; one made"
        );
        assert_eq!(spares.held(), (vec![], 2));

        // A kept piece dropped, not given back, leaves the kept pieces: the next copy that finds
        // none idle makes a whole one in its place.
        drop(third.swap_remove(0));
        assert_eq!(spares.held(), (vec![], 1), "one kept left");
        let mark = r.p.call_log().mark();
        let fourth = (spares.pieces(&r.device, &[page], false, Some(&now)))
            .unwrap()
            .expect("a piece");
        assert_eq!(
            scratch_made(&r.p.call_log().since(mark)),
            [piece],
            "a whole one made, kept in its place"
        );
        give_back(third);
        give_back(fourth);
        assert_eq!(spares.held(), (vec![piece, piece], 2));

        let after = codes.map(counted);
        let kib = |bytes: u64| bytes.div_ceil(1024);
        assert_eq!(
            [0, 1, 2, 3, 4, 5, 6].map(|i| after[i] - before[i]),
            [3, 3 * kib(piece), 2, 2 * kib(page), 1, 7, 2],
            "three kept made, two scratch let go of, one kept dropped; seven pieces taken, two \
             of them idle kept ones"
        );
    }

    /// A staged copy's pieces given back under the caches' lock (those reserved for a block whose
    /// cache goes, or those its copies left) put the kept ones back at once, and let go of the
    /// scratch ones only once the lock is let go of
    #[test]
    fn scratch_pieces_given_back_under_the_caches_lock_are_let_go_of_after_it() {
        let r = rig(8);
        r.dec.set_staged_surface_copies();
        let page = r.page;
        let piece = 2 * page;
        r.dec.surface_caches.set_staging_piece(piece);
        let spares = Arc::clone(&r.dec.caches().spares);
        let pieces = (spares.pieces(&r.device, &[page, page, page], false, None))
            .unwrap()
            .expect("three pieces");
        let let_go = counted(SPARES_LET_GO.0);
        {
            let mut state = r.dec.surface_caches.lock();
            state.give_back(pieces);
            assert_eq!(
                spares.held(),
                (vec![piece, piece], 2),
                "the kept ones, back"
            );
            assert_eq!(
                state.let_go.len(),
                1,
                "the scratch one, held to the lock's end"
            );
        }
        assert!(r.dec.caches().let_go.is_empty(), "let go of with the lock");
        assert_eq!(counted(SPARES_LET_GO.0), let_go + 1);
    }

    /// The lengths of the scratch buffers `calls` made.
    fn scratch_made(calls: &[Call]) -> Vec<u64> {
        (calls.iter())
            .filter(|c| c.sel == SCRATCH_BUFFER)
            .map(|c| c.args[0].as_u64().expect("a length"))
            .collect()
    }

    /// Where the caches' copies are staged, a use whose fill lacks pieces the spares do not hold
    /// has them made as its command buffer begins with the caches' lock let go of, and reserved
    /// for its block: the fill takes them, its CPU's bytes in them, and makes none under the lock
    /// ([`PIECE_MAKES_LOCKED`])
    #[test]
    fn a_staged_fills_pieces_are_made_with_the_caches_lock_let_go_of() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        queues(&mut r);
        let page = r.page;
        let length = 2 * page;
        let written = ram_bytes(&r, 1, length, Some(0x11));
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        let locked = counted(PIECE_MAKES_LOCKED);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        let made: Vec<Option<u64>> = (calls.iter())
            .filter(|c| c.sel == SCRATCH_BUFFER)
            .map(|c| c.args[0].as_u64())
            .collect();
        assert_eq!(
            made,
            [Some(PIECE)],
            "its piece made, whole: the first made is kept"
        );
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1);
        assert_eq!(
            buffer_bytes(&r, filled[0].0, None)[..written.len()],
            written,
            "the CPU's bytes, in the piece reserved for the fill"
        );
        assert_eq!(
            counted(PIECE_MAKES_LOCKED),
            locked,
            "none made under the lock"
        );
    }

    /// Where the caches' copies are staged, a present's fill that lacks pieces the spares do not
    /// hold has them made with the caches' lock let go of, and reserved for its block: the fill
    /// takes them, its CPU's bytes in them, and makes none under the lock ([`PIECE_MAKES_LOCKED`])
    #[test]
    fn a_staged_presents_fill_makes_its_pieces_with_the_caches_lock_let_go_of() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        queues(&mut r);
        let page = r.page;
        let length = 2 * page;
        let written = ram_bytes(&r, 1, length, Some(0x2d));
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        let locked = counted(PIECE_MAKES_LOCKED);
        let mark = r.p.call_log().mark();
        let wait = (r.dec.surface_caches)
            .fill_now(&r.device, BLOCK, 1)
            .unwrap()
            .expect("a wait for the fill");
        let calls = r.p.call_log().since(mark);
        let made: Vec<Option<u64>> = (calls.iter())
            .filter(|c| c.sel == SCRATCH_BUFFER)
            .map(|c| c.args[0].as_u64())
            .collect();
        assert_eq!(
            made,
            [Some(PIECE)],
            "its piece made, whole: the first made is kept"
        );
        let filled = copies(&calls);
        assert_eq!(filled.len(), 1);
        assert_eq!(
            buffer_bytes(&r, filled[0].0, None)[..written.len()],
            written,
            "the CPU's bytes, in the piece reserved for the fill"
        );
        assert_eq!(
            counted(PIECE_MAKES_LOCKED),
            locked,
            "none made under the lock"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(wait.done());
    }

    /// Where the caches' copies are staged, a download whose copy lacks pieces the spares do not
    /// hold has them made by the thread that asks it with the caches' lock let go of, and
    /// reserved for its block: the copy, made in its writer's finish, takes them, and makes none
    /// under the lock ([`PIECE_MAKES_LOCKED`]); the pages hold what it copied out
    #[test]
    fn a_staged_downloads_pieces_are_made_with_the_caches_lock_let_go_of() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        queues(&mut r);
        let page = r.page;
        let length = 2 * page;
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        // The use writes the cache, and its fill's piece stays in flight: no spare holds one.
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let lands_out = r.dec.caches().lands_out();
        lands_out.hold();
        let locked = counted(PIECE_MAKES_LOCKED);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let made: Vec<(u64, Option<String>)> = (r.p.call_log().since(mark).iter())
            .filter(|c| c.sel == SCRATCH_BUFFER)
            .map(|c| (c.args[0].as_u64().expect("a length"), c.thread.clone()))
            .collect();
        let here = std::thread::current().name().map(str::to_owned);
        assert_eq!(
            made,
            [(PIECE, here)],
            "its piece, made whole by the thread that asked it: the second made is kept"
        );
        assert!(
            eventually(|| {
                r.p.world().complete_all(CompleteOn::Caller);
                copies(&r.p.call_log().since(mark)).len() == 1
            }),
            "the download's copy, once the use finished"
        );
        let out = copies(&r.p.call_log().since(mark));
        buffer_bytes(&r, out[0].1, Some(0x5a));
        lands_out.release();
        assert!(eventually(|| {
            complete_staged(&r);
            done.load(Ordering::SeqCst)
        }));
        assert!(
            ram_bytes(&r, 1, length, None).iter().all(|&b| b == 0x5a),
            "the pages hold what the GPU copied out of the cache"
        );
        assert_eq!(
            counted(PIECE_MAKES_LOCKED),
            locked,
            "none made under the lock"
        );
    }

    /// Where the caches' copies are staged, a release whose copy lacks pieces the spares do not
    /// hold has them made on the releases' pace's thread ([`RELEASE_PACE_THREAD`]), with no lock
    /// of the caches' held, and reserved for its block: neither the ring-0 thread that asked it
    /// nor the caches' lock waits for a make, and the copy takes them, making none under the lock
    /// ([`PIECE_MAKES_LOCKED`]). It is answered once its copy lands, the pages holding the cache
    #[test]
    fn a_staged_releases_pieces_are_made_off_its_ring_and_the_caches_lock() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        queues(&mut r);
        let page = r.page;
        let length = 2 * page;
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], length, true),
            RGFX_STATUS_OK
        );
        // The use writes the cache, and its fill's piece stays in flight: no spare holds one.
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let lands_out = r.dec.caches().lands_out();
        lands_out.hold();
        let locked = counted(PIECE_MAKES_LOCKED);
        let mark = r.p.call_log().mark();
        let done = release(&r, BLOCK);
        // The use is not finished yet, so its fill's piece is not given back meanwhile.
        assert!(
            eventually(|| (r.p.call_log().sels_since(mark)).contains(&SCRATCH_BUFFER)),
            "the release's piece made"
        );
        assert!(
            eventually(|| {
                r.p.world().complete_all(CompleteOn::Caller);
                copies(&r.p.call_log().since(mark)).len() == 1
            }),
            "the release's copy, once the use finished"
        );
        let calls = r.p.call_log().since(mark);
        let made: Vec<(u64, Option<String>)> = (calls.iter())
            .filter(|c| c.sel == SCRATCH_BUFFER)
            .map(|c| (c.args[0].as_u64().expect("a length"), c.thread.clone()))
            .collect();
        assert_eq!(
            made,
            [(PIECE, Some(RELEASE_PACE_THREAD.to_owned()))],
            "its piece, made whole on the pace's thread: the second made is kept"
        );
        let out = copies(&calls);
        buffer_bytes(&r, out[0].1, Some(0xc3));
        lands_out.release();
        assert!(eventually(|| {
            complete_staged(&r);
            done.load(Ordering::SeqCst)
        }));
        assert!(
            ram_bytes(&r, 1, length, None).iter().all(|&b| b == 0xc3),
            "the pages hold what the GPU copied out of the cache"
        );
        assert_eq!(
            counted(PIECE_MAKES_LOCKED),
            locked,
            "none made under the lock"
        );
    }

    /// One place of [`pack`]'s.
    fn place(bytes: Range<u64>, piece: usize, at: u64, of: usize) -> Place {
        Place {
            bytes,
            piece,
            at,
            of,
        }
    }

    /// A staged copy's ranges lie back to back in its pieces ([`pack`]): a range that crosses a
    /// piece's end is split there, its rest at the next piece's first byte; every piece is whole
    /// but the last, its bytes rounded up to rt's granule and no longer than a piece; an empty
    /// range takes no place, and no range no piece
    #[test]
    fn a_staged_copys_ranges_lie_back_to_back_split_at_each_pieces_end() {
        let g = PIECE_GRANULE;
        let piece = 4 * g;
        assert_eq!(
            pack(std::iter::once(100..300), piece),
            Packed {
                lens: vec![g],
                places: vec![place(100..300, 0, 0, 0)],
            },
            "under a piece: one place, its piece the granule"
        );
        let packed = pack(
            [0..g, 5 * g..5 * g, 8 * g..8 * g + 100, 10 * g..13 * g + 1],
            piece,
        );
        assert_eq!(
            packed.places,
            [
                place(0..g, 0, 0, 0),
                place(8 * g..8 * g + 100, 0, g, 2),
                place(10 * g..13 * g - 100, 0, g + 100, 3),
                place(13 * g - 100..13 * g + 1, 1, 0, 3),
            ],
            "the empty range takes no place; the last is split at the first piece's end"
        );
        assert_eq!(
            packed.lens,
            [piece, g],
            "the last piece its 101 bytes' granule"
        );
        assert_eq!(
            pack(std::iter::once(0..2 * piece), piece).lens,
            [piece, piece],
            "a range of two pieces ends at the second's end, with no third"
        );
        assert_eq!(
            pack(std::iter::once(0..g + 5), g + 10).lens,
            [g + 10],
            "rounded up to the granule, cut to the piece"
        );
        assert_eq!(pack(std::iter::once(3..3), piece), pack([], piece));
        assert!(pack([], piece).lens.is_empty());
    }

    /// The bytes of spans a staged copy out moves into its pages lie where [`pack`] laid the
    /// bytes that hold them ([`placed`]): each span cut at the places it crosses, each part at
    /// its place's piece, from its place's offset there on
    #[test]
    fn a_staged_copy_outs_spans_lie_where_their_bytes_were_packed() {
        let places = pack([0..100, 200..400], 150).places;
        assert_eq!(
            places,
            [
                place(0..100, 0, 0, 0),
                place(200..250, 0, 100, 1),
                place(250..400, 1, 0, 1),
            ]
        );
        assert_eq!(
            placed(&[50..60, 90..230, 300..310], &places),
            [
                place(50..60, 0, 50, 0),
                place(90..100, 0, 90, 1),
                place(200..230, 0, 100, 1),
                place(300..310, 1, 50, 2),
            ]
        );
        assert!(
            placed(std::slice::from_ref(&(100..200)), &places).is_empty(),
            "between the places"
        );
    }

    /// The rig's RAM from page `first`, its `length` bytes written with a pattern of period 251,
    /// which no shift by whole pages keeps, so a byte moved to another's place shows.
    fn ram_pattern(r: &Rig, first: u64, length: u64) -> Vec<u8> {
        let at = r
            .ram
            .host_addr(RAM + first * r.page)
            .unwrap()
            .as_ptr::<u8>();
        // SAFETY: the rig's RAM, `length` bytes from page `first` in it, which no work uses now.
        let bytes = unsafe { std::slice::from_raw_parts_mut(at, length.to_usize()) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        bytes.to_vec()
    }

    /// Where the caches' copies are staged, a copy longer than a piece lays its bytes in pieces
    /// of a piece's length at most ([`pack`]), none of the surface's: a fill's CPU copy writes
    /// each piece's share of the pages, and its GPU copy moves each piece into its own bytes of
    /// the cache; a download moves each piece's share back into its own bytes of the pages. The
    /// spares keep two pieces of the fill's three, which the download, longer than they hold,
    /// circulates, its third share in the first's piece once the first's bytes are in the pages
    /// ([`Rounds`]), making none; each piece is counted, and each make, the fill's as the cache's
    /// first staged copy's
    #[test]
    fn a_staged_copy_longer_than_a_piece_lays_its_bytes_in_pieces() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        let page = r.page;
        let piece = 2 * page;
        r.dec.surface_caches.set_staging_piece(piece);
        queues(&mut r);
        let length = 5 * page;
        let written = ram_pattern(&r, 1, length);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 5)], length, true),
            RGFX_STATUS_OK
        );
        let cache = cache_id(&r);
        let codes = [
            PIECES_TAKEN,
            PIECES_SPARED,
            PIECE_MAKES[0].0,
            PIECE_MAKES[1].0,
        ];
        let before = codes.map(counted);

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        let made: Vec<_> = (calls.iter())
            .filter(|c| c.sel == SCRATCH_BUFFER)
            .map(|c| c.args[0].as_u64())
            .collect();
        let last = page.next_multiple_of(PIECE_GRANULE).min(piece);
        assert_eq!(
            made,
            [Some(piece), Some(piece), Some(last)],
            "pieces, none of the surface's length"
        );
        let filled = copies_at(&calls);
        assert_eq!(
            (filled.iter())
                .map(|&(_, from, into, at, size)| (from, into, at, size))
                .collect::<Vec<_>>(),
            [
                (0, cache, 0, piece),
                (0, cache, piece, piece),
                (0, cache, 2 * piece, page)
            ],
            "each piece into its own bytes of the cache"
        );
        let staging: Vec<u64> = filled.iter().map(|c| c.0).collect();
        for (k, &id) in staging.iter().enumerate() {
            let from = (k as u64 * piece).to_usize();
            let share = &written[from..((k as u64 + 1) * piece).min(length).to_usize()];
            assert_eq!(
                buffer_bytes(&r, id, None)[..share.len()],
                *share,
                "piece {k}: the CPU's bytes of its share of the pages"
            );
        }
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        let out = copies_at(&calls);
        assert_eq!(
            (out.iter())
                .map(|&(from, at, _, into, size)| (from, at, into, size))
                .collect::<Vec<_>>(),
            [(cache, 0, 0, piece), (cache, piece, 0, piece)],
            "the first two rounds' shares of the cache, each into its piece"
        );
        assert_eq!(
            (calls.iter()).filter(|c| c.sel == SCRATCH_BUFFER).count(),
            0,
            "the two spares of the fill's, circulated: none made"
        );
        // The third round is committed once the first's bytes are in the pages, into its piece.
        let mut k = 0;
        while let Some(&round) = r.p.world().committed().first() {
            let out = copies_at(&r.p.call_log().since(mark));
            let (_, _, id, at, size) = out[k];
            fill_buffer(&r, id, at..at + size, 0xa0 + k as u8);
            complete_round(&r, round);
            k += 1;
        }
        assert_eq!(k, 3, "a command buffer a round");
        let out = copies_at(&r.p.call_log().since(mark));
        assert_eq!(out[2].2, out[0].2, "the third share in the first's piece");
        assert!(done.load(Ordering::SeqCst));
        let pages = ram_bytes(&r, 1, length, None);
        for (at, &b) in pages.iter().enumerate() {
            let k = (at as u64 / piece) as u8;
            assert_eq!(b, 0xa0 + k, "byte {at:#x}: piece {k}'s");
        }
        let after = codes.map(counted);
        assert_eq!(
            [0, 1, 2, 3].map(|i| after[i] - before[i]),
            [5, 2, 3, 0],
            "five pieces taken, two of them spares; three made for the first copy, none after"
        );
    }

    /// Where the caches' copies are staged, a download whose bytes take more pieces than the
    /// caches keep circulates the two kept ones ([`Rounds`]) and makes no piece: round `k`, a
    /// piece's length of the cache's bytes, goes into piece `k % 2`. The first two rounds are
    /// committed with the download, the second signalling the copy's own event at
    /// [`ROUNDS_BEGUN`], and neither the transfer event; each later round is committed only once
    /// the round before it in its piece has completed and its bytes are in the pages, and waits
    /// on the GPU for the first two. The pages then hold the cache's bytes, each in its own
    /// place, the host sets the copy's event to [`ROUNDS_DRAINED`] once, after the last round's
    /// bytes are in them, the download is answered then, and both kept pieces are idle again
    #[test]
    fn a_download_longer_than_the_kept_pieces_circulates_them_and_makes_none() {
        let mut r = rig(16);
        r.dec.set_staged_surface_copies();
        let page = r.page;
        let piece = 2 * page;
        r.dec.surface_caches.set_staging_piece(piece);
        queues(&mut r);
        // Nine pages: four whole pieces and a page, five rounds.
        let length = 9 * page;
        ram_pattern(&r, 1, length);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 9)], length, true),
            RGFX_STATUS_OK
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            r.dec.caches().spares.held(),
            (vec![piece, piece], 2),
            "the fill's first two pieces kept, idle"
        );
        let cache = cache_id(&r);
        let codes = [
            PIECES_TAKEN,
            PIECES_SPARED,
            PIECE_MAKES[0].0,
            PIECE_MAKES[1].0,
        ];
        let before = codes.map(counted);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(scratch_made(&calls), Vec::<u64>::new(), "no piece made");
        let first = r.p.world().committed();
        assert_eq!(
            first.len(),
            2,
            "the first two rounds, committed with the download"
        );
        assert_eq!(signals_of(&calls, first[0]), [], "round 0 signals nothing");
        let own = match signals_of(&calls, first[1])[..] {
            [(own, ROUNDS_BEGUN)] => own,
            ref other => panic!("round 1 signals the copy's own event alone: {other:?}"),
        };

        // Each round's GPU copy, then its completion: its bytes move into the pages, and only
        // then is the round after it in its piece committed.
        let cached: Vec<u8> = (0..length).map(|at| (at * 7 % 253) as u8 ^ 0x5a).collect();
        let share = |k: u64| (k * piece, piece.min(length - k * piece));
        let lands_out = r.dec.caches().lands_out();
        let mut into = Vec::new();
        for k in 0..5u64 {
            let calls = r.p.call_log().since(mark);
            let out = copies_at(&calls);
            assert_eq!(
                out.len().to_u64(),
                (k + 2).min(5),
                "round {k}: two rounds ahead"
            );
            let (from, id, at, size) = (
                out[k.to_usize()].1,
                out[k.to_usize()].2,
                out[k.to_usize()].3,
                out[k.to_usize()].4,
            );
            assert_eq!(
                (out[k.to_usize()].0, from, at, size),
                (cache, share(k).0, 0, share(k).1),
                "round {k}: its share of the cache into its piece"
            );
            into.push(id);
            write_buffer(
                &r,
                id,
                at,
                &cached[from.to_usize()..(from + size).to_usize()],
            );
            let flight = r.p.world().committed();
            let round = flight[0];
            if k >= 2 {
                assert_eq!(
                    waits_of(&calls, round),
                    [(own, ROUNDS_BEGUN)],
                    "round {k}: after the first two"
                );
                assert_eq!(signals_of(&calls, round), [], "round {k} signals nothing");
            }
            assert!(!done.load(Ordering::SeqCst), "round {k}: not answered yet");
            let moved = |r: &Rig| {
                ram_bytes(r, 1, length, None)[from.to_usize()..(from + size).to_usize()]
                    == cached[from.to_usize()..(from + size).to_usize()]
            };
            lands_out.hold();
            let at_end = r.p.call_log().mark();
            complete_one(&r, round);
            assert_eq!(
                r.p.world().committed(),
                flight[1..],
                "round {k}: nothing committed before its bytes are in the pages"
            );
            assert!(!moved(&r), "round {k}: its bytes not moved yet");
            lands_out.release();
            lands_out.flush();
            assert!(moved(&r), "round {k}: its bytes in the pages");
            let wants = flight.len() - 1 + usize::from(k + 2 < 5);
            assert_eq!(
                r.p.world().committed().len(),
                wants,
                "round {k}: the round after it in its piece committed once it moved out"
            );
            let sets = sets_of(&r.p.call_log().since(at_end), own);
            let drained: &[u64] = if k == 4 { &[ROUNDS_DRAINED] } else { &[] };
            assert_eq!(
                sets, drained,
                "round {k}: the copy's event set after the last alone"
            );
        }
        assert_ne!(into[0], into[1], "two pieces");
        for (k, &id) in into.iter().enumerate() {
            assert_eq!(id, into[k % 2], "round {k} in piece {}", k % 2);
        }
        assert!(
            done.load(Ordering::SeqCst),
            "answered once the last round landed"
        );
        assert!(
            ram_bytes(&r, 1, length, None) == cached,
            "the pages hold the cache's bytes, each in its place"
        );
        assert_eq!(event_now(&r, own), ROUNDS_DRAINED);
        assert_eq!(
            r.dec.caches().spares.held(),
            (vec![piece, piece], 2),
            "both kept pieces idle again"
        );
        let after = codes.map(counted);
        assert_eq!(
            [0, 1, 2, 3].map(|i| after[i] - before[i]),
            [2, 2, 0, 0],
            "two pieces taken, both kept ones; none made"
        );
    }

    /// A rig as [`a_download_longer_than_the_kept_pieces_circulates_them_and_makes_none`]'s: the
    /// caches' copies staged in pieces of two pages, its block at [`BLOCK`] nine pages of a
    /// surface from page 1, filled and written by a command buffer of queue 1, all completed, the
    /// fill's first two pieces kept; and a block of one page at page 12, `BLOCK + 0x10000`, its
    /// cache filled alike.
    fn circulating() -> Rig {
        let mut r = rig(16);
        r.dec.set_staged_surface_copies();
        let page = r.page;
        r.dec.surface_caches.set_staging_piece(2 * page);
        queues(&mut r);
        ram_pattern(&r, 1, 9 * page);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 9)], 9 * page, true),
            RGFX_STATUS_OK
        );
        assert_eq!(
            r.pages_cached(BLOCK + 0x10000, &[(12, 1)], page, true),
            RGFX_STATUS_OK
        );
        use_surfaces(
            &mut r,
            1,
            0x100,
            &[(BLOCK, 0, true), (BLOCK + 0x10000, 0, false)],
        );
        r.p.world().complete_all(CompleteOn::Caller);
        r
    }

    /// The command buffers committed since `before`, the ones in flight then.
    fn new_since(
        r: &Rig,
        before: &[reims_vgpu_vulkan::core::platform::ObjId],
    ) -> Vec<reims_vgpu_vulkan::core::platform::ObjId> {
        (r.p.world().committed().into_iter())
            .filter(|cb| !before.contains(cb))
            .collect()
    }

    /// Where a download circulates its pieces ([`Rounds`]), the uses of its cache asked while it
    /// is in flight come after it on the GPU, its later rounds being on a queue of their own: a
    /// fill of the cache on the transfer queue, a command buffer that writes it, and a download
    /// of that write each wait for the copy's own event at [`ROUNDS_DRAINED`], which the host
    /// sets only once the last round's bytes are in the pages, so a writer sees the whole
    /// download; the second download's bytes then land over the first's. A fill of another
    /// surface asked meanwhile waits for nothing of the download's, and is committed between its
    /// rounds
    #[test]
    fn the_uses_of_a_circulating_downloads_cache_come_after_it_and_others_go_between() {
        let mut r = circulating();
        let page = r.page;
        let length = 9 * page;
        let other = BLOCK + 0x10000;
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let rounds = r.p.world().committed();
        assert_eq!(rounds.len(), 2);
        let own = signals_of(&r.p.call_log().since(mark), rounds[1])[0].0;
        // Held, as the second download's copy takes the cache's place for its own.
        let held = r.p.world().find(own).expect("the copy's event");
        let own_now = || reims_vgpu_vulkan::core::testkit::objects::event_value(held.obj());

        // A fill of the other surface: committed now, waiting for nothing of the download's.
        let flight = r.p.world().committed();
        use_surfaces(&mut r, 1, 0x101, &[(other, 1, false)]);
        let other_fill = new_since(&r, &flight);
        let calls = r.p.call_log().since(mark);
        assert!(
            !other_fill.is_empty(),
            "the other surface's fill committed during the download"
        );
        for &cb in &other_fill {
            assert!(
                waits_of(&calls, cb).iter().all(|&(event, _)| event != own),
                "the other surface's fill waits for nothing of the download's"
            );
        }
        // A fill of the download's cache, a writer of it, and a download of that write.
        let flight = r.p.world().committed();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 1, false)]);
        let fill = new_since(&r, &flight);
        let flight = r.p.world().committed();
        use_surfaces(&mut r, 2, 0x103, &[(BLOCK, 1, true)]);
        let writer = new_since(&r, &flight);
        let flight = r.p.world().committed();
        let again = download(&r, BLOCK);
        let second = new_since(&r, &flight);
        let calls = r.p.call_log().since(mark);
        for (what, cbs) in [
            ("the fill", &fill),
            ("the writer", &writer),
            ("the download", &second),
        ] {
            assert!(
                cbs.iter()
                    .any(|&cb| waits_of(&calls, cb).contains(&(own, ROUNDS_DRAINED))),
                "{what} waits for the first download's last round's bytes"
            );
        }

        // The first download's rounds, as the GPU ends them, into the kept pair: the other
        // surface's fill goes between them; the copy's event reaches ROUNDS_DRAINED once the
        // pages hold them all.
        let cache = cache_id(&r);
        let outs = |r: &Rig| -> Vec<(u64, u64, u64, u64, u64)> {
            (copies_at(&r.p.call_log().since(mark)).into_iter())
                .filter(|&(source, ..)| source == cache)
                .collect()
        };
        let pair = [outs(&r)[0].2, outs(&r)[1].2];
        let cached: Vec<u8> = (0..length).map(|at| (at * 7 % 253) as u8 ^ 0x5a).collect();
        let mut ours = rounds.clone();
        let mut k = 0usize;
        while let Some(&round) = ours.first() {
            let mine: Vec<_> = (outs(&r).into_iter())
                .filter(|&(_, _, id, ..)| pair.contains(&id))
                .collect();
            let (_, from, id, at, size) = mine[k];
            write_buffer(
                &r,
                id,
                at,
                &cached[from.to_usize()..(from + size).to_usize()],
            );
            assert!(
                own_now() < ROUNDS_DRAINED,
                "round {k}: the uses after it still wait"
            );
            let flight = r.p.world().committed();
            complete_round(&r, round);
            ours.remove(0);
            ours.extend(new_since(&r, &flight));
            if k == 0 {
                let committed = r.p.world().committed();
                let at = |cb| committed.iter().position(|&c| c == cb);
                assert!(
                    other_fill.iter().all(|&cb| at(cb) < at(ours[1])),
                    "the other surface's fill committed before the third round"
                );
            }
            k += 1;
        }
        assert_eq!(k, 5);
        assert!(done.load(Ordering::SeqCst));
        assert_eq!(own_now(), ROUNDS_DRAINED, "the uses after it go on");
        assert!(
            ram_bytes(&r, 1, length, None) == cached,
            "a writer after it sees the whole download"
        );
        // The rest in commit order, the second download's rounds in pieces of its own.
        let from_second: Vec<u8> = (0..length).map(|at| (at * 3 % 241) as u8 ^ 0xa5).collect();
        let mut written = 0;
        for _ in 0..1000 {
            let Some(&cb) = r.p.world().committed().first() else {
                break;
            };
            let theirs: Vec<_> = (outs(&r).into_iter())
                .filter(|&(_, _, id, ..)| !pair.contains(&id))
                .collect();
            for &(_, from, id, at, size) in &theirs[written..] {
                write_buffer(
                    &r,
                    id,
                    at,
                    &from_second[from.to_usize()..(from + size).to_usize()],
                );
            }
            written = theirs.len();
            complete_round(&r, cb);
        }
        assert!(again.load(Ordering::SeqCst), "the second download answered");
        assert!(
            ram_bytes(&r, 1, length, None) == from_second,
            "the second download's bytes over the first's"
        );
    }

    /// Where the platform makes no event, no command buffer or no encoder for a download's
    /// second round, the download circulates no piece: it takes a piece for each piece's length,
    /// the two kept ones and three made, on one command buffer that signals the transfer event,
    /// and its pages then hold the cache's bytes, each in its own place
    #[test]
    fn a_download_whose_rounds_the_platform_makes_not_takes_a_piece_for_each() {
        use reims_vgpu_vulkan::core::testkit::script::Step;
        for (sel, skip) in [
            ("newSharedEvent", 0),
            ("commandBuffer", 1),
            ("blitCommandEncoder", 1),
        ] {
            let r = circulating();
            let page = r.page;
            let length = 9 * page;
            let cache = cache_id(&r);
            r.p.script().after(sel, skip, Step::Nil);
            let mark = r.p.call_log().mark();
            let done = download(&r, BLOCK);
            let calls = r.p.call_log().since(mark);
            assert_eq!(
                scratch_made(&calls),
                [
                    2 * page,
                    2 * page,
                    page.next_multiple_of(PIECE_GRANULE).min(2 * page)
                ],
                "{sel}: the three pieces the kept two lack"
            );
            let flight = r.p.world().committed();
            assert_eq!(flight.len(), 1, "{sel}: one command buffer");
            let signals = signals_of(&calls, flight[0]);
            assert_eq!(
                signals.len(),
                1,
                "{sel}: it signals the transfer event: {signals:?}"
            );
            let cached: Vec<u8> = (0..length).map(|at| (at * 5 % 239) as u8 ^ 0x3c).collect();
            let out = copies_at(&calls);
            assert_eq!(out.len(), 5, "{sel}: a copy a piece");
            for &(source, from, id, at, size) in &out {
                assert_eq!(source, cache);
                write_buffer(
                    &r,
                    id,
                    at,
                    &cached[from.to_usize()..(from + size).to_usize()],
                );
            }
            complete_staged(&r);
            assert!(done.load(Ordering::SeqCst), "{sel}: answered");
            assert!(
                ram_bytes(&r, 1, length, None) == cached,
                "{sel}: the pages hold the cache's bytes, each in its place"
            );
            assert_eq!(
                r.dec.caches().spares.held(),
                (vec![2 * page, 2 * page], 2),
                "{sel}: both kept pieces idle again"
            );
        }
    }

    /// A later round of a circulating download that the platform refuses ends the copy before
    /// its last bytes reach the pages: the download is answered refused, never done, counted
    /// under its own code, and the next download copies the cache again and is answered done
    #[test]
    fn a_circulating_download_whose_later_round_the_platform_refuses_is_refused() {
        use reims_vgpu_vulkan::core::testkit::script::Step;
        let r = circulating();
        // Rounds 0 and 1 go with the download: round 2's copy is the third.
        r.p.script().after(COPY, 2, Step::Nil);
        let before = counted("surface-copy-refused");
        let (done, refused) = download_answered(&r, BLOCK);
        complete_staged(&r);
        assert!(refused.load(Ordering::SeqCst), "refused");
        assert!(!done.load(Ordering::SeqCst), "never done");
        assert_eq!(counted("surface-copy-refused"), before + 1);
        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        assert!(
            !copies_at(&r.p.call_log().since(mark)).is_empty(),
            "copied again"
        );
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
    }

    /// Writes `bytes` over the Shared buffer of id `id` from its byte `at`, as a GPU copy into it
    /// would.
    fn write_buffer(r: &Rig, id: u64, at: u64, bytes: &[u8]) {
        use reims_vgpu_vulkan::core::platform::ObjId;
        use reims_vgpu_vulkan::core::testkit::objects::kind;
        let buffer = (r.p.world().find(ObjId(id)))
            .and_then(|o| o.cast::<kind::Buffer>())
            .expect("a live buffer");
        assert!(at + bytes.len().to_u64() <= buffer.length() && !buffer.contents().is_null());
        // SAFETY: a live Shared buffer's bytes from `at`, inside its length, which no work of the
        // test's uses now.
        unsafe {
            let into = buffer.contents().as_ptr::<u8>().add(at.to_usize());
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), into, bytes.len());
        }
    }

    /// Where the caches' copies are staged, a download whose copy the spares serve in part takes
    /// the spares that serve it into its block's reserve before it lets go of the caches' lock to
    /// make the piece they lack: the make takes no spare counted for the copy, which then finds
    /// each of its pieces reserved, and makes none under the lock ([`PIECE_MAKES_LOCKED`]). A
    /// copy longer than the kept pieces reserves the two it circulates ([`Rounds`])
    #[test]
    fn a_reservation_holds_the_spares_it_counts_while_it_makes_the_rest() {
        let mut r = rig(8);
        r.dec.set_staged_surface_copies();
        let page = r.page;
        let piece = 2 * page;
        r.dec.surface_caches.set_staging_piece(piece);
        queues(&mut r);
        let length = 5 * page;
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 5)], length, true),
            RGFX_STATUS_OK
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        // The fill's first two pieces are the kept ones; one is held aside, as a copy in flight
        // holds it, and the download's copy, of three pieces' bytes, circulates two.
        assert_eq!(
            r.dec.caches().spares.held(),
            (vec![piece, piece], 2),
            "the fill's pieces kept"
        );
        let aside = (r.dec.caches().spares.take(piece)).expect("an idle kept piece");
        let locked = counted(PIECE_MAKES_LOCKED);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            scratch_made(&calls),
            vec![piece],
            "the one piece the idle kept one lacks"
        );
        assert_eq!(
            copies_at(&calls).len(),
            2,
            "the download's first two rounds, at once"
        );
        assert_eq!(
            counted(PIECE_MAKES_LOCKED),
            locked,
            "none made under the lock"
        );
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));
        give_back(vec![aside]);
    }

    /// Where the caches' copies are staged, a download of a cache laid out at the GPU's pitch
    /// whose rows cross its pieces' ends moves each part of a row its piece holds into that
    /// row's own bytes of the pages: each row's texels, cut at the pieces' ends, land in the
    /// pages from the piece that holds them, and no padding between the rows nor byte past the
    /// last moves
    #[test]
    fn a_staged_download_whose_rows_cross_its_pieces_ends_lands_each_in_its_place() {
        use super::super::surface_pages::tests::one_plane;
        let mut r = rig(16);
        r.dec.set_staged_surface_copies();
        r.dec.surface_caches.set_staging_piece(1024);
        r.p.world().lay_linear_rows(Some(256));
        queues(&mut r);
        let page = r.page;
        // Three rows 800 apart of 704 texel bytes, which the GPU lays 768 apart; pieces of 1 KiB.
        let (pitch, texels, rows) = (800u64, 704u64, 3u64);
        assert_eq!(
            r.pages_laid_out(
                BLOCK,
                0,
                &[(1, 1)],
                page,
                RGFX_SURFACE_PAGES_CACHED,
                Some(one_plane(pitch, texels, rows))
            ),
            RGFX_STATUS_OK
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let before = ram_bytes(&r, 1, page, Some(0x5a));

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        // Each round's GPU copy, then its completion, which commits the round after it in its
        // piece: each copy's round the piece of the packed bytes that holds it.
        let round = [0, 0, 1, 1, 2];
        let mut k = 0;
        while let Some(&cb) = r.p.world().committed().first() {
            let out = copies_at(&r.p.call_log().since(mark));
            if k == 0 {
                assert_eq!(
                    out.len(),
                    4,
                    "the first two rounds' copies, at once: {out:?}"
                );
                for &(_, _, id, ..) in &out {
                    buffer_bytes(&r, id, Some(0xee));
                }
            }
            for (&(_, _, into, at, size), _) in out.iter().zip(round).filter(|&(_, of)| of == k) {
                fill_buffer(&r, into, at..at + size, 0xc0 + k as u8);
            }
            complete_round(&r, cb);
            k += 1;
        }
        assert_eq!(
            k, 3,
            "a command buffer a round, none past the last that moves bytes"
        );
        let out = copies_at(&r.p.call_log().since(mark));
        let mut pieces: Vec<u64> = Vec::new();
        for &(_, _, id, ..) in &out {
            if !pieces.contains(&id) {
                pieces.push(id);
            }
        }
        assert_eq!(
            pieces.len(),
            2,
            "the rows lie in the first three rounds, which circulate two pieces: {out:?}"
        );
        let piece = |id| pieces.iter().position(|&p| p == id).unwrap();
        assert_eq!(
            (out.iter().zip(round))
                .map(|(&(_, from, id, at, size), round)| (round, piece(id), from, at, size))
                .collect::<Vec<_>>(),
            [
                (0, 0, 0, 0, 704),
                (0, 0, 768, 800, 224),
                (1, 1, 992, 0, 480),
                (1, 1, 1536, 576, 448),
                (2, 0, 1984, 0, 256),
            ],
            "each row from the GPU's pitch to its bytes of its round's piece"
        );
        assert!(done.load(Ordering::SeqCst));
        let after = ram_bytes(&r, 1, page, None);
        for (at, (&now, &was)) in after.iter().zip(&before).enumerate() {
            let at = at as u64;
            match at / pitch < rows && at % pitch < texels {
                true => assert_eq!(
                    now,
                    0xc0 + (at / 1024) as u8,
                    "byte {at:#x}, a texel: its piece's"
                ),
                false => assert_eq!(
                    now, was,
                    "byte {at:#x}, padding or past the rows: the CPU's"
                ),
            }
        }
    }

    /// The platform's command queue.
    type Queue = <FakePlatform as Platform>::CommandQueue;

    /// A command buffer on `queue`, of id `id`, that writes `BLOCK` at generation 0, begun and
    /// finished on the caches as the decoder does one that holds a video encoder: its queue is
    /// handed to [`Caches::finish`], for the early copies behind it.
    fn decode_into(r: &Rig, id: u64, queue: &Queue) {
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let caches = &r.dec.surface_caches;
        let (_, uses) = caches.before(&r.device, &cb, &writes, &NO_REACH).unwrap();
        (caches.finish(&r.device, id, Some(queue), &cb, uses.unwrap(), || {
            cb.commit(ON)
        }))
        .unwrap();
    }

    /// [`decode_into`], its completion, then a download: whether that was answered once done,
    /// and the copies it made. The surface is read back after the write.
    fn decode_then_lock(r: &Rig, id: u64, queue: &Queue) -> (bool, Vec<(u64, u64)>) {
        decode_into(r, id, queue);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        let done = download(r, BLOCK);
        let copied = copies(&r.p.call_log().since(mark));
        r.p.world().complete_all(CompleteOn::Caller);
        (done.load(Ordering::SeqCst), copied)
    }

    /// A surface whose decoded picture the CPU locks to read (a decoder's output, read by its
    /// client) is copied into its pages as the next decode into it ends, not at the lock after
    /// it: the decode is followed on its own queue by a command buffer of the host's, committed
    /// right behind it, which copies the cache into the pages and signals the queue's end event
    /// next; the download that follows copies nothing more and is answered once that copy lands
    #[test]
    fn a_surface_read_back_is_copied_out_behind_its_next_writer() {
        let r = cached();
        let cache = cache_id(&r);
        let queue = r.device.new_command_queue().unwrap();
        let (answered, copied) = decode_then_lock(&r, 7, &queue);
        assert!(answered);
        assert_eq!(copied.len(), 1, "the lock's download copies");
        let pages = copied[0].1;
        assert_eq!(copied[0].0, cache);

        let mark = r.p.call_log().mark();
        decode_into(&r, 7, &queue);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            copies(&calls),
            [(cache, pages)],
            "copied out behind the writer"
        );
        let commits: Vec<usize> = (calls.iter().enumerate())
            .filter(|(_, c)| c.sel == "commit")
            .map(|(i, _)| i)
            .collect();
        let copy = calls.iter().position(|c| c.sel == COPY).unwrap();
        assert_eq!(commits.len(), 2, "the writer, then the copy");
        assert!(commits[0] < copy && copy < commits[1]);
        let signals = events(&calls, SIGNAL);
        assert_eq!(signals.len(), 2);
        assert_eq!(
            signals[1],
            (signals[0].0, signals[0].1 + 1),
            "the queue's end, next"
        );

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "nothing more"
        );
        assert!(!done.load(Ordering::SeqCst), "answered as the copy lands");
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!(
            (
                counts.downloads,
                counts.early,
                counts.early_read,
                counts.early_unread
            ),
            (1, 1, 1, 0)
        );
        assert!(
            download(&r, BLOCK).load(Ordering::SeqCst),
            "and at once after"
        );
    }

    /// A read-back surface whose cache copies by its pages' runs is copied out behind its next
    /// writer by them, as one with a view is through it: the host's command buffer behind the
    /// writer copies the cache into the runs, and the download that follows copies nothing more
    #[test]
    fn a_surface_read_back_by_runs_is_copied_out_by_them_behind_its_next_writer() {
        use reims_vgpu_vulkan::core::testkit::impls::blit::BUFFER_TO_GUEST_RAM;
        let r = cached_by_runs();
        let cache = cache_id(&r);
        let queue = r.device.new_command_queue().unwrap();
        decode_into(&r, 7, &queue);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let lock = copied_runs(&r.p.call_log().since(mark), BUFFER_TO_GUEST_RAM, 2);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        assert_eq!(lock.len(), 1, "the lock's download copies by the runs");

        let mark = r.p.call_log().mark();
        decode_into(&r, 7, &queue);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "no copy through a view");
        assert_eq!(
            copied_runs(&calls, BUFFER_TO_GUEST_RAM, 2),
            lock,
            "copied out by the runs behind the writer"
        );
        let from = (calls.iter())
            .find(|c| c.sel == BUFFER_TO_GUEST_RAM)
            .unwrap();
        assert_eq!(from.args[0].as_obj().map(|o| o.0), Some(cache));
        let commits: Vec<usize> = (calls.iter().enumerate())
            .filter(|(_, c)| c.sel == "commit")
            .map(|(i, _)| i)
            .collect();
        let copy = (calls.iter())
            .position(|c| c.sel == BUFFER_TO_GUEST_RAM)
            .unwrap();
        assert_eq!(commits.len(), 2, "the writer, then the copy");
        assert!(commits[0] < copy && copy < commits[1]);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(
            copies(&calls).is_empty() && copied_runs(&calls, BUFFER_TO_GUEST_RAM, 2).is_empty(),
            "nothing more"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.early, counts.early_read, counts.runs_refused),
            (1, 1, 0)
        );
    }

    /// A download of a read-back surface asked while its writer is committed, with the caches'
    /// lock let go, waits for the writer, still among the cache's users, and so for the early
    /// copy made behind it once the commit has returned: the download copies nothing of its own
    /// and is answered as that copy lands ([`Caches::finish`])
    #[test]
    fn a_download_asked_during_a_read_back_writer_s_commit_waits_for_its_early_copy() {
        let r = cached();
        let cache = cache_id(&r);
        let queue = r.device.new_command_queue().unwrap();
        let (answered, copied) = decode_then_lock(&r, 7, &queue);
        assert!(answered);
        assert_eq!(copied.len(), 1, "the lock's download copies");
        let pages = copied[0].1;

        let cb = queue.command_buffer(ON).unwrap().unwrap();
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let caches = &r.dec.surface_caches;
        let (_, uses) = caches.before(&r.device, &cb, &writes, &NO_REACH).unwrap();
        // The download as the decoder asks it ([`download`]), on a thread of its own: the
        // decoder is not shared between threads, the caches are.
        let region = Arc::clone(&r.dec.shared.region);
        let done = Arc::new(AtomicBool::new(false));
        let ask = || {
            let set = Arc::clone(&done);
            let answer = Box::new(move || set.store(true, Ordering::SeqCst));
            caches.download(
                &r.device,
                BLOCK,
                region,
                Box::new(|| {}),
                Arc::default(),
                answer,
                no_raise(),
            );
        };
        let mark = r.p.call_log().mark();
        let (in_commit, committing) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let (go, wait_go) = std::sync::mpsc::channel::<()>();
            let finish = scope.spawn(|| {
                let (cb, queue) = (&cb, &queue);
                caches
                    .finish(&r.device, 7, Some(queue), cb, uses.unwrap(), move || {
                        in_commit.send(()).unwrap();
                        let _ = wait_go.recv();
                        cb.commit(ON)
                    })
                    .map_err(|_| ())
            });
            committing.recv().unwrap();
            let asked = scope.spawn(ask);
            // The writer's commit is held until `go` drops: a download that waited for it never
            // ends here.
            assert!(
                crate::graphics::tests::eventually(|| asked.is_finished()),
                "a download waited for the writer's commit"
            );
            asked.join().unwrap();
            assert!(
                !done.load(Ordering::SeqCst),
                "answered before the writer's commit"
            );
            drop(go);
            assert_eq!(finish.join().unwrap(), Ok(()));
        });
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls), [(cache, pages)], "the early copy alone");
        assert!(!done.load(Ordering::SeqCst), "answered as the copy lands");
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.downloads, counts.early, counts.early_read),
            (1, 1, 1)
        );
    }

    /// Only a write that was the only one since the cache's last copy, read back, starts the
    /// early copies; a write that no download followed ends them, and the lock after it
    /// downloads as before, which starts them again. A writer whose queue the decoder does not
    /// hand over (one that holds no video encoder) takes its copy on the host's read-back queue,
    /// which waits there on the GPU for the writer's end
    #[test]
    fn a_write_no_lock_followed_ends_the_early_copies() {
        let mut r = cached();
        let queue = r.device.new_command_queue().unwrap();
        // Two writes, then the lock: no reading back.
        use_surfaces(&mut r, 2, 0x200, &[(BLOCK, 0, true)]);
        let (_, copied) = decode_then_lock(&r, 7, &queue);
        assert_eq!(copied.len(), 1);
        let mark = r.p.call_log().mark();
        decode_into(&r, 7, &queue);
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "not read back"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        let (_, copied) = decode_then_lock(&r, 7, &queue);
        assert_eq!(copied.len(), 1, "two writes since the last copy");

        // One write, then the lock: the next write is copied out early, a writer that holds no
        // video encoder on the read-back queue, after the writer's end; its lock copies nothing
        // more.
        let (_, copied) = decode_then_lock(&r, 7, &queue);
        assert_eq!(copied.len(), 1);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x201, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls).len(), 1, "copied out on the read-back queue");
        let writer = events(&calls, SIGNAL)[0];
        assert!(
            events(&calls, WAIT).contains(&writer),
            "after the writer's end, on the GPU"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "its lock copies nothing more"
        );
        assert!(done.load(Ordering::SeqCst));
        assert_eq!(r.dec.caches().counts().early_aside, 1);
        let mark = r.p.call_log().mark();
        decode_into(&r, 7, &queue);
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1, "early");
        r.p.world().complete_all(CompleteOn::Caller);
        // No lock reads that write: the next one is not copied out, and its lock downloads.
        let mark = r.p.call_log().mark();
        let (answered, copied) = decode_then_lock(&r, 7, &queue);
        assert!(answered);
        let all = copies(&r.p.call_log().since(mark));
        assert_eq!(
            (all.len(), copied.len()),
            (1, 1),
            "the lock's download alone"
        );
        assert_eq!(r.dec.caches().counts().early_unread, 1);
        let mark = r.p.call_log().mark();
        decode_into(&r, 7, &queue);
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1, "early again");
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(r.dec.caches().counts().early, 3);
    }

    /// An early copy on the host's read-back queue still in flight holds the cache's next writer
    /// on the GPU, one on the first writer's own queue too, at the copy's end value, and a fill
    /// of a newer generation waits for it there as well
    #[test]
    fn a_read_back_queue_s_copy_in_flight_holds_the_next_writer() {
        let mut r = cached();
        use_surfaces(&mut r, 2, 0x200, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let done = download(&r, BLOCK);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x201, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls).len(), 1, "copied out early");
        let copied = events(&calls, SIGNAL)[1];
        assert_eq!(copied.1, 1, "the read-back queue's first copy");

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x202, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        assert!(events(&calls, WAIT).contains(&copied), "the writer waits");
        assert!(
            copies(&calls).is_empty(),
            "read by no lock: no copy behind it"
        );
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x203, &[(BLOCK, 1, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls).len(), 1, "a fill");
        assert!(events(&calls, WAIT).contains(&copied), "the fill waits");
        r.p.world().complete_all(CompleteOn::Caller);
    }

    /// An early copy still in flight is waited for: a release of the cache, which nothing wrote
    /// since, is answered as it lands, copying nothing; a writer of another queue waits for it on
    /// the GPU, at the copy's end value; and the host's own work on the cache (a decode's
    /// picture) waits for it on the CPU
    #[test]
    fn an_early_copy_in_flight_is_waited_for() {
        let mut r = cached();
        let queue = r.device.new_command_queue().unwrap();
        decode_then_lock(&r, 7, &queue);
        let mark = r.p.call_log().mark();
        decode_into(&r, 7, &queue);
        let early = events(&r.p.call_log().since(mark), SIGNAL)[1];
        let mut wait = after(std::time::Duration::from_millis(20));
        assert!(
            !r.dec
                .surface_caches
                .wait_copied_out(BLOCK, u64::MAX, &mut wait),
            "in flight"
        );

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x200, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(events(&calls, WAIT), [early], "after the copy, on the GPU");
        assert!(copies(&calls).is_empty());
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(
            r.dec
                .surface_caches
                .wait_copied_out(BLOCK, u64::MAX, &mut || true),
            "landed"
        );

        // The lock after that write downloads it, the only one since the early copy: read back
        // again, and an early copy in flight at the release.
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        assert_eq!(copies(&r.p.call_log().since(mark)).len(), 1);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
        decode_into(&r, 7, &queue);
        let mark = r.p.call_log().mark();
        let released = release(&r, BLOCK);
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "nothing more"
        );
        assert!(
            !released.load(Ordering::SeqCst),
            "answered as the copy lands"
        );
        assert_eq!(r.dec.caches().len(), 0);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(released.load(Ordering::SeqCst));
    }

    /// `SURFACE_DOWNLOAD` of the block at `block` where it waits for nothing and commits no
    /// copy now ([`GraphicsDecoder::try_surface_download`]): whether it was asked, and whether it
    /// was answered.
    fn try_download(r: &Rig, block: u64) -> (bool, Arc<AtomicBool>) {
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        let asked = r.dec.try_surface_download(
            &r.device,
            block,
            Box::new(move || set.store(true, Ordering::SeqCst)),
            no_raise(),
        );
        (asked, done)
    }

    /// A download that commits no copy as it is asked is carried out where it is offered (the
    /// control thread): one of a cache nothing wrote since its last copy is answered at once,
    /// one whose early copy is in flight as that lands, and one whose writer is still walked in
    /// that writer's finish, which copies. One that would copy now, or that finds the caches'
    /// lock held, is left, unanswered and copying nothing, for the block's lane
    #[test]
    fn a_download_that_copies_nothing_now_is_carried_out_where_it_is_offered() {
        let mut r = cached();
        let cache = cache_id(&r);
        let queue = r.device.new_command_queue().unwrap();
        let (asked, done) = try_download(&r, BLOCK);
        assert!(asked && done.load(Ordering::SeqCst), "nothing written");

        // A lock after a decode reads it back: the next decode is copied out behind it.
        let (_, copied) = decode_then_lock(&r, 7, &queue);
        assert_eq!(copied.len(), 1);
        decode_into(&r, 7, &queue);
        r.p.world().complete_all(CompleteOn::Caller);
        // The early copy behind that decode landed: answered at once, copying nothing.
        let mark = r.p.call_log().mark();
        let (asked, done) = try_download(&r, BLOCK);
        assert!(
            asked && done.load(Ordering::SeqCst),
            "the early copy landed"
        );
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        // One in flight: answered as it lands.
        decode_into(&r, 7, &queue);
        let (asked, done) = try_download(&r, BLOCK);
        assert!(
            asked && !done.load(Ordering::SeqCst),
            "the early copy is in flight"
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));

        // Two writes, the first copied out early and read by no lock, so the second is not: the
        // download would copy now.
        use_surfaces(&mut r, 2, 0x200, &[(BLOCK, 0, true)]);
        use_surfaces(&mut r, 2, 0x201, &[(BLOCK, 0, true)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let mark = r.p.call_log().mark();
        let (asked, done) = try_download(&r, BLOCK);
        assert!(!asked && !done.load(Ordering::SeqCst), "left for the lane");
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        // With the caches' lock held elsewhere, left too: a try never waits for it.
        {
            let held = r.dec.surface_caches.lock();
            let (asked, _) = try_download(&r, BLOCK);
            assert!(!asked, "the lock is held");
            drop(held);
        }
        let done = download(&r, BLOCK);
        assert_eq!(copies(&r.p.call_log().since(mark)), [(cache, copied[0].1)]);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));

        // A writer begun and not finished: asked, and copied in its finish.
        let cb = queue.command_buffer(ON).unwrap().unwrap();
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let caches = &r.dec.surface_caches;
        let (_, uses) = caches.before(&r.device, &cb, &writes, &NO_REACH).unwrap();
        let mark = r.p.call_log().mark();
        let (asked, done) = try_download(&r, BLOCK);
        assert!(asked, "made in the writer's finish");
        assert!(copies(&r.p.call_log().since(mark)).is_empty());
        (caches.finish(&r.device, 7, None, &cb, uses.unwrap(), || cb.commit(ON))).unwrap();
        assert_eq!(
            copies(&r.p.call_log().since(mark)).len(),
            1,
            "in its finish"
        );
        assert!(!done.load(Ordering::SeqCst));
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
    }

    /// The handlers added to the command buffer of the `nth` commit in `calls`, in order.
    fn handlers_of_commit(calls: &[Call], nth: usize) -> Vec<&'static str> {
        let commit = (calls.iter())
            .filter(|c| c.sel == "commit")
            .nth(nth)
            .unwrap();
        (calls.iter())
            .filter(|c| c.obj == commit.obj && c.seq < commit.seq)
            .map(|c| c.sel)
            .filter(|sel| ["addCompletionSeenHandler", "addCompletedHandler:"].contains(sel))
            .collect()
    }

    /// A download's copy is answered, and a fill's waiters told, as the platform sees its
    /// command buffer done, by a completion-seen handler, with no handler thread woken between
    /// on a platform that has one; the completed handler only lets go of the copy's buffers. The
    /// fill is the one made as the cache is made ([`SurfaceCaches::fill_made`]), which the
    /// writer's first use of the generation waits for
    #[test]
    fn a_copy_s_answer_goes_as_the_platform_sees_it_done() {
        let mut r = rig(8);
        let page = r.page;
        let mark = r.p.call_log().mark();
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, true)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            copies(&calls).len(),
            1,
            "the fill at the make, then the writer"
        );
        assert_eq!(handlers_of_commit(&calls, 0), ["addCompletionSeenHandler"]);
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(copies(&calls).len(), 1);
        assert_eq!(
            handlers_of_commit(&calls, 0),
            ["addCompletionSeenHandler", "addCompletedHandler:"]
        );
        assert!(!done.load(Ordering::SeqCst));
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(done.load(Ordering::SeqCst));
    }
}
