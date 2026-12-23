//! The rt platform's device ([`RtDevice`]): one metal2vulkan-runtime device for the process, made
//! of the physical device the library's choice of device picks ([`open`]), with its answers
//! (`super::answers`), its command queues (`super::queue`), its buffers (`super::buffer`), heaps
//! (`super::heap`) and the blocks it knows ([`KnownBlocks`]), its textures (`super::texture`),
//! events and fences, and the reservation of resource indices as rt's index grants. Every other
//! creator is refused while its piece is unbuilt (`super::unbuilt`), as Metal's creator answers
//! where it fails.
//!
//! **One device.** The process makes one rt device, the first time a device is asked for, and
//! every ask answers it (one `VkDevice` per VM, the host process), until the release of the last
//! graphics device lets go of it (`RtPlatform::let_go_of_device`); the next ask makes a new one.
//! A failure to make it is counted once as rt's refusal and again at each later ask, which
//! answers nil.
//!
//! **The choice.** The candidates are the physical devices that meet rt's floor, which rt lists in
//! the loader's order and picks none of (`Instance::physical_devices`, read from code). The pick
//! among them is the library's (`crate::device_choice::chosen_untimed`): the device the host's
//! user's selection variables name, else the one GPU, else the first by kind: discrete GPUs, then
//! integrated, virtual and CPU ones, each kind in the loader's order. It times no GPU, so a weak
//! discrete GPU beside a strong integrated one is picked wrongly: an RX 550 beside a Radeon 780M,
//! which composites a 3840x2400 frame in 24.4 ms to the RX 550's 40.4 ms (**measured**,
//! 2026-11-08, Mesa 26.2.6, by reims-vgpu's `composite_cost`). There the host's user's selection
//! variable is the answer, as the code reads it (`crate::device_choice::SELECTION_VARIABLES`):
//! `MESA_VK_DEVICE_SELECT` (`MESA_VK_DEVICE_SELECT=1002:15bf` names that 780M by its vendor and
//! device IDs), `DRI_PRIME` or `VK_LOADER_DEVICE_SELECT`. The library's rule that a candidate
//! lists the device extensions a display's window takes holds here: the window takes
//! `VK_KHR_swapchain` alone, which rt's floor takes, so it passes over no device that meets the
//! floor. A listed device below the floor is logged at info with every item rt says it lacks;
//! where that is a feature Honeykrisp, Mesa's driver for Apple's GPUs, has behind an option of
//! its own, the line says how to set it (`below_floor_line`).
//!
//! **Its window system.** The instance enables the OS's surface extensions and present fences'
//! where the loader lists them, and the device the extension of present fences where it lists
//! it and its instance extensions are on (`crate::os`'s `rt_instance_extensions` and
//! `rt_present_fences`); `VK_KHR_surface` and `VK_KHR_swapchain` are rt's floor's. A display's
//! window presents through a swapchain on the device (`super::swapchain`), which keeps the
//! instance, and the device's DRM nodes tell its window whether the compositor composites on
//! this GPU ([`RtDevice::composited_here`]).
//!
//! **Its registry ID** folds its `deviceUUID` (`super::answers::registry_id`).
//!
//! **Its over-copies.** Where the device's linear image cannot hold a texture over a buffer in
//! place, rt keeps the texels in an image of its own and copies the bytes between the two,
//! counting each copy and its bytes (rt's `Metrics`). The process's counts line carries them as
//! amounts ([`fold_metrics`], which `crate::answer::write_counts` runs first):
//! [`OVER_COPIES_CODE`] and [`OVER_COPY_BYTES_CODE`]; of those over an imported block,
//! [`OVER_COPIES_IMPORTED_CODE`] and [`OVER_COPY_BYTES_IMPORTED_CODE`]; and by the cause rt gives
//! each copy, `rt-over-copies-<cause>` and `rt-over-copy-bytes-<cause>` ([`over_copy_counts`]).
//! rt counts each copy under one cause, so the causes sum to the over-copies; a copy over an
//! imported block is counted under its import's cause too, so the imported ones are an axis of
//! their own and no cause. rt also counts the over-copies' batches, each run of them, in or
//! back, that one command buffer records together between one pair of barriers
//! (`Metrics::over_copy_batches`), and the counts line carries them as an amount,
//! [`OVER_COPY_BATCHES_CODE`], so a boot's line says how many barrier pairs its over-copies took.
//! Of the over-copies' bytes, rt counts those of a texture whose buffer's bytes are in Shared
//! memory (an imported block's among them) and those in Private memory (an exported block's
//! among them), the rest being over a Managed buffer's device copy
//! (`Metrics::over_copy_bytes_shared`, `Metrics::over_copy_bytes_private`); the counts line
//! carries both as amounts, [`OVER_COPY_BYTES_SHARED_CODE`] and [`OVER_COPY_BYTES_PRIVATE_CODE`],
//! so a boot's line says which storage mode its copied bytes had. Of the over-copies, rt counts
//! those the commits' copy-ins make, one into the image of each live texture over a Managed
//! buffer's range a copy-in copied, whether or not the submission uses the texture
//! (`Metrics::over_copies_captured`), and those draws take where they reach a texture only at
//! slots its rows would serve, as its rows serve a kernel's slot (`Metrics::over_copies_draw_rows`;
//! below, "Its rows"); the counts line carries both as amounts, [`OVER_COPIES_CAPTURED_CODE`] and
//! [`OVER_COPIES_DRAW_ROWS_CODE`], axes of their own beside the causes.
//!
//! **Its textures copied over.** rt counts the images of textures over a buffer it makes in an
//! image of their own, the images the over-copies copy, as each is made
//! (`Metrics::textures_copied_over_made`; a view that shares its parent's image counts none), and
//! as each goes, by the copies made of it in its life, in and back: none or one, 2 to 10, and more
//! than 10 (`Metrics::textures_copied_over_gone_copied_at_most_once`, `_2_to_10` and
//! `_over_10`). The counts line carries them as amounts, [`TEXTURES_COPIED_OVER_MADE_CODE`] and
//! [`TEXTURES_COPIED_OVER_GONE_CODES`], so a boot's line says how many copies its copied textures
//! took each; the three of the gone sum to the made once every such image is gone.
//!
//! **Its over-copies' kinds.** rt keeps the first 256 kinds of texture each device over-copied,
//! in the order it first copied them: the cause, and the texture's pixel format, size, usage and
//! pitch in the buffer (`Counters::over_copy_kinds`); a plane layout's cause names the check that
//! found it (rt's `PlaneLayoutCause`: `PastDmaBuf`, `Refused`, `Moved` or `Misread`), and a
//! texture of one
//! size at two pitches is two kinds. The counts' folds read the kinds a device added since the last
//! ([`fold_metrics`], and [`follow`]'s of the device before the next), and each kind the process
//! had not logged goes to the log at info once ([`note_over_copy_kinds`]), by its fields
//! ([`over_copy_kind_line`]): a kind two devices copied is logged once, at the first fold that
//! read it. A copy of a kind rt did not keep, the 256 being full, is counted as an amount,
//! [`OVER_COPIES_UNKEPT_KIND_CODE`] (rt's `Metrics::over_copies_unkept_kind`): where it is not
//! 0, some kinds were not logged, and each cause's count of them says which causes those copies
//! had ([`unkept_kind_counts`]).
//!
//! **Its command buffers held for room.** rt keeps on its `VkQueue` only what the queue has room
//! for, and holds a command buffer scheduled behind a group it could not join until there is room
//! (rt's `Metrics::held_for_room`). The counts line carries how many as an amount too,
//! [`HELD_FOR_ROOM_CODE`], folded with the over-copies ([`folded_counts`]).
//!
//! **Its cache writes.** rt hands the lowerings, refusals and render contents' records it keeps in
//! its cache directory to a writer off the guest's threads, and drops one rather than wait while
//! those waiting hold 8 MiB (rt's `Metrics::cache_writes_dropped`). The counts line carries the
//! dropped writes, [`CACHE_WRITES_DROPPED_CODE`], and the bytes written to the directory, its
//! pipeline cache blob's among them, [`CACHE_BYTES_WRITTEN_CODE`] (`Metrics::cache_bytes_written`),
//! as amounts: rt counts the writes it kept by their bytes alone.
//!
//! **Its translations.** Beside the cache's bytes the counts line carries, as amounts, the
//! modules rt's translator lowered, [`TRANSLATIONS_CODE`] (`Metrics::translations`: of a compute
//! content, its partial-threadgroups variant, the plain module of a kernel that observes its
//! threadgroup partition, which its state keeps beside the variant, and an emulated-SIMD-group
//! variant; of a render content, each function the cache directory did not hold), and the
//! lowered kernels pipeline states took from the cache directory in their stead,
//! [`TRANSLATIONS_LOADED_CODE`] (`Metrics::translations_loaded`), the render contents' records
//! pipeline states read from the directory, [`RENDER_RECORDS_READ_CODE`]
//! (`Metrics::render_records_read`, each record's stages among the translations loaded), and those
//! that named a lowering the directory no longer held, [`RENDER_RECORDS_STALE_CODE`]
//! (`Metrics::render_records_stale`), and the most bytes of the device's pipeline cache blob,
//! [`PIPELINE_CACHE_MOST_CODE`] (below), so that a boot's reader can tell a boot on a cold
//! directory, which lowers what a warm one loads, and set the bytes it wrote beside its blob's
//! size. Beside the translations it carries the two sides of the pipelines' makes, as amounts: the
//! nanoseconds rt's calls into the translator took, [`TRANSLATION_NS_CODE`]
//! (`Metrics::translation_nanos`), with those its looks for a lowering in the cache directory took
//! on the threads that make the states, [`CACHE_LOOKUP_NS_CODE`] (`Metrics::cache_lookup_nanos`),
//! and the longest look, [`CACHE_LOOKUP_MAX_NS_CODE`], so that a slow disk under the directory
//! shows; and the `VkPipeline`s rt made, [`PIPELINES_CREATED_CODE`]
//! (`Metrics::pipelines_created`), with the nanoseconds the driver's calls that made them took,
//! [`PIPELINE_CREATION_NS_CODE`] (`Metrics::pipeline_creation_nanos`), the longest of those calls,
//! [`PIPELINE_CREATION_MAX_NS_CODE`], and those the driver's creation feedback marked a hit in the
//! pipeline cache, [`PIPELINE_CACHE_HITS_CODE`], or a miss, [`PIPELINE_CACHE_MISSES_CODE`]. Calls
//! on several threads at once each count their own time, so where they overlap the nanoseconds
//! pass the time that went by. The counts line carries only the codes counted above zero, so an
//! absent code reads as 0.
//!
//! **Its pipeline libraries.** On a device whose floor answers `pipeline_libraries`
//! (`VK_KHR_pipeline_library` and `VK_EXT_graphics_pipeline_library` with the
//! `graphicsPipelineLibrary` feature, fast linking and independent interpolation decorations; the
//! capabilities line [`open`] logs), rt makes each render content as graphics pipeline libraries,
//! a front (its vertex input interface and pre-rasterization shaders) and a back (its fragment
//! shader and fragment output interface), and each of the content's `VkPipeline`s is a link of a
//! front and a back with no link-time optimization; on any other device it makes each
//! `VkPipeline` whole. The floor answers no on a driver rt's driver-bug table lists for them
//! (`DriverBug::PipelineLibraries`, in its `driver_bugs` on the capabilities line): AMD's
//! open-source driver, and AMD's proprietary driver (Windows, and AMDGPU-PRO on Linux), on which
//! linked pipelines hung the GPU queue in multi-pass work that reads colour attachments (read
//! from code: metal2vulkan's `driver_bugs.rs` at fe179c8001). The counts line carries, as
//! amounts, the `VkPipeline`s linked so,
//! [`PIPELINES_LINKED_CODE`] (`Metrics::pipelines_linked`, which count among the `VkPipeline`s
//! made), and the libraries made, [`LIBRARIES_MADE_CODE`] (`Metrics::libraries_made`, which do
//! not, though their makes' time counts in the driver's nanoseconds), and the most libraries a
//! device held at a look, [`LIBRARIES_MOST_CODE`] (below, "Its memory at its highest"), so a
//! boot's line says which form its device took: none of the three on a device without them.
//!
//! **Its render makes' parts.** rt counts what each render content's make spent where
//! (`Metrics`' parts of a make): the contents made ([`RENDER_CONTENT_MAKES_CODE`]) and their
//! nanoseconds ([`RENDER_CONTENT_MAKE_NS_CODE`]), everything before a content's first
//! `VkPipeline`; the fronts and backs made ([`FRONT_LIBRARIES_MADE_CODE`],
//! [`BACK_LIBRARIES_MADE_CODE`]) with their nanoseconds ([`FRONT_LIBRARY_NS_CODE`],
//! [`BACK_LIBRARY_NS_CODE`]), and the makes of a linked `VkPipeline` that found its front or its
//! back made ([`FRONT_LIBRARIES_FOUND_CODE`], [`BACK_LIBRARIES_FOUND_CODE`]); the links'
//! nanoseconds ([`PIPELINE_LINK_NS_CODE`]); the render contents' translator calls'
//! nanoseconds ([`RENDER_TRANSLATION_NS_CODE`]), and of them the fragment functions lowered
//! ([`FRAGMENT_LOWERINGS_CODE`]) and their nanoseconds ([`FRAGMENT_LOWERING_NS_CODE`]). The
//! counts line carries them as amounts, and the longest content make, front, back and link since
//! a device was made at their highest ([`highest_metrics`]), so a boot's line says how its render
//! makes' time divided. A make's own parts are the differences of two reads around it
//! ([`render_make_parts`], [`RenderMakeParts::since`]), which the compile line gives
//! (`reims_vgpu::graphics::compile`): exact where no other render make ran meanwhile, as rt
//! counts every thread's makes together. Beside them a make's parts give the time creations
//! through the pipeline cache waited for the reaper's looks at it
//! (`Metrics::pipeline_cache_lock_wait_nanos`), which a front's, a back's or a link's time holds
//! where it waited: so a slow back's line says whether the driver's compile or that wait took it.
//!
//! **Its render stages past the kernels' bound.** rt compiles a kernel whose stage weighs more
//! than the kernels' stage bound only in the compile helper, and a render stage that heavy in the
//! process, up to the render stages' own bound, past which it refuses the state (rt's README,
//! "Kernels past the stage bound"). The counts line carries, as an amount, the render pipelines rt
//! translated with a stage past the kernels' bound, the refused among them,
//! [`RENDER_MAKES_PAST_KERNEL_BOUND_CODE`] (`Metrics::render_makes_past_kernel_bound`), and the
//! heaviest such stage's weight, [`RENDER_WEIGHT_PAST_KERNEL_BOUND_MOST_CODE`]
//! (`Metrics::render_weight_past_kernel_bound_max`). The weight is a maximum since the device was
//! made, not a total, so the counts line carries the highest over the process's devices, as an
//! amount risen to it ([`note_highest_metrics`]), as it does the gauges' below.
//!
//! **Its compute dispatches' first-use waits.** rt makes a compute kernel's `VkPipeline` for each
//! dispatch variant (threadgroup size, threadgroup memory lengths, tiles) at its first use where
//! no make ahead made it, and the dispatch's encoding waits for that make, or for the one another
//! thread is running (rt's `Metrics::first_use_variant_waits`), on every compute state. The
//! counts line carries the waits, [`FIRST_USE_WAITS_CODE`], and their nanoseconds,
//! [`FIRST_USE_WAIT_NS_CODE`], as amounts, and the longest, [`FIRST_USE_WAIT_MAX_NS_CODE`], as an
//! amount risen to it over the process's devices ([`note_highest_metrics`]); reims-vgpu's slow
//! answers count those that met a guest answer of a frame or more, with the compute dispatches'
//! waits for an unfinished main pipeline below (`super::overlap`).
//!
//! **Its states' finishes.** rt's creators answer before the driver's create of a state's main
//! pipeline, which the state's finish then makes on the device's compile thread, after the
//! create's reply and before its store (`finish_pipeline`, `super::pipeline`, "Its main
//! pipeline"), and, for the display's present pipelines, on the thread that made them, before
//! the display keeps them (core's `DisplayPipelineCache`); a dispatch or draw that needs the main
//! pipeline before a finish made it waits for the finish in flight, or makes it itself (rt's
//! `Metrics::first_use_unfinished_waits`, a share of its first-use waits apart from the
//! variants'), so those waits are the guest's states' alone. The counts line carries the main
//! pipelines the finishes made, [`FINISHED_PIPELINES_CODE`], and their nanoseconds,
//! [`FINISHED_PIPELINE_NS_CODE`], as amounts; the waits on an unfinished main pipeline,
//! [`UNFINISHED_WAITS_CODE`], and their nanoseconds, [`UNFINISHED_WAIT_NS_CODE`], as amounts; and
//! the longest, [`UNFINISHED_WAIT_MAX_NS_CODE`], as an amount risen to it over the process's
//! devices ([`note_highest_metrics`]). rt's finishes that failed (`Metrics::failed_finishes`) are
//! not folded: the device counts each as the create's late failure, reims-vgpu's
//! `pipeline-finish-failed`, at the platform's seam, where every platform's finish answers, a
//! raise or death in the platform's refusal scope among them, which rt never sees, and where the
//! failure's guest-visible effect is decided, so the counts line carries each failure once.
//!
//! **Its exported blocks whose address went out.** At a submission that writes through a device
//! address, rt owes the textures over an exported block their copy in only once a public call
//! handed out an address in that block: a buffer's `gpu_address` in it, or a texture buffer's
//! storage element over its bytes (rt's `Metrics::exported_blocks_addressed`, each block counted
//! at the first). The block's own handle states none (`BlockInfo::gpu_address` is `None` for an
//! exported block), so a block's make counts nothing, and a video cache's buffer in a block of its
//! own (`super::export`) counts its block only once its address is read. The counts line carries
//! them as an amount, [`EXPORTED_BLOCKS_ADDRESSED_CODE`], so a boot's line says whether any
//! exported block's address went out, and with it whether such a submission could copy a texture
//! over one in.
//!
//! **Its pipeline cache past its bound.** rt's reaper replaces the device's `VkPipelineCache` with
//! a fresh, empty one at a look that finds it past its bound of 256 MiB, and the pipelines the old
//! one held compile again where made again (rt's `Metrics::pipeline_caches_replaced`); and rt skips
//! a write of the cache's data over the device's blob where the data is past that bound, as at the
//! device's teardown where the cache grew past it after the reaper's last look, so the blob keeps
//! what it held (`Metrics::pipeline_cache_writes_skipped`). The counts line carries both as
//! amounts, [`PIPELINE_CACHES_REPLACED_CODE`] and [`PIPELINE_CACHE_WRITES_SKIPPED_CODE`], so a
//! boot's line says whether its pipelines met a fresh cache, and whether the blob the next boot
//! seeds from missed a write.
//!
//! **Its pipeline cache's looks skipped.** rt's reaper reads the cache's size, which
//! [`PIPELINE_CACHE_MOST_CODE`]'s gauge holds from the seed on, and the data it writes over the
//! blob only while no creation runs: a look where a creation began after creation was quiet is
//! skipped, and the reaper looks again once creation is quiet again (rt's
//! `Metrics::pipeline_cache_looks_skipped`). The counts line carries the looks skipped as an
//! amount, [`PIPELINE_CACHE_LOOKS_SKIPPED_CODE`], so that a boot's line whose cache size stays at
//! its seed's says whether the reaper's looks met creations. rt counts neither the looks it made
//! nor the blob's writes in a metric of its own; the blob's bytes are among
//! [`CACHE_BYTES_WRITTEN_CODE`]'s.
//!
//! **Its creations before the seed.** rt's reaper reads the device's blob into its
//! `VkPipelineCache` off the guest's threads, and a `VkPipeline` made before that is done goes
//! through the empty cache: it compiles without the blob's data and is not in this run's blob,
//! so a later run compiles it again (rt's `Metrics::creations_before_seed`). The counts line
//! carries them as an amount, [`CREATIONS_BEFORE_SEED_CODE`], so a boot's line says whether
//! pipelines were made before the blob was in.
//!
//! **Its emulated SIMD groups and its dropped makes.** rt counts the dispatches, direct and
//! indirect, that ran a kernel's emulated-SIMD-group module, a threadgroup not whole groups of the
//! width the kernel's own module runs, as 80 threads, or 32 on a device of 64-lane subgroups
//! (`Metrics::emulated_simdgroup_dispatches`); and the compiled contents, compute or render, a
//! state's make dropped because an equal one landed in the device's map of contents first, the
//! state taking the map's (`Metrics::kernel_makes_dropped`). The counts line carries both as
//! amounts, [`EMULATED_SIMDGROUP_DISPATCHES_CODE`] and [`KERNEL_MAKES_DROPPED_CODE`], so a boot's
//! line says how often its kernels took the emulated SIMD-group form, and whether two makes of one
//! content compiled it at once.
//!
//! **Its resolve copies.** A pass that resolves into a texture in place over a buffer whose linear
//! image takes no attachment usage resolves into the texture's resolve image, a one-sample image rt
//! makes at the first such pass and frees with the texture, and as the pass ends rt copies the
//! pass's render area from it into the buffer's bytes at the texture's pitch, a copy Metal does
//! not make (`Metrics::resolve_copies`, one a pass, and their bytes, `resolve_copy_bytes`, which
//! count in `bytes_copied` too). The counts line carries both as amounts, [`RESOLVE_COPIES_CODE`]
//! and [`RESOLVE_COPY_BYTES_CODE`], so a boot's line says whether its resolves into textures over
//! buffers went in place or through a resolve image, and the images go to it at their highest
//! (below). rt also counts every resolve of a pass's multisample attachment, one per attachment a
//! pass resolves as its encoder ends (`Metrics::resolves`), an amount on the counts line,
//! [`RESOLVES_CODE`]: on a device that resolves in place, where the copies and the images stay 0,
//! it is what shows that a boot's resolves ran.
//!
//! **Its plane stand-ins.** A pass that mixes a surface plane whose `LINEAR` tiling renders only
//! through `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` with another attachment renders or
//! resolves into a stand-in in the plane's place, an optimal image rt makes at the first such pass,
//! at most one for each format of the plane, and frees with the plane. As the pass begins rt copies
//! its render area from the plane into the stand-in for each such attachment that loads, and as it
//! ends back into the plane for each that stores and each resolve into a plane: copies Metal does
//! not make (`Metrics::plane_copies_in`, `plane_copies_out`, and their bytes,
//! `plane_copy_in_bytes`, `plane_copy_out_bytes`, which count in `bytes_copied` too). The counts
//! line carries all four as amounts, [`PLANE_COPIES_IN_CODE`], [`PLANE_COPY_IN_BYTES_CODE`],
//! [`PLANE_COPIES_OUT_CODE`] and [`PLANE_COPY_OUT_BYTES_CODE`], so a boot's line says whether such
//! passes ran through stand-ins, and the stand-ins go to it at their highest (below). On a device
//! whose `LINEAR` tiling renders the plane's format rt makes none, and all six stay 0.
//!
//! **Its YCbCr images of floats.** A pass into an `RGB8_444_2P` texture held as its two planes
//! (rt's `Buffer::new_ycbcr_texture`, made with `RenderTarget` usage or Metal's unknown usage)
//! renders into an image of floats in the texture's place, an `RGBA16Float` image of rt's, 8
//! bytes a texel, which rt makes at the first such pass and frees with the texture: it holds the
//! pass's values as `half`s, as Metal's tile does, each the device's rounding of the `float`
//! written there. As the pass begins rt draws the planes into the image for each such attachment
//! whose load action is `Load`, and as it ends draws the image back into the planes for each that
//! stores, where the pass began its rendering, each channel's `half` converted to its 8-bit code
//! by the device (rt's `PrecisionNote::DeviceColorConversion`, which the pass carries): draws and
//! an image Metal does not make, which renders into the planes (`Metrics::ycbcr_load_draws`,
//! `ycbcr_store_draws`). The counts line carries both as
//! amounts, [`YCBCR_LOAD_DRAWS_CODE`] and [`YCBCR_STORE_DRAWS_CODE`], so a boot's line says
//! whether its passes rendered such a texture, and the images go to it at their highest (below).
//! Where no pass renders such a texture rt makes none, and all four stay 0.
//!
//! **Its partial-threadgroups variant's grids.** A kernel that observes its threadgroup
//! partition runs its whole grids (`dispatchThreads` of whole threadgroups,
//! `dispatchThreadgroups`) and its indirect dispatches on its plain module at their own
//! threadgroup size, and its ragged grids on its partial-threadgroups variant, so rt's state
//! lowers both modules for it, where Metal compiles one function. rt counts the dispatches of
//! whole threadgroups, direct and indirect, that ran the variant
//! (`Metrics::partial_variant_whole_grids`), which none does, and the counts line carries them as
//! an amount, [`PARTIAL_VARIANT_WHOLE_GRIDS_CODE`], so a boot's line shows that its whole grids
//! ran the plain module. A ragged grid, `dispatchThreads` of a grid that is not a whole number of
//! threadgroups, runs only on the variant, its regions flagged so that each threadgroup runs only
//! the grid's threads; one the variant cannot take is rt's refusal (`Gap::PartialThreadgroups`),
//! as is one whose threadgroup memory, the variant's predicated walk's 4-byte vote word included,
//! passes the device's `maxComputeSharedMemorySize`, decided per dispatch from the encoder's
//! lengths. rt counts the ragged grids that ran the variant apart
//! (`Metrics::partial_variant_ragged_grids`; a refused one counts in neither), and the counts line
//! carries them as an amount too, [`PARTIAL_VARIANT_RAGGED_GRIDS_CODE`], so a boot's line says how
//! many of its ragged grids ran.
//!
//! **Its views written through an extended usage.** A texture made for shader writes whose own
//! format the device does not store, or that rt holds through a view of another format (an 8-bit
//! sRGB format, `A8Unorm`, an RGBX format: rt's storage aliases), is made, where the device's
//! image format query takes it, with `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` and the storage usage
//! for its views of its format's storage alias (the sRGB format's unorm sibling), so a function
//! writes the texture at a slot through such a view, in a variant of the function rt makes at the
//! first dispatch or draw that binds such a texture there, as Metal does. Where the query does
//! not take it, a dispatch that writes the texture at a slot is rt's refusal
//! (`Gap::StorageElement`). No resource ID reaches the alias's views: after an encoder's declared
//! write of such a texture, a draw or dispatch that may write a texture beyond its slots is rt's
//! refusal too (`Gap::StorageElement` of case `SlotAlias`). rt counts the dispatches whose kernel writes, at one of its texture slots, a view through the
//! storage usage its texture's image took for that view's format alone
//! (`Metrics::extended_view_dispatches`; a refused dispatch, a read-only slot, a write through the
//! texture's own storage element and a draw count none), and the counts line carries them as an
//! amount, [`EXTENDED_VIEW_DISPATCHES_CODE`], so a boot's line says whether its kernels wrote
//! textures through such views.
//!
//! **Its storage textures' levels.** A function that writes or reads a `write` or `read_write`
//! texture at a level other than the constant 0, or asks it its level count, reads what it needs
//! of the texture's levels from words rt pushes at each dispatch or draw: the texture's level
//! count, and for a write or read the first element of the texture's run of level elements, the
//! single-level storage views of its levels, at most 15, that set 1's storage-texture array holds
//! past its textures. A texture of more than one level takes its run at its first such bind and
//! holds it until it is released and its work retired; a dispatch or draw that finds every one of the
//! 4,096 runs held is rt's refusal (`Limit::LevelElements`), which records nothing. rt counts the
//! dispatches and draws whose push carried those words (`Metrics::level_field_commands`; a refused
//! one counts none), and the counts line carries them as an amount, [`LEVEL_FIELD_COMMANDS_CODE`],
//! so a boot's line says whether its functions took that path. The runs held reach the counts line
//! at their highest (`level_elements`, below).
//!
//! **Its heap textures' moves.** A texture placed in a heap whose bytes another resource of that
//! heap may have written since the texture's own last write (Vulkan's memory aliasing) has its
//! image moved out of `VK_IMAGE_LAYOUT_UNDEFINED`, whole, before the next command that writes it:
//! a dispatch's slot or declared write, a pass's attachment, a draw's write, a blit's destination
//! or a host write's copy (a `replace_region` into it, moved in that write's own upload, ahead of
//! the copy). A heap buffer's use that may write it marks every heap texture over its bytes so,
//! and a read before the texture's next write takes no move. rt counts those moves
//! (`Metrics::heap_moves`), and the counts line carries them as an amount, [`HEAP_MOVES_CODE`], so
//! a boot's line says whether its heap textures took them.
//!
//! **Its images' moves out of home.** Each image rt makes has a home layout: the general layout on
//! a device whose floor answers `unified_layouts` (`VK_KHR_unified_image_layouts`), where a pass,
//! blit, copy or staging write uses the image at home, and else its use's own layout, where a use
//! in another layout moves the image there and back. rt counts those image barriers
//! (`Metrics::home_moves`: out of home, back home, or between two layouts of such a use; never a
//! move from the undefined or preinitialized layout, nor one to or from the attachment feedback
//! layout or the present layout), and the counts line carries them as an amount,
//! [`HOME_MOVES_CODE`], so a boot's line says how many moves its device's form took: none on a
//! device with unified layouts. Metal has no layouts. The device's form is on the capabilities
//! line [`open`] logs (`unified_layouts`).
//!
//! **Its draws' reads of their own attachments.** A draw that reads an attachment of its own pass,
//! a fragment function's colour read or a texture argument over the attachment, reads it in place
//! through the attachment feedback loop, with the image in the feedback layout
//! (`Metrics::attachment_loop_reads`, a count, no bytes); in a pass of one layer and one sample, a
//! read at its fragments' own pixels alone after an earlier draw that Metal orders before it waits
//! on a by-region barrier inside the rendering (`Metrics::in_pass_barriers`). rt takes the loop
//! where the device has `VK_EXT_attachment_feedback_loop_layout`,
//! `VK_EXT_attachment_feedback_loop_dynamic_state` and `VK_KHR_dynamic_rendering_local_read` with
//! their features (the capabilities line's `feedback_loop`). On a device without the loop, a colour
//! read (`[[color(n)]]`) or a texture argument read only at the fragment's own pixel, of a colour
//! the pass renders as its own input attachment, reads in place through that input attachment,
//! with nothing copied (`Metrics::attachment_in_place_reads`, a count, no bytes). Such a read
//! after an earlier draw of the pass that Metal orders before it waits on a by-region barrier
//! inside the pass's subpass, which Metal does not record (`Metrics::in_pass_barriers`, which
//! count in rt's barriers too), but where the device has
//! `VK_EXT_rasterization_order_attachment_access`: its pipelines order the read after those draws,
//! and only the pass's first read of a colour it cleared waits on a barrier. Every other such read
//! without the loop, and on every device one of a surface plane or of a texture in place over a
//! buffer whose linear image took no feedback usage, reads the image's shadow instead, which rt
//! copies from the image first, copies Metal does not make
//! (`Metrics::attachment_read_copies`, and their bytes, `attachment_read_copy_bytes`, which count
//! in `bytes_copied` too). The counts line carries the loop's reads, the in-place reads, their
//! in-pass barriers and the copies as amounts, [`ATTACHMENT_LOOP_READS_CODE`],
//! [`ATTACHMENT_IN_PLACE_READS_CODE`], [`IN_PASS_BARRIERS_CODE`], [`ATTACHMENT_READ_COPIES_CODE`]
//! and [`ATTACHMENT_READ_COPY_BYTES_CODE`], so a host's line says which route its draws took, with
//! or without the loop, and the copies' bytes split two ways: by read, at the fragment's own pixel
//! or of the whole texture ([`ATTACHMENT_READ_COPY_OWN_PIXEL_CODE`],
//! [`ATTACHMENT_READ_COPY_WHOLE_TEXTURE_CODE`]), and by moment, the pass's first copy into a
//! shadow, a copy of what a memory barrier left out of date in what it holds (where the draws
//! before the barrier rendered, or all a draw reads where the barrier left it holding nothing), or
//! one of what it did not hold yet
//! ([`ATTACHMENT_READ_COPY_FIRST_IN_PASS_CODE`],
//! [`ATTACHMENT_READ_COPY_AFTER_BARRIER_CODE`], [`ATTACHMENT_READ_COPY_BEYOND_HELD_CODE`]); each
//! split sums to the bytes.
//!
//! **Its draws of stencil output by bits.** On a device without `VK_EXT_shader_stencil_export`, a
//! draw through a pipeline state whose fragment function writes `[[stencil]]` is drawn once, then
//! once for each stencil bit its depth-stencil state can replace, and once more for the depth
//! where the state writes it under a compare other than `Always` and `Never`: draws Metal does not
//! make, which store Metal's values but where fragments of one draw meet at a sample (rt's static
//! note `PrecisionNote::StencilOutputOverlap`). Where those draws would not give Metal's answer,
//! rt refuses the draw (`Gap::Draw` of `StencilOutput`). rt counts the draws beyond each draw's
//! own (`Metrics::stencil_bit_draws`, 0 on a device with the extension), and the counts line
//! carries them as an amount, [`STENCIL_BIT_DRAWS_CODE`], so a host's line says whether its draws
//! took that route.
//!
//! **Its executions of indirect command buffers.** rt counts each execution of an indirect command
//! buffer's commands that a render encoder recorded, each `executeCommandsInBuffer:withRange:` and
//! `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:` that rt answered `Ok`, an empty
//! range's included (`Metrics::indirect_executions`), and the commands their ranges named: a range
//! the CPU gives by its length, and a range a buffer holds, which only the GPU reads, by the
//! indirect command buffer's size, the most it runs (`Metrics::indirect_execution_commands`). Metal
//! counts neither. The counts line carries both as amounts, [`INDIRECT_EXECUTIONS_CODE`] and
//! [`INDIRECT_EXECUTION_COMMANDS_CODE`], so a host's line says how many executions its draws took
//! and how many commands they reached; no count of the library's own is kept.
//!
//! **Its tests of texture buffers for a declared heap alone.** Where the device holds some
//! format's texture buffer as words, a function that reaches one through an argument buffer has a
//! twin that tests each one it reads, which costs GPU time, and a draw or dispatch runs the twin
//! where such a texture buffer lives. Where none does and its encoder declared a heap (`useHeap:`),
//! in which one may be made before it runs, rt records it with both pipelines, and its submission
//! leaves the one that is needed; one whose counts lie in a buffer runs the twin. rt counts all of
//! those (`Metrics::heap_word_runs`), [`HEAP_WORD_RUNS_CODE`], and those of them that ran the twin
//! (`Metrics::tested_word_runs`), [`TESTED_WORD_RUNS_CODE`], so a host's line says whether a guest
//! pays the test for a heap alone.
//!
//! **Its Direct3D 11 planes' hand-overs.** On Windows, each submission whose command buffers keep
//! a plane of a Direct3D 11 surface (`super::d3d11_surface`), or whose uploads copy into or out of
//! one, acquires those planes from `VK_QUEUE_FAMILY_EXTERNAL` in a command buffer of rt's own
//! ahead of everything, after a global barrier from and to every stage, and releases them to that
//! family in another after everything, so Direct3D 11 owns the planes' memory between rt's
//! submissions. rt counts those `vkQueueSubmit2` calls (`Metrics::d3d11_plane_submissions`): a
//! group sent as one submission once, and a group that goes member by member once for each of its
//! calls that uses a plane, each handing over its own planes, which rt also counts apart
//! (`Metrics::d3d11_plane_parts`). The counts line carries both as amounts,
//! [`D3D11_PLANE_SUBMISSIONS_CODE`] and [`D3D11_PLANE_PARTS_CODE`], so a boot's line says how many
//! of its submissions handed planes over, and how many of them were parts of a group sent member
//! by member. Off Windows no Direct3D 11 surface is made, and both amounts stay 0.
//!
//! **Its exported surfaces' release waits.** On Linux, rt's `Surface::wait_for_release` gives an
//! exported surface the other API's release point, a sync file; the first submission part that
//! hands the surface's memory over waits for it on the GPU (`Metrics::surface_release_waits`, one
//! for each such surface a part takes), and a point given while another is pending on the same
//! surface is merged with it into one (`Metrics::surface_release_merges`). The counts line carries
//! both as amounts, [`SURFACE_RELEASE_WAITS_CODE`] and [`SURFACE_RELEASE_MERGES_CODE`]. The library
//! gives no release point, so both stay 0.
//!
//! **Its compute dispatches.** rt counts no dispatch, so the rt platform's compute encoders count
//! those they encode, by form, one relaxed add each (`super::compute`): the direct ones
//! (`dispatchThreads`, `dispatchThreadgroups`) and the indirect ones
//! (`dispatchThreadgroupsWithIndirectBuffer`). [`fold_metrics`] folds them onto the counts line as
//! amounts, `rt-dispatches-direct` and `rt-dispatches-indirect`
//! (`super::compute::DISPATCHES_DIRECT_CODE`, `super::compute::DISPATCHES_INDIRECT_CODE`), so a
//! boot's line says what share of its dispatches, direct and indirect, ran whole threadgroups on
//! a partial-threadgroups variant.
//!
//! **Its Shared memory's flushes and invalidates.** rt's Shared storage takes a host-visible,
//! host-cached memory type, a host-coherent one first (rt's README, "Shared memory's coherence"),
//! and the device reads once, as it is made, whether that type is host-coherent. Only where it is
//! not (Mesa's Intel driver over the i915 kernel driver lists such a type on a GPU with no cache
//! it shares with the CPU) does rt flush the Shared memory a submission's command buffers reach
//! before it submits them, and flush then invalidate what a command buffer may write before the
//! host can see its progress. Those calls reach only what the command buffer keeps: the buffers its
//! commands bind, copy or render with, the resources `useResources:` names and the heaps
//! `useHeaps:` names, which the compute and render encoders pass to rt (`super::compute`,
//! `super::render`); a range a command reaches only through an address is neither flushed nor
//! invalidated. rt counts those calls and the bytes they name, each range widened to whole
//! multiples of the device's `nonCoherentAtomSize` (`Metrics::shared_flushes`,
//! `shared_flushed_bytes`, `shared_invalidates`, `shared_invalidated_bytes`), and the calls of
//! either kind that did not return success (`Metrics::shared_coherence_failures`). The counts line
//! carries all five as amounts, [`SHARED_FLUSHES_CODE`], [`SHARED_FLUSHED_BYTES_CODE`],
//! [`SHARED_INVALIDATES_CODE`], [`SHARED_INVALIDATED_BYTES_CODE`] and
//! [`SHARED_COHERENCE_FAILURES_CODE`], so a boot's line on such a device says how much Shared
//! memory its submissions reached and whether a call failed. On a device whose Shared type is
//! host-coherent, as it is on every GPU this project's tests and boots run on, rt keeps no ranges
//! and makes neither call, and all five stay 0: only metal2vulkan's test-only view
//! (`--cfg m2v_shared_view`), which this build never sets, makes the calls on such a device.
//!
//! **Its restoring makes' waits.** A make of a texture in place over host memory's import that
//! copies the bytes under the texture out and back (`super::buffer`'s `RestoreFence`, a restoring
//! make) waits twice: a fenced make for the GPU work already submitted, before the fence's
//! `before`, then, inside the span, for the batch that carries its restore, which holds the GPU
//! work submitted ahead of it on the one queue, and, where an upload of that batch uses memory
//! another API shares, the first part of a group submitted with it. rt counts each such make once
//! its wait returned (`Metrics::restoring_makes`), its first wait's nanoseconds
//! (`restoring_make_drain_nanos`), its wait for the restore's nanoseconds
//! (`restoring_make_wait_nanos`) and the submissions not yet seen complete as that wait began
//! (`restoring_make_wait_submissions`), and, of the makes whose restore went ahead of a group's
//! command buffers in uploads that use memory another API shares, the makes
//! (`restoring_makes_shared`) and their waits' nanoseconds (`restoring_make_shared_wait_nanos`).
//! The counts line carries all six as amounts, [`RESTORING_MAKES_CODE`],
//! [`RESTORING_MAKE_DRAIN_NS_CODE`], [`RESTORING_MAKE_WAIT_NS_CODE`],
//! [`RESTORING_MAKE_WAIT_SUBMISSIONS_CODE`], [`RESTORING_MAKES_SHARED_CODE`] and
//! [`RESTORING_MAKE_SHARED_WAIT_NS_CODE`], so a boot's line says what a restore span waited for.
//!
//! **Its allocations' retries.** Where the first call of an allocation of rt's pool, or of a
//! texture's allocation of its own, answers out of device memory (a Shared one's out of host
//! memory too) or reaches the device's count of allocations, rt frees the pool's idle allocations
//! whose work completed, on the allocation's own thread, waits for the pool's frees another
//! thread has in flight, and, where any free of the pool's ended after the first call began,
//! calls once more in the same memory type (`Metrics::allocation_retries`); of those, it counts
//! the ones whose second call made the allocation (`Metrics::allocation_retries_made`). The
//! counts line carries both as amounts, [`ALLOCATION_RETRIES_CODE`] and
//! [`ALLOCATION_RETRIES_MADE_CODE`], so a boot's line says how often an allocation ran short of
//! memory while freed memory could make room, and how often its second call made it.
//!
//! **Its idle frees and the Private memory made again.** rt frees an allocation of its pool once
//! it has been idle, holding no block anyone holds, for 250 ms and for 1,024 of the device's
//! events (its takes of blocks, its copies' spans of the staging regions and its command buffers
//! committed), or once the device has been quiet, nothing in flight and no event for a second,
//! on its block-maker thread; a spilled allocation that emptied at once; whatever its age, in an
//! allocation's own pass after its first call ran short of memory (above); and, whatever its age,
//! the oldest of a class's idle long allocations (made for a take longer than 16 MiB) while they
//! hold more than 256 MiB, once the work committed before it went idle retired. It counts those
//! frees, Shared and Private together, by how long each allocation had been idle as its free
//! began (`Metrics::idle_frees_by_age`: under 250 ms, 250 to 275 ms, 275 to 350 ms, 350 to
//! 500 ms, 500 ms to 1 s, and 1 s or more), and by why (`Metrics::idle_frees_by_cause`: passed
//! over, the device quiet, short of memory, spilled, and over the long allocations' bound), and
//! the Private allocations made within a second after an idle Private one of the same length was
//! freed (`Metrics::private_remade_after_frees`): memory given back and taken again. The counts line
//! carries the six age buckets, the five causes and the Private allocations made again as
//! amounts, [`IDLE_FREES_BY_AGE_CODES`], [`IDLE_FREES_BY_CAUSE_CODES`] and
//! [`PRIVATE_REMADE_AFTER_FREES_CODE`], so a run's frees and remakes are its last counts line's
//! less the last before it began; the gauges' log carries the device's own at each look
//! (`super::gauge_log`, its idle frees' line).
//!
//! **Its submit thread's barriers and its Managed overs' releases.** Of its upload barriers, rt
//! counts apart those its submit thread records as it sends a submission
//! (`Metrics::submit_barriers`): which submission takes an upload follows the grouping of command
//! buffers into submissions, which follows completions, so two runs of one program may count
//! them differently. It counts the releases of a texture over a Managed buffer's device copy, in
//! an image of its own, that owed the copy back of texels a command wrote
//! (`Metrics::managed_over_releases`), and the copies back the upload leading the next
//! submission took for them, one for each such texture whose buffer still lived
//! (`Metrics::managed_over_release_copies`), which rt counts among its over-copies too. The
//! counts line carries the three as amounts, [`SUBMIT_BARRIERS_CODE`],
//! [`MANAGED_OVER_RELEASES_CODE`] and [`MANAGED_OVER_RELEASE_COPIES_CODE`], so a boot's line says
//! how many barriers the grouping placed and how many released textures owed a copy back.
//!
//! **Its Private memory at its peak.** rt keeps no peak of its gauges, so the library keeps one of
//! its own ([`note_private_peak`]): where a read of rt's gauges sees the pool's Private
//! allocations (`Gauges::private_allocation_bytes`) above the most a read saw before, over the
//! process's devices, it keeps that read's parts of them, which by rt's docs are the whole of
//! them: the texture blocks held whole (`texture_block_held_bytes`), the allocations holding a
//! block the consumer took (`private_take_held_bytes`) and the idle ones (`private_idle_bytes`);
//! and beside them the textures' places in those texture blocks (`texture_block_bytes`), the
//! textures' allocations of their own, outside the pool (`texture_own_bytes`), and the command
//! buffers not yet retired (`command_buffers`). The reads: each look at the gauges
//! ([`note_gauges`]: the gauges' thread's every 5 s, the counts' folds, a device's let-go), each
//! take of a Private block (`super::buffer::take`) and each texture's make (`super::texture`). Each
//! gauge is a load of its own, not one snapshot of rt's, so a change in flight between two loads
//! can leave the parts off their sum by its bytes. The gauges' log carries the peak
//! (`super::gauge_log`, its Private peak's line).
//!
//! **Its releases and its command buffers held unsubmitted.** rt keeps the longest a command
//! buffer stayed committed and not yet scheduled, from its commit to its scheduling, or, for one
//! still waiting, to the submit thread's last look (`Metrics::longest_unsubmitted_nanos`), a
//! maximum since the device was made, which the counts line carries at its longest over the
//! process's devices, [`UNSUBMITTED_NS_MOST_CODE`], as an amount risen to it
//! ([`note_highest_metrics`]). Four of rt's gauges go with it to the counts line at their highest
//! (below): the command buffers committed and not yet scheduled
//! ([`UNSUBMITTED_COMMAND_BUFFERS_MOST_CODE`]), the releases waiting behind such a command buffer
//! that may reach past what it keeps ([`RELEASES_BEHIND_UNSUBMITTED_MOST_CODE`]), the bytes of
//! memory rt handed its block-maker thread to free and not yet freed
//! ([`UNFREED_BYTES_MOST_CODE`]), and the released textures over a Managed buffer's device copy,
//! each in an image of its own, whose images their buffers keep for the copy back the next
//! submission makes ([`MANAGED_OVERS_RELEASED_MOST_CODE`]). So a boot's line says how long a
//! command buffer waited unsubmitted and how many releases waited behind one, how far the frees
//! fell behind, and how many released textures' images a Managed buffer kept at once.
//!
//! **Its command buffers' waits to their scheduling.** rt counts its command buffers by the span
//! from their commit to their scheduling (`Metrics::commit_to_scheduled`, with the spans' sum,
//! `commit_to_scheduled_nanos`), and the segments its submit thread held for an event's value
//! that neither the host had set nor a submitted signal promised, by the span of each hold
//! (`Metrics::event_holds`), each in its stage buckets: bucket 0 under 2 us, bucket `i` from 2^i
//! us to under 2^(i+1) us, the last from 2^22 us (about 4.19 s). The counts line carries, of
//! each, the buckets under 2^15 us (32.768 ms) together and each bucket from there on, as
//! amounts, [`COMMIT_TO_SCHEDULED_CODES`] and [`EVENT_HOLDS_CODES`] ([`long_waits`]), and the
//! spans' sum as one, [`COMMIT_TO_SCHEDULED_NS_CODE`]; so a boot's line says how many command
//! buffers waited 32.8 ms or more for their scheduling, and how many holds for an event lasted as
//! long, beside the longest wait ([`UNSUBMITTED_NS_MOST_CODE`]). Each ten seconds' summary says
//! the same of its ten seconds (`super::summary`).
//!
//! **Its submissions during frees.** rt counts its `vkQueueSubmit2` calls that met one of its
//! block-maker thread's `vkFreeMemory` calls, or one of an allocation's own pass of idle memory on
//! another thread, inside the driver (`Metrics::submissions_during_frees`), and the nanoseconds
//! those calls took, from each call to its return (`Metrics::submit_call_nanos_during_frees`): the
//! time a driver may have held them behind the frees, with their own time in the driver. The
//! counts line carries both as amounts, [`SUBMISSIONS_DURING_FREES_CODE`] and
//! [`SUBMIT_CALL_NS_DURING_FREES_CODE`], and each ten seconds' summary says them of its ten seconds
//! (`super::summary`), so a run's frees' share of its submits' time is on its lines.
//!
//! **Its tiled fills.** rt counts its copies of a tiled texture's buffer into the texture's image
//! of its own (`Metrics::tiled_fills`) and their bytes (`Metrics::tiled_fill_bytes`): one at the
//! texture's first use in the command stream, and one after each `did_modify_data` or
//! `replace_region` that follows it. rt's docs say Metal's tiled texture takes the same copies, so
//! they are not over-copies, and the bytes count in rt's bytes copied too. The counts line carries
//! both as amounts, [`TILED_FILLS_CODE`] and [`TILED_FILL_BYTES_CODE`].
//!
//! **Its held imports.** rt frees an import of host memory, and runs its release, only once a
//! submission begun after the import was made has completed. An import whose work completed waits
//! for nothing more; one given back before that is held, and where no submission followed its
//! making rt makes a small one of its own, which the imports given back by then share. The counts
//! line carries both as amounts, the imports held ([`IMPORTS_HELD_CODE`],
//! `Metrics::imports_held`) and rt's own submissions ([`IMPORT_SETTLES_CODE`],
//! `Metrics::import_settles`), and at their highest the most held at once
//! ([`IMPORTS_HELD_MOST_CODE`]) and the most bytes they held at once
//! ([`IMPORTS_HELD_BYTES_MOST_CODE`]), so a boot's line says how often a caller let go of an import
//! unused, and what of the guest's memory waited for it.
//!
//! **Its rows.** A kernel's slot reads, writes and sizes a texture over a buffer that rt keeps in
//! an image of its own for its pitch as rows of its buffer's bytes, with no copy, where the
//! memory takes it; draws and samples keep the copy. rt lowers a compute state's content for such
//! textures at the first dispatch that binds one (`Metrics::rows_contents`), each a translation
//! and its pipelines' compiles at encode, and counts their nanoseconds (`rows_content_nanos`),
//! the longest (`rows_content_max_nanos`), those no dispatch runs, whose module reads the rows of
//! textures a function reaches through a handle (`rows_contents_unrun`), and the dispatches that
//! reached a texture as rows (`rows_dispatches`); it holds a texel-buffer view of each texture
//! that may be reached so (`Gauges::rows_views`). The counts line carries the four counts as
//! amounts, [`ROWS_CONTENTS_CODE`], [`ROWS_CONTENT_NS_CODE`], [`ROWS_CONTENTS_UNRUN_CODE`] and
//! [`ROWS_DISPATCHES_CODE`], and the longest and the views at their highest,
//! [`ROWS_CONTENT_NS_MOST_CODE`] and [`ROWS_VIEWS_MOST_CODE`].
//!
//! **Its memory at its highest.** Four of rt's gauges split the device memory a device holds past
//! its places and blocks: the preprocess regions executions of indirect command buffers hold
//! (`Gauges::preprocess_used_bytes`) and those kept idle for the next (`preprocess_idle_bytes`),
//! the texture blocks held whole (`texture_block_held_bytes`), and the Private blocks taken and not
//! given back (`private_take_bytes`). A fifth is the size of the data in the device's
//! `VkPipelineCache` (`pipeline_cache_bytes`), which rt measures at its seed and when its reaper
//! last looked, once creation was quiet, and which falls when the reaper replaces a cache past 256
//! MiB with a fresh one. Two more are the resolve images a device holds (`resolve_images`) and the
//! bytes of their memory (`resolve_image_bytes`), and two the plane stand-ins it holds
//! (`plane_stand_ins`, above) and the bytes of theirs (`plane_stand_in_bytes`), and two the
//! `RGB8_444_2P` textures' images of floats (`ycbcr_float_images`, above) and their bytes
//! (`ycbcr_float_image_bytes`). Two are the compiled kernels alive (`kernels`), each the
//! translation of one compute pipeline content with its shader modules and their `VkPipeline`s,
//! which lives while a state or the device's map of compiled contents holds it, and that map's
//! entries, compute and render together, at most 1,024 (`kernel_entries`). Three more are those
//! kernels' `VkPipeline`s, each of one workgroup size, threadgroup memory lengths, imageblock size
//! and tiles, of which a module keeps the 8 it made first and the 56 dispatched last past them,
//! beside those that work not yet retired held at its last make (`kernel_variants`), the variants
//! of sampler states bound with LOD clamps of their own, at most 4,000 (`lod_clamp_variants`), and
//! the runs of level elements textures hold, at most 4,096 (`level_elements`, above). Four more are
//! the releases' and the unsubmitted command buffers' (above): `managed_overs_released`,
//! `unfreed_bytes`, `unsubmitted_command_buffers` and `releases_behind_unsubmitted`. The last two
//! are a device's without the attachment feedback loop, where every pass renders through a render
//! pass object, and stay 0 on a device with it: the render pass objects it keeps (`render_passes`)
//! and the framebuffers of its passes in flight (`framebuffers`). One more is the bytes rt holds in
//! host memory against the guest's limit (`host_bytes`: the pool's Shared allocations and the
//! Private memory that spilled out of the Private memory type, [`HOST_BYTES_MOST_CODE`]). Two are
//! the textures rt holds (`textures`, [`TEXTURES_MOST_CODE`]) and those over a buffer it
//! holds in an image of their own, whose copies to and from their buffers are the over-copies
//! (`textures_copied_over`, [`TEXTURES_COPIED_OVER_MOST_CODE`]), so that a fold carries beside the
//! over-copies the most textures they were made for. Two more are the textures' own imports of
//! the dma-buf their buffer lies in, each under a texture in place as an explicit
//! `DRM_FORMAT_MOD_LINEAR` image, which rt holds to half the device's `maxMemoryAllocationCount`, a
//! texture past it the counted copy under the cause `allocations` (`over_imports`,
//! [`OVER_IMPORTS_MOST_CODE`]), and the graphics pipeline libraries live (`libraries`,
//! [`LIBRARIES_MOST_CODE`]; above, "Its pipeline libraries"). The last is the textures over a
//! buffer that may be reached as rows of their buffer, each a texel-buffer view of its bytes
//! (`rows_views`, [`ROWS_VIEWS_MOST_CODE`]; above, "Its rows"). A gauge rises and falls, so the
//! counts line carries the highest each reached at a look, `rt-<gauge>-most` ([`highest_gauges`]),
//! as an amount risen to it ([`note_gauges`]): the in-run highest, to within the looks. The gauges'
//! thread looks every 5 s from the process's first device's open on, whether or not its lines are
//! in the log (`super::gauge_log`); so do the counts' folds ([`fold_metrics`]: a guest device's
//! reset, after its objects dropped, a host's ask for the counts and the process's exit), and the
//! let-go of a device once every handle but the platform's is gone, before rt's quiesce and
//! teardown of it (`RtPlatform::let_go_of_device`), since the teardown sets every gauge to zero and
//! the counts line of an exit after a let-go, as at a host's quit, comes after it. A value rt held
//! between two looks is not seen. The trace's `rtcounts` carries the compiled kernels and the map's
//! entries as they are at each of its events (`super::command`), at most one each 50 ms while
//! command buffers commit or complete, so a traced run shows them over time.

use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use ash::vk;
use metal2vulkan_runtime as rt;

use crate::core::num::{ToU64 as _, ToUsize as _};
use crate::core::platform::caps::{DeviceCaps, IdentityCaps, SAMPLE_COUNTS, SDK_PIXEL_FORMATS};
use crate::core::platform::device::{
    GpuDevice, METAL_MAX_COMMAND_BUFFER_COUNT, NoCopyDeallocator, SettleBounds, Settled,
};
use crate::core::platform::host_range::HostRange;
use crate::core::platform::stage::StageFills;
use crate::core::platform::types::{ArgumentLayout, NsErrorText, PixelFormatInfo, SizeAndAlign};
use crate::core::platform::values::{
    ArgumentDesc, BufferDesc, DepthStencilDesc, FullComputePipelineDesc,
    FullMeshRenderPipelineDesc, FullRenderPipelineDesc, HeapDesc, HeapMade, IcbDesc, NilCause,
    RenderPipelineDesc, SamplerDesc,
};
use crate::core::platform::{Handle, Platform};
use crate::core::raise::{OnFault, Raise, RaiseResult};
use crate::gpu::caps::METAL_LINEAR_ALIGNMENT;
use crate::gpu::device::{HEAP_DESCRIPTOR_OPTIONS, descriptor_options};
use crate::gpu::identity;

use super::answers::{self, Facts};
use super::argument;
use super::buffer::{self, KnownBlocks};
use super::command::DeviceLoss;
use super::heap;
use super::library::{self, RtLibrary};
use super::pipeline::{self, Numbering};
use super::queue::RtQueue;
use super::render_pipeline;
use super::stage::StageKey;
use super::texture::OwnIndices;
use super::unbuilt::{
    RtRefusal, Unbuilt, refuse, refuse_create, refused_as, refused_error, rt_refused,
    rt_refused_create, rt_refused_texture,
};
use super::{RtObj, RtPlatform};

/// The log target of the device's lines.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// The threads the runtime serves a device with, which it starts itself with the device: the one
/// that submits, the one that hears of each completion, the one that destroys and the one that
/// makes memory. Without any one of them the device is of no more use, so a panic there ends the
/// process (architecture 6.5). The runtime's other threads end with a call that waits for them,
/// which their panic goes on in, or do nothing a caller waits for.
pub const RUNTIME_THREADS: [&str; 4] = ["m2v-submit", "m2v-complete", "m2v-reaper", "m2v-blocks"];

/// The code of rt's copies between a texture over a buffer and its image of its own (rt's
/// `Metrics::over_copies`), an amount on the counts line ([`fold_metrics`]).
pub const OVER_COPIES_CODE: &str = "rt-over-copies";

/// The code of those copies' bytes (`Metrics::over_copy_bytes`).
pub const OVER_COPY_BYTES_CODE: &str = "rt-over-copy-bytes";

/// The code of those copies over a buffer in an imported block (`Metrics::over_copies_imported`).
pub const OVER_COPIES_IMPORTED_CODE: &str = "rt-over-copies-imported";

/// The code of their bytes (`Metrics::over_copy_bytes_imported`).
pub const OVER_COPY_BYTES_IMPORTED_CODE: &str = "rt-over-copy-bytes-imported";

/// The code of the over-copies' bytes of a texture whose buffer's bytes are in Shared memory, an
/// imported block's among them (`Metrics::over_copy_bytes_shared`), an amount on the counts line
/// ([`fold_metrics`]; the module's docs, "Its over-copies").
pub const OVER_COPY_BYTES_SHARED_CODE: &str = "rt-over-copy-bytes-shared";

/// The code of the over-copies' bytes of a texture whose buffer's bytes are in Private memory,
/// an exported block's among them (`Metrics::over_copy_bytes_private`), an amount on the counts
/// line ([`fold_metrics`]): the rest of [`OVER_COPY_BYTES_CODE`]'s, past these and the Shared
/// ones ([`OVER_COPY_BYTES_SHARED_CODE`]), are over a Managed buffer's device copy.
pub const OVER_COPY_BYTES_PRIVATE_CODE: &str = "rt-over-copy-bytes-private";

/// The code of the over-copies of a kind rt kept none of, its 256 kinds being full
/// (`Metrics::over_copies_unkept_kind`), an amount on the counts line ([`fold_metrics`]): the
/// copies whose kind [`note_over_copy_kinds`] cannot log. Each cause's of them is an amount too,
/// `rt-over-copies-unkept-kind-` and the cause ([`unkept_kind_counts`]).
pub const OVER_COPIES_UNKEPT_KIND_CODE: &str = "rt-over-copies-unkept-kind";

/// The code of the over-copies' batches: each run of them, in or back, that one command buffer
/// records together between one pair of barriers, whatever its count of copies
/// (`Metrics::over_copy_batches`), an amount on the counts line ([`fold_metrics`]; the module's
/// docs, "Its over-copies").
pub const OVER_COPY_BATCHES_CODE: &str = "rt-over-copy-batches";

/// The code of the bytes the commits' copy-ins copy from Managed buffers' bytes into their device
/// copies, which a discrete GPU's bus carries (`Metrics::managed_bytes_captured`), an amount on
/// the counts line ([`fold_metrics`]).
pub const MANAGED_COPY_BYTES_CODE: &str = "rt-managed-copy-bytes";

/// The code of the bytes rt copied for a call (`Metrics::bytes_copied`), an amount on the counts
/// line ([`fold_metrics`]). Less the over-copies' ([`OVER_COPY_BYTES_CODE`]), the attachments'
/// shadows' ([`ATTACHMENT_READ_COPY_BYTES_CODE`]), the resolves' ([`RESOLVE_COPY_BYTES_CODE`]) and
/// the plane stand-ins' ([`PLANE_COPY_IN_BYTES_CODE`], [`PLANE_COPY_OUT_BYTES_CODE`]) it is what
/// went through staging.
pub const BYTES_COPIED_CODE: &str = "rt-bytes-copied";

/// The code of the images of textures over a buffer rt made in an image of their own, the images
/// the over-copies copy, counted as each is made (`Metrics::textures_copied_over_made`), an amount
/// on the counts line ([`fold_metrics`]; the module's docs, "Its textures copied over").
pub const TEXTURES_COPIED_OVER_MADE_CODE: &str = "rt-textures-copied-over-made";

/// The codes of those images gone, counted as each goes by the copies made of it in its life, in
/// and back: none or one, 2 to 10, and more than 10
/// (`Metrics::textures_copied_over_gone_copied_at_most_once`, `_2_to_10`, `_over_10`); amounts on
/// the counts line ([`fold_metrics`]; the module's docs, "Its textures copied over").
pub const TEXTURES_COPIED_OVER_GONE_CODES: [&str; 3] = [
    "rt-textures-copied-over-gone-copied-at-most-once",
    "rt-textures-copied-over-gone-copied-2-to-10",
    "rt-textures-copied-over-gone-copied-over-10",
];

/// The code of the command buffers rt held for room on its `VkQueue` (`Metrics::held_for_room`),
/// an amount on the counts line ([`fold_metrics`]).
pub const HELD_FOR_ROOM_CODE: &str = "rt-held-for-room";

/// The code of the writes rt dropped rather than keep in its cache directory
/// (`Metrics::cache_writes_dropped`), an amount on the counts line ([`fold_metrics`]).
pub const CACHE_WRITES_DROPPED_CODE: &str = "rt-cache-writes-dropped";

/// The code of the bytes rt wrote to its cache directory (`Metrics::cache_bytes_written`), an
/// amount on the counts line ([`fold_metrics`]).
pub const CACHE_BYTES_WRITTEN_CODE: &str = "rt-cache-bytes-written";

/// The code of the modules rt's translator lowered (`Metrics::translations`, one for each module a
/// pipeline state lowers: the module docs, "Its translations"), an amount on the counts line
/// ([`fold_metrics`]).
pub const TRANSLATIONS_CODE: &str = "rt-translations";

/// The code of the lowered kernels pipeline states took from rt's cache directory in place of a
/// lowering (`Metrics::translations_loaded`), an amount on the counts line ([`fold_metrics`]).
pub const TRANSLATIONS_LOADED_CODE: &str = "rt-translations-loaded";

/// The code of the nanoseconds rt's calls into the translator took, those refused among them
/// (`Metrics::translation_nanos`), an amount on the counts line ([`fold_metrics`]).
pub const TRANSLATION_NS_CODE: &str = "rt-translation-ns";

/// The code of the nanoseconds the threads that make pipeline states spent looking for lowerings
/// and render contents' records in rt's cache directory, the looks that found none among them
/// (`Metrics::cache_lookup_nanos`), an amount on the counts line ([`fold_metrics`]).
pub const CACHE_LOOKUP_NS_CODE: &str = "rt-cache-lookup-ns";

/// The code of the longest of those looks, in nanoseconds (`Metrics::cache_lookup_max_nanos`), an
/// amount risen to it ([`highest_metrics`]).
pub const CACHE_LOOKUP_MAX_NS_CODE: &str = "rt-cache-lookup-max-ns";

/// The code of the `VkPipeline`s rt made (`Metrics::pipelines_created`), an amount on the counts
/// line ([`fold_metrics`]).
pub const PIPELINES_CREATED_CODE: &str = "rt-pipelines-created";

/// The code of the nanoseconds the driver's `vkCreate*Pipelines` calls took, those that failed
/// among them (`Metrics::pipeline_creation_nanos`), an amount on the counts line
/// ([`fold_metrics`]).
pub const PIPELINE_CREATION_NS_CODE: &str = "rt-pipeline-creation-ns";

/// The code of the longest of those calls, in nanoseconds, a graphics pipeline library's and a
/// link's among them (`Metrics::pipeline_creation_max_nanos`), an amount risen to it
/// ([`highest_metrics`]).
pub const PIPELINE_CREATION_MAX_NS_CODE: &str = "rt-pipeline-creation-max-ns";

/// The code of those calls that made their pipeline and whose creation feedback the driver
/// marked valid with its pipeline cache hit bit (`Metrics::pipeline_cache_hits`), an amount on
/// the counts line ([`fold_metrics`]).
pub const PIPELINE_CACHE_HITS_CODE: &str = "rt-pipeline-cache-hits";

/// The code of those calls that made their pipeline and whose creation feedback the driver
/// marked valid without that bit (`Metrics::pipeline_cache_misses`), an amount on the counts
/// line ([`fold_metrics`]). A feedback the driver leaves invalid counts as neither, so the two
/// may sum to fewer than the pipelines made.
pub const PIPELINE_CACHE_MISSES_CODE: &str = "rt-pipeline-cache-misses";

/// The code of the `VkPipeline`s rt linked from a render content's graphics pipeline libraries, of
/// those it made (`Metrics::pipelines_linked`), an amount on the counts line ([`fold_metrics`];
/// the module's docs, "Its pipeline libraries").
pub const PIPELINES_LINKED_CODE: &str = "rt-pipelines-linked";

/// The code of the graphics pipeline libraries rt made, each a render content's front or back,
/// which count apart from the `VkPipeline`s made (`Metrics::libraries_made`), an amount on the
/// counts line ([`fold_metrics`]; the module's docs, "Its pipeline libraries").
pub const LIBRARIES_MADE_CODE: &str = "rt-libraries-made";

/// The code of the render contents rt made, those the device's map of contents did not hold
/// (`Metrics::render_content_makes`), an amount on the counts line ([`fold_metrics`]; the
/// module's docs, "Its render makes' parts").
pub const RENDER_CONTENT_MAKES_CODE: &str = "rt-render-content-makes";

/// The code of the nanoseconds those makes took, each everything before its content's first
/// `VkPipeline` (`Metrics::render_content_make_nanos`), an amount on the counts line
/// ([`fold_metrics`]).
pub const RENDER_CONTENT_MAKE_NS_CODE: &str = "rt-render-content-make-ns";

/// The code of the longest of those makes, in nanoseconds
/// (`Metrics::render_content_make_max_nanos`), an amount risen to it ([`highest_metrics`]).
pub const RENDER_CONTENT_MAKE_MAX_NS_CODE: &str = "rt-render-content-make-max-ns";

/// The code of the fronts rt made, each a render content's vertex input interface and
/// pre-rasterization shaders (`Metrics::front_libraries_made`), an amount on the counts line
/// ([`fold_metrics`]).
pub const FRONT_LIBRARIES_MADE_CODE: &str = "rt-front-libraries-made";

/// The code of the makes of a linked `VkPipeline` that took their front made
/// (`Metrics::front_libraries_found`), an amount on the counts line ([`fold_metrics`]).
pub const FRONT_LIBRARIES_FOUND_CODE: &str = "rt-front-libraries-found";

/// The code of the nanoseconds the fronts' makes took (`Metrics::front_library_nanos`), an amount
/// on the counts line ([`fold_metrics`]).
pub const FRONT_LIBRARY_NS_CODE: &str = "rt-front-library-ns";

/// The code of the longest front's make, in nanoseconds (`Metrics::front_library_max_nanos`), an
/// amount risen to it ([`highest_metrics`]).
pub const FRONT_LIBRARY_MAX_NS_CODE: &str = "rt-front-library-max-ns";

/// The code of the backs rt made, each a render content's fragment shader and fragment output
/// interface (`Metrics::back_libraries_made`), an amount on the counts line ([`fold_metrics`]).
pub const BACK_LIBRARIES_MADE_CODE: &str = "rt-back-libraries-made";

/// The code of the makes of a linked `VkPipeline` that took their back made
/// (`Metrics::back_libraries_found`), an amount on the counts line ([`fold_metrics`]).
pub const BACK_LIBRARIES_FOUND_CODE: &str = "rt-back-libraries-found";

/// The code of the nanoseconds the backs' makes took (`Metrics::back_library_nanos`), an amount
/// on the counts line ([`fold_metrics`]).
pub const BACK_LIBRARY_NS_CODE: &str = "rt-back-library-ns";

/// The code of the longest back's make, in nanoseconds (`Metrics::back_library_max_nanos`), an
/// amount risen to it ([`highest_metrics`]).
pub const BACK_LIBRARY_MAX_NS_CODE: &str = "rt-back-library-max-ns";

/// The code of the nanoseconds the links of a front and a back into a `VkPipeline` took
/// (`Metrics::pipeline_link_nanos`; their count is [`PIPELINES_LINKED_CODE`]'s), an amount on the
/// counts line ([`fold_metrics`]).
pub const PIPELINE_LINK_NS_CODE: &str = "rt-pipeline-link-ns";

/// The code of the longest link, in nanoseconds (`Metrics::pipeline_link_max_nanos`), an amount
/// risen to it ([`highest_metrics`]).
pub const PIPELINE_LINK_MAX_NS_CODE: &str = "rt-pipeline-link-max-ns";

/// The code of the nanoseconds rt's translator calls made for render contents took, of
/// [`TRANSLATION_NS_CODE`]'s (`Metrics::render_translation_nanos`), an amount on the counts line
/// ([`fold_metrics`]).
pub const RENDER_TRANSLATION_NS_CODE: &str = "rt-render-translation-ns";

/// The code of the fragment functions the translator lowered for render contents
/// (`Metrics::fragment_lowerings`), an amount on the counts line ([`fold_metrics`]).
pub const FRAGMENT_LOWERINGS_CODE: &str = "rt-fragment-lowerings";

/// The code of the nanoseconds those lowerings took in the translator, of
/// [`RENDER_TRANSLATION_NS_CODE`]'s (`Metrics::fragment_lowering_nanos`), an amount on the counts
/// line ([`fold_metrics`]).
pub const FRAGMENT_LOWERING_NS_CODE: &str = "rt-fragment-lowering-ns";

/// The code of the render contents' records pipeline states read from rt's cache directory, each
/// naming the lowerings of the content's stages, which count among the translations loaded
/// (`Metrics::render_records_read`), an amount on the counts line ([`fold_metrics`]).
pub const RENDER_RECORDS_READ_CODE: &str = "rt-render-records-read";

/// The code of the render contents' records that named a lowering rt's cache directory no longer
/// held, so the content was lowered again (`Metrics::render_records_stale`), an amount on the
/// counts line ([`fold_metrics`]).
pub const RENDER_RECORDS_STALE_CODE: &str = "rt-render-records-stale";

/// The code of the render pipelines rt translated with a stage heavier than the kernels' stage
/// bound, those it refused past the render stages' own bound among them
/// (`Metrics::render_makes_past_kernel_bound`), an amount on the counts line ([`fold_metrics`]).
pub const RENDER_MAKES_PAST_KERNEL_BOUND_CODE: &str = "rt-render-makes-past-kernel-bound";

/// The code of the heaviest stage's weight among those render pipelines, the highest over the
/// process's devices (`Metrics::render_weight_past_kernel_bound_max`, [`note_highest_metrics`]).
pub const RENDER_WEIGHT_PAST_KERNEL_BOUND_MOST_CODE: &str =
    "rt-render-weight-past-kernel-bound-most";

/// The code of the dispatches whose encoding waited while rt made the `VkPipeline` of their
/// compute kernel's variant, their first-use waits (`Metrics::first_use_variant_waits`), an
/// amount on the counts line ([`fold_metrics`]).
pub const FIRST_USE_WAITS_CODE: &str = "rt-first-use-variant-waits";

/// The code of those waits' nanoseconds in all (`Metrics::first_use_variant_wait_nanos`).
pub const FIRST_USE_WAIT_NS_CODE: &str = "rt-first-use-variant-wait-ns";

/// The code of the longest of those waits, in nanoseconds
/// (`Metrics::first_use_variant_wait_max_nanos`), an amount risen to it ([`note_highest_metrics`]).
pub const FIRST_USE_WAIT_MAX_NS_CODE: &str = "rt-first-use-variant-wait-max-ns";

/// The code of the states' main pipelines that their finishes made, after the state's creation
/// answered (`Metrics::finished_pipelines`), an amount on the counts line ([`fold_metrics`]).
pub const FINISHED_PIPELINES_CODE: &str = "rt-finished-pipelines";

/// The code of those finishes' nanoseconds in all (`Metrics::finished_pipeline_nanos`).
pub const FINISHED_PIPELINE_NS_CODE: &str = "rt-finished-pipeline-ns";

/// The code of the dispatches and draws whose encoding waited for a state's main pipeline that no
/// finish had made yet, for the finish in flight or for their own make of it
/// (`Metrics::first_use_unfinished_waits`), an amount on the counts line ([`fold_metrics`]).
pub const UNFINISHED_WAITS_CODE: &str = "rt-first-use-unfinished-waits";

/// The code of those waits' nanoseconds in all (`Metrics::first_use_unfinished_wait_nanos`).
pub const UNFINISHED_WAIT_NS_CODE: &str = "rt-first-use-unfinished-wait-ns";

/// The code of the longest of those waits, in nanoseconds
/// (`Metrics::first_use_unfinished_wait_max_nanos`), an amount risen to it
/// ([`note_highest_metrics`]).
pub const UNFINISHED_WAIT_MAX_NS_CODE: &str = "rt-first-use-unfinished-wait-max-ns";

/// The code of the longest a command buffer stayed committed and not yet scheduled, in
/// nanoseconds (`Metrics::longest_unsubmitted_nanos`), an amount risen to it
/// ([`note_highest_metrics`]).
pub const UNSUBMITTED_NS_MOST_CODE: &str = "rt-unsubmitted-ns-most";

/// The codes of rt's command buffers by the span from their commit to their scheduling
/// (`Metrics::commit_to_scheduled`), as the counts line carries rt's stage buckets
/// ([`long_waits`]): those under 32.768 ms together, then 32.768 to 65.536 ms, 65.536 to 131.072
/// ms, 131.072 to 262.144 ms, 262.144 to 524.288 ms, 524.288 to 1,048.576 ms, 1,048.576 to
/// 2,097.152 ms, 2,097.152 to 4,194.304 ms, and 4,194.304 ms or more; amounts on the counts line
/// ([`fold_metrics`]; the module's docs, "Its command buffers' waits to their scheduling").
pub const COMMIT_TO_SCHEDULED_CODES: [&str; 9] = [
    "rt-commit-to-scheduled-under-33ms",
    "rt-commit-to-scheduled-33-66ms",
    "rt-commit-to-scheduled-66-131ms",
    "rt-commit-to-scheduled-131-262ms",
    "rt-commit-to-scheduled-262-524ms",
    "rt-commit-to-scheduled-524-1049ms",
    "rt-commit-to-scheduled-1049-2097ms",
    "rt-commit-to-scheduled-2097-4194ms",
    "rt-commit-to-scheduled-4194ms-up",
];

/// The code of the spans [`COMMIT_TO_SCHEDULED_CODES`] count, summed, in nanoseconds
/// (`Metrics::commit_to_scheduled_nanos`), an amount on the counts line ([`fold_metrics`]).
pub const COMMIT_TO_SCHEDULED_NS_CODE: &str = "rt-commit-to-scheduled-ns";

/// The codes of the segments rt's submit thread held for an event's value that neither the host
/// had set nor a submitted signal promised, by the span of each hold (`Metrics::event_holds`), in
/// [`COMMIT_TO_SCHEDULED_CODES`]' buckets ([`long_waits`]); amounts on the counts line
/// ([`fold_metrics`]; the module's docs, "Its command buffers' waits to their scheduling").
pub const EVENT_HOLDS_CODES: [&str; 9] = [
    "rt-event-holds-under-33ms",
    "rt-event-holds-33-66ms",
    "rt-event-holds-66-131ms",
    "rt-event-holds-131-262ms",
    "rt-event-holds-262-524ms",
    "rt-event-holds-524-1049ms",
    "rt-event-holds-1049-2097ms",
    "rt-event-holds-2097-4194ms",
    "rt-event-holds-4194ms-up",
];

/// rt's first stage bucket the counts line carries on its own ([`long_waits`]): spans from 2^15
/// us, 32.768 ms.
const LONG_WAIT_BUCKET: usize = 15;

/// The code of rt's `vkQueueSubmit2` calls that met one of its block-maker thread's
/// `vkFreeMemory` calls, or one of an allocation's own pass of idle memory, inside the driver
/// (`Metrics::submissions_during_frees`), an amount on the counts line ([`fold_metrics`]; the
/// module's docs, "Its submissions during frees").
pub const SUBMISSIONS_DURING_FREES_CODE: &str = "rt-submissions-during-frees";

/// The code of the nanoseconds those calls took, each from its call to its return
/// (`Metrics::submit_call_nanos_during_frees`), an amount on the counts line ([`fold_metrics`]).
pub const SUBMIT_CALL_NS_DURING_FREES_CODE: &str = "rt-submit-call-ns-during-frees";

/// The code of rt's copies of a tiled texture's buffer into the texture's image of its own
/// (`Metrics::tiled_fills`), an amount on the counts line ([`fold_metrics`]; the module's docs,
/// "Its tiled fills").
pub const TILED_FILLS_CODE: &str = "rt-tiled-fills";

/// The code of those copies' bytes (`Metrics::tiled_fill_bytes`), an amount on the counts line
/// ([`fold_metrics`]).
pub const TILED_FILL_BYTES_CODE: &str = "rt-tiled-fill-bytes";

/// The code of the over-copies the commits' copy-ins make (`Metrics::over_copies_captured`): after
/// a copy-in's copies of a Managed buffer's named ranges into its device copy, one into the image
/// of its own of each live texture over a range that meets them, whether or not the submission
/// uses the texture. An amount on the counts line ([`fold_metrics`]; the module's docs, "Its
/// over-copies"), counted in [`OVER_COPIES_CODE`] too.
pub const OVER_COPIES_CAPTURED_CODE: &str = "rt-over-copies-captured";

/// The code of the over-copies into a texture's image that draws take where they reach the
/// texture only at slots its rows would serve, as its rows serve a kernel's slot
/// (`Metrics::over_copies_draw_rows`): a render pipeline's functions are not lowered for rows. An
/// amount on the counts line ([`fold_metrics`]; the module's docs, "Its rows"), counted in
/// [`OVER_COPIES_CODE`] too.
pub const OVER_COPIES_DRAW_ROWS_CODE: &str = "rt-over-copies-draw-rows";

/// The code of the contents rt lowered for textures held as rows of their buffers
/// (`Metrics::rows_contents`): a compute state's content made at the first dispatch that binds
/// such a texture at a slot that may take its rows, each a translation and its pipelines'
/// compiles at encode. An amount on the counts line ([`fold_metrics`]; the module's docs, "Its
/// rows").
pub const ROWS_CONTENTS_CODE: &str = "rt-rows-contents";

/// The code of the nanoseconds those contents took, in total, each on the encoding thread that
/// made it (`Metrics::rows_content_nanos`), an amount on the counts line ([`fold_metrics`]).
pub const ROWS_CONTENT_NS_CODE: &str = "rt-rows-content-ns";

/// The code of the longest of those contents, in nanoseconds (`Metrics::rows_content_max_nanos`),
/// an amount risen to it ([`note_highest_metrics`]).
pub const ROWS_CONTENT_NS_MOST_CODE: &str = "rt-rows-content-ns-most";

/// The code of the contents lowered for rows that no dispatch runs
/// (`Metrics::rows_contents_unrun`): their module reads the rows of the textures a function
/// reaches through a handle, which rt does not make, so their dispatches keep the copies. An
/// amount on the counts line ([`fold_metrics`]).
pub const ROWS_CONTENTS_UNRUN_CODE: &str = "rt-rows-contents-unrun";

/// The code of the dispatches that reached a texture over a buffer as rows of its buffer at a
/// slot, with no copy for that texture (`Metrics::rows_dispatches`), an amount on the counts line
/// ([`fold_metrics`]; the module's docs, "Its rows").
pub const ROWS_DISPATCHES_CODE: &str = "rt-rows-dispatches";

/// The code of the imports of host memory held as they were given back, as no submission begun
/// after their making had completed (`Metrics::imports_held`), an amount on the counts line
/// ([`fold_metrics`]; the module's docs, "Its held imports").
pub const IMPORTS_HELD_CODE: &str = "rt-imports-held";

/// The code of rt's own submissions that settled such imports, each for every import given back by
/// then with no submission begun after its making (`Metrics::import_settles`), an amount on the
/// counts line ([`fold_metrics`]).
pub const IMPORT_SETTLES_CODE: &str = "rt-import-settles";

/// The code of the most imports held at once (`Metrics::imports_held_max`), an amount risen to it
/// ([`note_highest_metrics`]).
pub const IMPORTS_HELD_MOST_CODE: &str = "rt-imports-held-most";

/// The code of the most bytes held imports held at once (`Metrics::imports_held_bytes_max`), an
/// amount risen to it ([`note_highest_metrics`]).
pub const IMPORTS_HELD_BYTES_MOST_CODE: &str = "rt-imports-held-bytes-most";

/// The code of rt's `vkFlushMappedMemoryRanges` calls over Shared memory
/// (`Metrics::shared_flushes`), an amount on the counts line ([`fold_metrics`]): 0, as are the
/// four codes after it, on a device whose Shared type is host-coherent (the module's docs, "Its
/// Shared memory's flushes and invalidates").
pub const SHARED_FLUSHES_CODE: &str = "rt-shared-flushes";

/// The code of the bytes those calls named, each range widened to whole multiples of the device's
/// `nonCoherentAtomSize` (`Metrics::shared_flushed_bytes`).
pub const SHARED_FLUSHED_BYTES_CODE: &str = "rt-shared-flushed-bytes";

/// The code of rt's `vkInvalidateMappedMemoryRanges` calls over Shared memory
/// (`Metrics::shared_invalidates`), an amount on the counts line ([`fold_metrics`]).
pub const SHARED_INVALIDATES_CODE: &str = "rt-shared-invalidates";

/// The code of the bytes those calls named, widened as the flushes' are
/// (`Metrics::shared_invalidated_bytes`).
pub const SHARED_INVALIDATED_BYTES_CODE: &str = "rt-shared-invalidated-bytes";

/// The code of those flushes and invalidates that did not return success
/// (`Metrics::shared_coherence_failures`), an amount on the counts line ([`fold_metrics`]): the
/// work goes on as after a success.
pub const SHARED_COHERENCE_FAILURES_CODE: &str = "rt-shared-coherence-failures";

/// The code of rt's makes of a texture in place over host memory that copied the bytes under it
/// out and back, each counted once its wait returned (`Metrics::restoring_makes`), an amount on
/// the counts line ([`fold_metrics`]; the module's docs, "Its restoring makes' waits").
pub const RESTORING_MAKES_CODE: &str = "rt-restoring-makes";

/// The code of those makes' waits for the GPU work already submitted, before their fence's
/// `before`, in nanoseconds in all (`Metrics::restoring_make_drain_nanos`).
pub const RESTORING_MAKE_DRAIN_NS_CODE: &str = "rt-restoring-make-drain-ns";

/// The code of those makes' waits for the batch that carries their restore, inside the span, in
/// nanoseconds in all (`Metrics::restoring_make_wait_nanos`).
pub const RESTORING_MAKE_WAIT_NS_CODE: &str = "rt-restoring-make-wait-ns";

/// The code of rt's submissions not yet seen complete as each of those waits began, in all
/// (`Metrics::restoring_make_wait_submissions`): more than one for a make where work was
/// submitted ahead of its restore's batch.
pub const RESTORING_MAKE_WAIT_SUBMISSIONS_CODE: &str = "rt-restoring-make-wait-submissions";

/// The code of those makes whose restore went ahead of a group's command buffers in uploads that
/// use memory another API shares, so that their wait held the group's first part too
/// (`Metrics::restoring_makes_shared`).
pub const RESTORING_MAKES_SHARED_CODE: &str = "rt-restoring-makes-shared";

/// The code of those makes' waits for their restore, in nanoseconds in all
/// (`Metrics::restoring_make_shared_wait_nanos`).
pub const RESTORING_MAKE_SHARED_WAIT_NS_CODE: &str = "rt-restoring-make-shared-wait-ns";

/// The code of rt's allocations whose first call ran short of memory and that rt made once more
/// in the same memory type after frees of the pool's idle memory (`Metrics::allocation_retries`),
/// an amount on the counts line ([`fold_metrics`]; the module's docs, "Its allocations'
/// retries").
pub const ALLOCATION_RETRIES_CODE: &str = "rt-allocation-retries";

/// The code of those retries whose second call made the allocation
/// (`Metrics::allocation_retries_made`), an amount on the counts line ([`fold_metrics`]).
pub const ALLOCATION_RETRIES_MADE_CODE: &str = "rt-allocation-retries-made";

/// The codes of rt's idle allocations freed, Shared and Private together, by how long each had
/// been idle as its free began (`Metrics::idle_frees_by_age`), in its buckets' order: under
/// 250 ms, 250 to 275 ms, 275 to 350 ms, 350 to 500 ms, 500 ms to 1 s, and 1 s or more; amounts on
/// the counts line ([`fold_metrics`]; the module's docs, "Its idle frees and the Private memory
/// made again").
pub const IDLE_FREES_BY_AGE_CODES: [&str; 6] = [
    "rt-idle-frees-under-250ms",
    "rt-idle-frees-250-275ms",
    "rt-idle-frees-275-350ms",
    "rt-idle-frees-350-500ms",
    "rt-idle-frees-500ms-1s",
    "rt-idle-frees-1s-up",
];

/// The codes of rt's idle allocations freed, Shared and Private together, by why each was freed
/// (`Metrics::idle_frees_by_cause`), in the order of its fields: passed over (idle for 250 ms and
/// for 1,024 of the device's events, with the device in use), the device quiet, short of memory
/// (freed for an allocation whose first call failed for want of it), spilled (a spilled
/// allocation that emptied) and over bound (the oldest idle long allocation of a class whose idle
/// long allocations held more than 256 MiB); amounts on the counts line ([`fold_metrics`]; the
/// module's docs, "Its idle frees and the Private memory made again").
pub const IDLE_FREES_BY_CAUSE_CODES: [&str; 5] = [
    "rt-idle-frees-passed-over",
    "rt-idle-frees-quiet",
    "rt-idle-frees-short-of-memory",
    "rt-idle-frees-spilled",
    "rt-idle-frees-over-bound",
];

/// The code of rt's Private allocations made within a second after an idle Private one of the same
/// length was freed (`Metrics::private_remade_after_frees`), an amount on the counts line
/// ([`fold_metrics`]).
pub const PRIVATE_REMADE_AFTER_FREES_CODE: &str = "rt-private-remade-after-frees";

/// The code of rt's upload barriers that its submit thread recorded as it sent a submission
/// (`Metrics::submit_barriers`), an amount on the counts line ([`fold_metrics`]; the module's
/// docs, "Its submit thread's barriers and its Managed overs' releases").
pub const SUBMIT_BARRIERS_CODE: &str = "rt-submit-barriers";

/// The code of rt's releases of a texture over a Managed buffer's device copy, in an image of its
/// own, that owed the copy back of texels a command wrote (`Metrics::managed_over_releases`), an
/// amount on the counts line ([`fold_metrics`]).
pub const MANAGED_OVER_RELEASES_CODE: &str = "rt-managed-over-releases";

/// The code of the copies back that the upload leading a submission took for those releases, one
/// for each texture whose buffer still lived (`Metrics::managed_over_release_copies`), an amount
/// on the counts line ([`fold_metrics`]); each counts among the over-copies too.
pub const MANAGED_OVER_RELEASE_COPIES_CODE: &str = "rt-managed-over-release-copies";

/// The code of the exported blocks a public call handed out a device address in, each counted at
/// the first, which a block's make never is (`Metrics::exported_blocks_addressed`), an amount on
/// the counts line ([`fold_metrics`]).
pub const EXPORTED_BLOCKS_ADDRESSED_CODE: &str = "rt-exported-blocks-addressed";

/// The code of the replacements of the device's `VkPipelineCache` by a fresh, empty one past its
/// bound of 256 MiB (`Metrics::pipeline_caches_replaced`), an amount on the counts line
/// ([`fold_metrics`]).
pub const PIPELINE_CACHES_REPLACED_CODE: &str = "rt-pipeline-caches-replaced";

/// The code of the writes of the pipeline cache's data over the device's blob that rt skipped
/// because the data was past the bound of 256 MiB (`Metrics::pipeline_cache_writes_skipped`),
/// an amount on the counts line ([`fold_metrics`]).
pub const PIPELINE_CACHE_WRITES_SKIPPED_CODE: &str = "rt-pipeline-cache-writes-skipped";

/// The code of the reaper's looks at the pipeline cache that rt skipped because a creation began
/// after creation was quiet (`Metrics::pipeline_cache_looks_skipped`), an amount on the counts
/// line ([`fold_metrics`]).
pub const PIPELINE_CACHE_LOOKS_SKIPPED_CODE: &str = "rt-pipeline-cache-looks-skipped";

/// The code of the `VkPipeline` creations that went through the device's empty pipeline cache
/// while rt's reaper read the device's blob into it (`Metrics::creations_before_seed`), an amount
/// on the counts line ([`fold_metrics`]).
pub const CREATIONS_BEFORE_SEED_CODE: &str = "rt-creations-before-seed";

/// The code of the dispatches that ran a kernel's emulated-SIMD-group module
/// (`Metrics::emulated_simdgroup_dispatches`), an amount on the counts line ([`fold_metrics`]).
pub const EMULATED_SIMDGROUP_DISPATCHES_CODE: &str = "rt-emulated-simdgroup-dispatches";

/// The code of the compiled contents a state's make dropped because an equal one landed in the
/// device's map of contents first (`Metrics::kernel_makes_dropped`), an amount on the counts line
/// ([`fold_metrics`]).
pub const KERNEL_MAKES_DROPPED_CODE: &str = "rt-kernel-makes-dropped";

/// The code of the resolves of passes' multisample attachments, one per attachment a pass
/// resolves, counted as its encoder ends (`Metrics::resolves`), an amount on the counts line
/// ([`fold_metrics`]).
pub const RESOLVES_CODE: &str = "rt-resolves";

/// The code of the copies of what a pass resolved into a texture's resolve image into the bytes
/// of the buffer the texture is in place over (`Metrics::resolve_copies`), an amount on the counts
/// line ([`fold_metrics`]).
pub const RESOLVE_COPIES_CODE: &str = "rt-resolve-copies";

/// The code of the bytes of those copies (`Metrics::resolve_copy_bytes`), an amount on the counts
/// line ([`fold_metrics`]).
pub const RESOLVE_COPY_BYTES_CODE: &str = "rt-resolve-copy-bytes";

/// The code of the copies of a surface plane into its stand-in as a pass that renders through the
/// stand-in begins (`Metrics::plane_copies_in`), an amount on the counts line ([`fold_metrics`]).
pub const PLANE_COPIES_IN_CODE: &str = "rt-plane-copies-in";

/// The code of the bytes of those copies (`Metrics::plane_copy_in_bytes`), an amount on the counts
/// line ([`fold_metrics`]).
pub const PLANE_COPY_IN_BYTES_CODE: &str = "rt-plane-copy-in-bytes";

/// The code of the copies of a plane's stand-in back into the plane as such a pass ends
/// (`Metrics::plane_copies_out`), an amount on the counts line ([`fold_metrics`]).
pub const PLANE_COPIES_OUT_CODE: &str = "rt-plane-copies-out";

/// The code of the bytes of those copies (`Metrics::plane_copy_out_bytes`), an amount on the
/// counts line ([`fold_metrics`]).
pub const PLANE_COPY_OUT_BYTES_CODE: &str = "rt-plane-copy-out-bytes";

/// The code of the draws of an `RGB8_444_2P` texture's planes into its image of floats as a pass
/// that loads it begins (`Metrics::ycbcr_load_draws`), an amount on the counts line
/// ([`fold_metrics`]).
pub const YCBCR_LOAD_DRAWS_CODE: &str = "rt-ycbcr-load-draws";

/// The code of the draws of such an image back into the texture's planes as a pass that stores
/// it ends (`Metrics::ycbcr_store_draws`), an amount on the counts line ([`fold_metrics`]).
pub const YCBCR_STORE_DRAWS_CODE: &str = "rt-ycbcr-store-draws";

/// The code of the dispatches of whole threadgroups, direct and indirect, that ran a kernel's
/// partial-threadgroups variant (`Metrics::partial_variant_whole_grids`), an amount on the counts
/// line ([`fold_metrics`]).
pub const PARTIAL_VARIANT_WHOLE_GRIDS_CODE: &str = "rt-partial-variant-whole-grids";

/// The code of the dispatches of a grid that ends in partial threadgroups, `dispatchThreads` of a
/// grid that is not a whole number of threadgroups, that ran a kernel's partial-threadgroups
/// variant (`Metrics::partial_variant_ragged_grids`), an amount on the counts line
/// ([`fold_metrics`]).
pub const PARTIAL_VARIANT_RAGGED_GRIDS_CODE: &str = "rt-partial-variant-ragged-grids";

/// The code of the dispatches whose kernel writes, at one of its texture slots, a view through the
/// storage usage its texture's image took for that view's format alone
/// (`Metrics::extended_view_dispatches`), an amount on the counts line ([`fold_metrics`]).
pub const EXTENDED_VIEW_DISPATCHES_CODE: &str = "rt-extended-view-dispatches";

/// The code of the submissions that acquired planes of a Direct3D 11 surface from
/// `VK_QUEUE_FAMILY_EXTERNAL` at their start and released them to it at their end
/// (`Metrics::d3d11_plane_submissions`), an amount on the counts line ([`fold_metrics`]).
pub const D3D11_PLANE_SUBMISSIONS_CODE: &str = "rt-d3d11-plane-submissions";

/// The code of those of [`D3D11_PLANE_SUBMISSIONS_CODE`]'s calls that were a part of a group rt
/// sent member by member, each acquiring and releasing that part's Direct3D 11 planes itself
/// (`Metrics::d3d11_plane_parts`), an amount on the counts line ([`fold_metrics`]): 0 where no
/// group that used a plane went member by member.
pub const D3D11_PLANE_PARTS_CODE: &str = "rt-d3d11-plane-parts";

/// The code of the GPU waits for the other API's release point of an exported surface, one for
/// each surface whose pending point a submission part takes as it hands the surface's memory over
/// (`Metrics::surface_release_waits`, on Linux), an amount on the counts line ([`fold_metrics`];
/// the module's docs, "Its exported surfaces' release waits").
pub const SURFACE_RELEASE_WAITS_CODE: &str = "rt-surface-release-waits";

/// The code of the release points given while another was pending on the same surface, merged
/// with it into one sync file (`Metrics::surface_release_merges`), an amount on the counts line
/// ([`fold_metrics`]).
pub const SURFACE_RELEASE_MERGES_CODE: &str = "rt-surface-release-merges";

/// The code of the dispatches and draws whose push carried a storage texture's level count or the
/// first of its level elements (`Metrics::level_field_commands`), an amount on the counts line
/// ([`fold_metrics`]).
pub const LEVEL_FIELD_COMMANDS_CODE: &str = "rt-level-field-commands";

/// The code of the heap textures' images moved out of `VK_IMAGE_LAYOUT_UNDEFINED` before a command
/// that writes them, after another resource of their heap may have written their bytes
/// (`Metrics::heap_moves`), an amount on the counts line ([`fold_metrics`]).
pub const HEAP_MOVES_CODE: &str = "rt-heap-moves";

/// The code of the image barriers that move an image out of its home layout for a pass, a blit, a
/// copy or a staging write, back home after it, or between two layouts of such a use
/// (`Metrics::home_moves`), an amount on the counts line ([`fold_metrics`]; the module's docs,
/// "Its images' moves out of home"): 0 on a device with unified image layouts.
pub const HOME_MOVES_CODE: &str = "rt-home-moves";

/// The code of the draws that read an attachment of their own pass in place, through the
/// attachment feedback loop, with the image in the feedback layout
/// (`Metrics::attachment_loop_reads`), an amount on the counts line ([`fold_metrics`]).
pub const ATTACHMENT_LOOP_READS_CODE: &str = "rt-attachment-loop-reads";

/// The code of the draws that read a colour attachment of their own pass in place on a device
/// without the attachment feedback loop, through the input attachment the pass renders it as, with
/// nothing copied (`Metrics::attachment_in_place_reads`), an amount on the counts line
/// ([`fold_metrics`]).
pub const ATTACHMENT_IN_PLACE_READS_CODE: &str = "rt-attachment-in-place-reads";

/// The code of the by-region barriers recorded inside a pass's rendering before a draw that reads a
/// colour attachment at its fragments' own pixels, after earlier draws of the pass that Metal
/// orders before it (`Metrics::in_pass_barriers`): in place through the input attachment on a
/// device without the attachment feedback loop, where its pipelines don't order such a read or the
/// pass cleared the colour, or through the loop in a pass of one layer and one sample; an amount
/// on the counts line ([`fold_metrics`]).
pub const IN_PASS_BARRIERS_CODE: &str = "rt-in-pass-barriers";

/// The code of the declarations (`useResource:usage:`) of a read of a texture made without the
/// `ShaderRead` usage, whose sampled element is null (`Metrics::unread_texture_declarations`), an
/// amount on the counts line ([`fold_metrics`]): a function that reads such a texture through an
/// argument buffer or a resource ID reads zeros with nothing refused, where Metal without its
/// validation reads the texels.
pub const UNREAD_TEXTURE_DECLARATIONS_CODE: &str = "rt-unread-texture-declarations";

/// The code of the sparse binds of imported dma-bufs into their buffers (`Metrics::sparse_binds`),
/// an amount on the counts line ([`fold_metrics`]): one for each import over several dma-bufs, and
/// on a device that can make an import again at its address one for each import of one dma-buf
/// whose bytes are a multiple of rt's granule. The next submission waits for each.
pub const SPARSE_BINDS_CODE: &str = "rt-sparse-binds";

/// The code of the copies into an image's shadow that a draw reading an attachment of its own
/// pass takes first on a device without the attachment feedback loop
/// (`Metrics::attachment_read_copies`), an amount on the counts line ([`fold_metrics`]).
pub const ATTACHMENT_READ_COPIES_CODE: &str = "rt-attachment-read-copies";

/// The code of the bytes of those copies (`Metrics::attachment_read_copy_bytes`), an amount on
/// the counts line ([`fold_metrics`]).
pub const ATTACHMENT_READ_COPY_BYTES_CODE: &str = "rt-attachment-read-copy-bytes";

/// The code of those bytes copied for reads at the fragment's own pixel
/// (`Metrics::attachment_read_copy_bytes_own_pixel`), an amount on the counts line
/// ([`fold_metrics`]).
pub const ATTACHMENT_READ_COPY_OWN_PIXEL_CODE: &str = "rt-attachment-read-copy-bytes-own-pixel";

/// The code of those bytes copied for reads of the whole texture
/// (`Metrics::attachment_read_copy_bytes_whole_texture`), an amount on the counts line
/// ([`fold_metrics`]).
pub const ATTACHMENT_READ_COPY_WHOLE_TEXTURE_CODE: &str =
    "rt-attachment-read-copy-bytes-whole-texture";

/// The code of those bytes a pass's first copy into a shadow took
/// (`Metrics::attachment_read_copy_bytes_first_in_pass`), an amount on the counts line
/// ([`fold_metrics`]).
pub const ATTACHMENT_READ_COPY_FIRST_IN_PASS_CODE: &str =
    "rt-attachment-read-copy-bytes-first-in-pass";

/// The code of those bytes copied of what a memory barrier left out of date in what a shadow
/// holds, where the draws before it rendered, or, where the barrier left the shadow holding
/// nothing after a draw that may have written the image other than as its attachment, of all a
/// draw reads after it (`Metrics::attachment_read_copy_bytes_after_barrier`), an amount on the
/// counts line ([`fold_metrics`]).
pub const ATTACHMENT_READ_COPY_AFTER_BARRIER_CODE: &str =
    "rt-attachment-read-copy-bytes-after-barrier";

/// The code of those bytes copied of what a shadow did not hold yet
/// (`Metrics::attachment_read_copy_bytes_beyond_held`), an amount on the counts line
/// ([`fold_metrics`]).
pub const ATTACHMENT_READ_COPY_BEYOND_HELD_CODE: &str = "rt-attachment-read-copy-bytes-beyond-held";

/// The code of the draws beyond a draw's own that a pipeline state whose fragment function writes
/// `[[stencil]]` takes on a device without `VK_EXT_shader_stencil_export`, one for each stencil
/// bit and one for the depth (`Metrics::stencil_bit_draws`), an amount on the counts line
/// ([`fold_metrics`]).
pub const STENCIL_BIT_DRAWS_CODE: &str = "rt-stencil-bit-draws";

/// The code of the executions of an indirect command buffer's commands that render encoders
/// recorded, an empty range's included (`Metrics::indirect_executions`), an amount on the counts
/// line ([`fold_metrics`]).
pub const INDIRECT_EXECUTIONS_CODE: &str = "rt-indirect-executions";

/// The code of the commands those executions' ranges named, a range in a buffer counted at the
/// indirect command buffer's size (`Metrics::indirect_execution_commands`), an amount on the
/// counts line ([`fold_metrics`]).
pub const INDIRECT_EXECUTION_COMMANDS_CODE: &str = "rt-indirect-execution-commands";

/// The code of the draws and dispatches that may need to test the texture buffers their functions
/// reach through argument buffers for one held as words only because their encoder had declared a
/// heap (`Metrics::heap_word_runs`), an amount on the counts line ([`fold_metrics`]).
pub const HEAP_WORD_RUNS_CODE: &str = "rt-heap-word-runs";

/// The code of those of them that did test (`Metrics::tested_word_runs`), an amount on the counts
/// line ([`fold_metrics`]).
pub const TESTED_WORD_RUNS_CODE: &str = "rt-tested-word-runs";

/// The code of the most bytes of preprocess regions that executions of indirect command buffers
/// held at a look (`Gauges::preprocess_used_bytes`, [`note_gauges`]).
pub const PREPROCESS_USED_MOST_CODE: &str = "rt-preprocess-used-bytes-most";

/// The code of the most bytes of preprocess regions kept idle for the next executions at a look
/// (`Gauges::preprocess_idle_bytes`, [`note_gauges`]).
pub const PREPROCESS_IDLE_MOST_CODE: &str = "rt-preprocess-idle-bytes-most";

/// The code of the most bytes of texture blocks held, each whole, at a look
/// (`Gauges::texture_block_held_bytes`, [`note_gauges`]).
pub const TEXTURE_BLOCK_HELD_MOST_CODE: &str = "rt-texture-block-held-bytes-most";

/// The code of the most bytes of Private blocks taken and not given back at a look
/// (`Gauges::private_take_bytes`, [`note_gauges`]).
pub const PRIVATE_TAKE_MOST_CODE: &str = "rt-private-take-bytes-most";

/// The code of the most bytes of data in the device's `VkPipelineCache` at a look
/// (`Gauges::pipeline_cache_bytes`, [`note_gauges`]): rt's size of it at its seed and when its
/// reaper last looked, read only at the looks, so a look the reaper skipped
/// ([`PIPELINE_CACHE_LOOKS_SKIPPED_CODE`]) leaves it at the size before.
pub const PIPELINE_CACHE_MOST_CODE: &str = "rt-pipeline-cache-bytes-most";

/// The code of the most resolve images a device held at a look (`Gauges::resolve_images`,
/// [`note_gauges`]).
pub const RESOLVE_IMAGES_MOST_CODE: &str = "rt-resolve-images-most";

/// The code of the most bytes of the resolve images' memory at a look
/// (`Gauges::resolve_image_bytes`, [`note_gauges`]).
pub const RESOLVE_IMAGE_BYTES_MOST_CODE: &str = "rt-resolve-image-bytes-most";

/// The code of the most plane stand-ins a device held at a look (`Gauges::plane_stand_ins`,
/// [`note_gauges`]).
pub const PLANE_STAND_INS_MOST_CODE: &str = "rt-plane-stand-ins-most";

/// The code of the most bytes of the plane stand-ins' memory at a look
/// (`Gauges::plane_stand_in_bytes`, [`note_gauges`]).
pub const PLANE_STAND_IN_BYTES_MOST_CODE: &str = "rt-plane-stand-in-bytes-most";

/// The code of the most images of floats of `RGB8_444_2P` textures a device held at a look
/// (`Gauges::ycbcr_float_images`, [`note_gauges`]).
pub const YCBCR_FLOAT_IMAGES_MOST_CODE: &str = "rt-ycbcr-float-images-most";

/// The code of the most bytes of those images' memory at a look
/// (`Gauges::ycbcr_float_image_bytes`, [`note_gauges`]).
pub const YCBCR_FLOAT_IMAGE_BYTES_MOST_CODE: &str = "rt-ycbcr-float-image-bytes-most";

/// The code of the most compiled kernels alive at a look (`Gauges::kernels`, [`note_gauges`]):
/// those a state holds and those only the device's map of compiled contents holds.
pub const KERNELS_MOST_CODE: &str = "rt-kernels-most";

/// The code of the most entries of the device's map of compiled contents, compute and render, at
/// a look (`Gauges::kernel_entries`, [`note_gauges`]).
pub const KERNEL_ENTRIES_MOST_CODE: &str = "rt-kernel-entries-most";

/// The code of the most `VkPipeline`s of compiled kernels' modules at a look
/// (`Gauges::kernel_variants`, [`note_gauges`]): those each module keeps for later dispatches and
/// those past them that work not yet retired held.
pub const KERNEL_VARIANTS_MOST_CODE: &str = "rt-kernel-variants-most";

/// The code of the most variants of sampler states, each a state bound with LOD clamps of its
/// own, at a look (`Gauges::lod_clamp_variants`, [`note_gauges`]).
pub const LOD_CLAMP_VARIANTS_MOST_CODE: &str = "rt-lod-clamp-variants-most";

/// The code of the most runs of level elements textures held, each a texture's single-level
/// storage views, at a look (`Gauges::level_elements`, [`note_gauges`]).
pub const LEVEL_ELEMENTS_MOST_CODE: &str = "rt-level-elements-most";

/// The code of the most released textures over a Managed buffer's device copy whose images their
/// buffers kept for a copy back at a look (`Gauges::managed_overs_released`, [`note_gauges`]).
pub const MANAGED_OVERS_RELEASED_MOST_CODE: &str = "rt-managed-overs-released-most";

/// The code of the most bytes of memory handed to rt's block-maker thread to free and not yet
/// freed at a look (`Gauges::unfreed_bytes`, [`note_gauges`]).
pub const UNFREED_BYTES_MOST_CODE: &str = "rt-unfreed-bytes-most";

/// The code of the most command buffers committed and not yet scheduled at a look
/// (`Gauges::unsubmitted_command_buffers`, [`note_gauges`]).
pub const UNSUBMITTED_COMMAND_BUFFERS_MOST_CODE: &str = "rt-unsubmitted-command-buffers-most";

/// The code of the most releases waiting behind a command buffer committed and not yet submitted
/// that may reach past what it keeps at a look (`Gauges::releases_behind_unsubmitted`,
/// [`note_gauges`]).
pub const RELEASES_BEHIND_UNSUBMITTED_MOST_CODE: &str = "rt-releases-behind-unsubmitted-most";

/// The code of the most render pass objects a device without the attachment feedback loop kept at
/// a look (`Gauges::render_passes`, [`note_gauges`]).
pub const RENDER_PASSES_MOST_CODE: &str = "rt-render-passes-most";

/// The code of the most framebuffers a device without the attachment feedback loop held at a look
/// (`Gauges::framebuffers`, [`note_gauges`]): those it keeps for its recent passes' views, at most
/// 64, and those of passes in flight it does not keep.
pub const FRAMEBUFFERS_MOST_CODE: &str = "rt-framebuffers-most";

/// The code of the most bytes rt held in host memory against the guest's limit at a look
/// (`Gauges::host_bytes`, [`note_gauges`]): the pool's Shared allocations and the Private memory
/// that spilled out of the Private memory type, which rt refuses to take past the limit the
/// device was opened with (`DeviceOptions::host_memory_limit`).
pub const HOST_BYTES_MOST_CODE: &str = "rt-host-bytes-most";

/// The code of the most textures rt held at a look (`Gauges::textures`, [`note_gauges`]): each
/// one's image and its views, until rt's reaper frees them.
pub const TEXTURES_MOST_CODE: &str = "rt-textures-most";

/// The code of the most textures over a buffer rt held in an image of their own at a look
/// (`Gauges::textures_copied_over`, [`note_gauges`]): those whose copies between the image and
/// the buffer are the over-copies ([`OVER_COPIES_CODE`]); rt lays the other textures over buffers
/// in place.
pub const TEXTURES_COPIED_OVER_MOST_CODE: &str = "rt-textures-copied-over-most";

/// The code of the most textures' own imports of a dma-buf rt held at a look
/// (`Gauges::over_imports`, [`note_gauges`]): each under a texture over a buffer in a dma-buf's
/// one import, in place as an explicit `DRM_FORMAT_MOD_LINEAR` image, at most half the device's
/// `maxMemoryAllocationCount`, past which such a texture is the counted copy under the cause
/// `allocations`.
pub const OVER_IMPORTS_MOST_CODE: &str = "rt-over-imports-most";

/// The code of the most graphics pipeline libraries rt held at a look (`Gauges::libraries`,
/// [`note_gauges`]): each held by its render content (the module's docs, "Its pipeline
/// libraries"); 0 on a device without them.
pub const LIBRARIES_MOST_CODE: &str = "rt-libraries-most";

/// The code of the most textures over a buffer that may be reached as rows of their buffer rt
/// held at a look (`Gauges::rows_views`, [`note_gauges`]): each a texel-buffer view of its bytes,
/// freed once the texture is gone and its work retired (the module's docs, "Its rows").
pub const ROWS_VIEWS_MOST_CODE: &str = "rt-rows-views-most";

/// The gauges the counts line carries at their highest ([`highest_gauges`]).
const HIGHEST_GAUGES: usize = 28;

/// The highest of each of [`highest_gauges`]'s gauges a look saw, in its order, over the
/// process's devices.
static GAUGES_HIGHEST: crate::core::sync::Mutex<[u64; HIGHEST_GAUGES]> =
    crate::core::sync::Mutex::new([0; HIGHEST_GAUGES]);

/// The over-copy metrics the counts line and the trace's `rtcounts` carry ([`over_copy_counts`]):
/// the over-copies and their bytes, those over an imported block, and the 16 causes' pairs.
pub(super) const OVER_COPY_METRICS: usize = 4 + 2 * 16;

/// The over-copies of a kind rt kept none of that the counts line carries by their cause
/// ([`unkept_kind_counts`]): the 16 causes' each.
const UNKEPT_KIND_METRICS: usize = 16;

/// The metrics the counts line carries ([`folded_counts`]): the over-copy metrics and the
/// over-copies of a kind rt kept none of by their cause ([`unkept_kind_counts`]), then the
/// command buffers held for room, the cache writes dropped, the cache bytes written, the
/// translations, the translations loaded, the translator's nanoseconds, the `VkPipeline`s made
/// and the driver's nanoseconds making them, its pipeline cache hits and misses, the render
/// records read and stale, the render pipelines made with a stage past the kernels' bound, the
/// compute dispatches' first-use waits
/// and their nanoseconds, the exported blocks whose address went out, the pipeline caches
/// replaced, the cache's writes skipped past its bound, the reaper's looks at it skipped and the
/// creations made before its seed, the dispatches that ran an emulated-SIMD-group module, the
/// compiled contents a state's make dropped, the resolves of multisample attachments, the copies
/// out of resolve images and their bytes, the copies into plane stand-ins and out of them and
/// their bytes, the draws into and out of `RGB8_444_2P` textures' images of floats, the whole
/// grids and the ragged grids that ran a partial-threadgroups variant, the dispatches that wrote a
/// view through its image's extended storage usage, the submissions that handed Direct3D 11
/// planes over, the dispatches and draws that pushed a storage texture's level fields, the heap
/// textures moved out of the undefined
/// layout, the draws that read an attachment of their own pass through the feedback loop, those
/// that read one in place on a device without it and the in-pass barriers before such reads, the
/// declared reads of textures made without the usage to be read, the sparse binds of imported
/// dma-bufs, the copies into attachments'
/// shadows on a device without the loop, their bytes and those bytes by read and by moment, the
/// draws of stencil
/// output by bits, the executions of indirect command buffers and the commands their ranges
/// named, the main pipelines the states' finishes made and their nanoseconds, the
/// first-use waits for an unfinished main pipeline and their nanoseconds, the over-copies of a
/// kind rt kept none of, the flushes and invalidates of Shared memory, their bytes and the calls
/// that failed, the restoring makes, their two waits' nanoseconds, the submissions their
/// waits began behind, and those of them whose restore rode uploads of shared memory and their
/// waits' nanoseconds, the allocations made once more after a free of idle memory and those
/// of them that the second call made, the idle allocations freed by their idle age and the
/// Private allocations made again within a second of such a free, the idle allocations freed by
/// their cause, the submit thread's barriers, the Managed overs' releases that owed a copy
/// back and the copies back taken for them, the images' moves out of their home layout, the
/// over-copies' batches, the textures copied over made and gone by their copies, the exported
/// surfaces' release waits and merged release points, the `VkPipeline`s linked from graphics
/// pipeline libraries and the libraries made, the over-copies' bytes over Shared memory and over
/// Private memory, the render makes' parts, and the command buffers by their wait to their
/// scheduling, the waits' sum and the segments held for an event by their hold, the submissions
/// during frees and their time, the tiled textures' fills and their bytes, the over-copies of the
/// copy-ins and those draws took for rows, the rows' contents, their time, those no dispatch
/// runs and the dispatches that reached rows, the imports held and rt's submissions that
/// settled them, and the bytes copied for Managed buffers and for calls.
const FOLDED_METRICS: usize = OVER_COPY_METRICS + UNKEPT_KIND_METRICS + 146;

/// The metrics the counts line carries at their highest ([`highest_metrics`]): rt's maxima since
/// a device was made.
const HIGHEST_METRICS: usize = 13;

/// The highest of each of [`highest_metrics`]'s metrics a fold saw, in its order, over the
/// process's devices.
static METRICS_HIGHEST: crate::core::sync::Mutex<[u64; HIGHEST_METRICS]> =
    crate::core::sync::Mutex::new([0; HIGHEST_METRICS]);

/// The counters of the device the process made last ([`open`]), which [`fold_metrics`] reads,
/// with what it folded so far of each of their metrics, in [`folded_counts`]'s order, and how
/// many of its over-copies' kinds it read ([`note_over_copy_kinds`]).
type Folding = Option<(rt::Counters, [u64; FOLDED_METRICS], usize)>;

/// The process's [`Folding`], once a device is made.
static COUNTERS: crate::core::sync::Mutex<Folding> = crate::core::sync::Mutex::new(None);

/// The over-copies' kinds the process logged ([`note_over_copy_kinds`]), over its devices, in the
/// order logged: at most rt's 256 of each device.
static OVER_COPY_KINDS_LOGGED: crate::core::sync::Mutex<Vec<rt::OverCopyKind>> =
    crate::core::sync::Mutex::new(Vec::new());

/// Counts by code (`crate::answer::count_measure_by`) what rt's over-copy metrics of the process's
/// device, its command buffers held for room, its cache writes, its translations, its looks in the
/// cache directory, its pipelines'
/// makes and their time, its render makes past the kernels' bound, its compute dispatches'
/// first-use waits, its exported blocks addressed, its pipeline caches replaced and cache writes
/// skipped past their bound, its reaper's looks at the cache skipped, its creations before the
/// seed, its emulated-SIMD-group dispatches, its dropped makes, its resolves, its resolve copies,
/// its copies into and out of plane stand-ins, its whole and ragged grids on a partial-threadgroups
/// variant, its dispatches that wrote views through an extended usage, its submissions that handed
/// Direct3D 11 planes over, its dispatches and draws that pushed level fields, its heap textures'
/// moves out of the undefined layout, its draws' reads of their own attachments through the
/// feedback loop, its draws' reads of them in place on a device without it and its in-pass barriers
/// before those, and its copies into the attachments' shadows on a device without it, its draws of
/// stencil output by bits, its executions of indirect command buffers and the commands they named,
/// its draws and dispatches that may need to test texture buffers for a declared heap alone and
/// those that did, its states' finishes and their waits, its over-copies of a kind rt kept none of,
/// its flushes and invalidates of Shared memory, its restoring makes and their waits,
/// its allocations' retries and those that made the allocation, its idle frees by their idle
/// age, its Private allocations made again after them, its idle frees by their cause, its submit
/// thread's barriers, its Managed overs' releases owing a copy back and the copies back taken for
/// them, its tiled textures' fills and their bytes, its over-copies of the copy-ins and those its
/// draws took for rows, its rows' contents, their time, those no dispatch runs and its
/// dispatches that reached rows, and its bytes copied for Managed buffers and for calls rose by
/// since the last fold
/// ([`folded_counts`]), so the counts line carries their totals, then its maxima
/// ([`note_highest_metrics`]) and its gauges ([`note_gauges`]) at their highest, and logs its
/// over-copies' kinds the process had not logged ([`note_over_copy_kinds`]) (the module's docs).
/// Nothing of rt's before the device is made. First it counts the dispatches the rt platform's
/// compute encoders encoded since the last fold (`super::compute::fold_dispatches`).
pub fn fold_metrics() {
    super::compute::fold_dispatches();
    let (metrics, gauges, kinds) = {
        let mut latest = COUNTERS.lock();
        let Some((counters, folded, read)) = latest.as_mut() else {
            return;
        };
        let metrics = counters.metrics();
        fold(folded, folded_counts(&metrics));
        (metrics, counters.gauges(), unread_kinds(counters, read))
    };
    note_highest_metrics(&metrics);
    note_gauges(&gauges);
    note_over_copy_kinds(kinds);
}

/// Looks at `m`, the metrics of the process's device now: counts each of [`highest_metrics`]'s by
/// its rise over the highest a fold saw before, so that the counts line carries the highest (the
/// module's docs).
fn note_highest_metrics(m: &rt::Metrics) {
    raise_to(&mut METRICS_HIGHEST.lock(), highest_metrics(m));
}

/// The metrics of `m` the counts line carries at their highest, each with its code: the heaviest
/// stage's weight of the render makes past the kernels' bound
/// ([`RENDER_WEIGHT_PAST_KERNEL_BOUND_MOST_CODE`]), the longest first-use wait of a compute
/// dispatch ([`FIRST_USE_WAIT_MAX_NS_CODE`]), the longest wait for an unfinished main
/// pipeline ([`UNFINISHED_WAIT_MAX_NS_CODE`]), the longest a command buffer stayed committed
/// and not yet scheduled ([`UNSUBMITTED_NS_MOST_CODE`]), the longest render content make
/// ([`RENDER_CONTENT_MAKE_MAX_NS_CODE`]), front ([`FRONT_LIBRARY_MAX_NS_CODE`]), back
/// ([`BACK_LIBRARY_MAX_NS_CODE`]) and link ([`PIPELINE_LINK_MAX_NS_CODE`]), the longest
/// content lowered for rows ([`ROWS_CONTENT_NS_MOST_CODE`]), the driver's longest pipeline
/// creation ([`PIPELINE_CREATION_MAX_NS_CODE`]), the longest look in the cache directory
/// ([`CACHE_LOOKUP_MAX_NS_CODE`]), and the most imports held at once ([`IMPORTS_HELD_MOST_CODE`])
/// and their most bytes ([`IMPORTS_HELD_BYTES_MOST_CODE`]).
fn highest_metrics(m: &rt::Metrics) -> [(&'static str, u64); HIGHEST_METRICS] {
    let weight = m.render_weight_past_kernel_bound_max;
    let wait = m.first_use_variant_wait_max_nanos;
    let unfinished = m.first_use_unfinished_wait_max_nanos;
    let unsubmitted = m.longest_unsubmitted_nanos;
    [
        (RENDER_WEIGHT_PAST_KERNEL_BOUND_MOST_CODE, weight),
        (FIRST_USE_WAIT_MAX_NS_CODE, wait),
        (UNFINISHED_WAIT_MAX_NS_CODE, unfinished),
        (UNSUBMITTED_NS_MOST_CODE, unsubmitted),
        (
            RENDER_CONTENT_MAKE_MAX_NS_CODE,
            m.render_content_make_max_nanos,
        ),
        (FRONT_LIBRARY_MAX_NS_CODE, m.front_library_max_nanos),
        (BACK_LIBRARY_MAX_NS_CODE, m.back_library_max_nanos),
        (PIPELINE_LINK_MAX_NS_CODE, m.pipeline_link_max_nanos),
        (ROWS_CONTENT_NS_MOST_CODE, m.rows_content_max_nanos),
        (PIPELINE_CREATION_MAX_NS_CODE, m.pipeline_creation_max_nanos),
        (CACHE_LOOKUP_MAX_NS_CODE, m.cache_lookup_max_nanos),
        (IMPORTS_HELD_MOST_CODE, m.imports_held_max),
        (IMPORTS_HELD_BYTES_MOST_CODE, m.imports_held_bytes_max),
    ]
}

/// The render makes' parts of the process's device as one read of its metrics gives them (the
/// module's docs, "Its render makes' parts"): each count and total since the device was made,
/// and each longest since then. Two reads around a make give its own parts ([`Self::since`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderMakeParts {
    /// The render contents made (`Metrics::render_content_makes`).
    pub content_makes: u64,
    /// Their nanoseconds (`Metrics::render_content_make_nanos`).
    pub content_make_nanos: u64,
    /// The longest of them (`Metrics::render_content_make_max_nanos`).
    pub content_make_max_nanos: u64,
    /// The fronts made (`Metrics::front_libraries_made`).
    pub fronts_made: u64,
    /// The makes that found their front made (`Metrics::front_libraries_found`).
    pub fronts_found: u64,
    /// The fronts' nanoseconds (`Metrics::front_library_nanos`).
    pub front_nanos: u64,
    /// The longest front (`Metrics::front_library_max_nanos`).
    pub front_max_nanos: u64,
    /// The backs made (`Metrics::back_libraries_made`).
    pub backs_made: u64,
    /// The makes that found their back made (`Metrics::back_libraries_found`).
    pub backs_found: u64,
    /// The backs' nanoseconds (`Metrics::back_library_nanos`).
    pub back_nanos: u64,
    /// The longest back (`Metrics::back_library_max_nanos`).
    pub back_max_nanos: u64,
    /// The `VkPipeline`s linked from a front and a back (`Metrics::pipelines_linked`).
    pub links: u64,
    /// Their nanoseconds (`Metrics::pipeline_link_nanos`).
    pub link_nanos: u64,
    /// The longest link (`Metrics::pipeline_link_max_nanos`).
    pub link_max_nanos: u64,
    /// The nanoseconds creations through the pipeline cache waited for the reaper's looks at it
    /// (`Metrics::pipeline_cache_lock_wait_nanos`), which the fronts', backs' and links' times
    /// hold where they waited.
    pub cache_lock_wait_nanos: u64,
    /// The render contents' translator calls' nanoseconds (`Metrics::render_translation_nanos`).
    pub render_translation_nanos: u64,
    /// The fragment functions lowered for render contents (`Metrics::fragment_lowerings`).
    pub fragment_lowerings: u64,
    /// Their nanoseconds in the translator (`Metrics::fragment_lowering_nanos`).
    pub fragment_lowering_nanos: u64,
}

impl RenderMakeParts {
    /// The parts `m` reads.
    fn of(m: &rt::Metrics) -> RenderMakeParts {
        RenderMakeParts {
            content_makes: m.render_content_makes,
            content_make_nanos: m.render_content_make_nanos,
            content_make_max_nanos: m.render_content_make_max_nanos,
            fronts_made: m.front_libraries_made,
            fronts_found: m.front_libraries_found,
            front_nanos: m.front_library_nanos,
            front_max_nanos: m.front_library_max_nanos,
            backs_made: m.back_libraries_made,
            backs_found: m.back_libraries_found,
            back_nanos: m.back_library_nanos,
            back_max_nanos: m.back_library_max_nanos,
            links: m.pipelines_linked,
            link_nanos: m.pipeline_link_nanos,
            link_max_nanos: m.pipeline_link_max_nanos,
            cache_lock_wait_nanos: m.pipeline_cache_lock_wait_nanos,
            render_translation_nanos: m.render_translation_nanos,
            fragment_lowerings: m.fragment_lowerings,
            fragment_lowering_nanos: m.fragment_lowering_nanos,
        }
    }

    /// What rose from `before`, an earlier read of the same device, to this read: each count and
    /// total its difference (0 where it fell, after another device's open), each longest as this
    /// read has it, since a maximum's difference says nothing of the makes between.
    pub fn since(&self, before: &RenderMakeParts) -> RenderMakeParts {
        let d = |now: u64, then: u64| now.saturating_sub(then);
        RenderMakeParts {
            content_makes: d(self.content_makes, before.content_makes),
            content_make_nanos: d(self.content_make_nanos, before.content_make_nanos),
            content_make_max_nanos: self.content_make_max_nanos,
            fronts_made: d(self.fronts_made, before.fronts_made),
            fronts_found: d(self.fronts_found, before.fronts_found),
            front_nanos: d(self.front_nanos, before.front_nanos),
            front_max_nanos: self.front_max_nanos,
            backs_made: d(self.backs_made, before.backs_made),
            backs_found: d(self.backs_found, before.backs_found),
            back_nanos: d(self.back_nanos, before.back_nanos),
            back_max_nanos: self.back_max_nanos,
            links: d(self.links, before.links),
            link_nanos: d(self.link_nanos, before.link_nanos),
            link_max_nanos: self.link_max_nanos,
            cache_lock_wait_nanos: d(self.cache_lock_wait_nanos, before.cache_lock_wait_nanos),
            render_translation_nanos: d(
                self.render_translation_nanos,
                before.render_translation_nanos,
            ),
            fragment_lowerings: d(self.fragment_lowerings, before.fragment_lowerings),
            fragment_lowering_nanos: d(
                self.fragment_lowering_nanos,
                before.fragment_lowering_nanos,
            ),
        }
    }

    /// The parts as a line's words, times in milliseconds to a tenth: the contents made and their
    /// time, the fronts and the backs made and found and their time, the links and their time,
    /// each with the longest since the device was made, then the creations' waits for the
    /// reaper's looks at the pipeline cache, the render translation's time and the fragment
    /// lowerings and their time.
    pub fn line(&self) -> String {
        let ms = |nanos: u64| nanos as f64 / 1e6;
        format!(
            "contents {} made in {:.1} ms (longest {:.1} ms), fronts {} made {} found in {:.1} ms \
             (longest {:.1} ms), backs {} made {} found in {:.1} ms (longest {:.1} ms), links {} \
             in {:.1} ms (longest {:.1} ms), pipeline cache lock waits {:.1} ms, render \
             translation {:.1} ms, fragment lowerings {} in {:.1} ms",
            self.content_makes,
            ms(self.content_make_nanos),
            ms(self.content_make_max_nanos),
            self.fronts_made,
            self.fronts_found,
            ms(self.front_nanos),
            ms(self.front_max_nanos),
            self.backs_made,
            self.backs_found,
            ms(self.back_nanos),
            ms(self.back_max_nanos),
            self.links,
            ms(self.link_nanos),
            ms(self.link_max_nanos),
            ms(self.cache_lock_wait_nanos),
            ms(self.render_translation_nanos),
            self.fragment_lowerings,
            ms(self.fragment_lowering_nanos),
        )
    }
}

/// The render makes' parts of the device the process made last, read now: none before a device
/// is made. A read of rt's metrics, so a caller reads them only where it logs them (the compile
/// line at debug).
pub fn render_make_parts() -> Option<RenderMakeParts> {
    let counters = COUNTERS.lock().as_ref()?.0.clone();
    Some(RenderMakeParts::of(&counters.metrics()))
}

/// Looks at `g`, the gauges of the process's device now: counts each of [`highest_gauges`]'s by
/// its rise over the highest a look saw before, so that the counts line carries the highest (the
/// module's docs). The looks: the gauges' thread's, every 5 s from the process's first device's
/// open on, whether or not its lines are in the log (`super::gauge_log`); each fold
/// ([`fold_metrics`]) and the open of a device after another ([`follow`]); and a let-go's, before
/// rt's teardown of the device sets its gauges to zero (`RtPlatform::let_go_of_device`). Each
/// look is a read of the Private peak's too ([`note_private_peak`]).
pub(super) fn note_gauges(g: &rt::Gauges) {
    raise_to(&mut GAUGES_HIGHEST.lock(), highest_gauges(g));
    note_private_peak(g);
}

/// rt's gauges of the pool's Private memory as one read saw them (the module's docs, "Its Private
/// memory at its peak"), each its field of rt's `Gauges`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PrivatePeak {
    /// The pool's Private allocations, the peak's measure.
    pub(super) private_allocation_bytes: u64,
    /// The texture blocks held, each whole.
    pub(super) texture_block_held_bytes: u64,
    /// The pool's Private allocations that hold a block the consumer took, each whole.
    pub(super) private_take_held_bytes: u64,
    /// The pool's idle Private allocations.
    pub(super) private_idle_bytes: u64,
    /// The textures' places in the texture blocks.
    pub(super) texture_block_bytes: u64,
    /// The textures' allocations of their own, outside the pool.
    pub(super) texture_own_bytes: u64,
    /// The command buffers not yet retired.
    pub(super) command_buffers: u64,
}

impl PrivatePeak {
    /// Its gauges of `g`.
    fn of(g: &rt::Gauges) -> PrivatePeak {
        PrivatePeak {
            private_allocation_bytes: g.private_allocation_bytes,
            texture_block_held_bytes: g.texture_block_held_bytes,
            private_take_held_bytes: g.private_take_held_bytes,
            private_idle_bytes: g.private_idle_bytes,
            texture_block_bytes: g.texture_block_bytes,
            texture_own_bytes: g.texture_own_bytes,
            command_buffers: g.command_buffers,
        }
    }
}

/// The read of rt's gauges that saw the most Private allocation bytes, over the process's devices
/// ([`note_private_peak`]).
static PRIVATE_PEAK: crate::core::sync::Mutex<PrivatePeak> =
    crate::core::sync::Mutex::new(PrivatePeak {
        private_allocation_bytes: 0,
        texture_block_held_bytes: 0,
        private_take_held_bytes: 0,
        private_idle_bytes: 0,
        texture_block_bytes: 0,
        texture_own_bytes: 0,
        command_buffers: 0,
    });

/// Keeps `g`, a read of rt's gauges, as the Private peak where its Private allocation bytes are
/// above the peak's (the module's docs, "Its Private memory at its peak"): a diagnostic, which
/// changes nothing the guest or the host sees but the gauges' log.
pub(super) fn note_private_peak(g: &rt::Gauges) {
    raise_peak(&mut PRIVATE_PEAK.lock(), g);
}

/// Makes `g`'s gauges `peak` where its Private allocation bytes are above `peak`'s.
fn raise_peak(peak: &mut PrivatePeak, g: &rt::Gauges) {
    if g.private_allocation_bytes > peak.private_allocation_bytes {
        *peak = PrivatePeak::of(g);
    }
}

/// The Private peak so far ([`note_private_peak`]), for the gauges' log (`super::gauge_log`).
pub(super) fn private_peak() -> PrivatePeak {
    *PRIVATE_PEAK.lock()
}

/// The gauges of `g` the counts line carries at their highest, each with its code: the preprocess
/// regions used ([`PREPROCESS_USED_MOST_CODE`]) and idle ([`PREPROCESS_IDLE_MOST_CODE`]), the
/// texture blocks held ([`TEXTURE_BLOCK_HELD_MOST_CODE`]), the Private blocks taken
/// ([`PRIVATE_TAKE_MOST_CODE`]), the pipeline cache's data ([`PIPELINE_CACHE_MOST_CODE`]), the
/// resolve images ([`RESOLVE_IMAGES_MOST_CODE`]) and their memory
/// ([`RESOLVE_IMAGE_BYTES_MOST_CODE`]), the plane stand-ins ([`PLANE_STAND_INS_MOST_CODE`]) and
/// their memory ([`PLANE_STAND_IN_BYTES_MOST_CODE`]), the `RGB8_444_2P` textures' images of
/// floats ([`YCBCR_FLOAT_IMAGES_MOST_CODE`]) and their memory
/// ([`YCBCR_FLOAT_IMAGE_BYTES_MOST_CODE`]), the compiled kernels alive
/// ([`KERNELS_MOST_CODE`]) and the entries of the map of compiled contents
/// ([`KERNEL_ENTRIES_MOST_CODE`]), the kernels' `VkPipeline`s ([`KERNEL_VARIANTS_MOST_CODE`]), the
/// sampler states' LOD clamp variants ([`LOD_CLAMP_VARIANTS_MOST_CODE`]), the runs of level
/// elements textures hold ([`LEVEL_ELEMENTS_MOST_CODE`]), the released textures over a Managed
/// buffer's device copy kept for a copy back ([`MANAGED_OVERS_RELEASED_MOST_CODE`]), the bytes
/// handed to rt's block-maker thread and not yet freed ([`UNFREED_BYTES_MOST_CODE`]), the command
/// buffers committed and not yet scheduled ([`UNSUBMITTED_COMMAND_BUFFERS_MOST_CODE`]), the
/// releases waiting behind one ([`RELEASES_BEHIND_UNSUBMITTED_MOST_CODE`]), and, on a device
/// without the attachment feedback loop, the render pass objects ([`RENDER_PASSES_MOST_CODE`]) and
/// the framebuffers ([`FRAMEBUFFERS_MOST_CODE`]); the bytes rt holds in host memory against the
/// guest's limit ([`HOST_BYTES_MOST_CODE`]); the textures ([`TEXTURES_MOST_CODE`]) and those
/// copied over ([`TEXTURES_COPIED_OVER_MOST_CODE`]); the textures' own imports of a dma-buf
/// ([`OVER_IMPORTS_MOST_CODE`]) and the graphics pipeline libraries ([`LIBRARIES_MOST_CODE`]); and
/// the textures that may be reached as rows of their buffer ([`ROWS_VIEWS_MOST_CODE`]).
fn highest_gauges(g: &rt::Gauges) -> [(&'static str, u64); HIGHEST_GAUGES] {
    [
        (PREPROCESS_USED_MOST_CODE, g.preprocess_used_bytes),
        (PREPROCESS_IDLE_MOST_CODE, g.preprocess_idle_bytes),
        (TEXTURE_BLOCK_HELD_MOST_CODE, g.texture_block_held_bytes),
        (PRIVATE_TAKE_MOST_CODE, g.private_take_bytes),
        (PIPELINE_CACHE_MOST_CODE, g.pipeline_cache_bytes),
        (RESOLVE_IMAGES_MOST_CODE, g.resolve_images),
        (RESOLVE_IMAGE_BYTES_MOST_CODE, g.resolve_image_bytes),
        (PLANE_STAND_INS_MOST_CODE, g.plane_stand_ins),
        (PLANE_STAND_IN_BYTES_MOST_CODE, g.plane_stand_in_bytes),
        (YCBCR_FLOAT_IMAGES_MOST_CODE, g.ycbcr_float_images),
        (YCBCR_FLOAT_IMAGE_BYTES_MOST_CODE, g.ycbcr_float_image_bytes),
        (KERNELS_MOST_CODE, g.kernels),
        (KERNEL_ENTRIES_MOST_CODE, g.kernel_entries),
        (KERNEL_VARIANTS_MOST_CODE, g.kernel_variants),
        (LOD_CLAMP_VARIANTS_MOST_CODE, g.lod_clamp_variants),
        (LEVEL_ELEMENTS_MOST_CODE, g.level_elements),
        (MANAGED_OVERS_RELEASED_MOST_CODE, g.managed_overs_released),
        (UNFREED_BYTES_MOST_CODE, g.unfreed_bytes),
        (
            UNSUBMITTED_COMMAND_BUFFERS_MOST_CODE,
            g.unsubmitted_command_buffers,
        ),
        (
            RELEASES_BEHIND_UNSUBMITTED_MOST_CODE,
            g.releases_behind_unsubmitted,
        ),
        (RENDER_PASSES_MOST_CODE, g.render_passes),
        (FRAMEBUFFERS_MOST_CODE, g.framebuffers),
        (HOST_BYTES_MOST_CODE, g.host_bytes),
        (TEXTURES_MOST_CODE, g.textures),
        (TEXTURES_COPIED_OVER_MOST_CODE, g.textures_copied_over),
        (OVER_IMPORTS_MOST_CODE, g.over_imports),
        (LIBRARIES_MOST_CODE, g.libraries),
        (ROWS_VIEWS_MOST_CODE, g.rows_views),
    ]
}

/// Counts the rise of each gauge or maximum of `now` over its highest in `highest` under its
/// code, where it is higher, and keeps it as the highest.
fn raise_to<const N: usize>(highest: &mut [u64; N], now: [(&'static str, u64); N]) {
    for ((code, now), most) in now.into_iter().zip(highest.iter_mut()) {
        if now > *most {
            crate::answer::count_measure_by(code, now - *most);
            *most = now;
        }
    }
}

/// Makes `counters`, those of a device just made, the ones [`fold_metrics`] reads. What the
/// device before it rose by since the last fold is folded first, its maxima and gauges looked at
/// ([`note_highest_metrics`], [`note_gauges`]) and its over-copies' kinds read
/// ([`note_over_copy_kinds`]), so that the counts line keeps its totals after a let-go
/// (`RtPlatform::let_go_of_device`) and adds the new device's.
fn follow(counters: rt::Counters) {
    let mut latest = COUNTERS.lock();
    let mut kinds = Vec::new();
    if let Some((before, folded, read)) = latest.as_mut() {
        let metrics = before.metrics();
        fold(folded, folded_counts(&metrics));
        note_highest_metrics(&metrics);
        note_gauges(&before.gauges());
        kinds = unread_kinds(before, read);
    }
    *latest = Some((counters, [0; FOLDED_METRICS], 0));
    drop(latest);
    note_over_copy_kinds(kinds);
}

/// The over-copies' kinds `counters` names past the first `read` (`rt::Counters::over_copy_kinds`),
/// which a fold has not read, in the order rt first copied them; `read` then counts them too.
fn unread_kinds(counters: &rt::Counters, read: &mut usize) -> Vec<rt::OverCopyKind> {
    let kinds = counters.over_copy_kinds(*read);
    *read += kinds.len();
    kinds
}

/// Logs at info, once a process, each of `kinds`, a device's over-copies' kinds a fold had not
/// read, that the process had not logged ([`first_seen`], [`over_copy_kind_line`]): a diagnostic,
/// which names no guest object, only what rt keeps of the kind.
fn note_over_copy_kinds(kinds: Vec<rt::OverCopyKind>) {
    if kinds.is_empty() {
        return;
    }
    let new = first_seen(&mut OVER_COPY_KINDS_LOGGED.lock(), kinds);
    for kind in new {
        log::info!(target: TARGET, "{}", line_of_kind(&kind));
    }
}

/// `kind`'s line ([`over_copy_kind_line`]).
fn line_of_kind(kind: &rt::OverCopyKind) -> String {
    over_copy_kind_line(
        kind.cause,
        kind.pixel_format,
        [kind.width, kind.height],
        kind.usage,
        kind.bytes_per_row,
    )
}

/// Of `kinds`, in their order, those not in `logged` and not before them in `kinds`, each then
/// added to `logged`.
fn first_seen<K: PartialEq + Copy>(logged: &mut Vec<K>, kinds: Vec<K>) -> Vec<K> {
    let mut new = Vec::new();
    for kind in kinds {
        if !logged.contains(&kind) {
            logged.push(kind);
            new.push(kind);
        }
    }
    new
}

/// The line of an over-copy's kind ([`note_over_copy_kinds`]), by its fields: the cause rt gives
/// it (`rt::OverCause`; a plane layout's with the check that found it, `rt::PlaneLayoutCause`),
/// then the texture's pixel format by its Metal name and value, its width by its height in
/// texels, its usage's bits as its descriptor stated them, and the bytes from one of its rows'
/// start to the next's in the buffer as it was made with them (`bytesPerRow`).
fn over_copy_kind_line(
    cause: rt::OverCause,
    pixel_format: rt::PixelFormat,
    [width, height]: [u32; 2],
    usage: rt::TextureUsage,
    bytes_per_row: u64,
) -> String {
    format!(
        "rt's first over-copy of a kind: cause {cause:?}, pixel format {} ({}), {width} by \
         {height}, usage {:#x}, bytes per row {bytes_per_row}",
        pixel_format.name(),
        pixel_format.as_raw(),
        usage.as_raw()
    )
}

/// The metrics of `m` the counts line carries, each with its code: the over-copy metrics
/// ([`over_copy_counts`]) and the over-copies of a kind rt kept none of by their cause
/// ([`unkept_kind_counts`]), then the command buffers held for room ([`HELD_FOR_ROOM_CODE`]), the
/// cache writes dropped ([`CACHE_WRITES_DROPPED_CODE`]), the cache bytes written
/// ([`CACHE_BYTES_WRITTEN_CODE`]), the translations ([`TRANSLATIONS_CODE`]), the translations
/// loaded ([`TRANSLATIONS_LOADED_CODE`]), the translator's nanoseconds ([`TRANSLATION_NS_CODE`]),
/// the `VkPipeline`s made ([`PIPELINES_CREATED_CODE`]) and the driver's nanoseconds making them
/// ([`PIPELINE_CREATION_NS_CODE`]), its pipeline cache hits ([`PIPELINE_CACHE_HITS_CODE`]) and
/// misses ([`PIPELINE_CACHE_MISSES_CODE`]), the render records read ([`RENDER_RECORDS_READ_CODE`])
/// and stale ([`RENDER_RECORDS_STALE_CODE`]), the render pipelines made with a stage past the
/// kernels' bound ([`RENDER_MAKES_PAST_KERNEL_BOUND_CODE`]), the compute dispatches' first-use
/// waits ([`FIRST_USE_WAITS_CODE`]) and their nanoseconds ([`FIRST_USE_WAIT_NS_CODE`]), the
/// exported blocks whose address went out ([`EXPORTED_BLOCKS_ADDRESSED_CODE`]), the pipeline caches
/// replaced ([`PIPELINE_CACHES_REPLACED_CODE`]) and the cache's writes skipped
/// ([`PIPELINE_CACHE_WRITES_SKIPPED_CODE`]) past its bound, the reaper's looks at the cache skipped
/// ([`PIPELINE_CACHE_LOOKS_SKIPPED_CODE`]), the creations made before the cache's seed
/// ([`CREATIONS_BEFORE_SEED_CODE`]), the dispatches that ran an emulated-SIMD-group module
/// ([`EMULATED_SIMDGROUP_DISPATCHES_CODE`]), the compiled contents a state's make dropped
/// ([`KERNEL_MAKES_DROPPED_CODE`]), the resolves of multisample attachments ([`RESOLVES_CODE`]),
/// the copies out of resolve images ([`RESOLVE_COPIES_CODE`]) and their bytes
/// ([`RESOLVE_COPY_BYTES_CODE`]), the copies into plane stand-ins ([`PLANE_COPIES_IN_CODE`]) and
/// their bytes ([`PLANE_COPY_IN_BYTES_CODE`]) and out of them ([`PLANE_COPIES_OUT_CODE`]) and their
/// bytes ([`PLANE_COPY_OUT_BYTES_CODE`]), the draws into `RGB8_444_2P` textures' images of floats
/// ([`YCBCR_LOAD_DRAWS_CODE`]) and out of them ([`YCBCR_STORE_DRAWS_CODE`]), the whole grids
/// ([`PARTIAL_VARIANT_WHOLE_GRIDS_CODE`]) and the ragged grids
/// ([`PARTIAL_VARIANT_RAGGED_GRIDS_CODE`]) that ran a partial-threadgroups variant, the dispatches
/// that wrote a view through its image's extended storage usage
/// ([`EXTENDED_VIEW_DISPATCHES_CODE`]), the submissions that handed Direct3D 11 planes over
/// ([`D3D11_PLANE_SUBMISSIONS_CODE`]) and those of them that were parts of a group sent member by
/// member ([`D3D11_PLANE_PARTS_CODE`]), the dispatches and draws that pushed a storage texture's
/// level fields ([`LEVEL_FIELD_COMMANDS_CODE`]), the heap textures moved out of the undefined
/// layout ([`HEAP_MOVES_CODE`]), the draws that read an attachment of their own pass through the
/// feedback loop ([`ATTACHMENT_LOOP_READS_CODE`]), those that read one in place on a device without
/// it ([`ATTACHMENT_IN_PLACE_READS_CODE`]) and the in-pass barriers before such reads
/// ([`IN_PASS_BARRIERS_CODE`]), the declared reads of textures made without the usage to be read
/// ([`UNREAD_TEXTURE_DECLARATIONS_CODE`]), the sparse binds of imported dma-bufs
/// ([`SPARSE_BINDS_CODE`]), the copies into attachments' shadows on a device without the loop
/// ([`ATTACHMENT_READ_COPIES_CODE`]) and their bytes
/// ([`ATTACHMENT_READ_COPY_BYTES_CODE`]), the draws of stencil output by bits
/// ([`STENCIL_BIT_DRAWS_CODE`]), the executions of indirect command buffers
/// ([`INDIRECT_EXECUTIONS_CODE`]) and the commands their ranges named
/// ([`INDIRECT_EXECUTION_COMMANDS_CODE`]), the draws and dispatches that may need to test
/// texture buffers for a declared heap alone ([`HEAP_WORD_RUNS_CODE`]) and those that did
/// ([`TESTED_WORD_RUNS_CODE`]), the main pipelines the states' finishes made
/// ([`FINISHED_PIPELINES_CODE`]) and their nanoseconds ([`FINISHED_PIPELINE_NS_CODE`]), the
/// first-use waits for an unfinished main pipeline ([`UNFINISHED_WAITS_CODE`]) and their
/// nanoseconds ([`UNFINISHED_WAIT_NS_CODE`]), the over-copies of a kind rt kept none of
/// ([`OVER_COPIES_UNKEPT_KIND_CODE`]), and the flushes of Shared memory ([`SHARED_FLUSHES_CODE`])
/// and their bytes ([`SHARED_FLUSHED_BYTES_CODE`]), its invalidates ([`SHARED_INVALIDATES_CODE`])
/// and their bytes ([`SHARED_INVALIDATED_BYTES_CODE`]), and those calls that failed
/// ([`SHARED_COHERENCE_FAILURES_CODE`]), and the restoring makes ([`RESTORING_MAKES_CODE`]), their
/// waits for the GPU work already submitted ([`RESTORING_MAKE_DRAIN_NS_CODE`]) and for their
/// restore ([`RESTORING_MAKE_WAIT_NS_CODE`]) in nanoseconds, the submissions those waits began
/// behind ([`RESTORING_MAKE_WAIT_SUBMISSIONS_CODE`]), and the makes whose restore rode uploads of
/// memory another API shares ([`RESTORING_MAKES_SHARED_CODE`]) and their waits' nanoseconds
/// ([`RESTORING_MAKE_SHARED_WAIT_NS_CODE`]), and the allocations made once more after a free of
/// idle memory ([`ALLOCATION_RETRIES_CODE`]) and those of them that the second call made
/// ([`ALLOCATION_RETRIES_MADE_CODE`]), the idle allocations freed by their idle age
/// ([`IDLE_FREES_BY_AGE_CODES`]) and the Private allocations made again within a second of such a
/// free ([`PRIVATE_REMADE_AFTER_FREES_CODE`]), the idle allocations freed by their cause
/// ([`IDLE_FREES_BY_CAUSE_CODES`]), the submit thread's barriers ([`SUBMIT_BARRIERS_CODE`]), the
/// Managed overs' releases that owed a copy back ([`MANAGED_OVER_RELEASES_CODE`]) and the copies
/// back taken for them ([`MANAGED_OVER_RELEASE_COPIES_CODE`]), the images' moves out of their home
/// layout ([`HOME_MOVES_CODE`]), the over-copies' batches ([`OVER_COPY_BATCHES_CODE`]), the
/// textures copied over made ([`TEXTURES_COPIED_OVER_MADE_CODE`]) and gone, by their copies
/// ([`TEXTURES_COPIED_OVER_GONE_CODES`]), the exported surfaces' release waits
/// ([`SURFACE_RELEASE_WAITS_CODE`]) and merged release points ([`SURFACE_RELEASE_MERGES_CODE`]),
/// the `VkPipeline`s linked from graphics pipeline libraries ([`PIPELINES_LINKED_CODE`]) and the
/// libraries made ([`LIBRARIES_MADE_CODE`]), the over-copies' bytes over Shared memory
/// ([`OVER_COPY_BYTES_SHARED_CODE`]) and over Private memory ([`OVER_COPY_BYTES_PRIVATE_CODE`]),
/// the render makes' parts (the module's docs, "Its render makes' parts"), and the command buffers
/// by their wait from commit to scheduling ([`COMMIT_TO_SCHEDULED_CODES`]), the waits' sum
/// ([`COMMIT_TO_SCHEDULED_NS_CODE`]) and the segments held for an event by their hold
/// ([`EVENT_HOLDS_CODES`]), the submissions during frees ([`SUBMISSIONS_DURING_FREES_CODE`]) and
/// their nanoseconds ([`SUBMIT_CALL_NS_DURING_FREES_CODE`]), the tiled textures' fills
/// ([`TILED_FILLS_CODE`]) and their bytes ([`TILED_FILL_BYTES_CODE`]), the over-copies of the
/// copy-ins ([`OVER_COPIES_CAPTURED_CODE`]) and those draws took for rows
/// ([`OVER_COPIES_DRAW_ROWS_CODE`]), the contents lowered for rows ([`ROWS_CONTENTS_CODE`]),
/// their nanoseconds ([`ROWS_CONTENT_NS_CODE`]), those no dispatch runs
/// ([`ROWS_CONTENTS_UNRUN_CODE`]) and the dispatches that reached rows ([`ROWS_DISPATCHES_CODE`])
/// (the module's docs, "Its rows"), the imports held ([`IMPORTS_HELD_CODE`]) and rt's own
/// submissions that settled them ([`IMPORT_SETTLES_CODE`]), and the bytes copied for Managed
/// buffers ([`MANAGED_COPY_BYTES_CODE`]) and for calls ([`BYTES_COPIED_CODE`]).
fn folded_counts(m: &rt::Metrics) -> [(&'static str, u64); FOLDED_METRICS] {
    let over = over_copy_counts(m);
    let unkept = unkept_kind_counts(m);
    let waits = long_waits(&m.commit_to_scheduled);
    let holds = long_waits(&m.event_holds);
    let more = [
        (HELD_FOR_ROOM_CODE, m.held_for_room),
        (CACHE_WRITES_DROPPED_CODE, m.cache_writes_dropped),
        (CACHE_BYTES_WRITTEN_CODE, m.cache_bytes_written),
        (TRANSLATIONS_CODE, m.translations),
        (TRANSLATIONS_LOADED_CODE, m.translations_loaded),
        (TRANSLATION_NS_CODE, m.translation_nanos),
        (CACHE_LOOKUP_NS_CODE, m.cache_lookup_nanos),
        (PIPELINES_CREATED_CODE, m.pipelines_created),
        (PIPELINE_CREATION_NS_CODE, m.pipeline_creation_nanos),
        (PIPELINE_CACHE_HITS_CODE, m.pipeline_cache_hits),
        (PIPELINE_CACHE_MISSES_CODE, m.pipeline_cache_misses),
        (RENDER_RECORDS_READ_CODE, m.render_records_read),
        (RENDER_RECORDS_STALE_CODE, m.render_records_stale),
        (
            RENDER_MAKES_PAST_KERNEL_BOUND_CODE,
            m.render_makes_past_kernel_bound,
        ),
        (FIRST_USE_WAITS_CODE, m.first_use_variant_waits),
        (FIRST_USE_WAIT_NS_CODE, m.first_use_variant_wait_nanos),
        (EXPORTED_BLOCKS_ADDRESSED_CODE, m.exported_blocks_addressed),
        (PIPELINE_CACHES_REPLACED_CODE, m.pipeline_caches_replaced),
        (
            PIPELINE_CACHE_WRITES_SKIPPED_CODE,
            m.pipeline_cache_writes_skipped,
        ),
        (
            PIPELINE_CACHE_LOOKS_SKIPPED_CODE,
            m.pipeline_cache_looks_skipped,
        ),
        (CREATIONS_BEFORE_SEED_CODE, m.creations_before_seed),
        (
            EMULATED_SIMDGROUP_DISPATCHES_CODE,
            m.emulated_simdgroup_dispatches,
        ),
        (KERNEL_MAKES_DROPPED_CODE, m.kernel_makes_dropped),
        (RESOLVES_CODE, m.resolves),
        (RESOLVE_COPIES_CODE, m.resolve_copies),
        (RESOLVE_COPY_BYTES_CODE, m.resolve_copy_bytes),
        (PLANE_COPIES_IN_CODE, m.plane_copies_in),
        (PLANE_COPY_IN_BYTES_CODE, m.plane_copy_in_bytes),
        (PLANE_COPIES_OUT_CODE, m.plane_copies_out),
        (PLANE_COPY_OUT_BYTES_CODE, m.plane_copy_out_bytes),
        (YCBCR_LOAD_DRAWS_CODE, m.ycbcr_load_draws),
        (YCBCR_STORE_DRAWS_CODE, m.ycbcr_store_draws),
        (
            PARTIAL_VARIANT_WHOLE_GRIDS_CODE,
            m.partial_variant_whole_grids,
        ),
        (
            PARTIAL_VARIANT_RAGGED_GRIDS_CODE,
            m.partial_variant_ragged_grids,
        ),
        (EXTENDED_VIEW_DISPATCHES_CODE, m.extended_view_dispatches),
        (D3D11_PLANE_SUBMISSIONS_CODE, m.d3d11_plane_submissions),
        (D3D11_PLANE_PARTS_CODE, m.d3d11_plane_parts),
        (LEVEL_FIELD_COMMANDS_CODE, m.level_field_commands),
        (HEAP_MOVES_CODE, m.heap_moves),
        (ATTACHMENT_LOOP_READS_CODE, m.attachment_loop_reads),
        (ATTACHMENT_IN_PLACE_READS_CODE, m.attachment_in_place_reads),
        (IN_PASS_BARRIERS_CODE, m.in_pass_barriers),
        (
            UNREAD_TEXTURE_DECLARATIONS_CODE,
            m.unread_texture_declarations,
        ),
        (SPARSE_BINDS_CODE, m.sparse_binds),
        (ATTACHMENT_READ_COPIES_CODE, m.attachment_read_copies),
        (
            ATTACHMENT_READ_COPY_BYTES_CODE,
            m.attachment_read_copy_bytes,
        ),
        (
            ATTACHMENT_READ_COPY_OWN_PIXEL_CODE,
            m.attachment_read_copy_bytes_own_pixel,
        ),
        (
            ATTACHMENT_READ_COPY_WHOLE_TEXTURE_CODE,
            m.attachment_read_copy_bytes_whole_texture,
        ),
        (
            ATTACHMENT_READ_COPY_FIRST_IN_PASS_CODE,
            m.attachment_read_copy_bytes_first_in_pass,
        ),
        (
            ATTACHMENT_READ_COPY_AFTER_BARRIER_CODE,
            m.attachment_read_copy_bytes_after_barrier,
        ),
        (
            ATTACHMENT_READ_COPY_BEYOND_HELD_CODE,
            m.attachment_read_copy_bytes_beyond_held,
        ),
        (STENCIL_BIT_DRAWS_CODE, m.stencil_bit_draws),
        (INDIRECT_EXECUTIONS_CODE, m.indirect_executions),
        (
            INDIRECT_EXECUTION_COMMANDS_CODE,
            m.indirect_execution_commands,
        ),
        (HEAP_WORD_RUNS_CODE, m.heap_word_runs),
        (TESTED_WORD_RUNS_CODE, m.tested_word_runs),
        (FINISHED_PIPELINES_CODE, m.finished_pipelines),
        (FINISHED_PIPELINE_NS_CODE, m.finished_pipeline_nanos),
        (UNFINISHED_WAITS_CODE, m.first_use_unfinished_waits),
        (UNFINISHED_WAIT_NS_CODE, m.first_use_unfinished_wait_nanos),
        (OVER_COPIES_UNKEPT_KIND_CODE, m.over_copies_unkept_kind),
        (SHARED_FLUSHES_CODE, m.shared_flushes),
        (SHARED_FLUSHED_BYTES_CODE, m.shared_flushed_bytes),
        (SHARED_INVALIDATES_CODE, m.shared_invalidates),
        (SHARED_INVALIDATED_BYTES_CODE, m.shared_invalidated_bytes),
        (SHARED_COHERENCE_FAILURES_CODE, m.shared_coherence_failures),
        (RESTORING_MAKES_CODE, m.restoring_makes),
        (RESTORING_MAKE_DRAIN_NS_CODE, m.restoring_make_drain_nanos),
        (RESTORING_MAKE_WAIT_NS_CODE, m.restoring_make_wait_nanos),
        (
            RESTORING_MAKE_WAIT_SUBMISSIONS_CODE,
            m.restoring_make_wait_submissions,
        ),
        (RESTORING_MAKES_SHARED_CODE, m.restoring_makes_shared),
        (
            RESTORING_MAKE_SHARED_WAIT_NS_CODE,
            m.restoring_make_shared_wait_nanos,
        ),
        (ALLOCATION_RETRIES_CODE, m.allocation_retries),
        (ALLOCATION_RETRIES_MADE_CODE, m.allocation_retries_made),
        (IDLE_FREES_BY_AGE_CODES[0], m.idle_frees_by_age[0]),
        (IDLE_FREES_BY_AGE_CODES[1], m.idle_frees_by_age[1]),
        (IDLE_FREES_BY_AGE_CODES[2], m.idle_frees_by_age[2]),
        (IDLE_FREES_BY_AGE_CODES[3], m.idle_frees_by_age[3]),
        (IDLE_FREES_BY_AGE_CODES[4], m.idle_frees_by_age[4]),
        (IDLE_FREES_BY_AGE_CODES[5], m.idle_frees_by_age[5]),
        (
            PRIVATE_REMADE_AFTER_FREES_CODE,
            m.private_remade_after_frees,
        ),
        (
            IDLE_FREES_BY_CAUSE_CODES[0],
            m.idle_frees_by_cause.passed_over,
        ),
        (IDLE_FREES_BY_CAUSE_CODES[1], m.idle_frees_by_cause.quiet),
        (
            IDLE_FREES_BY_CAUSE_CODES[2],
            m.idle_frees_by_cause.short_of_memory,
        ),
        (IDLE_FREES_BY_CAUSE_CODES[3], m.idle_frees_by_cause.spilled),
        (
            IDLE_FREES_BY_CAUSE_CODES[4],
            m.idle_frees_by_cause.over_bound,
        ),
        (SUBMIT_BARRIERS_CODE, m.submit_barriers),
        (MANAGED_OVER_RELEASES_CODE, m.managed_over_releases),
        (
            MANAGED_OVER_RELEASE_COPIES_CODE,
            m.managed_over_release_copies,
        ),
        (HOME_MOVES_CODE, m.home_moves),
        (OVER_COPY_BATCHES_CODE, m.over_copy_batches),
        (TEXTURES_COPIED_OVER_MADE_CODE, m.textures_copied_over_made),
        (
            TEXTURES_COPIED_OVER_GONE_CODES[0],
            m.textures_copied_over_gone_copied_at_most_once,
        ),
        (
            TEXTURES_COPIED_OVER_GONE_CODES[1],
            m.textures_copied_over_gone_copied_2_to_10,
        ),
        (
            TEXTURES_COPIED_OVER_GONE_CODES[2],
            m.textures_copied_over_gone_copied_over_10,
        ),
        (SURFACE_RELEASE_WAITS_CODE, m.surface_release_waits),
        (SURFACE_RELEASE_MERGES_CODE, m.surface_release_merges),
        (PIPELINES_LINKED_CODE, m.pipelines_linked),
        (LIBRARIES_MADE_CODE, m.libraries_made),
        (OVER_COPY_BYTES_SHARED_CODE, m.over_copy_bytes_shared),
        (OVER_COPY_BYTES_PRIVATE_CODE, m.over_copy_bytes_private),
        (RENDER_CONTENT_MAKES_CODE, m.render_content_makes),
        (RENDER_CONTENT_MAKE_NS_CODE, m.render_content_make_nanos),
        (FRONT_LIBRARIES_MADE_CODE, m.front_libraries_made),
        (FRONT_LIBRARIES_FOUND_CODE, m.front_libraries_found),
        (FRONT_LIBRARY_NS_CODE, m.front_library_nanos),
        (BACK_LIBRARIES_MADE_CODE, m.back_libraries_made),
        (BACK_LIBRARIES_FOUND_CODE, m.back_libraries_found),
        (BACK_LIBRARY_NS_CODE, m.back_library_nanos),
        (PIPELINE_LINK_NS_CODE, m.pipeline_link_nanos),
        (RENDER_TRANSLATION_NS_CODE, m.render_translation_nanos),
        (FRAGMENT_LOWERINGS_CODE, m.fragment_lowerings),
        (FRAGMENT_LOWERING_NS_CODE, m.fragment_lowering_nanos),
        (COMMIT_TO_SCHEDULED_CODES[0], waits[0]),
        (COMMIT_TO_SCHEDULED_CODES[1], waits[1]),
        (COMMIT_TO_SCHEDULED_CODES[2], waits[2]),
        (COMMIT_TO_SCHEDULED_CODES[3], waits[3]),
        (COMMIT_TO_SCHEDULED_CODES[4], waits[4]),
        (COMMIT_TO_SCHEDULED_CODES[5], waits[5]),
        (COMMIT_TO_SCHEDULED_CODES[6], waits[6]),
        (COMMIT_TO_SCHEDULED_CODES[7], waits[7]),
        (COMMIT_TO_SCHEDULED_CODES[8], waits[8]),
        (COMMIT_TO_SCHEDULED_NS_CODE, m.commit_to_scheduled_nanos),
        (EVENT_HOLDS_CODES[0], holds[0]),
        (EVENT_HOLDS_CODES[1], holds[1]),
        (EVENT_HOLDS_CODES[2], holds[2]),
        (EVENT_HOLDS_CODES[3], holds[3]),
        (EVENT_HOLDS_CODES[4], holds[4]),
        (EVENT_HOLDS_CODES[5], holds[5]),
        (EVENT_HOLDS_CODES[6], holds[6]),
        (EVENT_HOLDS_CODES[7], holds[7]),
        (EVENT_HOLDS_CODES[8], holds[8]),
        (SUBMISSIONS_DURING_FREES_CODE, m.submissions_during_frees),
        (
            SUBMIT_CALL_NS_DURING_FREES_CODE,
            m.submit_call_nanos_during_frees,
        ),
        (TILED_FILLS_CODE, m.tiled_fills),
        (TILED_FILL_BYTES_CODE, m.tiled_fill_bytes),
        (OVER_COPIES_CAPTURED_CODE, m.over_copies_captured),
        (OVER_COPIES_DRAW_ROWS_CODE, m.over_copies_draw_rows),
        (ROWS_CONTENTS_CODE, m.rows_contents),
        (ROWS_CONTENT_NS_CODE, m.rows_content_nanos),
        (ROWS_CONTENTS_UNRUN_CODE, m.rows_contents_unrun),
        (ROWS_DISPATCHES_CODE, m.rows_dispatches),
        (IMPORTS_HELD_CODE, m.imports_held),
        (IMPORT_SETTLES_CODE, m.import_settles),
        (MANAGED_COPY_BYTES_CODE, m.managed_bytes_captured),
        (BYTES_COPIED_CODE, m.bytes_copied),
    ];
    std::array::from_fn(|i| match i.checked_sub(OVER_COPY_METRICS) {
        None => over[i],
        Some(at) => match at.checked_sub(UNKEPT_KIND_METRICS) {
            None => unkept[at],
            Some(at) => more[at],
        },
    })
}

/// rt's stage histogram `buckets` (bucket 0 under 2 us, bucket `i` from 2^i us to under
/// 2^(i+1) us, the last from 2^22 us) as the counts line carries it, in
/// [`COMMIT_TO_SCHEDULED_CODES`]' order: the buckets under [`LONG_WAIT_BUCKET`] summed, then each
/// bucket from it on (the module's docs, "Its command buffers' waits to their scheduling").
fn long_waits(buckets: &[u64; 23]) -> [u64; 9] {
    std::array::from_fn(|at| match at {
        0 => buckets[..LONG_WAIT_BUCKET].iter().sum(),
        at => buckets[LONG_WAIT_BUCKET + at - 1],
    })
}

/// The over-copies of a kind rt kept none of ([`OVER_COPIES_UNKEPT_KIND_CODE`]) by their cause,
/// each with its code: `rt-over-copies-unkept-kind-` and the cause as [`over_copy_counts`] names
/// it, the count rt's field of it.
fn unkept_kind_counts(m: &rt::Metrics) -> [(&'static str, u64); UNKEPT_KIND_METRICS] {
    macro_rules! by_cause {
        ($($cause:literal $unkept:ident),* $(,)?) => {
            [$((concat!("rt-over-copies-unkept-kind-", $cause), m.$unkept),)*]
        };
    }
    by_cause!(
        "host-memory" over_copies_unkept_kind_host_memory,
        "host-memory-restore" over_copies_unkept_kind_host_memory_restore,
        "dma-buf" over_copies_unkept_kind_dma_buf,
        "dma-bufs" over_copies_unkept_kind_dma_bufs,
        "dedicated" over_copies_unkept_kind_dedicated,
        "surface" over_copies_unkept_kind_surface,
        "spilled" over_copies_unkept_kind_spilled,
        "linear" over_copies_unkept_kind_linear,
        "linear-features" over_copies_unkept_kind_linear_features,
        "pitch" over_copies_unkept_kind_pitch,
        "render-reach" over_copies_unkept_kind_render_reach,
        "alignment" over_copies_unkept_kind_alignment,
        "image-memory" over_copies_unkept_kind_image_memory,
        "view-storage" over_copies_unkept_kind_view_storage,
        "plane-layout" over_copies_unkept_kind_plane_layout,
        "allocations" over_copies_unkept_kind_allocations,
    )
}

/// The over-copy metrics of `m`, each with its code (the module's docs): the over-copies and
/// their bytes, those over an imported block, then each cause's copies and their bytes, the code
/// named for rt's field.
pub(super) fn over_copy_counts(m: &rt::Metrics) -> [(&'static str, u64); OVER_COPY_METRICS] {
    macro_rules! by_cause {
        ($($cause:literal $copies:ident $bytes:ident),* $(,)?) => {
            [
                (OVER_COPIES_CODE, m.over_copies),
                (OVER_COPY_BYTES_CODE, m.over_copy_bytes),
                (OVER_COPIES_IMPORTED_CODE, m.over_copies_imported),
                (OVER_COPY_BYTES_IMPORTED_CODE, m.over_copy_bytes_imported),
                $(
                    (concat!("rt-over-copies-", $cause), m.$copies),
                    (concat!("rt-over-copy-bytes-", $cause), m.$bytes),
                )*
            ]
        };
    }
    by_cause!(
        "host-memory" over_copies_host_memory over_copy_bytes_host_memory,
        "host-memory-restore" over_copies_host_memory_restore over_copy_bytes_host_memory_restore,
        "dma-buf" over_copies_dma_buf over_copy_bytes_dma_buf,
        "dma-bufs" over_copies_dma_bufs over_copy_bytes_dma_bufs,
        "dedicated" over_copies_dedicated over_copy_bytes_dedicated,
        "surface" over_copies_surface over_copy_bytes_surface,
        "spilled" over_copies_spilled over_copy_bytes_spilled,
        "linear" over_copies_linear over_copy_bytes_linear,
        "linear-features" over_copies_linear_features over_copy_bytes_linear_features,
        "pitch" over_copies_pitch over_copy_bytes_pitch,
        "render-reach" over_copies_render_reach over_copy_bytes_render_reach,
        "alignment" over_copies_alignment over_copy_bytes_alignment,
        "image-memory" over_copies_image_memory over_copy_bytes_image_memory,
        "view-storage" over_copies_view_storage over_copy_bytes_view_storage,
        "plane-layout" over_copies_plane_layout over_copy_bytes_plane_layout,
        "allocations" over_copies_allocations over_copy_bytes_allocations,
    )
}

/// The over-copy metrics of the process's device now, each with its code as the counts line
/// names it ([`over_copy_counts`]): a diagnostic's read, which folds nothing into the counts
/// (`reims-vgpu`'s line of the copies so far, `graphics::copy_counts`); `None` before a device
/// is made.
pub fn over_copy_counts_now() -> Option<Vec<(&'static str, u64)>> {
    metrics().map(|m| over_copy_counts(&m).to_vec())
}

/// The line of each kind of over-copy of the process's device so far, as the log has it
/// ([`over_copy_kind_line`]), in the order rt first copied them, for a test that holds what was
/// copied and why; `None` before a device is made.
#[cfg(any(test, feature = "testkit"))]
pub fn over_copy_kinds_now() -> Option<Vec<String>> {
    let latest = COUNTERS.lock();
    let (counters, ..) = latest.as_ref()?;
    Some((counters.over_copy_kinds(0).iter().map(line_of_kind)).collect())
}

/// rt's metrics of the process's device now (`super::diag`); `None` before it is made.
pub(super) fn metrics() -> Option<rt::Metrics> {
    (COUNTERS.lock().as_ref()).map(|(counters, ..)| counters.metrics())
}

/// rt's gauges of the process's device now (`super::diag`); `None` before it is made.
pub(super) fn gauges() -> Option<rt::Gauges> {
    (COUNTERS.lock().as_ref()).map(|(counters, ..)| counters.gauges())
}

/// The process's device's live `VkDeviceMemory` allocations now (rt's `Gauges::blocks`): a
/// diagnostic's read, by reims-vgpu's trip line; `None` before the device is made.
pub fn live_blocks_now() -> Option<u64> {
    gauges().map(|g| g.blocks)
}

/// rt's last ended makes of compute kernels' pipelines for a dispatch's variant, of the process's
/// device, oldest first (`rt::Counters::variant_makes`, `super::overlap`); `None` before it is
/// made.
pub(super) fn variant_makes() -> Option<Vec<rt::VariantMake>> {
    (COUNTERS.lock().as_ref()).map(|(counters, ..)| counters.variant_makes(0))
}

/// The metrics of [`folded_counts`] that count a degradation, a way rt took instead of the one
/// Metal takes or a failure it went on past, beside the over-copies ([`degrades`]); every other
/// one is a measure of the work done.
const DEGRADING: [&str; 17] = [
    HELD_FOR_ROOM_CODE,
    CACHE_WRITES_DROPPED_CODE,
    RENDER_RECORDS_STALE_CODE,
    RENDER_MAKES_PAST_KERNEL_BOUND_CODE,
    PIPELINE_CACHES_REPLACED_CODE,
    PIPELINE_CACHE_WRITES_SKIPPED_CODE,
    CREATIONS_BEFORE_SEED_CODE,
    EMULATED_SIMDGROUP_DISPATCHES_CODE,
    RESOLVE_COPIES_CODE,
    PLANE_COPIES_IN_CODE,
    PLANE_COPIES_OUT_CODE,
    UNREAD_TEXTURE_DECLARATIONS_CODE,
    ATTACHMENT_READ_COPIES_CODE,
    STENCIL_BIT_DRAWS_CODE,
    SHARED_COHERENCE_FAILURES_CODE,
    ALLOCATION_RETRIES_CODE,
    OVER_COPIES_UNKEPT_KIND_CODE,
];

/// Whether the metric of the code `code`, one of [`folded_counts`]' at `at`, counts a degradation:
/// an over-copy by its cause ([`over_copy_counts`], whose copies and bytes alternate), or one of
/// [`DEGRADING`].
fn degrades(at: usize, code: &str) -> bool {
    match at {
        0..OVER_COPY_METRICS => at.is_multiple_of(2),
        _ => DEGRADING.contains(&code),
    }
}

/// Counts the rise of each metric of `now` ([`folded_counts`]) over `folded` under its code, a
/// degradation or a measure ([`degrades`]), and keeps `now` as folded.
fn fold(folded: &mut [u64; FOLDED_METRICS], now: [(&'static str, u64); FOLDED_METRICS]) {
    for (at, ((code, now), was)) in now.into_iter().zip(folded.iter_mut()).enumerate() {
        let rise = now.saturating_sub(*was);
        match degrades(at, code) {
            true => crate::answer::count_kind_by(code, rise),
            false => crate::answer::count_measure_by(code, rise),
        }
        *was = now;
    }
}

/// The rt device's cache directory in the user's cache directory, beside the library's own
/// (`crate::os::cache_directory`), which it shares nothing with: rt keeps its lowered functions
/// and its pipeline caches there, within [`SHADER_CACHE_CAPACITY`].
#[cfg(not(any(test, feature = "testkit")))]
const CACHE: &str = "reims-vgpu-rt";

/// A test build's rt cache directory, the tests' own: a test of what a device compiles runs on an
/// empty one as on a full one, and the tests write nothing into the one the library's hosts share.
#[cfg(any(test, feature = "testkit"))]
const CACHE: &str = "reims-vgpu-rt-tests";

/// The most bytes [`CACHE`] holds, 25 GiB. A macOS 26 guest's built-in apps, each launched once,
/// need more than 1 GiB of translations and driver records on an RTX 5080 laptop. An entry dropped
/// past the capacity is compiled again at the next boot that draws with it.
#[cfg(not(any(test, feature = "testkit")))]
pub(crate) const SHADER_CACHE_CAPACITY: u64 = 25 << 30;

/// A test build's capacity, 1 GiB: its directory holds what the tests compile and nothing a
/// guest's boot reuses, so it is kept small on disk.
#[cfg(any(test, feature = "testkit"))]
pub(crate) const SHADER_CACHE_CAPACITY: u64 = 1 << 30;

/// `id<MTLDevice>` on metal2vulkan-runtime: rt's device and what the platform read of it.
pub struct RtDevice {
    /// rt's device.
    rt: rt::Device,
    /// What its answers depend on.
    facts: Facts,
    /// Its capabilities, read as it was made.
    caps: Arc<DeviceCaps>,
    /// The texture indices its textures the guest does not place take (`super::texture`).
    indices: OwnIndices,
    /// The sampler indices its sampler states the guest does not place take (`super::state`), and
    /// its pipeline states' samplers (`super::pipeline`).
    sampler_indices: OwnIndices,
    /// The sampler indices its pipeline states' samplers hold.
    numbering: Numbering,
    /// The platform's shaders as its library, read at the first ask (`super::library`).
    shaders: OnceLock<RtObj<RtLibrary>>,
    /// The blocks it knows by address, which pinned buffers and heaps inside them are ranges of.
    known: KnownBlocks,
    /// The instance it was made on, whose surfaces its windows' swapchains present to.
    instance: rt::Instance,
    /// Its DRM nodes, where it lists `VK_EXT_physical_device_drm`.
    drm: Option<crate::device_choice::DrmNodes>,
    /// Whether it enabled present fences' extension (the module's docs).
    present_fences: bool,
    /// Where its GPU lies on the host.
    host_gpu: HostGpu,
    /// Its loss as its command buffers see it (`super::command`'s docs, "What a completed handler
    /// learns" and "A lost device's line").
    loss: Arc<DeviceLoss>,
    /// The fills of the stages rt refuses for a compile not in its store (`super::stage`), which
    /// its encoders' dispatches wait for.
    stage_fills: Arc<StageFills<StageKey>>,
}

/// Where a device's GPU lies on the host, as Vulkan answers it, which the host's video opens its
/// APIs at: CUDA by the PCI address, VA-API on the render node, and on Windows on the DXGI adapter
/// of the LUID.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostGpu {
    /// Its PCI domain, bus, device and function (`VK_EXT_pci_bus_info`); `None` where the device
    /// does not list the extension.
    pub pci: Option<(u32, u32, u32, u32)>,
    /// Its render node's major and minor numbers (`VK_EXT_physical_device_drm`); `None` where the
    /// device does not list the extension or has no render node.
    pub render: Option<(u32, u32)>,
    /// Its DXGI adapter's LUID (`VkPhysicalDeviceIDProperties::deviceLUID`); `None` where the
    /// device says it has no valid one, as off Windows.
    pub luid: Option<[u8; vk::LUID_SIZE]>,
}

impl RtDevice {
    /// rt's device.
    pub fn rt(&self) -> &rt::Device {
        &self.rt
    }

    /// What the platform read of it.
    pub fn facts(&self) -> &Facts {
        &self.facts
    }

    /// The texture indices of the platform's own.
    pub fn indices(&self) -> &OwnIndices {
        &self.indices
    }

    /// The sampler indices of the platform's own.
    pub fn sampler_indices(&self) -> &OwnIndices {
        &self.sampler_indices
    }

    /// The sampler indices its pipeline states' samplers hold.
    pub fn numbering(&self) -> &Numbering {
        &self.numbering
    }

    /// Its loss as its command buffers see it (`super::command`'s docs, "What a completed handler
    /// learns" and "A lost device's line"), which each of them keeps.
    pub fn loss(&self) -> &Arc<DeviceLoss> {
        &self.loss
    }

    /// The fills of the stages rt refuses for a compile not in its store (`super::stage`).
    pub fn stage_fills(&self) -> &Arc<StageFills<StageKey>> {
        &self.stage_fills
    }

    /// Its history of released ranges (`super::fault`), which the tables' objects record their
    /// releases in as they go.
    pub fn releases(&self) -> &super::fault::Releases {
        self.loss.watch().releases()
    }

    /// Walks `tables`, a decoder's, at its loss too, placing the loss's fault among their live
    /// objects (`super::fault`).
    pub fn watch_faults(&self, tables: Arc<dyn super::fault::LiveObjects>) {
        self.loss.watch().watch(tables);
    }

    /// Whether it is lost, which nothing makes again: rt's `Device::loss` names a cause. rt sets
    /// it at its own Vulkan call that meets the loss, before any of its command buffers ends with
    /// the device lost, and a window's swapchain reports a loss its own call meets first
    /// (`super::swapchain`'s docs, "A lost device"). A window's swapchain makes no Vulkan call on
    /// it from then on but its end's destroys.
    pub fn is_lost(&self) -> bool {
        self.rt.loss().is_some()
    }

    /// The blocks it knows by address (`super::buffer`'s docs, "A pinned address"): the graphics
    /// lane keeps a clone, the same set, to know and forget its blocks in.
    pub fn known_blocks(&self) -> &KnownBlocks {
        &self.known
    }

    /// The instance it was made on.
    pub fn instance(&self) -> &rt::Instance {
        &self.instance
    }

    /// Whether DRM node `node` (major, minor) is one of this GPU's: `None` where the device lists
    /// no DRM nodes.
    pub fn composited_here(&self, node: (u32, u32)) -> Option<bool> {
        self.drm.map(|drm| drm.names(node))
    }

    /// Whether each present can signal a fence of its own (`swapchainMaintenance1`).
    pub fn has_present_fences(&self) -> bool {
        self.present_fences
    }

    /// Where its GPU lies on the host.
    pub fn host_gpu(&self) -> HostGpu {
        self.host_gpu
    }
}

/// Why the platform has no device.
#[derive(Debug)]
pub enum Unopened {
    /// rt refused a call making it.
    Rt(rt::Error),
    /// No physical device meets rt's floor: why each listed one does not, or that none is listed.
    NoDevice(String),
}

impl Unopened {
    /// Counts the refusal at `sel` ([`super::unbuilt::rt_refused_create`]); its kind.
    pub fn refuse(&self, sel: &'static str) -> RtRefusal {
        match self {
            Unopened::Rt(error) => rt_refused_create(sel, error),
            Unopened::NoDevice(why) => {
                crate::core::platform::device::note_relayed_gap();
                refused_as(sel, RtRefusal::NoDevice, why);
                RtRefusal::NoDevice
            }
        }
    }
}

impl From<rt::Error> for Unopened {
    fn from(error: rt::Error) -> Unopened {
        Unopened::Rt(error)
    }
}

/// The option, off by default, with which Honeykrisp, Mesa's Vulkan driver for Apple's GPUs,
/// reports `vertexPipelineStoresAndAtomics`, a feature of rt's floor. Mesa reads its drivers'
/// options from the environment too, by their names (read from Mesa 26.2.7's code,
/// `hk_drirc_gen.py`, `hk_get_device_features` and `driParseOptionInfo`). On an M1 Pro
/// `vulkaninfo` gives the feature false, and true with this set (measured by a contributor on
/// Mesa 26.2.7, 2026-11-24). reims-ctl gives it to every QEMU on arm64 Linux; the line is for one
/// started otherwise.
const HONEYKRISP_VERTEX_STORES: &str = "hk_enable_vertex_pipeline_stores_atomics=true";

/// Why the listed device `name`, which `driver` drives, is not a candidate ([`open`]): rt's
/// refusal, and where Honeykrisp lacks `vertexPipelineStoresAndAtomics`, the option that turns it
/// on ([`HONEYKRISP_VERTEX_STORES`]). The driver words the line alone: rt's floor has decided.
fn below_floor_line(name: &str, driver: vk::DriverId, below: &rt::floor::BelowFloor) -> String {
    let vertex_stores = |item: &rt::floor::Missing| {
        matches!(item, rt::floor::Missing::Feature { member, .. }
            if member == "vertexPipelineStoresAndAtomics")
    };
    // ash 0.38 names Honeykrisp's ID (26) MESA_AGXV; later Vulkan headers, MESA_HONEYKRISP.
    if driver == vk::DriverId::MESA_AGXV && below.missing.iter().any(vertex_stores) {
        return format!(
            "{name}: {below}. Its driver, Honeykrisp, has vertexPipelineStoresAndAtomics once \
             {HONEYKRISP_VERTEX_STORES} is in QEMU's environment"
        );
    }
    format!("{name}: {below}")
}

/// Makes the process's rt device (the module's docs), on a host of pages of `page_size` bytes,
/// holding at most `host_memory_limit` bytes of the host's memory for the guest at once (rt's
/// `DeviceOptions::host_memory_limit`: its pool's Shared allocations and Private memory spilled out
/// of the Private memory type; `None`, no limit), and logs it, then the answers rt chose its forms
/// on there ([`RtForms`]), then, at warn, the library's build and the device's Shared memory type
/// ([`BuildLine`]).
pub fn open(page_size: u64, host_memory_limit: Option<u64>) -> Result<RtObj<RtDevice>, Unopened> {
    let instance = crate::os::rt_instance(&crate::os::rt_instance_extensions())?;
    let listed = instance.physical_devices()?;
    let (_, raw) = instance.raw();
    let mut below = Vec::new();
    let mut candidates = Vec::new();
    for physical in listed {
        // SAFETY: the instance listed the device and is alive.
        let properties = unsafe { raw.get_physical_device_properties(physical.raw()) };
        let name = (properties.device_name_as_c_str())
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        match physical.check() {
            Ok(floor) => candidates.push((physical, floor)),
            Err(why) => {
                let mut driver = vk::PhysicalDeviceDriverProperties::default();
                let mut asked = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
                // SAFETY: as above; rt's instance is at Vulkan 1.3, where `properties2` is core,
                // and a device below Vulkan 1.2 leaves the driver's structure as it is.
                unsafe { raw.get_physical_device_properties2(physical.raw(), &mut asked) };
                below.push(below_floor_line(&name, driver.driver_id, &why));
            }
        }
    }
    for line in &below {
        log::info!(target: TARGET, "not a candidate for the rt platform's device: {line}");
    }
    let seen: Vec<crate::device_choice::Seen> = (candidates.iter())
        .map(|(physical, _)| {
            // SAFETY: the instance listed the device and is alive.
            let names = unsafe { raw.enumerate_device_extension_properties(physical.raw()) }
                .unwrap_or_default();
            let lists = |name: &std::ffi::CStr| {
                (names.iter()).any(|p| p.extension_name_as_c_str() == Ok(name))
            };
            let drm = lists(ash::ext::physical_device_drm::NAME);
            let pci = lists(ash::ext::pci_bus_info::NAME);
            // The one device extension a display's window takes here, which rt's floor takes
            // too (the module's docs, "Its window system").
            let window_lacks = [ash::khr::swapchain::NAME]
                .into_iter()
                .filter(|&name| !lists(name))
                .collect();
            // SAFETY: as above; rt's instance is at Vulkan 1.3, where `properties2` is core.
            unsafe { crate::os::seen(raw, physical.raw(), true, drm, pci, window_lacks) }
        })
        .collect();
    let Some(at) = crate::device_choice::chosen(&seen) else {
        return Err(Unopened::NoDevice(if below.is_empty() {
            "the loader lists no physical device".to_owned()
        } else {
            below.join("; ")
        }));
    };
    let drm = seen.get(at).and_then(|s| s.drm);
    let luid = candidates.get(at).and_then(|(physical, _)| {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut asked = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // SAFETY: the instance listed the device and is alive; rt's instance is at Vulkan 1.3,
        // where the structure is core.
        unsafe { raw.get_physical_device_properties2(physical.raw(), &mut asked) };
        (id.device_luid_valid == vk::TRUE).then_some(id.device_luid)
    });
    let host_gpu = seen.get(at).map_or_else(HostGpu::default, |seen| HostGpu {
        pci: seen.pci,
        render: seen.drm.and_then(|nodes| nodes.render),
        luid,
    });
    let (Some((physical, floor)), Some(uuid)) =
        (candidates.get(at), seen.get(at).and_then(|s| s.uuid))
    else {
        return Err(Unopened::NoDevice(
            "the chosen device has no device UUID".to_owned(),
        ));
    };
    let (mut options, fences) = shared_options(&instance, physical);
    // rt's pool allocations, noted as rt maps them and forgotten as it unmaps them, among which a
    // lost device's fault is placed (`super::fault`).
    let allocations = Arc::new(super::fault::Allocations::default());
    options.block_mappings = Some(Arc::clone(&allocations) as Arc<dyn rt::BlockMappings>);
    options.pipeline_cache_dir = crate::os::user_cache_directory().map(|dir| dir.join(CACHE));
    options.pipeline_cache_cap = Some(SHADER_CACHE_CAPACITY);
    // The guest's RAM, where a graphics device stated it (`RtPlatform::set_host_memory_limit`):
    // the VM's device alone holds the guest's memory, so `shared_options`, which the stage
    // helper's device takes too, leaves it out.
    options.host_memory_limit = host_memory_limit;
    let device = rt::Device::new(physical, options)?;
    // Where it binds no several dma-bufs behind one buffer, a view more than one holds is mapped
    // from its files from the first (`buffer`'s docs, "Pages no pin takes").
    #[cfg(target_os = "linux")]
    crate::os::learn_dma_buf_granule(device.dma_buf_granule());
    let present_fences =
        fences.is_some_and(|name| (device.extensions().iter()).any(|n| n.as_c_str() == name));
    // The process's latest device (the module's docs), the one before it folded first.
    follow(device.counters());
    // Its gauges in the log, where the log asks for them (`super::gauge_log`).
    super::gauge_log::start();
    let mut facts = facts(&device, floor, &uuid, page_size);
    let driver = {
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut asked = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // SAFETY: the instance listed the device and is alive; rt's instance is at Vulkan 1.3,
        // where the structure is core.
        unsafe { raw.get_physical_device_properties2(physical.raw(), &mut asked) };
        let text = |name: Result<&std::ffi::CStr, _>| {
            name.map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default()
        };
        let name = text(driver.driver_name_as_c_str());
        let info = text(driver.driver_info_as_c_str());
        let both = format!("{name} {info}");
        facts.driver = if info.is_empty() { name } else { info };
        both
    };
    // The alignment of rt's buffers on the device, as Vulkan's memory requirements answered it
    // (rt's `Device::buffer_alignment`), so a user's log shows it.
    log::info!(
        target: TARGET,
        "the rt platform's device: {} ({:04x}:{:04x}), driver {driver}, registry ID {:#x}; \
         instance extensions {:?}; device extensions {:?}; present fences: {present_fences}; \
         buffer alignment {}",
        facts.name,
        facts.vendor_id,
        facts.device_id,
        facts.registry_id,
        instance.extensions(),
        device.extensions(),
        device.buffer_alignment()
    );
    log::info!(
        target: TARGET,
        "{}",
        RtForms::of(floor, &device, facts.unified_memory)
    );
    if log::log_enabled!(target: ALIGNMENTS_TARGET, log::Level::Debug) {
        let linear: Vec<(u64, Option<u64>)> = (SDK_PIXEL_FORMATS.iter())
            .map(|&format| (format, linear_alignment(&device, format)))
            .collect();
        let (largest, row) = (facts.linear_alignment_largest, facts.linear_alignment_bgra8);
        log::debug!(
            target: ALIGNMENTS_TARGET,
            "{}",
            alignments_line(&linear, largest, row.unwrap_or(0))
        );
    }
    // The driver's answers to a video plane's import queries, for the diagnostic lines
    // (`super::d3d11_surface`, "The import's answers").
    #[cfg(windows)]
    super::d3d11_surface::note_import_answers(raw, physical.raw(), floor);
    let shared = device.memory_types().shared;
    // SAFETY: the instance listed the device and is alive.
    let types = unsafe { raw.get_physical_device_memory_properties(physical.raw()) };
    let shared_flags =
        (types.memory_types_as_slice().get(shared as usize)).map(|t| t.property_flags);
    log::warn!(
        target: TARGET,
        "{}",
        BuildLine {
            commit: crate::stamp::commit(),
            pin: metal2vulkan_pin(),
            shared,
            shared_flags,
        }
    );
    let caps = answers::caps(&facts);
    let gpu = format!(
        "{} ({:04x}:{:04x})",
        facts.name, facts.vendor_id, facts.device_id
    );
    let known = KnownBlocks::default();
    // rt's record of the last command buffers, which a loss's lines read from the device where
    // rt read no report of the fault (`super::fault`).
    let recorded = device.clone();
    let recent = move || {
        (recorded.recent_command_buffers().iter())
            .map(super::fault::Recent::from)
            .collect()
    };
    let watch = super::fault::FaultWatch::new(allocations, known.clone(), recent);
    let loss = Arc::new(DeviceLoss::watching(gpu, watch).on_adapter(host_gpu.luid));
    let order = || Arc::clone(loss.flights());
    let stage_fills = Arc::new(super::stage::fills(device.clone(), uuid));
    Ok(RtObj::new(RtDevice {
        rt: device,
        facts,
        caps,
        indices: OwnIndices::new(rt::IndexClass::Texture, order()),
        sampler_indices: OwnIndices::new(rt::IndexClass::Sampler, order()),
        numbering: Numbering::default(),
        shaders: OnceLock::new(),
        known,
        instance,
        drm,
        present_fences,
        host_gpu,
        loss,
        stage_fills,
    }))
}

/// The answers on which rt chose between its forms on a device, which [`open`] logs after the
/// device's line, so that a log tells which form a refusal met: `rt capabilities: <field>
/// <value>, …; profile: max_compute_shared_memory_size <bytes>, push_window <bytes>, subgroups
/// <its Debug>; unified_memory <bool>; driver_bugs [<bug>, …]`. A diagnostic: the guest sees
/// nothing of it.
struct RtForms<'a> {
    /// rt's floor answers (`PhysicalDevice::check`), each by its field's name: among them
    /// `feedback_loop`, the attachment feedback loop, `tile_image_color_read`, coherent
    /// tile-image colour reads, under which a fragment function's read of its own colour
    /// attachment reads its tile image in place (rt's `UndefinedFetchInHelpers` note),
    /// `unified_layouts`, under which every image's home is the general layout,
    /// `pipeline_libraries`, under which each render content's `VkPipeline`s are links of its
    /// graphics pipeline libraries, and `raster_order`, under which a device without the
    /// feedback loop orders a subpass's reads of its own colours as input attachments within a
    /// draw.
    floor: [(&'static str, bool); 14],
    /// The translator's profile's `limits().max_compute_shared_memory_size`.
    max_compute_shared_memory_size: u32,
    /// The profile's `push_window()`.
    push_window: u32,
    /// The profile's `subgroups()`.
    subgroups: &'a dyn std::fmt::Debug,
    /// rt's `has_unified_memory()`.
    unified_memory: bool,
    /// rt's floor's `driver_bugs`, the rows of its driver-bug table that apply to the device's
    /// driver: empty on most devices.
    driver_bugs: &'a [rt::floor::DriverBug],
}

impl<'a> RtForms<'a> {
    /// The answers of `device`, of rt's floor answers `floor`, whose `has_unified_memory()` is
    /// `unified_memory`: read from what rt keeps, with no call into the driver.
    fn of(
        floor: &'a rt::floor::Capabilities,
        device: &'a rt::Device,
        unified_memory: bool,
    ) -> Self {
        // Each name is its field's, so the line says the name rt's code reads.
        macro_rules! named {
            ($($field:ident),*) => { [$((stringify!($field), floor.$field)),*] };
        }
        let profile = device.translator().profile();
        RtForms {
            floor: named!(
                float16,
                storage_read_without_format,
                buffer_int64_atomics,
                shared_int64_atomics,
                float64,
                maximal_reconvergence,
                subgroup_uniform_control_flow,
                texel_offset_operand,
                attachment_reads,
                feedback_loop,
                tile_image_color_read,
                unified_layouts,
                pipeline_libraries,
                raster_order
            ),
            max_compute_shared_memory_size: profile.limits().max_compute_shared_memory_size,
            push_window: profile.push_window(),
            subgroups: profile.subgroups(),
            unified_memory,
            driver_bugs: &floor.driver_bugs,
        }
    }
}

impl std::fmt::Display for RtForms<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("rt capabilities: ")?;
        for (at, (name, value)) in self.floor.iter().enumerate() {
            let comma = if at == 0 { "" } else { ", " };
            write!(f, "{comma}{name} {value}")?;
        }
        write!(
            f,
            "; profile: max_compute_shared_memory_size {}, push_window {}, subgroups {:?}; \
             unified_memory {}; driver_bugs {:?}",
            self.max_compute_shared_memory_size,
            self.push_window,
            self.subgroups,
            self.unified_memory,
            self.driver_bugs
        )
    }
}

/// The workspace's manifest, whose `metal2vulkan-runtime` dependency names the metal2vulkan
/// commit the library is built on ([`metal2vulkan_pin`]).
const MANIFEST: &str = include_str!("../../../../Cargo.toml");

/// The metal2vulkan commit the library is built on: the `rev` the workspace's `Cargo.toml` names
/// for `metal2vulkan-runtime`, or `unknown` where it names none.
pub(crate) fn metal2vulkan_pin() -> &'static str {
    pin_in(MANIFEST).unwrap_or("unknown")
}

/// The `rev` of `manifest`'s `metal2vulkan-runtime` dependency line, where it names one.
fn pin_in(manifest: &str) -> Option<&str> {
    let line = (manifest.lines()).find(|l| l.starts_with("metal2vulkan-runtime = "))?;
    let (_, rev) = line.split_once("rev = \"")?;
    rev.split_once('"').map(|(rev, _)| rev)
}

/// The line [`open`] logs at warn once its device is made, so that a user's log at the level
/// reims-ctl writes by default, warn, says what ran: `reims-vgpu <commit> on metal2vulkan <pin>;
/// rt's Shared memory: type <index>, <its property flags>` ([`memory_flags`]). The commit is
/// `crate::stamp::commit` (`unknown` but where the C API stamped it), the pin
/// [`metal2vulkan_pin`]'s, and the type rt's `Device::memory_types().shared`, with the flags
/// Vulkan's memory properties give it (`unlisted` where they list no such type). The log writes a
/// warn line once per kind (`crate::core::logging`), so a later device in the same process, one
/// made after the release of the last graphics device let go of the first, writes it at debug. A
/// diagnostic: the guest sees nothing of it.
struct BuildLine {
    /// The library's commit.
    commit: &'static str,
    /// The metal2vulkan commit it is built on.
    pin: &'static str,
    /// rt's Shared memory type, its index among the device's memory types.
    shared: u32,
    /// That type's property flags, where Vulkan lists it.
    shared_flags: Option<vk::MemoryPropertyFlags>,
}

impl std::fmt::Display for BuildLine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "reims-vgpu {} on metal2vulkan {}; rt's Shared memory: type {}, ",
            self.commit, self.pin, self.shared
        )?;
        match self.shared_flags {
            Some(flags) => f.write_str(&memory_flags(flags)),
            None => f.write_str("unlisted"),
        }
    }
}

/// The memory property flags Vulkan names, each in `flags` by its name (`HOST_VISIBLE`), in the
/// order of their bits.
const MEMORY_FLAGS: [(vk::MemoryPropertyFlags, &str); 9] = {
    use vk::MemoryPropertyFlags as F;
    [
        (F::DEVICE_LOCAL, "DEVICE_LOCAL"),
        (F::HOST_VISIBLE, "HOST_VISIBLE"),
        (F::HOST_COHERENT, "HOST_COHERENT"),
        (F::HOST_CACHED, "HOST_CACHED"),
        (F::LAZILY_ALLOCATED, "LAZILY_ALLOCATED"),
        (F::PROTECTED, "PROTECTED"),
        (F::DEVICE_COHERENT_AMD, "DEVICE_COHERENT_AMD"),
        (F::DEVICE_UNCACHED_AMD, "DEVICE_UNCACHED_AMD"),
        (F::RDMA_CAPABLE_NV, "RDMA_CAPABLE_NV"),
    ]
};

/// `flags` as [`BuildLine`] writes them: the name of each of [`MEMORY_FLAGS`] it holds, then the
/// bits left, in hex, joined by ` | `; `none` for none. (ash's `Debug` of the flags is behind a
/// feature this build leaves off.)
fn memory_flags(flags: vk::MemoryPropertyFlags) -> String {
    let (mut parts, mut rest) = (Vec::new(), flags);
    for (bit, name) in MEMORY_FLAGS {
        if flags.contains(bit) {
            parts.push(name.to_owned());
            rest &= !bit;
        }
    }
    if !rest.is_empty() {
        parts.push(format!("{:#x}", rest.as_raw()));
    }
    if parts.is_empty() {
        return "none".to_owned();
    }
    parts.join(" | ")
}

/// The options a device on `physical`, one of `instance`'s, is opened with both in the VM's
/// process ([`open`]) and in a stage's helper (`super::stage::helper_main`), where rt takes the
/// helper's compile only from a device that enabled what the VM's did (its `StageFill::Enables`
/// otherwise): the extension of present fences, with the feature it takes, where the device lists
/// it and its instance extensions are on (the module's docs, "Its window system"); and the
/// helper's memory ceiling on this host (`Limits::of_host`), which rt keeps with a memory breach,
/// so a breach kept under a lower ceiling is a miss on this device and the helper is asked again.
/// With that extension's name, where it is asked for.
pub(crate) fn shared_options(
    instance: &rt::Instance,
    physical: &rt::PhysicalDevice,
) -> (rt::DeviceOptions, Option<&'static std::ffi::CStr>) {
    let mut options = rt::DeviceOptions::default();
    options.stage_memory_ceiling = crate::os::compile_helper::Limits::of_host().memory;
    let (_, raw) = instance.raw();
    // SAFETY: the instance listed the device and is alive.
    let names =
        unsafe { raw.enumerate_device_extension_properties(physical.raw()) }.unwrap_or_default();
    let lists =
        |name: &std::ffi::CStr| (names.iter()).any(|p| p.extension_name_as_c_str() == Ok(name));
    let fences = crate::os::rt_present_fences(instance.extensions(), lists);
    if let Some(name) = fences {
        let wanted = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default()
            .swapchain_maintenance1(true);
        let needs = |f: &vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT<'static>| {
            f.swapchain_maintenance1 == vk::TRUE
        };
        (options.extensions).push(rt::DeviceExtension::with_features(name, wanted, needs));
    }
    (options, fences)
}

/// The formats Metal's `supports32BitFloatFiltering` answers for together: `R32Float`,
/// `RG32Float` and `RGBA32Float` (`MTLDevice.h`), as Vulkan names them.
const FLOAT32_FILTERED: [vk::Format; 3] = [
    vk::Format::R32_SFLOAT,
    vk::Format::R32G32_SFLOAT,
    vk::Format::R32G32B32A32_SFLOAT,
];

/// `supports32BitFloatFiltering` of a device whose optimal-tiling features of
/// [`FLOAT32_FILTERED`]'s formats, in its order, are `optimal`: yes only where each of the three
/// filters linearly.
fn float32_filtering(optimal: [vk::FormatFeatureFlags; 3]) -> bool {
    (optimal.iter()).all(|f| f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR))
}

/// What the answers of `device`, made with rt's floor answers `floor`, of `deviceUUID` `uuid`, on
/// a host of `page_size`-byte pages, depend on ([`Facts`]).
fn facts(
    device: &rt::Device,
    floor: &rt::floor::Capabilities,
    uuid: &[u8; vk::UUID_SIZE],
    page_size: u64,
) -> Facts {
    let raw = device.raw();
    let (instance, physical) = (raw.instance, raw.physical_device);
    // SAFETY: the instance and physical device are rt's, read only, while `device` lives.
    let (properties, features) = unsafe {
        (
            instance.get_physical_device_properties(physical),
            instance.get_physical_device_features(physical),
        )
    };
    let filtering = float32_filtering(FLOAT32_FILTERED.map(|format| {
        // SAFETY: as above.
        unsafe { instance.get_physical_device_format_properties(physical, format) }
            .optimal_tiling_features
    }));
    let float = vk::Format::R32G32B32A32_SFLOAT;
    // SAFETY: as above.
    let msaa = unsafe {
        instance.get_physical_device_image_format_properties(
            physical,
            float,
            vk::ImageType::TYPE_2D,
            vk::ImageTiling::OPTIMAL,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageCreateFlags::empty(),
        )
    }
    .is_ok_and(|p| p.sample_counts.contains(vk::SampleCountFlags::TYPE_4));
    let sampled = |count: u64| {
        u32::try_from(count).is_ok_and(|count| device.supports_texture_sample_count(count))
    };
    let barycentrics = (device.extensions().iter())
        .any(|name| name.as_c_str() == ash::khr::fragment_shader_barycentric::NAME);
    Facts {
        name: (properties.device_name_as_c_str())
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        registry_id: answers::registry_id(uuid),
        vendor_id: properties.vendor_id,
        device_id: properties.device_id,
        // Read by the caller.
        driver: String::new(),
        pipeline_cache_uuid: properties.pipeline_cache_uuid,
        limits: properties.limits,
        float16: floor.float16,
        unified_memory: device.has_unified_memory(),
        sample_counts: SAMPLE_COUNTS.map(sampled),
        bc: features.texture_compression_bc == vk::TRUE,
        barycentrics,
        float32_filtering: filtering,
        float32_msaa: msaa,
        // SAFETY: as above.
        device_local: unsafe { identity::device_local_bytes_of(instance, physical) },
        page_size,
        heap_buffer_page_private: {
            let sized = device.heap_buffer_size_and_align(page_size, STORAGE_PRIVATE);
            SizeAndAlign {
                size: sized.size,
                align: sized.align,
            }
        },
        linear_alignment_largest: (crate::core::platform::caps::SDK_PIXEL_FORMATS.iter())
            .filter_map(|&format| linear_alignment(device, format))
            .fold(METAL_LINEAR_ALIGNMENT, u64::max),
        linear_alignment_bgra8: device
            .minimum_linear_texture_alignment(rt::PixelFormat::BGRA8Unorm)
            .ok(),
        indirect_tokens: floor.indirect_commands.map(|form| match form {
            rt::floor::IndirectCommandForm::Generated(limits) => limits.tokens,
            // Multi-draws over the commands' records bound no tokens.
            rt::floor::IndirectCommandForm::Draws { .. } => u32::MAX,
        }),
        function_pointers: device.supports_function_pointers(),
        max_threadgroup_memory_length: device.max_threadgroup_memory_length(),
        programmable_sample_positions: device.programmable_sample_positions_supported(),
        raster_order_groups: floor.features.interlock.fragment_shader_pixel_interlock == vk::TRUE,
        mesh_shaders: render_pipeline::makes_mesh_states(device),
    }
}

/// rt's `minimumLinearTextureAlignmentForPixelFormat:` of the raw pixel format `format`; none
/// where rt has no format of it or refuses it.
fn linear_alignment(device: &rt::Device, format: u64) -> Option<u64> {
    let pf = crate::gpu::runtime_pixel_format(format)?;
    device.minimum_linear_texture_alignment(pf).ok()
}

/// The target of the line of the alignments the device answers the guest ([`alignments_line`]).
const ALIGNMENTS_TARGET: &str = "reims_vgpu_vulkan::rt_platform::alignments";

/// The guest bundle's own `iosurfaceTextureAlignmentBytes`, Metal's 16, which it answers in place
/// of the platform's (reims-vgpu's `graphics::device_info`, the bundle's
/// `kRgfxIOSurfaceTextureAlignmentBytes`).
const BUNDLE_IOSURFACE_TEXTURE_ALIGNMENT: u64 = 16;

/// The line of the alignments the device answers the guest, which [`open`] logs at debug under
/// [`ALIGNMENTS_TARGET`], once a device: each SDK pixel format's
/// `minimumLinearTextureAlignmentForPixelFormat:`, rt's, `linear` (none where rt refuses the
/// format), the formats by their raw values grouped by their answer; the device's
/// `linearTextureAlignmentBytes`, `deviceLinearTextureAlignmentBytes` and the platform's IOSurface
/// alignments, the largest of those, `largest` ([`Facts::linear_alignment_largest`]); the
/// IOSurface row alignment the device info carries, BGRA8's, `row` (0 where rt refuses it); and the
/// bundle's own `iosurfaceTextureAlignmentBytes`. A diagnostic: a walk's log then says what each
/// answer was on its card.
fn alignments_line(linear: &[(u64, Option<u64>)], largest: u64, row: u64) -> String {
    let mut by_answer: std::collections::BTreeMap<u64, Vec<String>> = Default::default();
    let mut refused = Vec::new();
    for &(format, answer) in linear {
        match answer {
            Some(answer) => by_answer
                .entry(answer)
                .or_default()
                .push(format.to_string()),
            None => refused.push(format.to_string()),
        }
    }
    let mut groups: Vec<String> = (by_answer.iter())
        .map(|(answer, formats)| format!("{answer} for {}", formats.join(", ")))
        .collect();
    if !refused.is_empty() {
        groups.push(format!("none for {}", refused.join(", ")));
    }
    format!(
        "the alignments the guest is answered: linear texture alignment by pixel format: {}; the \
         device's linear texture alignment {largest}; the IOSurface row alignment {row}; the \
         bundle's IOSurface texture alignment {BUNDLE_IOSURFACE_TEXTURE_ALIGNMENT}",
        groups.join("; ")
    )
}

/// rt's `minimumTextureBufferAlignmentForPixelFormat:` of the raw pixel format `format`, the
/// offset alignment its `Buffer::new_texture` holds a texture buffer of it to; none where rt has
/// no format of it or makes no texture buffer of it.
fn texture_buffer_alignment(device: &rt::Device, format: u64) -> Option<u64> {
    let pf = crate::gpu::runtime_pixel_format(format)?;
    device.minimum_texture_buffer_alignment(pf).ok()
}

/// `MTLResourceStorageModePrivate`, as resource options.
const STORAGE_PRIVATE: u64 = 0x20;

/// Whether a GPU whose driver reports Vulkan's device type `device_type` is an integrated one: of
/// type `INTEGRATED_GPU`, and of no other (discrete, virtual, CPU, other).
fn integrated(device_type: vk::PhysicalDeviceType) -> bool {
    device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
}

/// The raise of a query rt refused at `sel`, counted already under `kind`: Metal's exception at
/// the send, its detail the kind's code and why.
fn refused_raise(sel: &'static str, kind: RtRefusal, why: &dyn std::fmt::Display) -> Raise {
    Raise::platform(sel).with_detail(format!("{}: {why}", kind.code()))
}

/// [`refused_raise`] of rt's `error`, said with its class first ([`super::unbuilt::classed`]): a
/// line whose kind is the raise (`core::logging`'s `KIND`) then has the error's class alone as
/// its kind, as two errors of one class that differ by a value, a pixel format, are one kind.
fn rt_refused_raise(sel: &'static str, kind: RtRefusal, error: &rt::Error) -> Raise {
    refused_raise(sel, kind, &super::unbuilt::classed(error))
}

/// Grants `indices` of `class` as runs of consecutive indices, each one grant; an index granted
/// already stays granted, as a second reservation of Metal's of an ID reserved changes nothing.
/// One rt refuses otherwise (past the class's range) is counted at `sel`.
fn grant(device: &rt::Device, sel: &'static str, class: rt::IndexClass, indices: &[u64]) {
    let mut sorted: Vec<u64> = indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for index in sorted {
        match runs.last_mut() {
            Some((first, count)) if *first + *count == index => *count += 1,
            _ => runs.push((index, 1)),
        }
    }
    for (first, count) in runs {
        let (Ok(first), Ok(count)) = (u32::try_from(first), u32::try_from(count)) else {
            let why = format!("index {first} is past 32 bits");
            refused_as(sel, RtRefusal::Limit, &why);
            continue;
        };
        let Err(error) = device.grant_indices(class, first, count) else {
            continue;
        };
        if !granted_already(&error) {
            rt_refused(sel, &error);
            continue;
        }
        for index in first..first.saturating_add(count) {
            match device.grant_indices(class, index, 1) {
                Err(error) if !granted_already(&error) => {
                    rt_refused(sel, &error);
                }
                _ => {}
            }
        }
    }
}

/// Whether rt refused a grant because an index of it is granted already.
fn granted_already(error: &rt::Error) -> bool {
    matches!(
        error,
        rt::Error::Refused(rt::Refusal::IndicesGranted { .. })
    )
}

/// The selector of the resource indices' reservation.
const RESERVE: &str = "reserveResourceIndicesForResourceType:indices:indexCount:";

/// rt's queue of `device` that holds `max_command_buffer_count` command buffers; nil where rt
/// refuses it, counted at `sel`.
fn rt_queue(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    max_command_buffer_count: u32,
) -> Option<RtObj<RtQueue>> {
    match device.rt.new_command_queue(max_command_buffer_count) {
        Ok(queue) => Some(RtObj::new(RtQueue::new(queue, device.clone_ref()))),
        Err(error) => {
            rt_refused_create(sel, &error);
            None
        }
    }
}

impl GpuDevice<RtPlatform> for RtObj<RtDevice> {
    /// The translator's layout of the descriptors, Metal's encoder's (`super::argument`); `None`,
    /// counted, where Metal makes no encoder.
    fn argument_layout(&self, arguments: &[ArgumentDesc]) -> RaiseResult<Option<ArgumentLayout>> {
        Ok(argument::descriptors_layout(arguments))
    }

    /// The translator's layout of the function's argument buffer at the index, the one its
    /// translation reads (`super::argument`); `None`, counted, where Metal makes no encoder.
    fn function_argument_layout(
        &self,
        function: &<RtPlatform as Platform>::Function,
        buffer_index: u64,
    ) -> RaiseResult<Option<ArgumentLayout>> {
        Ok(argument::function_layout(function, buffer_index))
    }

    /// rt's answer: the device's image's own memory requirements, rounded to its buffer-image
    /// granularity, at an alignment of at least the device's `nonCoherentAtomSize`, so that no two
    /// resources of a heap share a line of memory, which the guest lays its heaps out by, not
    /// Metal's. Where rt refuses (a texture it makes none of, or `Gap::HeapTexture`, an image that takes an allocation of its
    /// own), the refusal is counted under its kind and raised ([`refused_raise`]), which the
    /// decoder answers the guest as refused, and the guest then lays the texture out by a bound
    /// of its own: never 0 bytes at 0, which places the texture at its neighbours' offset. A
    /// value rt's descriptor has no value of ([`super::descriptor::rt_texture_descriptor`]) is
    /// counted as Metal's refusal (`rt-refused-metal`) and raised alike. A texture buffer
    /// (`MTLTextureTypeTextureBuffer`), which rt sizes none of as it makes one only over a buffer,
    /// is the bytes of the buffer a heap places it over (`super::heap`,
    /// [`super::texture::texel_row`]), at a heap buffer's alignment or rt's texture-buffer
    /// alignment, the larger; one of no texels is Metal's refusal.
    fn heap_texture_size_and_align(
        &self,
        desc: &<RtPlatform as Platform>::TextureDescriptor,
    ) -> RaiseResult<SizeAndAlign> {
        const SEL: &str = "heapTextureSizeAndAlignWithDescriptor:";
        let desc = desc.desc();
        let d = match super::descriptor::rt_texture_descriptor(&desc) {
            Ok(d) => d,
            Err(why) => {
                refused_as(SEL, RtRefusal::Refused, &why);
                return Err(refused_raise(SEL, RtRefusal::Refused, &why));
            }
        };
        let sized = match desc.texture_type == super::texture::TYPE_TEXTURE_BUFFER {
            true if d.width == 0 => {
                let why = "a texture buffer of no texels";
                refused_as(SEL, RtRefusal::Refused, &why);
                return Err(refused_raise(SEL, RtRefusal::Refused, &why));
            }
            true => super::texture::texel_row(self, &desc, &d).map(|row| rt::SizeAndAlign {
                size: row.length,
                align: row.alignment.max(super::heap::PLACEMENT_ALIGNMENT),
            }),
            false => self.rt.heap_texture_size_and_align(&d),
        };
        match sized {
            Ok(rt::SizeAndAlign { size, align }) => Ok(SizeAndAlign { size, align }),
            Err(error) => {
                let options = desc.resource_options.unwrap_or(0);
                let what = super::texture::TextureDetail {
                    desc: &desc,
                    options,
                };
                super::unbuilt::refusal_detail(SEL, &error, Some(&what));
                let kind = rt_refused_texture(SEL, &error);
                Err(rt_refused_raise(SEL, kind, &error))
            }
        }
    }

    /// A buffer over rt's import of the pages that hold `bytes` ([`buffer::over_host_memory`]);
    /// nil where Metal or rt refuses it, counted, the deallocator then dropped unrun, as Metal
    /// runs none for a buffer it does not make.
    fn new_buffer_over_host_memory(
        &self,
        on: OnFault,
        bytes: HostRange<'_>,
        options: u64,
        deallocator: Option<NoCopyDeallocator>,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
        let mut recorded_call = crate::recorder::rec_call!(
            "newBufferWithBytesNoCopy:length:options:deallocator:",
            self,
            bytes,
            options,
            deallocator
        );
        // The bytes the create copies into the device's own copy of a `Managed` buffer.
        if recorded_call.is_some() {
            let two_copies = !self.facts().unified_memory;
            crate::recorder::no_copy_contents_with(
                &mut recorded_call,
                two_copies,
                options,
                bytes,
                None,
            );
        }
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
                let _ = on;
                let sel = "newBufferWithBytesNoCopy:length:options:deallocator:";
                let length = bytes.len();
                let made = buffer::over_host_memory(
                    self,
                    sel,
                    bytes,
                    length,
                    options,
                    None,
                    None,
                    deallocator,
                );
                Ok(made)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// A buffer of zeros in blocks of its own ([`buffer::of_length`]); nil where Metal or rt
    /// refuses it, counted.
    fn new_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
        let recorded_call =
            crate::recorder::rec_call!("newBufferWithLength:options:", self, length, options);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
                let _ = on;
                let sel = "newBufferWithLength:options:";
                Ok(buffer::of_length(self, sel, length, options))
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s, a Shared one not zeroed
    /// ([`buffer::scratch_of_length`]).
    fn new_scratch_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
        let recorded_call =
            crate::recorder::rec_call!("newBufferWithLength:options:", self, length, options);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
                let _ = on;
                let sel = "newBufferWithLength:options:";
                Ok(buffer::scratch_of_length(self, sel, length, options))
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s, a Private one's memory made
    /// at its first use ([`buffer::deferred_of_length`]). A recording holds it as the
    /// `newBufferWithLength:options:` it stands for, a buffer of zeros, as the Vulkan platform's
    /// is, so the copies and binds that name it (an IOSurface device cache's in the per-shape
    /// form) name its stream id.
    fn new_deferred_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
        let recorded_call =
            crate::recorder::rec_call!("newBufferWithLength:options:", self, length, options);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
                let _ = on;
                let sel = "newBufferWithLength:options:";
                Ok(buffer::deferred_of_length(self, sel, length, options))
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// A buffer of zeros of its own exported block, whose memory CUDA imports as an opaque handle
    /// (`super::export`); `None` where rt makes none, counted, and the caller makes the buffer as
    /// any other.
    fn new_exportable_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
        let recorded_call = crate::recorder::rec_call!(
            "m2v.newExportableBufferOfLength",
            self,
            length,
            options,
            aligned_byte
        );
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
                let _ = on;
                let sel = "newBufferWithLength:options: (exportable)";
                let handle = super::export::opaque_handle();
                let made =
                    super::export::exportable(self, sel, handle, length, options, aligned_byte);
                Ok(made)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// A buffer of zeros of its own exported block, whose memory VA-API imports as a dma-buf
    /// (`super::export`), its byte `aligned_byte`, where given, on a multiple of 256 bytes of the
    /// memory; `None` where rt makes none, counted, and the caller makes the buffer as any other.
    /// The bytes between a texture's rows are no matter: rt makes no texture over a buffer.
    fn new_dma_buf_buffer_of_length_padding_unobserved(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
        let recorded_call = crate::recorder::rec_call!(
            "m2v.newDmaBufBufferOfLengthPaddingUnobserved",
            self,
            length,
            options,
            aligned_byte
        );
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
                let _ = on;
                let sel = "newBufferWithLength:options: (dma-buf)";
                let handle = rt::ExportHandle::DmaBuf;
                let made =
                    super::export::exportable(self, sel, handle, length, options, aligned_byte);
                Ok(made)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// The make for `handle` (`new_exportable_buffer_of_length`'s,
    /// `new_dma_buf_buffer_of_length_padding_unobserved`'s), its exported block made at the
    /// buffer's first use (`super::export`, "Deferred exports"). A recording holds it as the
    /// make for `handle` it stands for, a buffer of zeros.
    fn new_deferred_exportable_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
        handle: crate::core::platform::resource::SurfaceHandle,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
        use crate::core::platform::resource::SurfaceHandle;
        let (recorded_name, sel, handle) = match handle {
            SurfaceHandle::Opaque => (
                "m2v.newExportableBufferOfLength",
                "newBufferWithLength:options: (exportable)",
                super::export::opaque_handle(),
            ),
            SurfaceHandle::DmaBuf => (
                "m2v.newDmaBufBufferOfLengthPaddingUnobserved",
                "newBufferWithLength:options: (dma-buf)",
                rt::ExportHandle::DmaBuf,
            ),
        };
        let recorded_call =
            crate::recorder::rec_call!(recorded_name, self, length, options, aligned_byte);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
                let _ = on;
                let made =
                    super::export::deferred(self, sel, handle, length, options, aligned_byte);
                Ok(made)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's exported surface of `desc`'s planes (`super::surface`); `None` where rt makes none,
    /// counted, and the caller keeps the planes in images of its own.
    fn new_exported_surface(
        &self,
        on: OnFault,
        desc: &crate::core::platform::resource::SurfaceDesc<'_>,
    ) -> RaiseResult<Option<crate::core::platform::resource::ExportedSurface<RtPlatform>>> {
        let _ = on;
        Ok(super::surface::exported_surface(self, desc))
    }

    /// rt's surface over the Direct3D 11 textures `planes` name (`super::d3d11_surface`); `None`
    /// where rt makes none, counted, and the caller keeps the planes in images of its own.
    #[cfg(windows)]
    fn import_d3d11_surface(
        &self,
        on: OnFault,
        planes: &[crate::core::platform::resource::D3d11PlaneDesc<'_>],
    ) -> RaiseResult<Option<crate::core::platform::resource::ImportedSurface<RtPlatform>>> {
        let _ = on;
        Ok(super::d3d11_surface::imported_surface(self, planes))
    }

    /// rt's queue, of Metal's default `maxCommandBufferCount`; nil where rt refuses it.
    fn new_command_queue(&self) -> Option<RtObj<RtQueue>> {
        let recorded_call = crate::recorder::rec_call!("newCommandQueue", self);
        let recorded_answer = crate::recorder::run(|| -> Option<RtObj<RtQueue>> {
            rt_queue(self, "newCommandQueue", METAL_MAX_COMMAND_BUFFER_COUNT)
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's queue of `max_command_buffer_count`; nil where rt refuses it. rt refuses a count of 0
    /// alone (metal2vulkan-runtime's `Device::new_command_queue`, which takes any other count of
    /// 32 bits).
    fn new_command_queue_with_max_command_buffer_count(
        &self,
        max_command_buffer_count: u32,
    ) -> Option<RtObj<RtQueue>> {
        let recorded_call = crate::recorder::rec_call!(
            "newCommandQueueWithMaxCommandBufferCount:",
            self,
            max_command_buffer_count
        );
        let recorded_answer = crate::recorder::run(|| -> Option<RtObj<RtQueue>> {
            rt_queue(
                self,
                "newCommandQueueWithMaxCommandBufferCount:",
                max_command_buffer_count,
            )
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// [`new_command_queue`](GpuDevice::new_command_queue)'s: rt submits every command queue's
    /// work to its one GPU queue.
    fn new_command_queue_unshared(&self) -> Option<RtObj<RtQueue>> {
        let recorded_call = crate::recorder::rec_call!("m2v.newCommandQueueUnshared", self);
        let recorded_answer =
            crate::recorder::run(|| -> Option<RtObj<RtQueue>> { self.new_command_queue() });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// [`new_command_queue_with_max_command_buffer_count`](GpuDevice::new_command_queue_with_max_command_buffer_count)'s:
    /// rt submits every command queue's work to its one GPU queue.
    fn new_command_queue_unshared_with_max_command_buffer_count(
        &self,
        max_command_buffer_count: u32,
    ) -> Option<RtObj<RtQueue>> {
        let recorded_call = crate::recorder::rec_call!(
            "m2v.newCommandQueueUnsharedWithMaxCommandBufferCount:",
            self,
            max_command_buffer_count
        );
        let recorded_answer = crate::recorder::run(|| -> Option<RtObj<RtQueue>> {
            self.new_command_queue_with_max_command_buffer_count(max_command_buffer_count)
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// No: rt copies no guest RAM by its host addresses.
    fn copies_guest_ram(&self) -> bool {
        false
    }

    /// Suspends its stage fills (`super::stage`): each running ends cancelled and its helper is
    /// killed, and none starts until [`Self::reset_ends`]. A command buffer made before it whose
    /// completion comes after it merges nothing of the GPU's back into the guest's pages it
    /// copied (`super::copied`'s docs, "Not after a reset").
    fn reset_begins(&self) {
        self.loss.flights().reset_moves();
        self.stage_fills.suspend();
    }

    /// Resumes its stage fills; and a command buffer made before it whose completion comes after
    /// it merges nothing back, as at the begin.
    fn reset_ends(&self) {
        self.loss.flights().reset_moves();
        self.stage_fills.resume();
    }

    /// Waits on its command buffers committed and not settled (`super::fault`'s `Flights`): each
    /// of the platform's commits is numbered as it is listed, before rt has it, and settles once
    /// the last of its completed handlers has run, on rt's completion thread or on the queue of
    /// handlers handed on (`super::command`'s docs), or once rt refused its commit. A window
    /// swapchain's clear at its retire, which its swapchain waits for itself, is not waited for.
    fn settle(
        &self,
        bounds: SettleBounds,
        waiting: &mut dyn FnMut(usize),
    ) -> Result<Settled, String> {
        let flights = self.loss.flights();
        let through = flights.last();
        (flights.settle(through, bounds, waiting, &crate::os::OsClock::new())).map_err(|u| {
            format!(
                "{} ({})",
                flights.unsettled_text(through, u.left),
                u.bound_text(bounds)
            )
        })
    }

    /// rt's `minimumLinearTextureAlignmentForPixelFormat:` of BGRA8, the device's linear row
    /// rounding; 0 where rt refuses it.
    fn linear_row_alignment(&self) -> u64 {
        (self.rt)
            .minimum_linear_texture_alignment(rt::PixelFormat::BGRA8Unorm)
            .unwrap_or(0)
    }

    /// rt's state of the function alone (`super::pipeline`); nil for no function.
    fn new_compute_pipeline_state_for_function(
        &self,
        compute_function: Option<&<RtPlatform as Platform>::Function>,
    ) -> Result<Option<<RtPlatform as Platform>::ComputePipeline>, NsErrorText> {
        let recorded_call = crate::recorder::rec_call!(
            "newComputePipelineStateWithFunction:error:",
            self,
            compute_function
        );
        let recorded_answer = crate::recorder::run(
            || -> Result<Option<<RtPlatform as Platform>::ComputePipeline>, NsErrorText> {
                let Some(function) = compute_function else {
                    return Ok(None);
                };
                pipeline::of_function(self, function).map(Some)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// The platform's shaders, read once (`super::library`).
    fn new_shader_library(&self) -> Result<Option<<RtPlatform as Platform>::Library>, NsErrorText> {
        let recorded_call = crate::recorder::rec_call!("newLibraryWithSource:options:error:", self);
        let recorded_answer = crate::recorder::run(
            || -> Result<Option<<RtPlatform as Platform>::Library>, NsErrorText> {
                library::shader_library(&self.shaders).map(Some)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's event; nil where rt refuses it.
    fn new_event(&self, on: OnFault) -> RaiseResult<Option<RtObj<rt::Event>>> {
        let recorded_call = crate::recorder::rec_call!("newEvent", self);
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<Option<RtObj<rt::Event>>> {
            let _ = on;
            Ok(match self.rt.new_event() {
                Ok(event) => Some(RtObj::new(event)),
                Err(error) => {
                    rt_refused_create("newEvent", &error);
                    None
                }
            })
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's fence.
    fn new_fence(&self) -> RaiseResult<Option<RtObj<rt::Fence>>> {
        let recorded_call = crate::recorder::rec_call!("newFence", self);
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<Option<RtObj<rt::Fence>>> {
            Ok(Some(RtObj::new(self.rt.new_fence())))
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// The translator's library of a metallib (`super::library`).
    fn new_library(
        &self,
        data: &[u8],
    ) -> RaiseResult<Result<Option<<RtPlatform as Platform>::Library>, NsErrorText>> {
        let recorded_call = crate::recorder::rec_call!("newLibraryWithData:error:", self, data);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Result<Option<<RtPlatform as Platform>::Library>, NsErrorText>> {
                Ok(library::new_library(data).map(Some))
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// Unbuilt ([`Unbuilt::DynamicLibrary`]): the `NSError`.
    fn new_dynamic_library(
        &self,
        library: &<RtPlatform as Platform>::Library,
    ) -> RaiseResult<Result<Option<<RtPlatform as Platform>::DynamicLibrary>, NsErrorText>> {
        let recorded_call = crate::recorder::rec_call!("newDynamicLibrary:error:", self, library);
        let recorded_answer =
            crate::recorder::run(|| -> RaiseResult<Result<Option<<RtPlatform as Platform>::DynamicLibrary>, NsErrorText>> {
                let _ = library;
                Ok(Err(refused_error(
                    Unbuilt::DynamicLibrary,
                    "newDynamicLibrary:error:",
                )))
            });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// Unbuilt: nil ([`Unbuilt::RateMap`]).
    fn new_rate_map(
        &self,
        descriptor: &<RtPlatform as Platform>::RateMapDescriptor,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::RateMap>> {
        let recorded_call =
            crate::recorder::rec_call!("newRasterizationRateMapWithDescriptor:", self, descriptor);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::RateMap>> {
                let _ = descriptor;
                refuse_create(Unbuilt::RateMap, "newRasterizationRateMapWithDescriptor:");
                Ok(None)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's shared event ([`super::event`]); nil where rt refuses it, counted.
    fn new_shared_event(&self) -> Option<<RtPlatform as Platform>::SharedEvent> {
        let recorded_call = crate::recorder::rec_call!("newSharedEvent", self);
        let recorded_answer =
            crate::recorder::run(|| -> Option<<RtPlatform as Platform>::SharedEvent> {
                match self.rt.new_shared_event() {
                    Ok(event) => Some(RtObj::new(event)),
                    Err(error) => {
                        rt_refused_create("newSharedEvent", &error);
                        None
                    }
                }
            });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// Unbuilt: nil ([`Unbuilt::SharedTexture`]).
    fn new_shared_texture(
        &self,
        descriptor: &<RtPlatform as Platform>::TextureDescriptor,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Texture>> {
        let recorded_call =
            crate::recorder::rec_call!("newSharedTextureWithDescriptor:", self, descriptor);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Texture>> {
                let _ = descriptor;
                refuse_create(Unbuilt::SharedTexture, "newSharedTextureWithDescriptor:");
                Ok(None)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// Unbuilt: nil ([`Unbuilt::SharedTexture`]).
    fn open_shared_texture(
        &self,
        handle: Option<&<RtPlatform as Platform>::SharedTextureHandle>,
        resource_index: u64,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Texture>> {
        let recorded_call = crate::recorder::rec_call!(
            "newSharedTextureWithHandle:withResourceIndex:",
            self,
            handle,
            resource_index
        );
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::Texture>> {
                if let Some(handle) = handle {
                    handle.unreachable()
                }
                let _ = resource_index;
                refuse_create(
                    Unbuilt::SharedTexture,
                    "newSharedTextureWithHandle:withResourceIndex:",
                );
                Ok(None)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's texture of the descriptor ([`super::texture::make_or_cause`]); a texture buffer rt's
    /// over a buffer of the platform's own that the texture holds
    /// ([`super::texture::make_texture_buffer`]). Nil where rt refuses it, counted, never a
    /// raise.
    fn new_texture(
        &self,
        on: OnFault,
        descriptor: &<RtPlatform as Platform>::TextureDescriptor,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Texture>> {
        Ok(self.new_texture_or_cause(on, descriptor)?.ok())
    }

    /// [`Self::new_texture`]'s, with what a nil was for: rt's refusal's of a texture's make
    /// ([`super::texture::make_or_cause`]); a texture buffer's of no memory.
    fn new_texture_or_cause(
        &self,
        on: OnFault,
        descriptor: &<RtPlatform as Platform>::TextureDescriptor,
    ) -> RaiseResult<Result<<RtPlatform as Platform>::Texture, NilCause>> {
        let recorded_call =
            crate::recorder::rec_call!("newTextureWithDescriptor:", self, descriptor);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Result<<RtPlatform as Platform>::Texture, NilCause>> {
                let _ = on;
                let sel = "newTextureWithDescriptor:";
                let desc = descriptor.desc();
                if desc.texture_type == super::texture::TYPE_TEXTURE_BUFFER {
                    let made = super::texture::make_texture_buffer(self, sel, descriptor);
                    return Ok(made.ok_or(NilCause::Other));
                }
                Ok(super::texture::make_or_cause(self, sel, &desc))
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// Textures' (type 0) and sampler states' (type 1) indices as rt's grants of their class
    /// ([`grant`]), each also kept from the platform's own ([`OwnIndices::reserve`]);
    /// indirect command buffers' (type 5) are unbuilt ([`Unbuilt::Icb`]: rt gives a buffer no
    /// index), and those of another type ([`Unbuilt::ResourceType`]): each reserves nothing.
    /// Never a raise.
    fn reserve_resource_indices(&self, resource_type: u64, indices: &[u64]) -> RaiseResult<()> {
        let recorded_call = crate::recorder::rec_call!(
            "reserveResourceIndicesForResourceType:indices:indexCount:",
            self,
            resource_type,
            indices
        );
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<()> {
            let class = match resource_type {
                0 => {
                    self.indices.reserve(indices);
                    rt::IndexClass::Texture
                }
                1 => {
                    self.sampler_indices.reserve(indices);
                    rt::IndexClass::Sampler
                }
                5 => {
                    refuse(Unbuilt::Icb, RESERVE);
                    return Ok(());
                }
                _ => {
                    refuse(Unbuilt::ResourceType, RESERVE);
                    return Ok(());
                }
            };
            grant(&self.rt, RESERVE, class, indices);
            Ok(())
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's description ([`super::format::description`]): Metal's on an Apple GPU, on every
    /// device.
    fn pixel_format_info(&self, format: u64) -> PixelFormatInfo {
        super::format::description(&self.rt, format)
    }

    /// Read as the device was made ([`answers::caps`]).
    fn caps(&self) -> Arc<DeviceCaps> {
        Arc::clone(&self.caps)
    }

    /// [`answers::identity`], with rt's linear alignment of each format.
    fn identity_caps(&self) -> IdentityCaps {
        identity_of(self)
    }

    /// Yes, as on the Vulkan platform: the graphics lane offers its pipelines' private state, and
    /// rt's pipelines, once built, take it.
    fn takes_private_render_state(&self) -> bool {
        true
    }

    /// The device-local heaps' budgets, as the Vulkan platform answers
    /// (`crate::gpu::identity::device_local_budget`).
    fn own_memory_budget(&self) -> u64 {
        let raw = self.rt.raw();
        // SAFETY: the instance and physical device are rt's, read only, while the device lives.
        unsafe { identity::device_local_budget_of(raw.instance, raw.physical_device) }
    }

    /// Every heap's size, as the Vulkan platform answers.
    fn memory_heaps_total(&self) -> u64 {
        let raw = self.rt.raw();
        // SAFETY: as above.
        let memory =
            unsafe { (raw.instance).get_physical_device_memory_properties(raw.physical_device) };
        identity::memory_heaps_total_of(&memory)
    }

    /// Whether the driver reports rt's physical device as of type `INTEGRATED_GPU`
    /// (`integrated`).
    fn is_integrated(&self) -> bool {
        let raw = self.rt.raw();
        // SAFETY: as above.
        let properties =
            unsafe { (raw.instance).get_physical_device_properties(raw.physical_device) };
        integrated(properties.device_type)
    }

    /// Yes, as on the Vulkan platform: rt's translator links an OpenCL-mode kernel as Metal does.
    fn makes_opencl_mode_pipelines(&self) -> bool {
        true
    }

    /// [`buffer::of_desc`]'s: nil where Metal or rt refuses it, counted, the deallocator then
    /// dropped unrun.
    fn new_buffer(
        &self,
        desc: BufferDesc<'_>,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Buffer>> {
        Ok(self.new_buffer_or_cause(desc)?.ok())
    }

    /// [`Self::new_buffer`]'s, with what a nil was for ([`buffer::of_desc`]).
    fn new_buffer_or_cause(
        &self,
        desc: BufferDesc<'_>,
    ) -> RaiseResult<Result<<RtPlatform as Platform>::Buffer, NilCause>> {
        let mut recorded_call = crate::recorder::rec_call!("newBufferWithDescriptor:", self, desc);
        // The bytes a copy starts with; a no-copy buffer's arrive as writes, but those the create
        // copies into the device's own copy of a `Managed` one.
        if recorded_call.is_some()
            && let Some(bytes) = desc.contents
        {
            if desc.no_copy {
                let options = descriptor_options(buffer::BUFFER_DESCRIPTOR_OPTIONS, &desc.options);
                let two_copies = !self.facts().unified_memory;
                crate::recorder::no_copy_contents_with(
                    &mut recorded_call,
                    two_copies,
                    options,
                    bytes,
                    desc.zero_from,
                );
            } else {
                crate::recorder::contents(&mut recorded_call, bytes);
            }
        }
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Result<<RtPlatform as Platform>::Buffer, NilCause>> {
                Ok(buffer::of_desc(self, desc))
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// [`heap::of_desc`]'s, with the descriptor's options as Metal's descriptor holds them: nil
    /// where Metal or rt refuses it, or a sparse heap ([`Unbuilt::Heap`]), counted.
    fn new_heap(&self, desc: &HeapDesc) -> RaiseResult<HeapMade<RtPlatform>> {
        let recorded_call = crate::recorder::rec_call!("newHeapWithDescriptor:", self, desc);
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<HeapMade<RtPlatform>> {
            let held = descriptor_options(HEAP_DESCRIPTOR_OPTIONS, &desc.options);
            let made = heap::of_desc(self, desc, held);
            Ok(HeapMade {
                nil: made.as_ref().err().copied().unwrap_or_default(),
                heap: made.ok(),
                descriptor_resource_options: held,
            })
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// [`heap::over_host_memory`]'s, with the descriptor's options: nil where Metal or rt refuses
    /// it, counted. The recording names the bytes and the descriptor, not the deallocator.
    fn new_heap_over_host_memory(
        &self,
        bytes: HostRange<'_>,
        desc: &HeapDesc,
        deallocator: Option<NoCopyDeallocator>,
    ) -> RaiseResult<HeapMade<RtPlatform>> {
        let recorded_call =
            crate::recorder::rec_call!("m2v.newBlockWithLength:storageMode:", self, bytes, desc);
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<HeapMade<RtPlatform>> {
            let held = descriptor_options(HEAP_DESCRIPTOR_OPTIONS, &desc.options);
            let made = heap::over_host_memory(self, bytes, desc, held, deallocator);
            Ok(HeapMade {
                nil: made.as_ref().err().copied().unwrap_or_default(),
                heap: made.ok(),
                descriptor_resource_options: held,
            })
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's sampler state ([`super::state`]); nil, counted, where rt refuses it or a value is one
    /// rt has none of.
    fn new_sampler_state(
        &self,
        desc: &SamplerDesc,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::SamplerState>> {
        let recorded_call =
            crate::recorder::rec_call!("newSamplerStateWithDescriptor:", self, desc);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::SamplerState>> {
                Ok(super::state::new_sampler_state(self, desc))
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's depth-stencil state ([`super::state`]); nil, counted, where a value is one rt has
    /// none of.
    fn new_depth_stencil_state(
        &self,
        desc: &DepthStencilDesc,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::DepthStencilState>> {
        let recorded_call =
            crate::recorder::rec_call!("newDepthStencilStateWithDescriptor:", self, desc);
        let recorded_answer = crate::recorder::run(
            || -> RaiseResult<Option<<RtPlatform as Platform>::DepthStencilState>> {
                Ok(super::state::new_depth_stencil_state(self, desc))
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's length of its records (`super::icb`).
    fn indirect_command_buffer_length(&self, desc: &IcbDesc, max_count: u64) -> Option<u64> {
        super::icb::length(self, desc, max_count)
    }

    /// rt's buffer (`super::icb`); nil where rt refuses it, counted.
    fn new_indirect_command_buffer(
        &self,
        desc: &IcbDesc,
        max_count: u64,
        options: u64,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::Icb>> {
        let recorded_call = crate::recorder::rec_call!(
            "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
            self,
            desc,
            max_count,
            options
        );
        let recorded_answer =
            crate::recorder::run(|| -> RaiseResult<Option<<RtPlatform as Platform>::Icb>> {
                let _ = options;
                Ok(super::icb::make(self, desc, max_count))
            });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// The display's state (`super::render_pipeline`).
    fn new_render_pipeline_state(
        &self,
        desc: &RenderPipelineDesc<'_, RtPlatform>,
    ) -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
        let recorded_call =
            crate::recorder::rec_call!("newRenderPipelineStateWithDescriptor:error:", self, desc);
        let recorded_answer = crate::recorder::run(
            || -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
                render_pipeline::of_value(self, desc).map(Some)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// The state of the whole descriptor (`super::render_pipeline`).
    fn new_render_pipeline_state_full(
        &self,
        desc: &FullRenderPipelineDesc<'_, RtPlatform>,
    ) -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
        let recorded_call =
            crate::recorder::rec_call!("newRenderPipelineStateWithDescriptor:error:", self, desc);
        let recorded_answer = crate::recorder::run(
            || -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
                render_pipeline::of_descriptor(self, desc).map(Some)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// The mesh state of the whole descriptor (`super::render_pipeline`).
    fn new_mesh_render_pipeline_state_full(
        &self,
        desc: &FullMeshRenderPipelineDesc<'_, RtPlatform>,
    ) -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
        let recorded_call = crate::recorder::rec_call!(
            "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
            self,
            desc
        );
        let recorded_answer = crate::recorder::run(
            || -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
                render_pipeline::of_mesh_descriptor(self, desc).map(Some)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's state of the whole descriptor (`super::pipeline`).
    fn new_compute_pipeline_state_full(
        &self,
        desc: &FullComputePipelineDesc<'_, RtPlatform>,
    ) -> Result<Option<<RtPlatform as Platform>::ComputePipeline>, NsErrorText> {
        let recorded_call = crate::recorder::rec_call!(
            "newComputePipelineStateWithDescriptor:options:reflection:error:",
            self,
            desc
        );
        let recorded_answer = crate::recorder::run(
            || -> Result<Option<<RtPlatform as Platform>::ComputePipeline>, NsErrorText> {
                pipeline::of_descriptor(self, desc).map(Some)
            },
        );
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }
    /// rt's wait: false, and rt's error logged, where rt refuses it or the device is lost.
    fn wait_idle(&self, within: std::time::Duration) -> bool {
        self.rt().wait_idle(within).unwrap_or_else(|error| {
            log::error!("the wait for the GPU's work to end failed: {error}");
            false
        })
    }

    /// rt's `Device::settle_managed_copies`.
    fn settle_managed_copies(&self) -> Result<(), String> {
        (self.rt().settle_managed_copies()).map_err(|error| {
            super::unbuilt::rt_refused("Device::settle_managed_copies", &error);
            format!("the guest's Managed buffers were not copied: {error}")
        })
    }

    fn event_signaled_value(&self, event: &<RtPlatform as Platform>::Event) -> u64 {
        event.signaled_value()
    }

    fn hold_sampler_indices(&self, indices: &[u32]) -> bool {
        self.sampler_indices().hold(indices)
    }

    /// The pipeline states' process-wide count's (`super::pipeline`).
    fn next_unique_identifier(&self) -> u64 {
        super::pipeline::identifiers_so_far()
    }

    fn unique_identifiers_from(&self, next: u64) {
        super::pipeline::identifiers_from(next);
    }

    fn event_restore_signaled_value(
        &self,
        event: &<RtPlatform as Platform>::Event,
        value: u64,
    ) -> bool {
        // rt's restore raises the event's floor to `value` and cannot fail: a value not above
        // the floor, 0 among them, changes nothing.
        event.restore_signaled_value(value);
        true
    }

    /// The bytes of `buffer`, `None` for one with no memory made. A buffer the CPU does not map is
    /// copied by the GPU, on its own ([`blit_alone`]): `Err` where that copy failed, so a save
    /// never keeps bytes the buffer did not hold.
    fn read_standalone_buffer(
        &self,
        buffer: &<RtPlatform as Platform>::Buffer,
    ) -> Result<Option<Vec<u8>>, &'static str> {
        let Some(rt_buf) = buffer.made_rt() else {
            return Ok(None);
        };
        let len = rt_buf.length();
        if len == 0 {
            return Ok(Some(Vec::new()));
        }
        // SAFETY: `at` maps `len` bytes for as long as `rt_buf` lives, and the caller has quiesced
        // the device, so nothing writes them meanwhile.
        let bytes_at =
            |at: NonNull<u8>| unsafe { std::slice::from_raw_parts(at.as_ptr(), len.to_usize()) };
        if let Some(at) = rt_buf.contents() {
            return Ok(Some(bytes_at(at).to_vec()));
        }
        let rt = self.rt();
        through_stage(rt, READ_STANDALONE, len, |stage, at| {
            blit_alone(rt, READ_STANDALONE, |blit| {
                blit.copy_from_buffer_to_buffer(rt_buf, 0, stage, 0, len)
            })?;
            // The stage's bytes, `len` of them too, which its one copy has written.
            Some(bytes_at(at).to_vec())
        })
        .map(Some)
        .ok_or("the readback of a standalone buffer failed")
    }

    /// Gives `buffer` the bytes `data`, as [`Self::read_standalone_buffer`] read them; false where
    /// it has no memory or another length, or where the GPU's copy failed.
    fn write_standalone_buffer(
        &self,
        buffer: &<RtPlatform as Platform>::Buffer,
        data: &[u8],
    ) -> bool {
        let Some(rt_buf) = buffer.made_rt() else {
            return false;
        };
        let len = rt_buf.length();
        if data.len().to_u64() != len {
            return false;
        }
        if len == 0 {
            return true;
        }
        // SAFETY: `at` maps `len` bytes, `data`'s length, which no work uses yet: a buffer of a
        // device whose guest does not run yet, or a stage just taken. `data` is the host's own.
        let fill = |at: NonNull<u8>| unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), at.as_ptr(), data.len());
        };
        if let Some(at) = rt_buf.contents() {
            fill(at);
            return match rt_buf.did_modify_range(0, len) {
                Ok(()) => true,
                Err(error) => {
                    rt_refused(WRITE_STANDALONE, &error);
                    false
                }
            };
        }
        let rt = self.rt();
        through_stage(rt, WRITE_STANDALONE, len, |stage, at| {
            fill(at);
            blit_alone(rt, WRITE_STANDALONE, |blit| {
                blit.copy_from_buffer_to_buffer(stage, 0, rt_buf, 0, len)
            })
        })
        .is_some()
    }
}

/// What the read and the write of a standalone buffer name their refusals by (no selector of
/// Metal's names them).
const READ_STANDALONE: &str = "readStandaloneBuffer (no Metal counterpart)";
const WRITE_STANDALONE: &str = "writeStandaloneBuffer (no Metal counterpart)";

/// What `with` answers over a Shared buffer of `length` bytes in a block taken for it, and its
/// first byte; the block goes back after. `None` where rt refuses the stage, counted under `sel`.
fn through_stage<T>(
    device: &rt::Device,
    sel: &'static str,
    length: u64,
    with: impl FnOnce(&rt::Buffer, NonNull<u8>) -> Option<T>,
) -> Option<T> {
    let refused = |error: &rt::Error| {
        rt_refused(sel, error);
    };
    let block = length.max(4096).next_multiple_of(4096);
    let stage = (device.take_block(rt::MemoryClass::Shared, block))
        .inspect_err(refused)
        .ok()?;
    let answer = (device.new_buffer(stage.id, 0, length, None))
        .inspect_err(refused)
        .ok()
        .and_then(|buffer| with(&buffer, buffer.contents()?));
    if let Err(error) = device.release_block(stage) {
        refused(&error);
    }
    answer
}

/// Runs the blit `record` encodes on a queue of its own, and waits until it has ended. `None` where
/// it did not run as recorded: rt refused a step of it, counted under `sel`, or its command buffer
/// ended with an error, which is logged. What it was to write then holds what it held before.
fn blit_alone(
    device: &rt::Device,
    sel: &'static str,
    record: impl FnOnce(&mut rt::BlitCommandEncoder) -> Result<(), rt::Error>,
) -> Option<()> {
    let ended = || -> Result<Option<rt::CommandBufferError>, rt::Error> {
        let queue = device.new_command_queue(4)?;
        let made = queue.command_buffer()?;
        let mut blit = made.blit_command_encoder()?;
        record(&mut blit)?;
        blit.end_encoding();
        made.commit()?;
        made.wait_until_completed()?;
        // The wait answers for a command buffer that ended with an error too.
        Ok(made.error())
    };
    match ended() {
        Ok(None) => Some(()),
        Ok(Some(error)) => {
            log::error!("{sel}: its command buffer ended with an error: {error:?}");
            None
        }
        Err(error) => {
            rt_refused(sel, &error);
            None
        }
    }
}

/// The identity of `device` ([`answers::identity`]): rt's linear and texture-buffer alignments
/// of each SDK format rt has a format of, none where it refuses one.
fn identity_of(device: &RtObj<RtDevice>) -> IdentityCaps {
    answers::identity(
        &device.facts,
        &device.caps,
        |format| linear_alignment(&device.rt, format),
        |format| texture_buffer_alignment(&device.rt, format),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::platform::device::relaying_gaps;
    use crate::core::platform::values::{OptionSet, TextureDesc};

    /// The options a device is opened with carry the helper's memory ceiling on this host, the
    /// one a memory breach is kept under.
    #[test]
    fn the_shared_options_carry_the_helpers_ceiling_on_vulkan() {
        let instance =
            crate::os::rt_instance(&crate::os::rt_instance_extensions()).expect("rt's instance");
        let listed = instance.physical_devices().expect("rt's devices");
        let physical = listed.first().expect("a device on the GPU the test holds");
        let (options, _) = shared_options(&instance, physical);
        let ceiling = crate::os::compile_helper::Limits::of_host().memory;
        assert_ne!(ceiling, 0);
        assert_eq!(options.stage_memory_ceiling, ceiling);
    }

    /// Honeykrisp below the floor for `vertexPipelineStoresAndAtomics` is named with rt's whole
    /// refusal, then the driver's option that turns the feature on; lacking something else, and
    /// any other driver lacking the feature, by rt's refusal alone.
    #[test]
    fn honeykrisp_below_the_floor_is_named_with_the_option_that_lifts_it() {
        let extension = || rt::floor::Missing::Extension(ash::ext::robustness2::NAME);
        let vertex_stores = rt::floor::Missing::Feature {
            structure: "VkPhysicalDeviceFeatures",
            member: "vertexPipelineStoresAndAtomics".to_owned(),
        };
        let lacking = rt::floor::BelowFloor {
            missing: vec![extension(), vertex_stores],
        };
        assert_eq!(
            below_floor_line("Apple M1", vk::DriverId::MESA_AGXV, &lacking),
            "Apple M1: the device is below the runtime's floor: it lacks VK_EXT_robustness2; \
             VkPhysicalDeviceFeatures.vertexPipelineStoresAndAtomics. Its driver, Honeykrisp, \
             has vertexPipelineStoresAndAtomics once \
             hk_enable_vertex_pipeline_stores_atomics=true is in QEMU's environment"
        );
        let other = rt::floor::BelowFloor {
            missing: vec![extension()],
        };
        assert_eq!(
            below_floor_line("Apple M1", vk::DriverId::MESA_AGXV, &other),
            format!("Apple M1: {other}")
        );
        assert_eq!(
            below_floor_line("gpu", vk::DriverId::MESA_LLVMPIPE, &lacking),
            format!("gpu: {lacking}")
        );
    }

    /// The line of the alignments the guest is answered groups the formats by their linear
    /// alignment, those rt refuses last, then gives the device-wide answer, the IOSurface row
    /// alignment and the bundle's own ([`alignments_line`]).
    #[test]
    fn the_alignments_line_groups_the_formats_by_their_answer() {
        let linear = [
            (10, Some(256)),
            (70, Some(256)),
            (80, Some(256)),
            (115, Some(1024)),
            (125, Some(512)),
            (500, None),
            (501, None),
        ];
        assert_eq!(
            alignments_line(&linear, 1024, 256),
            "the alignments the guest is answered: linear texture alignment by pixel format: 256 \
             for 10, 70, 80; 512 for 125; 1024 for 115; none for 500, 501; the device's linear \
             texture alignment 1024; the IOSurface row alignment 256; the bundle's IOSurface \
             texture alignment 16"
        );
        let one = alignments_line(&[(80, Some(128))], 128, 128);
        assert!(one.contains("format: 128 for 80; the"), "{one}");
    }

    /// The line of the answers rt chose its forms on gives each floor answer by its name, in
    /// order, then the profile's, then whether memory is unified, then the driver bugs rt works
    /// around, on one line.
    #[test]
    fn the_forms_line_names_each_answer() {
        let forms = RtForms {
            floor: [
                ("float16", true),
                ("storage_read_without_format", false),
                ("buffer_int64_atomics", true),
                ("shared_int64_atomics", false),
                ("float64", true),
                ("maximal_reconvergence", false),
                ("subgroup_uniform_control_flow", true),
                ("texel_offset_operand", false),
                ("attachment_reads", true),
                ("feedback_loop", false),
                ("tile_image_color_read", false),
                ("unified_layouts", true),
                ("pipeline_libraries", false),
                ("raster_order", true),
            ],
            max_compute_shared_memory_size: 65536,
            push_window: 256,
            subgroups: &[32_u32, 64],
            unified_memory: false,
            driver_bugs: &[rt::floor::DriverBug::PipelineLibraries],
        };
        assert_eq!(
            forms.to_string(),
            "rt capabilities: float16 true, storage_read_without_format false, \
             buffer_int64_atomics true, shared_int64_atomics false, float64 true, \
             maximal_reconvergence false, subgroup_uniform_control_flow true, \
             texel_offset_operand false, attachment_reads true, feedback_loop false, \
             tile_image_color_read false, unified_layouts true, pipeline_libraries false, \
             raster_order true; profile: max_compute_shared_memory_size 65536, push_window 256, \
             subgroups [32, 64]; unified_memory false; driver_bugs [PipelineLibraries]"
        );
    }

    /// The build line names the library's commit, the metal2vulkan commit it is built on, and
    /// rt's Shared memory type with its property flags by name, a bit without one in hex, or that
    /// it has none, or that Vulkan lists no such type
    #[test]
    fn the_build_line_names_the_commits_and_the_shared_memory_type() {
        use vk::MemoryPropertyFlags as F;
        let mut line = BuildLine {
            commit: "f83b1ed0ce9989db78dedf7951dd01d59e25fdd4-dirty",
            pin: "34fcb1ef08223e5bc708547fef99fb5f02920b0e",
            shared: 2,
            shared_flags: Some(F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED),
        };
        assert_eq!(
            line.to_string(),
            "reims-vgpu f83b1ed0ce9989db78dedf7951dd01d59e25fdd4-dirty on metal2vulkan \
             34fcb1ef08223e5bc708547fef99fb5f02920b0e; rt's Shared memory: type 2, \
             HOST_VISIBLE | HOST_COHERENT | HOST_CACHED"
        );
        line.shared_flags = None;
        assert!(
            line.to_string()
                .ends_with("rt's Shared memory: type 2, unlisted")
        );
        line.shared_flags = Some(F::DEVICE_LOCAL | F::from_raw(1 << 12));
        assert!(
            line.to_string()
                .ends_with("rt's Shared memory: type 2, DEVICE_LOCAL | 0x1000")
        );
        line.shared_flags = Some(F::empty());
        assert!(
            line.to_string()
                .ends_with("rt's Shared memory: type 2, none")
        );
    }

    /// The metal2vulkan commit the build line names is the `rev` the workspace's manifest names
    /// for metal2vulkan-runtime, the one it names for metal2vulkan's Metal types too; a manifest
    /// that names none for metal2vulkan-runtime answers none
    #[test]
    fn the_pin_is_the_rev_the_manifest_names() {
        let pin = metal2vulkan_pin();
        assert!(
            pin.len() == 40 && pin.bytes().all(|b| b.is_ascii_hexdigit()),
            "{pin}"
        );
        let types = (MANIFEST.lines()).find(|l| l.starts_with("metal2vulkan = "));
        assert!(
            types.is_some_and(|l| l.contains(&format!("rev = \"{pin}\""))),
            "{types:?}"
        );
        assert_eq!(pin_in("[workspace.dependencies]\n"), None);
        assert_eq!(
            pin_in("metal2vulkan-runtime = { path = \"../metal2vulkan\" }"),
            None
        );
    }

    /// Only Vulkan's `INTEGRATED_GPU` is an integrated GPU: a discrete, virtual, CPU or other
    /// device is not
    #[test]
    fn only_the_integrated_device_type_is_integrated() {
        use vk::PhysicalDeviceType as T;
        assert!(integrated(T::INTEGRATED_GPU));
        for other in [T::OTHER, T::DISCRETE_GPU, T::VIRTUAL_GPU, T::CPU] {
            assert!(!integrated(other), "device type {}", other.as_raw());
        }
    }

    /// [`float32_filtering`] of a device whose `R32_SFLOAT`, `R32G32_SFLOAT` and
    /// `R32G32B32A32_SFLOAT`, in that order, each sample in an optimal image, and filter linearly
    /// where `linear` says yes.
    fn float32_filtering_where(linear: [bool; 3]) -> bool {
        let sampled = vk::FormatFeatureFlags::SAMPLED_IMAGE;
        let filtered = sampled | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        float32_filtering(linear.map(|yes| if yes { filtered } else { sampled }))
    }

    /// `supports32BitFloatFiltering` is yes on a device that filters `R32_SFLOAT`,
    /// `R32G32_SFLOAT` and `R32G32B32A32_SFLOAT` linearly
    #[test]
    fn float32_filtering_is_true_where_all_three_filter() {
        assert!(float32_filtering_where([true, true, true]));
    }

    /// `supports32BitFloatFiltering` is no on a device that filters `R32G32_SFLOAT` and
    /// `R32G32B32A32_SFLOAT` linearly but not `R32_SFLOAT`: Metal's answer covers `R32Float`
    #[test]
    fn float32_filtering_is_false_without_r32f() {
        assert!(!float32_filtering_where([false, true, true]));
    }

    /// `supports32BitFloatFiltering` is no on a device that filters `R32_SFLOAT` and
    /// `R32G32B32A32_SFLOAT` linearly but not `R32G32_SFLOAT`: Metal's answer covers `RG32Float`
    #[test]
    fn float32_filtering_is_false_without_rg32f() {
        assert!(!float32_filtering_where([true, false, true]));
    }

    /// Each fold counts what each over-copy metric rose by since the last, under its code, so the
    /// counts line carries the metrics' totals: the over-copies and their bytes, those over an
    /// imported block, and each cause's, by the cause's name, and the over-copies of a kind rt kept
    /// none of by their cause; and after them the command buffers
    /// held for room, the cache writes dropped, the cache bytes written, the translations, the
    /// translations loaded, the translator's nanoseconds, the `VkPipeline`s made and the driver's
    /// nanoseconds making them, the render records read and stale, the render pipelines made with a
    /// stage past the kernels' bound, the compute dispatches' first-use waits and their
    /// nanoseconds, the exported blocks whose address went out, the pipeline caches replaced, the
    /// cache's writes skipped past its bound, the reaper's looks at it skipped and the creations
    /// made before its seed, the dispatches that ran an emulated-SIMD-group module, the compiled
    /// contents a state's make dropped, the resolves of multisample attachments, the copies out of
    /// resolve images and their bytes, the copies into plane stand-ins and out of them and their
    /// bytes, the draws into and out of `RGB8_444_2P` textures' images of floats, the whole grids
    /// and the ragged grids that ran a partial-threadgroups variant, the dispatches that wrote a
    /// view through its image's extended storage usage, the submissions that handed Direct3D 11
    /// planes over, the dispatches and draws that pushed a storage texture's level fields, the heap
    /// textures moved out of the undefined layout, the draws that read an attachment of their own
    /// pass through the feedback loop, those that read one in place on a device without it and the
    /// in-pass barriers before such reads, the copies into attachments' shadows on a device without
    /// it and their bytes, the draws of stencil output by bits, the executions of indirect command
    /// buffers and the commands their ranges named, the main pipelines the states' finishes made
    /// and their nanoseconds, the first-use waits for an unfinished main pipeline and their
    /// nanoseconds, the over-copies of a kind rt kept none of, the flushes and invalidates of
    /// Shared memory, their bytes and the calls that failed, the restoring makes, their two waits'
    /// nanoseconds, the submissions their waits began behind, and those whose restore rode uploads
    /// of shared memory with their waits' nanoseconds, the allocations made once more after a free
    /// of idle memory and those of them that the second call made, the idle allocations freed by
    /// their idle age and the Private allocations made again within a second of such a free, the
    /// idle allocations freed by their cause, the submit thread's barriers, the Managed overs'
    /// releases that owed a copy back and the copies back taken for them, the images' moves out of
    /// their home layout, the over-copies' batches, the textures copied over made and gone by
    /// their copies, the exported surfaces' release waits and merged release points, the
    /// `VkPipeline`s linked from graphics pipeline libraries and the libraries made, the
    /// over-copies' bytes over Shared memory and over Private memory, and the render makes' parts.
    #[test]
    fn over_copies_fold_into_the_counts_by_their_rise() {
        let codes = [
            OVER_COPIES_CODE,
            OVER_COPY_BYTES_CODE,
            OVER_COPIES_IMPORTED_CODE,
            OVER_COPY_BYTES_IMPORTED_CODE,
            "rt-over-copies-host-memory",
            "rt-over-copy-bytes-host-memory",
            "rt-over-copies-pitch",
            "rt-over-copy-bytes-pitch",
            "rt-over-copies-image-memory",
            "rt-over-copy-bytes-image-memory",
            "rt-over-copies-view-storage",
            "rt-over-copy-bytes-view-storage",
            "rt-over-copies-plane-layout",
            "rt-over-copy-bytes-plane-layout",
            "rt-over-copies-allocations",
            "rt-over-copy-bytes-allocations",
            HELD_FOR_ROOM_CODE,
            CACHE_WRITES_DROPPED_CODE,
            CACHE_BYTES_WRITTEN_CODE,
            TRANSLATIONS_CODE,
            TRANSLATIONS_LOADED_CODE,
            TRANSLATION_NS_CODE,
            CACHE_LOOKUP_NS_CODE,
            PIPELINES_CREATED_CODE,
            PIPELINE_CREATION_NS_CODE,
            PIPELINE_CACHE_HITS_CODE,
            PIPELINE_CACHE_MISSES_CODE,
            RENDER_RECORDS_READ_CODE,
            RENDER_RECORDS_STALE_CODE,
            RENDER_MAKES_PAST_KERNEL_BOUND_CODE,
            FIRST_USE_WAITS_CODE,
            FIRST_USE_WAIT_NS_CODE,
            EXPORTED_BLOCKS_ADDRESSED_CODE,
            PIPELINE_CACHES_REPLACED_CODE,
            PIPELINE_CACHE_WRITES_SKIPPED_CODE,
            PIPELINE_CACHE_LOOKS_SKIPPED_CODE,
            CREATIONS_BEFORE_SEED_CODE,
            EMULATED_SIMDGROUP_DISPATCHES_CODE,
            KERNEL_MAKES_DROPPED_CODE,
            RESOLVES_CODE,
            RESOLVE_COPIES_CODE,
            RESOLVE_COPY_BYTES_CODE,
            PLANE_COPIES_IN_CODE,
            PLANE_COPY_IN_BYTES_CODE,
            PLANE_COPIES_OUT_CODE,
            PLANE_COPY_OUT_BYTES_CODE,
            YCBCR_LOAD_DRAWS_CODE,
            YCBCR_STORE_DRAWS_CODE,
            PARTIAL_VARIANT_WHOLE_GRIDS_CODE,
            PARTIAL_VARIANT_RAGGED_GRIDS_CODE,
            EXTENDED_VIEW_DISPATCHES_CODE,
            D3D11_PLANE_SUBMISSIONS_CODE,
            D3D11_PLANE_PARTS_CODE,
            LEVEL_FIELD_COMMANDS_CODE,
            HEAP_MOVES_CODE,
            ATTACHMENT_LOOP_READS_CODE,
            ATTACHMENT_IN_PLACE_READS_CODE,
            IN_PASS_BARRIERS_CODE,
            UNREAD_TEXTURE_DECLARATIONS_CODE,
            SPARSE_BINDS_CODE,
            ATTACHMENT_READ_COPIES_CODE,
            ATTACHMENT_READ_COPY_BYTES_CODE,
            ATTACHMENT_READ_COPY_OWN_PIXEL_CODE,
            ATTACHMENT_READ_COPY_WHOLE_TEXTURE_CODE,
            ATTACHMENT_READ_COPY_FIRST_IN_PASS_CODE,
            ATTACHMENT_READ_COPY_AFTER_BARRIER_CODE,
            ATTACHMENT_READ_COPY_BEYOND_HELD_CODE,
            STENCIL_BIT_DRAWS_CODE,
            INDIRECT_EXECUTIONS_CODE,
            INDIRECT_EXECUTION_COMMANDS_CODE,
            HEAP_WORD_RUNS_CODE,
            TESTED_WORD_RUNS_CODE,
            FINISHED_PIPELINES_CODE,
            FINISHED_PIPELINE_NS_CODE,
            UNFINISHED_WAITS_CODE,
            UNFINISHED_WAIT_NS_CODE,
            OVER_COPIES_UNKEPT_KIND_CODE,
            "rt-over-copies-unkept-kind-host-memory",
            "rt-over-copies-unkept-kind-pitch",
            "rt-over-copies-unkept-kind-view-storage",
            "rt-over-copies-unkept-kind-plane-layout",
            "rt-over-copies-unkept-kind-allocations",
            SHARED_FLUSHES_CODE,
            SHARED_FLUSHED_BYTES_CODE,
            SHARED_INVALIDATES_CODE,
            SHARED_INVALIDATED_BYTES_CODE,
            SHARED_COHERENCE_FAILURES_CODE,
            RESTORING_MAKES_CODE,
            RESTORING_MAKE_DRAIN_NS_CODE,
            RESTORING_MAKE_WAIT_NS_CODE,
            RESTORING_MAKE_WAIT_SUBMISSIONS_CODE,
            RESTORING_MAKES_SHARED_CODE,
            RESTORING_MAKE_SHARED_WAIT_NS_CODE,
            ALLOCATION_RETRIES_CODE,
            ALLOCATION_RETRIES_MADE_CODE,
            IDLE_FREES_BY_AGE_CODES[0],
            IDLE_FREES_BY_AGE_CODES[1],
            IDLE_FREES_BY_AGE_CODES[2],
            IDLE_FREES_BY_AGE_CODES[3],
            IDLE_FREES_BY_AGE_CODES[4],
            IDLE_FREES_BY_AGE_CODES[5],
            PRIVATE_REMADE_AFTER_FREES_CODE,
            IDLE_FREES_BY_CAUSE_CODES[0],
            IDLE_FREES_BY_CAUSE_CODES[1],
            IDLE_FREES_BY_CAUSE_CODES[2],
            IDLE_FREES_BY_CAUSE_CODES[3],
            IDLE_FREES_BY_CAUSE_CODES[4],
            SUBMIT_BARRIERS_CODE,
            MANAGED_OVER_RELEASES_CODE,
            MANAGED_OVER_RELEASE_COPIES_CODE,
            HOME_MOVES_CODE,
            OVER_COPY_BATCHES_CODE,
            TEXTURES_COPIED_OVER_MADE_CODE,
            TEXTURES_COPIED_OVER_GONE_CODES[0],
            TEXTURES_COPIED_OVER_GONE_CODES[1],
            TEXTURES_COPIED_OVER_GONE_CODES[2],
            SURFACE_RELEASE_WAITS_CODE,
            SURFACE_RELEASE_MERGES_CODE,
            PIPELINES_LINKED_CODE,
            LIBRARIES_MADE_CODE,
            OVER_COPY_BYTES_SHARED_CODE,
            OVER_COPY_BYTES_PRIVATE_CODE,
            RENDER_CONTENT_MAKES_CODE,
            RENDER_CONTENT_MAKE_NS_CODE,
            FRONT_LIBRARIES_MADE_CODE,
            FRONT_LIBRARIES_FOUND_CODE,
            FRONT_LIBRARY_NS_CODE,
            BACK_LIBRARIES_MADE_CODE,
            BACK_LIBRARIES_FOUND_CODE,
            BACK_LIBRARY_NS_CODE,
            PIPELINE_LINK_NS_CODE,
            RENDER_TRANSLATION_NS_CODE,
            FRAGMENT_LOWERINGS_CODE,
            FRAGMENT_LOWERING_NS_CODE,
        ];
        let counts = || {
            let all = crate::answer::counts();
            codes.map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
        };
        let before = counts();
        let mut m = rt::Metrics::default();
        m.over_copies = 2;
        m.over_copy_bytes = 8192;
        m.over_copies_imported = 1;
        m.over_copy_bytes_imported = 4096;
        m.over_copies_host_memory = 1;
        m.over_copy_bytes_host_memory = 4096;
        m.over_copies_pitch = 1;
        m.over_copy_bytes_pitch = 4096;
        m.held_for_room = 2;
        m.cache_writes_dropped = 1;
        m.cache_bytes_written = 65_536;
        m.translations = 7;
        m.translation_nanos = 3_000_000;
        m.cache_lookup_nanos = 700_000;
        m.pipelines_created = 4;
        m.pipeline_creation_nanos = 20_000_000;
        m.render_records_read = 2;
        m.render_makes_past_kernel_bound = 1;
        m.first_use_variant_waits = 2;
        m.first_use_variant_wait_nanos = 5_000;
        m.exported_blocks_addressed = 1;
        m.pipeline_caches_replaced = 1;
        m.pipeline_cache_looks_skipped = 2;
        m.creations_before_seed = 2;
        m.emulated_simdgroup_dispatches = 4;
        m.resolves = 3;
        m.resolve_copies = 1;
        m.resolve_copy_bytes = 3_686_400;
        m.plane_copies_in = 2;
        m.plane_copy_in_bytes = 2 * 8_294_400;
        m.plane_copies_out = 1;
        m.plane_copy_out_bytes = 8_294_400;
        m.ycbcr_load_draws = 1;
        m.ycbcr_store_draws = 2;
        m.partial_variant_whole_grids = 6;
        m.partial_variant_ragged_grids = 2;
        m.extended_view_dispatches = 1;
        m.d3d11_plane_submissions = 3;
        m.d3d11_plane_parts = 1;
        m.level_field_commands = 5;
        m.heap_moves = 2;
        m.attachment_loop_reads = 7;
        m.attachment_in_place_reads = 5;
        m.in_pass_barriers = 3;
        m.unread_texture_declarations = 2;
        m.sparse_binds = 4;
        m.attachment_read_copies = 1;
        m.attachment_read_copy_bytes = 1_048_576;
        m.attachment_read_copy_bytes_own_pixel = 786_432;
        m.attachment_read_copy_bytes_whole_texture = 262_144;
        m.attachment_read_copy_bytes_first_in_pass = 524_288;
        m.attachment_read_copy_bytes_after_barrier = 262_144;
        m.attachment_read_copy_bytes_beyond_held = 262_144;
        m.stencil_bit_draws = 8;
        m.indirect_executions = 4;
        m.indirect_execution_commands = 96;
        m.heap_word_runs = 7;
        m.tested_word_runs = 2;
        m.finished_pipelines = 2;
        m.finished_pipeline_nanos = 12_000_000;
        m.first_use_unfinished_waits = 1;
        m.first_use_unfinished_wait_nanos = 400_000;
        m.over_copies_unkept_kind = 1;
        m.over_copies_unkept_kind_host_memory = 1;
        m.shared_flushes = 10;
        m.shared_flushed_bytes = 40_960;
        m.shared_invalidates = 4;
        m.shared_invalidated_bytes = 8_192;
        m.restoring_makes = 2;
        m.restoring_make_drain_nanos = 1_000_000;
        m.restoring_make_wait_nanos = 3_000_000;
        m.restoring_make_wait_submissions = 3;
        m.restoring_makes_shared = 1;
        m.restoring_make_shared_wait_nanos = 2_000_000;
        m.allocation_retries = 3;
        m.allocation_retries_made = 2;
        m.idle_frees_by_age = [4, 1_600, 30, 2, 1, 0];
        m.private_remade_after_frees = 1_500;
        m.idle_frees_by_cause.passed_over = 1_620;
        m.idle_frees_by_cause.quiet = 12;
        m.idle_frees_by_cause.spilled = 1;
        m.idle_frees_by_cause.over_bound = 1;
        m.submit_barriers = 40;
        m.managed_over_releases = 6;
        m.managed_over_release_copies = 5;
        m.home_moves = 4;
        m.over_copy_batches = 2;
        m.textures_copied_over_made = 2;
        m.textures_copied_over_gone_copied_at_most_once = 1;
        m.surface_release_waits = 2;
        m.surface_release_merges = 1;
        m.pipelines_linked = 3;
        m.libraries_made = 2;
        m.over_copy_bytes_shared = 4096;
        m.render_content_makes = 2;
        m.render_content_make_nanos = 4_000_000;
        m.front_libraries_made = 2;
        m.front_library_nanos = 900_000;
        m.back_libraries_made = 2;
        m.back_library_nanos = 3_000_000;
        m.pipeline_link_nanos = 150_000;
        m.render_translation_nanos = 2_500_000;
        m.fragment_lowerings = 2;
        m.fragment_lowering_nanos = 1_800_000;
        let mut folded = [0; FOLDED_METRICS];
        fold(&mut folded, folded_counts(&m));
        m.over_copies = 3;
        m.over_copy_bytes = 12288;
        m.over_copies_image_memory = 1;
        m.over_copy_bytes_image_memory = 4096;
        m.over_copies_view_storage = 2;
        m.over_copy_bytes_view_storage = 8192;
        m.over_copies_plane_layout = 1;
        m.over_copy_bytes_plane_layout = 4096;
        m.over_copies_allocations = 2;
        m.over_copy_bytes_allocations = 8192;
        m.held_for_room = 5;
        m.cache_writes_dropped = 3;
        m.cache_bytes_written = 98_304;
        m.translations = 9;
        m.translations_loaded = 4;
        m.translation_nanos = 3_000_000 + 1_250_000;
        m.cache_lookup_nanos = 700_000 + 250_000;
        m.pipelines_created = 6;
        m.pipeline_creation_nanos = 20_000_000 + 8_500_000;
        m.pipeline_cache_hits = 5;
        m.pipeline_cache_misses = 2;
        m.render_records_read = 3;
        m.render_records_stale = 1;
        m.render_makes_past_kernel_bound = 2;
        m.first_use_variant_waits = 3;
        m.first_use_variant_wait_nanos = 9_000;
        m.exported_blocks_addressed = 2;
        m.pipeline_caches_replaced = 3;
        m.pipeline_cache_writes_skipped = 1;
        m.pipeline_cache_looks_skipped = 7;
        m.creations_before_seed = 5;
        m.emulated_simdgroup_dispatches = 11;
        m.kernel_makes_dropped = 2;
        m.resolves = 10;
        m.resolve_copies = 4;
        m.resolve_copy_bytes = 4 * 3_686_400;
        m.plane_copies_in = 5;
        m.plane_copy_in_bytes = 5 * 8_294_400;
        m.plane_copies_out = 3;
        m.plane_copy_out_bytes = 3 * 8_294_400;
        m.ycbcr_load_draws = 1 + 2;
        m.ycbcr_store_draws = 2 + 4;
        m.partial_variant_whole_grids = 13;
        m.partial_variant_ragged_grids = 9;
        m.extended_view_dispatches = 4;
        m.d3d11_plane_submissions = 12;
        m.d3d11_plane_parts = 5;
        m.level_field_commands = 8;
        m.heap_moves = 6;
        m.attachment_loop_reads = 7 + 12;
        m.attachment_in_place_reads = 5 + 16;
        m.in_pass_barriers = 3 + 14;
        m.unread_texture_declarations = 2 + 3;
        m.sparse_binds = 4 + 6;
        m.attachment_read_copies = 3;
        m.attachment_read_copy_bytes = 3 * 1_048_576;
        m.attachment_read_copy_bytes_own_pixel = 3 * 786_432;
        m.attachment_read_copy_bytes_whole_texture = 3 * 262_144;
        m.attachment_read_copy_bytes_first_in_pass = 3 * 524_288;
        m.attachment_read_copy_bytes_after_barrier = 3 * 262_144;
        m.attachment_read_copy_bytes_beyond_held = 3 * 262_144;
        m.stencil_bit_draws = 8 + 16;
        m.indirect_executions = 4 + 6;
        m.indirect_execution_commands = 96 + 150;
        m.heap_word_runs = 7 + 11;
        m.tested_word_runs = 2 + 4;
        m.finished_pipelines = 5;
        m.finished_pipeline_nanos = 12_000_000 + 6_750_000;
        m.first_use_unfinished_waits = 3;
        m.first_use_unfinished_wait_nanos = 400_000 + 900_000;
        m.over_copies_unkept_kind = 6;
        m.over_copies_unkept_kind_pitch = 1;
        m.over_copies_unkept_kind_view_storage = 2;
        m.over_copies_unkept_kind_plane_layout = 1;
        m.over_copies_unkept_kind_allocations = 1;
        m.shared_flushes = 10 + 15;
        m.shared_flushed_bytes = 40_960 + 61_440;
        m.shared_invalidates = 4 + 6;
        m.shared_invalidated_bytes = 8_192 + 12_288;
        m.shared_coherence_failures = 1;
        m.restoring_makes = 2 + 3;
        m.restoring_make_drain_nanos = 1_000_000 + 500_000;
        m.restoring_make_wait_nanos = 3_000_000 + 7_000_000;
        m.restoring_make_wait_submissions = 3 + 4;
        m.restoring_makes_shared = 1 + 1;
        m.restoring_make_shared_wait_nanos = 2_000_000 + 5_000_000;
        m.allocation_retries = 3 + 4;
        m.allocation_retries_made = 2 + 1;
        m.idle_frees_by_age = [4 + 1, 1_600 + 1_700, 30, 2 + 3, 1, 6];
        m.private_remade_after_frees = 1_500 + 1_650;
        m.idle_frees_by_cause.passed_over = 1_620 + 1_690;
        m.idle_frees_by_cause.quiet = 12 + 8;
        m.idle_frees_by_cause.short_of_memory = 2;
        m.idle_frees_by_cause.spilled = 1;
        m.idle_frees_by_cause.over_bound = 1 + 11;
        m.submit_barriers = 40 + 25;
        m.managed_over_releases = 6 + 3;
        m.managed_over_release_copies = 5 + 4;
        m.home_moves = 4 + 6;
        m.over_copy_batches = 2 + 1;
        m.textures_copied_over_made = 2 + 1;
        m.textures_copied_over_gone_copied_2_to_10 = 1;
        m.textures_copied_over_gone_copied_over_10 = 1;
        m.surface_release_waits = 2 + 3;
        m.surface_release_merges = 1;
        m.pipelines_linked = 3 + 5;
        m.libraries_made = 2 + 4;
        m.over_copy_bytes_shared = 4096 + 4096;
        m.over_copy_bytes_private = 4096;
        m.render_content_makes = 2 + 1;
        m.render_content_make_nanos = 4_000_000 + 60_000_000;
        m.front_libraries_made = 2 + 1;
        m.front_libraries_found = 3;
        m.front_library_nanos = 900_000 + 400_000;
        m.back_libraries_made = 2 + 1;
        m.back_libraries_found = 1;
        m.back_library_nanos = 3_000_000 + 40_000_000;
        m.pipeline_link_nanos = 150_000 + 70_000;
        m.render_translation_nanos = 2_500_000 + 55_000_000;
        m.fragment_lowerings = 2 + 1;
        m.fragment_lowering_nanos = 1_800_000 + 50_000_000;
        fold(&mut folded, folded_counts(&m));
        assert_eq!(folded, folded_counts(&m).map(|(_, n)| n));
        let after = counts();
        let rose: Vec<u64> = (after.iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(
            rose,
            [
                3, 12288, 1, 4096, 1, 4096, 1, 4096, 1, 4096, 2, 8192, 1, 4096, 2, 8192, 5, 3,
                98_304, 9, 4, 4_250_000, 950_000, 6, 28_500_000, 5, 2, 3, 1, 2, 3, 9_000, 2, 3, 1,
                7, 5, 11, 2, 10, 4, 14_745_600, 5, 41_472_000, 3, 24_883_200, 3, 6, 13, 9, 4, 12,
                5, 8, 6, 19, 21, 17, 5, 10, 3, 3_145_728, 2_359_296, 786_432, 1_572_864, 786_432,
                786_432, 24, 10, 246, 18, 6, 5, 18_750_000, 3, 1_300_000, 6, 1, 1, 2, 1, 1, 25,
                102_400, 10, 20_480, 1, 5, 1_500_000, 10_000_000, 7, 2, 7_000_000, 7, 3, 5, 3_300,
                30, 5, 1, 6, 3_150, 3_310, 20, 2, 1, 12, 65, 9, 9, 10, 3, 3, 1, 1, 1, 5, 1, 8, 6,
                8192, 4096, 3, 64_000_000, 3, 3, 1_300_000, 3, 1, 43_000_000, 220_000, 57_500_000,
                3, 51_800_000
            ]
        );
        let named = over_copy_counts(&m).map(|(code, _)| code);
        let unique: std::collections::BTreeSet<&str> = named.iter().copied().collect();
        assert_eq!(unique.len(), OVER_COPY_METRICS, "{named:?}");
        assert!(
            named.iter().all(|code| code.starts_with("rt-over-cop")),
            "{named:?}"
        );
        let unkept = unkept_kind_counts(&m).map(|(code, _)| code);
        let unique: std::collections::BTreeSet<&str> = unkept.iter().copied().collect();
        assert_eq!(unique.len(), UNKEPT_KIND_METRICS, "{unkept:?}");
        for code in unkept {
            let cause = code.strip_prefix("rt-over-copies-unkept-kind-");
            let over = cause.map(|cause| format!("rt-over-copies-{cause}"));
            assert!(
                over.is_some_and(|over| named.contains(&over.as_str())),
                "{code} names no cause of the over-copies"
            );
        }
    }

    /// rt's command buffers by their wait from commit to scheduling, and its segments held for an
    /// event by their hold, go to the counts by their rise ([`folded_counts`], [`long_waits`]):
    /// the buckets under 32.768 ms together, then each bucket from there on, with the waits' sum.
    #[test]
    fn the_waits_to_scheduling_and_the_event_holds_fold_by_their_long_buckets() {
        let mut codes = COMMIT_TO_SCHEDULED_CODES.to_vec();
        codes.push(COMMIT_TO_SCHEDULED_NS_CODE);
        codes.extend(EVENT_HOLDS_CODES);
        let counts = || -> Vec<u64> {
            let all = crate::answer::counts();
            (codes.iter())
                .map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
                .collect()
        };
        let before = counts();
        let mut m = rt::Metrics::default();
        m.commit_to_scheduled[3] = 40;
        m.commit_to_scheduled[14] = 2;
        m.commit_to_scheduled[15] = 2;
        m.commit_to_scheduled[16] = 1;
        m.commit_to_scheduled[22] = 1;
        m.commit_to_scheduled_nanos = 4_500_000_000;
        m.event_holds[2] = 5;
        m.event_holds[16] = 3;
        let mut folded = [0; FOLDED_METRICS];
        fold(&mut folded, folded_counts(&m));
        m.commit_to_scheduled[3] += 10;
        m.commit_to_scheduled[17] = 1;
        m.commit_to_scheduled_nanos += 150_000_000;
        m.event_holds[16] += 1;
        m.event_holds[17] = 1;
        fold(&mut folded, folded_counts(&m));
        assert_eq!(folded, folded_counts(&m).map(|(_, n)| n));
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose[..9], [52, 2, 1, 1, 0, 0, 0, 0, 1]);
        assert_eq!(rose[9], 4_650_000_000);
        assert_eq!(rose[10..], [5, 0, 4, 1, 0, 0, 0, 0, 0]);
        let mut buckets = [0; 23];
        buckets[0] = 7;
        buckets[14] = 1;
        buckets[15] = 2;
        buckets[22] = 3;
        assert_eq!(long_waits(&buckets), [8, 2, 0, 0, 0, 0, 0, 0, 3]);
    }

    /// rt's submissions during frees and their nanoseconds go to the counts by their rise
    /// ([`folded_counts`]).
    #[test]
    fn the_submissions_during_frees_fold_by_their_rise() {
        let codes = [
            SUBMISSIONS_DURING_FREES_CODE,
            SUBMIT_CALL_NS_DURING_FREES_CODE,
        ];
        let counts = || {
            let all = crate::answer::counts();
            codes.map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
        };
        let before = counts();
        let mut m = rt::Metrics::default();
        m.submissions_during_frees = 3;
        m.submit_call_nanos_during_frees = 41_000_000;
        let mut folded = [0; FOLDED_METRICS];
        fold(&mut folded, folded_counts(&m));
        m.submissions_during_frees += 2;
        m.submit_call_nanos_during_frees += 9_500_000;
        fold(&mut folded, folded_counts(&m));
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, [5, 50_500_000]);
    }

    /// rt's held imports and its submissions that settled them go to the counts by their rise
    /// ([`folded_counts`]), and the most held at once and their bytes at their highest over the
    /// process's devices ([`highest_metrics`]).
    #[test]
    fn the_held_imports_fold_by_their_rise_and_the_most_at_its_highest() {
        let codes = [
            IMPORTS_HELD_CODE,
            IMPORT_SETTLES_CODE,
            IMPORTS_HELD_MOST_CODE,
            IMPORTS_HELD_BYTES_MOST_CODE,
        ];
        let counts = || {
            let all = crate::answer::counts();
            codes.map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
        };
        let before = counts();
        let mut folded = [0; FOLDED_METRICS];
        let mut highest = [0; HIGHEST_METRICS];
        let mut m = rt::Metrics::default();
        m.imports_held = 6;
        m.import_settles = 2;
        m.imports_held_max = 5;
        m.imports_held_bytes_max = 327_680;
        fold(&mut folded, folded_counts(&m));
        raise_to(&mut highest, highest_metrics(&m));
        m.imports_held += 3;
        m.import_settles += 1;
        fold(&mut folded, folded_counts(&m));
        raise_to(&mut highest, highest_metrics(&m));
        let mut second = rt::Metrics::default();
        second.imports_held_max = 4;
        second.imports_held_bytes_max = 1_048_576;
        raise_to(&mut highest, highest_metrics(&second));
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, [9, 3, 5, 1_048_576]);
    }

    /// The bytes rt copied for Managed buffers and for calls go to the counts by their rise
    /// ([`folded_counts`]).
    #[test]
    fn the_bytes_copied_fold_by_their_rise() {
        let codes = [MANAGED_COPY_BYTES_CODE, BYTES_COPIED_CODE];
        let counts = || {
            let all = crate::answer::counts();
            codes.map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
        };
        let before = counts();
        let mut m = rt::Metrics::default();
        m.managed_bytes_captured = 4096;
        m.bytes_copied = 70_000;
        let mut folded = [0; FOLDED_METRICS];
        fold(&mut folded, folded_counts(&m));
        m.managed_bytes_captured += 256;
        m.bytes_copied += 5000;
        fold(&mut folded, folded_counts(&m));
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, [4352, 75_000]);
    }

    /// rt's tiled fills and their bytes go to the counts by their rise ([`folded_counts`]).
    #[test]
    fn the_tiled_fills_fold_by_their_rise() {
        let codes = [TILED_FILLS_CODE, TILED_FILL_BYTES_CODE];
        let counts = || {
            let all = crate::answer::counts();
            codes.map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
        };
        let before = counts();
        let mut m = rt::Metrics::default();
        m.tiled_fills = 3;
        m.tiled_fill_bytes = 3 * 16_384;
        let mut folded = [0; FOLDED_METRICS];
        fold(&mut folded, folded_counts(&m));
        m.tiled_fills += 2;
        m.tiled_fill_bytes += 2 * 4_096;
        fold(&mut folded, folded_counts(&m));
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, [5, 57_344]);
    }

    /// rt's over-copies of the copy-ins and those draws took for rows, and its contents lowered
    /// for rows, their nanoseconds, those no dispatch runs and the dispatches that reached rows,
    /// go to the counts by their rise ([`folded_counts`]; the module's docs, "Its rows").
    #[test]
    fn the_rows_and_their_over_copies_fold_by_their_rise() {
        let codes = [
            OVER_COPIES_CAPTURED_CODE,
            OVER_COPIES_DRAW_ROWS_CODE,
            ROWS_CONTENTS_CODE,
            ROWS_CONTENT_NS_CODE,
            ROWS_CONTENTS_UNRUN_CODE,
            ROWS_DISPATCHES_CODE,
        ];
        let counts = || {
            let all = crate::answer::counts();
            codes.map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
        };
        let before = counts();
        let mut m = rt::Metrics::default();
        m.over_copies_captured = 2;
        m.over_copies_draw_rows = 7;
        m.rows_contents = 3;
        m.rows_content_nanos = 9_000_000;
        m.rows_contents_unrun = 1;
        m.rows_dispatches = 40;
        let mut folded = [0; FOLDED_METRICS];
        fold(&mut folded, folded_counts(&m));
        m.over_copies_captured += 1;
        m.rows_contents += 1;
        m.rows_content_nanos += 2_500_000;
        m.rows_dispatches += 25;
        fold(&mut folded, folded_counts(&m));
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, [3, 7, 4, 11_500_000, 1, 65]);
    }

    /// The longest content lowered for rows goes to the counts at its longest over the process's
    /// devices ([`note_highest_metrics`]): rt's maximum since a device was made, counted by its
    /// rise over the longest counted, so a second device whose longest is shorter leaves the
    /// count as it was and a longer one raises it to itself.
    #[test]
    fn the_longest_rows_content_counts_its_rise_over_the_longest_counted() {
        let count = || {
            (crate::answer::counts().iter())
                .find(|(c, _)| c == ROWS_CONTENT_NS_MOST_CODE)
                .map_or(0, |&(_, n)| n)
        };
        let before = count();
        let mut highest = [0; HIGHEST_METRICS];
        let mut m = rt::Metrics::default();
        m.rows_content_max_nanos = 4_200_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(count() - before, 4_200_000);
        let mut second = rt::Metrics::default();
        second.rows_content_max_nanos = 1_300_000;
        raise_to(&mut highest, highest_metrics(&second));
        assert_eq!(count() - before, 4_200_000);
        second.rows_content_max_nanos = 6_800_000;
        raise_to(&mut highest, highest_metrics(&second));
        assert_eq!(highest, [0, 0, 0, 0, 0, 0, 0, 0, 6_800_000, 0, 0, 0, 0]);
        assert_eq!(count() - before, 6_800_000);
    }

    /// The longest first-use wait goes to the counts at its longest over the process's devices
    /// ([`note_highest_metrics`]), as the heaviest render stage does: counted by its rise over the
    /// longest counted, so a device whose longest is shorter leaves the count as it was.
    #[test]
    fn the_longest_first_use_wait_counts_its_rise_over_the_longest_counted() {
        let count = || {
            (crate::answer::counts().iter())
                .find(|(c, _)| c == FIRST_USE_WAIT_MAX_NS_CODE)
                .map_or(0, |&(_, n)| n)
        };
        let before = count();
        let mut highest = [0; HIGHEST_METRICS];
        let mut m = rt::Metrics::default();
        m.first_use_variant_wait_max_nanos = 7_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(count() - before, 7_000);
        m.first_use_variant_wait_max_nanos = 2_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(highest, [0, 7_000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(count() - before, 7_000);
    }

    /// The driver's longest pipeline creation goes to the counts at its longest over the process's
    /// devices ([`note_highest_metrics`]), as the longest first-use wait does: counted by its rise
    /// over the longest counted, so a device whose longest is shorter leaves the count as it was.
    #[test]
    fn the_longest_pipeline_creation_counts_its_rise_over_the_longest_counted() {
        let count = || {
            (crate::answer::counts().iter())
                .find(|(c, _)| c == PIPELINE_CREATION_MAX_NS_CODE)
                .map_or(0, |&(_, n)| n)
        };
        let before = count();
        let mut highest = [0; HIGHEST_METRICS];
        let mut m = rt::Metrics::default();
        m.pipeline_creation_max_nanos = 7_000_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(count() - before, 7_000_000);
        m.pipeline_creation_max_nanos = 3_000_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(highest, [0, 0, 0, 0, 0, 0, 0, 0, 0, 7_000_000, 0, 0, 0]);
        assert_eq!(count() - before, 7_000_000);
    }

    /// The longest look in rt's cache directory goes to the counts at its longest over the
    /// process's devices ([`note_highest_metrics`]), as the longest pipeline creation does.
    #[test]
    fn the_longest_cache_lookup_counts_its_rise_over_the_longest_counted() {
        let count = || {
            (crate::answer::counts().iter())
                .find(|(c, _)| c == CACHE_LOOKUP_MAX_NS_CODE)
                .map_or(0, |&(_, n)| n)
        };
        let before = count();
        let mut highest = [0; HIGHEST_METRICS];
        let mut m = rt::Metrics::default();
        m.cache_lookup_max_nanos = 5_000_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(count() - before, 5_000_000);
        m.cache_lookup_max_nanos = 40_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(highest, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5_000_000, 0, 0]);
        assert_eq!(count() - before, 5_000_000);
    }

    /// The longest wait for an unfinished main pipeline goes to the counts at its longest over
    /// the process's devices ([`note_highest_metrics`]), apart from the variants' longest: counted
    /// by its rise over the longest counted, so a device whose longest is shorter leaves the count
    /// as it was.
    #[test]
    fn the_longest_unfinished_wait_counts_its_rise_over_the_longest_counted() {
        let count = || {
            (crate::answer::counts().iter())
                .find(|(c, _)| c == UNFINISHED_WAIT_MAX_NS_CODE)
                .map_or(0, |&(_, n)| n)
        };
        let before = count();
        let mut highest = [0; HIGHEST_METRICS];
        let mut m = rt::Metrics::default();
        m.first_use_unfinished_wait_max_nanos = 3_500_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(count() - before, 3_500_000);
        let mut second = rt::Metrics::default();
        second.first_use_unfinished_wait_max_nanos = 1_000_000;
        raise_to(&mut highest, highest_metrics(&second));
        second.first_use_unfinished_wait_max_nanos = 5_000_000;
        raise_to(&mut highest, highest_metrics(&second));
        assert_eq!(highest, [0, 0, 5_000_000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(count() - before, 5_000_000);
    }

    /// The longest a command buffer stayed committed and not yet scheduled goes to the counts at
    /// its longest over the process's devices ([`note_highest_metrics`]): rt's maximum since a
    /// device was made, counted by its rise over the longest counted, so a second device whose
    /// longest is shorter leaves the count as it was and a longer one raises it to itself.
    #[test]
    fn the_longest_unsubmitted_wait_counts_its_rise_over_the_longest_counted() {
        let count = || {
            (crate::answer::counts().iter())
                .find(|(c, _)| c == UNSUBMITTED_NS_MOST_CODE)
                .map_or(0, |&(_, n)| n)
        };
        let before = count();
        let mut highest = [0; HIGHEST_METRICS];
        let mut m = rt::Metrics::default();
        m.longest_unsubmitted_nanos = 2_400_000;
        raise_to(&mut highest, highest_metrics(&m));
        assert_eq!(count() - before, 2_400_000);
        let mut second = rt::Metrics::default();
        second.longest_unsubmitted_nanos = 700_000;
        raise_to(&mut highest, highest_metrics(&second));
        assert_eq!(count() - before, 2_400_000);
        second.longest_unsubmitted_nanos = 9_100_000;
        raise_to(&mut highest, highest_metrics(&second));
        assert_eq!(highest, [0, 0, 0, 9_100_000, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(count() - before, 9_100_000);
    }

    /// The longest render content make, front, back and link go to the counts at their highest
    /// ([`highest_metrics`]): rt's maxima since a device was made, so a second device's smaller
    /// one leaves each count as it was and a larger one raises it to itself.
    #[test]
    fn the_longest_render_make_parts_count_at_their_highest() {
        let codes = [
            RENDER_CONTENT_MAKE_MAX_NS_CODE,
            FRONT_LIBRARY_MAX_NS_CODE,
            BACK_LIBRARY_MAX_NS_CODE,
            PIPELINE_LINK_MAX_NS_CODE,
        ];
        let counts = || {
            let all = crate::answer::counts();
            codes.map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
        };
        let before = counts();
        let mut highest = [0; HIGHEST_METRICS];
        let mut m = rt::Metrics::default();
        m.render_content_make_max_nanos = 6_466_000;
        m.front_library_max_nanos = 1_200_000;
        m.back_library_max_nanos = 5_200_000;
        m.pipeline_link_max_nanos = 90_000;
        raise_to(&mut highest, highest_metrics(&m));
        let mut second = rt::Metrics::default();
        second.render_content_make_max_nanos = 10_705_000;
        second.front_library_max_nanos = 800_000;
        second.back_library_max_nanos = 5_200_000;
        second.pipeline_link_max_nanos = 110_000;
        raise_to(&mut highest, highest_metrics(&second));
        assert_eq!(
            highest,
            [
                0, 0, 0, 0, 10_705_000, 1_200_000, 5_200_000, 110_000, 0, 0, 0, 0, 0
            ]
        );
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, [10_705_000, 1_200_000, 5_200_000, 110_000]);
    }

    /// A make's parts are the rise of two reads around it ([`RenderMakeParts::since`]): each
    /// count and total its difference, each longest as the later read has it; and its line gives
    /// each, times in milliseconds to a tenth ([`RenderMakeParts::line`]).
    #[test]
    fn a_make_s_parts_are_the_rise_between_two_reads() {
        let mut m = rt::Metrics::default();
        m.render_content_makes = 4;
        m.render_content_make_nanos = 90_000_000;
        m.render_content_make_max_nanos = 60_000_000;
        m.front_libraries_made = 3;
        m.front_libraries_found = 1;
        m.front_library_nanos = 6_000_000;
        m.front_library_max_nanos = 4_000_000;
        m.back_libraries_made = 3;
        m.back_library_nanos = 70_000_000;
        m.back_library_max_nanos = 50_000_000;
        m.pipelines_linked = 4;
        m.pipeline_link_nanos = 2_000_000;
        m.pipeline_link_max_nanos = 800_000;
        m.pipeline_cache_lock_wait_nanos = 3_000_000;
        m.render_translation_nanos = 15_000_000;
        m.fragment_lowerings = 3;
        m.fragment_lowering_nanos = 9_000_000;
        let before = RenderMakeParts::of(&m);
        m.render_content_makes += 1;
        m.render_content_make_nanos += 646_600_000;
        m.render_content_make_max_nanos = 646_600_000;
        m.front_libraries_made += 1;
        m.front_library_nanos += 35_100_000;
        m.back_libraries_made += 1;
        m.back_library_nanos += 520_240_000;
        m.back_library_max_nanos = 520_240_000;
        m.pipelines_linked += 1;
        m.pipeline_link_nanos += 900_000;
        m.pipeline_link_max_nanos = 900_000;
        m.pipeline_cache_lock_wait_nanos += 212_300_000;
        m.render_translation_nanos += 80_000_000;
        m.fragment_lowerings += 1;
        m.fragment_lowering_nanos += 61_440_000;
        let made = RenderMakeParts::of(&m).since(&before);
        assert_eq!(
            made,
            RenderMakeParts {
                content_makes: 1,
                content_make_nanos: 646_600_000,
                content_make_max_nanos: 646_600_000,
                fronts_made: 1,
                fronts_found: 0,
                front_nanos: 35_100_000,
                front_max_nanos: 4_000_000,
                backs_made: 1,
                backs_found: 0,
                back_nanos: 520_240_000,
                back_max_nanos: 520_240_000,
                links: 1,
                link_nanos: 900_000,
                link_max_nanos: 900_000,
                cache_lock_wait_nanos: 212_300_000,
                render_translation_nanos: 80_000_000,
                fragment_lowerings: 1,
                fragment_lowering_nanos: 61_440_000,
            }
        );
        assert_eq!(
            made.line(),
            "contents 1 made in 646.6 ms (longest 646.6 ms), fronts 1 made 0 found in 35.1 ms \
             (longest 4.0 ms), backs 1 made 0 found in 520.2 ms (longest 520.2 ms), links 1 in \
             0.9 ms (longest 0.9 ms), pipeline cache lock waits 212.3 ms, render translation 80.0 \
             ms, fragment lowerings 1 in 61.4 ms"
        );
        assert_eq!(before.since(&RenderMakeParts::of(&m)).content_makes, 0);
    }

    /// Twenty-eight of rt's gauges go to the counts at their highest ([`note_gauges`]): each
    /// counted by its rise over the highest a look saw, so that one that falls leaves its count as
    /// it was and one that rises past it raises it, the pipeline cache's data falling as its
    /// reaper replaces a full cache with a fresh one, the resolve images as their textures drop,
    /// the plane stand-ins as their planes drop, the `RGB8_444_2P` textures' images of floats as
    /// their textures drop, the compiled kernels as their states drop while
    /// the map of compiled contents stays full, their `VkPipeline`s as work retires past the 64 a
    /// module keeps, the LOD clamp variants as their sampler states drop, the runs of level
    /// elements as their textures drop, the released textures over a Managed buffer's device copy
    /// as the next submission copies them back, the bytes handed to the block-maker thread as it
    /// frees them, the command buffers held unsubmitted and the releases behind them as they are
    /// submitted, and, on a device without the attachment feedback loop, the render pass objects
    /// as the contents and passes that held them go and the framebuffers as their passes' command
    /// buffers retire, the bytes rt holds in host memory as its Shared allocations are freed, and
    /// the textures and those copied over as their textures go, the textures' own imports of a
    /// dma-buf as their textures go, the graphics pipeline libraries as their contents go, and
    /// the textures that may be reached as rows of their buffer as their textures go.
    #[test]
    fn twenty_eight_gauges_count_at_their_highest() {
        let codes = [
            PREPROCESS_USED_MOST_CODE,
            PREPROCESS_IDLE_MOST_CODE,
            TEXTURE_BLOCK_HELD_MOST_CODE,
            PRIVATE_TAKE_MOST_CODE,
            PIPELINE_CACHE_MOST_CODE,
            RESOLVE_IMAGES_MOST_CODE,
            RESOLVE_IMAGE_BYTES_MOST_CODE,
            PLANE_STAND_INS_MOST_CODE,
            PLANE_STAND_IN_BYTES_MOST_CODE,
            YCBCR_FLOAT_IMAGES_MOST_CODE,
            YCBCR_FLOAT_IMAGE_BYTES_MOST_CODE,
            KERNELS_MOST_CODE,
            KERNEL_ENTRIES_MOST_CODE,
            KERNEL_VARIANTS_MOST_CODE,
            LOD_CLAMP_VARIANTS_MOST_CODE,
            LEVEL_ELEMENTS_MOST_CODE,
            MANAGED_OVERS_RELEASED_MOST_CODE,
            UNFREED_BYTES_MOST_CODE,
            UNSUBMITTED_COMMAND_BUFFERS_MOST_CODE,
            RELEASES_BEHIND_UNSUBMITTED_MOST_CODE,
            RENDER_PASSES_MOST_CODE,
            FRAMEBUFFERS_MOST_CODE,
            HOST_BYTES_MOST_CODE,
            TEXTURES_MOST_CODE,
            TEXTURES_COPIED_OVER_MOST_CODE,
            OVER_IMPORTS_MOST_CODE,
            LIBRARIES_MOST_CODE,
            ROWS_VIEWS_MOST_CODE,
        ];
        let counts = || {
            let all = crate::answer::counts();
            codes.map(|code| (all.iter()).find(|(c, _)| c == code).map_or(0, |&(_, n)| n))
        };
        let before = counts();
        let mut g = rt::Gauges::default();
        g.preprocess_used_bytes = 4 << 20;
        g.preprocess_idle_bytes = 64 << 20;
        g.texture_block_held_bytes = 48 << 20;
        g.private_take_bytes = 16 << 20;
        g.pipeline_cache_bytes = 30 << 20;
        g.resolve_images = 2;
        g.resolve_image_bytes = 8 << 20;
        g.plane_stand_ins = 2;
        g.plane_stand_in_bytes = 16 << 20;
        g.ycbcr_float_images = 1;
        g.ycbcr_float_image_bytes = 32 << 20;
        g.kernels = 1_100;
        g.kernel_entries = 1_024;
        g.kernel_variants = 90;
        g.lod_clamp_variants = 12;
        g.level_elements = 6;
        g.managed_overs_released = 3;
        g.unfreed_bytes = 96 << 20;
        g.unsubmitted_command_buffers = 2;
        g.releases_behind_unsubmitted = 40;
        g.render_passes = 5;
        g.framebuffers = 3;
        g.host_bytes = 256 << 20;
        g.textures = 500;
        g.textures_copied_over = 40;
        g.over_imports = 6;
        g.libraries = 24;
        g.rows_views = 11;
        let mut highest = [0; HIGHEST_GAUGES];
        raise_to(&mut highest, highest_gauges(&g));
        g.preprocess_used_bytes = 12 << 20;
        g.preprocess_idle_bytes = 0;
        g.texture_block_held_bytes = 32 << 20;
        g.pipeline_cache_bytes = 1 << 20;
        g.resolve_images = 1;
        g.resolve_image_bytes = 4 << 20;
        g.plane_stand_ins = 1;
        g.plane_stand_in_bytes = 8 << 20;
        g.ycbcr_float_images = 0;
        g.ycbcr_float_image_bytes = 0;
        g.kernels = 1_030;
        g.kernel_variants = 64;
        g.lod_clamp_variants = 3;
        g.level_elements = 2;
        g.managed_overs_released = 0;
        g.unfreed_bytes = 8 << 20;
        g.unsubmitted_command_buffers = 0;
        g.releases_behind_unsubmitted = 0;
        g.render_passes = 4;
        g.framebuffers = 1;
        g.host_bytes = 64 << 20;
        g.textures = 450;
        g.textures_copied_over = 30;
        g.over_imports = 2;
        g.libraries = 18;
        g.rows_views = 4;
        raise_to(&mut highest, highest_gauges(&g));
        g.pipeline_cache_bytes = 31 << 20;
        raise_to(&mut highest, highest_gauges(&g));
        g.resolve_images = 3;
        g.plane_stand_in_bytes = 24 << 20;
        g.ycbcr_float_images = 2;
        g.ycbcr_float_image_bytes = 16 << 20;
        g.kernels = 1_150;
        g.lod_clamp_variants = 40;
        g.level_elements = 9;
        g.managed_overs_released = 5;
        g.unsubmitted_command_buffers = 4;
        g.releases_behind_unsubmitted = 12;
        g.framebuffers = 6;
        g.host_bytes = 320 << 20;
        g.textures = 620;
        g.textures_copied_over = 35;
        g.over_imports = 9;
        g.libraries = 20;
        g.rows_views = 9;
        raise_to(&mut highest, highest_gauges(&g));
        assert_eq!(
            highest,
            [
                12 << 20,
                64 << 20,
                48 << 20,
                16 << 20,
                31 << 20,
                3,
                8 << 20,
                2,
                24 << 20,
                2,
                32 << 20,
                1_150,
                1_024,
                90,
                40,
                9,
                5,
                96 << 20,
                4,
                40,
                5,
                6,
                320 << 20,
                620,
                40,
                9,
                24,
                11
            ]
        );
        let after = counts();
        let rose: Vec<u64> = (after.iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, highest);
    }

    /// The Private peak keeps the whole read of rt's gauges that saw the most bytes of the pool's
    /// Private allocations ([`note_private_peak`]): a read of fewer bytes leaves it as it was,
    /// though its parts or its command buffers are higher, and a read of more replaces every part,
    /// though some of them are lower.
    #[test]
    fn the_private_peak_keeps_the_read_of_the_most_private_bytes() {
        let mut g = rt::Gauges::default();
        g.private_allocation_bytes = 96 << 20;
        g.texture_block_held_bytes = 48 << 20;
        g.private_take_held_bytes = 32 << 20;
        g.private_idle_bytes = 16 << 20;
        g.texture_block_bytes = 40 << 20;
        g.texture_own_bytes = 8 << 20;
        g.command_buffers = 12;
        let mut peak = PrivatePeak::default();
        raise_peak(&mut peak, &g);
        let first = PrivatePeak {
            private_allocation_bytes: 96 << 20,
            texture_block_held_bytes: 48 << 20,
            private_take_held_bytes: 32 << 20,
            private_idle_bytes: 16 << 20,
            texture_block_bytes: 40 << 20,
            texture_own_bytes: 8 << 20,
            command_buffers: 12,
        };
        assert_eq!(peak, first);
        let mut lower = g;
        lower.private_allocation_bytes = 80 << 20;
        lower.private_take_held_bytes = 64 << 20;
        lower.private_idle_bytes = 0;
        lower.texture_block_held_bytes = 16 << 20;
        lower.command_buffers = 40;
        raise_peak(&mut peak, &lower);
        assert_eq!(peak, first, "fewer Private bytes keep the peak");
        let mut higher = g;
        higher.private_allocation_bytes = 112 << 20;
        higher.texture_block_held_bytes = 32 << 20;
        higher.private_take_held_bytes = 64 << 20;
        higher.private_idle_bytes = 16 << 20;
        higher.texture_block_bytes = 30 << 20;
        higher.texture_own_bytes = 0;
        higher.command_buffers = 3;
        raise_peak(&mut peak, &higher);
        assert_eq!(peak, PrivatePeak::of(&higher));
        assert_eq!(
            peak.texture_block_held_bytes + peak.private_take_held_bytes + peak.private_idle_bytes,
            peak.private_allocation_bytes
        );
    }

    /// The raise of rt's refusal names its error's class before its values ([`rt_refused_raise`]):
    /// the logger's class of the raise's text, the kind of a line that names the raise, is one
    /// for two errors of one class that differ by a pixel format, and holds the class
    #[test]
    fn the_raise_of_rt_s_refusal_is_one_kind_a_class() {
        use crate::core::logging;

        let sel = "heapTextureSizeAndAlignWithDescriptor:";
        let heap = |pixel_format| rt::Error::Unsupported(rt::Gap::HeapTexture { pixel_format });
        let said = |format| {
            let raise = rt_refused_raise(sel, RtRefusal::Gap, &heap(format));
            raise.to_string()
        };
        let a = said(rt::PixelFormat::BGRA8Unorm);
        let b = said(rt::PixelFormat::Depth32Float);
        assert_eq!(logging::class(&a), logging::class(&b), "{a} / {b}");
        assert_eq!(
            logging::class(&a),
            "platform.raised: rt-refused-gap: HeapTexture"
        );
        assert!(a.contains("a heap texture of BGRA8Unorm"), "{a}");
    }

    /// Each over-copy's kind is logged once a process ([`first_seen`]): a kind a fold read before,
    /// of this device or another, is not logged again, nor one twice in one read; the rest go in
    /// rt's order.
    #[test]
    fn each_over_copy_kind_is_logged_once_a_process() {
        let mut logged = Vec::new();
        assert_eq!(first_seen(&mut logged, vec![3, 1, 3]), [3, 1]);
        assert_eq!(first_seen(&mut logged, vec![]), [0; 0]);
        assert_eq!(first_seen(&mut logged, vec![1, 4, 2, 4, 3]), [4, 2]);
        assert_eq!(logged, [3, 1, 4, 2]);
    }

    /// An over-copy's kind's line names each of its fields ([`over_copy_kind_line`]): the cause by
    /// its name in rt, a plane layout's with the check that found it, the pixel format by its
    /// Metal name and value, the size in texels, the usage's bits and the bytes per row.
    #[test]
    fn an_over_copy_kind_s_line_names_its_fields() {
        let usage = rt::TextureUsage::SHADER_READ | rt::TextureUsage::RENDER_TARGET;
        let line = over_copy_kind_line(
            rt::OverCause::Pitch,
            rt::PixelFormat::BGRA8Unorm,
            [1920, 1080],
            usage,
            7_808,
        );
        assert_eq!(
            line,
            "rt's first over-copy of a kind: cause Pitch, pixel format MTLPixelFormatBGRA8Unorm \
             (80), 1920 by 1080, usage 0x5, bytes per row 7808"
        );
        let line = over_copy_kind_line(
            rt::OverCause::PlaneLayout(rt::PlaneLayoutCause::Moved),
            rt::PixelFormat::BGRA8Unorm,
            [1920, 1080],
            usage,
            7_680,
        );
        assert_eq!(
            line,
            "rt's first over-copy of a kind: cause PlaneLayout(Moved), pixel format \
             MTLPixelFormatBGRA8Unorm (80), 1920 by 1080, usage 0x5, bytes per row 7680"
        );
    }

    /// The heaviest render stage past the kernels' bound goes to the counts at its highest
    /// ([`note_highest_metrics`]), as the gauges do: rt's maximum since a device was made, so a
    /// second device's smaller maximum leaves the count as it was and a larger one raises it to
    /// itself, never by the sum.
    #[test]
    fn the_heaviest_render_stage_past_the_bound_counts_at_its_highest() {
        let count = || {
            let all = crate::answer::counts();
            (all.iter())
                .find(|(c, _)| *c == RENDER_WEIGHT_PAST_KERNEL_BOUND_MOST_CODE)
                .map_or(0, |&(_, n)| n)
        };
        let before = count();
        let mut highest = [0; HIGHEST_METRICS];
        let mut first = rt::Metrics::default();
        first.render_weight_past_kernel_bound_max = 52_000;
        raise_to(&mut highest, highest_metrics(&first));
        raise_to(&mut highest, highest_metrics(&first));
        let mut second = rt::Metrics::default();
        second.render_weight_past_kernel_bound_max = 41_000;
        raise_to(&mut highest, highest_metrics(&second));
        second.render_weight_past_kernel_bound_max = 61_500;
        raise_to(&mut highest, highest_metrics(&second));
        assert_eq!(highest, [61_500, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(count() - before, 61_500);
    }

    /// The counts read the device the process made last ([`follow`]), on the GPU the test holds:
    /// two devices made in turn, the first let go of before the second is made
    /// (`RtPlatform::let_go_of_device`), each one's submissions read as its own as it is made and
    /// after its work, the first's no more once the second is made; and the over-copies folded
    /// are both devices' ([`fold_metrics`]).
    #[test]
    fn the_counts_read_each_device_made_in_turn_on_vulkan() {
        use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use crate::core::platform::device::GpuDevice as _;

        let platform = RtPlatform::new();
        let read = || metrics().map(|m| m.submissions);
        let over_copies = || {
            let all = crate::answer::counts();
            (all.iter())
                .find(|(code, _)| *code == OVER_COPIES_CODE)
                .map_or(0, |&(_, n)| n)
        };
        let counted = over_copies();
        let mut made: Vec<rt::Counters> = Vec::new();
        // Each command buffer fills a buffer, as rt submits nothing for one with no work, and
        // each commit is waited for before the next, so each is a submission of its own: the
        // first device's count differs from the second's at each read.
        for (turn, commits) in [(1, 8), (2, 1)] {
            let device = (platform.system_default_device()).expect("an rt device on the GPU");
            let counters = device.rt().counters();
            let own = || Some(counters.metrics().submissions);
            let others = || (made.iter()).map(|c| Some(c.metrics().submissions));
            assert_eq!(read(), own(), "device {turn} made: its count");
            let before = counters.metrics().submissions;
            let queue = device.new_command_queue().expect("a command queue");
            let filled = device.new_buffer_of_length(OnFault::Return, 4096, 0);
            let filled = filled.expect("never a raise").expect("a Shared buffer");
            for _ in 0..commits {
                let buffer = (queue.command_buffer(OnFault::Return))
                    .expect("never a raise")
                    .expect("a command buffer");
                let mut blit = buffer.rt().blit_command_encoder().expect("a blit encoder");
                blit.fill_buffer(filled.rt(), 0..4096, 0x5a)
                    .expect("a fill");
                blit.end_encoding();
                assert_eq!(buffer.commit(OnFault::Return), Ok(()));
                assert_eq!(buffer.wait_until_completed(OnFault::Return), Ok(()));
            }
            assert_eq!(read(), own(), "device {turn}'s work: its count");
            let rose = counters.metrics().submissions - before;
            assert!(
                rose >= commits,
                "device {turn}: {rose} submissions for {commits} commits"
            );
            assert!(
                others().all(|other| other != own()),
                "device {turn}: the devices' counts tell them apart: {:?} against {:?}",
                own(),
                others().collect::<Vec<_>>()
            );
            drop((filled, queue, device));
            assert_eq!(
                platform.let_go_of_device(std::time::Duration::from_secs(5)),
                Ok(())
            );
            made.push(counters);
        }
        fold_metrics();
        let copied: u64 = (made.iter()).map(|c| c.metrics().over_copies).sum();
        assert_eq!(over_copies() - counted, copied, "both devices' over-copies");
    }

    /// On the GPU the test holds, a save's copy of a standalone buffer is good only where its
    /// command buffer ended without an error: a blit that rt ends with one (it reads a texture of
    /// `Memoryless` storage) answers `None`, though its wait returned, and one that ran answers.
    /// The bytes a load writes into a buffer the CPU does not map are the ones a save then reads.
    #[test]
    fn a_standalone_buffer_s_failed_copy_is_no_copy_on_vulkan() {
        use crate::core::platform::device::GpuDevice as _;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let desc = TextureDesc {
            pixel_format: 70,
            width: 4,
            height: 4,
            usage: 0x4,
            // MTLResourceStorageModeMemoryless.
            resource_options: Some(0x30),
            ..TextureDesc::default()
        };
        let made = device.new_texture(on, &platform.texture_descriptor(&desc));
        let memoryless = made.expect("never a raise").expect("a memoryless texture");
        let out = device.new_buffer_of_length(on, 64, 0);
        let out = out.expect("never a raise").expect("a Shared buffer");
        let layout = rt::BufferLayout {
            offset: 0,
            bytes_per_row: 16,
            bytes_per_image: 64,
        };
        let failed = blit_alone(device.rt(), "test", |blit| {
            let from = rt::TexturePlace::default();
            blit.copy_from_texture_to_buffer(memoryless.rt(), from, [4, 4, 1], out.rt(), layout)
        });
        assert_eq!(failed, None, "its command buffer ended with an error");
        let ran = blit_alone(device.rt(), "test", |blit| {
            blit.fill_buffer(out.rt(), 0..64, 0x5a)
        });
        assert_eq!(ran, Some(()));

        // MTLResourceStorageModePrivate.
        let private = device.new_buffer_of_length(on, 5000, 0x20);
        let private = private.expect("never a raise").expect("a Private buffer");
        assert!(private.rt().contents().is_none());
        let bytes: Vec<u8> = (0..5000_u32).map(|at| at.to_le_bytes()[0]).collect();
        assert!(device.write_standalone_buffer(&private, &bytes));
        assert_eq!(device.read_standalone_buffer(&private), Ok(Some(bytes)));
        assert!(!device.write_standalone_buffer(&private, &[0; 16]));
    }

    /// The threads the runtime starts with a device are those whose panic ends the process
    /// ([`RUNTIME_THREADS`]): one it renames or adds is to be named there too, or left out with its
    /// reason, as the one that empties a removed store's directory is, which nothing waits for
    #[test]
    fn the_runtime_s_threads_are_the_ones_named_on_vulkan() {
        let platform = RtPlatform::new();
        let _device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let mut named: Vec<String> = (crate::os::thread_times().into_iter())
            .map(|thread| thread.name)
            .filter(|name| name.starts_with("m2v-") && !name.starts_with("m2v-store-"))
            .collect();
        named.sort_unstable();
        let mut known = RUNTIME_THREADS;
        known.sort_unstable();
        assert_eq!(named, known);
    }

    /// The rt platform's device on the GPU the test holds: made once and answered at every ask,
    /// its registry ID opening it again; its answers bounded by its GPU, its texture-buffer
    /// alignments and `maxThreadgroupMemoryLength` rt's; its queues, events and fences made; the
    /// guest's texture indices granted, twice without a refusal (the codes a reservation can
    /// count unchanged, whatever another thread counts meanwhile, as the gauges' look does); a heap
    /// texture's size rt's, and a shape rt or Metal refuses a counted raise, never 0 bytes at 0;
    /// every creator of an unbuilt piece nil and counted.
    #[test]
    fn the_device_and_its_answers_on_vulkan() {
        use crate::core::platform::device::GpuDevice as _;
        let platform = RtPlatform::new();
        let device = platform
            .system_default_device()
            .expect("an rt device on the GPU the test holds");
        let again = platform.system_default_device().expect("the same device");
        assert_eq!(again.id(), device.id());
        let caps = device.caps();
        assert_eq!(
            platform.open_device(caps.registry_id).map(|d| d.id()),
            Some(device.id())
        );
        assert!(platform.open_device(caps.registry_id ^ 1).is_none());
        let limits = device.facts().limits;
        assert!(caps.limits.max_texture_width_2d <= u64::from(limits.max_image_dimension2_d));
        // maxThreadgroupMemoryLength is rt's: the device's maxComputeSharedMemorySize less rt's
        // 4-byte vote word, rounded down to 16, at most Metal's 32 KiB (rt's
        // `Device::max_threadgroup_memory_length` docs); 32,752 on a device of 32,768 bytes.
        let told = caps.limits.max_threadgroup_memory_length;
        let shared = u64::from(limits.max_compute_shared_memory_size);
        eprintln!("maxThreadgroupMemoryLength {told} of maxComputeSharedMemorySize {shared}");
        assert_eq!(told, u64::from(device.rt().max_threadgroup_memory_length()));
        assert_eq!(told, (shared.saturating_sub(4) / 16 * 16).min(32768));
        assert!(caps.sample_counts[0] == Ok(true));
        let page = SizeAndAlign {
            size: device.facts().page_size,
            align: 256,
        };
        let on = OnFault::Die;
        assert_eq!(caps.heap_buffer_page_private(on), Ok(page));
        let identity = device.identity_caps();
        assert_eq!(
            identity.formats.len(),
            crate::core::platform::caps::SDK_PIXEL_FORMATS.len()
        );
        // The linear texture alignments are the largest format's, and BGRA8's is the device's
        // linear row rounding.
        let largest = (identity.formats.iter())
            .filter_map(|f| f.linear_alignment)
            .fold(16, u64::max);
        assert_eq!(caps.limits.linear_texture_alignment_bytes, largest);
        assert_eq!(caps.limits.device_linear_texture_alignment_bytes, largest);
        assert_eq!(caps.limits.iosurface_texture_alignment_bytes, largest);
        assert_eq!(
            caps.min_linear_alignment_bgra8(),
            Ok(device.linear_row_alignment())
        );
        // Each texture-buffer format answers rt's texture-buffer alignment of it, where rt
        // answers one, and none answers 0; a format Metal answers none of answers none.
        let texel_formats = crate::core::platform::caps::TEXTURE_BUFFER_FORMATS;
        for answers in &identity.formats {
            let rt_answer = texture_buffer_alignment(device.rt(), answers.format);
            let answered = answers.texture_buffer_alignment;
            assert_ne!(answered, Some(0), "format {}", answers.format);
            match texel_formats.contains(&answers.format) {
                true if rt_answer.is_some() => assert_eq!(answered, rt_answer),
                true => {}
                false => assert_eq!(answered, None, "format {}", answers.format),
            }
        }
        let texel_answers: Vec<(u64, u64)> = (identity.formats.iter())
            .filter_map(|f| Some((f.format, f.texture_buffer_alignment?)))
            .collect();
        eprintln!("texture-buffer alignments (format, bytes): {texel_answers:?}");
        assert!(device.own_memory_budget() > 0);
        assert!(device.memory_heaps_total() >= device.own_memory_budget());
        assert!(device.linear_row_alignment() > 0);
        assert!(device.new_command_queue().is_some());
        assert!(device.new_command_queue_unshared().is_some());
        assert!(matches!(device.new_event(OnFault::Return), Ok(Some(_))));
        assert!(matches!(device.new_fence(), Ok(Some(_))));
        let guests: Vec<u64> = (1..=16320).collect();
        // What a reservation can count: rt's refusals, by kind, and its unbuilt pieces'. Another
        // thread counts its own meanwhile (the gauges' look, `rt_platform::gauge_log`), as here.
        let reservable: Vec<&str> = (RtRefusal::ALL.iter().map(|kind| kind.code()))
            .chain([Unbuilt::Icb.code(), Unbuilt::ResourceType.code()])
            .collect();
        let reserve_counts = || {
            let all = crate::answer::counts();
            let count = |code: &&str| (all.iter()).find(|(c, _)| c == code).map_or(0, |(_, n)| *n);
            reservable.iter().map(count).collect::<Vec<u64>>()
        };
        let before = reserve_counts();
        crate::answer::count_kind("a-count-of-another-thread");
        assert_eq!(device.reserve_resource_indices(0, &guests), Ok(()));
        assert_eq!(device.reserve_resource_indices(0, &guests[..64]), Ok(()));
        assert_eq!(reserve_counts(), before);
        let sparse = HeapDesc {
            size: 0x4000,
            heap_type: 2,
            options: vec![OptionSet::StorageMode(2)],
            pinned_gpu_address: None,
            pin_block: None,
        };
        let (made, relayed) = relaying_gaps(|| device.new_heap(&sparse));
        assert!(made.is_ok_and(|made| made.heap.is_none()) && relayed);
        assert!(device.new_library(&[]).is_ok_and(|made| made.is_err()));
        let texture = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: 64,
            height: 64,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        });
        let sized = device.heap_texture_size_and_align(&texture);
        let Ok(SizeAndAlign { size, align }) = sized else {
            panic!("no size: {sized:?}");
        };
        assert!(
            size >= 64 * 64 * 4 && align.is_power_of_two(),
            "{size} at {align}"
        );
        let counted = |code: &str| {
            (crate::answer::counts().into_iter())
                .find(|(c, _)| c == code)
                .map_or(0, |(_, n)| n)
        };
        let metal = RtRefusal::Refused.code();
        let before = counted(metal);
        let refused = [
            TextureDesc {
                texture_type: 99,
                ..TextureDesc::default()
            },
            TextureDesc {
                width: 0,
                ..TextureDesc::default()
            },
        ];
        for shape in refused {
            let descriptor = platform.texture_descriptor(&shape);
            let asked = device.heap_texture_size_and_align(&descriptor);
            assert!(asked.is_err(), "{shape:?}: {asked:?}");
        }
        assert_eq!(counted(metal), before + 2);

        let bgra8 = device.pixel_format_info(80);
        assert_eq!(bgra8.name.as_deref(), Some("MTLPixelFormatBGRA8Unorm"));
    }
}
