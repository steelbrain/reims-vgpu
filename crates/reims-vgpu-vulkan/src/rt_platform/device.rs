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
//! among them is the library's (`crate::device_choice::chosen`): the device the host's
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
//! `rt_present_fences`), those of a wait for a present to show (`PRESENT_WAIT`), and that of
//! FIFO_LATEST_READY ([`FIFO_LATEST_READY`]), which is off on Windows for now
//! ([`latest_ready_extension`]), each where the device lists it with its feature;
//! `VK_KHR_surface` and `VK_KHR_swapchain` are rt's floor's. A display's window presents through a
//! swapchain on the device (`super::swapchain`), which keeps the instance, and the device's DRM
//! nodes tell its window whether the compositor composites on this GPU
//! ([`RtDevice::composited_here`]).
//!
//! **Its registry ID** folds its `deviceUUID` (`super::answers::registry_id`).
//!
//! **Its counts.** What rt counts of its device (`Metrics`) and what it holds now (`Gauges`) go to
//! the process's counts lines (`crate::answer::write_counts`) under the codes of the tables below,
//! each beside rt's field of it, whose doc says what it counts. A metric is folded in by its
//! rise since the last fold ([`fold_metrics`]), a degradation or a measure ([`Figure`]); rt's
//! maxima ([`note_highest_metrics`]) and the gauges ([`note_gauges`]) are on the line at their
//! highest over the process's devices. A gauge's highest is the highest a look saw: a value rt held
//! between two looks is not seen. Only codes above zero are on a line, so an absent one reads as 0.
//! Nanoseconds are each thread's own, so where calls overlap their sum passes the time that went
//! by.

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use ash::vk;
use metal2vulkan_runtime as rt;

use crate::core::num::{ToU64 as _, ToUsize as _};
use crate::core::platform::caps::{self, DeviceCaps, IdentityCaps, SAMPLE_COUNTS};
use crate::core::platform::device::{
    GpuDevice, METAL_MAX_COMMAND_BUFFER_COUNT, NoCopyDeallocator, Owner, SettleBounds, Settled,
};
use crate::core::platform::host_range::HostRange;
use crate::core::platform::icb::{KeptCommands, LiveStates};
use crate::core::platform::os::Clock as _;
use crate::core::platform::stage::StageFills;
use crate::core::platform::types::{ArgumentLayout, NsErrorText, PixelFormatInfo, SizeAndAlign};
use crate::core::platform::values::{
    ArgumentDesc, BufferDesc, DepthStencilDesc, FullComputePipelineDesc,
    FullMeshRenderPipelineDesc, FullRenderPipelineDesc, HeapDesc, HeapMade, IcbDesc, NilCause,
    RenderPipelineDesc, SamplerDesc,
};
use crate::core::platform::{Handle, Platform};
use crate::core::raise::{Raise, RaiseResult};
use crate::gpu::caps::METAL_LINEAR_ALIGNMENT;
use crate::gpu::device::{HEAP_DESCRIPTOR_OPTIONS, descriptor_options};
use crate::gpu::identity;
use crate::recorder::recorded;

use super::answers::{self, Facts};
use super::argument;
use super::buffer::{self, KnownBlocks};
use super::command::DeviceLoss;
use super::guess::Guessed;
use super::heap;
use super::library::{self, RtLibrary};
use super::owed_merges::OwedMerges;
use super::pipeline::{self, Numbering};
use super::queue::RtQueue;
use super::render_pipeline;
use super::stage::StageKey;
use super::texture::OwnIndices;
use super::unbuilt::{RtRefusal, Unbuilt, refuse, refused_as, refused_error, rt_refused};
use super::{RtObj, RtPlatform};

/// The log target of the device's lines.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// The runtime's thread that submits a device's work.
const SUBMIT_THREAD: &str = "m2v-submit";

/// The threads the runtime serves a device with, which it starts itself with the device: the one
/// that submits, the one that hears of each completion, the one that does its work for what the
/// host makes due while it waits on the GPU, the one that destroys, the one that makes memory and
/// the one that reads and writes the cache directory. A panic on any of them ends the process
/// (architecture 6.5): without one of the first five the device is of no more use, and without the
/// last no shader made from then on is kept for the next start. The runtime's other threads end
/// with a call that waits for them, which their panic goes on in, or do nothing a caller waits for.
pub const RUNTIME_THREADS: [&str; 6] = [
    SUBMIT_THREAD,
    "m2v-complete",
    "m2v-host",
    "m2v-reaper",
    "m2v-blocks",
    "m2v-cache",
];

/// The runtime's threads that take the place of the one that hears of each completion while a
/// handler keeps that one, as many as it starts for the purpose, all of this name.
pub const STANDBY_THREADS: &str = "m2v-standby";

/// Whether a thread of the runtime's named `name` serves a device: one of those it starts with it
/// ([`RUNTIME_THREADS`]) or of those it starts in their place ([`STANDBY_THREADS`]).
pub fn serves_a_device(name: &str) -> bool {
    RUNTIME_THREADS.contains(&name) || name == STANDBY_THREADS
}

/// One of rt's figures on the counts line.
struct Figure {
    /// Its code.
    code: &'static str,
    /// Its value in one read of rt's.
    now: u64,
    /// Whether it counts a degradation, a way rt took instead of the one Metal takes or a failure
    /// it went on past; every other one is a measure of the work done.
    degrades: bool,
}

/// The figure of the code `code`, `now` in a read of rt's: a measure of the work done.
fn measure((code, now): (&'static str, u64)) -> Figure {
    Figure {
        code,
        now,
        degrades: false,
    }
}

/// The function that gives rt's `Metrics` or `Gauges` of one read as figures of the counts line: a
/// row's code, rt's field, whose doc in metal2vulkan-runtime's `counters.rs` says what it counts,
/// and `degrades` where it counts a degradation. A comment says what rt's doc does not.
macro_rules! counts {
    (
        $(#[$of:meta])* $all:ident($from:ty):
        $($code:literal $field:ident $(, $degrades:ident)?;)+
    ) => {
        $(#[$of])*
        fn $all(from: &$from) -> Vec<Figure> {
            vec![$(Figure {
                code: $code,
                now: from.$field,
                degrades: counts!(@ $($degrades)?),
            }),+]
        }
    };
    (@) => { false };
    (@ degrades) => { true };
}

counts! {
    /// The metrics of rt's that each count one thing ([`folded_counts`] adds the rest).
    one_field_counts(rt::Metrics):
    "rt-over-copy-bytes-shared" over_copy_bytes_shared;
    "rt-over-copy-bytes-private" over_copy_bytes_private;
    // The copies whose kind `note_over_copy_kinds` cannot log; `unkept_kind_counts` has their
    // causes.
    "rt-over-copies-unkept-kind" over_copies_unkept_kind, degrades;
    "rt-over-copy-batches" over_copy_batches;
    "rt-managed-copy-bytes" managed_bytes_captured;
    "rt-bytes-copied" bytes_copied;
    "rt-held-for-room" held_for_room, degrades;
    // The guest's command buffers and the host's: each is one submission, whatever it is cut into.
    "rt-jobs-within-command-buffers" jobs_within_command_buffers;
    "rt-cache-writes-dropped" cache_writes_dropped, degrades;
    "rt-cache-bytes-written" cache_bytes_written;
    "rt-translations" translations;
    "rt-translations-loaded" translations_loaded;
    "rt-translation-ns" translation_nanos;
    "rt-cache-lookup-ns" cache_lookup_nanos;
    "rt-pipeline-cache-part-read-ns" pipeline_cache_part_read_nanos;
    "rt-pipelines-created" pipelines_created;
    "rt-pipeline-creation-ns" pipeline_creation_nanos;
    "rt-pipeline-cache-hits" pipeline_cache_hits;
    "rt-pipeline-cache-misses" pipeline_cache_misses;
    // 0, as the libraries' are, where rt's floor answers no `pipeline_libraries`: AMD's drivers
    // among them, which rt's driver-bug table lists.
    "rt-pipelines-linked" pipelines_linked;
    "rt-libraries-made" libraries_made;
    "rt-render-content-makes" render_content_makes;
    "rt-render-content-make-ns" render_content_make_nanos;
    "rt-front-libraries-made" front_libraries_made;
    "rt-front-libraries-found" front_libraries_found;
    "rt-front-library-ns" front_library_nanos;
    "rt-back-libraries-made" back_libraries_made;
    "rt-back-libraries-found" back_libraries_found;
    "rt-back-library-ns" back_library_nanos;
    "rt-pipeline-link-ns" pipeline_link_nanos;
    "rt-render-translation-ns" render_translation_nanos;
    "rt-fragment-lowerings" fragment_lowerings;
    "rt-fragment-lowering-ns" fragment_lowering_nanos;
    "rt-render-records-read" render_records_read;
    "rt-render-records-stale" render_records_stale, degrades;
    "rt-render-makes-past-kernel-bound" render_makes_past_kernel_bound, degrades;
    // Of these and of the unfinished pipelines' below, reims-vgpu's slow answers count those that
    // met a guest answer of a frame or more (`super::overlap`).
    "rt-first-use-variant-waits" first_use_variant_waits;
    "rt-first-use-variant-wait-ns" first_use_variant_wait_nanos;
    // rt's finishes that failed (`Metrics::failed_finishes`) are not here: the device counts each
    // as the create's late failure, reims-vgpu's `pipeline-finish-failed`, with the raises and
    // deaths of one that rt never sees (`super::pipeline`, "Its main pipeline").
    "rt-finished-pipelines" finished_pipelines;
    "rt-finished-pipeline-ns" finished_pipeline_nanos;
    // The guest's states' alone: the display finishes its own pipelines before it keeps them.
    "rt-first-use-unfinished-waits" first_use_unfinished_waits;
    "rt-first-use-unfinished-wait-ns" first_use_unfinished_wait_nanos;
    "rt-commit-to-scheduled-ns" commit_to_scheduled_nanos;
    "rt-submissions-during-frees" submissions_during_frees;
    "rt-submit-call-ns-during-frees" submit_call_nanos_during_frees;
    "rt-tiled-fills" tiled_fills;
    "rt-tiled-fill-bytes" tiled_fill_bytes;
    "rt-over-copies-captured" over_copies_captured;
    "rt-rows-contents" rows_contents;
    "rt-rows-content-ns" rows_content_nanos;
    "rt-rows-dispatches" rows_dispatches;
    "rt-imports-held" imports_held;
    "rt-import-settles" import_settles;
    // One each 5 s in which work was in flight and none of it completed: a stall that long, which
    // on NVIDIA's driver may be a loss it tells nobody about.
    "rt-loss-asks" loss_asks, degrades;
    // These five stay 0 where the Shared memory type is host-coherent, as on every GPU this
    // project's tests and boots run on.
    "rt-shared-flushes" shared_flushes;
    "rt-shared-flushed-bytes" shared_flushed_bytes;
    "rt-shared-invalidates" shared_invalidates;
    "rt-shared-invalidated-bytes" shared_invalidated_bytes;
    "rt-shared-coherence-failures" shared_coherence_failures, degrades;
    // The textures whose texels a driver may read scrambled, as it may keep the buffer under them
    // compressed: on a card whose memory the host sees too little of to take any of it for buffers,
    // over a heap's buffer, and over one in a block taken without the word that it holds buffers
    // alone ([`buffer::BlockHolds`]), which the guest's bundle and this library always give.
    "rt-textures-over-compressible-no-type" textures_over_compressible_no_type, degrades;
    "rt-textures-over-compressible-heap" textures_over_compressible_heap, degrades;
    "rt-textures-over-compressible-block" textures_over_compressible_block, degrades;
    // `super::buffer`'s `RestoreFence`.
    "rt-restoring-makes" restoring_makes;
    "rt-restoring-make-drain-ns" restoring_make_drain_nanos;
    "rt-restoring-make-wait-ns" restoring_make_wait_nanos;
    "rt-restoring-make-wait-submissions" restoring_make_wait_submissions;
    "rt-restoring-makes-shared" restoring_makes_shared;
    "rt-restoring-make-shared-wait-ns" restoring_make_shared_wait_nanos;
    "rt-allocation-retries" allocation_retries, degrades;
    "rt-allocation-retries-made" allocation_retries_made;
    "rt-ring-spills" ring_spills, degrades;
    // Rising with `rt-idle-frees-over-bound`: blocks a program takes and returns again and again,
    // each let go of between.
    "rt-shared-remade-after-frees" shared_remade_after_frees;
    "rt-private-remade-after-frees" private_remade_after_frees;
    "rt-shared-long-reuses" shared_long_reuses;
    "rt-submit-barriers" submit_barriers;
    "rt-managed-over-releases" managed_over_releases;
    "rt-managed-over-release-copies" managed_over_release_copies;
    "rt-exported-blocks-addressed" exported_blocks_addressed;
    "rt-pipeline-caches-replaced" pipeline_caches_replaced, degrades;
    "rt-pipeline-cache-writes-skipped" pipeline_cache_writes_skipped, degrades;
    "rt-pipeline-cache-looks-skipped" pipeline_cache_looks_skipped;
    "rt-creations-before-seed" creations_before_seed, degrades;
    "rt-emulated-simdgroup-dispatches" emulated_simdgroup_dispatches, degrades;
    "rt-kernel-makes-dropped" kernel_makes_dropped;
    "rt-resolves" resolves;
    "rt-resolve-copies" resolve_copies, degrades;
    "rt-resolve-copy-bytes" resolve_copy_bytes;
    // An ASTC, ETC2, EAC or PVRTC texture the device has no format of, or no Vulkan format is of: its
    // blocks and an image of plain texels, where Metal's sampler reads the blocks
    // (docs/accuracy-ledger.md).
    "rt-texture-unpacks" texture_unpacks, degrades;
    "rt-aside-copies" aside_copies, degrades;
    "rt-aside-copy-bytes" aside_copy_bytes;
    "rt-plane-copies-in" plane_copies_in, degrades;
    "rt-plane-copy-in-bytes" plane_copy_in_bytes;
    "rt-plane-copies-out" plane_copies_out, degrades;
    "rt-plane-copy-out-bytes" plane_copy_out_bytes;
    "rt-ycbcr-load-draws" ycbcr_load_draws;
    "rt-ycbcr-store-draws" ycbcr_store_draws;
    "rt-partial-variant-whole-grids" partial_variant_whole_grids;
    "rt-partial-variant-ragged-grids" partial_variant_ragged_grids;
    "rt-extended-view-dispatches" extended_view_dispatches;
    // Windows' alone (`super::d3d11_surface`).
    "rt-d3d11-plane-submissions" d3d11_plane_submissions;
    "rt-d3d11-plane-parts" d3d11_plane_parts;
    "rt-level-field-commands" level_field_commands;
    "rt-heap-moves" heap_moves;
    "rt-home-moves" home_moves;
    "rt-attachment-loop-reads" attachment_loop_reads;
    // The render targets a pass read that an earlier pass had left ready for it: each is two
    // layout moves of a whole image that were not made.
    "rt-feedback-layouts-found" feedback_layouts_found;
    "rt-attachment-in-place-reads" attachment_in_place_reads;
    "rt-in-pass-barriers" in_pass_barriers;
    // The passes whose first draw waits for the GPU work before them at the pass's start, by why
    // (`Metrics::early_passes_vertex_texture`); every other pass waits where a draw needs it.
    "rt-early-passes-vertex-texture" early_passes_vertex_texture;
    "rt-early-passes-vertex-write" early_passes_vertex_write;
    "rt-early-passes-vertex-address" early_passes_vertex_address;
    "rt-early-passes-execution" early_passes_execution;
    "rt-early-passes-remembered" early_passes_remembered;
    // The render passes that began with no wait at all, as they share nothing with those before
    // them, of every encoder's: compute, blit and render.
    "rt-passes-apart" passes_apart;
    "rt-passes" passes;
    "rt-unread-texture-declarations" unread_texture_declarations, degrades;
    "rt-sparse-binds" sparse_binds;
    "rt-attachment-read-copies" attachment_read_copies, degrades;
    // Split two ways, each summing to this: by read (at the fragment's own pixel, of the whole
    // texture), and by moment (first in the pass, after a barrier, beyond what a shadow held).
    "rt-attachment-read-copy-bytes" attachment_read_copy_bytes;
    "rt-attachment-read-copy-bytes-own-pixel" attachment_read_copy_bytes_own_pixel;
    "rt-attachment-read-copy-bytes-whole-texture" attachment_read_copy_bytes_whole_texture;
    "rt-attachment-read-copy-bytes-first-in-pass" attachment_read_copy_bytes_first_in_pass;
    "rt-attachment-read-copy-bytes-after-barrier" attachment_read_copy_bytes_after_barrier;
    "rt-attachment-read-copy-bytes-beyond-held" attachment_read_copy_bytes_beyond_held;
    "rt-stencil-bit-draws" stencil_bit_draws, degrades;
    "rt-indirect-executions" indirect_executions;
    "rt-indirect-execution-commands" indirect_execution_commands;
    "rt-heap-word-runs" heap_word_runs;
    "rt-tested-word-runs" tested_word_runs;
}

counts! {
    /// rt's maxima since the device was made, on the counts line at their highest over the
    /// process's devices ([`note_highest_metrics`]).
    highest_metrics(rt::Metrics):
    "rt-render-weight-past-kernel-bound-most" render_weight_past_kernel_bound_max;
    "rt-first-use-variant-wait-max-ns" first_use_variant_wait_max_nanos;
    "rt-first-use-unfinished-wait-max-ns" first_use_unfinished_wait_max_nanos;
    "rt-unsubmitted-ns-most" longest_unsubmitted_nanos;
    "rt-render-content-make-max-ns" render_content_make_max_nanos;
    "rt-front-library-max-ns" front_library_max_nanos;
    "rt-back-library-max-ns" back_library_max_nanos;
    "rt-pipeline-link-max-ns" pipeline_link_max_nanos;
    "rt-rows-content-ns-most" rows_content_max_nanos;
    "rt-pipeline-creation-max-ns" pipeline_creation_max_nanos;
    "rt-cache-lookup-max-ns" cache_lookup_max_nanos;
    "rt-pipeline-cache-part-read-max-ns" pipeline_cache_part_read_max_nanos;
    "rt-imports-held-most" imports_held_max;
    "rt-imports-held-bytes-most" imports_held_bytes_max;
}

counts! {
    /// rt's gauges, on the counts line at the most a look saw ([`note_gauges`]).
    highest_gauges(rt::Gauges):
    "rt-preprocess-used-bytes-most" preprocess_used_bytes;
    "rt-preprocess-idle-bytes-most" preprocess_idle_bytes;
    "rt-texture-block-held-bytes-most" texture_block_held_bytes;
    "rt-private-take-bytes-most" private_take_bytes;
    "rt-pipeline-cache-bytes-most" pipeline_cache_bytes;
    "rt-resolve-images-most" resolve_images;
    "rt-resolve-image-bytes-most" resolve_image_bytes;
    "rt-plane-stand-ins-most" plane_stand_ins;
    "rt-plane-stand-in-bytes-most" plane_stand_in_bytes;
    "rt-ycbcr-float-images-most" ycbcr_float_images;
    "rt-ycbcr-float-image-bytes-most" ycbcr_float_image_bytes;
    "rt-kernels-most" kernels;
    "rt-kernel-entries-most" kernel_entries;
    "rt-kernel-variants-most" kernel_variants;
    "rt-lod-clamp-variants-most" lod_clamp_variants;
    "rt-level-elements-most" level_elements;
    "rt-managed-overs-released-most" managed_overs_released;
    "rt-unfreed-bytes-most" unfreed_bytes;
    "rt-unsubmitted-command-buffers-most" unsubmitted_command_buffers;
    "rt-releases-behind-unsubmitted-most" releases_behind_unsubmitted;
    "rt-render-passes-most" render_passes;
    "rt-framebuffers-most" framebuffers;
    "rt-host-bytes-most" host_bytes;
    "rt-textures-most" textures;
    "rt-textures-copied-over-most" textures_copied_over;
    "rt-over-imports-most" over_imports;
    "rt-libraries-most" libraries;
    "rt-rows-views-most" rows_views;
}

/// The codes of rt's command buffers by the span from their commit to their scheduling
/// (`Metrics::commit_to_scheduled`), as the counts line carries rt's stage buckets
/// ([`long_waits`]): those under 32.768 ms together, then 32.768 to 65.536 ms, 65.536 to 131.072
/// ms, 131.072 to 262.144 ms, 262.144 to 524.288 ms, 524.288 to 1,048.576 ms, 1,048.576 to
/// 2,097.152 ms, 2,097.152 to 4,194.304 ms, and 4,194.304 ms or more.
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

/// The codes of the segments rt's submit thread held for an event's value that neither the host had
/// set nor a submitted signal promised, by the span of each hold (`Metrics::event_holds`), in
/// [`COMMIT_TO_SCHEDULED_CODES`]' buckets ([`long_waits`]).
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

/// The codes of rt's idle allocations freed, Shared and Private together, by how long each had been
/// idle as its free began (`Metrics::idle_frees_by_age`), in its buckets' order: under 250 ms, 250
/// to 275 ms, 275 to 350 ms, 350 to 500 ms, 500 ms to 1 s, and 1 s or more.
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
/// (freed for an allocation whose first call failed for want of it), spilled (a spilled allocation
/// that emptied) and over bound (the oldest idle long allocation of a class whose idle long
/// allocations held more than 256 MiB).
pub const IDLE_FREES_BY_CAUSE_CODES: [&str; 5] = [
    "rt-idle-frees-passed-over",
    "rt-idle-frees-quiet",
    "rt-idle-frees-short-of-memory",
    "rt-idle-frees-spilled",
    "rt-idle-frees-over-bound",
];

/// rt's first stage bucket the counts line carries on its own ([`long_waits`]): spans from 2^15
/// us, 32.768 ms.
const LONG_WAIT_BUCKET: usize = 15;

/// The highest of each of [`highest_gauges`]'s gauges a look saw, in its order, over the
/// process's devices.
static GAUGES_HIGHEST: crate::core::sync::Mutex<Vec<u64>> =
    crate::core::sync::Mutex::new(Vec::new());

/// A cause of rt's copies between a texture over a buffer and its image of its own, where the
/// device's linear image cannot hold the texture in place.
pub(super) struct OverRow {
    /// rt's cause; for a plane layout, any of the four, which rt counts together.
    pub cause: rt::OverCause,
    /// Its name in the codes, which a texture not made in place counts its why under too.
    pub why: &'static str,
    /// Its name in the ten seconds' summary.
    pub said: &'static str,
    /// The codes of its copies, their bytes, and its copies of a kind rt kept none of.
    codes: [&'static str; 3],
}

macro_rules! over_rows {
    ($($cause:expr, $why:literal $said:literal;)*) => {
        [$(OverRow {
            cause: $cause,
            why: $why,
            said: $said,
            codes: [
                concat!("rt-over-copies-", $why),
                concat!("rt-over-copy-bytes-", $why),
                concat!("rt-over-copies-unkept-kind-", $why),
            ],
        },)*]
    };
}

/// Every cause of rt's, in the order the counts line and the trace's `rtcounts` carry them.
pub(super) static OVER_ROWS: [OverRow; rt::OverCause::ALL.len()] = over_rows! {
    rt::OverCause::HostMemory, "host-memory" "host memory";
    rt::OverCause::HostMemoryRestore, "host-memory-restore" "host memory restore";
    rt::OverCause::DmaBuf, "dma-buf" "dma-buf";
    rt::OverCause::DmaBufs, "dma-bufs" "dma-bufs";
    rt::OverCause::Dedicated, "dedicated" "dedicated";
    rt::OverCause::Spilled, "spilled" "spilled";
    rt::OverCause::Linear, "linear" "linear";
    rt::OverCause::LinearFeatures, "linear-features" "linear features";
    rt::OverCause::Pitch, "pitch" "pitch";
    rt::OverCause::RenderReach, "render-reach" "render reach";
    rt::OverCause::Alignment, "alignment" "alignment";
    rt::OverCause::ImageMemory, "image-memory" "image memory";
    rt::OverCause::ViewStorage, "view-storage" "view storage";
    rt::OverCause::PlaneLayout(rt::PlaneLayoutCause::PastDmaBuf), "plane-layout" "plane layout";
    rt::OverCause::Allocations, "allocations" "allocations";
};

/// The over-copy metrics the counts line and the trace's `rtcounts` carry ([`over_copy_counts`]):
/// the over-copies and their bytes, those over an imported block, and each cause's pair.
pub(super) const OVER_COPY_METRICS: usize = 4 + 2 * rt::OverCause::ALL.len();

/// The highest of each of [`highest_metrics`]'s metrics a fold saw, in its order, over the
/// process's devices.
static METRICS_HIGHEST: crate::core::sync::Mutex<Vec<u64>> =
    crate::core::sync::Mutex::new(Vec::new());

/// The counters of the device the process made last ([`open`]), which [`fold_metrics`] reads,
/// with what it folded so far of each of their metrics, in [`folded_counts`]'s order, and how
/// many of its over-copies' kinds it read ([`note_over_copy_kinds`]).
type Folding = Option<(rt::Counters, Vec<u64>, usize)>;

/// The process's [`Folding`], once a device is made.
static COUNTERS: crate::core::sync::Mutex<Folding> = crate::core::sync::Mutex::new(None);

/// The over-copies' kinds the process logged ([`note_over_copy_kinds`]), over its devices, in the
/// order logged: at most rt's 256 of each device.
static OVER_COPY_KINDS_LOGGED: crate::core::sync::Mutex<Vec<rt::OverCopyKind>> =
    crate::core::sync::Mutex::new(Vec::new());

/// Counts by code (`crate::answer::count_kind_by`) what each of rt's metrics of the process's
/// device rose by since the last fold ([`folded_counts`]), so the counts line carries their
/// totals, then its maxima ([`note_highest_metrics`]) and its gauges ([`note_gauges`]) at their
/// highest, and logs its over-copies' kinds the process had not logged
/// ([`note_over_copy_kinds`]). Nothing of rt's before the device is made. First it counts the
/// dispatches the rt platform's compute encoders encoded since the last fold
/// (`super::compute::fold_dispatches`), as rt counts none.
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
/// its rise over the highest a fold saw before, so that the counts line carries the highest.
fn note_highest_metrics(m: &rt::Metrics) {
    raise_to(&mut METRICS_HIGHEST.lock(), highest_metrics(m));
}

/// Looks at `g`, the gauges of the process's device now: counts each of [`highest_gauges`]'s by
/// its rise over the highest a look saw before, so that the counts line carries the highest. The
/// looks: the gauges' thread's, every 5 s from the process's first device's
/// open on, whether or not its lines are in the log (`super::gauge_log`); each fold
/// ([`fold_metrics`]) and the open of a device after another ([`follow`]); and a let-go's, before
/// rt's teardown of the device sets its gauges to zero (`RtPlatform::let_go_of_device`). Each
/// look is a read of the Private peak's too ([`note_private_peak`]).
pub(super) fn note_gauges(g: &rt::Gauges) {
    raise_to(&mut GAUGES_HIGHEST.lock(), highest_gauges(g));
    note_private_peak(g);
}

/// rt's gauges of the pool's Private memory as one read saw them, each its field of rt's `Gauges`.
/// The pool's Private allocations are the texture blocks held whole, those that hold a taken block
/// and the idle ones. Each gauge is a load of its own, not one snapshot of rt's, so a change in
/// flight between two loads can leave the parts off their sum by its bytes.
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
/// above the peak's, as rt keeps no peak of its gauges: a diagnostic, which changes nothing the
/// guest or the host sees but the gauges' log. The reads: each look at the gauges
/// ([`note_gauges`]), each take of a Private block (`super::buffer::take`) and each texture's make
/// (`super::texture`).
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

/// Counts the rise of each gauge or maximum of `now` over its highest in `highest` under its
/// code, where it is higher, and keeps it as the highest.
fn raise_to(highest: &mut Vec<u64>, now: Vec<Figure>) {
    highest.resize(now.len(), 0);
    for (Figure { code, now, .. }, most) in now.into_iter().zip(highest.iter_mut()) {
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
    *latest = Some((counters, Vec::new(), 0));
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
/// ([`over_copy_counts`]) first, whose copies count a degradation and whose bytes a measure, then
/// the over-copies of a kind rt kept none of by their cause ([`unkept_kind_counts`]), and the rest.
fn folded_counts(m: &rt::Metrics) -> Vec<Figure> {
    let why = &m.idle_frees_by_cause;
    let why = [
        why.passed_over,
        why.quiet,
        why.short_of_memory,
        why.spilled,
        why.over_bound,
    ];
    let over = over_copy_counts(m).into_iter().map(|(code, now)| Figure {
        code,
        now,
        degrades: !code.starts_with("rt-over-copy-bytes"),
    });
    let mut all: Vec<Figure> = over.collect();
    all.extend(unkept_kind_counts(m).map(measure));
    all.extend(one_field_counts(m));
    // The takes of Shared memory that had to allocate on the calling thread.
    let takes = &m.shared_take_allocations;
    all.push(measure(("rt-shared-take-allocations", takes.count)));
    all.push(measure(("rt-shared-take-allocation-bytes", takes.bytes)));
    let (scheduled, held) = (
        long_waits(&m.commit_to_scheduled),
        long_waits(&m.event_holds),
    );
    let rows = (COMMIT_TO_SCHEDULED_CODES.into_iter().zip(scheduled))
        .chain(EVENT_HOLDS_CODES.into_iter().zip(held))
        .chain(IDLE_FREES_BY_AGE_CODES.into_iter().zip(m.idle_frees_by_age))
        .chain(IDLE_FREES_BY_CAUSE_CODES.into_iter().zip(why));
    all.extend(rows.map(measure));
    all
}

/// rt's stage histogram `buckets` (bucket 0 under 2 us, bucket `i` from 2^i us to under
/// 2^(i+1) us, the last from 2^22 us) as the counts line carries it, in
/// [`COMMIT_TO_SCHEDULED_CODES`]' order: the buckets under [`LONG_WAIT_BUCKET`] summed, then each
/// bucket from it on. Each ten seconds' summary says the same of its ten seconds
/// (`super::summary`).
fn long_waits(buckets: &[u64; 23]) -> [u64; 9] {
    std::array::from_fn(|at| match at {
        0 => buckets[..LONG_WAIT_BUCKET].iter().sum(),
        at => buckets[LONG_WAIT_BUCKET + at - 1],
    })
}

/// The over-copies of a kind rt kept none of (`rt-over-copies-unkept-kind`) by their cause,
/// each with its code.
fn unkept_kind_counts(m: &rt::Metrics) -> impl Iterator<Item = (&'static str, u64)> {
    (OVER_ROWS.iter()).map(|row| (row.codes[2], m.over(row.cause).unkept))
}

/// The over-copy metrics of `m`, each with its code: rt's copies between a texture over a buffer
/// and its image of its own, where the device's linear image cannot hold the texture in place, and
/// their bytes; those over an imported block; then each cause's copies and their bytes
/// ([`OVER_ROWS`]). rt gives each copy one cause, so the causes sum to the first two; one over an
/// imported block is counted under its import's cause too.
pub(super) fn over_copy_counts(m: &rt::Metrics) -> Vec<(&'static str, u64)> {
    let all = [
        ("rt-over-copies", m.over_copies),
        ("rt-over-copy-bytes", m.over_copy_bytes),
        ("rt-over-copies-imported", m.over_copies_imported),
        ("rt-over-copy-bytes-imported", m.over_copy_bytes_imported),
    ];
    let causes = OVER_ROWS.iter().flat_map(|row| {
        let over = m.over(row.cause);
        [(row.codes[0], over.copies), (row.codes[1], over.bytes)]
    });
    all.into_iter().chain(causes).collect()
}

/// The over-copy metrics of the process's device now, each with its code as the counts line
/// names it ([`over_copy_counts`]): a diagnostic's read, which folds nothing into the counts
/// (`reims-vgpu`'s line of the copies so far, `graphics::copy_counts`); `None` before a device
/// is made.
pub fn over_copy_counts_now() -> Option<Vec<(&'static str, u64)>> {
    metrics().map(|m| over_copy_counts(&m))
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

/// How many makes of the process's device so far copied the bytes under an image in place out and
/// back (`rt-restoring-makes`), for a test that says whether its device does; `None` before a
/// device is made.
#[cfg(any(test, feature = "testkit"))]
pub fn restoring_makes_now() -> Option<u64> {
    metrics().map(|m| m.restoring_makes)
}

/// rt's metrics of the process's device now (`super::diag`); `None` before it is made.
pub(super) fn metrics() -> Option<rt::Metrics> {
    (COUNTERS.lock().as_ref()).map(|(counters, ..)| counters.metrics())
}

/// rt's gauges of the process's device now (`super::diag`); `None` before it is made.
pub(super) fn gauges() -> Option<rt::Gauges> {
    (COUNTERS.lock().as_ref()).map(|(counters, ..)| counters.gauges())
}

/// What rt holds of the GPU's memory now and how it has gone short of it since the device was made,
/// for a line that says why the host's video had none (core's `Platform::gpu_memory_held`).
pub(super) fn memory_held() -> String {
    let (Some(g), Some(m)) = (gauges(), metrics()) else {
        return "no GPU device is made".to_owned();
    };
    let mib = |bytes: u64| bytes >> 20;
    format!(
        "the GPU's device holds {} MiB in Private allocations, {} of it idle, {} MiB in textures' \
         own and {} MiB exported, with {} MiB spilled to the host's memory ({} allocations and {} \
         submits tried again, {} command buffers out of memory)",
        mib(g.private_allocation_bytes),
        mib(g.private_idle_bytes),
        mib(g.texture_own_bytes),
        mib(g.export_bytes),
        mib(g.spilled_bytes),
        m.allocation_retries,
        m.submit_retries,
        m.command_buffers_out_of_memory,
    )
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

/// Counts the rise of each metric of `now` ([`folded_counts`]) over `folded` under its code, a
/// degradation or a measure, and keeps `now` as folded.
fn fold(folded: &mut Vec<u64>, now: Vec<Figure>) {
    folded.resize(now.len(), 0);
    for (figure, was) in now.into_iter().zip(folded.iter_mut()) {
        let rise = figure.now.saturating_sub(*was);
        match figure.degrades {
            true => crate::answer::count_kind_by(figure.code, rise),
            false => crate::answer::count_measure_by(figure.code, rise),
        }
        *was = figure.now;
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
    /// rt's device as the host's own work makes its objects with (`super::program`).
    host: rt::Device,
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
    /// The `gpuResourceID`s held for its pipeline states made again, by the `uniqueIdentifier`
    /// each had (`super::pipeline`).
    pipeline_ids: crate::core::sync::Mutex<BTreeMap<u64, rt::PipelineStateId>>,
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
    /// Whether it enabled the extensions of a wait for a present to show (the module's docs).
    present_wait: bool,
    /// Whether it enabled one of [`FIFO_LATEST_READY`].
    fifo_latest_ready: bool,
    /// Where its GPU lies on the host.
    host_gpu: HostGpu,
    /// Its loss as its command buffers see it (`super::command`'s docs, "What a completed handler
    /// learns" and "A lost device's line").
    loss: Arc<DeviceLoss>,
    /// The fills of the stages rt refuses for a compile not in its store (`super::stage`), which
    /// its encoders' dispatches wait for.
    stage_fills: Arc<StageFills<StageKey>>,
    /// The libraries its held creates' guesses were handed out for (`super::guess`).
    guessed: Guessed,
    /// rt's `DeviceOptions::host_memory_limit` it was opened with.
    memory_limit: Option<u64>,
    /// The merges its command buffers owe the guest's pages (`super::owed_merges`).
    owed_merges: Arc<OwedMerges>,
    /// The last split of direct dispatches the runtime may hold for room.
    pub(super) dispatches: super::command::Dispatches,
    /// Held while a commit takes the bytes of its tiled textures (`super::tiled`'s `Takes::take`).
    /// No import's release may take it, nor a no-copy buffer's or heap's deallocator, which run in
    /// one: a commit that maps a guest's pages for a take has rt free what it was given back while
    /// it holds this (core's `Platform::free_given_back`), and the releases run on its thread.
    tiled_takes: crate::core::sync::Mutex<()>,
    /// Its heaps' budgets looked at while it lives (`super::heaps`).
    _heaps: Option<super::heaps::Watch>,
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
    /// The merges its command buffers owe the guest's pages (`super::owed_merges`).
    pub(super) fn owed_merges(&self) -> &Arc<OwedMerges> {
        &self.owed_merges
    }

    /// The hold of a commit that takes the bytes of its tiled textures (`super::tiled`), until it
    /// drops. Never taken in an import's release, which a debug build checks (the field says why).
    pub(super) fn tiled_takes(&self) -> crate::core::sync::MutexGuard<'_, ()> {
        debug_assert!(
            !super::buffer::in_a_release(),
            "an import's release takes the lock a commit frees imports under"
        );
        self.tiled_takes.lock()
    }

    /// The device's memory heaps, each with its size, whether it is the GPU's own, and its memory
    /// types with their property flags: `heap 0, 8192 MiB, DEVICE_LOCAL: type 1 DEVICE_LOCAL; ...`
    /// For the GPU check, whose reader sees how much of a card's memory the CPU maps.
    pub fn memory_layout(&self) -> String {
        let raw = self.rt.raw();
        // SAFETY: the instance made the device and lives as long.
        let memory =
            unsafe { (raw.instance).get_physical_device_memory_properties(raw.physical_device) };
        let heaps: Vec<String> = (0u32..)
            .zip(memory.memory_heaps_as_slice())
            .map(|(at, heap)| {
                let local = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                let types: Vec<String> = (0u32..)
                    .zip(memory.memory_types_as_slice())
                    .filter(|(_, kind)| kind.heap_index == at)
                    .map(|(index, kind)| {
                        format!("type {index} {}", memory_flags(kind.property_flags))
                    })
                    .collect();
                format!(
                    "heap {at}, {} MiB{}: {}",
                    heap.size >> 20,
                    if local { ", DEVICE_LOCAL" } else { "" },
                    types.join(", ")
                )
            })
            .collect();
        heaps.join("; ")
    }

    /// rt's device, for what makes no texture, pipeline state or queue: those are made with
    /// [`Self::rt_for`]'s, or with the host's own.
    pub fn rt(&self) -> &rt::Device {
        &self.rt
    }

    /// rt's device as the host's own work makes its textures, pipeline states and queues with
    /// (`super::program`).
    pub fn rt_host(&self) -> &rt::Device {
        &self.host
    }

    /// The address of a function of its driver's: `vkCmdSetBlendConstants`, as the device's table
    /// has it. The loader gives the driver's own but where a layer has one in its place, and a
    /// layer that shows figures or changes the picture has the draws and the presents, not this
    /// one.
    pub fn driver_function(&self) -> usize {
        self.rt.raw().device.fp_v1_0().cmd_set_blend_constants as usize
    }

    /// The bytes of the host's memory it may still take for the guest before rt refuses an
    /// allocation (`Limit::HostMemory`): its limit less what it holds (`Gauges::host_bytes`), idle
    /// allocations, which rt frees at a refusal, among it. `None` where it has no limit. On a GPU
    /// with memory of its own what still fits there comes on top.
    pub fn memory_room(&self) -> Option<u64> {
        let held = self.rt.counters().gauges().host_bytes;
        self.memory_limit.map(|limit| limit.saturating_sub(held))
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

    /// The `gpuResourceID` held for the pipeline state made again at `unique_identifier`, once.
    pub(super) fn take_pipeline_id(&self, unique_identifier: u64) -> Option<rt::PipelineStateId> {
        self.pipeline_ids.lock().remove(&unique_identifier)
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

    /// The libraries its held creates' guesses were handed out for (`super::guess`).
    pub(super) fn guessed(&self) -> &Guessed {
        &self.guessed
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

    /// Whether a present can carry a number, and be waited for until it shows (`presentId` and
    /// `presentWait`).
    pub fn has_present_wait(&self) -> bool {
        self.present_wait
    }

    /// Whether a swapchain of the device may present with FIFO_LATEST_READY, where its surface
    /// offers it (`crate::swapchain`'s module doc, "Present mode").
    pub fn has_fifo_latest_ready(&self) -> bool {
        self.fifo_latest_ready
    }

    /// How many command buffers it was given so far, the platform's own among them.
    pub fn committed(&self) -> u64 {
        self.loss.flights().committed()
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
    /// Counts the refusal at `sel` ([`super::unbuilt::rt_refused`]); its kind.
    pub fn refuse(&self, sel: &'static str) -> RtRefusal {
        match self {
            Unopened::Rt(error) => rt_refused(sel, error),
            Unopened::NoDevice(why) => {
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

/// What reims-ctl reads of the host's Vulkan devices, as before a create's download, from the
/// stage helper's program run with [`LIST_DEVICES`]: a line for each device the loader lists, in
/// its order, `gpu` or `cpu` (a CPU implementation), then its name, then each thing it lacks of
/// rt's floor, none where it is a candidate for the platform's device ([`open`]), all parted by
/// tabs; then [`LISTED`]. No device is made. A host with no Vulkan loader or driver lists none.
///
/// # Errors
/// Another refusal of rt's to make its instance, or one to list the devices.
pub fn device_lines() -> Result<Vec<String>, rt::Error> {
    let instance = match crate::os::rt_instance(&crate::os::rt_instance_extensions()) {
        Err(error) if no_driver(&error) => return Ok(vec![LISTED.to_owned()]),
        made => made?,
    };
    let (_, raw) = instance.raw();
    let mut lines: Vec<String> = (instance.physical_devices()?.iter())
        .map(|physical| {
            // SAFETY: the instance listed the device and is alive.
            let properties = unsafe { raw.get_physical_device_properties(physical.raw()) };
            let name = (properties.device_name_as_c_str())
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            device_line(
                properties.device_type,
                &name,
                physical.check().err().as_ref(),
            )
        })
        .collect();
    lines.push(LISTED.to_owned());
    Ok(lines)
}

/// Whether rt made no instance as the host has no Vulkan loader, or no driver the loader finds.
fn no_driver(error: &rt::Error) -> bool {
    let none = vk::Result::ERROR_INCOMPATIBLE_DRIVER;
    matches!(error, rt::Error::Loader(_))
        || matches!(error, rt::Error::Vulkan { result, .. } if *result == none)
}

/// The stage helper's argument that asks for [`device_lines`], where a `deviceUUID` in hex asks
/// for a fill.
pub(crate) const LIST_DEVICES: &str = "devices";

/// The last of [`device_lines`], without which the list is not whole.
const LISTED: &str = "listed";

/// One of [`device_lines`]: a device of the type `kind` and the name `name`, `below` rt's floor or
/// not.
fn device_line(
    kind: vk::PhysicalDeviceType,
    name: &str,
    below: Option<&rt::floor::BelowFloor>,
) -> String {
    let kind = match kind {
        vk::PhysicalDeviceType::CPU => "cpu",
        _ => "gpu",
    };
    let lacks = below
        .map(|below| below.missing.as_slice())
        .unwrap_or_default();
    let lacked = |item: &rt::floor::Missing| match item {
        rt::floor::Missing::Version(has) => format!(
            "Vulkan 1.3; it has {}.{}.{}",
            vk::api_version_major(*has),
            vk::api_version_minor(*has),
            vk::api_version_patch(*has)
        ),
        item => item.to_string(),
    };
    let parts = [kind.to_owned(), name.to_owned()].into_iter();
    (parts.chain(lacks.iter().map(lacked)))
        .map(|part| part.replace(['\t', '\n'], " "))
        .collect::<Vec<_>>()
        .join("\t")
}

/// The least of the host's memory a device whose GPU shares it may hold for a guest of as much RAM
/// ([`limit_beside_the_guest`]): past the most a guest's work was seen to hold, 3.19 GiB, in
/// Geekbench's OpenCL run.
const DEVICE_S_LEAST: u64 = 13 << 28;

/// The most memory a device whose GPU shares the host's `host` bytes may hold for a guest of
/// `guest_ram` bytes: what the guest's RAM and the host's own ([`crate::os::kept_for_host`]) leave, in
/// whole MiB, at least [`DEVICE_S_LEAST`], and at most the guest's RAM. On a host of 16 GiB a guest of 8 has 5.
/// The guest's RAM where the OS does not say what the host has. All the device holds counts there,
/// its Private memory and textures too (rt's `DeviceOptions::host_memory_limit`).
fn limit_beside_the_guest(guest_ram: u64, host: Option<u64>) -> u64 {
    host.map_or(guest_ram, |host| {
        let left =
            (host.saturating_sub(guest_ram)).saturating_sub(crate::os::kept_for_host(Some(host)));
        (left >> 20 << 20).max(DEVICE_S_LEAST).min(guest_ram)
    })
}

/// `bytes` of the GPU's memory, held to `limit`, what a device whose GPU shares the host's memory
/// may hold of it ([`limit_beside_the_guest`]); a GPU with memory of its own has none.
fn within_limit(bytes: u64, limit: Option<u64>) -> u64 {
    limit.map_or(bytes, |limit| bytes.min(limit))
}

/// Makes the process's rt device (the module's docs), on a host of pages of `page_size` bytes,
/// holding at most `host_memory_limit` bytes of the host's memory for the guest at once, the
/// guest's RAM, or on a GPU that shares the host's memory at most [`limit_beside_the_guest`] (rt's
/// `DeviceOptions::host_memory_limit`: its pool's Shared allocations, and Private memory and
/// textures where the GPU shares the host's memory, else the Private memory spilled out of the
/// Private memory type; `None`, no limit), and logs it, then the answers rt chose its forms on
/// there ([`RtForms`]), then, at warn, the library's build and the device's Shared memory type
/// ([`BuildLine`]), and why rt keeps nothing in [`CACHE`], where it does not.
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
    // rt's pool allocations, counted and timed as rt makes them, and kept for a loss's lines.
    let allocations = super::fault::Allocations::default();
    options.block_mappings = Some(Arc::new(allocations.clone()));
    options.pipeline_cache_dir = crate::os::user_cache_directory().map(|dir| dir.join(CACHE));
    options.pipeline_cache_cap = Some(SHADER_CACHE_CAPACITY);
    // The guest's RAM, where a graphics device stated it (`RtPlatform::set_host_memory_limit`):
    // the VM's device alone holds the guest's memory, so `shared_options`, which the stage
    // helper's device takes too, leaves it out.
    // SAFETY: the instance listed the device and is alive.
    let kind = unsafe { raw.get_physical_device_properties(physical.raw()) }.device_type;
    let shares = matches!(
        kind,
        vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
    );
    options.host_memory_limit = match host_memory_limit {
        Some(ram) if shares => {
            let host = crate::os::compile_helper::host_memory();
            Some(limit_beside_the_guest(ram, host))
        }
        limit => limit,
    };
    let memory_limit = options.host_memory_limit;
    let shared_limit = memory_limit.filter(|_| shares);
    let device = rt::Device::new(physical, options)?;
    // A guest's commit waits for rt's submit thread, which runs none of the platform's code to ask
    // for itself (`crate::os`'s "The wake slice"): it is there, and named, once the device is.
    #[cfg(target_os = "linux")]
    crate::os::give_wake_slice(SUBMIT_THREAD);
    // Where it binds no several dma-bufs behind one buffer, a view more than one holds is mapped
    // from its files from the first (`buffer`'s docs, "Pages no pin takes").
    #[cfg(target_os = "linux")]
    crate::os::learn_dma_buf_granule(device.dma_buf_granule());
    let enabled =
        |name: &std::ffi::CStr| (device.extensions().iter()).any(|n| n.as_c_str() == name);
    let present_fences = fences.is_some_and(enabled);
    let present_wait = crate::os::PRESENT_WAIT.into_iter().all(enabled);
    let fifo_latest_ready = FIFO_LATEST_READY.into_iter().any(enabled);
    // The process's latest device (the module's docs), the one before it folded first.
    follow(device.counters());
    // Its gauges in the log, where the log asks for them (`super::gauge_log`).
    super::gauge_log::start();
    let mut facts = facts(&device, floor, &uuid, page_size);
    facts.shared_limit = shared_limit;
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
         fifo latest ready: {fifo_latest_ready}; buffer alignment {}",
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
    // rt makes the device without a cache directory that another user can put a file in, and says
    // so only here: with no line, nobody learns why each start compiles every shader again.
    if let Some(unused) = device.cache_dir_unused() {
        log::warn!(target: TARGET, "{CACHE} in the user's cache directory: {unused}");
    }
    let caps = answers::caps(&facts);
    let gpu = format!(
        "{} ({:04x}:{:04x})",
        facts.name, facts.vendor_id, facts.device_id
    );
    let known = KnownBlocks::default();
    // SAFETY: the instance listed the device.
    let heaps = unsafe { super::heaps::watch(&instance, physical.raw()) };
    // rt's record of the last command buffers, which a loss's lines read from the device where
    // rt read no report of the fault (`super::fault`).
    let recorded = device.clone();
    let recent = move || {
        (recorded.recent_command_buffers().iter())
            .map(super::fault::Recent::from)
            .collect()
    };
    let watch = super::fault::FaultWatch::new(recent, allocations);
    let loss =
        Arc::new((DeviceLoss::watching(gpu, watch).on_adapter(host_gpu.luid)).driven_by(driver));
    let order = || Arc::clone(loss.flights());
    let stage_fills = Arc::new(super::stage::fills(device.clone(), uuid));
    #[cfg(all(unix, any(test, feature = "testkit")))]
    super::live_at_exit::made(&facts.name, device.counters());
    Ok(RtObj::new(RtDevice {
        host: device.for_host(),
        rt: device,
        facts,
        caps,
        indices: OwnIndices::new(rt::IndexClass::Texture, order()),
        sampler_indices: OwnIndices::new(rt::IndexClass::Sampler, order()),
        numbering: Numbering::default(),
        pipeline_ids: crate::core::sync::Mutex::new(BTreeMap::new()),
        shaders: OnceLock::new(),
        known,
        instance,
        drm,
        present_fences,
        present_wait,
        fifo_latest_ready,
        host_gpu,
        loss,
        stage_fills,
        guessed: Guessed::default(),
        memory_limit,
        owed_merges: Arc::default(),
        dispatches: super::command::Dispatches::default(),
        tiled_takes: crate::core::sync::Mutex::new(()),
        _heaps: heaps,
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
    /// graphics pipeline libraries, `raster_order`, under which a device without the feedback
    /// loop orders a subpass's reads of its own colours as input attachments within a draw,
    /// `wide_lines`, without which every line is 1 pixel wide, and
    /// `buffer_device_address_capture_replay`, under which the pool's memory can be made again at
    /// its address: AMD's driver for Windows keeps such memory at the top of the address space,
    /// and builds that made it there lost the device at addresses that mixed that range's high
    /// byte with the other memory's low bits.
    floor: [(&'static str, bool); 17],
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
                image_int64_atomics,
                float64,
                maximal_reconvergence,
                subgroup_uniform_control_flow,
                texel_offset_operand,
                attachment_reads,
                feedback_loop,
                tile_image_color_read,
                unified_layouts,
                pipeline_libraries,
                raster_order,
                wide_lines,
                buffer_device_address_capture_replay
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

/// The device extensions of FIFO_LATEST_READY (`crate::swapchain`'s module doc, "Present mode"),
/// preferred first: the second is the first's precursor, with the same names and values.
const FIFO_LATEST_READY: [&std::ffi::CStr; 2] = [
    c"VK_KHR_present_mode_fifo_latest_ready",
    c"VK_EXT_present_mode_fifo_latest_ready",
];

/// The extension of [`FIFO_LATEST_READY`] a device that `lists` its extensions is opened with:
/// none on `windows` for now (`crate::swapchain`'s module doc, "Present mode").
fn latest_ready_extension(
    windows: bool,
    lists: impl Fn(&std::ffi::CStr) -> bool,
) -> Option<&'static std::ffi::CStr> {
    (FIFO_LATEST_READY.into_iter()).find(|&name| !windows && lists(name))
}

/// `VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR`, and `_EXT`, which is the same: ash has
/// neither.
#[repr(C)]
#[derive(Clone, Copy)]
struct FifoLatestReadyFeatures {
    /// Its [`vk::TaggedStructure::STRUCTURE_TYPE`].
    s_type: vk::StructureType,
    /// The next structure of the chain; null but during a call of Vulkan's.
    p_next: *mut std::ffi::c_void,
    /// `presentModeFifoLatestReady`.
    present_mode_fifo_latest_ready: vk::Bool32,
}

// SAFETY: `p_next` is null wherever a value is kept, so a thread that gets one reads no memory of
// another's through it.
unsafe impl Send for FifoLatestReadyFeatures {}
// SAFETY: as above.
unsafe impl Sync for FifoLatestReadyFeatures {}

impl Default for FifoLatestReadyFeatures {
    fn default() -> Self {
        Self {
            s_type: <Self as vk::TaggedStructure>::STRUCTURE_TYPE,
            p_next: std::ptr::null_mut(),
            present_mode_fifo_latest_ready: vk::FALSE,
        }
    }
}

// SAFETY: the value is the structure's in Vulkan's registry, and its first two members are those
// every structure begins with.
unsafe impl vk::TaggedStructure for FifoLatestReadyFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_361_000);
}

// SAFETY: Vulkan's registry has the structure extend `VkPhysicalDeviceFeatures2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for FifoLatestReadyFeatures {}
// SAFETY: and `VkDeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for FifoLatestReadyFeatures {}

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
    let [id, wait] = crate::os::PRESENT_WAIT;
    let wanted = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
    let needs = |f: &vk::PhysicalDevicePresentIdFeaturesKHR<'static>| f.present_id == vk::TRUE;
    (options.extensions).push(rt::DeviceExtension::with_features(id, wanted, needs));
    let wanted = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
    let needs = |f: &vk::PhysicalDevicePresentWaitFeaturesKHR<'static>| f.present_wait == vk::TRUE;
    (options.extensions).push(rt::DeviceExtension::with_features(wait, wanted, needs));
    if let Some(name) = latest_ready_extension(cfg!(windows), lists) {
        let wanted = FifoLatestReadyFeatures {
            present_mode_fifo_latest_ready: vk::TRUE,
            ..FifoLatestReadyFeatures::default()
        };
        let needs = |f: &FifoLatestReadyFeatures| f.present_mode_fifo_latest_ready == vk::TRUE;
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

/// The 8-bit sRGB formats, each with its UNORM twin: `R8Unorm_sRGB`, `RG8Unorm_sRGB`,
/// `RGBA8Unorm_sRGB` and `BGRA8Unorm_sRGB`.
const SRGB_TWINS: [[vk::Format; 2]; 4] = [
    [vk::Format::R8_SRGB, vk::Format::R8_UNORM],
    [vk::Format::R8G8_SRGB, vk::Format::R8G8_UNORM],
    [vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM],
    [vk::Format::B8G8R8A8_SRGB, vk::Format::B8G8R8A8_UNORM],
];

/// What `physical` answers of the 8-bit sRGB format `srgb`, whose UNORM twin is `unorm`: the image
/// rt makes a one-sample 2D texture of (transfers, sampling, and colour rendering where the format
/// renders), and the same with storage for the twin's views, as rt makes a texture for a kernel's
/// writes (its docs, "Textures").
///
/// # Safety
///
/// `physical` is a physical device of `instance`, which is at Vulkan 1.3 and lives.
unsafe fn srgb_format(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    [srgb, unorm]: [vk::Format; 2],
) -> answers::SrgbFormat {
    use vk::{FormatFeatureFlags2 as F, ImageCreateFlags as C, ImageUsageFlags as U};
    let optimal = |format| {
        let mut features = vk::FormatProperties3::default();
        let mut asked = vk::FormatProperties2::default().push_next(&mut features);
        // SAFETY: the caller's.
        unsafe { instance.get_physical_device_format_properties2(physical, format, &mut asked) };
        features.optimal_tiling_features
    };
    let mut usage = U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED;
    if optimal(srgb).contains(F::COLOR_ATTACHMENT) {
        usage |= U::COLOR_ATTACHMENT;
    }
    let made = |usage, flags| {
        let formats = [srgb, unorm];
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(srgb)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .flags(flags)
            .push_next(&mut list);
        let mut properties = vk::ImageFormatProperties2::default();
        // SAFETY: the caller's.
        unsafe {
            instance.get_physical_device_image_format_properties2(physical, &info, &mut properties)
        }
        .is_ok()
    };
    answers::SrgbFormat {
        made: made(usage, C::MUTABLE_FORMAT),
        extended: made(usage | U::STORAGE, C::MUTABLE_FORMAT | C::EXTENDED_USAGE),
        twin_stored: optimal(unorm).contains(F::STORAGE_IMAGE | F::STORAGE_WRITE_WITHOUT_FORMAT),
    }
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
        unified_memory: device.has_unified_memory(),
        sample_counts: SAMPLE_COUNTS.map(sampled),
        bc: features.texture_compression_bc == vk::TRUE,
        barycentrics,
        float32_filtering: filtering,
        float32_msaa: msaa,
        // SAFETY: as above.
        device_local: unsafe {
            if device.has_unified_memory() {
                identity::device_local_bytes_of(instance, physical)
            } else {
                identity::own_memory(&identity::device_local_heaps_of(instance, physical))
            }
        },
        shared_limit: None,
        buffers_apart: device.keeps_buffer_blocks_apart(),
        page_size,
        heap_buffer_page_private: {
            let sized = device.heap_buffer_size_and_align(page_size, STORAGE_PRIVATE);
            SizeAndAlign {
                size: sized.size,
                align: sized.align,
            }
        },
        linear_alignment_largest: (caps::SDK_PIXEL_FORMATS.iter())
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
        gl_raster_modes: answers::gl_raster_modes(
            device.supports_provoking_vertex_mode(),
            device.supports_triangle_fill_mode(rt::TriangleFillMode::Points),
            device.supports_primitive_restart_index(),
            device.supports_open_gl_depth_mode(),
        ),
        // SAFETY: as above.
        stores_srgb: answers::stores_srgb(
            &SRGB_TWINS.map(|twins| unsafe { srgb_format(instance, physical, twins) }),
        ),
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
    by: Owner<'_, RtPlatform>,
    sel: &'static str,
    max_command_buffer_count: u32,
) -> Option<RtObj<RtQueue>> {
    match (device.rt_for(by)).new_command_queue(max_command_buffer_count) {
        Ok(queue) => Some(RtObj::new(RtQueue::new(queue, device.clone_ref()))),
        Err(error) => {
            rt_refused(sel, &error);
            None
        }
    }
}

impl GpuDevice<RtPlatform> for RtObj<RtDevice> {
    /// rt's new program (`super::program`).
    fn new_program(&self) -> RtObj<super::program::RtProgram> {
        super::program::new(self)
    }

    /// The translator's layout of the descriptors, Metal's encoder's (`super::argument`); `None`,
    /// counted, where Metal makes no encoder.
    fn argument_layout(&self, arguments: &[ArgumentDesc]) -> Option<ArgumentLayout> {
        argument::descriptors_layout(arguments)
    }

    /// The translator's layout of the function's argument buffer at the index, the one its
    /// translation reads (`super::argument`); `None`, counted, where Metal makes no encoder.
    fn function_argument_layout(
        &self,
        function: &<RtPlatform as Platform>::Function,
        buffer_index: u64,
    ) -> Option<ArgumentLayout> {
        argument::function_layout(function, buffer_index)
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
                let kind = rt_refused(SEL, &error);
                Err(rt_refused_raise(SEL, kind, &error))
            }
        }
    }

    /// A buffer over rt's import of the pages that hold `bytes` ([`buffer::over_host_memory`]);
    /// nil where Metal or rt refuses it, counted, the deallocator then dropped unrun, as Metal
    /// runs none for a buffer it does not make.
    fn new_buffer_over_host_memory(
        &self,
        bytes: HostRange<'_>,
        options: u64,
        deallocator: Option<NoCopyDeallocator>,
    ) -> Option<<RtPlatform as Platform>::Buffer> {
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
        let recorded_answer =
            crate::recorder::run(|| -> Option<<RtPlatform as Platform>::Buffer> {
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
                made.ok()
            });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// A buffer of zeros in blocks of its own ([`buffer::of_length`]); nil where Metal or rt
    /// refuses it, counted.
    fn new_buffer_of_length(
        &self,
        length: u64,
        options: u64,
    ) -> Option<<RtPlatform as Platform>::Buffer> {
        recorded!(
            ("newBufferWithLength:options:", self, length, options),
            || -> Option<<RtPlatform as Platform>::Buffer> {
                let sel = "newBufferWithLength:options:";
                buffer::of_length(self, sel, length, options)
            }
        )
    }

    /// The platform's own tiled texture over the pages (`super::tiled`, "Over a guest's pages with
    /// no buffer over them"). A recording writes none: `None` while one runs.
    fn new_tiled_texture_over_pages_for(
        &self,
        by: Owner<'_, RtPlatform>,
        descriptor: &<RtPlatform as Platform>::TextureDescriptor,
        pages: &Arc<crate::core::platform::resource::HostPages>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<<RtPlatform as Platform>::Texture> {
        super::tiled::over_pages(self, by, descriptor, pages, offset, bytes_per_row)
    }

    /// Any but while a recording runs, which names a texture's buffer.
    fn tiles_over_pages(&self) -> bool {
        !crate::recorder::on()
    }

    /// [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s, a Shared one not zeroed
    /// ([`buffer::scratch_of_length`]).
    fn new_scratch_buffer_of_length(
        &self,
        length: u64,
        options: u64,
    ) -> Option<<RtPlatform as Platform>::Buffer> {
        recorded!(
            ("newBufferWithLength:options:", self, length, options),
            || -> Option<<RtPlatform as Platform>::Buffer> {
                let sel = "newBufferWithLength:options:";
                buffer::scratch_of_length(self, sel, length, options)
            }
        )
    }

    /// [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s, a Private one's memory made
    /// at its first use ([`buffer::deferred_of_length`]). A recording holds it as the
    /// `newBufferWithLength:options:` it stands for, a buffer of zeros, as the Vulkan platform's
    /// is, so the copies and binds that name it (an IOSurface device cache's)
    /// name its stream id.
    fn new_deferred_buffer_of_length(
        &self,
        length: u64,
        options: u64,
    ) -> Option<<RtPlatform as Platform>::Buffer> {
        recorded!(
            ("newBufferWithLength:options:", self, length, options),
            || -> Option<<RtPlatform as Platform>::Buffer> {
                let sel = "newBufferWithLength:options:";
                buffer::deferred_of_length(self, sel, length, options)
            }
        )
    }

    /// A buffer of zeros of its own exported block (`super::export`), whose memory CUDA imports as
    /// an opaque handle or VA-API as a dma-buf, its byte `aligned_byte`, where given, on a multiple
    /// of 256 bytes of the memory; where `deferred`, the block is made at the buffer's first use
    /// (`super::export`, "Deferred exports"), and a recording holds the buffer as the eager make's.
    /// `None` where rt makes none, counted, and the caller makes the buffer as any other.
    fn new_exportable_buffer_of_length(
        &self,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
        handle: crate::core::platform::resource::SurfaceHandle,
        deferred: bool,
    ) -> Option<<RtPlatform as Platform>::Buffer> {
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
        recorded!(
            (recorded_name, self, length, options, aligned_byte),
            || -> Option<<RtPlatform as Platform>::Buffer> {
                let make = match deferred {
                    true => super::export::deferred,
                    false => super::export::exportable,
                };
                make(self, sel, handle, length, options, aligned_byte)
            }
        )
    }

    /// rt's exported surface of `desc`'s planes (`super::surface`); `None` where rt makes none,
    /// counted, and the caller keeps the planes in images of its own.
    fn new_exported_surface(
        &self,
        desc: &crate::core::platform::resource::SurfaceDesc<'_>,
    ) -> Option<crate::core::platform::resource::ExportedSurface<RtPlatform>> {
        super::surface::exported_surface(self, desc)
    }

    /// rt's surface over the Direct3D 11 textures `planes` name (`super::d3d11_surface`); `None`
    /// where rt makes none, counted, and the caller keeps the planes in images of its own.
    #[cfg(windows)]
    fn import_d3d11_surface(
        &self,
        planes: &[crate::core::platform::resource::D3d11PlaneDesc<'_>],
    ) -> Option<crate::core::platform::resource::ImportedSurface<RtPlatform>> {
        super::d3d11_surface::imported_surface(self, planes)
    }

    /// rt's queue, of Metal's default `maxCommandBufferCount`; nil where rt refuses it.
    fn new_command_queue_for(&self, by: Owner<'_, RtPlatform>) -> Option<RtObj<RtQueue>> {
        recorded!(("newCommandQueue", self), || -> Option<RtObj<RtQueue>> {
            rt_queue(self, by, "newCommandQueue", METAL_MAX_COMMAND_BUFFER_COUNT)
        })
    }

    /// rt's queue of `max_command_buffer_count`; nil where rt refuses it. rt refuses a count of 0
    /// alone (metal2vulkan-runtime's `Device::new_command_queue`, which takes any other count of
    /// 32 bits).
    fn new_command_queue_with_max_command_buffer_count_for(
        &self,
        by: Owner<'_, RtPlatform>,
        max_command_buffer_count: u32,
    ) -> Option<RtObj<RtQueue>> {
        recorded!(
            (
                "newCommandQueueWithMaxCommandBufferCount:",
                self,
                max_command_buffer_count
            ),
            || -> Option<RtObj<RtQueue>> {
                rt_queue(
                    self,
                    by,
                    "newCommandQueueWithMaxCommandBufferCount:",
                    max_command_buffer_count,
                )
            }
        )
    }

    /// Its own [`RtDevice::is_lost`].
    fn is_lost(&self) -> bool {
        RtDevice::is_lost(self)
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
    fn new_compute_pipeline_state_for_function_for(
        &self,
        by: Owner<'_, RtPlatform>,
        compute_function: Option<&<RtPlatform as Platform>::Function>,
    ) -> Result<Option<<RtPlatform as Platform>::ComputePipeline>, NsErrorText> {
        recorded!(
            (
                "newComputePipelineStateWithFunction:error:",
                self,
                compute_function
            ),
            || -> Result<Option<<RtPlatform as Platform>::ComputePipeline>, NsErrorText> {
                let Some(function) = compute_function else {
                    return Ok(None);
                };
                pipeline::of_function(self, by, function).map(Some)
            }
        )
    }

    /// The platform's shaders, read once (`super::library`).
    fn new_shader_library(&self) -> Result<Option<<RtPlatform as Platform>::Library>, NsErrorText> {
        recorded!(
            ("newLibraryWithSource:options:error:", self),
            || -> Result<Option<<RtPlatform as Platform>::Library>, NsErrorText> {
                library::shader_library(&self.shaders).map(Some)
            }
        )
    }

    /// rt's event; nil where rt refuses it.
    fn new_event(&self) -> Option<RtObj<rt::Event>> {
        recorded!(("newEvent", self), || -> Option<RtObj<rt::Event>> {
            match self.rt.new_event() {
                Ok(event) => Some(RtObj::new(event)),
                Err(error) => {
                    rt_refused("newEvent", &error);
                    None
                }
            }
        })
    }

    /// rt's fence.
    fn new_fence(&self) -> Option<RtObj<rt::Fence>> {
        recorded!(("newFence", self), || -> Option<RtObj<rt::Fence>> {
            Some(RtObj::new(self.rt.new_fence()))
        })
    }

    /// The translator's library of a metallib (`super::library`).
    fn new_library(
        &self,
        data: &[u8],
    ) -> Result<Option<<RtPlatform as Platform>::Library>, NsErrorText> {
        recorded!(
            ("newLibraryWithData:error:", self, data),
            || -> Result<Option<<RtPlatform as Platform>::Library>, NsErrorText> {
                library::new_library(data).map(Some)
            }
        )
    }

    /// Unbuilt ([`Unbuilt::DynamicLibrary`]): the `NSError`.
    fn new_dynamic_library(
        &self,
        library: &<RtPlatform as Platform>::Library,
    ) -> Result<Option<<RtPlatform as Platform>::DynamicLibrary>, NsErrorText> {
        recorded!(
            ("newDynamicLibrary:error:", self, library),
            || -> Result<Option<<RtPlatform as Platform>::DynamicLibrary>, NsErrorText> {
                let _ = library;
                Err(refused_error(
                    Unbuilt::DynamicLibrary,
                    "newDynamicLibrary:error:",
                ))
            }
        )
    }

    /// Unbuilt: nil ([`Unbuilt::RateMap`]).
    fn new_rate_map(
        &self,
        descriptor: &<RtPlatform as Platform>::RateMapDescriptor,
    ) -> Option<<RtPlatform as Platform>::RateMap> {
        recorded!(
            ("newRasterizationRateMapWithDescriptor:", self, descriptor),
            || -> Option<<RtPlatform as Platform>::RateMap> {
                let _ = descriptor;
                refuse(Unbuilt::RateMap, "newRasterizationRateMapWithDescriptor:");
                None
            }
        )
    }

    /// rt's shared event ([`super::event`]); nil where rt refuses it, counted.
    fn new_shared_event(&self) -> Option<<RtPlatform as Platform>::SharedEvent> {
        recorded!(
            ("newSharedEvent", self),
            || -> Option<<RtPlatform as Platform>::SharedEvent> {
                match self.rt.new_shared_event() {
                    Ok(event) => Some(RtObj::new(event)),
                    Err(error) => {
                        rt_refused("newSharedEvent", &error);
                        None
                    }
                }
            }
        )
    }

    /// rt's texture of the descriptor ([`super::texture::make_or_cause`]); a texture buffer rt's
    /// over a buffer of the platform's own that the texture holds
    /// ([`super::texture::make_texture_buffer`]). Nil where rt refuses it, counted, never a
    /// raise.
    fn new_texture_for(
        &self,
        by: Owner<'_, RtPlatform>,
        descriptor: &<RtPlatform as Platform>::TextureDescriptor,
    ) -> Option<<RtPlatform as Platform>::Texture> {
        self.new_texture_or_cause_for(by, descriptor).ok()
    }

    /// [`Self::new_texture`]'s, with what a nil was for: rt's refusal's of a texture's make
    /// ([`super::texture::make_or_cause`]); a texture buffer's of no memory.
    fn new_texture_or_cause_for(
        &self,
        by: Owner<'_, RtPlatform>,
        descriptor: &<RtPlatform as Platform>::TextureDescriptor,
    ) -> Result<<RtPlatform as Platform>::Texture, NilCause> {
        recorded!(
            ("newTextureWithDescriptor:", self, descriptor),
            || -> Result<<RtPlatform as Platform>::Texture, NilCause> {
                let sel = "newTextureWithDescriptor:";
                let desc = descriptor.desc();
                if desc.texture_type == super::texture::TYPE_TEXTURE_BUFFER {
                    let made = super::texture::make_texture_buffer(self, by, sel, descriptor);
                    return made.ok_or(NilCause::Other);
                }
                super::texture::make_or_cause(self, by, sel, &desc)
            }
        )
    }

    /// Textures' (type 0) and sampler states' (type 1) indices as rt's grants of their class
    /// ([`grant`]), each also kept from the platform's own ([`OwnIndices::reserve`]);
    /// indirect command buffers' (type 5) are unbuilt ([`Unbuilt::Icb`]: rt gives a buffer no
    /// index), and those of another type ([`Unbuilt::ResourceType`]): each reserves nothing.
    /// Never a raise.
    fn reserve_resource_indices(&self, resource_type: u64, indices: &[u64]) {
        recorded!(
            (
                "reserveResourceIndicesForResourceType:indices:indexCount:",
                self,
                resource_type,
                indices
            ),
            || {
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
                        return;
                    }
                    _ => {
                        refuse(Unbuilt::ResourceType, RESERVE);
                        return;
                    }
                };
                grant(&self.rt, RESERVE, class, indices);
            }
        )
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

    /// The device-local heaps' budgets (`crate::gpu::identity::device_local_budget_of`), no more
    /// than the device's own memory ([`Facts::device_local`]), and on a GPU that shares the host's
    /// at most what the device may hold of it ([`Facts::shared_limit`]): the surfaces' caches,
    /// which take a share of the answer, count against that limit.
    fn own_memory_budget(&self) -> u64 {
        let raw = self.rt.raw();
        // SAFETY: the instance and physical device are rt's, read only, while the device lives.
        let budget = unsafe { identity::device_local_budget_of(raw.instance, raw.physical_device) };
        within_limit(budget.min(self.facts.device_local), self.facts.shared_limit)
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
    fn new_buffer(&self, desc: BufferDesc<'_>) -> Option<<RtPlatform as Platform>::Buffer> {
        self.new_buffer_or_cause(desc).ok()
    }

    /// [`Self::new_buffer`]'s, with what a nil was for ([`buffer::of_desc`]).
    fn new_buffer_or_cause(
        &self,
        desc: BufferDesc<'_>,
    ) -> Result<<RtPlatform as Platform>::Buffer, NilCause> {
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
        let recorded_answer =
            crate::recorder::run(|| -> Result<<RtPlatform as Platform>::Buffer, NilCause> {
                buffer::of_desc(self, desc)
            });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// [`heap::of_desc`]'s, of the descriptor's options as Metal's descriptor holds them: nil
    /// where Metal or rt refuses it, or a sparse heap ([`Unbuilt::Heap`]), counted.
    fn new_heap(&self, desc: &HeapDesc) -> HeapMade<RtPlatform> {
        recorded!(
            ("newHeapWithDescriptor:", self, desc),
            || -> HeapMade<RtPlatform> {
                let held = descriptor_options(HEAP_DESCRIPTOR_OPTIONS, &desc.options);
                let made = heap::of_desc(self, desc, held);
                HeapMade {
                    nil: made.as_ref().err().copied().unwrap_or_default(),
                    heap: made.ok(),
                }
            }
        )
    }

    /// [`heap::over_host_memory`]'s, of the descriptor's options: nil where Metal or rt refuses
    /// it, counted. The recording names the bytes and the descriptor, not the deallocator.
    fn new_heap_over_host_memory(
        &self,
        bytes: HostRange<'_>,
        desc: &HeapDesc,
        deallocator: Option<NoCopyDeallocator>,
    ) -> HeapMade<RtPlatform> {
        recorded!(
            ("m2v.newBlockWithLength:storageMode:", self, bytes, desc),
            || -> HeapMade<RtPlatform> {
                let held = descriptor_options(HEAP_DESCRIPTOR_OPTIONS, &desc.options);
                let made = heap::over_host_memory(self, bytes, desc, held, deallocator);
                HeapMade {
                    nil: made.as_ref().err().copied().unwrap_or_default(),
                    heap: made.ok(),
                }
            }
        )
    }

    /// rt's sampler state ([`super::state`]); nil, counted, where rt refuses it or a value is one
    /// rt has none of.
    fn new_sampler_state_for(
        &self,
        by: Owner<'_, RtPlatform>,
        desc: &SamplerDesc,
    ) -> Option<<RtPlatform as Platform>::SamplerState> {
        recorded!(
            ("newSamplerStateWithDescriptor:", self, desc),
            || -> Option<<RtPlatform as Platform>::SamplerState> {
                super::state::new_sampler_state(self, by, desc)
            }
        )
    }

    /// rt's depth-stencil state ([`super::state`]); nil, counted, where a value is one rt has
    /// none of.
    fn new_depth_stencil_state(
        &self,
        desc: &DepthStencilDesc,
    ) -> Option<<RtPlatform as Platform>::DepthStencilState> {
        recorded!(
            ("newDepthStencilStateWithDescriptor:", self, desc),
            || -> Option<<RtPlatform as Platform>::DepthStencilState> {
                super::state::new_depth_stencil_state(self, desc)
            }
        )
    }

    /// rt's length of its records (`super::icb`).
    fn indirect_command_buffer_length(&self, desc: &IcbDesc, max_count: u64) -> Option<u64> {
        super::icb::length(self, desc, max_count)
    }

    /// Read of rt with the commands' records (`super::icb`).
    fn kept_commands(
        &self,
        icb: &<RtPlatform as Platform>::Icb,
        live: &LiveStates<'_, RtPlatform>,
    ) -> Result<Vec<KeptCommands>, String> {
        super::icb::kept(self, icb, live)
    }

    /// By rt's setters of a command (`super::icb`).
    fn keep_commands_again(
        &self,
        icb: &<RtPlatform as Platform>::Icb,
        kept: &[KeptCommands],
        live: &LiveStates<'_, RtPlatform>,
    ) -> Result<(), String> {
        super::icb::keep_again(self, icb, kept, live)
    }

    /// rt's buffer (`super::icb`); nil where rt refuses it, counted.
    fn new_indirect_command_buffer(
        &self,
        desc: &IcbDesc,
        max_count: u64,
        options: u64,
    ) -> Option<<RtPlatform as Platform>::Icb> {
        recorded!(
            (
                "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
                self,
                desc,
                max_count,
                options
            ),
            || -> Option<<RtPlatform as Platform>::Icb> {
                let _ = options;
                super::icb::make(self, desc, max_count)
            }
        )
    }

    /// The display's state (`super::render_pipeline`).
    fn new_render_pipeline_state_for(
        &self,
        by: Owner<'_, RtPlatform>,
        desc: &RenderPipelineDesc<'_, RtPlatform>,
    ) -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
        recorded!(
            ("newRenderPipelineStateWithDescriptor:error:", self, desc),
            || -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
                render_pipeline::of_value(self, by, desc).map(Some)
            }
        )
    }

    /// The state of the whole descriptor (`super::render_pipeline`).
    fn new_render_pipeline_state_full_for(
        &self,
        by: Owner<'_, RtPlatform>,
        desc: &FullRenderPipelineDesc<'_, RtPlatform>,
    ) -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
        recorded!(
            ("newRenderPipelineStateWithDescriptor:error:", self, desc),
            || -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
                render_pipeline::of_descriptor(self, by, desc).map(Some)
            }
        )
    }

    /// The mesh state of the whole descriptor (`super::render_pipeline`).
    fn new_mesh_render_pipeline_state_full_for(
        &self,
        by: Owner<'_, RtPlatform>,
        desc: &FullMeshRenderPipelineDesc<'_, RtPlatform>,
    ) -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
        recorded!(
            (
                "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
                self,
                desc
            ),
            || -> Result<Option<<RtPlatform as Platform>::RenderPipeline>, NsErrorText> {
                render_pipeline::of_mesh_descriptor(self, by, desc).map(Some)
            }
        )
    }

    /// rt's state of the whole descriptor (`super::pipeline`).
    fn new_compute_pipeline_state_full_for(
        &self,
        by: Owner<'_, RtPlatform>,
        desc: &FullComputePipelineDesc<'_, RtPlatform>,
    ) -> Result<Option<<RtPlatform as Platform>::ComputePipeline>, NsErrorText> {
        recorded!(
            (
                "newComputePipelineStateWithDescriptor:options:reflection:error:",
                self,
                desc
            ),
            || -> Result<Option<<RtPlatform as Platform>::ComputePipeline>, NsErrorText> {
                pipeline::of_descriptor(self, by, desc).map(Some)
            }
        )
    }
    /// rt's wait: false, and rt's error logged, where rt refuses it or the device is lost.
    fn wait_idle(&self, within: std::time::Duration) -> bool {
        self.rt().wait_idle(within).unwrap_or_else(|error| {
            log::error!("the wait for the GPU's work to end failed: {error}");
            false
        })
    }

    /// rt makes a Shared allocation of 16 MiB on a thread of its own once a take left it no wholly
    /// free one, and tells of its end by its bytes alone: idle, as no block lies in it. A take
    /// lowers them before it answers, so memory taken before this call is not counted as ready. Where
    /// rt makes none, as for want of memory, this waits `within`.
    fn wait_shared_ready(&self, within: std::time::Duration) -> bool {
        let clock = crate::os::OsClock::new();
        let began = clock.now_mono();
        let unit = rt::MemoryClass::Shared.block_len();
        while self.rt().counters().gauges().shared_idle_bytes < unit {
            if clock.now_mono().saturating_duration_since(began) >= within {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        true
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

    /// rt's grant of them.
    fn hold_pipeline_ids(&self, numbers: &[(u64, u64)]) -> bool {
        let (made_at, ids): (Vec<u64>, Vec<u64>) = numbers.iter().copied().unzip();
        match self.rt().grant_pipeline_state_ids(&ids) {
            Ok(granted) => {
                let held = made_at.into_iter().zip(granted);
                self.pipeline_ids.lock().extend(held);
                true
            }
            Err(error) => {
                rt_refused("Device::grant_pipeline_state_ids", &error);
                false
            }
        }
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
    use crate::core::platform::values::{OptionSet, TextureDesc};

    /// A device is opened with FIFO_LATEST_READY's extension, the later name first, where it lists
    /// one, and on Windows with none
    #[test]
    fn no_device_on_windows_is_opened_with_fifo_latest_ready() {
        let [khr, ext] = FIFO_LATEST_READY;
        for (listed, expected) in [
            (vec![ext, khr], Some(khr)),
            (vec![ext], Some(ext)),
            (vec![], None),
        ] {
            let lists = |name: &std::ffi::CStr| listed.contains(&name);
            assert_eq!(latest_ready_extension(false, lists), expected);
            assert_eq!(latest_ready_extension(true, lists), None);
        }
    }

    /// On a GPU that shares the host's memory, a guest of 8 GiB is left 5 on a host of 16 and its
    /// own 8 from 19.2 on; never less than 3.25, but where its RAM is less, and its RAM where the
    /// OS does not say what the host has. The caches' budget is held to it; a GPU with memory of
    /// its own keeps its budget.
    #[test]
    fn a_gpu_that_shares_the_host_s_memory_leaves_the_host_its_own() {
        const GIB: u64 = 1 << 30;
        let limit = |guest: u64, host| limit_beside_the_guest(guest * GIB, host);
        assert_eq!(limit(8, Some(16 * GIB)), 5 * GIB);
        assert_eq!(limit(16, Some(32 * GIB)), 12 * GIB);
        assert_eq!(limit(8, Some(19 * GIB)), 8 * GIB - (3 * GIB / 16));
        assert_eq!(limit(8, Some(20 * GIB)), 8 * GIB);
        assert_eq!(limit(16, Some(64 * GIB)), 16 * GIB);
        assert_eq!(limit(4, Some(8 * GIB)), 13 * GIB / 4);
        assert_eq!(limit(12, Some(16 * GIB)), 13 * GIB / 4);
        assert_eq!(limit(2, Some(8 * GIB)), 2 * GIB);
        assert_eq!(limit(8, Some(16 * GIB - 4096)), 5 * GIB - (1 << 20));
        assert_eq!(limit(8, None), 8 * GIB);

        assert_eq!(within_limit(11 * GIB, Some(5 * GIB)), 5 * GIB);
        assert_eq!(within_limit(3 * GIB, Some(5 * GIB)), 3 * GIB);
        assert_eq!(within_limit(11 * GIB, None), 11 * GIB);
    }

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
                ("image_int64_atomics", true),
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
                ("wide_lines", false),
                ("buffer_device_address_capture_replay", true),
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
             buffer_int64_atomics true, shared_int64_atomics false, \
             image_int64_atomics true, float64 true, maximal_reconvergence false, \
             subgroup_uniform_control_flow true, texel_offset_operand false, \
             attachment_reads true, feedback_loop false, tile_image_color_read false, \
             unified_layouts true, pipeline_libraries false, raster_order true, \
             wide_lines false, buffer_device_address_capture_replay true; \
             profile: max_compute_shared_memory_size 65536, push_window 256, subgroups [32, 64]; \
             unified_memory false; driver_bugs [PipelineLibraries]"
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

    /// What the process counted under each of `codes` so far.
    fn counted<const N: usize>(codes: [&str; N]) -> [u64; N] {
        codes.map(crate::answer::counted)
    }

    /// What `after` rose by over `before`, each of [`counted`].
    fn rises<const N: usize>(after: [u64; N], before: [u64; N]) -> [u64; N] {
        std::array::from_fn(|at| after[at] - before[at])
    }

    /// A fold counts what each metric rose by since the fold before, so the counts line carries
    /// the metrics' totals ([`fold`]): an over-copy's cause and its bytes, a degradation and a
    /// measure of the work, each past a second rise, and nothing for a fold with no rise between
    /// and for a metric that never rose.
    #[test]
    fn a_fold_counts_each_metric_by_its_rise() {
        let codes = [
            "rt-over-copies-pitch",
            "rt-over-copy-bytes-pitch",
            "rt-held-for-room",
            "rt-translation-ns",
            "rt-libraries-made",
        ];
        let before = counted(codes);
        let mut folded = Vec::new();
        let mut m = rt::Metrics::default();
        let pitch = rt::OverCause::Pitch.index();
        m.over_by_cause[pitch].copies = 1;
        m.over_by_cause[pitch].bytes = 4096;
        m.held_for_room = 2;
        m.translation_nanos = 3_000_000;
        fold(&mut folded, folded_counts(&m));
        assert_eq!(rises(counted(codes), before), [1, 4096, 2, 3_000_000, 0]);
        fold(&mut folded, folded_counts(&m));
        assert_eq!(rises(counted(codes), before), [1, 4096, 2, 3_000_000, 0]);
        m.over_by_cause[pitch].copies = 3;
        m.over_by_cause[pitch].bytes = 12_288;
        m.held_for_room = 5;
        m.translation_nanos = 4_250_000;
        fold(&mut folded, folded_counts(&m));
        assert_eq!(rises(counted(codes), before), [3, 12_288, 5, 4_250_000, 0]);
        let now: Vec<u64> = folded_counts(&m).iter().map(|f| f.now).collect();
        assert_eq!(folded, now);
    }

    /// rt's maxima and its gauges go to the counts at their highest over the process's devices
    /// ([`note_highest_metrics`], [`note_gauges`]): each counted by its rise over the highest a
    /// look saw, never by the sum, so one that falls, or a second device's smaller one, leaves the
    /// count as it was, and one that rises past the highest raises it to itself.
    #[test]
    fn a_maximum_and_a_gauge_count_at_their_highest() {
        let codes = [
            "rt-imports-held-most",
            "rt-imports-held-bytes-most",
            "rt-resolve-images-most",
            "rt-host-bytes-most",
        ];
        let before = counted(codes);
        let (mut maxima, mut gauges) = (Vec::new(), Vec::new());
        let mut look = |imports: (u64, u64), images: u64, bytes: u64| {
            let mut m = rt::Metrics::default();
            m.imports_held_max = imports.0;
            m.imports_held_bytes_max = imports.1;
            raise_to(&mut maxima, highest_metrics(&m));
            let mut g = rt::Gauges::default();
            g.resolve_images = images;
            g.host_bytes = bytes;
            raise_to(&mut gauges, highest_gauges(&g));
            rises(counted(codes), before)
        };
        assert_eq!(look((5, 327_680), 2, 64 << 20), [5, 327_680, 2, 64 << 20]);
        assert_eq!(look((5, 327_680), 1, 0), [5, 327_680, 2, 64 << 20]);
        assert_eq!(look((4, 1 << 20), 3, 32 << 20), [5, 1 << 20, 3, 64 << 20]);
        assert_eq!(look((6, 0), 3, 80 << 20), [6, 1 << 20, 3, 80 << 20]);
    }

    /// No two of rt's figures on the counts line have one code: neither two metrics
    /// ([`folded_counts`]), nor two maxima ([`highest_metrics`]) or gauges ([`highest_gauges`]).
    /// Each names rt. The over-copies' copies, each a degradation, and their bytes, each a measure,
    /// alternate, and the over-copies of a kind rt kept none of name the causes the over-copies
    /// have.
    #[test]
    fn each_of_rt_s_figures_has_a_code_of_its_own() {
        let m = rt::Metrics::default();
        let codes = |figures: Vec<Figure>| figures.into_iter().map(|f| f.code);
        let folded: Vec<&str> = codes(folded_counts(&m)).collect();
        let mut all = folded.clone();
        all.extend(codes(highest_metrics(&m)));
        all.extend(codes(highest_gauges(&rt::Gauges::default())));
        assert!(all.iter().all(|code| code.starts_with("rt-")), "{all:?}");
        let mut seen = std::collections::BTreeSet::new();
        let twice: Vec<&&str> = all.iter().filter(|code| !seen.insert(**code)).collect();
        assert!(twice.is_empty(), "{twice:?}");

        let over = &folded[..OVER_COPY_METRICS];
        for pair in over.chunks(2) {
            assert!(
                pair[0].starts_with("rt-over-copies"),
                "{pair:?} are not copies"
            );
            let bytes = pair[0].replacen("rt-over-copies", "rt-over-copy-bytes", 1);
            assert_eq!(pair[1], bytes);
        }
        for (at, figure) in folded_counts(&m)[..OVER_COPY_METRICS].iter().enumerate() {
            assert_eq!(figure.degrades, at.is_multiple_of(2), "{}", figure.code);
        }
        for (code, _) in unkept_kind_counts(&m) {
            let cause = code.strip_prefix("rt-over-copies-unkept-kind-");
            let copies = cause.map(|cause| format!("rt-over-copies-{cause}"));
            assert!(
                copies.is_some_and(|copies| over.contains(&copies.as_str())),
                "{code} names no cause of the over-copies"
            );
        }
    }

    /// The table of the over-copies' causes has each of rt's once, so each cause's copies count
    /// under a code of its own.
    #[test]
    fn the_over_copies_table_has_every_cause_once() {
        let mut places = OVER_ROWS.each_ref().map(|row| row.cause.index());
        places.sort_unstable();
        assert_eq!(places, rt::OverCause::ALL.map(rt::OverCause::index));
    }

    /// rt's allocations made again after an idle free of their length count by class, so a counts
    /// line tells a program's Shared blocks let go of between its takes from its Private ones.
    #[test]
    fn the_remakes_after_idle_frees_count_by_class() {
        let mut m = rt::Metrics::default();
        m.shared_remade_after_frees = 3;
        m.private_remade_after_frees = 4;
        let now = folded_counts(&m);
        let of = |code: &str| (now.iter()).find(|f| f.code == code).map(|f| f.now);
        assert_eq!(of("rt-shared-remade-after-frees"), Some(3));
        assert_eq!(of("rt-private-remade-after-frees"), Some(4));
    }

    /// A returned copy counts as a reuse only once rt actually places another long block in it.
    #[test]
    fn shared_takes_count_new_allocations_apart_from_long_reuses() {
        let mut m = rt::Metrics::default();
        m.shared_take_allocations.count = 2;
        m.shared_take_allocations.bytes = 72 << 20;
        m.shared_long_reuses = 6;
        let now = folded_counts(&m);
        let of = |code: &str| {
            now.iter()
                .find(|f| f.code == code && !f.degrades)
                .map(|f| f.now)
        };
        assert_eq!(of("rt-shared-take-allocations"), Some(2));
        assert_eq!(of("rt-shared-take-allocation-bytes"), Some(72 << 20));
        assert_eq!(of("rt-shared-long-reuses"), Some(6));
    }

    /// The figures rt answers as a row of fields go to the codes of their row in its order
    /// ([`folded_counts`]): the idle frees by their age and by their cause.
    #[test]
    fn the_rows_of_figures_keep_their_codes_order() {
        let mut m = rt::Metrics::default();
        m.idle_frees_by_age = [1, 2, 3, 4, 5, 6];
        m.idle_frees_by_cause.passed_over = 11;
        m.idle_frees_by_cause.quiet = 12;
        m.idle_frees_by_cause.short_of_memory = 13;
        m.idle_frees_by_cause.spilled = 14;
        m.idle_frees_by_cause.over_bound = 15;
        let now = folded_counts(&m);
        let of = |code: &str| (now.iter()).find(|f| f.code == code).map(|f| f.now);
        assert_eq!(
            IDLE_FREES_BY_AGE_CODES.map(of),
            [1, 2, 3, 4, 5, 6].map(Some)
        );
        assert_eq!(
            IDLE_FREES_BY_CAUSE_CODES.map(of),
            [11, 12, 13, 14, 15].map(Some)
        );
    }

    /// rt's command buffers by their wait from commit to scheduling, and its segments held for an
    /// event by their hold, go to the counts by their rise ([`folded_counts`], [`long_waits`]):
    /// the buckets under 32.768 ms together, then each bucket from there on, with the waits' sum.
    #[test]
    fn the_waits_to_scheduling_and_the_event_holds_fold_by_their_long_buckets() {
        let mut codes = COMMIT_TO_SCHEDULED_CODES.to_vec();
        codes.push("rt-commit-to-scheduled-ns");
        codes.extend(EVENT_HOLDS_CODES);
        let counts = || -> Vec<u64> {
            (codes.iter())
                .map(|code| crate::answer::counted(code))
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
        let mut folded = Vec::new();
        fold(&mut folded, folded_counts(&m));
        m.commit_to_scheduled[3] += 10;
        m.commit_to_scheduled[17] = 1;
        m.commit_to_scheduled_nanos += 150_000_000;
        m.event_holds[16] += 1;
        m.event_holds[17] = 1;
        fold(&mut folded, folded_counts(&m));
        let all: Vec<u64> = folded_counts(&m).iter().map(|f| f.now).collect();
        assert_eq!(folded, all);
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
        let before = counted(["rt-over-copies"]);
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
            let filled = device.new_buffer_of_length(4096, 0);
            let filled = filled.expect("a Shared buffer");
            for _ in 0..commits {
                let buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = buffer.rt().blit_command_encoder().expect("a blit encoder");
                blit.fill_buffer(filled.rt(), 0..4096, 0x5a)
                    .expect("a fill");
                blit.end_encoding();
                assert_eq!(buffer.commit(), Ok(()));
                buffer.wait_until_completed();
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
        let rose = rises(counted(["rt-over-copies"]), before);
        assert_eq!(rose, [copied], "both devices' over-copies");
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
        let desc = TextureDesc {
            pixel_format: 70,
            width: 4,
            height: 4,
            usage: 0x4,
            // MTLResourceStorageModeMemoryless.
            resource_options: Some(0x30),
            ..TextureDesc::default()
        };
        let made = device.new_texture(&platform.texture_descriptor(&desc));
        let memoryless = made.expect("a memoryless texture");
        let out = device.new_buffer_of_length(64, 0);
        let out = out.expect("a Shared buffer");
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
        let private = device.new_buffer_of_length(5000, 0x20);
        let private = private.expect("a Private buffer");
        assert!(private.rt().contents().is_none());
        let bytes: Vec<u8> = (0..5000_u32).map(|at| at.to_le_bytes()[0]).collect();
        assert!(device.write_standalone_buffer(&private, &bytes));
        assert_eq!(device.read_standalone_buffer(&private), Ok(Some(bytes)));
        assert!(!device.write_standalone_buffer(&private, &[0; 16]));
    }

    /// On the GPU the test holds, the wait a snapshot's save makes before it reads the guest's
    /// memory answers false while a command buffer has not ended, one held for an event's value,
    /// after the time it was given, and true once it has ended, its bytes in place.
    #[test]
    fn a_wait_for_the_gpu_s_work_tells_work_that_has_not_ended_on_vulkan() {
        use crate::core::platform::device::GpuDevice as _;
        use crate::core::platform::os::Clock as _;
        use crate::core::platform::resource::Buffer as _;
        use std::time::Duration;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        assert!(device.wait_idle(Duration::from_secs(20)), "no work yet");

        let out = device.new_buffer_of_length(64, 0);
        let out = out.expect("a Shared buffer");
        let event = device.rt().new_event().expect("an event");
        let queue = device.rt().new_command_queue(1).expect("a command queue");
        let held = queue.command_buffer().expect("a command buffer");
        (held.encode_wait_for_event(&event, 1)).expect("a wait for the event");
        let mut blit = held.blit_command_encoder().expect("a blit encoder");
        (blit.fill_buffer(out.rt(), 0..64, 0x5a)).expect("a fill");
        blit.end_encoding();
        held.commit().expect("committed");

        let within = Duration::from_millis(50);
        let clock = crate::os::OsClock::new();
        let began = clock.now_mono();
        let idle = device.wait_idle(within);
        let waited = clock.now_mono().saturating_duration_since(began);
        // Let go before the asserts, so that a wait that fails them leaves no work held.
        event.restore_signaled_value(1);
        assert!(!idle, "the held command buffer has not ended");
        assert!(waited >= within, "{waited:?}");

        assert!(device.wait_idle(Duration::from_secs(20)), "it has ended");
        // SAFETY: the buffer's 64 bytes are mapped, and no work that writes them is left.
        let bytes = unsafe { out.contents().as_ptr::<[u8; 64]>().read() };
        assert_eq!(bytes, [0x5a; 64]);
    }

    /// The threads the runtime starts with a device are those whose panic ends the process
    /// ([`RUNTIME_THREADS`]): one it renames or adds is to be named there too, or left out with its
    /// reason
    #[test]
    fn the_runtime_s_threads_are_the_ones_named_on_vulkan() {
        let platform = RtPlatform::new();
        let _device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let mut named: Vec<String> = (crate::os::thread_times().into_iter())
            .map(|thread| thread.name)
            .filter(|name| name.starts_with("m2v-"))
            .collect();
        named.sort_unstable();
        // A thread the driver starts from one of them has its name until it sets one of its own.
        named.dedup();
        let mut known = RUNTIME_THREADS;
        known.sort_unstable();
        assert_eq!(named, known);
    }

    /// A cache directory that every user can put a file in and that is marked as shared, as `/tmp`
    /// is, keeps nothing, and the device's making says so at warn, in one line; one of the user's
    /// own that is open to others, as a umask of 002 leaves it, is closed to them and used, with no
    /// line. Each device is made in a child process, whose user cache directory is one of the
    /// test's
    #[cfg(unix)]
    #[test]
    fn a_shared_cache_directory_is_said_to_be_unused_on_vulkan() {
        use crate::os::TESTS_CACHE_DIRECTORY;
        use std::os::unix::fs::PermissionsExt as _;
        const CHILD: &str = "RVG_SHARED_CACHE_CHILD";
        const SAID: &str = "SAID: ";
        if std::env::var_os(CHILD).is_some() {
            let lines = crate::core::testkit::logs::written(log::LevelFilter::Warn);
            let platform = RtPlatform::new();
            let _device = (platform.system_default_device()).expect("an rt device on the GPU");
            for line in lines.end() {
                println!("\n{SAID}{line}");
            }
            return;
        }
        let root = std::env::temp_dir().join(format!("rvg-shared-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // The lines of a device made on a cache directory of the mode `was`, that name the
        // directory, and the mode it has then.
        let made_on = |was: u32| {
            let user = root.join(format!("{was:o}"));
            let dir = user.join(CACHE);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(was)).unwrap();
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "rt_platform::device::tests::\
                     a_shared_cache_directory_is_said_to_be_unused_on_vulkan",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env(TESTS_CACHE_DIRECTORY, &user)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{stdout}{stderr}");
            // The build line, which every device's making writes.
            assert!(stdout.contains("rt's Shared memory: type"), "{stdout}");
            let said: Vec<String> = (stdout.lines())
                .filter_map(|line| line.strip_prefix(SAID))
                .filter(|line| line.contains(CACHE))
                .map(str::to_owned)
                .collect();
            let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o7777;
            (said, mode)
        };
        let (shared, own) = (made_on(0o1777), made_on(0o775));
        let _ = std::fs::remove_dir_all(&root);
        let (said, mode) = shared;
        assert_eq!(mode, 0o1777, "a shared directory keeps its mode");
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("other users can write to it"), "{said:?}");
        assert_eq!(own, (Vec::new(), 0o700));
    }

    /// The runtime's submit thread, which every commit of the guest's waits for, runs with the wake
    /// slice from the device's making, before any command buffer: it may run no handler of ours,
    /// from which it could ask. A rename of it shows here
    #[cfg(target_os = "linux")]
    #[test]
    fn the_runtime_s_submit_thread_has_the_wake_slice_from_the_device_s_making_on_vulkan() {
        let platform = RtPlatform::new();
        let _device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let slices = crate::os::slices_of(SUBMIT_THREAD);
        assert_eq!(slices, [crate::os::WAKE_SLICE_NS]);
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
        assert_eq!(caps.heap_buffer_page_private, Ok(page));
        let identity = device.identity_caps();
        assert_eq!(identity.formats.len(), caps::SDK_PIXEL_FORMATS.len());
        // The linear texture alignments are the largest format's, and BGRA8's is the device's
        // linear row rounding.
        let largest = (identity.formats.iter())
            .filter_map(|f| f.linear_alignment)
            .fold(16, u64::max);
        assert_eq!(caps.limits.linear_texture_alignment_bytes, largest);
        assert_eq!(caps.limits.device_linear_texture_alignment_bytes, largest);
        assert_eq!(
            caps.min_linear_alignment_bgra8,
            Ok(device.linear_row_alignment())
        );
        // Each texture-buffer format answers rt's texture-buffer alignment of it, where rt
        // answers one, and none answers 0; a format Metal answers none of answers none.
        let texel_formats = caps::TEXTURE_BUFFER_FORMATS;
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
        assert!(device.new_event().is_some());
        assert!(device.new_fence().is_some());
        let guests: Vec<u64> = (1..=16320).collect();
        // What a reservation can count: rt's refusals, by kind, and its unbuilt pieces'. Another
        // thread counts its own meanwhile (the gauges' look, `rt_platform::gauge_log`), as here.
        let reservable: Vec<&str> = (RtRefusal::ALL.iter().map(|kind| kind.code()))
            .chain([Unbuilt::Icb.code(), Unbuilt::ResourceType.code()])
            .collect();
        let reserve_counts = || {
            (reservable.iter())
                .map(|code| crate::answer::counted(code))
                .collect::<Vec<u64>>()
        };
        let before = reserve_counts();
        crate::answer::count_kind("a-count-of-another-thread");
        device.reserve_resource_indices(0, &guests);
        device.reserve_resource_indices(0, &guests[..64]);
        assert_eq!(reserve_counts(), before);
        let sparse = HeapDesc {
            size: 0x4000,
            heap_type: 2,
            options: vec![OptionSet::StorageMode(2)],
            pinned_gpu_address: None,
            pin_block: None,
        };
        let made = device.new_heap(&sparse);
        assert!(made.heap.is_none());
        assert!(device.new_library(&[]).is_err());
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
        let counted = crate::answer::counted;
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
