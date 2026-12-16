//! rt's part of the host's summary of each ten seconds (reims-vgpu's `graphics::summary`): what
//! rt's metrics of the process's device counted since the part before, and some of its gauges now
//! ([`Part::take`]). A diagnostic: the metrics and gauges are rt's own, which no Metal call
//! answers, and which lines the host writes is free under the contract.
//!
//! A part is `rt: ...` ([`line()`]):
//! - the `VkPipeline`s rt made, then the states' main pipelines among them that their finishes
//!   made (`finish_pipeline`), and the finishes' time in all;
//! - its first-use waits, their count and time in all, then those for a kernel's variant, for a
//!   content's lines, for its points and for a state's main pipeline its finish had not made
//!   among them, and the longest since the device was made (rt keeps no longest of a period); its
//!   waits for a lowering are left out;
//! - its makes at encode, the translations a draw or dispatch waits for on its encoding thread
//!   (all six kinds, made or refused), their count and time in all, and the longest since the
//!   device was made;
//! - its contents made for a 4:2:2 texture (`GBGR422`, `BGRG422`), also counted in the makes at
//!   encode, the draws and dispatches that ran one, and the 4:2:2 textures alive now; left out
//!   where none was made or ran and none lives, so a camera closed reads as none;
//! - its `vkQueueSubmit2` calls, their count and time inside the driver in all, those longer than
//!   100 ms, and those that met a free of rt's block-maker thread inside the driver with their
//!   time, and the longest since the device was made; then the submit thread's waits for rt's
//!   queue lock before them, their time in all and the longest since the device was made;
//! - its command buffers' waits from their commit to their scheduling, their count and time in
//!   all, and those of 32.8 ms or more by rt's stage bucket, `[i:n,...]` (bucket `i` from 2^i us to
//!   under 2^(i+1) us, the last from 2^22 us; from bucket 15, 2^15 us, on), and the longest since
//!   the device was made with how long before the line its command buffer was committed, on rt's
//!   host clock (`Metrics::longest_unsubmitted_at`), where rt recorded one; then the segments its
//!   submit thread held for an event's value that neither the host had set nor a submitted signal
//!   promised, their count, and those held 32.8 ms or more by bucket ([`long_waits`]);
//! - rt's own command buffers (its uploads and Managed buffers' copy-ins) it submitted, and their
//!   GPU time in all, from their own timestamp pairs;
//! - the bytes rt copied for calls: in all, then by cause: staging (`replace_region` and
//!   `get_bytes`), attachments' images into their shadows, the over-copies between a texture
//!   over a buffer and its image of its own, by the cause rt gives each, those of none left out,
//!   and the copies of what passes resolved into a texture's resolve image into the bytes of the
//!   buffer the texture is in place over;
//! - `counted`, more of what rt counted, by their fields' names: new textures' images zeroed,
//!   their bytes and the barriers that moved them home after it; heap textures' images moved out
//!   of the undefined layout before a command that writes them, after another resource of their
//!   heap may have written their bytes; the draws that read an attachment of their own pass in
//!   place, through the attachment feedback loop, then those that read a colour attachment in
//!   place on a device without the loop, through the input attachment the pass renders it as, and
//!   the by-region barriers inside the pass before such reads after earlier draws Metal orders
//!   before them (which count in the barriers too), and the copies into the image's shadow a
//!   draw there that reads otherwise takes first; the draws beyond a draw's own that a pipeline
//!   state whose fragment function writes `[[stencil]]` takes on a device without
//!   `VK_EXT_shader_stencil_export`, one for each stencil bit and one for the depth; the
//!   executions of indirect command buffers' commands that render encoders recorded, and the
//!   commands their ranges named (a range in a buffer, which only the GPU reads, at the indirect
//!   command buffer's size, the most it runs); the acquires
//!   of another API's writes; the barriers rt recorded; the bytes its commits' copy-ins copied
//!   from Managed buffers' bytes into their device copies; the releases of a texture or block an
//!   unsent upload held, their bytes, and the sends of uploads they started; the sends of groups a
//!   queue held behind its submissions in flight, and the GPU's nanoseconds from the end of the
//!   work submitted before each to its own start; and a pipeline's makes split in two, the
//!   nanoseconds of the driver's `vkCreate*Pipelines` calls and of rt's calls into the translator;
//!   and the command buffers whose GPU times stay 0, those that found no timestamp pair and those
//!   whose pair read as not available;
//! - `gauges`, some of rt's gauges as they are now, by their fields' names: the live textures,
//!   those held in an image of their own beside their buffer, the bytes of textures' places in
//!   texture blocks, of textures' allocations of their own and of the spills, and the textures'
//!   resolve images and the bytes of their memory; then the bytes of the texture blocks it holds,
//!   of the sparse ones among them and their count; and the bytes of the Private allocations that
//!   hold taken blocks, of the taken blocks in them, and of the sparse allocations among them and
//!   their count; and the surface planes imported (a dma-buf's on Unix, a Direct3D 11 texture's on
//!   Windows, each a dedicated import) and their bytes.
//!
//! A device made after the one before reads as counted from none again: each count is what it rose
//! by, or what it is where it fell.
//!
//! The syncs of copied pages (`super::copied`) have a part of their own, `rt copied: ...`
//! ([`copied_line`]), from the process's counts by code (`crate::answer::counted_kinds`), which
//! the degradation counts line gives only at a device's make and reset, at a host's ask and at the
//! process's exit: what rose since the part before, for each kind of copy (writable, read-only,
//! unchanging) its commits that synced one, the bytes the syncs went through and their time; then
//! the read-only copies' commits and bytes by the guest's why, those that rose alone. Read at the
//! part, from counts the syncs keep anyway: nothing more is done as pages are synced.

use std::time::Duration;

use metal2vulkan_runtime as rt;

/// The metrics a part read last, and the counts by code its copied pages' part read last, to tell
/// what rose since.
#[derive(Default)]
pub struct Part {
    last: Option<rt::Metrics>,
    copied: Vec<(&'static str, u64)>,
}

impl Part {
    /// The part of what rt counted since the part before, or since the device was made, with its
    /// gauges now; `None` before a device is made.
    pub fn take(&mut self) -> Option<String> {
        let now = super::device::metrics()?;
        let gauges = super::device::gauges().unwrap_or_default();
        let part = line(
            &self.last.unwrap_or_default(),
            &now,
            &gauges,
            rt::host_time(),
        );
        self.last = Some(now);
        Some(part)
    }

    /// The copied pages' part of what rose since the part before, or since the process began
    /// ([`copied_line`]).
    pub fn copied(&mut self) -> String {
        let now = crate::answer::counted_kinds();
        let part = copied_line(&self.copied, &now);
        self.copied = now;
        part
    }
}

/// The copied pages' part (the module doc) of what rose from `before` to `now`, each the counts by
/// code; a count that fell reads as it is.
pub(crate) fn copied_line(before: &[(&str, u64)], now: &[(&str, u64)]) -> String {
    use super::copied::{BYTES_CODES, COMMITS_CODES, NS_CODES, WHY_BYTES_CODES, WHY_COMMITS_CODES};
    let count = |counts: &[(&str, u64)], code: &str| -> u64 {
        (counts.iter())
            .filter(|&&(c, _)| c == code)
            .map(|&(_, n)| n)
            .sum()
    };
    let rose = |code: &str| {
        let n = count(now, code);
        n.checked_sub(count(before, code)).unwrap_or(n)
    };
    let ms = |nanos: u64| Duration::from_nanos(nanos).as_secs_f64() * 1e3;
    let kinds: Vec<String> = ["writable", "read-only", "unchanging"]
        .iter()
        .enumerate()
        .map(|(k, kind)| {
            format!(
                "{kind} commits {} bytes {} sync {:.3} ms",
                rose(COMMITS_CODES[k]),
                rose(BYTES_CODES[k]),
                ms(rose(NS_CODES[k]))
            )
        })
        .collect();
    let whys: Vec<String> = (WHY_COMMITS_CODES.into_iter().zip(WHY_BYTES_CODES))
        .enumerate()
        .filter_map(|(why, (commits, bytes))| {
            let (commits, bytes) = (rose(commits), rose(bytes));
            (commits != 0 || bytes != 0)
                .then(|| format!("why {why} commits {commits} bytes {bytes}"))
        })
        .collect();
    format!(
        "rt copied: {}; read-only by why: {}",
        kinds.join(", "),
        if whys.is_empty() {
            "none".to_owned()
        } else {
            whys.join(", ")
        }
    )
}

/// The live textures (each image and each view) and buffers of the process's latest device, as
/// rt's gauges count them now, for the summary's line of what the host keeps (reims-vgpu's
/// `graphics::summary::kept`); `None` before a device is made.
pub fn live_textures_and_buffers() -> Option<(u64, u64)> {
    let gauges = super::device::gauges()?;
    Some((gauges.textures, gauges.buffers))
}

/// The part of what rose from `before` to `now`, with `gauges` as they are and `host_now` rt's
/// host time now (the module doc).
pub(crate) fn line(
    before: &rt::Metrics,
    now: &rt::Metrics,
    gauges: &rt::Gauges,
    host_now: u64,
) -> String {
    // What a count rose by; where it fell, a new device's, what it is.
    macro_rules! rose {
        ($field:ident) => {
            now.$field.checked_sub(before.$field).unwrap_or(now.$field)
        };
    }
    let ms = |nanos: u64| Duration::from_nanos(nanos).as_secs_f64() * 1e3;
    let (waits, waits_past) = long_waits(&before.commit_to_scheduled, &now.commit_to_scheduled);
    let (holds, holds_past) = long_waits(&before.event_holds, &now.event_holds);
    let longest_at = match now.longest_unsubmitted_at {
        0 => String::new(),
        at => format!(
            ", its commit {:.3} s before this line",
            Duration::from_nanos(host_now.saturating_sub(at)).as_secs_f64()
        ),
    };
    let causes = [
        ("imported", rose!(over_copy_bytes_imported)),
        ("host memory", rose!(over_copy_bytes_host_memory)),
        ("dma-buf", rose!(over_copy_bytes_dma_buf)),
        ("dma-bufs", rose!(over_copy_bytes_dma_bufs)),
        ("dedicated", rose!(over_copy_bytes_dedicated)),
        ("surface", rose!(over_copy_bytes_surface)),
        ("spilled", rose!(over_copy_bytes_spilled)),
        ("linear", rose!(over_copy_bytes_linear)),
        ("linear features", rose!(over_copy_bytes_linear_features)),
        ("pitch", rose!(over_copy_bytes_pitch)),
        ("render reach", rose!(over_copy_bytes_render_reach)),
        ("alignment", rose!(over_copy_bytes_alignment)),
        ("image memory", rose!(over_copy_bytes_image_memory)),
        ("view storage", rose!(over_copy_bytes_view_storage)),
        ("plane layout", rose!(over_copy_bytes_plane_layout)),
        ("allocations", rose!(over_copy_bytes_allocations)),
    ];
    let by_cause: Vec<String> = (causes.iter())
        .filter(|(_, bytes)| *bytes > 0)
        .map(|(cause, bytes)| format!("{cause} {bytes}"))
        .collect();
    let (copied, attachments, over, resolve) = (
        rose!(bytes_copied),
        rose!(attachment_read_copy_bytes),
        rose!(over_copy_bytes),
        rose!(resolve_copy_bytes),
    );
    let staging = copied.saturating_sub(attachments + over + resolve);
    let (chroma_contents, chroma_launches) = (rose!(chroma_contents), rose!(chroma_launches));
    let chroma = if chroma_contents == 0 && chroma_launches == 0 && gauges.chroma_textures == 0 {
        String::new()
    } else {
        format!(
            "4:2:2 contents {chroma_contents}, launches {chroma_launches}, textures {}; ",
            gauges.chroma_textures
        )
    };
    // What rose, and the gauges as they are, each by its field's name.
    macro_rules! rose_by_name {
        ($($field:ident),* $(,)?) => {
            [$((stringify!($field), rose!($field))),*]
        };
    }
    macro_rules! gauges_by_name {
        ($($field:ident),* $(,)?) => {
            [$((stringify!($field), gauges.$field)),*]
        };
    }
    let counted = rose_by_name!(
        texture_clears,
        texture_clear_bytes,
        texture_clear_barriers,
        heap_moves,
        attachment_loop_reads,
        attachment_in_place_reads,
        in_pass_barriers,
        attachment_read_copies,
        stencil_bit_draws,
        indirect_executions,
        indirect_execution_commands,
        external_acquires,
        barriers,
        managed_bytes_captured,
        held_releases,
        held_release_bytes,
        held_release_starts,
        held_starts,
        held_start_gap_nanos,
        pipeline_creation_nanos,
        translation_nanos,
        untimed_command_buffers,
        stamps_not_available,
    );
    let gauged = gauges_by_name!(
        textures,
        textures_copied_over,
        texture_block_bytes,
        texture_own_bytes,
        spilled_bytes,
        resolve_images,
        resolve_image_bytes,
        texture_block_held_bytes,
        texture_block_sparse_bytes,
        texture_block_sparse_blocks,
        private_take_held_bytes,
        private_take_bytes,
        private_take_sparse_bytes,
        private_take_sparse_allocations,
        surface_imports,
        surface_import_bytes,
    );
    format!(
        "rt: pipelines made {}, finished {} in {:.1} ms; first-use waits {} in {:.1} ms (variants \
         {} in {:.1} ms, lines {} in {:.1} ms, points {} in {:.1} ms, unfinished {} in {:.1} ms), \
         the longest since the device was made {:.1} ms; makes at encode {} in {:.1} ms, the \
         longest since the device was made {:.1} ms; {chroma}\
         submits {} in {:.1} ms ({} over 100 ms, {} during frees in {:.1} ms), the longest since \
         the device was made {:.1} ms; queue-lock waits {:.1} ms, the longest since the device \
         was made {:.1} ms; commit to scheduled {waits} in {:.1} ms, past 32.8 ms {waits_past}, \
         the longest since the device was made {:.1} ms{longest_at}; event holds {holds}, past \
         32.8 ms {holds_past}; own command buffers {} in {:.1} ms on the GPU; bytes copied \
         {copied}: staging {staging}, attachment reads {attachments}, over-copies {over}{}, \
         resolve copies {resolve}; counted {}; gauges {}",
        rose!(pipelines_created),
        rose!(finished_pipelines),
        ms(rose!(finished_pipeline_nanos)),
        rose!(first_use_waits),
        ms(rose!(first_use_wait_nanos)),
        rose!(first_use_variant_waits),
        ms(rose!(first_use_variant_wait_nanos)),
        rose!(first_use_line_waits),
        ms(rose!(first_use_line_wait_nanos)),
        rose!(first_use_point_waits),
        ms(rose!(first_use_point_wait_nanos)),
        rose!(first_use_unfinished_waits),
        ms(rose!(first_use_unfinished_wait_nanos)),
        ms(now.first_use_wait_max_nanos),
        rose!(translations_at_encode),
        ms(rose!(translation_at_encode_nanos)),
        ms(now.translation_at_encode_max_nanos),
        rose!(submissions),
        ms(rose!(submit_call_nanos)),
        rose!(submit_calls_over_100_ms),
        rose!(submissions_during_frees),
        ms(rose!(submit_call_nanos_during_frees)),
        ms(now.submit_call_max_nanos),
        ms(rose!(queue_lock_wait_nanos)),
        ms(now.queue_lock_wait_max_nanos),
        ms(rose!(commit_to_scheduled_nanos)),
        ms(now.longest_unsubmitted_nanos),
        rose!(runtime_command_buffers),
        ms(rose!(runtime_command_buffer_gpu_nanos)),
        if by_cause.is_empty() {
            String::new()
        } else {
            format!(" ({})", by_cause.join(", "))
        },
        by_name(&counted),
        by_name(&gauged),
    )
}

/// What rt's stage histogram rose by from `before` to `now`, each bucket where it fell what it
/// is: in all, and as `[i:n,...]` each bucket from 2^15 us (32.768 ms) on that rose, by its index
/// (bucket `i` from 2^i us to under 2^(i+1) us, the last from 2^22 us).
fn long_waits(before: &[u64; 23], now: &[u64; 23]) -> (u64, String) {
    let rose: Vec<u64> = (before.iter().zip(now))
        .map(|(&then, &n)| n.checked_sub(then).unwrap_or(n))
        .collect();
    let past: Vec<String> = (rose.iter().enumerate().skip(15))
        .filter(|&(_, &n)| n != 0)
        .map(|(i, n)| format!("{i}:{n}"))
        .collect();
    (rose.iter().sum(), format!("[{}]", past.join(",")))
}

/// `NAME VALUE` of each of `named`, in its order.
fn by_name(named: &[(&str, u64)]) -> String {
    let pairs: Vec<String> = (named.iter())
        .map(|(name, value)| format!("{name} {value}"))
        .collect();
    pairs.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A part says what rose since the metrics before, the maxima since the device was made as
    /// they are, each over-copy cause with bytes by name and none without, staging as the copies
    /// neither of attachments, nor over-copies, nor resolve copies, then the other counts' rises
    /// and the gauges by name, the gauges as they are; a count that fell, a new device's, reads as
    /// it is.
    #[test]
    fn an_rt_part_says_what_rose_with_each_copy_cause_by_name() {
        let mut before = rt::Metrics::default();
        before.pipelines_created = 10;
        before.first_use_waits = 1;
        before.first_use_wait_nanos = 2_000_000;
        before.bytes_copied = 1_000;
        let mut now = before;
        before.finished_pipelines = 6;
        before.finished_pipeline_nanos = 9_000_000;
        now.pipelines_created = 13;
        now.finished_pipelines = 8;
        now.finished_pipeline_nanos = 9_000_000 + 3_400_000;
        now.first_use_waits = 4;
        now.first_use_wait_nanos = 9_500_000;
        now.first_use_variant_waits = 2;
        now.first_use_variant_wait_nanos = 6_000_000;
        now.first_use_line_waits = 1;
        now.first_use_line_wait_nanos = 1_500_000;
        now.first_use_point_waits = 1;
        now.first_use_point_wait_nanos = 500_000;
        now.first_use_unfinished_waits = 1;
        now.first_use_unfinished_wait_nanos = 800_000;
        now.first_use_wait_max_nanos = 4_200_000;
        before.translations_at_encode = 2;
        before.translation_at_encode_nanos = 40_000_000;
        // The longest is since the device was made: written as it is, not as a rise.
        before.translation_at_encode_max_nanos = 30_000_000;
        now.translations_at_encode = 2 + 3;
        now.translation_at_encode_nanos = 40_000_000 + 61_200_000;
        now.translation_at_encode_max_nanos = 38_400_000;
        before.chroma_contents = 1;
        before.chroma_launches = 10;
        now.chroma_contents = 1 + 2;
        now.chroma_launches = 10 + 45;
        before.submissions = 100;
        before.submit_call_nanos = 50_000_000;
        before.queue_lock_wait_nanos = 1_000_000;
        // The maxima are since the device was made: written as they are, not as a rise.
        before.submit_call_max_nanos = 120_000_000;
        before.queue_lock_wait_max_nanos = 500_000;
        now.submissions = 160;
        now.submit_call_nanos = 50_000_000 + 312_500_000;
        now.submit_calls_over_100_ms = 2;
        now.submissions_during_frees = 4;
        now.submit_call_nanos_during_frees = 40_000_000;
        now.submit_call_max_nanos = 140_000_000;
        now.queue_lock_wait_nanos = 1_000_000 + 2_300_000;
        now.queue_lock_wait_max_nanos = 900_000;
        before.commit_to_scheduled[3] = 100;
        before.commit_to_scheduled_nanos = 1_000_000;
        now.commit_to_scheduled[3] = 100 + 40;
        now.commit_to_scheduled[15] = 2;
        now.commit_to_scheduled[16] = 1;
        now.commit_to_scheduled_nanos = 1_000_000 + 250_000_000;
        now.event_holds[2] = 3;
        now.event_holds[16] = 1;
        // The longest is since the device was made, its commit 12.345 s before the line.
        before.longest_unsubmitted_nanos = 40_000_000;
        before.longest_unsubmitted_at = 500_000_000;
        now.longest_unsubmitted_nanos = 65_000_000;
        now.longest_unsubmitted_at = 1_000_000_000;
        before.runtime_command_buffers = 30;
        before.runtime_command_buffer_gpu_nanos = 4_000_000;
        now.runtime_command_buffers = 30 + 12;
        now.runtime_command_buffer_gpu_nanos = 4_000_000 + 1_700_000;
        now.bytes_copied = 1_000 + 4_096 + 512 + 2_048 + 64;
        now.resolve_copies = 1;
        now.resolve_copy_bytes = 2_048;
        now.attachment_read_copy_bytes = 512;
        now.over_copy_bytes = 4_096;
        now.over_copy_bytes_dma_buf = 4_000;
        now.over_copy_bytes_pitch = 96;
        before.texture_clears = 5;
        before.texture_clear_bytes = 1_000_000;
        before.barriers = 40;
        before.managed_bytes_captured = 1_000_000;
        now.texture_clears = 7;
        now.texture_clear_bytes = 1_000_000 + 524_288;
        now.texture_clear_barriers = 1;
        before.heap_moves = 2;
        now.heap_moves = 2 + 5;
        before.attachment_loop_reads = 30;
        now.attachment_loop_reads = 30 + 14;
        before.attachment_in_place_reads = 20;
        now.attachment_in_place_reads = 20 + 11;
        before.in_pass_barriers = 6;
        now.in_pass_barriers = 6 + 3;
        now.attachment_read_copies = 1;
        before.stencil_bit_draws = 8;
        now.stencil_bit_draws = 8 + 16;
        before.indirect_executions = 10;
        now.indirect_executions = 10 + 4;
        before.indirect_execution_commands = 300;
        now.indirect_execution_commands = 300 + 96;
        now.external_acquires = 2;
        now.barriers = 40 + 9;
        now.managed_bytes_captured = 1_000_000 + 98_304;
        now.held_releases = 3;
        now.held_release_bytes = 16_777_216 + 65_536;
        now.held_release_starts = 1;
        before.held_starts = 4;
        before.held_start_gap_nanos = 1_000_000;
        now.held_starts = 4 + 6;
        now.held_start_gap_nanos = 1_000_000 + 250_000;
        before.pipeline_creation_nanos = 2_000_000;
        before.translation_nanos = 500_000;
        now.pipeline_creation_nanos = 2_000_000 + 7_250_000;
        now.translation_nanos = 500_000 + 3_125_000;
        now.untimed_command_buffers = 4;
        now.stamps_not_available = 1;
        let mut gauges = rt::Gauges::default();
        gauges.textures = 12;
        gauges.textures_copied_over = 2;
        gauges.texture_block_bytes = 20_971_520;
        gauges.texture_own_bytes = 33_554_432;
        gauges.spilled_bytes = 0;
        gauges.resolve_images = 1;
        gauges.resolve_image_bytes = 65_536;
        gauges.texture_block_held_bytes = 50_331_648;
        gauges.texture_block_sparse_bytes = 16_777_216;
        gauges.texture_block_sparse_blocks = 1;
        gauges.private_take_held_bytes = 33_554_432;
        gauges.private_take_bytes = 18_874_368;
        gauges.private_take_sparse_bytes = 16_777_216;
        gauges.private_take_sparse_allocations = 1;
        gauges.surface_imports = 2;
        gauges.surface_import_bytes = 12_441_600;
        gauges.chroma_textures = 1;
        assert_eq!(
            line(&before, &now, &gauges, 13_345_000_000),
            "rt: pipelines made 3, finished 2 in 3.4 ms; first-use waits 3 in 7.5 ms (variants 2 \
             in 6.0 ms, lines 1 in 1.5 ms, points 1 in 0.5 ms, unfinished 1 in 0.8 ms), the \
             longest since the device was made 4.2 ms; makes at encode 3 in 61.2 ms, the longest \
             since the device was made 38.4 ms; 4:2:2 contents 2, launches 45, textures 1; \
             submits 60 \
             in 312.5 ms (2 over 100 ms, 4 during frees in 40.0 ms), the longest since the device \
             was made 140.0 ms; \
             queue-lock waits 2.3 ms, the longest since the device was made 0.9 ms; commit to \
             scheduled 43 in 250.0 ms, past 32.8 ms [15:2,16:1], the longest since the device was \
             made 65.0 ms, its commit 12.345 s before this line; event holds 4, past 32.8 ms \
             [16:1]; own command buffers 12 in 1.7 ms on the GPU; bytes copied 6720: staging 64, \
             attachment reads 512, over-copies 4096 (dma-buf 4000, pitch 96), resolve copies \
             2048; counted texture_clears 2, \
             texture_clear_bytes 524288, texture_clear_barriers 1, heap_moves 5, \
             attachment_loop_reads 14, attachment_in_place_reads 11, in_pass_barriers 3, \
             attachment_read_copies 1, stencil_bit_draws 16, indirect_executions 4, \
             indirect_execution_commands 96, external_acquires 2, barriers 9, \
             managed_bytes_captured 98304, held_releases 3, held_release_bytes \
             16842752, held_release_starts 1, held_starts 6, held_start_gap_nanos 250000, \
             pipeline_creation_nanos 7250000, translation_nanos 3125000, untimed_command_buffers \
             4, stamps_not_available 1; gauges textures 12, \
             textures_copied_over 2, texture_block_bytes 20971520, texture_own_bytes 33554432, \
             spilled_bytes 0, resolve_images 1, resolve_image_bytes 65536, \
             texture_block_held_bytes 50331648, texture_block_sparse_bytes \
             16777216, texture_block_sparse_blocks 1, private_take_held_bytes 33554432, \
             private_take_bytes 18874368, private_take_sparse_bytes 16777216, \
             private_take_sparse_allocations 1, surface_imports 2, surface_import_bytes 12441600"
        );
        let mut fresh = rt::Metrics::default();
        fresh.pipelines_created = 2;
        let part = line(&now, &fresh, &rt::Gauges::default(), 0);
        assert!(
            part.starts_with("rt: pipelines made 2, finished 0 in 0.0 ms; first-use waits 0 in"),
            "{part}"
        );
        assert!(
            part.contains(
                "the longest since the device was made 0.0 ms; makes at encode 0 in 0.0 ms, the \
                 longest since the device was made 0.0 ms; submits 0 in"
            ),
            "{part}"
        );
        assert!(
            part.ends_with(
                "over-copies 0, resolve copies 0; counted texture_clears 0, texture_clear_bytes 0, \
                 texture_clear_barriers 0, heap_moves 0, attachment_loop_reads 0, \
                 attachment_in_place_reads 0, in_pass_barriers 0, attachment_read_copies 0, \
                 stencil_bit_draws 0, indirect_executions 0, indirect_execution_commands 0, \
                 external_acquires 0, barriers 0, \
                 managed_bytes_captured 0, held_releases 0, held_release_bytes 0, \
                 held_release_starts 0, held_starts 0, held_start_gap_nanos 0, \
                 pipeline_creation_nanos 0, translation_nanos 0, untimed_command_buffers 0, \
                 stamps_not_available 0; gauges textures 0, textures_copied_over 0, \
                 texture_block_bytes 0, texture_own_bytes 0, spilled_bytes 0, resolve_images 0, \
                 resolve_image_bytes 0, texture_block_held_bytes 0, texture_block_sparse_bytes 0, \
                 texture_block_sparse_blocks 0, private_take_held_bytes 0, private_take_bytes 0, \
                 private_take_sparse_bytes 0, private_take_sparse_allocations 0, \
                 surface_imports 0, surface_import_bytes 0"
            ),
            "{part}"
        );
    }

    /// A part says the 4:2:2 textures' contents and launches where either rose, or the textures
    /// where one lives, with 0 for the others; and leaves them out where none was made or ran and
    /// none lives, as after a camera closes.
    #[test]
    fn an_rt_part_says_4_2_2_textures_only_where_one_was_made_ran_or_lives() {
        let mut before = rt::Metrics::default();
        before.chroma_contents = 4;
        before.chroma_launches = 300;
        let mut gauges = rt::Gauges::default();
        let four_two_two = |part: &str| -> Option<String> {
            let (_, rest) = part.split_once("; 4:2:2 ")?;
            Some(rest.split_once("; ")?.0.to_owned())
        };
        let mut launched = before;
        launched.chroma_launches += 60;
        gauges.chroma_textures = 2;
        let part = line(&before, &launched, &gauges, 0);
        assert_eq!(
            four_two_two(&part).as_deref(),
            Some("contents 0, launches 60, textures 2"),
            "{part}"
        );
        let part = line(&launched, &launched, &gauges, 0);
        assert_eq!(
            four_two_two(&part).as_deref(),
            Some("contents 0, launches 0, textures 2"),
            "{part}"
        );
        gauges.chroma_textures = 0;
        let mut made = launched;
        made.chroma_contents += 1;
        let part = line(&launched, &made, &gauges, 0);
        assert_eq!(
            four_two_two(&part).as_deref(),
            Some("contents 1, launches 0, textures 0"),
            "{part}"
        );
        let part = line(&made, &made, &gauges, 0);
        assert_eq!(four_two_two(&part), None, "{part}");
        assert!(
            part.contains("the longest since the device was made 0.0 ms; submits 0 in"),
            "{part}"
        );
    }

    /// The copied pages' part says what rose for each kind, a kind with none as 0, and the
    /// read-only copies by the guest's why, the whys that rose alone; a count that fell, or one
    /// counted first since the part before, reads as it is.
    #[test]
    fn a_copied_part_says_what_rose_by_kind_and_why() {
        let before = [
            ("rt-copied-writable-commits", 10),
            ("rt-copied-writable-compared-bytes", 40_960),
            ("rt-copied-writable-sync-ns", 1_000_000),
            ("rt-copied-read-only-why-3-commits", 2),
            ("rt-copied-read-only-why-3-bytes", 8_192),
            ("rt-copied-read-only-why-5-commits", 1),
            ("rt-copied-read-only-why-5-bytes", 4_096),
            ("rt-copied-unchanging-commits", 9),
            ("other-kind", 7),
        ];
        let now = [
            ("rt-copied-writable-commits", 14),
            ("rt-copied-writable-compared-bytes", 40_960 + 16_384),
            ("rt-copied-writable-sync-ns", 1_000_000 + 2_500_000),
            ("rt-copied-read-only-why-3-commits", 2 + 3),
            ("rt-copied-read-only-why-3-bytes", 8_192 + 12_288),
            ("rt-copied-read-only-why-5-commits", 1),
            ("rt-copied-read-only-why-5-bytes", 4_096),
            ("rt-copied-read-only-commits", 3),
            ("rt-copied-read-only-copied-bytes", 12_288),
            ("rt-copied-read-only-sync-ns", 125_000),
            ("rt-copied-read-only-why-12-commits", 1),
            ("rt-copied-read-only-why-12-bytes", 65_536),
            ("rt-copied-unchanging-commits", 4),
            ("other-kind", 9),
        ];
        assert_eq!(
            copied_line(&before, &now),
            "rt copied: writable commits 4 bytes 16384 sync 2.500 ms, read-only commits 3 bytes \
             12288 sync 0.125 ms, unchanging commits 4 bytes 0 sync 0.000 ms; read-only by why: \
             why 3 commits 3 bytes 12288, why 12 commits 1 bytes 65536"
        );
        assert_eq!(
            copied_line(&now, &now),
            "rt copied: writable commits 0 bytes 0 sync 0.000 ms, read-only commits 0 bytes 0 sync \
             0.000 ms, unchanging commits 0 bytes 0 sync 0.000 ms; read-only by why: none"
        );
    }
}
