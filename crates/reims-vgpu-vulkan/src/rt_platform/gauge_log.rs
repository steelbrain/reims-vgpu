//! rt's gauges looked at while a boot runs: every [`PERIOD`], the gauges of the process's latest
//! device (`super::device::gauges`) go to the counts line's highest, and where the target
//! [`TARGET`] is on at debug, one line of its memory gauges goes to the host's log where they
//! changed since the line before, so a boot's reader can tell the memory rt holds from the memory
//! its objects use. A diagnostic: the gauges are rt's own, which no Metal call answers, and which
//! lines the host writes is free under the contract.
//!
//! - **Always looking.** [`start`] makes the thread at the process's first device's open, whatever
//!   the log, and each look gives the gauges to the counts line's highest
//!   (`super::device::note_gauges`), so that the counts line's `rt-<gauge>-most` are the gauges'
//!   highest at a 5 s look, not only at the counts' folds. A look costs the work the gauges count
//!   nothing, once every 5 s: a lock of the library's own (the latest device's counters,
//!   `super::device::gauges`) around rt's read of its gauges, a relaxed load of each of its
//!   counters and a read of its clock, which takes no lock of rt's; one query of the driver, of its
//!   heaps' budgets (`super::heaps`); a lock of the gauges' highest; and the degradation counts'
//!   lock for each gauge that rose past its highest.
//! - **Never beside the exit.** A look asks the driver, so each is a step of the exit gate
//!   ([`crate::exit_gate`]): the process's exit waits for a look in progress, and none starts after
//!   it began ([`each_period`]).
//! - **Lines asked for by name.** A look writes its lines only where `REIMS_VGPU_LOG` names the
//!   target itself at debug (`info,reims_vgpu::rt_gauges=debug`: `crate::core::logging::names`),
//!   as reims-vgpu's work lines (`reims_vgpu::work`) are, and the log writes them ([`logs`]). A
//!   lone level, such as a bug report's `debug`, writes none, nor does a test's capture of the
//!   log, so no line comes between the lines a test reads.
//! - **One thread a process.** It reads the latest device's gauges at each look, so a device made
//!   after a let-go is read with no thread of its own, and a device torn down reads as zeros, which
//!   leave the highest as it was.
//! - **A line** is `rt gauges: NAME VALUE, ...` ([`line()`]), each name the field of rt's `Gauges`
//!   it reads, bytes and counts as rt keeps them: the Private and the Shared pool's allocations,
//!   their idle allocations and reserve, the blocks taken from them, the live buffers in them and
//!   the long allocations held again, the textures' places in texture blocks, which are Private
//!   blocks, and outside the pools, the textures' allocations of their own, the spills, the bytes
//!   rt holds in host memory against the guest's limit (the pool's Shared allocations and the
//!   spills: `host_bytes`, which rt refuses to take past the limit), the imports, the surface
//!   imports, and the preprocess regions, each a buffer on an allocation of
//!   its own, that executions of indirect command buffers hold (each taken at an execution's
//!   record and given back when its command buffer completes) and that no execution holds, kept
//!   for the next ones, and the textures' resolve images; then the live `VkDeviceMemory`
//!   allocations, the imports, surface imports and exports among them, the live buffers and
//!   textures, the resolve images, and the releases that wait for the command buffers committed
//!   before them, those of them waiting behind a command buffer committed and not yet submitted,
//!   the bytes handed to rt's block-maker thread to free and not yet freed, the command buffers
//!   committed and not yet scheduled, and the released textures over a Managed buffer's device
//!   copy whose images their buffers keep for a copy back; then, on a device without the
//!   attachment feedback loop, where every pass renders through a render pass object, and 0 on a
//!   device with it, the render pass objects kept and the framebuffers of the passes in flight; then
//!   the bytes the texture blocks and the takes of Private blocks hold, beside the bytes used of
//!   them and the sparse bytes among them, the exports', the shadows', the staging regions' and
//!   the plane stand-ins' bytes, and the frees handed to the block maker and not yet done, so
//!   that what the runtime keeps can be told from what a live object uses; last, the
//!   `VkCommandBuffer`s rt's recorders hold, and those of its idle recorders among them, behind
//!   each of which a driver may keep memory of its own. A look at which none changed writes no
//!   line ([`Lines`]).
//! - **The completed handlers' line.** Each look that writes lines also writes the line of the
//!   completed handlers that held rt's completion thread (`super::handler_times`), where it
//!   changed since the line before, whether or not a device is made.
//! - **The idle frees' line.** Each look that writes lines also writes `rt idle frees: NAME VALUE,
//!   ...` ([`idle_line`]) where it changed since the line before: of the latest device's metrics,
//!   since the device was made, the idle allocations rt freed, Shared and Private together, by
//!   how long each had been idle as its free began (`Metrics::idle_frees_by_age`, each bucket
//!   named for its counts line code, `idle_frees_under_250ms` to `idle_frees_1s_up`), the
//!   Shared and the Private allocations made within a second after such a free of one of their
//!   class and length (`shared_remade_after_frees`, `private_remade_after_frees`), and the same
//!   frees by why each was freed
//!   (`Metrics::idle_frees_by_cause`, each cause named for its counts line code,
//!   `idle_frees_passed_over`, `idle_frees_quiet`, `idle_frees_short_of_memory`,
//!   `idle_frees_spilled` and `idle_frees_over_bound`), and last the idle recorders whose command
//!   pools rt reset to give their memory back (`recorder_releases`). A VM's process makes one
//!   device, so a run's frees are the last line of the run less the last line before it
//!   (`super::device::IDLE_FREES_BY_AGE_CODES`).
//! - **The Private peak's line.** Each look that writes lines also writes `rt private peak: NAME
//!   VALUE, ...` ([`peak_line`]) where it rose since the line before: the read of rt's
//!   gauges that saw the most bytes of the pool's Private allocations over the process's devices
//!   (`super::device::note_private_peak`), at a look, a take of a Private block or a texture's
//!   make: `private_allocation_bytes`, its parts `texture_block_held_bytes`,
//!   `private_take_held_bytes` and `private_idle_bytes`, then `texture_block_bytes`,
//!   `texture_own_bytes` and `command_buffers`, each the field of rt's `Gauges` it reads. Each is
//!   a load of its own, not one snapshot of rt's: a change in flight between two loads can leave
//!   the three parts off `private_allocation_bytes` by its bytes. Last comes
//!   `private_pool_bytes_most_at_take`, the counts line's `rt-private-pool-bytes-most-at-take`
//!   (`super::buffer::PRIVATE_POOL_MOST_AT_TAKE_CODE`), in bytes and in GiB to two decimals: the
//!   same high-water read only at the takes of Private blocks, which the peak's reads include, so
//!   never above the peak's `private_allocation_bytes`.

use std::sync::Once;
use std::time::Duration;

use metal2vulkan_runtime as rt;

use crate::exit_gate::{self, Step};

/// The log target of the lines, at debug, which [`start`] asks the log for.
pub(crate) const TARGET: &str = "reims_vgpu::rt_gauges";

/// How often the thread looks at the gauges.
#[cfg(not(test))]
pub(crate) const PERIOD: Duration = Duration::from_secs(5);

/// How often the thread looks at the gauges in the crate's tests, so that a test of a look sees
/// one without a wait of 5 s.
#[cfg(test)]
pub(crate) const PERIOD: Duration = Duration::from_millis(50);

/// The gauges a line holds, in its order, each by its field's name.
macro_rules! named {
    ($gauges:expr; $($field:ident),* $(,)?) => {
        [$((stringify!($field), $gauges.$field)),*]
    };
}

/// The line of `gauges` (the module docs).
pub(crate) fn line(gauges: &rt::Gauges) -> String {
    let named = named!(gauges;
        private_allocation_bytes,
        private_idle_bytes,
        private_reserve_bytes,
        private_placed_bytes,
        private_buffer_bytes,
        texture_block_bytes,
        private_long_reused_bytes,
        shared_allocation_bytes,
        shared_idle_bytes,
        shared_reserve_bytes,
        shared_placed_bytes,
        shared_buffer_bytes,
        shared_long_reused_bytes,
        texture_own_bytes,
        spilled_bytes,
        managed_spilled_bytes,
        host_bytes,
        import_bytes,
        surface_import_bytes,
        preprocess_used_bytes,
        preprocess_idle_bytes,
        resolve_image_bytes,
        blocks,
        imports,
        surface_imports,
        exports,
        buffers,
        textures,
        resolve_images,
        releases_waiting,
        releases_behind_unsubmitted,
        unfreed_bytes,
        unsubmitted_command_buffers,
        managed_overs_released,
        render_passes,
        framebuffers,
        texture_block_held_bytes,
        texture_block_sparse_bytes,
        private_take_bytes,
        private_take_held_bytes,
        private_take_sparse_bytes,
        export_bytes,
        shadow_bytes,
        staging_bytes,
        plane_stand_in_bytes,
        frees_in_flight,
        recorder_command_buffers,
        idle_recorder_command_buffers,
    );
    let pairs: Vec<String> = (named.iter())
        .map(|(name, value)| format!("{name} {value}"))
        .collect();
    format!("rt gauges: {}", pairs.join(", "))
}

/// The idle frees' line of `m`, the latest device's metrics (the module docs).
fn idle_line(m: &rt::Metrics) -> String {
    let named = |(code, n): (&str, u64)| {
        let name = code.strip_prefix("rt-").unwrap_or(code).replace('-', "_");
        format!("{name} {n}")
    };
    let ages = super::device::IDLE_FREES_BY_AGE_CODES;
    let mut pairs: Vec<String> = (ages.into_iter().zip(m.idle_frees_by_age))
        .map(named)
        .collect();
    let (shared, private) = (m.shared_remade_after_frees, m.private_remade_after_frees);
    pairs.push(format!("shared_remade_after_frees {shared}"));
    pairs.push(format!("private_remade_after_frees {private}"));
    let by = m.idle_frees_by_cause;
    let causes = [
        by.passed_over,
        by.quiet,
        by.short_of_memory,
        by.spilled,
        by.over_bound,
    ];
    let codes = super::device::IDLE_FREES_BY_CAUSE_CODES;
    pairs.extend(codes.into_iter().zip(causes).map(named));
    pairs.push(format!("recorder_releases {}", m.recorder_releases));
    format!("rt idle frees: {}", pairs.join(", "))
}

/// The Private peak's line of `peak` and of `at_take`, the most bytes of the pool's Private
/// allocations a read at a take of a Private block saw (the module docs).
fn peak_line(peak: &super::device::PrivatePeak, at_take: u64) -> String {
    let named = named!(peak;
        private_allocation_bytes,
        texture_block_held_bytes,
        private_take_held_bytes,
        private_idle_bytes,
        texture_block_bytes,
        texture_own_bytes,
        command_buffers,
    );
    let mut pairs: Vec<String> = (named.iter())
        .map(|(name, value)| format!("{name} {value}"))
        .collect();
    let gib = at_take as f64 / f64::from(1u32 << 30);
    pairs.push(format!(
        "private_pool_bytes_most_at_take {at_take} ({gib:.2} GiB)"
    ));
    format!("rt private peak: {}", pairs.join(", "))
}

/// The line before.
#[derive(Default)]
pub(crate) struct Lines {
    last: Option<String>,
}

impl Lines {
    /// The line of `gauges`, or None where it is the line before's.
    pub(crate) fn next(&mut self, gauges: &rt::Gauges) -> Option<String> {
        let now = line(gauges);
        if self.last.as_ref() == Some(&now) {
            return None;
        }
        self.last = Some(now.clone());
        Some(now)
    }
}

/// Whether a look writes its lines (the module docs): `REIMS_VGPU_LOG` names [`TARGET`] at debug
/// and the log writes its lines.
fn logs() -> bool {
    crate::core::logging::names(TARGET, log::Level::Debug)
        && log::log_enabled!(target: TARGET, log::Level::Debug)
}

/// What the thread keeps from one look to the next: the lines before.
#[derive(Default)]
struct Looks {
    /// The gauges' line before.
    lines: Lines,
    /// The completed handlers' line before.
    handlers: String,
    /// The idle frees' line before.
    idle: String,
    /// The Private peak and the high-water at takes of the line before, zero before the first.
    peak: (super::device::PrivatePeak, u64),
}

impl Looks {
    /// A look (the module docs): the latest device's gauges, where one was made, to the counts
    /// line's highest, whatever the log, and its heaps' budgets (`super::heaps`); then, where
    /// `logs`, the completed handlers' line, the gauges' line, the idle frees' line and the Private
    /// peak's line, each where it changed. It asks the driver, in `step`.
    fn look(&mut self, step: &Step, logs: bool) {
        let gauges = super::device::gauges();
        if let Some(gauges) = &gauges {
            super::device::note_gauges(gauges);
        }
        super::heaps::look(step);
        if !logs {
            return;
        }
        let now = super::handler_times::line();
        if now != self.handlers {
            log::debug!(target: TARGET, "{now}");
            self.handlers = now;
        }
        if let Some(line) = gauges.and_then(|gauges| self.lines.next(&gauges)) {
            log::debug!(target: TARGET, "{line}");
        }
        if let Some(metrics) = super::device::metrics() {
            let now = idle_line(&metrics);
            if now != self.idle {
                log::debug!(target: TARGET, "{now}");
                self.idle = now;
            }
        }
        let peak = (
            super::device::private_peak(),
            super::buffer::private_pool_most_at_take(),
        );
        if peak != self.peak {
            log::debug!(target: TARGET, "{}", peak_line(&peak.0, peak.1));
            self.peak = peak;
        }
    }
}

/// Starts the thread that looks at the gauges (the module docs), once a process, whatever the
/// log: each [`PERIOD`] a look, which writes its lines only where [`logs`].
pub(super) fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let mut looks = Looks::default();
        if let Err(error) = each_period(move |step| looks.look(step, logs())) {
            log::debug!(target: TARGET, "the gauges' thread was not made: {error}");
        }
    });
}

/// Starts the thread, which runs `look` every [`PERIOD`], for good, each time as a step of the exit
/// gate's. Once the process's exit closed the gate, the thread parks. The gate's hook is registered
/// here, after the driver was loaded, so that the exit waits for the first look too.
fn each_period(mut look: impl FnMut(&Step) + Send + 'static) -> std::io::Result<()> {
    exit_gate::arm();
    let thread = crate::core::work::spawn_driver("reims-vgpu-gauges", move || {
        loop {
            std::thread::sleep(PERIOD);
            let Some(step) = exit_gate::step() else {
                exit_gate::stay()
            };
            look(&step);
        }
    });
    thread.map(|_: std::thread::JoinHandle<()>| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;

    /// The gauges' thread, made at a device's open, gives the gauges to the counts line's highest
    /// at its looks with its lines off, on the GPU the test holds: a compute state made and kept
    /// moves rt's kernel gauges (`Gauges::kernels`, `Gauges::kernel_entries`), and a look of the
    /// thread's counts each at least at its value with the state kept, with no fold of the counts
    /// (`super::super::device::fold_metrics`) and no let-go before it.
    #[test]
    fn on_vulkan_the_gauges_thread_notes_the_gauges_with_its_lines_off() {
        use crate::core::platform::device::GpuDevice as _;
        use crate::core::platform::os::clock::Clock as _;
        use crate::core::platform::resource::Library as _;
        use crate::rt_platform::RtPlatform;

        /// `tests/shaders/compute_tgstatic.metal`'s kernel.
        const TGSTATIC: &[u8] =
            include_bytes!("../../../../tests/shaders/compute_tgstatic.metallib");

        assert!(!logs(), "the test's log asks for no gauges' lines");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU");
        let counters = device.rt().counters();
        let library = device.new_library(TGSTATIC);
        let library = library.expect("a metallib").expect("a library");
        let made = library.new_function("tg_static");
        let kernel = made.expect("the kernel");
        let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let state = made.expect("a compute state").expect("a compute state");
        let kept = counters.gauges();
        assert!(kept.kernels > 0 && kept.kernel_entries > 0, "{kept:?}");
        let noted = || {
            counted("rt-kernels-most") >= kept.kernels
                && counted("rt-kernel-entries-most") >= kept.kernel_entries
        };
        let clock = crate::os::OsClock::new();
        let start = clock.now_mono();
        while !noted() {
            let waited = clock.now_mono().saturating_duration_since(start);
            assert!(
                waited < Duration::from_secs(10),
                "a look of the thread's, every {PERIOD:?}, within 10 s"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(state);
    }

    /// The process's exit waits for the look in progress, and none starts beside what the exit runs
    /// after it, a driver's destructors among them: a child exits while a look is held as in the
    /// driver, and an exit handler registered before the looks waits for three periods.
    #[test]
    fn an_exit_waits_for_the_look_in_progress_and_no_look_follows() {
        use crate::exit_gate::tests::{atexit, child, exit, is_child, say};

        const TEST: &str = "rt_platform::gauge_log::tests::\
                            an_exit_waits_for_the_look_in_progress_and_no_look_follows";
        extern "C" fn a_destructor() {
            say("the destructors begin");
            std::thread::sleep(PERIOD * 3);
            say("the destructors end");
        }
        if is_child(TEST) {
            // SAFETY: a function that returns, called once, at the exit.
            assert_eq!(unsafe { atexit(a_destructor) }, 0);
            let (began, at_begin) = std::sync::mpsc::channel();
            let looks = each_period(move |_| {
                say("a look begins");
                let _ = began.send(());
                std::thread::sleep(PERIOD * 2);
                say("a look ends");
            });
            looks.unwrap();
            at_begin.recv().unwrap();
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let out = child(TEST);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let said = String::from_utf8_lossy(&out.stderr);
        let said: Vec<&str> = (said.lines())
            .filter(|l| l.starts_with("a look") || l.starts_with("the destructors"))
            .collect();
        let whole = [
            "a look begins",
            "a look ends",
            "the destructors begin",
            "the destructors end",
        ];
        assert_eq!(said, whole);
    }

    #[test]
    fn a_gauges_line_names_each_gauge_and_comes_again_only_on_a_change() {
        let mut gauges = rt::Gauges::default();
        gauges.private_allocation_bytes = 33_554_432;
        gauges.private_idle_bytes = 16_777_216;
        gauges.private_reserve_bytes = 16_777_216;
        gauges.private_placed_bytes = 8_388_608;
        gauges.private_buffer_bytes = 1_048_576;
        gauges.texture_block_bytes = 4_194_304;
        gauges.shared_allocation_bytes = 16_777_216;
        gauges.shared_placed_bytes = 65_536;
        gauges.shared_buffer_bytes = 65_536;
        gauges.texture_own_bytes = 2_097_152;
        gauges.host_bytes = 16_777_216;
        gauges.import_bytes = 3_145_728;
        gauges.preprocess_used_bytes = 1_179_648;
        gauges.preprocess_idle_bytes = 524_288;
        gauges.resolve_image_bytes = 3_686_400;
        gauges.blocks = 6;
        gauges.imports = 3;
        gauges.buffers = 4;
        gauges.textures = 5;
        gauges.resolve_images = 1;
        gauges.releases_waiting = 2;
        gauges.releases_behind_unsubmitted = 1;
        gauges.unfreed_bytes = 524_288;
        gauges.unsubmitted_command_buffers = 1;
        gauges.managed_overs_released = 2;
        gauges.render_passes = 3;
        gauges.framebuffers = 2;
        gauges.texture_block_held_bytes = 8_388_608;
        gauges.private_take_bytes = 131_072;
        gauges.private_take_held_bytes = 16_777_216;
        gauges.staging_bytes = 262_144;
        gauges.frees_in_flight = 1;
        gauges.recorder_command_buffers = 40;
        gauges.idle_recorder_command_buffers = 32;
        let expected = "rt gauges: private_allocation_bytes 33554432, private_idle_bytes 16777216, \
                        private_reserve_bytes 16777216, private_placed_bytes 8388608, \
                        private_buffer_bytes 1048576, texture_block_bytes 4194304, \
                        private_long_reused_bytes 0, shared_allocation_bytes 16777216, \
                        shared_idle_bytes 0, shared_reserve_bytes 0, shared_placed_bytes 65536, \
                        shared_buffer_bytes 65536, shared_long_reused_bytes 0, \
                        texture_own_bytes 2097152, spilled_bytes 0, managed_spilled_bytes 0, \
                        host_bytes 16777216, import_bytes 3145728, surface_import_bytes 0, \
                        preprocess_used_bytes 1179648, preprocess_idle_bytes 524288, \
                        resolve_image_bytes 3686400, blocks 6, imports 3, surface_imports 0, \
                        exports 0, buffers 4, textures 5, resolve_images 1, releases_waiting 2, \
                        releases_behind_unsubmitted 1, unfreed_bytes 524288, \
                        unsubmitted_command_buffers 1, managed_overs_released 2, \
                        render_passes 3, framebuffers 2, texture_block_held_bytes 8388608, \
                        texture_block_sparse_bytes 0, private_take_bytes 131072, \
                        private_take_held_bytes 16777216, private_take_sparse_bytes 0, \
                        export_bytes 0, shadow_bytes 0, staging_bytes 262144, \
                        plane_stand_in_bytes 0, frees_in_flight 1, \
                        recorder_command_buffers 40, idle_recorder_command_buffers 32";
        assert_eq!(line(&gauges), expected);

        let mut lines = Lines::default();
        assert_eq!(lines.next(&gauges).as_deref(), Some(expected));
        assert_eq!(lines.next(&gauges), None, "nothing changed");
        gauges.textures = 6;
        let changed = lines.next(&gauges).expect("a gauge changed");
        assert!(
            changed.contains("buffers 4, textures 6, resolve_images 1, releases_waiting 2, "),
            "{changed}"
        );
        gauges.framebuffers = 1;
        let changed = lines.next(&gauges).expect("a gauge changed");
        assert!(
            changed.contains("managed_overs_released 2, render_passes 3, framebuffers 1, "),
            "{changed}"
        );
        let zeros = line(&rt::Gauges::default());
        assert_eq!(
            lines.next(&rt::Gauges::default()),
            Some(zeros),
            "a torn-down device's"
        );
    }

    /// The idle frees' line names each bucket of rt's idle frees by its counts line code, in
    /// rt's order, then the Shared and the Private allocations made again, then the same frees by
    /// each cause, named for its counts line code, in the order of rt's fields, then the recorders
    /// released (the module docs).
    #[test]
    fn an_idle_frees_line_names_each_bucket_each_classs_remakes_and_each_cause() {
        let mut metrics = rt::Metrics::default();
        metrics.idle_frees_by_age = [3, 1_612, 40, 7, 2, 1];
        metrics.shared_remade_after_frees = 60;
        metrics.private_remade_after_frees = 1_590;
        metrics.idle_frees_by_cause.passed_over = 1_655;
        metrics.idle_frees_by_cause.quiet = 6;
        metrics.idle_frees_by_cause.short_of_memory = 3;
        metrics.idle_frees_by_cause.spilled = 1;
        metrics.idle_frees_by_cause.over_bound = 2;
        metrics.recorder_releases = 5;
        assert_eq!(
            idle_line(&metrics),
            "rt idle frees: idle_frees_under_250ms 3, idle_frees_250_275ms 1612, \
             idle_frees_275_350ms 40, idle_frees_350_500ms 7, idle_frees_500ms_1s 2, \
             idle_frees_1s_up 1, shared_remade_after_frees 60, \
             private_remade_after_frees 1590, idle_frees_passed_over 1655, \
             idle_frees_quiet 6, idle_frees_short_of_memory 3, idle_frees_spilled 1, \
             idle_frees_over_bound 2, recorder_releases 5"
        );
    }

    /// The Private peak's line names the peak's Private allocation bytes, their three parts, then
    /// the texture places, the textures' own allocations and the command buffers, and last the
    /// high-water at the takes of Private blocks in bytes and in GiB (the module docs).
    #[test]
    fn a_private_peak_line_names_the_peak_and_its_parts() {
        let peak = super::super::device::PrivatePeak {
            private_allocation_bytes: 5_838_471_168,
            texture_block_held_bytes: 4_311_744_512,
            private_take_held_bytes: 1_476_395_008,
            private_idle_bytes: 50_331_648,
            texture_block_bytes: 4_026_531_840,
            texture_own_bytes: 33_554_432,
            command_buffers: 17,
        };
        assert_eq!(
            peak_line(&peak, 5_771_362_304),
            "rt private peak: private_allocation_bytes 5838471168, \
             texture_block_held_bytes 4311744512, private_take_held_bytes 1476395008, \
             private_idle_bytes 50331648, texture_block_bytes 4026531840, \
             texture_own_bytes 33554432, command_buffers 17, \
             private_pool_bytes_most_at_take 5771362304 (5.38 GiB)"
        );
    }
}
