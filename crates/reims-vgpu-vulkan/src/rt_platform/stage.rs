//! A stage's fill on the rt platform: a helper process that compiles it ([`fills`]).
//!
//! rt refuses, in the VM's process, a kernel's `VkPipeline` whose module weighs past its stage
//! bound and whose compile its cache directory does not hold (`Error::StageUnfilled`), naming the
//! pipeline by its request ([`StageKey`], [`stage_of`]), and the device's fills ([`StageFills`])
//! start one fill a request. Each fill here is a helper process (`os::compile_helper`), the
//! program [`HELPER`] beside the process's executable ([`helper_run`]):
//! - **The talk** is rt's `Device::fill_stage` over the helper's stdin and stdout, which keeps the
//!   compile's cache data in the cache directory for the pipeline's later makes, and answers the
//!   helper's own times (`StageSpans`): its device's creation and its compile, logged with the
//!   talk's wall time and the module's weight (`StageRequest::weight`). For a guess no call had
//!   joined as its helper started it is `Device::fill_guessed_stage`, whose data the directory lets
//!   go of before what a make has used.
//! - **The kept answer fills the stage** as the talk returns it ([`filled`]), with the helper still
//!   running: what waited for the fill, a held create among it, goes on then. The helper's end can
//!   come seconds later, as its driver closes and its process exits (**measured**, 6.0 to 6.6 s on
//!   a busy host). The helper ends by itself, and holds its seat, and with it its part of the
//!   host's room, and its caps until it has (`os::compile_helper`).
//! - **Any other fill's end** ([`fill_end`]) is the talk's answer first: a compile the driver
//!   failed is a breach rt kept, but for one that ended out of memory or with its device lost
//!   ([`of_the_host`]): that says nothing of the stage, rt keeps nothing of it, and
//!   the fill failed. Otherwise it is how the helper ended. Killed at its memory cap at the ceiling
//!   (`Limits::memory`) or at its time cap, or dead before its whole reply (`HelperEnd::died`: a
//!   fault's signal, an exception's status or a panic, as a driver that faults in its compile ends
//!   it, and alike where the death came before rt's serve, in rt's instance or its devices'
//!   listing), the helper breached its stage: the breach is recorded with rt
//!   (`Device::record_stage_breach`, `StageBreach::Ended` for a death), so the pipeline's makes
//!   refuse it (`Gap::StageSize`) with no helper asked again. As the host's state can cause a death
//!   or a kill at the time cap, rt keeps the first of a stage for its device's life alone: the VM's
//!   next start asks a helper once more, and a second one, in another life, refuses in every later
//!   one. It keeps a memory breach with the ceiling the device was opened with
//!   (`DeviceOptions::stage_memory_ceiling`, `super::device::shared_options`), and on a device
//!   given a higher ceiling, a host with more memory, the breach is a miss and a helper is asked
//!   again; a death with the version of rt's helper code, so a runtime whose helper code changed
//!   asks again; and under a driver of another version every breach is a miss, as the stage's key
//!   holds the driver's cache header. Otherwise the fill is cancelled, or failed, with nothing
//!   recorded: no helper, one of another build's wire, one that found no device of the request's or
//!   enabled other features, no cache directory, a helper that ended before its reply with no death
//!   (its own failure's exit, `os::compile_helper::SERVED_NONE`, or an end another process asked
//!   for, as a terminal's Ctrl+C), and a helper killed at a memory cap the host's room set below
//!   the ceiling, as the same stage fits on a host with room.
//! - **What the guest meets.** A failed or a breached fill alike fails the guest's create of the
//!   pipeline held for it, and skips the dispatches that waited for it, counted under its end's
//!   code. After a failed fill, each make or dispatch of the stage within the next minute
//!   (`END_KEPT`) is answered the kept end as these were, and the first after it asks a helper
//!   again: a stage refused while the host was short of memory compiles once it has room, with no
//!   restart of the VM. A filled stage refused more than a minute after its fill, as rt's cache
//!   directory keeps a bounded size and removes the entries used longest ago, asks a helper again
//!   too, and its dispatch waits as the first did; one refused right after its fill, as where the
//!   helper's device keys it otherwise than this one, is not filled again in this run. After a
//!   breach, each later make or dispatch of the stage, in this run and as long as rt keeps the
//!   breach, is rt's refusal at once (`Gap::StageSize`, counted under `rt-refused-gap`), with no
//!   helper asked: a create fails, and a dispatch encodes nothing and fails its command buffer
//!   with `Internal` (1), as the first did (`super::compute`).
//! - **A guess's helper** (`core::platform::stage`, "A guess's fill") records no breach of its
//!   own where no call has joined it: its fill then fails, and the call's own fill, once there is
//!   one, records what it meets. The breach rt kept of a compile the driver failed stands.
//! - A cancel of the fill kills the helper.
//!
//! Where there is no helper to run, no fill starts, and the stage's fill ends
//! [`FillEnd::Failed`] at once: nothing is recorded, and a make of the stage refuses as before.
//!
//! **The helper's side** is [`helper_main`], the main of the program `reims-vgpu-compile`
//! (`src/bin/reims-vgpu-compile.rs` of `reims-vgpu`, whose own work it does too), which the dist
//! tree and the installs put beside the library's host (QEMU). It opens its device on the card the VM's device is on, which its one
//! argument names by `deviceUUID`, with the options the VM's device was opened with
//! (`super::device::shared_options`): rt takes its compile only from a device that enabled what
//! the VM's did. Its first act is to set its own core-file limit to none, so its crash writes no
//! core file (`crate::os::compile_helper`'s docs, "A helper's crash writes no core file"). Where
//! it serves no reply of its own accord (no device of the argument's, no instance, a failed watch
//! of the library's process, its pipes), it exits with a code of its own
//! (`os::compile_helper::SERVED_NONE`).
//!
//! **Each helper's footprint** is logged as it ends, with its fill's key ([`footprints_line`]):
//! the largest its reads saw, the largest growth from one read to the next, its own cap, and how
//! far past that cap it got, which a run reads the cap's margin from.
//!
//! Each fill's start is logged with the site that asked for it ([`Site`]), and rt's refusals are
//! counted by their site, each under a code of its own, apart from the refusals the calls end
//! with: a state's make refused ([`UNFILLED_AT_MAKE`]), and a dispatch refused
//! ([`UNFILLED_AT_DISPATCH`]) whether or not it is made after its fill. The make ahead's refusals
//! are not counted: what the guest meets is its dispatch's. A dispatch its stage's fill skips, one
//! that failed or breached, is counted under its end's code ([`SKIPPED_FAILED`],
//! [`SKIPPED_BREACHED`], [`skipped`]), and its command buffer fails with `Internal` (1)
//! (`super::compute`).

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io::Write as _;
use std::process::{ChildStdin, ChildStdout, ExitCode};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use metal2vulkan_runtime as rt;

use crate::core::platform::os::Clock;
use crate::core::platform::stage::{
    Ask, Asked, Cancel, FillDone, FillEnd, Site, StageFills, Start,
};
use crate::core::sync::Mutex;
use crate::os::compile_helper::{
    Footprints, Helper, HelperEnd, HelperRun, Limits, SERVED_NONE, Seats,
};
use crate::os::{HelperProcess, OsClock};

/// The helper's program, beside the process's executable, with the OS's executable suffix.
pub(crate) const HELPER: &str = "reims-vgpu-compile";

/// The guard of the host's helpers' seats ([`Seats::guard`]), beside which the seats' lock files
/// lie, in the library's cache directory (`crate::os::cache_directory`).
const LOCK: &str = "compile-helper.lock";

/// What a stage's refusal names, and a device's fills are keyed by: rt's request of the
/// `VkPipeline`, equal for every refusal of one pipeline.
pub type StageKey = rt::StageRequest;

/// The degradation code of a pipeline state's make that rt refused for a stage whose compile is
/// not in its store (`Error::StageUnfilled`): the make fails, and the stage's fill starts.
pub(crate) const UNFILLED_AT_MAKE: &str = "stage-unfilled-make";

/// The degradation code of a dispatch that rt refused so: it waits for its stage's fill, and is
/// made after a fill that filled the store, else refused.
pub(crate) const UNFILLED_AT_DISPATCH: &str = "stage-unfilled-dispatch";

/// The degradation code of a dispatch skipped after its stage's fill failed (nothing recorded, the
/// stage not filled): its command buffer fails with `Internal` (1) ([`skipped`]).
pub(crate) const SKIPPED_FAILED: &str = "stage-skipped-failed";

/// The degradation code of a dispatch skipped after its stage's fill breached (the breach
/// recorded): its command buffer fails with `Internal` (1) ([`skipped`]).
pub(crate) const SKIPPED_BREACHED: &str = "stage-skipped-breached";

/// Whether a dispatch at `sel` whose stage's fill ended `end` is skipped: where the fill failed
/// or breached, counted under [`SKIPPED_FAILED`] or [`SKIPPED_BREACHED`], the process's first of
/// each code writing its line on stderr. A dispatch skipped so encodes nothing, and its command
/// buffer fails with `Internal` (1) (`super::compute`).
pub(crate) fn skipped(sel: &'static str, end: FillEnd) -> bool {
    static SAID_FAILED: AtomicBool = AtomicBool::new(false);
    static SAID_BREACHED: AtomicBool = AtomicBool::new(false);
    let (code, said, how) = match end {
        FillEnd::Failed => (SKIPPED_FAILED, &SAID_FAILED, "failed"),
        FillEnd::Breached => (SKIPPED_BREACHED, &SAID_BREACHED, "breached"),
        FillEnd::Filled | FillEnd::Guessed | FillEnd::Cancelled => return false,
    };
    crate::answer::count_kind(code);
    if !said.swap(true, Ordering::Relaxed) {
        super::unbuilt::say(&format!(
            "reims-vgpu: {sel}: skipped, its stage's fill {how}: its command buffer fails with \
             Internal (1) ({code}), the first of its kind\n"
        ));
    }
    true
}

/// The request whose fill rt's refusal `error` waits for, where it is such a refusal
/// (`Error::StageUnfilled`).
pub(crate) fn stage_of(error: &rt::Error) -> Option<StageKey> {
    match error {
        rt::Error::StageUnfilled(request) => Some(request.clone()),
        _ => None,
    }
}

/// `stage`, the stage a refusal at the site counted under `code` names ([`stage_of`]), counted
/// under `code` where there is one.
pub(crate) fn counted<K>(code: &'static str, stage: Option<K>) -> Option<K> {
    if stage.is_some() {
        crate::answer::count_kind(code);
    }
    stage
}

/// The request whose fill a dispatch's refusal `error` waits for ([`stage_of`]), or a commit's of an
/// execution of dispatches it records, counted under [`UNFILLED_AT_DISPATCH`] where there is one:
/// twice for a dispatch refused so again after its stage's fill filled the store.
pub(crate) fn unfilled_at_dispatch(error: &rt::Error) -> Option<StageKey> {
    counted(UNFILLED_AT_DISPATCH, stage_of(error))
}

/// Fills that `start` runs ([`StageFills`]), their ends timed by the OS's clock.
fn timed_fills<K: Eq + std::hash::Hash + Clone + Send + 'static>(start: Start<K>) -> StageFills<K> {
    let clock = OsClock::new();
    StageFills::new(start, Box::new(move || clock.now_mono()))
}

/// The fills of `device`, whose physical device's `deviceUUID` is `uuid`: each runs the helper
/// ([`helper_run`]), hands its pipes to rt's `fill_stage`, or to `fill_guessed_stage` for a guess,
/// and records the breach of a helper killed at the ceiling or its time cap, or dead before its
/// reply (the module's docs).
pub(crate) fn fills(device: rt::Device, uuid: [u8; 16]) -> StageFills<StageKey> {
    let talks = device.clone();
    timed_fills(stage_start(
        move || helper_run(uuid),
        move |request: &StageKey, asked, to_helper, from_helper| {
            let clock = OsClock::new();
            let began = clock.now_mono();
            let filled = match asked {
                Asked::Now => talks.fill_stage(request, to_helper, from_helper),
                Asked::Guessed | Asked::Gone => {
                    talks.fill_guessed_stage(request, to_helper, from_helper)
                }
            };
            if let Ok(spans) = &filled {
                let took = clock.now_mono().saturating_duration_since(began);
                log::info!(
                    target: super::TARGET,
                    "stage {request:?}: filled by its helper in {} ms: weight {}, its device {} \
                     ms, its compile {} ms",
                    took.as_millis(),
                    request.weight(),
                    spans.device_nanos / 1_000_000,
                    spans.compile_nanos / 1_000_000
                );
            }
            filled
        },
        move |request, breach| device.record_stage_breach(request, breach),
    ))
}

/// What runs the helper of a device whose `deviceUUID` is `uuid`: the program [`HELPER`] beside
/// the process's executable, given the UUID in hex, at the host's caps, taking one of the host's
/// seats, whose guard is [`LOCK`] in the library's cache directory, which it makes where it is
/// missing.
///
/// Err: why there is no helper to run, as said.
fn helper_run(uuid: [u8; 16]) -> Result<HelperRun, String> {
    let program = crate::os::compile_helper::beside_us(HELPER)?;
    let dir = crate::os::cache_directory().ok_or("the host names no cache directory")?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(HelperRun {
        program,
        args: vec![OsString::from(hex(&uuid))],
        envs: Vec::new(),
        limits: Limits::of_host(),
        seats: Seats::of_host(dir.join(LOCK)),
        label: String::new(),
        ask: Ask::of_a_call(),
    })
}

/// `uuid` in lowercase hex, as the helper's argument names its device's `deviceUUID`.
fn hex(uuid: &[u8; 16]) -> String {
    uuid.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The `deviceUUID` the helper's argument `arg` names in hex ([`hex`]).
///
/// Err: why `arg` names none.
fn uuid_of(arg: Option<&OsStr>) -> Result<[u8; 16], String> {
    let text = arg.ok_or("it has no argument naming a deviceUUID")?;
    let text = (text.to_str())
        .filter(|text| text.len() == 32 && text.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| format!("its argument {text:?} names no deviceUUID in hex"))?;
    let mut uuid = [0_u8; 16];
    for (byte, at) in uuid.iter_mut().zip((0..32).step_by(2)) {
        let pair = text.get(at..at + 2).unwrap_or_default();
        *byte = u8::from_str_radix(pair, 16).map_err(|e| format!("its argument {text}: {e}"))?;
    }
    Ok(uuid)
}

/// The `deviceUUID` of `physical`, one of `instance`'s devices.
fn device_uuid(instance: &rt::Instance, physical: &rt::PhysicalDevice) -> [u8; 16] {
    let (_, raw) = instance.raw();
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut asked = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    // SAFETY: the instance listed the device and is alive; rt's instance is at Vulkan 1.3, where
    // the structure is core.
    unsafe { raw.get_physical_device_properties2(physical.raw(), &mut asked) };
    id.device_uuid
}

/// The helper process's main, the program [`HELPER`]'s (the module's docs, "The helper's
/// side"): first sets its own core-file limit to none (`os::compile_helper::no_core_files`; a
/// failure to is logged, and the fill is served all the same), then arms its end with the
/// library's process where the OS needs the helper's part
/// (`os::compile_helper::end_with_parent`), makes rt's instance as the library's device does,
/// finds the device whose `deviceUUID` its argument names ([`helper_run`]), and serves one fill
/// over its stdin and stdout, rt's `serve_stage`, with the options the library's device was
/// opened with. Every outcome of the compile is in its reply. Its lines go to stderr: its warnings
/// and errors, or what `REIMS_VGPU_LOG` names where it is set (`crate::core::logging`).
///
/// An argument that names work of a crate above this one, asked with `os::ask_helper`, is `other`'s:
/// where it answers, its answer is the end, and no fill is served.
///
/// Run by reims-ctl with `super::device::LIST_DEVICES` in place of a `deviceUUID`, it writes what
/// each of the host's devices lacks (`super::device::device_lines`) and serves no fill.
///
/// A failure where it served no reply, as its line says, exits with the code of a helper that
/// served none (`os::compile_helper::SERVED_NONE`); the library's fill then ends failed
/// ([`fill_end`]).
pub fn helper_main(
    other: impl FnOnce(&OsStr, HelperProcess) -> Option<Result<(), String>>,
) -> ExitCode {
    let no_core_files = crate::os::compile_helper::no_core_files();
    let hook: crate::core::logging::Hook = Box::new(|level, target, message| {
        let line = crate::core::logging::stderr_line(level, target, message);
        crate::core::logging::write_stderr(&line);
    });
    let _ = crate::core::logging::set_hook(log::LevelFilter::Warn, hook);
    if let Err(e) = no_core_files {
        log::warn!(
            target: super::TARGET,
            "the stage helper's core-file limit stays as it was: {e}"
        );
    }
    let arg = std::env::args_os().nth(1);
    let served = if arg.as_deref() == Some(OsStr::new(super::device::LIST_DEVICES)) {
        list_devices()
    } else if let Some(done) = (arg.as_deref()).and_then(|arg| other(arg, HelperProcess::ours())) {
        done
    } else {
        serve_helper(arg.as_deref())
    };
    match served {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            log::error!(target: super::TARGET, "the stage helper served no fill: {why}");
            ExitCode::from(SERVED_NONE)
        }
    }
}

/// [`helper_main`]'s work for reims-ctl: `super::device::device_lines` on its stdout, and an empty
/// line, after which reims-ctl waits for nothing more.
fn list_devices() -> Result<(), String> {
    let lines = super::device::device_lines().map_err(|e| format!("rt's devices: {e}"))?;
    let mut out = std::io::stdout().lock();
    (writeln!(out, "{}\n", lines.join("\n")).and_then(|()| out.flush()))
        .map_err(|e| format!("its stdout: {e}"))
}

/// [`helper_main`]'s work, for the device its argument `arg` names.
///
/// Err: why it served no reply.
fn serve_helper(arg: Option<&OsStr>) -> Result<(), String> {
    crate::os::compile_helper::end_with_parent()
        .map_err(|e| format!("its watch of the library's process: {e}"))?;
    let uuid = uuid_of(arg)?;
    let instance = crate::os::rt_instance(&crate::os::rt_instance_extensions())
        .map_err(|e| format!("rt's instance: {e}"))?;
    let listed = (instance.physical_devices()).map_err(|e| format!("rt's devices: {e}"))?;
    let physical = (listed.iter())
        .find(|physical| device_uuid(&instance, physical) == uuid)
        .ok_or_else(|| format!("no device has the deviceUUID {}", hex(&uuid)))?;
    let (options, _) = super::device::shared_options(&instance, physical);
    let mut to_parent = std::io::stdout().lock();
    rt::serve_stage(&instance, options, std::io::stdin().lock(), &mut to_parent)
        .and_then(|()| to_parent.flush())
        .map_err(|e| format!("its pipes: {e}"))
}

/// A start of fills of stages past rt's bound: each runs the helper `run` names
/// ([`helper_start`]), whose talk is `talk`, rt's fill or a test's; its end is [`fill_end`]'s,
/// and a breach it names is recorded with `record`.
fn stage_start<K, S>(
    run: impl Fn() -> Result<HelperRun, String> + Send + Sync + 'static,
    talk: impl Fn(&K, Asked, ChildStdin, ChildStdout) -> Result<S, rt::StageFill>
    + Send
    + Sync
    + 'static,
    record: impl Fn(&K, rt::StageBreach) + Send + Sync + 'static,
) -> Start<K>
where
    K: Clone + fmt::Debug + Send + 'static,
    S: Send + 'static,
{
    helper_start(run, talk, filled, move |key: &K, end, said, asked| {
        let (fill, breach) = match fill_end(end, said.as_ref()) {
            // What a guess's helper met is recorded only where a call asked for the stage: the
            // guess ends with nothing kept, and a call's own fill then says it of the stage.
            (_, Some(_)) if asked != Asked::Now => (FillEnd::Failed, None),
            ended => ended,
        };
        if let Some(breach) = breach {
            record(key, breach);
        }
        if let Some(why) = driver_updated(said.as_ref()) {
            log::warn!(target: super::TARGET, "{why}");
        }
        if fill != FillEnd::Filled {
            let said = match said {
                Some(Err(refused)) => format!("; its fill: {refused}"),
                Some(Ok(_)) | None => String::new(),
            };
            // Ended for another's sake, not for its stage's.
            let level = match end {
                HelperEnd::GaveWay { .. } | HelperEnd::Cancelled => log::Level::Info,
                _ => log::Level::Warn,
            };
            log::log!(
                target: super::TARGET,
                level,
                "stage {key:?}: its helper's fill ended {fill:?}, the helper {end:?}{said}"
            );
        }
        fill
    })
}

/// What a fill whose talk answered `said` tells the host's user (docs/api.md, "The GPU's line"):
/// that the graphics driver seems updated, where the helper, a new process, found another driver
/// than the one this process has loaded. Every fill fails so until the VM's next start.
fn driver_updated<S>(said: Option<&Result<S, rt::StageFill>>) -> Option<&'static str> {
    matches!(said, Some(Err(rt::StageFill::NoDevice))).then_some(
        "the graphics driver on this computer seems to have been updated while the VM ran, so \
         heavy GPU work in it fails: shut the VM down and start it again",
    )
}

/// The end that the talk's answer `said` gives the fill as it comes, with the helper still running:
/// filled, where rt kept the compile (the module's docs).
fn filled<S>(said: &Result<S, rt::StageFill>) -> Option<FillEnd> {
    said.is_ok().then_some(FillEnd::Filled)
}

/// The end of a stage's fill whose helper ended as `end`, and whose talk answered `said` (none
/// where no talk ran), with the breach to record with rt, if any (the module's docs).
fn fill_end<S>(
    end: &HelperEnd,
    said: Option<&Result<S, rt::StageFill>>,
) -> (FillEnd, Option<rt::StageBreach>) {
    match (said, end) {
        (Some(Ok(_)), _) => (FillEnd::Filled, None),
        // rt kept nothing: a helper is asked again once the failed end is let go (`END_KEPT`).
        (Some(Err(rt::StageFill::Compile(result))), _) if of_the_host(*result) => {
            (FillEnd::Failed, None)
        }
        // rt kept the breach itself.
        (Some(Err(rt::StageFill::Compile(_))), _) => (FillEnd::Breached, None),
        (_, HelperEnd::OverMemory { .. }) => (FillEnd::Breached, Some(rt::StageBreach::Memory)),
        (_, HelperEnd::OverTime) => (FillEnd::Breached, Some(rt::StageBreach::Time)),
        (_, HelperEnd::Cancelled) => (FillEnd::Cancelled, None),
        // A fault ended the helper before its whole reply, with no kill of ours: a breach, which
        // rt keeps under the version of its helper code.
        (Some(Err(rt::StageFill::Ended)), _) if end.died() => {
            (FillEnd::Breached, Some(rt::StageBreach::Ended))
        }
        // A cap the host's room set is no breach: the stage fits on a host with room. Nor is an
        // end with no death: the helper's own failure, or an end another process asked for.
        (
            _,
            HelperEnd::OverRoom { .. }
            | HelperEnd::GaveWay { .. }
            | HelperEnd::Ended(_)
            | HelperEnd::NotStarted(_)
            | HelperEnd::Unwatched(_),
        ) => (FillEnd::Failed, None),
    }
}

/// Whether `result`, of a helper's failed compile, is the host's state and not the driver's answer
/// to the stage, so rt keeps no breach of it (`StageFill::Compile`'s docs).
fn of_the_host(result: ash::vk::Result) -> bool {
    use ash::vk::Result as R;
    matches!(
        result,
        R::ERROR_OUT_OF_HOST_MEMORY | R::ERROR_OUT_OF_DEVICE_MEMORY | R::ERROR_DEVICE_LOST
    )
}

/// A start of fills ([`Start`]) that runs each in a helper process: what `run` names, or no fill
/// where it fails, as it says. The helper's talk is `talk`, told what asks for the fill as it
/// starts. The fill ends as the talk returns where `answered` makes an end of its result, and
/// otherwise with what `on_end` makes of the helper's end, that result and what asks for the fill
/// then, which runs at each helper's end.
fn helper_start<K, T>(
    run: impl Fn() -> Result<HelperRun, String> + Send + Sync + 'static,
    talk: impl Fn(&K, Asked, ChildStdin, ChildStdout) -> T + Send + Sync + 'static,
    answered: impl Fn(&T) -> Option<FillEnd> + Send + Sync + 'static,
    on_end: impl Fn(&K, &HelperEnd, Option<T>, Asked) -> FillEnd + Send + Sync + 'static,
) -> Start<K>
where
    K: Clone + fmt::Debug + Send + 'static,
    T: Send + 'static,
{
    let talk = Arc::new(talk);
    let answered = Arc::new(answered);
    let on_end = Arc::new(on_end);
    Box::new(move |key: &K, site: Site, done: FillDone| -> Cancel {
        let mut run = match run() {
            Ok(run) => run,
            Err(why) => {
                log::warn!(
                    target: super::TARGET,
                    "stage {key:?}: no helper process compiles it for {site}: {why}"
                );
                done.end(FillEnd::Failed);
                return Box::new(|| {});
            }
        };
        log::info!(
            target: super::TARGET,
            "stage {key:?}: its helper's fill starts for {site}"
        );
        run.label = format!("stage {key:?}");
        run.ask = done.ask();
        let (ask, starts) = (done.ask(), done.ask());
        let (talk, answered) = (Arc::clone(&talk), Arc::clone(&answered));
        let on_end = Arc::clone(&on_end);
        let (talks, ends) = (key.clone(), key.clone());
        // The fill's end, which the talk's thread takes at the answer, or the helper's at its end.
        let done = Arc::new(Mutex::new(Some(done)));
        let at_answer = Arc::clone(&done);
        let started = Helper::start(
            run,
            move |to_helper, from_helper| talk(&talks, starts.now(), to_helper, from_helper),
            move |said| {
                if let Some(end) = answered(said)
                    && let Some(done) = { at_answer.lock().take() }
                {
                    done.end(end);
                }
            },
            move |end, seen, said| {
                if seen.reads > 0 {
                    footprints_line(&ends, end, seen);
                }
                let end = on_end(&ends, end, said, ask.now());
                if let Some(done) = { done.lock().take() } {
                    done.end(end);
                }
            },
        );
        match started {
            // Dropped at the fill's end, which leaves a helper that has answered to end by itself.
            Ok(helper) => Box::new(move || helper.cancel()),
            // `done` went with the thread's closure, and ended the fill failed.
            Err(error) => {
                log::warn!(
                    target: super::TARGET,
                    "stage {key:?}: the thread of the helper process that compiles it did not \
                     start: {error}"
                );
                Box::new(|| {})
            }
        }
    })
}

/// Writes the footprint of the helper of `key`'s fill that ended as `end`, as its reads `seen`
/// it, beside its memory cap (`os::compile_helper`'s docs, "The memory cap").
fn footprints_line<K: fmt::Debug>(key: &K, end: &HelperEnd, seen: Footprints) {
    let mib = |bytes: u64| bytes >> 20;
    let cap = seen.cap;
    log::info!(
        target: super::TARGET,
        "stage {key:?}: its helper ended {end:?}: its peak footprint {} MiB, its most growth \
         between two reads {} MiB, its cap {} MiB, past the cap by {} MiB, in {} reads",
        mib(seen.peak),
        mib(seen.most_growth),
        mib(cap),
        mib(seen.peak.saturating_sub(cap)),
        seen.reads
    );
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::io::{self, BufRead, Read, Write};
    use std::path::PathBuf;
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;
    use crate::os::compile_helper::{Limits, end_with_parent, no_core_files};

    /// A refusal of a stage is counted under its site's code, and one of no stage is not
    #[test]
    fn a_stage_s_refusal_is_counted_under_its_site_s_code() {
        let count = crate::answer::counted;
        assert_eq!(counted(UNFILLED_AT_DISPATCH, Some(1)), Some(1));
        assert_eq!(counted::<u32>(UNFILLED_AT_MAKE, None), None);
        assert_eq!(unfilled_at_dispatch(&rt::Error::Quiesced), None);
        assert_eq!(count(UNFILLED_AT_DISPATCH), 1);
        assert_eq!(count(UNFILLED_AT_MAKE), 0);
    }

    /// A dispatch whose stage's fill failed or breached is skipped, counted under its end's code;
    /// one after a fill that filled the store or was cancelled is not, and counts nothing.
    #[test]
    fn a_dispatch_is_skipped_after_a_failed_or_breached_fill_counted_by_its_end() {
        let count = crate::answer::counted;
        let sel = "dispatchThreads:threadsPerThreadgroup:";
        assert!(!skipped(sel, FillEnd::Filled));
        assert!(!skipped(sel, FillEnd::Cancelled));
        assert_eq!((count(SKIPPED_FAILED), count(SKIPPED_BREACHED)), (0, 0));
        assert!(skipped(sel, FillEnd::Failed));
        assert!(skipped(sel, FillEnd::Breached));
        assert!(skipped(sel, FillEnd::Breached));
        assert_eq!((count(SKIPPED_FAILED), count(SKIPPED_BREACHED)), (1, 2));
    }

    /// The variable that makes this test binary a stand-in helper, and names what it does.
    const STAND_IN: &str = "RVG_STAGE_STAND_IN";

    /// How long a test waits for a helper's end.
    const WAIT: Duration = Duration::from_secs(30);

    /// What a `share` stand-in's reply holds.
    const SERVED: &[u8] = b"the stage's compile";

    /// The variable that names the folder a `share` stand-in is told in.
    const TOLD: &str = "RVG_STAGE_TOLD";

    /// The file whose being tells a `share` stand-in to go on past `what`.
    fn told(what: &str) -> PathBuf {
        PathBuf::from(std::env::var_os(TOLD).unwrap()).join(what)
    }

    /// Where this process is a stand-in, does what [`STAND_IN`] names, and never returns; otherwise
    /// returns at once. A stand-in arms its end with its parent first, as the helper's main does.
    /// - `echo`: writes back what its stdin carries, then exits with 0.
    /// - `grow`: dirties 32 MiB more every 10 ms, up to 2 GiB, then sleeps for a minute.
    /// - `abort`: sets its core-file limit to none, as the helper's main does, and aborts, as a
    ///   driver that faults in its compile ends the helper.
    /// - `unserved`: exits with the code of a helper that served no reply (`SERVED_NONE`), as the
    ///   helper's main does where it finds no device of the request's.
    /// - `linger:PATH`: writes back what its stdin carries and a line's end, then exits with 0 once
    ///   there is a file at PATH, or after a minute.
    /// - `sleep`: sleeps for a minute, past every test's wait.
    fn stand_in() {
        let Some(mode) = std::env::var_os(STAND_IN) else {
            return;
        };
        end_with_parent().unwrap();
        if mode == "echo" {
            let mut request = Vec::new();
            io::stdin().read_to_end(&mut request).unwrap();
            let mut stdout = io::stdout();
            stdout.write_all(&request).unwrap();
            stdout.flush().unwrap();
        } else if let Some(path) = mode.to_str().and_then(|mode| mode.strip_prefix("linger:")) {
            let mut request = Vec::new();
            io::stdin().read_to_end(&mut request).unwrap();
            request.push(b'\n');
            let mut stdout = io::stdout();
            stdout.write_all(&request).unwrap();
            stdout.flush().unwrap();
            for _ in 0..6000 {
                if std::path::Path::new(path).exists() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        } else if mode == "abort" {
            let _ = no_core_files();
            #[allow(clippy::disallowed_methods)] // the stand-in's own death
            std::process::abort();
        } else if mode == "unserved" {
            std::process::exit(i32::from(SERVED_NONE));
        } else if mode == "share" {
            // Holds 144 MiB once the test says so, and ends its reply once it says that.
            let until = |what: &str| {
                while !told(what).exists() {
                    std::thread::sleep(Duration::from_millis(5));
                }
            };
            until("hold");
            let mut held = vec![0_u8; 144 << 20];
            for page in held.chunks_mut(4096) {
                page[0] = 1;
            }
            until("end");
            io::stdout().write_all(SERVED).unwrap();
            drop(held);
        } else if mode == "grow" {
            let mut held = Vec::new();
            for _ in 0..64 {
                let mut chunk = vec![0_u8; 32 << 20];
                for page in chunk.chunks_mut(4096) {
                    page[0] = 1;
                }
                held.push(chunk);
                std::thread::sleep(Duration::from_millis(10));
            }
            std::thread::sleep(Duration::from_secs(60));
            drop(held);
        } else {
            std::thread::sleep(Duration::from_secs(60));
        }
        std::process::exit(0);
    }

    /// A run of this test binary as a stand-in of `test` in `mode`, with a lock file of the test's
    /// own.
    fn run_of(test: &str, mode: &str) -> HelperRun {
        HelperRun {
            program: std::env::current_exe().unwrap(),
            args: [
                "--exact",
                format!("rt_platform::stage::tests::{test}").as_str(),
                "--nocapture",
                "--test-threads=1",
            ]
            .map(OsString::from)
            .to_vec(),
            envs: vec![(OsString::from(STAND_IN), OsString::from(mode))],
            limits: Limits {
                memory: 1 << 30,
                time: Duration::from_secs(60),
            },
            seats: seats_of(test),
            label: format!("test {test}"),
            ask: Ask::of_a_call(),
        }
    }

    /// The seats of this test process's `test`: one, so its helpers run one at a time, beside no
    /// room said.
    fn seats_of(test: &str) -> Seats {
        let pid = std::process::id();
        Seats {
            guard: std::env::temp_dir().join(format!("rvg-stage-{pid}-{test}.lock")),
            count: 1,
            room: Arc::new(|| None),
        }
    }

    /// A run of `test`'s `grow` stand-in at the ceiling `ceiling`, on its seats beside the room
    /// `room`.
    fn grow_run(test: &str, ceiling: u64, room: u64) -> HelperRun {
        let mut run = run_of(test, "grow");
        run.limits.memory = ceiling;
        run.seats.room = Arc::new(move || Some(room));
        run
    }

    /// A talk that says nothing, reads the helper's stdout to its end, and answers that the helper
    /// ended before its reply.
    fn no_reply(
        _: &u32,
        _: Asked,
        stdin: ChildStdin,
        mut stdout: ChildStdout,
    ) -> Result<(), rt::StageFill> {
        drop(stdin);
        io::copy(&mut stdout, &mut io::sink()).unwrap_or(0);
        Err(rt::StageFill::Ended)
    }

    /// An exit status of a process a fault ended: `SIGSEGV`'s on Linux and macOS, an access
    /// violation's on Windows.
    fn faulted() -> std::process::ExitStatus {
        #[cfg(unix)]
        use std::os::unix::process::ExitStatusExt;
        #[cfg(windows)]
        use std::os::windows::process::ExitStatusExt;
        #[cfg(unix)]
        let raw = libc::SIGSEGV;
        #[cfg(windows)]
        let raw = windows_sys::Win32::Foundation::STATUS_ACCESS_VIOLATION.cast_unsigned();
        std::process::ExitStatus::from_raw(raw)
    }

    /// An exit status of `code`.
    fn exit_status(code: i32) -> std::process::ExitStatus {
        #[cfg(unix)]
        use std::os::unix::process::ExitStatusExt;
        #[cfg(windows)]
        use std::os::windows::process::ExitStatusExt;
        #[cfg(unix)]
        let raw = code << 8;
        #[cfg(windows)]
        let raw = code.cast_unsigned();
        std::process::ExitStatus::from_raw(raw)
    }

    /// A talk that writes the stage's key, then reads what the helper writes to its end.
    fn echo(key: &u32, _: Asked, mut stdin: ChildStdin, mut stdout: ChildStdout) -> Vec<u8> {
        stdin.write_all(format!("stage {key}").as_bytes()).unwrap();
        drop(stdin);
        let mut said = Vec::new();
        stdout.read_to_end(&mut said).unwrap();
        said
    }

    /// Where no helper can run, the fill ends failed at once, with no talk and no end to map.
    #[test]
    fn a_stage_with_no_helper_fails_its_fill() {
        let (ends, ended) = mpsc::channel();
        let fills = timed_fills(helper_start(
            || Err("no helper here".to_owned()),
            |_: &u32, _, _, _| panic!("a talk with no helper"),
            |_| None,
            move |_, end: &HelperEnd, _: Option<()>, _| {
                ends.send(end.clone()).unwrap();
                FillEnd::Breached
            },
        ));
        let fill = fills.fill(1, Site::Dispatch);
        assert_eq!(fill.end(), Some(FillEnd::Failed));
        assert_eq!(fills.fill(1, Site::Dispatch).end(), Some(FillEnd::Failed));
        assert!(ended.try_recv().is_err());
    }

    /// A helper whose program cannot start has no talk, and its end maps to the fill's end.
    #[test]
    fn a_helper_that_does_not_start_ends_its_fill_as_on_end_says() {
        let test = "a_helper_that_does_not_start_ends_its_fill_as_on_end_says";
        let (ends, ended) = mpsc::channel();
        let fills = timed_fills(helper_start(
            move || {
                let mut run = run_of(test, "echo");
                run.program = PathBuf::from("/nonexistent/rvg-stage-helper");
                Ok(run)
            },
            |_: &u32, _, _, _| panic!("a talk with no process"),
            |_| None,
            move |key, end, said: Option<()>, _| {
                ends.send((*key, end.clone(), said)).unwrap();
                FillEnd::Failed
            },
        ));
        let fill = fills.fill(4, Site::Dispatch);
        assert_eq!(fill.wait(), FillEnd::Failed);
        let (key, end, said) = ended.recv_timeout(WAIT).unwrap();
        assert_eq!(key, 4);
        assert!(matches!(end, HelperEnd::NotStarted(_)), "{end:?}");
        assert_eq!(said, None);
        seats_of(test).remove_files();
    }

    /// The fill's talk runs with the helper's pipes and the stage's key, and what `on_end` makes
    /// of the helper's end and the talk's result is the fill's end, kept for its key.
    #[test]
    fn a_fill_talks_to_its_helper_and_ends_as_on_end_says() {
        let test = "a_fill_talks_to_its_helper_and_ends_as_on_end_says";
        stand_in();
        let (ends, ended) = mpsc::channel();
        let fills = timed_fills(helper_start(
            move || Ok(run_of(test, "echo")),
            echo,
            |_| None,
            move |key, end, said, _| {
                ends.send((*key, end.clone(), said)).unwrap();
                FillEnd::Filled
            },
        ));
        let fill = fills.fill(9, Site::Dispatch);
        assert_eq!(fill.wait(), FillEnd::Filled);
        let (key, end, said) = ended.recv_timeout(WAIT).unwrap();
        assert_eq!(key, 9);
        assert!(
            matches!(&end, HelperEnd::Ended(status) if status.success()),
            "{end:?}"
        );
        // The harness's own lines come first.
        assert!(said.unwrap().ends_with(b"stage 9"));
        assert_eq!(fills.fill(9, Site::Dispatch).end(), Some(FillEnd::Filled));
        seats_of(test).remove_files();
    }

    /// The talk's answer decides first: data kept fills the stage, and a failed compile is a breach
    /// rt kept, but for one the host's state failed, which rt keeps nothing of ([`of_the_host`])
    /// and which fails the fill. Otherwise a kill at the ceiling or the time cap is a breach to
    /// record, a cancel is a cancel, a death before the whole reply is a breach to record
    /// ([`a_fill_whose_helper_died_before_its_reply_breaches_it`]), and every other end, a kill at
    /// a cap the room set among them, fails the fill with nothing recorded.
    #[test]
    fn a_fill_ends_by_its_talk_first_then_by_its_helper() {
        use rt::{StageBreach, StageFill};
        type Said = Result<(), StageFill>;
        let ok: Said = Ok(());
        let compile: Said = Err(StageFill::Compile(ash::vk::Result::ERROR_UNKNOWN));
        let (version, ended): (Said, Said) = (Err(StageFill::Version), Err(StageFill::Ended));
        let over_memory = HelperEnd::OverMemory { bytes: 9 << 30 };
        let exited = || HelperEnd::Ended(exit_status(0));
        let not_started = HelperEnd::NotStarted("no lock".to_owned());
        assert_eq!(fill_end(&exited(), Some(&ok)), (FillEnd::Filled, None));
        assert_eq!(fill_end(&over_memory, Some(&ok)), (FillEnd::Filled, None));
        assert_eq!(
            fill_end(&exited(), Some(&compile)),
            (FillEnd::Breached, None)
        );
        assert_eq!(
            fill_end(&HelperEnd::OverTime, Some(&compile)),
            (FillEnd::Breached, None)
        );
        let memory = (FillEnd::Breached, Some(StageBreach::Memory));
        assert_eq!(fill_end(&over_memory, Some(&ended)), memory);
        assert_eq!(fill_end::<()>(&over_memory, None), memory);
        let time = (FillEnd::Breached, Some(StageBreach::Time));
        assert_eq!(fill_end(&HelperEnd::OverTime, Some(&ended)), time);
        let cancelled = (FillEnd::Cancelled, None);
        assert_eq!(fill_end(&HelperEnd::Cancelled, Some(&ended)), cancelled);
        let failed = (FillEnd::Failed, None);
        for host in [
            ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            ash::vk::Result::ERROR_DEVICE_LOST,
        ] {
            let said: Said = Err(StageFill::Compile(host));
            assert_eq!(fill_end(&exited(), Some(&said)), failed);
        }
        assert_eq!(fill_end(&exited(), Some(&version)), failed);
        assert_eq!(fill_end(&exited(), Some(&ended)), failed);
        assert_eq!(fill_end::<()>(&not_started, None), failed);
        let unwatched = HelperEnd::Unwatched("its status".to_owned());
        assert_eq!(fill_end(&unwatched, Some(&ended)), failed);
        let over_room = HelperEnd::OverRoom {
            bytes: 5 << 30,
            cap: 4 << 30,
        };
        assert_eq!(fill_end(&over_room, Some(&ended)), failed);
        assert_eq!(fill_end::<()>(&over_room, None), failed);
        assert_eq!(fill_end(&over_room, Some(&ok)), (FillEnd::Filled, None));
    }

    /// The host's user is told of an updated driver where the helper found no device of the
    /// request's, in the words reims-ctl looks for in QEMU's log, and at no other end.
    #[test]
    fn a_helper_on_another_driver_tells_of_the_update() {
        use rt::StageFill;
        let said = driver_updated(Some(&Err::<(), _>(StageFill::NoDevice)));
        assert!(
            said.unwrap()
                .starts_with("the graphics driver on this computer seems ")
        );
        for other in [StageFill::Ended, StageFill::Version, StageFill::Enables] {
            assert_eq!(driver_updated(Some(&Err::<(), _>(other))), None);
        }
        assert_eq!(driver_updated(Some(&Ok(()))), None);
        assert_eq!(driver_updated::<()>(None), None);
    }

    /// A helper that died of a fault or a panic (exit code 101) before its whole reply, which
    /// rt's talk answers `StageFill::Ended`, breaches its stage: `StageBreach::Ended` is recorded.
    /// One that exited with the code of a helper that served no reply, or with 0, fails the fill
    /// with nothing recorded, as does a death whose talk named another reason, or where no talk
    /// ran; a reply that came whole decides first, as for every end.
    #[test]
    fn a_fill_whose_helper_died_before_its_reply_breaches_it() {
        use rt::{StageBreach, StageFill};
        type Said = Result<(), StageFill>;
        let ended: Said = Err(StageFill::Ended);
        let died = || HelperEnd::Ended(faulted());
        let panicked = HelperEnd::Ended(exit_status(101));
        let breach = (FillEnd::Breached, Some(StageBreach::Ended));
        assert_eq!(fill_end(&died(), Some(&ended)), breach);
        assert_eq!(fill_end(&panicked, Some(&ended)), breach);
        let failed = (FillEnd::Failed, None);
        let served_none = HelperEnd::Ended(exit_status(i32::from(SERVED_NONE)));
        assert_eq!(fill_end(&served_none, Some(&ended)), failed);
        assert_eq!(
            fill_end(&HelperEnd::Ended(exit_status(0)), Some(&ended)),
            failed
        );
        for reason in [
            StageFill::Version,
            StageFill::NoDevice,
            StageFill::Enables,
            StageFill::Unkept,
        ] {
            assert_eq!(fill_end(&died(), Some(&Err::<(), _>(reason))), failed);
        }
        assert_eq!(fill_end::<()>(&died(), None), failed);
        assert_eq!(fill_end(&died(), Some(&Ok(()))), (FillEnd::Filled, None));
        let compile: Said = Err(StageFill::Compile(ash::vk::Result::ERROR_UNKNOWN));
        assert_eq!(fill_end(&died(), Some(&compile)), (FillEnd::Breached, None));
    }

    /// A helper killed at a cap the host's room set below the ceiling, here a room of nothing,
    /// fails its fill with no breach recorded, as the stage fits on a host with room, and the end
    /// is kept: a refusal right after it asks no helper.
    #[test]
    fn a_helper_past_a_cap_the_room_set_fails_its_fill_with_nothing_recorded() {
        let test = "a_helper_past_a_cap_the_room_set_fails_its_fill_with_nothing_recorded";
        stand_in();
        let (records, recorded) = mpsc::channel();
        let (talks, talked) = mpsc::channel();
        // The stand-in passes a cap of nothing at its first read.
        let fills = timed_fills(stage_start(
            move || Ok(grow_run(test, 1 << 30, 0)),
            move |key: &u32, asked, stdin, stdout| {
                talks.send(*key).unwrap();
                no_reply(key, asked, stdin, stdout)
            },
            move |key, breach| records.send((*key, breach)).unwrap(),
        ));
        assert_eq!(fills.fill(6, Site::Dispatch).wait(), FillEnd::Failed);
        assert_eq!(talked.recv_timeout(WAIT).unwrap(), 6);
        assert_eq!(fills.fill(6, Site::Dispatch).end(), Some(FillEnd::Failed));
        assert!(talked.try_recv().is_err());
        assert!(recorded.try_recv().is_err());
        seats_of(test).remove_files();
    }

    /// A helper killed at its memory cap at the ceiling, which the room at its seat did not lower,
    /// breaches its stage: the memory breach is recorded, and the fill ends breached.
    #[test]
    fn a_helper_past_the_ceiling_records_a_memory_breach() {
        let test = "a_helper_past_the_ceiling_records_a_memory_breach";
        stand_in();
        let (records, recorded) = mpsc::channel();
        let fills = timed_fills(stage_start(
            move || Ok(grow_run(test, 256 << 20, 1 << 40)),
            no_reply,
            move |key, breach| records.send((*key, breach)).unwrap(),
        ));
        assert_eq!(fills.fill(7, Site::Dispatch).wait(), FillEnd::Breached);
        assert_eq!(
            recorded.recv_timeout(WAIT).unwrap(),
            (7, rt::StageBreach::Memory)
        );
        seats_of(test).remove_files();
    }

    /// What a guess's helper met is recorded only where a call joined the guess: with none, the
    /// fill ends with nothing kept, and the call's own then breaches the stage.
    #[test]
    fn a_guess_s_breach_is_recorded_only_for_a_call() {
        let test = "a_guess_s_breach_is_recorded_only_for_a_call";
        stand_in();
        let (records, recorded) = mpsc::channel();
        let (starts, started) = mpsc::channel();
        let fills = timed_fills(stage_start(
            move || {
                starts.send(()).unwrap();
                Ok(grow_run(test, 768 << 20, 1 << 40))
            },
            no_reply,
            move |key, breach| records.send((*key, breach)).unwrap(),
        ));
        assert!(fills.guess(7, Box::new(|| false)));
        // Its end is not kept, so a guess starts again only once the first has ended.
        let clock = OsClock::new();
        let start = clock.now_mono();
        while !fills.guess(7, Box::new(|| false)) {
            let waited = clock.now_mono().saturating_duration_since(start);
            assert!(waited < WAIT, "the guess ended");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(recorded.try_recv().is_err());
        assert_eq!(fills.fill(7, Site::Make).wait(), FillEnd::Breached);
        let memory = (7, rt::StageBreach::Memory);
        assert_eq!(recorded.recv_timeout(WAIT).unwrap(), memory);
        assert_eq!(started.try_iter().count(), 2);
        seats_of(test).remove_files();
    }

    /// Three guesses calls joined, whose helpers come to hold more together than one helper may:
    /// the one started last is killed, and its fill starts again for its call, on a seat, beside
    /// the two others, which the room then holds and which end no more. Every call's stage is
    /// filled, and no breach is recorded.
    #[test]
    fn joined_guesses_hold_no_more_than_one_helper_until_they_are_admitted() {
        let test = "joined_guesses_hold_no_more_than_one_helper_until_they_are_admitted";
        stand_in();
        let pid = std::process::id();
        let folder = std::env::temp_dir().join(format!("rvg-stage-{pid}-told"));
        std::fs::create_dir_all(&folder).unwrap();
        let (records, recorded) = mpsc::channel();
        let (talks, talked) = mpsc::channel();
        let tells = folder.clone();
        let fills = timed_fills(stage_start(
            move || {
                let mut run = run_of(test, "share");
                // Two of the stand-ins fit in it, and three do not.
                run.limits.memory = 384 << 20;
                run.seats.count = 12;
                run.seats.room = Arc::new(|| Some(1 << 40));
                run.envs.push((OsString::from(TOLD), tells.clone().into()));
                Ok(run)
            },
            move |key: &u32, asked, stdin, mut stdout| {
                talks.send((*key, asked)).unwrap();
                drop(stdin);
                let mut said = Vec::new();
                let _ = stdout.read_to_end(&mut said);
                let served = said.windows(SERVED.len()).any(|at| at == SERVED);
                served.then_some(()).ok_or(rt::StageFill::Ended)
            },
            move |key, breach| records.send((*key, breach)).unwrap(),
        ));
        for key in [1, 2, 3] {
            assert!(fills.guess(key, Box::new(|| false)));
            assert_eq!(talked.recv_timeout(WAIT).unwrap(), (key, Asked::Guessed));
        }
        let joined = [1, 2, 3].map(|key| fills.fill(key, Site::Make));
        std::fs::write(folder.join("hold"), []).unwrap();
        assert_eq!(talked.recv_timeout(WAIT).unwrap(), (3, Asked::Now));
        // All three grow past what one may hold again meanwhile.
        assert!(talked.recv_timeout(Duration::from_secs(2)).is_err());
        assert!(joined.iter().all(|fill| fill.end().is_none()));
        std::fs::write(folder.join("end"), []).unwrap();
        assert_eq!(
            joined.map(|fill| fill.wait()),
            [FillEnd::Guessed, FillEnd::Guessed, FillEnd::Filled]
        );
        assert!(talked.try_recv().is_err());
        assert!(recorded.try_recv().is_err());
        std::fs::remove_dir_all(&folder).unwrap();
        let mut seats = seats_of(test);
        seats.count = 12;
        seats.remove_files();
    }

    /// A helper that aborts before its reply, as one whose driver faults in its compile does,
    /// breaches its stage: the fill ends breached, `StageBreach::Ended` is recorded, and the end is
    /// kept: no helper is asked again.
    #[test]
    fn a_helper_that_aborts_before_its_reply_records_an_ended_breach() {
        let test = "a_helper_that_aborts_before_its_reply_records_an_ended_breach";
        stand_in();
        let (records, recorded) = mpsc::channel();
        let (talks, talked) = mpsc::channel();
        let fills = timed_fills(stage_start(
            move || Ok(run_of(test, "abort")),
            move |key: &u32, asked, stdin, stdout| {
                talks.send(*key).unwrap();
                no_reply(key, asked, stdin, stdout)
            },
            move |key, breach| records.send((*key, breach)).unwrap(),
        ));
        assert_eq!(fills.fill(8, Site::Dispatch).wait(), FillEnd::Breached);
        assert_eq!(
            recorded.recv_timeout(WAIT).unwrap(),
            (8, rt::StageBreach::Ended)
        );
        assert_eq!(talked.recv_timeout(WAIT).unwrap(), 8);
        assert_eq!(fills.fill(8, Site::Dispatch).end(), Some(FillEnd::Breached));
        assert!(talked.try_recv().is_err());
        assert!(recorded.try_recv().is_err());
        seats_of(test).remove_files();
    }

    /// A helper that ends of its own accord before its reply, with the code of a helper that
    /// served none, fails its fill with nothing recorded, and the end is kept: a refusal right
    /// after it asks no helper.
    #[test]
    fn a_helper_that_served_no_reply_fails_its_fill_with_nothing_recorded() {
        let test = "a_helper_that_served_no_reply_fails_its_fill_with_nothing_recorded";
        stand_in();
        let (records, recorded) = mpsc::channel();
        let fills = timed_fills(stage_start(
            move || Ok(run_of(test, "unserved")),
            no_reply,
            move |key, breach| records.send((*key, breach)).unwrap(),
        ));
        assert_eq!(fills.fill(10, Site::Dispatch).wait(), FillEnd::Failed);
        assert_eq!(fills.fill(10, Site::Dispatch).end(), Some(FillEnd::Failed));
        assert!(recorded.try_recv().is_err());
        seats_of(test).remove_files();
    }

    /// A helper of another build's wire, which rt's fill answers `StageFill::Version`, fails the
    /// stage's fill with no breach recorded, and the end is kept: a refusal right after it asks no
    /// helper.
    #[test]
    fn a_helper_of_another_wire_version_fails_its_fill_with_nothing_recorded() {
        let test = "a_helper_of_another_wire_version_fails_its_fill_with_nothing_recorded";
        stand_in();
        let (records, recorded) = mpsc::channel();
        let (talks, talked) = mpsc::channel();
        let fills = timed_fills(stage_start(
            move || Ok(run_of(test, "echo")),
            move |key: &u32, asked, stdin, stdout| {
                talks.send(echo(key, asked, stdin, stdout)).unwrap();
                Err::<(), _>(rt::StageFill::Version)
            },
            move |key, breach| records.send((*key, breach)).unwrap(),
        ));
        assert_eq!(fills.fill(5, Site::Dispatch).wait(), FillEnd::Failed);
        assert!(talked.recv_timeout(WAIT).unwrap().ends_with(b"stage 5"));
        assert_eq!(fills.fill(5, Site::Dispatch).end(), Some(FillEnd::Failed));
        assert!(talked.try_recv().is_err());
        assert!(recorded.try_recv().is_err());
        seats_of(test).remove_files();
    }

    /// A helper killed at its time cap breaches its stage: the breach is recorded, and the fill
    /// ends breached.
    #[test]
    fn a_helper_past_its_time_cap_records_a_time_breach() {
        let test = "a_helper_past_its_time_cap_records_a_time_breach";
        stand_in();
        let (records, recorded) = mpsc::channel();
        let fills = timed_fills(stage_start(
            move || {
                let mut run = run_of(test, "sleep");
                run.limits.time = Duration::from_millis(300);
                Ok(run)
            },
            no_reply,
            move |key, breach| records.send((*key, breach)).unwrap(),
        ));
        assert_eq!(fills.fill(3, Site::Dispatch).wait(), FillEnd::Breached);
        assert_eq!(
            recorded.recv_timeout(WAIT).unwrap(),
            (3, rt::StageBreach::Time)
        );
        seats_of(test).remove_files();
    }

    /// A refusal other than a stage's names no stage.
    #[test]
    fn only_a_stage_s_refusal_names_a_stage() {
        assert!(stage_of(&rt::Error::Quiesced).is_none());
    }

    /// Where no helper lies beside the process's executable, as beside a test binary, there is
    /// none to run, and it says where it looked.
    #[test]
    fn a_process_with_no_helper_beside_it_runs_none() {
        let why = helper_run([7; 16]).unwrap_err();
        assert!(why.contains(HELPER), "{why}");
    }

    /// The helper's argument names its device's `deviceUUID` in hex, and an argument that names
    /// none is refused, said so.
    #[test]
    fn a_device_uuid_goes_to_the_helper_in_hex_and_back() {
        let uuid: [u8; 16] = std::array::from_fn(|i| (i as u8).wrapping_mul(37) ^ 0xa5);
        let named = hex(&uuid);
        assert_eq!(named.len(), 32);
        assert_eq!(uuid_of(Some(OsStr::new(&named))), Ok(uuid));
        assert_eq!(uuid_of(Some(OsStr::new(&named.to_uppercase()))), Ok(uuid));
        let short = &named[..30];
        let signed = format!("+{}", &named[1..]);
        let not_hex = format!("zz{}", &named[2..]);
        for bad in ["", short, signed.as_str(), not_hex.as_str()] {
            let refused = uuid_of(Some(OsStr::new(bad))).unwrap_err();
            assert!(refused.contains("names no deviceUUID"), "{bad}: {refused}");
        }
        assert!(uuid_of(None).unwrap_err().contains("no argument"));
    }

    /// A cancel of the fills ends the fill at once and kills its helper, whose end then reaches
    /// `on_end` without changing the fill's.
    #[test]
    fn a_cancelled_fill_kills_its_helper() {
        let test = "a_cancelled_fill_kills_its_helper";
        stand_in();
        let (ends, ended) = mpsc::channel();
        let fills = timed_fills(helper_start(
            move || Ok(run_of(test, "sleep")),
            |_: &u32, _, stdin, mut stdout| {
                drop(stdin);
                io::copy(&mut stdout, &mut io::sink()).unwrap_or(0)
            },
            |_| None,
            move |_, end, _, _| {
                ends.send(end.clone()).unwrap();
                FillEnd::Breached
            },
        ));
        let fill = fills.fill(2, Site::Dispatch);
        assert_eq!(fill.end(), None);
        fills.close();
        assert_eq!(fill.end(), Some(FillEnd::Cancelled));
        assert_eq!(ended.recv_timeout(WAIT).unwrap(), HelperEnd::Cancelled);
        assert_eq!(fill.end(), Some(FillEnd::Cancelled));
        seats_of(test).remove_files();
    }

    /// A fill whose answer rt kept ends as the answer comes, while its helper still runs, as one
    /// whose driver takes seconds to close does. That helper is left to end by itself and keeps its
    /// seat until it has, so the next helper, on a host with room for one, starts after its end.
    #[test]
    fn a_kept_answer_fills_the_stage_while_its_helper_still_ends() {
        let test = "a_kept_answer_fills_the_stage_while_its_helper_still_ends";
        stand_in();
        let go_on = seats_of(test).guard.with_extension("go-on");
        let mode = format!("linger:{}", go_on.display());
        let (ends, ended) = mpsc::channel();
        // The answer is the line of the stage's key, after the harness's own lines.
        let answer = |key: &u32, _, mut stdin: ChildStdin, stdout: ChildStdout| {
            let request = format!("stage {key}");
            stdin.write_all(request.as_bytes()).unwrap();
            drop(stdin);
            (io::BufReader::new(stdout).lines())
                .find(|line| line.as_ref().is_ok_and(|line| line.ends_with(&request)))
                .map(|_| ())
                .ok_or(rt::StageFill::Ended)
        };
        let fills = timed_fills(helper_start(
            move || Ok(run_of(test, &mode)),
            answer,
            filled,
            move |key, end, said, _| {
                ends.send((*key, end.clone(), said.unwrap())).unwrap();
                FillEnd::Failed
            },
        ));
        let (first, second) = (fills.fill(1, Site::Make), fills.fill(2, Site::Make));
        assert_eq!(first.wait(), FillEnd::Filled);
        // The fill's cancel went with its end, and the helper runs on in its seat.
        std::thread::sleep(Duration::from_millis(500));
        assert!(ended.try_recv().is_err(), "the first helper has ended");
        assert_eq!(
            second.end(),
            None,
            "the second helper took the first's seat"
        );
        let seat = std::fs::File::open(seats_of(test).guard.with_extension("0.lock")).unwrap();
        assert!(seat.try_lock().is_err(), "the first helper's seat is free");
        std::fs::write(&go_on, b"").unwrap();
        for key in [1, 2] {
            let (ended, end, said) = ended.recv_timeout(WAIT).unwrap();
            assert_eq!((ended, said), (key, Ok(())));
            assert!(matches!(&end, HelperEnd::Ended(status) if status.success()));
        }
        assert_eq!(second.wait(), FillEnd::Filled);
        assert_eq!(first.end(), Some(FillEnd::Filled));
        assert_eq!(fills.fill(1, Site::Make).end(), Some(FillEnd::Filled));
        std::fs::remove_file(&go_on).unwrap();
        seats_of(test).remove_files();
    }
}
