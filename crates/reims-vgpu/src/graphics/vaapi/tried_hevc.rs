//! The VA-API arm's HEVC encoder on Windows: the GPU's own, through Mesa's VA-API driver on
//! Direct3D 12, `vaon12`, on the PCs whose driver has one there.
//!
//! - **What a guest asks of an HEVC encoder** is a constant QP for each picture and a picture coded
//!   again in place of the last (docs/video/devices.md, "A frame coded in place"). The VA crate's
//!   encoder does each itself, holding the references the driver codes from, so it needs of the
//!   driver what every encode does.
//! - **Main alone is offered**, whatever the driver lists: macOS then takes the encoder after its
//!   own software, for the sessions alone that ask for hardware, and codes 10 bits in software
//!   (docs/video/devices.md, "HEVC on Windows").
//! - **Which PCs have it** is found by trying, by what the driver answers alone and never by whose
//!   it is. A driver that lists no HEVC Main encoder at a constant QP is asked nothing more.
//!   Elsewhere the encoder codes a few pictures of ours, which the driver decodes back
//!   (`reims_vgpu_video::vaapi::hevc_trial`), once, as the guest's displays sleep, and is offered
//!   from the next start on where they were right (`super::try_once`, with when it is never tried).
//! - **The trial is a process of its own**, the library's helper program with one argument
//!   ([`work_of`]), as no driver is known to do all it asks until it has: one that crashes in it, or
//!   is not done after [`TRIAL_MOST`], ends or is ended without the VM.
//! - **One line of the log** says at each start what the guest gets, and why; and one after a try
//!   how it went.
//! - **A frame** is read as host bytes and copied into the encoder's input by the CPU, as rt
//!   imports no shared Direct3D 12 texture to write it through (`super::rt_windows`).

use std::ffi::{OsStr, OsString};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use reims_vgpu_graphics::wire::RgfxVideoCodecCaps;
use reims_vgpu_video::core::runtime::{Runtime, StdRuntime};
use reims_vgpu_video::vaapi::{
    Capabilities, Display, EncoderSupport, HEVC_TRIAL, adapter_driver, hevc_to_try, hevc_trial,
};
use reims_vgpu_vulkan::os::{HelperProcess, ask_helper};

use super::encode;
use super::try_once::{Answered, Kept, Losses, Rest, Start, State};

/// What the helper's argument starts with, before the adapter's LUID in hex.
const WORK: &str = "try-hevc-encode-";

/// What a trial that passed answers, before what it says of itself.
const PASSED: &str = "passed ";

/// The longest a trial may run. Each picture's own deadline ends a stalled encode long before.
const TRIAL_MOST: Duration = Duration::from_secs(60);

/// What is tried, as the log and the kept files name it.
const WHAT: &str = "HEVC encode through VA-API";
const FILE: &str = "hevc-encode";

/// The driver's HEVC encoder on one DXGI adapter (module doc).
pub(super) struct TriedHevc {
    /// The encoder, where it has passed before.
    found: Option<(EncoderSupport, RgfxVideoCodecCaps)>,
    /// Its trial, where none was run yet for this driver, Mesa's version and trial.
    rest: Option<Arc<Rest>>,
}

impl TriedHevc {
    /// The encoder of `display`, on the adapter of `luid`, as its trial found it before this start;
    /// `work` counts the guest's command buffers.
    pub(super) fn open(
        display: &Display,
        luid: [u8; 8],
        capabilities: &Capabilities,
        runtime: &Arc<dyn Runtime>,
        work: Box<dyn Fn() -> u64 + Send + Sync>,
    ) -> Self {
        let none = |why: &str| {
            log::info!("hardware video: {WHAT}: not offered: {why}");
            Self {
                found: None,
                rest: None,
            }
        };
        let Some(support) = hevc_to_try(display) else {
            return none("the driver lists no Main encoder at a constant QP");
        };
        let listed = encode::encode_caps_of(std::slice::from_ref(&support), capabilities);
        let Some(entry) = listed.first().copied() else {
            return none("the driver lists no largest picture");
        };
        let Some(dir) = checks_directory() else {
            return none("it is not tried, as the host names no cache directory");
        };
        // The marker of a try is the driver's: one whose version is not read is not tried.
        let driver = match adapter_driver(luid) {
            Ok(driver) => driver,
            Err(why) => return none(&format!("it is not tried: its driver's version: {why}")),
        };
        let kept = Kept::new(&dir, FILE, &driver, &trial_of(display));
        match kept.state() {
            State::Passed(said) => {
                log::info!(
                    "hardware video: {WHAT}: Main offered, {}x{} to {}x{}: its trial passed \
                     before: {said}",
                    entry.min_size[0],
                    entry.min_size[1],
                    entry.max_size[0],
                    entry.max_size[1],
                );
                Self {
                    found: Some((support, entry)),
                    rest: None,
                }
            }
            State::Failed(why) => none(&format!("its trial failed before: {why}")),
            State::Unfinished => {
                none("a try of it never finished on this driver, and there is none again")
            }
            State::New => {
                let rest = Rest::new(
                    runtime,
                    WHAT,
                    &dir,
                    kept,
                    losses(),
                    work,
                    verdict,
                    start(luid),
                );
                let rest = match rest {
                    Ok(rest) => rest,
                    Err(e) => return none(&format!("it is not tried: {}: {e}", dir.display())),
                };
                if let Some(why) = rest.why_not() {
                    return none(&format!("it is not tried in this run: {why}"));
                }
                Self {
                    rest: Some(rest),
                    ..none("it is tried once, after the guest's displays have slept 3 minutes")
                }
            }
        }
    }

    /// The encoder and its entry, where it is offered.
    pub(super) fn found(&self) -> Option<&(EncoderSupport, RgfxVideoCodecCaps)> {
        self.found.as_ref()
    }

    /// Every display of the guest sleeps, or one woke.
    pub(super) fn asleep(&self, asleep: bool) {
        if let Some(rest) = &self.rest {
            rest.asleep(asleep);
        }
    }
}

/// Where the host's checks of its driver are kept.
pub(in crate::graphics) fn checks_directory() -> Option<PathBuf> {
    Some(reims_vgpu_vulkan::os::cache_directory()?.join("device-checks"))
}

/// Whether the VM's GPU device was lost in the PC's last run, or in this one, for every trial of
/// the process: what the last run left is taken at the first ask, as the first video opens
/// (`graphics::d3d_removed::set`), and a loss is told to it (`d3d_removed`).
pub(crate) fn losses() -> &'static Arc<Losses> {
    static LOSSES: OnceLock<Arc<Losses>> = OnceLock::new();
    LOSSES.get_or_init(|| Arc::new(Losses::new(checks_directory().as_deref())))
}

/// What a verdict is kept by beside its driver: Mesa's version, which its VA-API driver's name
/// says, and the trial's number ([`HEVC_TRIAL`]). Not the library's build: a verdict says what a
/// driver answers to the trial's requests, which most builds leave as they were.
fn trial_of(display: &Display) -> String {
    format!("{}, trial {HEVC_TRIAL}", display.vendor())
}

/// Starts the trial's process on the adapter of `luid`.
fn start(luid: [u8; 8]) -> Start {
    Box::new(move |answered: Answered| {
        let what = "the HEVC encoder's trial";
        let work = ask_helper(argument(luid), what, TRIAL_MOST, answered)?;
        Ok(Box::new(work) as Box<dyn std::any::Any + Send>)
    })
}

/// The helper's argument for the trial on the adapter of `luid`, written as the log names it.
fn argument(luid: [u8; 8]) -> OsString {
    format!("{WORK}{:016x}", u64::from_le_bytes(luid)).into()
}

/// The adapter's LUID an argument of [`argument`]'s names; `None` where `arg` is another's.
fn luid_of(arg: &OsStr) -> Option<[u8; 8]> {
    let hex = arg.to_str()?.strip_prefix(WORK)?;
    u64::from_str_radix(hex, 16).ok().map(u64::to_le_bytes)
}

/// The trial's verdict, from what its process said.
fn verdict(said: &str) -> Result<String, String> {
    match said.strip_prefix(PASSED) {
        Some(said) => Ok(said.to_owned()),
        None => Err(said.to_owned()),
    }
}

/// The helper program's side: the trial, where `arg` asks for it, its verdict written to stdout.
/// `Err` where the verdict could not be written.
pub(crate) fn work_of(arg: &OsStr, _: &HelperProcess) -> Option<Result<(), String>> {
    let luid = luid_of(arg)?;
    let tried = Display::open_adapter(Some(luid), StdRuntime::shared())
        .map_err(|e| format!("no VA-API: {e}"))
        .and_then(|display| hevc_trial(&display));
    let said = match tried {
        Ok(picture) => {
            let took = picture.as_secs_f64() * 1e3;
            format!("{PASSED}{took:.1} ms for a picture of 1920x1080")
        }
        Err(why) => why,
    };
    let mut out = std::io::stdout().lock();
    let written = writeln!(out, "{said}").and_then(|()| out.flush());
    Some(written.map_err(|e| format!("its stdout: {e}")))
}

#[cfg(test)]
mod tests {
    use reims_vgpu_graphics::wire::{RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE};

    use super::*;

    /// On a driver that lists no HEVC encoder nothing is to be tried, and the arm answers what it
    /// did before there was a trial: no HEVC entry and no session. Passes with a note where the
    /// driver lists one.
    #[test]
    #[ignore = "needs vaon12 on the rt device's GPU: run on the Windows host"]
    fn a_driver_that_lists_no_hevc_encoder_is_not_tried() {
        use reims_vgpu_vulkan::RtPlatform;

        let platform = Arc::new(RtPlatform::new());
        crate::entry::run(|| {
            let device = platform.system_default_device().expect("an rt device");
            let luid = device.host_gpu().luid.expect("the device's adapter");
            let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
            let display = Display::open_adapter(Some(luid), Arc::clone(&runtime)).unwrap();
            let driver = adapter_driver(luid).expect("the driver's version");
            eprintln!("the driver: {driver}; {}", trial_of(&display));
            if hevc_to_try(&display).is_some() {
                eprintln!("not run: the driver lists an HEVC Main encoder");
                return;
            }
            let listed = display.capabilities().unwrap();
            let tried = TriedHevc::open(&display, luid, &listed, &runtime, Box::new(|| 0));
            assert!(tried.rest.is_none() && tried.found().is_none());
            let video = super::super::open_on_rt(&device, runtime).expect("the arm");
            let hevc = |c: &RgfxVideoCodecCaps| {
                (c.codec, c.direction) == (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE)
            };
            assert!(!video.caps().iter().any(hevc));
            assert!(
                video
                    .session(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE)
                    .is_none()
            );
        });
    }

    /// The trial runs in the helper program, on the adapter it is given, and what it says of the
    /// driver is kept as its verdict, with no marker left. Passes with a note where the helper
    /// program is not beside the test's.
    #[test]
    #[ignore = "needs vaon12 on the rt device's GPU, and the helper program: run on the Windows host"]
    fn the_trials_process_answers_and_its_verdict_is_kept() {
        let platform = Arc::new(reims_vgpu_vulkan::RtPlatform::new());
        let device = crate::entry::run(|| platform.system_default_device().expect("an rt device"));
        let luid = device.host_gpu().luid.expect("the device's adapter");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let listed = hevc_to_try(&Display::open_adapter(Some(luid), Arc::clone(&runtime)).unwrap());
        let name = format!("rvg-hevc-trial-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let kept = Kept::new(&dir, FILE, &adapter_driver(luid).unwrap(), "a test's");
        let losses = Arc::new(Losses::new(Some(&dir)));
        let (work, start) = (Box::new(|| 0), start(luid));
        let rest = Rest::new(
            &runtime,
            WHAT,
            &dir,
            kept.clone(),
            &losses,
            work,
            verdict,
            start,
        );
        rest.unwrap().at_once();
        let state = kept.state();
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!(
            "the driver lists {:?}; {state:?}",
            listed.map(|s| s.profile)
        );
        match state {
            State::New => eprintln!("not run: no helper program beside the test's"),
            State::Passed(said) => assert!(said.contains("1920x1080"), "{said}"),
            State::Failed(why) => assert!(why.contains("lists no HEVC Main"), "{why}"),
            State::Unfinished => panic!("the trial's process did not finish"),
        }
    }

    /// The argument names its adapter, and no other argument of the helper's is taken for one.
    #[test]
    fn the_helpers_argument_names_the_adapter() {
        let luid = [0x12, 0x34, 0, 0, 0, 0, 0, 0xfe];
        assert_eq!(luid_of(&argument(luid)), Some(luid));
        for other in ["devices", "00112233445566778899aabbccddeeff", WORK] {
            assert_eq!(luid_of(OsStr::new(other)), None, "{other}");
        }
    }

    /// A trial passes by its own word alone.
    #[test]
    fn a_trial_passes_by_its_own_word_alone() {
        assert_eq!(verdict("passed 4.0 ms"), Ok("4.0 ms".to_owned()));
        for said in ["", "not passed", "no encoder"] {
            assert!(verdict(said).is_err(), "{said}");
        }
    }
}
