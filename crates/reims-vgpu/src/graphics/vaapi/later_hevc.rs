//! The VA-API arm's HEVC encoder on Windows: the GPU's own, through Mesa's VA-API driver on
//! Direct3D 12, `vaon12`, on the PCs whose driver has one there.
//!
//! - **What a guest asks of an HEVC encoder** is both depths, a constant QP for each picture and a
//!   picture coded again in place of the last (docs/video/devices.md, "A frame coded in place").
//!   The VA crate's encoder does each itself, holding the references the driver codes from, so it
//!   needs of the driver what every encode does.
//! - **Which PCs have it** is found by trying ([`LaterHevc::open`]). A driver that lists no HEVC
//!   Main or no Main 10 encoder at a constant QP is asked nothing more: the host encodes no HEVC,
//!   as before. Elsewhere the encoder codes a few pictures of ours, which the driver decodes back
//!   (`reims_vgpu_video::vaapi::hevc_trial`), and is answered once they are right, both depths or
//!   neither. By what the driver answers alone, never by whose it is.
//! - **The trial is a process of its own**, the library's helper program with one argument
//!   ([`work_of`]), as no driver is known to do all it asks until it has: one that crashes in it, or is
//!   not done after [`TRIAL_MOST`], ends or is ended without the VM. The video opens without
//!   waiting for it.
//! - **The entry comes later**: given to the device once the trial has passed
//!   ([`LaterHevc::on_found`]), which adds it to the caps in the region, before a guest's kext
//!   reads them, once, as its kernel starts. A guest restored from a snapshot may ask for a session
//!   as the trial runs: the session waits for it.
//! - **A frame** is read as host bytes and copied into the encoder's input by the CPU, as rt
//!   imports no shared Direct3D 12 texture to write it through (`super::rt_windows`).

use std::ffi::{OsStr, OsString};
use std::io::Write as _;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_graphics::wire::{RgfxVideoCodecCaps, RgfxVideoEncodeCaps};
use reims_vgpu_video::core::runtime::{Bell, Runtime, StdRuntime};
use reims_vgpu_video::vaapi::{Capabilities, Display, EncoderSupport, hevc_to_try, hevc_trial};
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::os::{HelperWork, ask_helper};

use super::super::decode::LaterCodec;
use super::{NAME, encode};

/// What the helper's argument starts with, before the adapter's LUID in hex.
const WORK: &str = "try-hevc-encode-";

/// What a trial that passed answers.
const PASSED: &str = "passed";

/// The longest a trial may run. Each picture's own deadline ends a stalled encode long before.
const TRIAL_MOST: Duration = Duration::from_secs(60);

/// The longest a session waits for a trial still running.
const TRIAL_WAIT: Duration = Duration::from_secs(10);

/// The encoder as a session is made on it, once found.
#[derive(Clone)]
pub(super) struct Found {
    /// The profiles, both depths'.
    pub(super) supports: Arc<[EncoderSupport]>,
    pub(super) entry: RgfxVideoCodecCaps,
    pub(super) encode: RgfxVideoEncodeCaps,
}

/// What the trial found so far.
#[derive(Default)]
struct Trial {
    /// `None` while it runs; then the encoder, or that the host has none.
    answer: Option<Option<Found>>,
    /// Who is told of an encoder found.
    told: Vec<LaterCodec>,
}

/// A trial and the bell its answer rings.
type Shared = Arc<(Mutex<Trial>, Bell)>;

/// The driver's HEVC encoder on one DXGI adapter, as the trial finds it (module doc).
pub(super) struct LaterHevc {
    trial: Shared,
    runtime: Arc<dyn Runtime>,
    /// The trial's process, ended with the video.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "held to end the process as it drops")
    )]
    work: Option<HelperWork>,
}

impl LaterHevc {
    /// The encoder of `display`, on the adapter of `luid`, its trial started where the driver lists
    /// one (module doc).
    pub(super) fn open(
        display: &Display,
        luid: [u8; 8],
        capabilities: &Capabilities,
        runtime: &Arc<dyn Runtime>,
    ) -> Self {
        let trial = Shared::default();
        let listed = hevc_to_try(display).and_then(|supports| found_of(supports, capabilities));
        let work = match listed {
            None => {
                log::info!(
                    "hardware video: {NAME}: no HEVC encode: the driver does not list both Main \
                     and Main 10 at a constant QP"
                );
                answer(&trial, None);
                None
            }
            Some(found) => {
                let (to, clock, start) = (Arc::clone(&trial), Arc::clone(runtime), runtime.now());
                let asked = ask_helper(
                    argument(luid),
                    "the HEVC encoder's trial",
                    TRIAL_MOST,
                    move |said| {
                        let said = verdict(said);
                        let took = clock.elapsed_since(start).as_millis();
                        match &said {
                            Ok(()) => log::info!(
                                "hardware video: {NAME}: HEVC encode, Main and Main 10, {}x{} to \
                                 {}x{}, tried in {took} ms",
                                found.entry.min_size[0],
                                found.entry.min_size[1],
                                found.entry.max_size[0],
                                found.entry.max_size[1],
                            ),
                            Err(why) => log::warn!(
                                "hardware video: {NAME}: no HEVC encode, which the driver lists: \
                                 {why}; tried in {took} ms"
                            ),
                        }
                        answer(&to, said.is_ok().then_some(found));
                    },
                );
                asked
                    .inspect_err(|why| {
                        log::warn!("hardware video: {NAME}: no HEVC encode: not tried: {why}");
                        answer(&trial, None);
                    })
                    .ok()
            }
        };
        Self {
            trial,
            runtime: Arc::clone(runtime),
            work,
        }
    }

    /// The encoder, where the trial has passed.
    pub(super) fn now(&self) -> Option<Found> {
        self.trial.0.lock().answer.clone().flatten()
    }

    /// The encoder, once the trial has ended; `None` where the host has none.
    pub(super) fn wait(&self) -> Option<Found> {
        let (trial, answered) = &*self.trial;
        let deadline = self.runtime.deadline_in(TRIAL_WAIT);
        answered.wait_until(&*self.runtime, deadline, || trial.lock().answer.clone())?
    }

    /// Has `told` called with the entry once the trial passes, on its thread, or now where it has;
    /// never where the host has no encoder.
    pub(super) fn on_found(&self, told: LaterCodec) {
        let mut trial = self.trial.0.lock();
        match &trial.answer {
            None => trial.told.push(told),
            Some(found) => {
                let found = found.clone();
                drop(trial);
                if let Some(found) = found {
                    told(&found.entry, &found.encode);
                }
            }
        }
    }
}

/// The encoder of `supports`, by what the driver lists of it; `None` where it lists no largest
/// picture.
fn found_of(supports: Vec<EncoderSupport>, capabilities: &Capabilities) -> Option<Found> {
    let entry = *encode::encode_caps_of(&supports, capabilities).first()?;
    Some(Found {
        encode: encode::encode_caps(&entry, &supports),
        supports: supports.into(),
        entry,
    })
}

/// Gives the trial's answer, and tells who asked of an encoder found.
fn answer(trial: &Shared, found: Option<Found>) {
    let told = {
        let mut trial = trial.0.lock();
        trial.answer = Some(found.clone());
        std::mem::take(&mut trial.told)
    };
    trial.1.ring();
    if let Some(found) = found {
        for told in told {
            told(&found.entry, &found.encode);
        }
    }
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

/// The trial's verdict, from what its helper answered.
fn verdict(said: Result<String, String>) -> Result<(), String> {
    match said?.trim() {
        PASSED => Ok(()),
        "" => Err("the trial said nothing".to_owned()),
        why => Err(why.to_owned()),
    }
}

/// The helper program's side: the trial, where `arg` asks for it, its verdict written to stdout.
/// `Err` where the verdict could not be written.
pub(crate) fn work_of(arg: &OsStr) -> Option<Result<(), String>> {
    let luid = luid_of(arg)?;
    let tried = Display::open_adapter(Some(luid), StdRuntime::shared())
        .map_err(|e| format!("no VA-API: {e}"))
        .and_then(|display| hevc_trial(&display));
    let said = tried.map_or_else(|why| why, |()| PASSED.to_owned());
    let mut out = std::io::stdout().lock();
    let written = writeln!(out, "{said}").and_then(|()| out.flush());
    Some(written.map_err(|e| format!("its stdout: {e}")))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use reims_vgpu_graphics::wire::{RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE};

    use super::*;

    fn found() -> Found {
        Found {
            supports: Arc::new([]),
            entry: RgfxVideoCodecCaps {
                codec: RGFX_VIDEO_CODEC_HEVC,
                direction: RGFX_VIDEO_ENCODE,
                ..RgfxVideoCodecCaps::default()
            },
            encode: RgfxVideoEncodeCaps::default(),
        }
    }

    fn later() -> LaterHevc {
        LaterHevc {
            trial: Shared::default(),
            runtime: StdRuntime::shared(),
            work: None,
        }
    }

    /// On a driver that lists no HEVC encoder no process is started, and the arm answers what it did
    /// before there was a trial: no HEVC entry, no one told of one, and no session. Passes with a
    /// note where the driver lists one.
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
            if hevc_to_try(&display).is_some() {
                eprintln!("not run: the driver lists HEVC Main and Main 10 encoders");
                return;
            }
            eprintln!("the helper's argument here: {:?}", argument(luid));
            let listed = display.capabilities().unwrap();
            let later = LaterHevc::open(&display, luid, &listed, &runtime);
            assert!(later.work.is_none() && later.now().is_none() && later.wait().is_none());
            let video = super::super::open_on_rt(&device, runtime).expect("the arm");
            video.on_later_codec(Arc::new(|codec, _| {
                assert_ne!(codec.codec, RGFX_VIDEO_CODEC_HEVC);
            }));
            assert!(
                video
                    .session(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE)
                    .is_none()
            );
            let hevc = |c: &RgfxVideoCodecCaps| {
                (c.codec, c.direction) == (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE)
            };
            assert!(!video.caps().iter().any(hevc));
        });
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

    /// The one answer that passes is the helper's own word; a helper that ended badly, one that
    /// said why, and one that said nothing do not.
    #[test]
    fn a_trial_passes_by_its_own_word_alone() {
        assert_eq!(verdict(Ok("passed\r\n".into())), Ok(()));
        for said in [
            Ok(String::new()),
            Ok("not passed".into()),
            Err("died".into()),
        ] {
            assert!(verdict(said).is_err());
        }
    }

    /// Whoever asks before the trial ends is told as it passes, and whoever asks after at once,
    /// once each; a session's wait has the encoder then. Where the trial fails nobody is told, and
    /// the wait ends with none.
    #[test]
    fn an_encoder_is_told_once_its_trial_passes() {
        for passes in [true, false] {
            let (later, calls) = (later(), Arc::new(AtomicU32::new(0)));
            let count = || -> LaterCodec {
                let calls = Arc::clone(&calls);
                Arc::new(move |codec: &RgfxVideoCodecCaps, _: &RgfxVideoEncodeCaps| {
                    assert_eq!(codec.codec, RGFX_VIDEO_CODEC_HEVC);
                    calls.fetch_add(1, Ordering::Relaxed);
                })
            };
            later.on_found(count());
            assert!(later.now().is_none());
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            answer(&later.trial, passes.then(found));
            assert_eq!(calls.load(Ordering::Relaxed), u32::from(passes));
            later.on_found(count());
            assert_eq!(calls.load(Ordering::Relaxed), 2 * u32::from(passes));
            assert_eq!(later.wait().is_some(), passes);
            assert_eq!(later.now().is_some(), passes);
        }
    }
}
