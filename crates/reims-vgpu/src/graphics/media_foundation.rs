//! The reims-graphics device's H.264 encode on Windows where no NVENC encodes it: on the encoder a
//! GPU's driver gives the system through Media Foundation (`reims_vgpu_video::mediafoundation`),
//! beside the VA-API arm's decoders (`super::vaapi`), whose driver there has no encoder the
//! device's frames reach.
//!
//! - **Which hosts have it** is found by trying ([`Encoders::begin`]): as the video opens, the
//!   library's helper program ([`work_of`]) codes a few pictures of ours on the driver's encoder
//!   and reads what came out. In a process of its own the trial shares no instance of the driver
//!   with the VM's decodes, and a driver that crashes or hangs in it ends the helper alone; where
//!   the helper program is not beside the host's executable there is no trial. The device's making
//!   does not wait for it. It runs once a process and adapter, and each later device there has its
//!   answer.
//! - **An encoder that passed is answered at once from the next start on** ([`Kept`]), for the same
//!   GPU, driver version and trial: a guest reads the caps once, as its kernel starts, and on a
//!   busy host a trial may take longer than that. The trial runs all the same, and where the driver
//!   has no encoder any more, the entry is taken out of the caps ([`settle`]).
//! - **What a guest is told**: where the encoder does what a guest asks, its entry is given to the
//!   device ([`Encoders::on_found`]), which adds it to the caps in the region; where it does not,
//!   the host encodes nothing, as before, and the log says why. A guest restored from a snapshot may ask for a session as the trial runs:
//!   the session waits for it.
//! - **What it answers**: H.264 of the profiles the trial passed, from NV12, up to the largest
//!   picture the encoder takes, at a constant QP: AppleGVA's own rate control picks each picture's.
//! - **An ordinary session's** pictures each predict from the one coded before. Where the guest
//!   codes them out of display order (`RGFX_VIDEO_ENCODE_CAP_REORDERED`), each goes at its place
//!   in the stream ([`Encoder::encode_at`]).
//! - **Which pictures are references** the guest says of each in a low-latency session, and the
//!   encoder has one temporal layer or two. A session starts with the layers of the last; where its
//!   second picture shows others, an encoder of those takes over from the first
//!   ([`Encoder::go_on_from`]). Past that, a picture that is to be left out of the references and
//!   cannot be is refused, and the layers change at the next key frame. A key frame asked where the
//!   encoder would make it one picture late is a new encoder's first.
//! - **A frame** is read as host bytes ([`FrameSource::host`]), the guest's pages or the session's
//!   staging, and copied into the encoder's own by the CPU, on the session's encode thread.
//! - **One picture is with a session's encoder at a time**, however many frames the guest sends at
//!   once: the session's one encode thread hands over the next once the last one's access unit is
//!   back ([`Encoder::encode`]).
//! - **A frame that fails** lets the encoder go, and the next frame makes one of the same settings,
//!   an IDR picture first. An encoder that missed a deadline is the session's last, as its device
//!   may still be at the picture: each later frame fails at once.

use std::ffi::{OsStr, OsString};
use std::io::Write as _;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use reims_vgpu_graphics::ops::video::{
    RGFX_VIDEO_ENCODE_INTERACTIVE, RGFX_VIDEO_ENCODE_NON_REFERENCE, RGFX_VIDEO_PICTURE_I,
    RGFX_VIDEO_PICTURE_P, RGFX_VIDEO_RATE_CQP, RgfxVideoEncodeSettings,
};
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE_CAP_INTERACTIVE, RGFX_VIDEO_ENCODE_CAP_REORDERED,
    RgfxVideoEncodeCaps,
};
use reims_vgpu_video::codec::encode::{Plane, Profile};
use reims_vgpu_video::core::runtime::{Bell, Runtime, StdRuntime};
use reims_vgpu_video::mediafoundation::{Encoder, Layers, Speed, Support, listed, support};
use reims_vgpu_video::vaapi::adapter_driver;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::os::{HelperProcess, HelperWork, ask_helper};

use super::decode::{EncodeEntry, GraphicsVideoSession, LaterCodec};
use super::vaapi::{Kept, State, checks_directory, settings_of};
use super::video_host::{
    BackendError, EncodeChecks, EncodeFrame, Encoded, FrameSource, HostEncodeSession, HostEncoder,
    Limits, MadeEncoder, SourcePlane, encode_entry, encode_profile, source_format, wire_profile,
};

/// The backend's name in the log lines.
const NAME: &str = "Media Foundation";

/// The longest a session waits for a trial still running: past each deadline of a driver's that
/// gives no picture.
const TRIAL_WAIT: Duration = Duration::from_secs(10);

/// The longest a trial may run. Each picture's own deadline ends a stalled one long before.
const TRIAL_MOST: Duration = Duration::from_secs(60);

/// What the helper's argument starts with, before the adapter's LUID in hex.
const WORK: &str = "try-h264-encode-";

/// What a trial that passed answers, before what it found ([`said_of`]).
const PASSED: &str = "passed ";

/// The profiles of a trial's answer, each by its place there.
const PROFILES: [Profile; 3] = [
    Profile::H264ConstrainedBaseline,
    Profile::H264Main,
    Profile::H264High,
];

/// What a trial answers where the driver gives Windows no encoder, before why.
const NONE: &str = "none ";

/// The trial's name in its verdict's file.
const FILE: &str = "h264-encode";

/// The trial's number, which a verdict is kept by beside the driver's version. **Raise it** with a
/// change of what a trial asks, holds an encoder to or answers: no verdict of another then counts.
const TRIAL: &str = "trial 1";

/// What the trial found so far.
#[derive(Default)]
struct Trial {
    /// Whether a device had it begun ([`Encoders::open`]).
    begun: bool,
    /// `None` while nothing is known; then the encoder's, or that the host has none.
    answer: Option<Option<Arc<Support>>>,
    /// The helper program's work on it, which is cancelled as this drops.
    work: Option<HelperWork>,
    /// Who is told of the encoder, each time the answer changes.
    told: Vec<LaterCodec>,
}

/// What a trial's process answered.
#[derive(Debug, PartialEq, Eq)]
enum Found {
    /// The encoder passed.
    Encoder(Support),
    /// The driver gives Windows none, with why.
    Gone(String),
    /// Neither is shown, with why: it was too slow or did wrong, or the process did not end well.
    Unshown(String),
}

/// A trial, and what is rung once it answers.
type SharedTrial = Arc<(Mutex<Trial>, Bell)>;

/// The process's trials, each by its adapter's LUID.
#[derive(Default)]
struct Trials(Mutex<Vec<([u8; 8], SharedTrial)>>);

impl Trials {
    /// The adapter's trial, which its devices share.
    fn of(&self, luid: [u8; 8]) -> SharedTrial {
        let mut trials = self.0.lock();
        if let Some((_, trial)) = trials.iter().find(|(at, _)| *at == luid) {
            return Arc::clone(trial);
        }
        let trial = SharedTrial::default();
        trials.push((luid, Arc::clone(&trial)));
        trial
    }
}

/// The driver's H.264 encoder on one DXGI adapter, as the trial finds it (module doc).
pub(super) struct Encoders {
    luid: [u8; 8],
    runtime: Arc<dyn Runtime>,
    trial: SharedTrial,
}

impl Encoders {
    /// The encoder of the adapter of `luid`, whose trial begins here where no device of the
    /// process had it begun.
    pub(super) fn open(luid: [u8; 8], runtime: &Arc<dyn Runtime>) -> Self {
        static TRIALS: LazyLock<Trials> = LazyLock::new(Trials::default);
        let encoders = Self {
            luid,
            runtime: Arc::clone(runtime),
            trial: TRIALS.of(luid),
        };
        encoders.begin(kept(luid));
        encoders
    }

    /// Starts its trial in the helper program, where no device of the process has. An encoder
    /// that passed on this driver before, by `kept`, is answered before it.
    fn begin(&self, kept: Option<Kept>) {
        if std::mem::replace(&mut self.trial.0.lock().begun, true) {
            return;
        }
        if let Some(found) = kept.as_ref().and_then(passed_before) {
            log::info!(
                "hardware video: {NAME}: H.264 encode on {}, as its last trial found",
                found.name
            );
            answer(&self.trial, Some(found));
        }
        let (clock, start) = (Arc::clone(&self.runtime), self.runtime.now());
        let answered = Arc::clone(&self.trial);
        let what = "the H.264 encoder's trial";
        let asked = ask_helper(argument(self.luid), what, TRIAL_MOST, move |said| {
            let took = clock.elapsed_since(start).as_secs_f64() * 1e3;
            // Not told to a device as the process exits.
            let Some(_step) = clock.exit_step() else {
                return;
            };
            let found = match said {
                Ok(said) => found_of(&said),
                Err(why) => Found::Unshown(why),
            };
            match &found {
                Found::Encoder(found) => log::info!(
                    "hardware video: {NAME}: H.264 encode on {}: {:?}, {}x{} to {}x{}, {:.1} ms \
                     for a picture of 1920x1080, tried in {took:.0} ms",
                    found.name,
                    found.profiles,
                    found.min_size[0],
                    found.min_size[1],
                    found.max_size[0],
                    found.max_size[1],
                    found.picture.as_secs_f64() * 1e3,
                ),
                Found::Gone(why) | Found::Unshown(why) => log::info!(
                    "hardware video: {NAME}: its H.264 encoder did not pass: {why}; tried in \
                     {took:.0} ms"
                ),
            }
            settle(&answered, kept.as_ref(), found);
        });
        match asked {
            Ok(work) => self.trial.0.lock().work = Some(work),
            Err(why) => {
                log::warn!("hardware video: no H.264 encode through {NAME}: not tried: {why}");
                settle(&self.trial, None, Found::Unshown(why));
            }
        }
    }

    /// Has `told` called with the entry once an encoder is known, on the trial's thread, or now
    /// where it is, and with none where it is found gone. Whether the host is not known to have no
    /// encoder.
    pub(super) fn on_found(&self, told: LaterCodec) -> bool {
        tell(&self.trial.0, told)
    }

    /// An encode session, its event and copies on `device`, once the trial has passed (module
    /// doc); `None` where the host has no encoder.
    pub(super) fn session<P: Platform>(
        &self,
        device: &P::Device,
    ) -> Option<Arc<dyn GraphicsVideoSession<P>>> {
        let (trial, answered) = &*self.trial;
        let deadline = self.runtime.deadline_in(TRIAL_WAIT);
        let found =
            answered.wait_until(&*self.runtime, deadline, || trial.lock().answer.clone())??;
        let encoder = HostH264 {
            luid: self.luid,
            runtime: Arc::clone(&self.runtime),
            checks: Checks::of(&found),
            made: MadeEncoder::default(),
            layers: Layers::One,
            key_next: false,
            written: Vec::new(),
        };
        let clock = Arc::clone(&self.runtime);
        let session = HostEncodeSession::new(
            device,
            clock,
            RGFX_VIDEO_CODEC_H264,
            NAME,
            Box::new(encoder),
        )?;
        Some(Arc::new(session))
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

/// The helper program's side: the trial, where `arg` asks for it, its answer written to stdout.
/// `Err` where the answer could not be written.
pub(crate) fn work_of(arg: &OsStr, _: &HelperProcess) -> Option<Result<(), String>> {
    let luid = luid_of(arg)?;
    let said = match listed(luid) {
        Ok(()) => match support(luid, &StdRuntime::shared()) {
            Ok(found) => said_of(&found),
            Err(why) => why,
        },
        Err(why) => format!("{NONE}{why}"),
    };
    let mut out = std::io::stdout().lock();
    let written = writeln!(out, "{said}").and_then(|()| out.flush());
    Some(written.map_err(|e| format!("its stdout: {e}")))
}

/// What the helper says of an encoder found: [`PASSED`], the smallest and the largest size, a
/// picture's time in nanoseconds, each profile's place in [`PROFILES`] and the encoder's name.
fn said_of(found: &Support) -> String {
    let ([min_width, min_height], [max_width, max_height]) = (found.min_size, found.max_size);
    let (nanos, name) = (found.picture.as_nanos(), &found.name);
    let profiles: String = (PROFILES.iter().zip('0'..))
        .filter(|(profile, _)| found.profiles.contains(profile))
        .map(|(_, place)| place)
        .collect();
    format!("{PASSED}{min_width} {min_height} {max_width} {max_height} {nanos} {profiles} {name}")
}

/// What a trial found, of what its process `said`.
fn found_of(said: &str) -> Found {
    let said = said.trim();
    if let Some(why) = said.strip_prefix(NONE) {
        return Found::Gone(why.to_owned());
    }
    match said.strip_prefix(PASSED).map(support_of) {
        Some(Some(found)) => Found::Encoder(found),
        Some(None) => Found::Unshown(format!("its trial's answer is not read: {said}")),
        None => Found::Unshown(said.to_owned()),
    }
}

/// The encoder [`said_of`] told in the words after [`PASSED`]; `None` where they are not its.
fn support_of(passed: &str) -> Option<Support> {
    let mut words = passed.splitn(7, ' ');
    let mut number = || words.next()?.parse::<u32>().ok();
    let (min_size, max_size) = ([number()?, number()?], [number()?, number()?]);
    let picture = Duration::from_nanos(words.next()?.parse().ok()?);
    let places = words.next()?;
    let profiles: Vec<Profile> = (PROFILES.into_iter().zip('0'..))
        .filter(|(_, place)| places.contains(*place))
        .map(|(profile, _)| profile)
        .collect();
    (!profiles.is_empty()).then_some(())?;
    Some(Support {
        // None is left of an encoder with no name.
        name: words.next().unwrap_or_default().to_owned(),
        profiles,
        min_size,
        max_size,
        picture,
    })
}

/// Where the verdict on the adapter of `luid` is kept, by its GPU and its driver's version; `None`
/// where the host names no cache directory or no version.
fn kept(luid: [u8; 8]) -> Option<Kept> {
    let driver = adapter_driver(luid).ok()?;
    Some(Kept::new(&checks_directory()?, FILE, &driver, TRIAL))
}

/// The encoder `kept` says passed.
fn passed_before(kept: &Kept) -> Option<Support> {
    match kept.state() {
        State::Passed(said) => support_of(&said),
        State::New | State::Unfinished | State::Failed(_) => None,
    }
}

/// Takes what a trial found: an encoder is kept for the next start, which then answers it at once,
/// and one gone is let go of. Where neither is shown, as on a host too busy for its encoder to be
/// quick enough, one that passed before stands: the driver is the same.
fn settle(trial: &(Mutex<Trial>, Bell), kept: Option<&Kept>, found: Found) {
    match found {
        Found::Encoder(found) => {
            let said = said_of(&found);
            let said = said.strip_prefix(PASSED).unwrap_or(&said);
            if let Some(Err(e)) = kept.map(|kept| kept.keep(&Ok(said.to_owned()))) {
                log::info!("hardware video: {NAME}: the trial's verdict is not kept: {e}");
            }
            answer(trial, Some(found));
        }
        Found::Gone(_) => {
            if let Some(kept) = kept {
                kept.forget();
            }
            answer(trial, None);
        }
        Found::Unshown(_) => {
            if trial.0.lock().answer.is_none() {
                answer(trial, None);
            }
        }
    }
}

/// Has `told` told of the encoder `trial` knows, now and at each change, and answers whether there
/// is one or still may be ([`Encoders::on_found`]).
fn tell(trial: &Mutex<Trial>, told: LaterCodec) -> bool {
    let mut trial = trial.lock();
    match &trial.answer {
        None => {}
        // Under the lock, so that no older answer is told after a newer one.
        Some(Some(found)) => told(Some(&entry_of(found))),
        Some(None) => return false,
    }
    trial.told.push(told);
    true
}

/// Gives the trial's answer, and tells who asked where it is another than before.
fn answer(trial: &(Mutex<Trial>, Bell), found: Option<Support>) {
    let found = found.map(Arc::new);
    {
        let mut trial = trial.0.lock();
        let entry = found.as_deref().map(entry_of);
        let before = trial.answer.replace(found).flatten();
        if before.as_deref().map(entry_of) != entry {
            for told in &trial.told {
                told(entry.as_ref());
            }
        }
    }
    trial.1.ring();
}

/// The caps entry of an encoder found to do `found`, and what an encode of it takes beyond it.
fn entry_of(found: &Support) -> EncodeEntry {
    let mut entries = Vec::new();
    let entry = encode_entry(&mut entries, RGFX_VIDEO_CODEC_H264, 1);
    for &profile in &found.profiles {
        if let Some((_, bit)) = wire_profile(profile) {
            entry.profiles |= bit;
            entry.formats |= source_format(profile);
        }
    }
    entry.min_size = found.min_size;
    entry.max_size = found.max_size;
    entry.max_references = 1;
    entry.max_dpb_pictures = 2;
    let encode = RgfxVideoEncodeCaps {
        rate_controls: 1 << RGFX_VIDEO_RATE_CQP,
        flags: RGFX_VIDEO_ENCODE_CAP_INTERACTIVE | RGFX_VIDEO_ENCODE_CAP_REORDERED,
        ..RgfxVideoEncodeCaps::default()
    };
    (*entry, encode)
}

/// What the encoder takes of a session's settings.
#[derive(Clone)]
struct Checks {
    profiles: Vec<Profile>,
    limits: Limits,
}

impl Checks {
    fn of(found: &Support) -> Self {
        let (codec, encode) = entry_of(found);
        Self {
            profiles: found.profiles.clone(),
            limits: Limits::of(&codec, &encode),
        }
    }
}

impl EncodeChecks for Checks {
    fn check(&self, settings: &RgfxVideoEncodeSettings) -> Result<(), BackendError> {
        let profile = encode_profile(RGFX_VIDEO_CODEC_H264, settings.profile)
            .filter(|profile| self.profiles.contains(profile))
            .ok_or_else(|| {
                format!(
                    "profile {:#x}, which the encoder does not code",
                    settings.profile
                )
            })?;
        self.limits.take(settings, profile, "the encoder")
    }
}

/// A session's encoder ([`HostEncoder`]).
struct HostH264 {
    luid: [u8; 8],
    runtime: Arc<dyn Runtime>,
    checks: Checks,
    made: MadeEncoder<Encoder>,
    /// The layers a new encoder is made with: the ones the guest's last pictures were of.
    layers: Layers,
    /// Whether the next frame is made a keyframe: the last one did not fit.
    key_next: bool,
    /// The last frame's access unit, before it is known to fit.
    written: Vec<u8>,
}

impl HostH264 {
    /// The frame's access unit; `None` where the guest leaves the picture out of its references and
    /// the encoder, of one layer, cannot.
    fn encode_from<P: Platform>(
        &mut self,
        frame: &EncodeFrame,
        source: &mut FrameSource<'_, P>,
        out: &mut [u8],
    ) -> Result<Option<Encoded>, BackendError> {
        if frame.in_place {
            return Err(
                "a frame in place of the last, which the encoder does not take back".into(),
            );
        }
        let (luid, runtime) = (self.luid, &self.runtime);
        let make = |settings: &RgfxVideoEncodeSettings, layers| -> Result<Encoder, BackendError> {
            let speed = speed_of(settings);
            let settings = settings_of(RGFX_VIDEO_CODEC_H264, settings, None)?;
            Ok(Encoder::new(luid, &settings, layers, speed, runtime)?)
        };
        // Of a running sequence the QP alone changes for it, and whether later pictures predict
        // from this one, which come with each frame.
        (self.made).take(
            frame.settings.as_ref(),
            |settings| make(settings, self.layers),
            |_, _, _| Ok(()),
        )?;
        let Some(settings) = self.made.settings() else {
            return Err("an encode with no settings".into());
        };
        let qps = (settings.qp_i, settings.qp_p);
        let host = source.host()?;
        let planes = [plane(&host.luma)?, plane(&host.chroma)?];
        let encoder = self.made.get()?;
        let key = frame.force_keyframe || self.key_next || encoder.is_new();
        let reference = key || settings.flags & RGFX_VIDEO_ENCODE_NON_REFERENCE == 0;
        if key {
            // A key frame asked where the encoder codes a picture of its upper layer comes late.
            let kept = encoder.is_new() || encoder.next_is_reference();
            if !kept || encoder.layers() != self.layers {
                *encoder = make(&settings, self.layers)?;
            }
        } else if reference != encoder.next_is_reference() {
            // The guest's layers show in the second picture of a sequence, where an encoder of
            // those layers can take over. Past it they are the next sequence's.
            self.layers = if reference { Layers::One } else { Layers::Two };
            if encoder.is_second() {
                let mut next = make(&settings, self.layers)?;
                let went_on = next.go_on_from(encoder, &self.written);
                *encoder = next;
                went_on?;
            } else if !reference {
                // Coded as a reference it would break a receiver that leaves it out. Left out
                // here, the next predicts from the last reference.
                return Ok(None);
            }
            // A reference coded as a picture no other predicts from breaks none.
        }
        self.written.clear();
        let qp = if key { qps.0 } else { qps.1 };
        let qp = u8::try_from(qp).unwrap_or(u8::MAX);
        let picture = encoder.encode_at(frame.frame_index, planes, qp, key, &mut self.written)?;
        let fits = out.get_mut(..self.written.len());
        self.key_next = fits.is_none();
        if let Some(to) = fits {
            to.copy_from_slice(&self.written);
        }
        Ok(Some(Encoded {
            size: self.written.len() as u64,
            overflow: self.key_next,
            keyframe: picture.idr,
            parameter_sets: picture.idr,
            frame_index: frame.frame_index,
            picture_type: if picture.idr {
                RGFX_VIDEO_PICTURE_I
            } else {
                RGFX_VIDEO_PICTURE_P
            },
        }))
    }
}

impl<P: Platform> HostEncoder<P> for HostH264 {
    fn checks(&self) -> Box<dyn EncodeChecks> {
        Box::new(self.checks.clone())
    }

    fn encode(
        &mut self,
        frame: &EncodeFrame,
        source: &mut FrameSource<'_, P>,
        out: &mut [u8],
    ) -> Result<Encoded, BackendError> {
        let encoded = self.encode_from(frame, source, out);
        if let Err(why) = &encoded {
            // Its device may still be at a late picture, so the session puts none beside it.
            if self.made.get().is_ok_and(|encoder| encoder.is_late()) {
                self.made.give_up(why.to_string());
            }
            self.made.unmake();
        }
        encoded?.ok_or_else(|| "a picture no other predicts from, past a stream's second".into())
    }
}

/// A low-latency session's encoder is as quick as it goes, an ordinary one's codes smaller
/// ([`Speed`]).
fn speed_of(settings: &RgfxVideoEncodeSettings) -> Speed {
    if settings.flags & RGFX_VIDEO_ENCODE_INTERACTIVE != 0 {
        Speed::Fastest
    } else {
        Speed::Balanced
    }
}

/// The rows of `p` as the encoder reads a plane.
fn plane(p: &SourcePlane) -> Result<Plane<'_>, BackendError> {
    Ok(Plane {
        data: p.bytes()?,
        bytes_per_row: p.bytes_per_row,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found_encoder() -> Support {
        Support {
            name: "An H.264 Encoder MFT".to_owned(),
            profiles: vec![Profile::H264Main, Profile::H264High],
            min_size: [64, 96],
            max_size: [4096, 2304],
            picture: Duration::from_nanos(4_123_456),
        }
    }

    /// Whether each telling was of an encoder, as asked of `trial`, and what the ask answered.
    fn asked(trial: &Mutex<Trial>) -> (Arc<Mutex<Vec<bool>>>, bool) {
        let told = Arc::new(Mutex::new(Vec::new()));
        let to = Arc::clone(&told);
        let may = tell(
            trial,
            Box::new(move |found| to.lock().push(found.is_some())),
        );
        (told, may)
    }

    /// Whoever asks of an encoder is told of it as it is found, or at once where it was, and hears
    /// whether there may be one: no, and never told, where the trial has found none.
    #[test]
    fn an_encoder_is_awaited_until_the_trial_finds_none() {
        let trial = (Mutex::new(Trial::default()), Bell::new());
        let (first, may) = asked(&trial.0);
        assert!(may && first.lock().is_empty());
        settle(&trial, None, Found::Encoder(found_encoder()));
        assert_eq!(*first.lock(), [true]);
        let (second, may) = asked(&trial.0);
        assert!(may);
        assert_eq!(
            (&*first.lock(), &*second.lock()),
            (&vec![true], &vec![true])
        );

        for found in [Found::Gone(String::new()), Found::Unshown(String::new())] {
            let trial = (Mutex::new(Trial::default()), Bell::new());
            let (told, may) = asked(&trial.0);
            assert!(may);
            settle(&trial, None, found);
            assert!(told.lock().is_empty() && !asked(&trial.0).1);
        }
    }

    /// An encoder that passed is kept, and the next start answers it before its own trial has. That
    /// trial then leaves it as it is, whether it passes again or shows nothing, as on a host too
    /// busy; and where the driver has the encoder no more, whoever was told of it is told so, no
    /// session is made on it, and the start after it knows of none.
    #[test]
    fn an_encoder_that_passed_is_answered_at_once_and_taken_back_where_it_is_gone() {
        let name = format!("rvg-h264-kept-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let kept = Kept::new(&dir, FILE, "a driver 1.0", TRIAL);
        assert_eq!(passed_before(&kept), None);
        let first = (Mutex::new(Trial::default()), Bell::new());
        settle(&first, Some(&kept), Found::Encoder(found_encoder()));
        assert_eq!(passed_before(&kept), Some(found_encoder()));
        // Another driver's is not this one's, nor another trial's.
        for other in [
            Kept::new(&dir, FILE, "a driver 1.1", TRIAL),
            Kept::new(&dir, FILE, "a driver 1.0", "trial 0"),
        ] {
            assert_eq!(passed_before(&other), None);
        }

        let next = (Mutex::new(Trial::default()), Bell::new());
        answer(&next, passed_before(&kept));
        let (told, may) = asked(&next.0);
        assert!(may);
        assert_eq!(*told.lock(), [true]);
        settle(&next, Some(&kept), Found::Unshown("too slow".to_owned()));
        settle(&next, Some(&kept), Found::Encoder(found_encoder()));
        assert_eq!(*told.lock(), [true]);
        assert!(next.0.lock().answer.as_ref().unwrap().is_some());
        settle(&next, Some(&kept), Found::Gone("none listed".to_owned()));
        assert_eq!(*told.lock(), [true, false]);
        assert!(next.0.lock().answer.as_ref().unwrap().is_none());
        assert_eq!(passed_before(&kept), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The helper's argument names its adapter, and no other argument is taken for one.
    #[test]
    fn the_helpers_argument_names_the_adapter() {
        let luid = [0x12, 0x34, 0, 0, 0, 0, 0, 0xfe];
        assert_eq!(luid_of(&argument(luid)), Some(luid));
        for other in ["devices", "try-hevc-encode-0000000000003412", WORK] {
            assert_eq!(luid_of(OsStr::new(other)), None, "{other}");
        }
    }

    /// What the helper says of an encoder is read back as it was, and nothing else is taken for an
    /// encoder: other words come back as why, and as an encoder gone only where they say so.
    #[test]
    fn a_trials_answer_is_read_as_it_was_found() {
        let mut found = found_encoder();
        for name in ["An H.264 Encoder MFT", ""] {
            found.name = name.to_owned();
            assert_eq!(found_of(&said_of(&found)), Found::Encoder(found.clone()));
        }
        let why = || "no encoder".to_owned();
        assert_eq!(found_of("none no encoder\r\n"), Found::Gone(why()));
        assert_eq!(found_of("no encoder\r\n"), Found::Unshown(why()));
        for said in [
            "",
            "passed ",
            "passed 64 64 1920 1080 5  A",
            "passed 64 64 1920",
        ] {
            assert!(matches!(found_of(said), Found::Unshown(_)), "{said}");
        }
    }

    /// The trial's process is the helper's and not this one: a video opened here has Media
    /// Foundation's encoder found with this process never asked for one. Passes with a note where
    /// the helper program is not beside the test's.
    #[test]
    #[ignore = "needs a GPU driver's H.264 encoder and the helper program: run on the Windows host"]
    fn the_trial_makes_no_encoder_in_this_process() {
        let platform = Arc::new(reims_vgpu_vulkan::RtPlatform::new());
        let device = crate::entry::run(|| platform.system_default_device().expect("an rt device"));
        let luid = device.host_gpu().luid.expect("the device's adapter");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let encoders = Encoders {
            luid,
            runtime: Arc::clone(&runtime),
            trial: SharedTrial::default(),
        };
        let start = runtime.now();
        encoders.begin(None);
        let deadline = runtime.deadline_in(TRIAL_MOST);
        let (trial, answered) = &*encoders.trial;
        let found = answered.wait_until(&*runtime, deadline, || trial.lock().answer.clone());
        let found = found.expect("the trial's end");
        let took = runtime.elapsed_since(start).as_secs_f64() * 1e3;
        eprintln!("known in {took:.0} ms: {found:?}");
        assert_eq!(reims_vgpu_video::mediafoundation::encoders_made(), 0);
        if trial.lock().work.is_none() {
            eprintln!("not run: no helper program beside the test's");
            return;
        }
        assert!(!found.expect("an encoder").profiles.is_empty());
    }

    /// The devices of an adapter share its trial, and those of another have their own.
    #[test]
    fn an_adapter_is_tried_once_for_its_devices() {
        let trials = Trials::default();
        let first = trials.of([1; 8]);
        assert!(Arc::ptr_eq(&first, &trials.of([1; 8])));
        assert!(!Arc::ptr_eq(&first, &trials.of([2; 8])));
    }

    /// A session is low-latency by its own flag, whatever order its frames come in: an ordinary
    /// one whose frames come in display order codes smaller too
    #[test]
    fn a_low_latency_session_alone_has_the_encoders_fastest() {
        use reims_vgpu_graphics::ops::video::RGFX_VIDEO_ENCODE_REORDERED;
        let of = |flags| {
            speed_of(&RgfxVideoEncodeSettings {
                flags,
                ..Default::default()
            })
        };
        assert_eq!(of(0), Speed::Balanced);
        assert_eq!(of(RGFX_VIDEO_ENCODE_REORDERED), Speed::Balanced);
        assert_eq!(of(RGFX_VIDEO_ENCODE_INTERACTIVE), Speed::Fastest);
        let disposable = RGFX_VIDEO_ENCODE_INTERACTIVE | RGFX_VIDEO_ENCODE_NON_REFERENCE;
        assert_eq!(of(disposable), Speed::Fastest);
    }
}
