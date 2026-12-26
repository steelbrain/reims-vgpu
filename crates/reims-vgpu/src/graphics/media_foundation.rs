//! The reims-graphics device's H.264 encode on Windows where no NVENC encodes it: on the encoder a
//! GPU's driver gives the system through Media Foundation (`reims_vgpu_video::mediafoundation`),
//! beside the VA-API arm's decoders (`super::vaapi`), whose driver there has no encoder the
//! device's frames reach.
//!
//! - **Which hosts have it** is found by trying ([`Encoders::begin`]): once the video opened, a
//!   thread of its own codes a few pictures of ours on the driver's encoder and reads what came
//!   out. The device's making does not wait for it: the check of HEVC Main 10 goes before it, on
//!   the opening thread. It runs once a process and adapter, and each later device there has its
//!   answer. Where the encoder does what a guest asks, its entry is given to the device
//!   ([`Encoders::on_found`]), which adds it to the caps in the region, before a guest's kext reads
//!   them, once, as its kernel starts; where it does not, the host encodes nothing, as before, and
//!   the log says why. A guest restored from a snapshot may ask for a session as the trial runs:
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

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use reims_vgpu_graphics::ops::video::{
    RGFX_VIDEO_ENCODE_INTERACTIVE, RGFX_VIDEO_ENCODE_NON_REFERENCE, RGFX_VIDEO_PICTURE_I,
    RGFX_VIDEO_PICTURE_P, RGFX_VIDEO_RATE_CQP, RgfxVideoEncodeSettings,
};
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE_CAP_INTERACTIVE, RGFX_VIDEO_ENCODE_CAP_REORDERED,
    RgfxVideoCodecCaps, RgfxVideoEncodeCaps,
};
use reims_vgpu_video::codec::encode::{Plane, Profile};
use reims_vgpu_video::core::runtime::{Bell, Runtime, park_for_good};
use reims_vgpu_video::mediafoundation::{Encoder, Layers, Speed, Support, support};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::sync::Mutex;

use super::decode::{GraphicsVideoSession, LaterCodec};
use super::vaapi::settings_of;
use super::video_host::{
    BackendError, EncodeChecks, EncodeFrame, Encoded, FrameSource, HostEncodeSession, HostEncoder,
    Limits, MadeEncoder, SourcePlane, encode_entry, encode_profile, source_format, wire_profile,
};

/// The backend's name in the log lines.
const NAME: &str = "Media Foundation";

/// The longest a session waits for a trial still running: past each deadline of a driver's that
/// gives no picture.
const TRIAL_WAIT: Duration = Duration::from_secs(10);

/// What the trial found so far.
#[derive(Default)]
struct Trial {
    /// Whether a device had it begun ([`Encoders::begin`]).
    begun: bool,
    /// `None` while it runs; then the encoder's, or that the host has none.
    answer: Option<Option<Arc<Support>>>,
    /// Who is told of an encoder found.
    told: Vec<LaterCodec>,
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
    /// The encoder of the adapter of `luid`, tried from [`Self::begin`] on.
    pub(super) fn open(luid: [u8; 8], runtime: &Arc<dyn Runtime>) -> Self {
        static TRIALS: LazyLock<Trials> = LazyLock::new(Trials::default);
        Self {
            luid,
            runtime: Arc::clone(runtime),
            trial: TRIALS.of(luid),
        }
    }

    /// Starts its trial on a thread of the runtime's, where no device of the process has: after
    /// the video's other checks of the driver, which would wait as its encoders are made and end.
    pub(super) fn begin(&self) {
        if std::mem::replace(&mut self.trial.0.lock().begun, true) {
            return;
        }
        let (luid, runtime) = (self.luid, &self.runtime);
        let (clock, answered) = (Arc::clone(runtime), Arc::clone(&self.trial));
        let started = runtime.spawn(
            "reims-vgpu.graphics-video-trial",
            Box::new(move || {
                let Some(_step) = clock.exit_step() else {
                    park_for_good()
                };
                let start = clock.now();
                let found = support(luid, &clock);
                let took = clock.elapsed_since(start).as_secs_f64() * 1e3;
                match &found {
                    Ok(found) => log::info!(
                        "hardware video: {NAME}: H.264 encode on {}: {:?}, {}x{} to {}x{}, {:.1} \
                         ms for a picture of 1920x1080, tried in {took:.0} ms",
                        found.name,
                        found.profiles,
                        found.min_size[0],
                        found.min_size[1],
                        found.max_size[0],
                        found.max_size[1],
                        found.picture.as_secs_f64() * 1e3,
                    ),
                    Err(why) => log::info!(
                        "hardware video: no H.264 encode through {NAME}: {why}; tried in \
                         {took:.0} ms"
                    ),
                }
                answer(&answered, found.ok());
            }),
        );
        if let Err(error) = started {
            log::warn!("hardware video: {NAME}: no thread for the encoder's trial ({error})");
            answer(&self.trial, None);
        }
    }

    /// The encoder's entry and what an encode takes beyond it, where the trial has passed.
    pub(super) fn entry(&self) -> Option<(RgfxVideoCodecCaps, RgfxVideoEncodeCaps)> {
        let trial = self.trial.0.lock();
        trial.answer.as_ref()?.as_deref().map(entry_of)
    }

    /// Has `told` called with the entry once the trial passes, on its thread, or now where it has;
    /// never where the host has no encoder. Whether the trial has not found it to have none.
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

/// Tells `told` of the encoder `trial` found, now or once it has, and answers whether it has or
/// still may ([`Encoders::on_found`]).
fn tell(trial: &Mutex<Trial>, told: LaterCodec) -> bool {
    let mut trial = trial.lock();
    match &trial.answer {
        None => trial.told.push(told),
        Some(Some(found)) => {
            let (codec, encode) = entry_of(found);
            drop(trial);
            told(&codec, &encode);
        }
        Some(None) => return false,
    }
    true
}

/// Gives the trial's answer, and tells who asked of an encoder found.
fn answer(trial: &(Mutex<Trial>, Bell), found: Option<Support>) {
    let found = found.map(Arc::new);
    let told = {
        let mut trial = trial.0.lock();
        trial.answer = Some(found.clone());
        std::mem::take(&mut trial.told)
    };
    trial.1.ring();
    if let Some(found) = found {
        let (codec, encode) = entry_of(&found);
        for told in told {
            told(&codec, &encode);
        }
    }
}

/// The caps entry of an encoder found to do `found`, and what an encode of it takes beyond it.
fn entry_of(found: &Support) -> (RgfxVideoCodecCaps, RgfxVideoEncodeCaps) {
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

    /// Whoever asks of an encoder is told of it once, as it is found or at once where it was, and
    /// hears whether there may be one: no, where the trial has found none.
    #[test]
    fn an_encoder_is_awaited_until_the_trial_finds_none() {
        let support = || Support {
            name: String::new(),
            profiles: vec![Profile::H264Main],
            min_size: [64, 64],
            max_size: [1920, 1200],
            picture: Duration::ZERO,
        };
        let trial = (Mutex::new(Trial::default()), Bell::new());
        let count = Arc::new(Mutex::new(0));
        let ask = || {
            let count = Arc::clone(&count);
            tell(&trial.0, Box::new(move |_, _| *count.lock() += 1))
        };
        assert!(ask());
        assert_eq!(*count.lock(), 0);
        answer(&trial, Some(support()));
        assert_eq!(*count.lock(), 1);
        assert!(ask());
        assert_eq!(*count.lock(), 2);

        let trial = (Mutex::new(Trial::default()), Bell::new());
        assert!(tell(&trial.0, Box::new(|_, _| panic!("found none"))));
        answer(&trial, None);
        assert!(!tell(&trial.0, Box::new(|_, _| panic!("found none"))));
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
