//! A blit of the video arms' on the host's GPU: recorded, committed and waited for, and what became
//! of it where it did not run ([`Unblitted`]), which each arm answers its own way. A session's
//! copies between its staging buffer and its device caches, and its clears of planes
//! (`super::video_host`); a frame's copy into NVENC's input (`super::nvidia`'s `encode::fill`); a
//! picture's or a frame's between VideoToolbox's surface and the guest's (`super::videotoolbox`);
//! and a new scratch's zeros (`super::gather`).

use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::raise::OnFault;

#[cfg(any(target_os = "linux", windows, test))]
use super::video_host::begin;
use super::video_host::ended;

/// Why a blit did not write what it was to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Unblitted {
    /// The platform made no blit encoder (on the rt platform, one metal2vulkan-runtime refuses,
    /// counted under its kind): nothing was committed.
    NoEncoder(String),
    /// Nothing was committed: there is no queue or command buffer, a call raised, or the caller
    /// has no command for what it was to copy.
    Declined(String),
    /// The platform refused a command, which recorded nothing (on the rt platform,
    /// metal2vulkan-runtime's refusal, counted under its kind), so nothing was committed.
    Refused(String),
    /// The blit failed once committed.
    Failed(String),
}

impl std::fmt::Display for Unblitted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoEncoder(why)
            | Self::Declined(why)
            | Self::Refused(why)
            | Self::Failed(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for Unblitted {}

/// The blit encoder a blit's commands go to ([`encode_blits`]).
pub(crate) struct Blits<'a, P: Platform> {
    encoder: P::BlitEncoder,
    /// What a refusal calls the blit.
    what: &'a str,
}

impl<P: Platform> Blits<'_, P> {
    /// Records `command`, which a refusal calls `step`.
    pub(crate) fn one(&self, step: &str, command: BlitCmd<'_, P>) -> Result<(), Unblitted> {
        let what = self.what;
        match self.encoder.encode(OnFault::Return, command) {
            Ok(encoded) if encoded.recorded() => Ok(()),
            Ok(_) => Err(Unblitted::Refused(format!(
                "{what}: {step}: refused by the platform"
            ))),
            Err(raise) => Err(Unblitted::Declined(format!("{what}: {step}: {raise}"))),
        }
    }

    /// The caller has no command for what it was to copy, for the reason `why`.
    pub(crate) fn declined(&self, why: &str) -> Unblitted {
        Unblitted::Declined(format!("{}: {why}", self.what))
    }
}

/// Encodes into `cb` the blit `what`, the commands `record` records, and ends its encoder,
/// whatever became of them. `Err` says why not: `cb` is not to be committed then.
pub(crate) fn encode_blits<P: Platform>(
    cb: &P::CommandBuffer,
    what: &str,
    record: impl FnOnce(&Blits<'_, P>) -> Result<(), Unblitted>,
) -> Result<(), Unblitted> {
    let encoder = match cb.blit_encoder(OnFault::Return) {
        Ok(Some(encoder)) => encoder,
        Ok(None) => return Err(Unblitted::NoEncoder(format!("{what}: no blit encoder"))),
        Err(raise) => {
            let why = format!("{what}: its blit encoder: {raise}");
            return Err(Unblitted::Declined(why));
        }
    };
    let blits = Blits { encoder, what };
    let recorded = record(&blits);
    let end = blits.one("its end", BlitCmd::EndEncoding);
    recorded.and(end)
}

/// Commits `cb`, whose work is `what`, and waits for it.
pub(crate) fn finish<P: Platform>(cb: &P::CommandBuffer, what: &str) -> Result<(), Unblitted> {
    (cb.commit(OnFault::Return))
        .map_err(|raise| Unblitted::Declined(format!("{what}: its commit: {raise}")))?;
    ended::<P>(cb, what).map_err(Unblitted::Failed)
}

/// Runs the blit `what`, the commands `record` records, in a command buffer of its own on `queue`,
/// and waits for it.
#[cfg(any(target_os = "linux", windows, test))]
pub(crate) fn blits<P: Platform>(
    queue: &P::CommandQueue,
    what: &str,
    record: impl FnOnce(&Blits<'_, P>) -> Result<(), Unblitted>,
) -> Result<(), Unblitted> {
    let cb =
        begin::<P>(queue).map_err(|why| Unblitted::Declined(format!("{what}: {why}")))?;
    encode_blits::<P>(&cb, what, record)?;
    finish::<P>(&cb, what)
}
