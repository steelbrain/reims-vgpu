//! [`Encoded`]: what an encoder's `encode` did with one command, recorded it or not, which every
//! caller takes. The blit encoder answers it ([`super::blit::BlitEncoder::encode`]); it names no
//! encoder of its own, so another encoder's commands may answer it too.

use super::types::NilDefault;

/// What an encoder's `encode` did with its command: recorded it into the encoder's command
/// buffer, or recorded nothing, the platform having refused it (on the rt platform,
/// metal2vulkan-runtime's refusal, a piece it has not built or Metal's own refusal, each counted
/// where it stopped under its kind: `rt-refused-<kind>`, `rt-unbuilt-<piece>`). Every caller
/// takes it, as an ignored one does not compile (the workspace denies `unused_must_use`): each
/// says what a refusal of its command does to it, [`Self::recorded`] where the caller answers
/// it, [`Self::go_on`] where its work goes on as before, as a Metal app's command buffer goes on
/// past a command its device drops.
#[must_use = "say what a refused command does: `recorded()` to answer it, `go_on()` where the \
              work goes on past it"]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Encoded(bool);

impl Encoded {
    /// The command was recorded.
    pub const RECORDED: Self = Self(true);
    /// The platform refused the command, which recorded nothing.
    pub const REFUSED: Self = Self(false);

    /// Whether the command was recorded.
    pub fn recorded(self) -> bool {
        self.0
    }

    /// The caller goes on whether its command was recorded or refused, its refusal counted where
    /// the platform stopped it: the guest's own commands, whose command buffer runs the rest, and
    /// the host's whose refusal nothing of the caller's turns on.
    pub fn go_on(self) {}
}

/// A command sent to a nil encoder records nothing.
impl NilDefault for Encoded {
    fn nil_default() -> Self {
        Self::REFUSED
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_sent_to_nil_records_nothing() {
        assert!(!<Encoded as NilDefault>::nil_default().recorded());
        assert!(Encoded::RECORDED.recorded());
        assert!(!Encoded::REFUSED.recorded());
    }
}
