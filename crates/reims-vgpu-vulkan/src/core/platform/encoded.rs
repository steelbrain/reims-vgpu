//! [`Encoded`]: what an encoder's `encode` did with one command, recorded it or not, which every
//! caller takes. The blit encoder answers it ([`super::blit::BlitEncoder::encode`]); it names no
//! encoder of its own, so another encoder's commands may answer it too.

/// What an encoder's `encode` did with its command, or a texture's `replace_region` with its
/// bytes: recorded it into the encoder's command buffer, or wrote them into the texture; or did
/// nothing, the platform having refused it (on the rt platform,
/// metal2vulkan-runtime's refusal, a piece it has not built or Metal's own refusal, each counted
/// where it stopped under its kind: `rt-refused-<kind>`, `rt-unbuilt-<piece>`). Every caller
/// takes it, as an ignored one does not compile (the workspace denies `unused_must_use`): each
/// says what a refusal of its command does to it, [`Self::recorded`] where the caller answers
/// it, [`Self::go_on`] where its work goes on as before, as a Metal app's command buffer goes on
/// past a command its device drops, and [`Self::dropped`] where it is the guest's and Metal would
/// have run it.
#[must_use = "say what a refused command does: `recorded()` to answer it, `go_on()` where the \
              work goes on past it"]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Encoded(Answer);

/// What [`Encoded`] says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Answer {
    Recorded,
    Refused,
    Dropped,
}

impl Encoded {
    /// The command was recorded.
    pub const RECORDED: Self = Self(Answer::Recorded);
    /// The platform refused the command, which recorded nothing.
    pub const REFUSED: Self = Self(Answer::Refused);
    /// The platform refused the command, which recorded nothing, for a reason of its own that is
    /// not known to be Metal's: work is missing that Metal may have run. A blit or a compute
    /// encoder answers it; a render encoder's refused draws are [`Self::REFUSED`] whatever the
    /// reason.
    pub const DROPPED: Self = Self(Answer::Dropped);

    /// Whether the command was recorded.
    pub fn recorded(self) -> bool {
        self.0 == Answer::Recorded
    }

    /// Whether the platform refused the command for a reason of its own ([`Self::DROPPED`]).
    pub fn dropped(self) -> bool {
        self.0 == Answer::Dropped
    }

    /// The caller goes on whether its command was recorded or refused, its refusal counted where
    /// the platform stopped it: a render encoder's commands of the guest's, whose command buffer
    /// runs the rest, and the host's whose refusal nothing of the caller's turns on.
    pub fn go_on(self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_says_whether_it_was_recorded() {
        assert!(Encoded::RECORDED.recorded());
        assert!(!Encoded::REFUSED.recorded());
        assert!(!Encoded::DROPPED.recorded());
        let dropped = [Encoded::RECORDED, Encoded::REFUSED, Encoded::DROPPED].map(Encoded::dropped);
        assert_eq!(dropped, [false, false, true]);
    }
}
