//! [`Refused`]: a snapshot's refusal, with its reason in words.
//!
//! The words are the host's to show its user: a VM that cannot be suspended or resumed says why.
//! A log line cannot carry them there, as the logger writes a kind of line once a process
//! (`reims_vgpu_vulkan::core::logging`), and a user may ask for a suspend many times.

use crate::error::Error;

/// Why a snapshot's quiesce, save, check or load was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    error: Error,
    why: String,
}

impl Refused {
    /// A save's refusal, or its quiesce's, with the reason `why`: writes the error line.
    pub(crate) fn save(error: Error, why: String) -> Refused {
        log::error!(
            target: "reims_vgpu::graphics", kind:% = why;
            "snapshot refused: {why}"
        );
        Refused { error, why }
    }

    /// A load's refusal, with the reason `why`: writes the error line.
    pub(crate) fn load(error: Error, why: String) -> Refused {
        log::error!(
            target: "reims_vgpu::graphics", kind:% = why;
            "snapshot load refused: {why}"
        );
        Refused { error, why }
    }

    /// The refusal of a load the GPU's memory has no room for, which may have some later.
    pub(crate) fn no_memory() -> Refused {
        Refused::load(
            Error::HostResources,
            "this computer has too little graphics memory free to bring the VM back: close what \
             uses the graphics card, such as games, browsers and other VMs, and start the VM again"
                .to_owned(),
        )
    }

    /// The kind of refusal.
    pub fn error(&self) -> Error {
        self.error
    }

    /// The reason, in words.
    pub fn why(&self) -> &str {
        &self.why
    }
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.why)
    }
}

impl std::error::Error for Refused {}

/// A refusal with no words of its own: the error's.
impl From<Error> for Refused {
    fn from(error: Error) -> Refused {
        Refused {
            error,
            why: error.to_string(),
        }
    }
}

/// `answer` with a refusal's kind in place of its reason, for a test to compare.
#[cfg(test)]
pub(crate) fn kind<T>(answer: Result<T, Refused>) -> Result<T, Error> {
    answer.map_err(|refused| refused.error())
}
