//! The log's lines of refused pipeline creates: each names the create's functions as the guest's
//! library does, so the log of a user's VM says which of an app's pipelines the host refused. A
//! VM ended by force writes no counts and no refusal keys, so its log has these lines alone.
//!
//! The first refusal of each class of reason is a warning, as each kind of degradation is
//! (`reims_vgpu_vulkan::core::logging`). Another pipeline refused for a class said before is said
//! at info, [`NAMED_MOST`] of them a process, then one line that no more are named. A pipeline
//! refused again for the same class of reason goes to the logger as a repeat, which it counts.

use std::collections::BTreeSet;

use reims_vgpu_vulkan::core::logging;
use reims_vgpu_vulkan::core::sync::Mutex;

/// The target of the lines, which were the graphics module's.
const LOG_TARGET: &str = "reims_vgpu::graphics";

/// The most refused pipelines a process names past the first of each class of reason.
const NAMED_MOST: usize = 64;

/// The most classes of reason kept, as many as the logger tells apart.
const CLASSES_MOST: usize = 256;

/// How a refusal is said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Say {
    /// The first of its class of reason.
    First,
    /// Of other functions than those its class was said of.
    Another,
    /// The same, once [`NAMED_MOST`] were said.
    NoMore,
    /// Said before, or past those that are said.
    Repeat,
}

/// What was said.
#[derive(Debug, Default)]
struct Said {
    classes: BTreeSet<String>,
    /// Each pipeline said, by its class of reason and its functions.
    pipelines: BTreeSet<(String, String)>,
    /// The pipelines said past the first of their class.
    others: usize,
}

impl Said {
    const fn new() -> Said {
        Said {
            classes: BTreeSet::new(),
            pipelines: BTreeSet::new(),
            others: 0,
        }
    }

    /// How the refusal of the pipeline of `functions`, for a reason of `class`, is said now.
    fn next(&mut self, class: &str, functions: &str) -> Say {
        if !self.classes.contains(class) {
            if self.classes.len() >= CLASSES_MOST {
                return Say::Repeat;
            }
            self.classes.insert(class.to_owned());
            self.pipelines
                .insert((class.to_owned(), functions.to_owned()));
            return Say::First;
        }
        let pipeline = (class.to_owned(), functions.to_owned());
        if self.others > NAMED_MOST || self.pipelines.contains(&pipeline) {
            return Say::Repeat;
        }
        self.others += 1;
        if self.others > NAMED_MOST {
            return Say::NoMore;
        }
        self.pipelines.insert(pipeline);
        Say::Another
    }
}

/// Says in the log that a pipeline create of `functions` was refused for `reason`, which `line`
/// says; `functions` is empty where its message names none.
pub(crate) fn say(reason: &str, functions: &str, line: &str) {
    static SAID: Mutex<Said> = Mutex::new(Said::new());
    let next = SAID.lock().next(logging::class(reason), functions);
    let named = match functions {
        "" => String::new(),
        functions => format!("; by name: {functions}"),
    };
    match next {
        Say::First | Say::Repeat => log::warn!(
            target: LOG_TARGET,
            kind:% = reason;
            "{line}{named}"
        ),
        Say::Another => log::info!(target: LOG_TARGET, "{line}{named}"),
        Say::NoMore => log::info!(
            target: LOG_TARGET,
            "{NAMED_MOST} more pipelines were refused as others were before: no more are named"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each pipeline refused is said once for a class of reason, the first of the class as such,
    /// and a pipeline refused again is a repeat
    #[test]
    fn each_refused_pipeline_is_said_once() {
        let mut said = Said::new();
        assert_eq!(said.next("nil", "kernel a"), Say::First);
        assert_eq!(said.next("nil", "kernel a"), Say::Repeat);
        assert_eq!(said.next("nil", "kernel b"), Say::Another);
        assert_eq!(said.next("nil", "kernel b"), Say::Repeat);
        assert_eq!(said.next("an error", "kernel b"), Say::First);
        assert_eq!(said.next("an error", "kernel a"), Say::Another);
    }

    /// The pipelines said are bounded a process: past them one line says so, and no more come
    /// but the first of another class
    #[test]
    fn the_pipelines_said_are_bounded() {
        let mut said = Said::new();
        assert_eq!(said.next("nil", "kernel"), Say::First);
        for n in 0..NAMED_MOST {
            assert_eq!(said.next("nil", &format!("kernel {n}")), Say::Another);
        }
        assert_eq!(said.next("nil", "kernel x"), Say::NoMore);
        assert_eq!(said.next("nil", "kernel y"), Say::Repeat);
        assert_eq!(said.next("an error", "kernel y"), Say::First);
        assert!(said.pipelines.len() <= NAMED_MOST + 2);
    }
}
