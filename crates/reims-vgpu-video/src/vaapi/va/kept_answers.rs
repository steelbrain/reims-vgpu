//! What our checks of a driver found, kept in a file for the next start ([`Display::keep_answers_in`]):
//! what it decodes of HEVC Main 10 (`super::main10_check`) and whose QP it codes an HEVC P picture
//! at (`super::encoder`'s `picture_qp`). A driver's answer stays the same until the driver, the GPU
//! or the kernel changes, so it is checked once for each, and a later start asks the GPU for no
//! work of its video engine's.
//!
//! That is more than time saved. radeonsi's VCN hangs at the first picture of an encode session
//! where the session it ran last is closed (docs/video/bugs.md, U27), and a check leaves just that
//! behind: its decoder closed, or the first pictures of an encode session of its own. **Seen**
//! twice, in VMs brought back from a suspend, whose guest had decoded nothing before its first
//! encoder: the check of Main 10 was the last that the engine had run, and the check of the QP
//! hung. With the answers kept neither runs, and a guest's first encode session is the first the
//! engine runs for the process, which none was seen to hang at.
//!
//! **Left**: the first start after one of those changes, whose checks run as before.
//!
//! The file holds its format, the key of the checks of decodes into targets
//! (`super::target_check`), and a line an answer. One missing, unreadable, or of another format or
//! key keeps nothing: the check runs, and the file is written anew. No check is asked for twice
//! where two starts write at once: at worst an answer is lost, and found again.

use std::path::Path;

use super::display::Display;
use super::target_check::{key, replace};
use crate::core::sync::Mutex;

/// The file's first line: its format, and the checks' own version. A change of either check, or of
/// what follows from its answer, raises it.
const HEADER: &str = "reims-vgpu va answers 1";

/// The name of the file, beside the one of the checks of decodes into targets.
const NAME: &str = "va-answers";

/// One write of the file at a time in the process.
static WRITING: Mutex<()> = Mutex::new(());

/// A check's answer, as a file keeps it.
pub(crate) trait Answer: Copy + PartialEq + 'static {
    /// The check's name.
    const CHECK: &'static str;
    /// Each answer, by its name.
    const ANSWERS: &'static [(&'static str, Self)];
}

impl Display {
    /// Keeps what the checks of the driver find in a file beside `targets`, the file of the checks
    /// of decodes into targets, and takes what an earlier start kept there (module docs).
    pub fn keep_answers_in(&self, targets: &Path) {
        let _ = self.answers_file().set(targets.with_file_name(NAME));
    }

    /// The answer kept for this driver, else `check`'s, which is kept where it ran to its end.
    pub(crate) fn kept_or<T: Answer>(&self, check: impl FnOnce() -> Option<T>) -> Option<T> {
        let Some(file) = self.answers_file().get() else {
            return check();
        };
        let key = key(self);
        if let Some((name, answer)) = read(file, &key).and_then(|text| find::<T>(&text)) {
            log::info!(
                "VA-API at {}: the check {} found {name} in an earlier start",
                self.path(),
                T::CHECK
            );
            return Some(answer);
        }
        let answer = check()?;
        if let Err(e) = keep(file, &key, answer) {
            log::info!(
                "VA-API at {}: the check {} was not kept at {} ({e}): the next start checks again",
                self.path(),
                T::CHECK,
                file.display()
            );
        }
        Some(answer)
    }
}

/// The lines of `file` below its key; `None` where it is missing, unreadable, or of another format
/// or key.
fn read(file: &Path, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    let rest = text.strip_prefix(HEADER)?.strip_prefix("\nkey ")?;
    Some(rest.strip_prefix(key)?.strip_prefix('\n')?.to_owned())
}

/// The answer of `T`'s check in `lines`, with its name.
fn find<T: Answer>(lines: &str) -> Option<(&'static str, T)> {
    let kept = lines
        .lines()
        .find_map(|line| line.strip_prefix(T::CHECK)?.strip_prefix(' '))?;
    T::ANSWERS.iter().find(|(name, _)| *name == kept).copied()
}

/// Keeps `answer` in `file` under `key`, beside the other checks' there.
fn keep<T: Answer>(file: &Path, key: &str, answer: T) -> std::io::Result<()> {
    let _one = WRITING.lock();
    let mut text = format!("{HEADER}\nkey {key}\n");
    let others = read(file, key).unwrap_or_default();
    for line in others.lines() {
        if line.split(' ').next() != Some(T::CHECK) {
            text += line;
            text.push('\n');
        }
    }
    if let Some((name, _)) = T::ANSWERS.iter().find(|(_, a)| *a == answer) {
        text += &format!("{} {name}\n", T::CHECK);
    }
    replace(file, &text)
}

#[cfg(test)]
#[cfg(unix)]
mod tests;
