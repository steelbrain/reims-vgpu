//! A close the person asks for: a display's window closed (its close button, or the keyboard's or
//! the window system's close), or Quit on macOS. Each ends the VM: the window tells the host
//! through its close callback, and the host powers the VM off (QEMU's `reims-graphics-pci`: a
//! shutdown request with the power-off action, which the guest is not asked about). So the window
//! asks first, in a question of the host OS's own over the window ([`QUESTION`], [`DETAIL`]), with
//! two answers: [`CANCEL`], the default, keeps the VM running, and [`TURN_OFF`] tells the host.
//!
//! **When it asks** ([`Asks::request`]): only where the host would hear of the close, while the
//! window lives (the display's release takes the host's callbacks back) and the host gave a close
//! callback (without one a close does nothing). One question is open at a time in the process: a
//! close asked for while one is open adds none. Once the person has chosen Turn Off, a later close
//! tells the host at once, as the VM is ending. Where no question can show ([`Answer::Unshown`]),
//! the close does nothing: a close that cannot ask never turns the VM off. The VM runs on, the
//! next close asks again, and the OS's side logs why.
//!
//! **While the VM is being saved** ([`vm_saving`]: `reims-ctl suspend`, or another save the host
//! asked QEMU for), ending it would lose the save and the VM with it. A close then asks nothing: it
//! says that the VM is being saved and turns off by itself once it is saved, with OK alone
//! ([`Topic::Saving`]). A question already open when the save began tells the host nothing by its
//! Turn Off, and that is said instead. The host is not told either where the person chose Turn Off
//! before the save. A save that fails lets the VM run on, and the next close asks as before.
//!
//! Before the question shows, the window's input lets go as a close's does: every key and button
//! held goes up, the keys going to the guest first. A cancelled close leaves it so: nothing held
//! in the guest, as after a loss of the keyboard. A window holding the keyboard's grab (on Linux
//! and Windows, `crate::grab`) keeps it, so after a cancel the input goes on as before.
//!
//! The question is asked and answered on the thread the windows run on (the main thread on macOS,
//! the library's `reims-vgpu.ui` on Linux and Windows), which keeps the process's [`Asks`]. On
//! Linux and Windows a dialog of the OS's own shows it on a thread of its own, so that thread runs
//! on while it is up (`native/sdl_thread/dialog.rs`).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// The question, the dialog's title (an alert's message on macOS).
pub(crate) const QUESTION: &str = "Turn off the VM?";

/// What the question says the close does: the host powers the VM off with no word to the guest.
pub(crate) const DETAIL: &str =
    "The VM turns off at once, as if its power were cut.\nUnsaved work in it is lost.";

/// The answer that tells the host.
pub(crate) const TURN_OFF: &str = "Turn Off";

/// The answer that keeps the VM running, the default.
pub(crate) const CANCEL: &str = "Cancel";

/// What a close says while the VM is being saved, the dialog's title.
pub(crate) const SAVING: &str = "The VM is being saved";

/// What happens then with no word from the person.
pub(crate) const SAVING_DETAIL: &str =
    "It turns off by itself once it is saved.\nWhat is open in it is kept.";

/// The one button while the VM is being saved, which answers [`Answer::Cancel`].
pub(crate) const OK: &str = "OK";

/// What a close puts to the person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Topic {
    /// Whether to turn the VM off: Cancel, the default, or Turn Off.
    TurnOff,
    /// That the VM is being saved: OK alone, which changes nothing.
    Saving,
}

impl Topic {
    /// Its title.
    pub(crate) fn title(self) -> &'static str {
        match self {
            Topic::TurnOff => QUESTION,
            Topic::Saving => SAVING,
        }
    }

    /// What it says under the title.
    pub(crate) fn detail(self) -> &'static str {
        match self {
            Topic::TurnOff => DETAIL,
            Topic::Saving => SAVING_DETAIL,
        }
    }

    /// The label of its default button, which answers [`Answer::Cancel`].
    pub(crate) fn keep(self) -> &'static str {
        match self {
            Topic::TurnOff => CANCEL,
            Topic::Saving => OK,
        }
    }

    /// Whether it has the Turn Off button.
    pub(crate) fn turns_off(self) -> bool {
        self == Topic::TurnOff
    }
}

/// Whether the VM is being saved ([`vm_saving`]).
static VM_SAVING: AtomicBool = AtomicBool::new(false);

/// The VM's save begins (`saving`), or has failed or ended with the VM running on: from any thread.
/// What a close does follows it (the module doc).
pub fn vm_saving(saving: bool) {
    VM_SAVING.store(saving, Ordering::Release);
}

/// What a close puts to the person now.
pub(crate) fn topic() -> Topic {
    if VM_SAVING.load(Ordering::Acquire) {
        Topic::Saving
    } else {
        Topic::TurnOff
    }
}

/// What a close the person asked for does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Nothing: the host would not hear of it, or a question is already open.
    Nothing,
    /// The person is asked, or told of the save ([`topic`]); the answer comes to
    /// [`Asks::answered`].
    Ask,
    /// The host is told: the person chose Turn Off.
    Tell,
}

/// The person's answer to the question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// Turn Off: the host is told.
    TurnOff,
    /// Cancel, or the question dismissed: nothing happens.
    Cancel,
    /// No question could show: nothing happens, as for Cancel, and the OS's side logs why.
    Unshown,
}

/// The process's questions: whether one is open, and whether the person has chosen Turn Off.
#[derive(Debug, Default)]
pub(crate) struct Asks {
    /// A question is open.
    open: bool,
    /// The person chose Turn Off: the VM is ending.
    ending: bool,
}

impl Asks {
    /// What a close the person asked for does, where `host_hears` says whether the host would
    /// hear of it, on `topic` (the module doc). An [`Step::Ask`] opens the question.
    pub(crate) fn request(&mut self, host_hears: bool, topic: Topic) -> Step {
        if !host_hears {
            Step::Nothing
        } else if self.ending && topic.turns_off() {
            Step::Tell
        } else if self.open {
            Step::Nothing
        } else {
            self.open = true;
            Step::Ask
        }
    }

    /// The person answered the open question, with `topic` what a close would put to them now:
    /// Turn Off tells the host, but where the VM is being saved by then, which the person is told
    /// instead ([`Step::Ask`]); any other answer does nothing.
    pub(crate) fn answered(&mut self, answer: Answer, topic: Topic) -> Step {
        self.open = false;
        if answer != Answer::TurnOff {
            return Step::Nothing;
        }
        self.ending |= topic.turns_off();
        self.request(true, topic)
    }
}

thread_local! {
    /// The process's questions, on the thread the windows run on (the module doc).
    static ASKS: RefCell<Asks> = RefCell::new(Asks::default());
}

/// What a close the person asked for does ([`Asks::request`]), on the windows' thread.
pub(crate) fn request(host_hears: bool) -> Step {
    ASKS.with(|asks| asks.borrow_mut().request(host_hears, topic()))
}

/// The person answered the question ([`Asks::answered`]), on the windows' thread: what follows.
/// The answer is logged.
pub(crate) fn answered(answer: Answer) -> Step {
    let next = ASKS.with(|asks| asks.borrow_mut().answered(answer, topic()));
    let said = match (answer, next) {
        (Answer::TurnOff, Step::Tell) => "the person chose Turn Off: the host turns the VM off",
        (Answer::TurnOff, _) => {
            "the person chose Turn Off while the VM is being saved: the host is not told"
        }
        (Answer::Cancel, _) => "the close is cancelled, or its window ended: the host is not told",
        (Answer::Unshown, _) => "no question showed: the host is not told, and the VM runs on",
    };
    log::info!(target: "reims_vgpu_window", "{said}");
    next
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A close asks only where the host would hear of it, and while a question is open another
    /// close asks nothing
    #[test]
    fn a_close_asks_only_where_the_host_would_hear_of_it() {
        let mut asks = Asks::default();
        assert_eq!(asks.request(false, Topic::TurnOff), Step::Nothing);
        assert_eq!(asks.request(true, Topic::TurnOff), Step::Ask);
        assert_eq!(asks.request(true, Topic::TurnOff), Step::Nothing);
        assert_eq!(asks.request(false, Topic::TurnOff), Step::Nothing);
    }

    /// Cancel, or a question that could not show, tells the host nothing, and the next close asks
    /// again; Turn Off tells the host, and a later close tells it at once
    #[test]
    fn only_turn_off_tells_the_host() {
        let mut asks = Asks::default();
        assert_eq!(asks.request(true, Topic::TurnOff), Step::Ask);
        assert_eq!(asks.answered(Answer::Cancel, Topic::TurnOff), Step::Nothing);
        assert_eq!(asks.request(true, Topic::TurnOff), Step::Ask);
        assert_eq!(asks.answered(Answer::TurnOff, Topic::TurnOff), Step::Tell);
        assert_eq!(asks.request(true, Topic::TurnOff), Step::Tell);
        assert_eq!(asks.request(false, Topic::TurnOff), Step::Nothing);

        let mut unshown = Asks::default();
        assert_eq!(unshown.request(true, Topic::TurnOff), Step::Ask);
        assert_eq!(
            unshown.answered(Answer::Unshown, Topic::TurnOff),
            Step::Nothing
        );
        assert_eq!(unshown.request(true, Topic::TurnOff), Step::Ask);
    }

    /// While the VM is being saved nothing tells the host: a close says so, a Turn Off asked
    /// before the save says so too, and a Turn Off already chosen ends nothing. A save that
    /// failed leaves the next close to ask again
    #[test]
    fn a_save_under_way_is_never_ended() {
        let mut asks = Asks::default();
        assert_eq!(asks.request(true, Topic::Saving), Step::Ask);
        assert_eq!(asks.request(true, Topic::Saving), Step::Nothing);
        assert_eq!(asks.answered(Answer::Cancel, Topic::Saving), Step::Nothing);

        assert_eq!(asks.request(true, Topic::TurnOff), Step::Ask);
        assert_eq!(asks.answered(Answer::TurnOff, Topic::Saving), Step::Ask);
        assert_eq!(asks.answered(Answer::Cancel, Topic::TurnOff), Step::Nothing);
        assert_eq!(asks.request(true, Topic::TurnOff), Step::Ask);

        assert_eq!(asks.answered(Answer::TurnOff, Topic::TurnOff), Step::Tell);
        assert_eq!(asks.request(true, Topic::Saving), Step::Ask);
    }

    /// What a close puts to the person follows the save: Turn Off only while the VM is not being
    /// saved
    #[test]
    fn a_close_says_the_vm_is_being_saved() {
        assert_eq!(topic(), Topic::TurnOff);
        assert_eq!((topic().title(), topic().keep()), (QUESTION, CANCEL));
        vm_saving(true);
        assert_eq!(topic(), Topic::Saving);
        assert!(!topic().turns_off());
        assert_eq!(
            (topic().title(), topic().detail(), topic().keep()),
            (
                "The VM is being saved",
                "It turns off by itself once it is saved.\nWhat is open in it is kept.",
                "OK"
            )
        );
        vm_saving(false);
        assert_eq!(topic(), Topic::TurnOff);
    }
}
