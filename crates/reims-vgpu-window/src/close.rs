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
//! before the save, as the host drops a close it hears of once the save runs. A save that fails
//! lets the VM run on, and the next close asks as before, also where Turn Off was chosen before.
//!
//! **Once the GPU's device is lost** ([`gpu_lost`]), which nothing makes again, the windows keep the
//! frame they show while the VM runs on, which looks like a guest that hangs. So the loss is told in
//! the same dialog, once a window and with no close asked for: that the picture stands still, what
//! shuts the guest down properly, and Turn Off beside the default, which keeps the VM running
//! ([`Topic::GpuLost`]). A later close says the same. The window's title says it too
//! ([`title_note`]), and a line on stderr (`crate::told`). While the VM is being saved the loss
//! asks nothing.
//!
//! **While the VM waits for room on the host's disk** ([`vm_disk_full`]: QEMU stops a VM whose write
//! finds the disk full, and holds the write), the window keeps its frame too, and ending the VM
//! would lose what it holds. So that is told as a loss of the GPU is, in the title and in the
//! dialog, each time the VM stops for it: Resume, the default, in the place of Cancel, has the host
//! run the VM again, and Turn Off is beside it ([`Topic::DiskFull`]). Where there is still no room
//! the VM stops again and the dialog comes back; a dialog dismissed answers its default, so it goes
//! only with the VM running or turned off. A lost GPU and a save are told before it.
//!
//! **Once the hypervisor gave up on the VM** ([`vm_failed`]: QEMU stops a VM whose vCPU it cannot run
//! on, and nothing resumes it), the window keeps its frame too. That is told the same way, in the
//! title and in the dialog, with what is left to do: Turn Off, beside the default that leaves the
//! window as it is ([`Topic::Failed`]). A save is told before it, and it before a lost GPU, whose
//! words say that the VM runs on.
//!
//! **Where Turn Off does not end the VM** within [`ENDS_WITHIN`], as where the host waits for the GPU
//! at the guest's restart, or for a disk that went away, the window stands as if nothing had been
//! chosen. The next close says so then, and what ends the VM at once ([`Topic::TurningOff`]). The
//! host was told already, so its OK does nothing more.
//!
//! **The title's other words** ([`title_note`]): that the VM is being saved, that it stands still until
//! this computer's disk answers ([`vm_disk_waits`]), and that the guest's restart waits for the GPU
//! ([`vm_resetting`]); and in the title of a window that has had no surface
//! for some seconds, that its picture stands still and it tries again ([`window_note`]). None asks
//! anything.
//!
//! Before the question shows, the window's input lets go as a close's does: every key and button
//! held goes up, the keys going to the guest first. A cancelled close leaves it so: nothing held
//! in the guest, as after a loss of the keyboard. A window holding the keyboard's grab (on Linux
//! and Windows, `crate::grab`) keeps it, so after a cancel the input goes on as before.
//!
//! **While a display's next frame waits** for some seconds ([`crate::Window::await_frame`]: the work
//! that draws it is not done, a program for the GPU still being built, say), its window's title says
//! that alone ([`window_note`]): it most often ends by itself, so nothing is asked.
//!
//! **While the VM or its picture stands**, for whatever the title then says of the VM ([`still`]) or
//! of the window itself, the windows hold neither the keyboard nor a game's pointer, whatever
//! the person answers.
//! A guest that answers nothing would keep the host's Alt+Tab and Super from the person, and in full
//! screen, with no title and nothing else to click, the whole computer would seem to hang. Both are
//! held again once the VM runs on.
//!
//! The question is asked and answered on the thread the windows run on (the main thread on macOS,
//! the library's `reims-vgpu.ui` on Linux and Windows), which keeps the process's [`Asks`]. On
//! Linux and Windows a dialog of the OS's own shows it on a thread of its own, so that thread runs
//! on while it is up (`native/sdl_thread/dialog.rs`).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::MonoTime;

use crate::native::now;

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

/// What the loss of the GPU's device says, the dialog's title.
pub(crate) const GPU_LOST: &str = "The GPU has stopped";

/// What the person can do then.
pub(crate) const GPU_LOST_DETAIL: &str = "The picture stands still, but the VM runs on.\nreims-ctl stop shuts macOS down; start the VM \
     again to get the picture back.\nTurn Off cuts its power: unsaved work in it is lost.";

/// The answer that keeps the VM running then, the default.
pub(crate) const KEEP_RUNNING: &str = "Keep Running";

/// What a VM stopped for want of room on the host's disk says, the dialog's title.
pub(crate) const DISK_FULL: &str = "This computer's disk is full";

/// What the person can do then.
pub(crate) const DISK_FULL_DETAIL: &str = "The VM waits, and nothing in it is lost.\nFree some space, then choose Resume.\nTurn Off cuts its \
     power: unsaved work in it is lost.";

/// The answer that has the host run the VM again, the default.
pub(crate) const RESUME: &str = "Resume";

/// What a VM the hypervisor gave up on says, the dialog's title.
pub(crate) const FAILED: &str = "The VM has stopped";

/// What the person can do then.
pub(crate) const FAILED_DETAIL: &str = "This computer's hypervisor could not go on with it.\n\
     Turn it off, then start it again. Unsaved work in it is lost.";

/// The answer that leaves the window as it is then, the default.
pub(crate) const NOT_NOW: &str = "Not Now";

/// What a close says where Turn Off has not ended the VM, the dialog's title.
pub(crate) const TURNING_OFF: &str = "The VM is still turning off";

/// What happens then with no word from the person, and what ends the VM at once.
pub(crate) const TURNING_OFF_DETAIL: &str = "This computer has not finished what the VM waits for.\n\
     reims-ctl stop --force with the VM's name ends it at once.";

/// How long after Turn Off the VM ends as a rule: a close later than that says that it has not
/// ([`Topic::TurningOff`]).
const ENDS_WITHIN: Duration = Duration::from_secs(10);

/// What the title says after the window's own while the VM is being saved.
const SAVING_NOTE: &str = " - being saved";

/// What the title says after the window's own once the hypervisor gave up on the VM.
const FAILED_NOTE: &str = " - the VM has stopped";

/// What the title says after the window's own while it has no surface to show the picture on and
/// asks for one (`crate::present`).
const GONE_NOTE: &str = " - the picture stands still, trying again";

/// What the title says after the window's own while the guest's restart waits for the GPU.
const RESETTING_NOTE: &str = " - restarting, waiting for the GPU";

/// What the title says after the window's own while the VM waits for room on the host's disk.
const DISK_FULL_NOTE: &str = " - the disk is full, the VM waits";

/// What the title says after the window's own while the VM waits for the host's disk to answer.
const DISK_WAITS_NOTE: &str = " - this computer's disk does not answer, the VM waits";

/// What the title says after the window's own once the GPU's device is lost, in ASCII as every
/// suffix of it (`crate::grab::held_suffix`).
const LOST_NOTE: &str = " - the GPU has stopped, the VM runs on";

/// What a window's title says after its own while its display's next frame waits
/// ([`crate::Window::await_frame`]).
const FRAME_NOTE: &str = " - the next frame is not ready yet";

/// What a close puts to the person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Topic {
    /// Whether to turn the VM off: Cancel, the default, or Turn Off.
    TurnOff,
    /// That the VM is being saved: OK alone, which changes nothing.
    Saving,
    /// That the GPU's device is lost: Keep Running, the default, or Turn Off.
    GpuLost,
    /// That the VM waits for room on the host's disk: Resume, the default, or Turn Off.
    DiskFull,
    /// That the hypervisor gave up on the VM: Not Now, the default, or Turn Off.
    Failed,
    /// That the VM has not ended yet after Turn Off: OK alone, which changes nothing.
    TurningOff,
}

impl Topic {
    /// Its title.
    pub(crate) fn title(self) -> &'static str {
        match self {
            Topic::TurnOff => QUESTION,
            Topic::Saving => SAVING,
            Topic::GpuLost => GPU_LOST,
            Topic::DiskFull => DISK_FULL,
            Topic::Failed => FAILED,
            Topic::TurningOff => TURNING_OFF,
        }
    }

    /// What it says under the title.
    pub(crate) fn detail(self) -> &'static str {
        match self {
            Topic::TurnOff => DETAIL,
            Topic::Saving => SAVING_DETAIL,
            Topic::GpuLost => GPU_LOST_DETAIL,
            Topic::DiskFull => DISK_FULL_DETAIL,
            Topic::Failed => FAILED_DETAIL,
            Topic::TurningOff => TURNING_OFF_DETAIL,
        }
    }

    /// The label of its default button, which answers [`Answer::Cancel`].
    pub(crate) fn keep(self) -> &'static str {
        match self {
            Topic::TurnOff => CANCEL,
            Topic::Saving | Topic::TurningOff => OK,
            Topic::GpuLost => KEEP_RUNNING,
            Topic::DiskFull => RESUME,
            Topic::Failed => NOT_NOW,
        }
    }

    /// Whether it has the Turn Off button.
    pub(crate) fn turns_off(self) -> bool {
        !matches!(self, Topic::Saving | Topic::TurningOff)
    }
}

/// Whether the VM is being saved ([`vm_saving`]).
static VM_SAVING: AtomicBool = AtomicBool::new(false);

/// Whether a save began since the windows' thread last looked ([`forget_turn_off`]).
static SAVE_BEGAN: AtomicBool = AtomicBool::new(false);

/// The VM's save begins (`saving`), or has failed or ended with the VM running on: from any thread.
/// What a close does follows it (the module doc).
pub fn vm_saving(saving: bool) {
    VM_SAVING.store(saving, Ordering::Release);
    if saving {
        SAVE_BEGAN.store(true, Ordering::Release);
    }
}

/// Forgets a Turn Off chosen before a save that has begun since, which did not end the VM. Run
/// before [`topic`] is read: a save that begins later is seen there, or by the next run.
fn forget_turn_off(asks: &mut Asks) {
    if SAVE_BEGAN.swap(false, Ordering::AcqRel) {
        asks.told = None;
        LATE.store(false, Ordering::Release);
    }
}

/// Whether the GPU's device is lost ([`gpu_lost`]): the process has one, which every window draws
/// with.
static LOST: AtomicBool = AtomicBool::new(false);

/// The GPU's device of a window that showed frames is lost, on the windows' thread: what its window
/// does, as for a close, where `host_hears` says whether the host would hear of one: the person is
/// told ([`Step::Ask`], of [`Topic::GpuLost`]), or nothing where the host would not hear of Turn
/// Off, a question is open already, the VM is being saved, or the person has turned it off.
pub(crate) fn gpu_lost(host_hears: bool) -> Step {
    LOST.store(true, Ordering::Release);
    if topic() == Topic::Saving {
        return Step::Nothing;
    }
    match request(host_hears) {
        Step::Tell => Step::Nothing,
        step => step,
    }
}

/// Whether the VM waits for room on the host's disk ([`vm_disk_full`]).
static NO_ROOM: AtomicBool = AtomicBool::new(false);

/// Whether the hypervisor gave up on the VM ([`vm_failed`]).
static GAVE_UP: AtomicBool = AtomicBool::new(false);

/// Whether the guest's restart waits for the GPU ([`vm_resetting`]).
static RESETTING: AtomicBool = AtomicBool::new(false);

/// Whether the VM has not ended [`ENDS_WITHIN`] after Turn Off, as the last close found.
static LATE: AtomicBool = AtomicBool::new(false);

/// The hypervisor could not go on with the VM and stopped it (`failed`), or the VM runs again, as
/// after a reset the host asked for: from any thread. The windows are told after it, each by
/// [`crate::Window::standing_changed`].
pub fn vm_failed(failed: bool) {
    GAVE_UP.store(failed, Ordering::Release);
}

/// The guest's restart waits for the GPU to end the work from before it (`resetting`), or has waited
/// it out: from any thread. The windows are told after it, each by
/// [`crate::Window::standing_changed`].
pub fn vm_resetting(resetting: bool) {
    RESETTING.store(resetting, Ordering::Release);
}

/// The host stopped the VM as its disk is full (`full`), or the VM runs again: from any thread. The
/// windows are told after it, each by [`crate::Window::standing_changed`].
pub fn vm_disk_full(full: bool) {
    NO_ROOM.store(full, Ordering::Release);
}

/// Whether the VM waits for the host's disk to answer ([`vm_disk_waits`]).
static NO_ANSWER: AtomicBool = AtomicBool::new(false);

/// The host has the VM stand still as its disk does not answer (`waits`), or the VM runs again: from
/// any thread. The windows are told after it, each by [`crate::Window::standing_changed`]. It runs
/// again by itself, so the title alone says so.
pub fn vm_disk_waits(waits: bool) {
    NO_ANSWER.store(waits, Ordering::Release);
}

/// Whether the VM is stopped for something the person is told with no close asked for: want of room
/// on the host's disk, or a hypervisor that gave up on it.
pub(crate) fn stands() -> bool {
    matches!(topic(), Topic::DiskFull | Topic::Failed)
}

/// Why the VM stands may have changed, on the windows' thread: what a window does, as for a close
/// ([`gpu_lost`]): the person is told while the VM is stopped ([`stands`]; [`Step::Ask`], of
/// [`Topic::DiskFull`] or [`Topic::Failed`]).
pub(crate) fn standing_changed(host_hears: bool) -> Step {
    if !stands() {
        return Step::Nothing;
    }
    match request(host_hears) {
        Step::Tell => Step::Nothing,
        step => step,
    }
}

/// Whether the VM stands, or its picture does, for all the host has told, which the title then says
/// ([`title_note`]): the windows then hold neither the keyboard nor a game's pointer (the module
/// doc).
pub(crate) fn still() -> bool {
    !title_note().is_empty()
}

/// What the title says after the window's own while the VM stands, or its picture does: nothing
/// else.
pub fn title_note() -> &'static str {
    if VM_SAVING.load(Ordering::Acquire) {
        SAVING_NOTE
    } else if GAVE_UP.load(Ordering::Acquire) {
        FAILED_NOTE
    } else if LOST.load(Ordering::Acquire) {
        LOST_NOTE
    } else if NO_ROOM.load(Ordering::Acquire) {
        DISK_FULL_NOTE
    } else if NO_ANSWER.load(Ordering::Acquire) {
        DISK_WAITS_NOTE
    } else if RESETTING.load(Ordering::Acquire) {
        RESETTING_NOTE
    } else {
        ""
    }
}

/// What a window's title says after its own: [`title_note`], and where nothing is told of the whole
/// VM, that its own picture is `gone` for now, or that the display's next frame waits
/// (`frame_waits`).
pub(crate) fn window_note(gone: bool, frame_waits: bool) -> &'static str {
    match title_note() {
        "" if gone => GONE_NOTE,
        "" if frame_waits => FRAME_NOTE,
        note => note,
    }
}

/// What a close puts to the person now.
pub(crate) fn topic() -> Topic {
    if VM_SAVING.load(Ordering::Acquire) {
        Topic::Saving
    } else if LATE.load(Ordering::Acquire) {
        Topic::TurningOff
    } else if GAVE_UP.load(Ordering::Acquire) {
        Topic::Failed
    } else if LOST.load(Ordering::Acquire) {
        Topic::GpuLost
    } else if NO_ROOM.load(Ordering::Acquire) {
        Topic::DiskFull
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
    /// The host is told to run the VM again: the person chose Resume.
    Resume,
}

/// The person's answer to the question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// Turn Off: the host is told.
    TurnOff,
    /// The default ([`Topic::keep`]), or the question dismissed: nothing happens, but where the VM
    /// waits for room on the host's disk, whose default is Resume.
    Cancel,
    /// No question could show: nothing happens, as for Cancel, and the OS's side logs why.
    Unshown,
}

/// The process's questions: whether one is open, and whether the person has chosen Turn Off.
#[derive(Debug, Default)]
pub(crate) struct Asks {
    /// A question is open.
    open: bool,
    /// When the person chose Turn Off: the VM is ending.
    told: Option<MonoTime>,
}

impl Asks {
    /// What a close the person asked for does, where `host_hears` says whether the host would
    /// hear of it, on `topic` (the module doc). An [`Step::Ask`] opens the question.
    pub(crate) fn request(&mut self, host_hears: bool, topic: Topic) -> Step {
        if !host_hears {
            Step::Nothing
        } else if self.told.is_some() && topic.turns_off() {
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
    /// instead ([`Step::Ask`]); the default has the host run a VM that waits for room on its disk;
    /// any other answer does nothing.
    pub(crate) fn answered(&mut self, answer: Answer, topic: Topic) -> Step {
        self.open = false;
        if answer == Answer::Cancel && topic == Topic::DiskFull {
            return Step::Resume;
        }
        if answer != Answer::TurnOff {
            return Step::Nothing;
        }
        if topic.turns_off() && self.told.is_none() {
            self.told = Some(now());
        }
        self.request(true, topic)
    }

    /// Whether the VM has not ended [`ENDS_WITHIN`] after Turn Off, at `now`.
    fn late(&self, now: MonoTime) -> bool {
        (self.told).is_some_and(|told| now.saturating_duration_since(told) >= ENDS_WITHIN)
    }
}

thread_local! {
    /// The process's questions, on the thread the windows run on (the module doc).
    static ASKS: RefCell<Asks> = RefCell::new(Asks::default());
}

/// What a close the person asked for does ([`Asks::request`]), on the windows' thread.
pub(crate) fn request(host_hears: bool) -> Step {
    ASKS.with_borrow_mut(|asks| {
        forget_turn_off(asks);
        LATE.store(asks.late(now()), Ordering::Release);
        asks.request(host_hears, topic())
    })
}

/// The person answered the question ([`Asks::answered`]), on the windows' thread: what follows.
/// The answer is logged.
pub(crate) fn answered(answer: Answer) -> Step {
    let next = ASKS.with_borrow_mut(|asks| {
        forget_turn_off(asks);
        asks.answered(answer, topic())
    });
    let said = match (answer, next) {
        (Answer::TurnOff, Step::Tell) => "the person chose Turn Off: the host turns the VM off",
        (Answer::TurnOff, _) => {
            "the person chose Turn Off while the VM is being saved: the host is not told"
        }
        (Answer::Cancel, Step::Resume) => "the person chose Resume: the host runs the VM again",
        (Answer::Cancel, _) => "the close is cancelled, or its window ended: the host is not told",
        (Answer::Unshown, _) => "no question showed: the host is not told, and the VM runs on",
    };
    log::info!("{said}");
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

    /// A Turn Off chosen just before a save, which the host drops as the save runs, is forgotten
    /// once the save began: where the save fails, the next close asks before it ends the VM
    #[test]
    fn a_failed_save_forgets_the_turn_off_chosen_before_it() {
        assert_eq!(request(true), Step::Ask);
        assert_eq!(answered(Answer::TurnOff), Step::Tell);
        assert!(!still());
        vm_saving(true);
        assert!(still());
        vm_saving(false);
        assert!(!still());
        assert_eq!(request(true), Step::Ask);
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

    /// The loss of the GPU's device is told as it comes, with no close: Keep Running, the default,
    /// tells the host nothing, and Turn Off tells it. A question open already, a host that would
    /// not hear of it and a VM being saved are asked nothing; the title and the next close say it
    /// whatever was asked
    #[test]
    fn a_lost_gpu_is_told_with_keep_running_the_default() {
        assert_eq!(window_note(false, true), FRAME_NOTE);
        vm_saving(true);
        assert_eq!(gpu_lost(true), Step::Nothing, "the save goes on");
        vm_saving(false);
        assert!(title_note().is_ascii() && title_note().contains("GPU has stopped"));
        assert_eq!(
            window_note(false, true),
            LOST_NOTE,
            "the whole VM's comes first"
        );
        assert!(still());
        assert_eq!(gpu_lost(false), Step::Nothing);
        assert_eq!(topic(), Topic::GpuLost);
        assert_eq!((topic().keep(), topic().turns_off()), (KEEP_RUNNING, true));
        assert!(topic().detail().contains("reims-ctl stop"));

        assert_eq!(gpu_lost(true), Step::Ask);
        assert_eq!(gpu_lost(true), Step::Nothing, "one question at a time");
        assert_eq!(answered(Answer::Cancel), Step::Nothing);
        assert_eq!(request(true), Step::Ask, "the next close");
        assert_eq!(answered(Answer::TurnOff), Step::Tell);
        assert_eq!(gpu_lost(true), Step::Nothing, "turned off already");
    }

    /// A VM the hypervisor gave up on is told so as it stops, with no close: Turn Off tells the host,
    /// the default nothing, and the next close says it again. It is told before a lost GPU, whose
    /// words say that the VM runs on, and no more once the VM runs again
    #[test]
    fn a_vm_the_hypervisor_gave_up_on_is_told_with_turn_off() {
        assert!(!stands());
        vm_failed(true);
        assert!(stands() && still());
        LOST.store(true, Ordering::Release);
        assert!(title_note().is_ascii() && title_note().contains("has stopped"));
        assert_eq!((topic(), topic().keep()), (Topic::Failed, NOT_NOW));
        assert_eq!(standing_changed(true), Step::Ask);
        assert_eq!(standing_changed(true), Step::Nothing, "a second window");
        assert_eq!(answered(Answer::Cancel), Step::Nothing);
        assert_eq!(request(true), Step::Ask, "a close");
        assert_eq!(answered(Answer::TurnOff), Step::Tell);
        LOST.store(false, Ordering::Release);
        vm_failed(false);
        assert_eq!((topic(), title_note()), (Topic::TurnOff, ""));
    }

    /// A close soon after Turn Off tells the host again; one 10 s after it, the VM still there, says
    /// that it is turning off and what ends it at once, and tells the host nothing more. A save
    /// that began since forgets the Turn Off
    #[test]
    fn a_turn_off_that_does_not_end_the_vm_is_told() {
        assert_eq!(request(true), Step::Ask);
        assert_eq!(answered(Answer::TurnOff), Step::Tell);
        assert_eq!(request(true), Step::Tell);
        ASKS.with_borrow_mut(|asks| {
            let told = asks.told.expect("when it was chosen");
            assert!(!asks.late(told.saturating_add(Duration::from_secs(9))));
            assert!(asks.late(told.saturating_add(ENDS_WITHIN)));
            asks.told = Some(MonoTime::from_nanos(0));
        });
        assert_eq!(request(true), Step::Ask);
        assert_eq!((topic(), topic().keep()), (Topic::TurningOff, OK));
        assert!(!topic().turns_off() && topic().detail().contains("reims-ctl stop --force"));
        assert_eq!(request(true), Step::Nothing, "one question at a time");
        assert_eq!(answered(Answer::Cancel), Step::Nothing);
        vm_saving(true);
        vm_saving(false);
        assert_eq!(request(true), Step::Ask);
        assert_eq!(topic(), Topic::TurnOff);
    }

    /// A window whose picture is gone says so in its own title alone, before that its next frame
    /// waits, and what stands the whole VM still is told before it
    #[test]
    fn a_window_whose_picture_is_gone_says_so_in_its_title() {
        let gone = || window_note(true, true);
        assert_eq!((window_note(false, false), title_note()), ("", ""));
        assert!(gone().is_ascii() && gone().contains("trying again"));
        vm_failed(true);
        assert_eq!(gone(), FAILED_NOTE);
        vm_failed(false);
        assert_eq!((gone(), title_note()), (GONE_NOTE, ""));
    }

    /// The title says that the VM is being saved, before all else, and that the guest's restart
    /// waits for the GPU, after all else; neither asks the person anything
    #[test]
    fn a_save_and_a_restart_that_waits_are_told_in_the_title() {
        vm_resetting(true);
        assert!(title_note().is_ascii() && title_note().contains("restarting"));
        assert_eq!((topic(), stands()), (Topic::TurnOff, false));
        assert!(still(), "the picture stands");
        vm_disk_full(true);
        vm_saving(true);
        assert!(title_note().is_ascii() && title_note().contains("being saved"));
        assert_eq!(standing_changed(true), Step::Nothing);
        vm_saving(false);
        assert_eq!(title_note(), DISK_FULL_NOTE);
        vm_disk_full(false);
        vm_resetting(false);
        assert_eq!(title_note(), "");
    }

    /// The title says that the VM waits for the host's disk to answer, and asks the person nothing: a
    /// close then asks as at any time, and Turn Off is heard
    #[test]
    fn a_vm_that_waits_for_the_disk_is_told_in_the_title() {
        vm_disk_waits(true);
        assert!(title_note().is_ascii() && title_note().contains("disk does not answer"));
        assert!(still());
        assert_eq!(standing_changed(true), Step::Nothing);
        assert_eq!((topic(), request(true)), (Topic::TurnOff, Step::Ask));
        assert_eq!(answered(Answer::TurnOff), Step::Tell);
        vm_disk_waits(false);
        assert_eq!(title_note(), "");
    }

    /// A VM that waits for room on the host's disk is told so as it stops, with no close: Resume,
    /// the default, has the host run it again, and where it stops again the person is told again. A
    /// question that could not show resumes nothing, and once the VM runs neither the title nor a
    /// close says any of it
    #[test]
    fn a_vm_that_waits_for_room_is_told_with_resume_the_default() {
        assert_eq!(standing_changed(true), Step::Nothing, "it runs");
        vm_disk_full(true);
        assert!(title_note().is_ascii() && title_note().contains("disk is full"));
        assert!(still());
        assert_eq!((topic().keep(), topic().turns_off()), (RESUME, true));
        assert_eq!(standing_changed(false), Step::Nothing);
        for _ in 0..2 {
            assert_eq!(standing_changed(true), Step::Ask);
            assert_eq!(standing_changed(true), Step::Nothing, "a second window");
            assert_eq!(answered(Answer::Cancel), Step::Resume);
        }
        assert_eq!(request(true), Step::Ask, "a close");
        assert_eq!(answered(Answer::Unshown), Step::Nothing);

        vm_saving(true);
        assert_eq!(standing_changed(true), Step::Nothing, "the save goes on");
        vm_saving(false);
        assert_eq!(standing_changed(true), Step::Ask);
        vm_disk_full(false);
        assert_eq!(answered(Answer::Cancel), Step::Nothing, "it runs already");
        assert_eq!((topic(), title_note()), (Topic::TurnOff, ""));
        assert!(!still());

        vm_disk_full(true);
        assert_eq!(request(true), Step::Ask);
        assert_eq!(answered(Answer::TurnOff), Step::Tell);
        assert_eq!(standing_changed(true), Step::Nothing, "turned off already");
    }
}
