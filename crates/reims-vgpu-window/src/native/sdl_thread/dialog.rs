//! The question a close asks (`crate::close`) in a dialog of the OS's own, shown on a thread of
//! its own, `reims-vgpu.question`, so the UI thread runs on while it is up: the other windows'
//! events and the work posted to the UI thread go on, and the windows' frames keep drawing.
//!
//! - **On Windows** it is the system's message box, which the window owns
//!   (`super::super::windows`, `ask_in_a_message_box`), for every close.
//! - **On Linux** it is zenity's question (`zenity`), where the window draws no question of its
//!   own (`super::sdl`, `overlay_unshown`), or nobody would see it there (`out_of_sight`), and
//!   zenity is installed. zenity is a process of its
//!   own, which the window does not own; it is run as SDL 3.4.22 runs it for a message box
//!   (`SDL_Zenity_ShowMessageBox`, read from its code), with the same arguments.
//!
//! The answer goes back to the UI thread, posted ([`ask`]). Where the dialog does not show
//! (zenity not installed, or failing; the message box failing), the question goes to SDL's message
//! box on the UI thread instead (`super::sdl`, `ask_in_sdls_box`), which holds that thread until it
//! is answered: on Linux SDL's own X11 dialog, and on Wayland nothing, where the close keeps the VM
//! running. One asked first for a window that nobody sees goes to the window instead.
//!
//! **The display's end** while the dialog is up ([`end_of`], on the thread that ends the display)
//! ends the dialog, its answer Cancel: zenity's process is sent SIGTERM, and Windows' message box
//! its Cancel. A dialog not shown yet is ended as it shows. [`Dialogs`] keeps whose dialog is up and
//! how to end it.

#[cfg(target_os = "linux")]
use std::ffi::OsStr;

use reims_vgpu_vulkan::core::rt::spawn_named;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::os::OsThreads;
use sdl3_sys::everything::SDL_Window;

use crate::close::Answer;
#[cfg(target_os = "linux")]
use crate::close::{self, TURN_OFF, Topic};

/// The question thread's stack.
const STACK: usize = 1024 * 1024;

/// How a dialog that shows is ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ender {
    /// zenity's process, by its pid: sent SIGTERM.
    #[cfg(target_os = "linux")]
    Process(u32),
    /// Windows' message box, by its window's handle: sent its Cancel.
    #[cfg(target_os = "windows")]
    Window(usize),
}

impl Ender {
    /// Ends the dialog.
    fn end(self) {
        match self {
            #[cfg(target_os = "linux")]
            Ender::Process(pid) => {
                if let Ok(pid) = i32::try_from(pid) {
                    // SAFETY: a signal to zenity, a child of this process not reaped yet
                    // ([`zenity`] forgets it under the lock before it reaps it).
                    unsafe { libc::kill(pid, libc::SIGTERM) };
                }
            }
            #[cfg(target_os = "windows")]
            Ender::Window(hwnd) => super::super::windows::end_message_box(hwnd),
        }
    }
}

/// The dialog up, of window `window`.
#[derive(Debug)]
struct Asking<E> {
    /// The window whose close asks.
    window: u64,
    /// How it is ended, once it shows, until it goes.
    end: Option<E>,
    /// The window's display ended while it was up.
    ended: bool,
}

/// The dialog up, if any (the module doc). One question is open at a time in the process
/// (`crate::close`), so one dialog is.
#[derive(Debug)]
pub(crate) struct Dialogs<E> {
    asking: Option<Asking<E>>,
}

impl<E> Dialogs<E> {
    /// No dialog up.
    pub(crate) const fn new() -> Dialogs<E> {
        Dialogs { asking: None }
    }

    /// Window `window`'s question goes to a dialog, which is not shown yet.
    pub(crate) fn opened(&mut self, window: u64) {
        self.asking = Some(Asking {
            window,
            end: None,
            ended: false,
        });
    }

    /// Window `window`'s dialog shows, and `end` ends it: `end` back where the window's display
    /// ended before it showed, to end it at once.
    pub(crate) fn shown(&mut self, window: u64, end: E) -> Option<E> {
        match &mut self.asking {
            Some(a) if a.window == window && a.ended => Some(end),
            Some(a) if a.window == window => {
                a.end = Some(end);
                None
            }
            _ => None,
        }
    }

    /// Window `window`'s dialog goes (its process ended, or its window goes): how it was ended is
    /// forgotten, so nothing ends what may come next under its name.
    pub(crate) fn gone(&mut self, window: u64) {
        if let Some(a) = &mut self.asking
            && a.window == window
        {
            a.end = None;
        }
    }

    /// Window `window`'s display ended: how to end its dialog now, where one shows; one not shown
    /// yet is ended as it shows ([`Dialogs::shown`]).
    pub(crate) fn ended(&mut self, window: u64) -> Option<E> {
        match &mut self.asking {
            Some(a) if a.window == window => {
                a.ended = true;
                a.end.take()
            }
            _ => None,
        }
    }

    /// Window `window`'s dialog is over: whether its display's end ended it.
    pub(crate) fn done(&mut self, window: u64) -> bool {
        match self.asking.take() {
            Some(a) if a.window == window => a.ended,
            other => {
                self.asking = other;
                false
            }
        }
    }
}

/// The dialog up in the process.
static DIALOGS: Mutex<Dialogs<Ender>> = Mutex::new(Dialogs::new());

/// Asks the question for windows `ids` in the OS's dialog over window `id`, whose SDL window is
/// `parent`, on the question thread (the module doc), from the UI thread. The answer is posted
/// back to the UI thread for [`super::sdl::finish`], Cancel where the display's end ended the
/// dialog; a dialog that did not show hands the question to `unshown` there, SDL's message box
/// ([`super::sdl::ask_in_sdls_box`]) or the window.
pub(super) fn ask(id: u64, parent: *mut SDL_Window, ids: Vec<u64>, unshown: fn(u64, Vec<u64>)) {
    // SAFETY: SDL's window, open, on the UI thread, which made it (the caller's).
    #[cfg(target_os = "windows")]
    let owner = unsafe { super::super::windows::handle_of(parent) } as usize;
    #[cfg(target_os = "linux")]
    let _ = parent;
    DIALOGS.lock().opened(id);
    spawn_named(&OsThreads::new(), "reims-vgpu.question", STACK, move || {
        #[cfg(target_os = "linux")]
        let answer = zenity(OsStr::new("zenity"), id);
        #[cfg(target_os = "windows")]
        let answer = super::super::windows::ask_in_a_message_box(owner, id);
        let ended = DIALOGS.lock().done(id);
        super::ui::post(move || match (ended, answer) {
            (true, _) => super::sdl::finish(id, &ids, Answer::Cancel),
            (false, Some(answer)) => super::sdl::finish(id, &ids, answer),
            (false, None) => unshown(id, ids),
        });
    });
}

/// Window `window`'s dialog shows, and `end` ends it (the OS's side, on the question thread):
/// ended at once where the window's display ended first.
pub(crate) fn shown(window: u64, end: Ender) {
    let early = DIALOGS.lock().shown(window, end);
    if let Some(end) = early {
        end.end();
    }
}

/// Window `window`'s dialog goes (the OS's side, on the question thread).
pub(crate) fn gone(window: u64) {
    DIALOGS.lock().gone(window);
}

/// Window `id`'s display ended, on the thread that ended it: its dialog, where one is up, ends as
/// Cancel, and one not shown yet ends as it shows (the module doc). Nothing where none of its is up.
pub(crate) fn end_of(id: u64) {
    let end = DIALOGS.lock().ended(id);
    if let Some(end) = end {
        log::info!(
            target: "reims_vgpu_window",
            "the display ended with the question before turning the VM off up: its dialog ends"
        );
        end.end();
    }
}

/// Asks the question in zenity's (`program`) for window `window`, on this thread, and waits for
/// its answer ([`zenity_answer`]): `None` where zenity did not show it (not installed, a version it
/// does not say, or its failure). As SDL runs it (the module doc): its version first, for the name
/// of its icon flag ([`zenity_icon_flag`]), then the question ([`zenity_args`]), whose stdout says
/// the button chosen. Its pid is the dialog's end until its stdout ends, and it is reaped only
/// after, so the end never signals a pid reused.
#[cfg(target_os = "linux")]
fn zenity(program: &OsStr, window: u64) -> Option<Answer> {
    use std::io::Read as _;
    use std::os::unix::process::CommandExt as _;
    use std::process::{Command, Stdio};

    let version = Command::new(program)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .ok()?;
    let icon = zenity_icon_flag(&String::from_utf8_lossy(&version.stdout))?;
    let mut question = Command::new(program);
    question
        .args(zenity_args(icon, close::topic()))
        .stdin(Stdio::null())
        .stdout(Stdio::piped());
    // The question ends with this process, killed or crashed: left up, it would keep the VM's
    // systemd scope, which the next start waits on and then takes for a QEMU that still runs.
    // Linux sends the signal as the thread that started zenity ends, not the process: that is this
    // one, which reaps zenity below before it returns, so only the process's end comes first.
    let parent = libc::pid_t::try_from(std::process::id()).unwrap_or(0);
    let signal = libc::c_ulong::from(libc::SIGTERM.unsigned_abs());
    // SAFETY: the closure runs in the child between its fork and its exec, and calls only prctl
    // and getppid, which are async-signal-safe; its errors allocate nothing.
    unsafe {
        question.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, signal) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // The process ended before the signal was asked for, so it never comes.
            if libc::getppid() != parent {
                return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
    let mut child = question.spawn().ok()?;
    shown(window, Ender::Process(child.id()));
    let mut said = Vec::new();
    if let Some(mut stdout) = child.stdout.take() {
        let _ = stdout.read_to_end(&mut said);
    }
    gone(window);
    let status = child.wait().ok()?;
    zenity_answer(status.code(), &said)
}

/// The flag zenity takes its icon's name by, from what `zenity --version` said
/// ("MAJOR.MINOR.MICRO"): `--icon` from 3.90, `--icon-name` before, as SDL reads it; `None` where
/// it names no major version.
#[cfg(target_os = "linux")]
fn zenity_icon_flag(version: &str) -> Option<&'static str> {
    fn number(s: &str) -> Option<(u32, &str)> {
        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        s[..digits].parse::<u32>().ok().map(|n| (n, &s[digits..]))
    }
    let (major, rest) = number(version.trim_start())?;
    let minor = match rest.strip_prefix('.') {
        Some(rest) => number(rest)?.0,
        None => 0,
    };
    Some(if major > 3 || (major == 3 && minor >= 90) {
        "--icon"
    } else {
        "--icon-name"
    })
}

/// zenity's arguments for the question, SDL's for its message box: a question with the buttons
/// given (`--switch`), Cancel, then Turn Off, or OK alone for the notice of a save (`topic`),
/// unwrapped and unmarked, under a warning's icon.
#[cfg(target_os = "linux")]
fn zenity_args(icon: &'static str, topic: Topic) -> Vec<&'static str> {
    let mut args = vec![
        "--question",
        "--switch",
        "--no-wrap",
        "--no-markup",
        icon,
        "dialog-warning",
        "--title",
        topic.title(),
        "--text",
        topic.detail(),
        "--extra-button",
        topic.keep(),
    ];
    if topic.turns_off() {
        args.extend(["--extra-button", TURN_OFF]);
    }
    args
}

/// The answer of zenity's question, which exited with `code` (`None`: ended by a signal) and wrote
/// `said`, the label of the button chosen: Turn Off only by its button; any other end, the question
/// dismissed included, Cancel; `None`, not shown, where zenity failed (255) or a signal ended it,
/// as SDL reads it.
#[cfg(target_os = "linux")]
fn zenity_answer(code: Option<i32>, said: &[u8]) -> Option<Answer> {
    match code {
        None | Some(255) => None,
        Some(_) => {
            let said = String::from_utf8_lossy(said);
            let said = said.rsplit_once('\n').map_or(&*said, |(label, _)| label);
            Some(if said == TURN_OFF {
                Answer::TurnOff
            } else {
                Answer::Cancel
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that use the process's [`DIALOGS`], one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// The handle the dialog of window `window` is ended by, once it shows, waited for up to 10 s.
    fn shown_end(window: u64) -> Ender {
        let start = super::super::now();
        loop {
            if let Some(Asking {
                window: w,
                end: Some(end),
                ..
            }) = DIALOGS.lock().asking
                && w == window
            {
                return end;
            }
            assert!(
                super::super::now().saturating_duration_since(start)
                    < std::time::Duration::from_secs(10),
                "the dialog never showed"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// The display's end ends its window's dialog once it shows, or as it shows where it comes
    /// first; another window's end, or an end after the dialog went, ends nothing
    #[test]
    fn the_display_s_end_ends_its_dialog_shown_or_not() {
        let mut dialogs = Dialogs::<u32>::new();
        dialogs.opened(7);
        assert_eq!(dialogs.ended(8), None);
        assert_eq!(dialogs.shown(7, 70), None);
        assert_eq!(dialogs.ended(8), None);
        assert_eq!(dialogs.ended(7), Some(70));
        assert_eq!(dialogs.ended(7), None, "ended once");
        assert!(dialogs.done(7));

        dialogs.opened(7);
        assert_eq!(dialogs.ended(7), None);
        assert_eq!(dialogs.shown(7, 71), Some(71), "ended as it shows");
        assert!(dialogs.done(7));

        dialogs.opened(7);
        assert_eq!(dialogs.shown(7, 72), None);
        dialogs.gone(7);
        assert_eq!(dialogs.ended(7), None, "gone: nothing to end");
        assert!(dialogs.done(7), "the display still ended it");

        dialogs.opened(7);
        assert_eq!(dialogs.shown(7, 73), None);
        assert!(!dialogs.done(7), "answered");
        assert_eq!(dialogs.ended(7), None, "over: nothing to end");
        assert!(!dialogs.done(8));
    }

    /// zenity takes its icon by `--icon` from 3.90 and by `--icon-name` before, as SDL reads its
    /// version; a version with no number names no flag
    #[cfg(target_os = "linux")]
    #[test]
    fn zenity_s_icon_flag_follows_its_version() {
        assert_eq!(zenity_icon_flag("4.0.1\n"), Some("--icon"));
        assert_eq!(zenity_icon_flag("3.90.0"), Some("--icon"));
        assert_eq!(zenity_icon_flag("3.44.2"), Some("--icon-name"));
        assert_eq!(zenity_icon_flag("3"), Some("--icon-name"));
        assert_eq!(zenity_icon_flag("zenity"), None);
        assert_eq!(zenity_icon_flag("3.x"), None);
    }

    /// zenity's answer is Turn Off only by its button's label; another label, none (dismissed) or
    /// its OK is Cancel; its failure (255) or a signal is a question not shown
    #[cfg(target_os = "linux")]
    #[test]
    fn zenity_s_answer_is_turn_off_only_by_its_button() {
        assert_eq!(zenity_answer(Some(1), b"Turn Off\n"), Some(Answer::TurnOff));
        assert_eq!(zenity_answer(Some(1), b"Cancel\n"), Some(Answer::Cancel));
        assert_eq!(zenity_answer(Some(1), b""), Some(Answer::Cancel));
        assert_eq!(zenity_answer(Some(0), b""), Some(Answer::Cancel));
        assert_eq!(zenity_answer(Some(255), b"Turn Off\n"), None);
        assert_eq!(zenity_answer(None, b""), None);
    }

    /// A stand-in for zenity: a shell script in a directory of the test's own, which answers
    /// `--version` with 4.0.1, and the question with `question`, a shell command, after writing
    /// its arguments, one a line, to `args`
    #[cfg(target_os = "linux")]
    struct FakeZenity {
        dir: std::path::PathBuf,
    }

    #[cfg(target_os = "linux")]
    impl FakeZenity {
        fn new(name: &str, question: &str) -> FakeZenity {
            use std::os::unix::fs::PermissionsExt as _;
            let dir = std::env::temp_dir().join(format!(
                "reims-vgpu-window-zenity-{name}-{}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let script = format!(
                "#!/bin/sh\nif [ \"$1\" = --version ]; then echo 4.0.1; exit 0; fi\n\
                 printf '%s\\n' \"$@\" > '{}/args'\n{question}\n",
                dir.display()
            );
            let path = dir.join("zenity");
            std::fs::write(&path, script).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            FakeZenity { dir }
        }

        fn program(&self) -> std::path::PathBuf {
            self.dir.join("zenity")
        }

        fn args(&self) -> String {
            std::fs::read_to_string(self.dir.join("args")).unwrap_or_default()
        }
    }

    #[cfg(target_os = "linux")]
    impl Drop for FakeZenity {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// zenity is asked as SDL asks it, Cancel then Turn Off under the question's words, and its
    /// stdout gives the answer; one that fails is a question not shown, and one not installed too
    #[cfg(target_os = "linux")]
    #[test]
    fn zenity_asks_with_sdl_s_arguments_and_its_stdout_answers() {
        let _serial = SERIAL.lock();
        let turn_off = FakeZenity::new("turnoff", "echo 'Turn Off'; exit 1");
        DIALOGS.lock().opened(1);
        assert_eq!(
            zenity(turn_off.program().as_os_str(), 1),
            Some(Answer::TurnOff)
        );
        assert!(!DIALOGS.lock().done(1));
        let args: Vec<String> = turn_off.args().lines().map(str::to_owned).collect();
        let expected: Vec<String> = zenity_args("--icon", Topic::TurnOff)
            .iter()
            .flat_map(|a| a.split('\n'))
            .map(str::to_owned)
            .collect();
        assert_eq!(args, expected);
        assert_eq!(
            zenity_args("--icon", Topic::Saving)[6..],
            [
                "--title",
                close::SAVING,
                "--text",
                close::SAVING_DETAIL,
                "--extra-button",
                close::OK
            ]
        );

        let dismissed = FakeZenity::new("dismissed", "exit 1");
        DIALOGS.lock().opened(2);
        assert_eq!(
            zenity(dismissed.program().as_os_str(), 2),
            Some(Answer::Cancel)
        );
        assert!(!DIALOGS.lock().done(2));

        let failing = FakeZenity::new("failing", "exit 255");
        DIALOGS.lock().opened(3);
        assert_eq!(zenity(failing.program().as_os_str(), 3), None);
        assert!(!DIALOGS.lock().done(3));

        let missing = failing.dir.join("no-zenity-here");
        DIALOGS.lock().opened(4);
        assert_eq!(zenity(missing.as_os_str(), 4), None);
        assert!(!DIALOGS.lock().done(4));
    }

    /// The display's end, with its window's question up in zenity, ends zenity (SIGTERM), so the
    /// question thread's wait for it ends, and the question's end reads that the display took it;
    /// another window's end leaves it. zenity here is a shell script that waits
    #[cfg(target_os = "linux")]
    #[test]
    fn the_display_s_end_ends_its_question_s_zenity() {
        use std::time::Duration;

        let _serial = SERIAL.lock();
        let waiting = FakeZenity::new("waiting", "exec sleep 30");
        let program = waiting.program();
        DIALOGS.lock().opened(9);
        let asked = std::thread::Builder::new()
            .name("zenity-asks".into())
            .spawn(move || zenity(program.as_os_str(), 9))
            .unwrap();
        let start = super::super::now();
        shown_end(9);
        end_of(10);
        std::thread::sleep(Duration::from_millis(200));
        assert!(!asked.is_finished(), "another window's end leaves it");
        end_of(9);
        let answer = asked.join().unwrap();
        assert!(
            super::super::now().saturating_duration_since(start) < Duration::from_secs(10),
            "ended at once"
        );
        assert_eq!(answer, None, "zenity ended by a signal");
        assert!(DIALOGS.lock().done(9), "the display ended it");
    }

    /// zenity's question stays up until it is answered once the thread that opened it is gone: it
    /// ends with the question thread, which waits for it, and no other. The stand-in for zenity
    /// waits to be let answer until well after that thread's end.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_question_outlives_the_thread_that_opened_it() {
        use std::time::Duration;

        let _serial = SERIAL.lock();
        let patient = FakeZenity::new(
            "patient",
            "while [ ! -e \"${0%/*}/answer\" ]; do sleep 0.05; done; echo 'Turn Off'",
        );
        let program = patient.program();
        DIALOGS.lock().opened(12);
        let opener = std::thread::Builder::new()
            .name("zenity-opener".into())
            .spawn(move || {
                let asked = std::thread::Builder::new()
                    .name("zenity-asks".into())
                    .spawn(move || zenity(program.as_os_str(), 12))
                    .unwrap();
                shown_end(12);
                asked
            })
            .unwrap();
        let asked = opener.join().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        assert!(!asked.is_finished(), "the question stays");
        std::fs::write(patient.dir.join("answer"), "").unwrap();
        assert_eq!(asked.join().unwrap(), Some(Answer::TurnOff));
        assert!(!DIALOGS.lock().done(12));
    }

    /// zenity's question ends with the process that asked it, killed with the question up. That
    /// process is this test run again; the stand-in for zenity says its pid.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_question_ends_with_the_process_that_asked_it() {
        use std::io::{BufRead as _, BufReader};
        use std::process::{Command, Stdio};

        const TEST: &str = "native::sdl_thread::dialog::tests::\
                            a_question_ends_with_the_process_that_asked_it";
        const CHILD: &str = "RVG_QUESTION_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let waiting = FakeZenity::new("orphan", "echo $$ >&2; exec sleep 30");
            DIALOGS.lock().opened(11);
            zenity(waiting.program().as_os_str(), 11);
            return;
        }
        let mut asker = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let question: Option<u32> = BufReader::new(asker.stderr.take().unwrap())
            .lines()
            .map_while(Result::ok)
            .find_map(|line| line.trim().parse().ok());
        asker.kill().unwrap();
        asker.wait().unwrap();
        let left = format!("reims-vgpu-window-zenity-orphan-{}", asker.id());
        let _ = std::fs::remove_dir_all(std::env::temp_dir().join(left));
        let question = question.expect("the question's pid");
        // Gone, or a zombie its new parent has not reaped: state Z, after the name in brackets.
        let up = || {
            std::fs::read_to_string(format!("/proc/{question}/stat"))
                .is_ok_and(|stat| !stat.rsplit(')').next().unwrap_or("").starts_with(" Z"))
        };
        let start = super::super::now();
        while up() {
            assert!(
                super::super::now().saturating_duration_since(start)
                    < std::time::Duration::from_secs(10),
                "the question outlived the process that asked it"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Windows' message box, shown on a thread of its own: its OK says Turn Off, left of Cancel,
    /// the default, and answers Turn Off; another window's display's end leaves it, and its own
    /// window's cancels it
    #[cfg(target_os = "windows")]
    #[test]
    fn the_message_box_says_turn_off_left_of_cancel_the_default() {
        use windows_sys::Win32::Foundation::{HWND, RECT};
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            DM_GETDEFID, GetDlgItem, GetDlgItemTextW, GetWindowRect, IDCANCEL, IDOK, PostMessageW,
            SendMessageW, WM_COMMAND,
        };

        use super::super::super::windows::ask_in_a_message_box;

        let _serial = SERIAL.lock();
        let window_of = |end: Ender| {
            let Ender::Window(hwnd) = end;
            hwnd as HWND
        };

        DIALOGS.lock().opened(21);
        let asked = std::thread::Builder::new()
            .name("box-asks".into())
            .spawn(|| ask_in_a_message_box(0, 21))
            .unwrap();
        let hwnd = window_of(shown_end(21));
        let mut text = [0u16; 32];
        // SAFETY: the box's window, which its thread answers; a buffer of 32 characters.
        let n = unsafe { GetDlgItemTextW(hwnd, IDOK, text.as_mut_ptr(), 32) };
        assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "Turn Off");
        // SAFETY: all-zero RECTs are valid ones to fill.
        let (mut ok, mut cancel): (RECT, RECT) = unsafe { std::mem::zeroed() };
        // SAFETY: the box's buttons, and RECTs to fill.
        unsafe {
            GetWindowRect(GetDlgItem(hwnd, IDOK), &mut ok);
            GetWindowRect(GetDlgItem(hwnd, IDCANCEL), &mut cancel);
        }
        assert!(ok.right <= cancel.left, "Turn Off left of Cancel");
        // SAFETY: a question to the box's window, which its thread answers.
        let default = unsafe { SendMessageW(hwnd, DM_GETDEFID, 0, 0) };
        assert_eq!(default & 0xffff, IDCANCEL as isize, "Cancel the default");
        end_of(22);
        // SAFETY: OK's command, posted to the box's window.
        unsafe { PostMessageW(hwnd, WM_COMMAND, IDOK as usize, 0) };
        assert_eq!(asked.join().unwrap(), Some(Answer::TurnOff));
        assert!(!DIALOGS.lock().done(21));

        DIALOGS.lock().opened(22);
        let asked = std::thread::Builder::new()
            .name("box-asks".into())
            .spawn(|| ask_in_a_message_box(0, 22))
            .unwrap();
        shown_end(22);
        end_of(23);
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!asked.is_finished(), "another window's end leaves it");
        end_of(22);
        assert_eq!(asked.join().unwrap(), Some(Answer::Cancel));
        assert!(DIALOGS.lock().done(22), "the display ended it");
    }
}
