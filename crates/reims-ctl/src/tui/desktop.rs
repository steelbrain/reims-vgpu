//! The desktop interface's side of reims-ctl: a [`Session`] runs the interactive interface's own
//! `App` on a thread of its own, with no terminal, for a program that draws it in a window
//! (crates/reims-ctl-gui). What a command does, asks and says is the terminal interface's, so
//! each thing a VM can be given or told to do is written once.
//!
//! The window sends an [`Ask`] for each thing the person does and gets a [`Board`], all there is
//! to show, each time that differs from the last. Texts that name the terminal interface's keys
//! come without them ([`plain`]), and in two parts where the window shows the first alone, with
//! the rest behind a "?" ([`Words`], [`Field::told`]).
//!
//! The thread sleeps until something happens. While a VM runs or work is under way it reads the
//! VMs' states each second, and each 5 s where the window is without the focus. Else nothing wakes
//! it: what was changed from elsewhere is read as the window gets the focus or the mouse.

use super::*;
use crate::{bluetooth_sharing, screen};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Condvar, Mutex};

#[cfg(target_os = "linux")]
pub use crate::install::window_note;
pub use runtime::InstallGuide;

/// reims-ctl's version, as `reims-ctl --version` gives it.
pub const VERSION: &str = crate::release::VERSION;

pub use super::LOGS_TIP;
pub use super::VmCommand;
pub use crate::commands::{of as commands, sentence};
pub use crate::form::{Field, Form, OPTIONAL, REQUIRED, Taken, Value};
pub use crate::host::Os;
pub use crate::words::{MOST, Words, first as words};

/// What the person did in the window.
#[derive(Clone, Debug)]
pub enum Ask {
    /// The window got the focus, or lost it.
    Focus(bool),
    /// The person turned to the window, as by the mouse: the VMs' states are read, but where they
    /// just were.
    Look,
    Select(String),
    /// Does a command to the VM of that name.
    Vm(String, VmCommand),
    /// Puts a shortcut that starts the VM of that name on the person's desktop.
    Shortcut(String),
    /// Takes the installer out of the VM's settings, and turns its network on again where its
    /// offline installer was used without one.
    Eject(String),
    /// The window shows a VM's screen from now on, or none: as an [`Update::Picture`] that comes
    /// again as the screen changes, every few seconds at the most.
    Watch(Option<Sight>),
    /// A picture of the VM's first display now; where none can be taken, the status says why.
    Picture(String),
    /// Turns the VM's sound devices on, to be heard on this computer or not.
    Sound {
        vm: String,
        heard: bool,
    },
    /// Starts the VM whose start gives back its disk's space first ([`Card::start_now`]) at once.
    StartNow,
    /// Writes the open QEMU command into the VM's directory, as launch.sh, or launch.cmd on Windows.
    SaveScript,
    /// Opens the form of a new VM of the [`Kind`] of that id.
    Create(&'static str),
    /// Submits the open form, as it was filled in.
    Submit(Form),
    /// Closes what is open; the work a form started goes on.
    Close,
    /// Answers the open question of that title with the answer of that place.
    Answer(String, usize),
    /// Gives the VM the open list's device or disk of that [`Device::key`], or takes it back.
    Give(String),
    TakeSnapshot,
    /// This and the next two are of the open list's snapshot of that name.
    RestoreSnapshot(String),
    RenameSnapshot(String),
    DeleteSnapshot(String),
    Downloads,
    /// Asks whether to delete the open list's file of that name.
    DeleteDownload(String),
    /// Takes away what was last said.
    Hush,
    /// The open log's other one: the serial console, or QEMU's log.
    OtherLog,
    /// Reads what is open, and the VMs, again.
    Reload,
    /// Checks the host again.
    Check,
    /// Has Windows turn its Hypervisor Platform on ([`Check::can_turn_on`]).
    TurnOn,
    /// Mends the [`Check`] that says how: see [`Mend`].
    Mend,
    /// Installs this computer's [`Services`] again.
    RenewServices,
    /// Leaves them as they are; no notice of them opens with the window again.
    ServicesLater,
    Update,
    /// Ends, once the person agreed where work runs.
    Quit,
}

/// A VM's screen in the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sight {
    pub vm: String,
    /// The most pixels the window has for it, across and down: a picture has no more.
    pub most: (u32, u32),
}

/// What the window is told.
#[derive(Clone, Debug)]
pub enum Update {
    Board(Box<Board>),
    /// A VM's first display as it is now.
    Picture(Screen),
    /// The session ended, and the program ends too; then it runs the one at the path, where one
    /// is given, in its place.
    Ended(Option<PathBuf>),
}

/// A picture of the display of the VM `vm`.
#[derive(Clone, PartialEq, Eq)]
pub struct Screen {
    pub vm: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl std::fmt::Debug for Screen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}x{}", self.vm, self.width, self.height)
    }
}

/// How a line is meant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Info,
    Ok,
    Warn,
    Error,
}

/// All there is to show.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Board {
    /// This computer's system, as "Linux".
    pub host: String,
    pub version: String,
    /// The kinds of VM this computer runs, its own first.
    pub kinds: Vec<Kind>,
    pub vms: Vec<Card>,
    pub selected: Option<String>,
    /// What was last said.
    pub status: Option<(String, Tone)>,
    pub dialog: Option<Dialog>,
    /// What reims-ctl doctor finds, once it has looked.
    pub checks: Option<Vec<Check>>,
    /// This computer is being checked, for the first time or again.
    pub checking: bool,
    /// Windows is asked to turn its Hypervisor Platform on, or does.
    pub turning_on: bool,
    /// The services installed on this computer that are from an earlier reims-ctl.
    pub services: Option<Services>,
    /// Why reims-ctl can't update itself here.
    pub no_update: Option<String>,
}

/// This computer's Bluetooth sharing service, or AirDrop's, or both, from an earlier reims-ctl. A
/// reims-ctl update can leave them, as an install of them takes the person's password.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Services {
    /// Which, and that they are old.
    pub said: String,
    /// What an update of them does to the VMs that run and use them.
    pub touches: Option<String>,
    /// The person said that it can wait.
    pub put_off: bool,
    /// They are being installed again.
    pub busy: bool,
}

/// A kind of VM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kind {
    pub id: &'static str,
    pub label: &'static str,
    /// How this computer runs one.
    pub how: String,
    /// That it is known to be several times slower here, as its CPU is emulated, and why.
    pub slow: Option<String>,
    /// Why this computer can't run one after all.
    pub why_not: Option<String>,
}

/// What was found of one part of this computer, of what reims-ctl doctor looks at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Check {
    pub ok: bool,
    /// The part, as a person names it.
    pub what: String,
    /// Its name or number where it works; else what is wrong and what to do.
    pub said: String,
    /// What explains that.
    pub more: String,
    /// The commands to run, which `said` calls "this".
    pub run: Vec<String>,
    /// It is the Windows Hypervisor Platform, which is off: [`Ask::TurnOn`] turns it on.
    pub can_turn_on: bool,
    /// What [`Ask::Mend`] does about it.
    pub mend: Option<Mend>,
}

/// What the window does for a Mac that lacks packages of Homebrew's which its VMs need.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mend {
    /// Runs this `brew install` in a terminal window.
    Install(String),
    /// Opens Homebrew's page, for a Mac without it.
    GetHomebrew,
}

/// What a VM is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Look {
    #[default]
    Stopped,
    Running,
    /// Its guest stands still.
    Paused,
    Suspended,
    /// Work of this program for it is under way, or it is being suspended.
    Busy,
    /// Its settings do not read, or its directory is not there.
    Broken,
}

/// A VM in the list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Card {
    pub name: String,
    pub look: Look,
    /// Its state in a word or two, or the step of the work under way.
    pub word: String,
    /// It is not made yet: the work under way is its create.
    pub making: bool,
    /// It is being shut down, and macOS may ask the person in its window whether to save what is
    /// unsaved: how many seconds from the start of that it is shut down without asking.
    pub save_within: Option<u64>,
    pub running: bool,
    /// The work under way is its start.
    pub starting: bool,
    /// Its start gives back its disk's space first, and [`Ask::StartNow`] ends that.
    pub start_now: bool,
    /// It was started here, and is up in its own window.
    pub shown: bool,
    pub cpus: u32,
    pub memory: String,
    /// What can be done with it now, each with its label.
    pub menu: Vec<(VmCommand, String)>,
    /// What of that would be refused, each with why.
    pub blocked: Vec<(VmCommand, String)>,
    /// More of it, where it is the selected one.
    pub more: Option<More>,
}

impl Card {
    /// Why the command `c`, which the menu has, can't be done now.
    pub fn why_not(&self, c: VmCommand) -> Option<&str> {
        (self.blocked.iter())
            .find(|(b, _)| *b == c)
            .map(|(_, why)| why.as_str())
    }
}

/// The selected VM's details.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct More {
    /// What it does now, in a few words; or why its settings can't be read.
    pub state: String,
    /// What explains the state.
    pub about: String,
    /// What to do before something is lost, in a line.
    pub warn: Option<String>,
    /// Its settings, each with its name.
    pub facts: Vec<(String, String)>,
    /// What is known to be wrong with it here, and what its start said that asks something of the
    /// person.
    pub problems: Vec<Problem>,
    /// Those were looked for.
    pub looked: bool,
    /// What else its start said, while it runs.
    pub started: Vec<String>,
    /// How to install macOS in it, while it has an installer.
    pub guide: Option<runtime::InstallGuide>,
}

/// What is wrong with a VM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    pub said: String,
    /// It has no sound devices, which [`Ask::Sound`] gives it.
    pub no_sound: bool,
}

impl From<&str> for Problem {
    fn from(said: &str) -> Problem {
        Problem {
            said: said.into(),
            no_sound: false,
        }
    }
}

/// What is open over the VMs.
#[derive(Clone, Debug, PartialEq)]
pub enum Dialog {
    /// A form to fill in: a new `id` is another form, whose fields the window takes; the same
    /// one is the form it has, whose choices may be others by now ([`Form::renew_choices`]).
    Form {
        id: u64,
        purpose: Purpose,
        form: Box<Form>,
        /// The step of the work its submit started, while that runs.
        busy: Option<String>,
        error: Option<String>,
    },
    Text {
        title: String,
        text: String,
        kind: TextOf,
    },
    Question {
        title: String,
        /// What to know to answer it.
        body: String,
        /// The rest.
        more: String,
        answers: Vec<Answer>,
    },
    /// This computer's USB devices, or its disks, to give the VM.
    Given {
        vm: String,
        disks: bool,
        intro: String,
        none: Option<String>,
        rows: Vec<Device>,
        hints: Vec<String>,
    },
    Snapshots {
        vm: String,
        /// Why none can be taken, gone back to or deleted now.
        wait: Option<String>,
        rows: Vec<Shot>,
        left_out: Vec<String>,
    },
    Downloads {
        rows: Vec<Download>,
        total: String,
    },
}

/// What a form is for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// A new VM of the [`Kind`] of that id.
    Create(&'static str),
    /// The settings of the VM of that name.
    Edit(String),
    /// The name of a snapshot of the VM of that name: a new one's, or another for one it has.
    Snapshot { vm: String, rename: bool },
}

/// What a text is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextOf {
    /// A VM's QEMU command.
    Command,
    /// A VM's serial console, or its QEMU log.
    Log {
        serial: bool,
    },
    Note,
}

/// An answer to a question.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub label: String,
    /// It loses something for good.
    pub grave: bool,
    /// It leaves everything as it is.
    pub cancels: bool,
}

/// A USB device or a disk of this computer's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    /// What it is told from every other by: the list is read again while it is open.
    pub key: String,
    pub name: String,
    pub what: String,
    pub notes: Vec<String>,
    /// The VM has it.
    pub given: bool,
    /// It is here now.
    pub here: bool,
    /// Why the VM can't be given it.
    pub why_not: Option<Words>,
}

/// A snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shot {
    pub name: String,
    pub taken: String,
    pub space: String,
}

/// A file kept for new VMs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Download {
    pub name: String,
    pub what: String,
    /// It is one that reims-ctl downloads.
    pub known: bool,
    pub size: String,
    /// Why it can't be deleted now.
    pub in_use: Option<String>,
}

/// The way into the session's thread.
#[derive(Clone, Debug)]
pub struct Session(Sender<Event>);

impl Session {
    /// Starts the session, which tells `sink` what to show, from its own thread, until
    /// [`Update::Ended`].
    pub fn start(sink: impl FnMut(Update) + Send + 'static) -> Session {
        #[cfg(target_os = "macos")]
        crate::os::note_given();
        update::note_binary();
        let (tx, rx) = channel();
        let session = Session(tx.clone());
        *lock(&RUNS) = Some(tx.clone());
        end_at_exit();
        std::thread::spawn(crate::app_entry::keep);
        std::thread::spawn(move || {
            // Dropped where the session panics, too.
            let _ends = Ends;
            run(&tx, &rx, Box::new(sink));
        });
        session
    }

    /// Asks for `ask`; nothing once the session ended.
    pub fn ask(&self, ask: Ask) {
        let _ = self.0.send(Event::Ask(ask));
    }
}

/// The way into the session that runs, where one does.
static RUNS: Mutex<Option<Sender<Event>>> = Mutex::new(None);
static ENDED: Condvar = Condvar::new();

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Says that the session ended, as it drops.
struct Ends;

impl Drop for Ends {
    fn drop(&mut self) {
        *lock(&RUNS) = None;
        ENDED.notify_all();
    }
}

/// Ends the session that runs, and waits until it has finished or undone the work under way: for
/// a window that is gone with no question asked, as where the desktop ended.
pub fn finish() {
    let mut runs = lock(&RUNS);
    if let Some(tx) = &*runs {
        let _ = tx.send(Event::End);
    }
    while runs.is_some() {
        runs = ENDED.wait(runs).unwrap_or_else(|e| e.into_inner());
    }
}

/// Has the process's exit [`finish`] first. On macOS the app menu's Quit ends the process with no
/// word to the window.
fn end_at_exit() {
    #[cfg(target_os = "macos")]
    {
        extern "C" fn at_exit() {
            finish();
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: at_exit takes nothing, and touches statics alone.
        ONCE.call_once(|| unsafe {
            libc::atexit(at_exit);
        });
    }
}

/// What wakes the session's thread.
enum Event {
    End,
    Ask(Ask),
    /// A work's message to the App.
    Msg(Msg),
    /// The one of the VM, or why there is none, which the person who asked for it is told.
    Picture(String, bool, Result<Screen, String>),
    Checks(Vec<Check>),
    /// Windows turned its Hypervisor Platform on, or why not.
    TurnedOn(Result<(), String>),
    /// This computer's services that are old.
    Services(Option<Services>),
    /// They are installed again, or why not; None where the desktop can't ask for the password.
    Renewed(Result<String, Option<String>>),
    /// The shortcut to the VM of that name is there, in the file of the second, or why not.
    Shortcut(String, Result<String, String>),
}

type Sink = Box<dyn FnMut(Update) + Send>;

/// The session's own state, beside the App's.
struct Desk {
    app: App,
    tx: Sender<Event>,
    focused: bool,
    /// What was open where a question of the window's closing took its place.
    under: Option<Overlay>,
    /// The person was asked whether to run an updated reims-ctl in this one's place.
    offered: bool,
    /// A picture is being taken: a process takes one at a time ([`screen::FrameDir`]).
    picturing: bool,
    /// The VM of the one asked for meanwhile, as [`Ask::Picture`] asks.
    picture_next: Option<String>,
    /// What the window shows, as [`Ask::Watch`] says.
    sight: Option<Sight>,
    /// When the last picture of it was taken; None where there is none yet.
    pictured: Option<Instant>,
    /// The last picture told, as a number: the same one again is not told.
    told: Option<u64>,
    /// The QEMU of each VM that runs, and since when it was seen to.
    seen: BTreeMap<String, (i32, Instant)>,
    /// The VMs being shut down, when that began, and how long until the guest is no longer asked
    /// but told to.
    stopping: BTreeMap<String, (Instant, Duration)>,
    checks: Option<Vec<Check>>,
    checking: bool,
    turning_on: bool,
    /// Windows turned its Hypervisor Platform on, which works after a restart.
    turned_on: bool,
    /// The person was sent to a terminal window or a page to mend a check, and the host is checked
    /// again as they come back.
    mending: bool,
    services: Option<Services>,
    /// The QEMUs that ran when they were looked at.
    services_ran: Vec<i32>,
    /// Why reims-ctl can't update itself here, as it was when the session began.
    no_update: Option<String>,
}

/// The session: until the App quits.
fn run(tx: &Sender<Event>, rx: &Receiver<Event>, mut sink: Sink) {
    let host = Host::current();
    let mut updated = Vec::new();
    crate::migrate::run(&mut |s| updated.push(s.to_string()));
    // Where it changed no VM there is nothing to know.
    let updated = crate::migrate::changed(updated);
    let mut app = App::new(host).unwrap_or_else(|e| {
        let mut app = App::with(host);
        app.say(&format!("{e:#}"), Level::Error);
        app
    });
    if !updated.is_empty() {
        app.overlay = Some(Overlay::Text {
            title: "reims-ctl is updated".into(),
            lines: updated,
            scroll: 0,
            kind: TextKind::Help,
        });
    }
    let mut desk = Desk::new(app, tx.clone());
    desk.check_host();
    desk.look_at_services();
    let mut shown = None;
    // While work runs, the session's end (SIGTERM, as at a logout) has it finished or undone
    // first, as in the terminal interface.
    let mut at_close = None;
    while !desk.app.quit && !crate::os::closed() {
        let board = desk.board();
        if shown.as_ref() != Some(&board) {
            sink(Update::Board(Box::new(board.clone())));
            shown = Some(board);
        }
        let working = !desk.app.activity.is_empty();
        if working && at_close.is_none() {
            at_close = crate::os::at_close_while().ok();
        } else if !working {
            at_close = None;
        }
        let event = match desk.reads_after() {
            #[expect(clippy::disallowed_methods, reason = "a person's next word")]
            None => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some(t) => rx.recv_timeout(t),
        };
        match event {
            Ok(event) => {
                desk.event(event, &mut sink);
                while let Ok(event) = rx.try_recv() {
                    desk.event(event, &mut sink);
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        desk.read_if_due();
        desk.picture_if_due();
    }
    if !desk.app.activity.is_empty() {
        desk.app.overlay = None;
        let said = "Finishing or undoing the work under way; then reims-ctl closes";
        desk.app.say(said, Level::Info);
        sink(Update::Board(Box::new(desk.board())));
    }
    crate::suspend::finish_all();
    stop_restores();
    stop_snapshots();
    stop_compactions();
    sink(Update::Ended(desk.app.restart.take()));
}

impl Desk {
    fn new(mut app: App, tx: Sender<Event>) -> Desk {
        // The works' messages wake the thread as the window's asks do.
        let (_, none) = channel();
        let messages = std::mem::replace(&mut app.rx, none);
        let to = tx.clone();
        std::thread::spawn(move || {
            for m in messages {
                if to.send(Event::Msg(m)).is_err() {
                    break;
                }
            }
        });
        Desk {
            app,
            tx,
            focused: true,
            under: None,
            offered: false,
            picturing: false,
            picture_next: None,
            sight: None,
            pictured: None,
            told: None,
            seen: BTreeMap::new(),
            stopping: BTreeMap::new(),
            checks: None,
            checking: false,
            turning_on: false,
            turned_on: false,
            mending: false,
            services: None,
            services_ran: Vec::new(),
            no_update: App::no_update(),
        }
    }

    /// How long the thread sleeps before it reads the VMs' states again; None until something
    /// happens.
    fn reads_after(&self) -> Option<Duration> {
        let lists = matches!(
            self.app.overlay,
            Some(Overlay::Usb { .. } | Overlay::Disks { .. })
        );
        let live = !self.app.activity.is_empty() || self.app.rows.iter().any(|r| r.pid.is_some());
        let every = match self.focused {
            true if lists || live => Duration::from_secs(1),
            false if live => Duration::from_secs(5),
            _ => return None,
        };
        Some(every.saturating_sub(self.app.last_state.elapsed()))
    }

    fn read_if_due(&mut self) {
        let due = self.reads_after().is_some_and(|t| t.is_zero());
        if due && self.app.last_registry.elapsed() > Duration::from_secs(5) {
            self.reload();
        } else if due {
            self.app.refresh_state();
        }
        // An update of them does something else to the VMs that run now.
        if self.services.is_some() && self.services_ran != self.running() {
            self.look_at_services();
        }
    }

    /// Reads the VMs anew, or says why the list of them can't be read.
    fn reload(&mut self) {
        if let Err(e) = self.app.reload() {
            self.app.say(&format!("{e:#}"), Level::Error);
            self.app.last_registry = Instant::now();
            self.app.last_state = Instant::now();
        }
    }

    fn event(&mut self, event: Event, sink: &mut Sink) {
        match event {
            Event::End => self.app.quit = true,
            Event::Msg(m) => {
                self.app.message(m);
                self.select_made();
            }
            Event::Picture(vm, asked, r) => {
                self.picturing = false;
                match r {
                    Ok(p) => {
                        let now = Some(number(&p));
                        // One without the focus hears of each, by which it looks whether it is
                        // minimized.
                        if asked || !self.focused || self.told != now {
                            sink(Update::Picture(p));
                        }
                        self.told = now;
                    }
                    // A VM that starts or ends has no picture to take: nothing is wrong.
                    Err(e) => {
                        self.told = None;
                        if asked {
                            self.app.say(&format!("{vm}: {e}"), Level::Warn);
                        }
                    }
                }
                if let Some(vm) = self.picture_next.take() {
                    self.picture(vm, true);
                }
            }
            Event::Checks(c) => {
                // What was said as it began, that a command runs, is over with it.
                if self.mending && c.iter().all(|c| c.mend.is_none()) {
                    self.mending = false;
                    self.app.status = None;
                }
                self.checks = Some(c);
                self.checking = false;
            }
            Event::TurnedOn(r) => {
                self.turning_on = false;
                match r {
                    Ok(()) => {
                        self.turned_on = true;
                        self.app.say(
                            "the Windows Hypervisor Platform is turned on: restart Windows, and \
                             VMs start",
                            Level::Ok,
                        );
                    }
                    Err(e) => (self.app).say(
                        &format!("the Windows Hypervisor Platform: {e}"),
                        Level::Warn,
                    ),
                }
            }
            Event::Shortcut(vm, r) => match r {
                Ok(file) => self.app.say(
                    &format!("a shortcut that starts {vm} is on your desktop: {file}"),
                    Level::Ok,
                ),
                Err(e) => (self.app).say(&format!("{vm}: no shortcut: {e}"), Level::Error),
            },
            Event::Services(services) => {
                if !self.renewing() {
                    self.services = services;
                }
            }
            Event::Renewed(r) => {
                if let Some(s) = &mut self.services {
                    s.busy = false;
                }
                match r {
                    Ok(said) => {
                        self.services = None;
                        self.app.say(&said, Level::Ok);
                    }
                    Err(Some(e)) => self.app.say(&e, Level::Warn),
                    Err(None) => self.in_terminal(&["bluetooth-sharing", "install"]),
                }
                self.look_at_services();
            }
            Event::Ask(ask) => {
                self.ask(ask);
                self.on_no_terminal();
            }
        }
        if self.turned_on {
            let checks = self.checks.iter_mut().flatten();
            checks.for_each(|c| c.can_turn_on = false);
        }
        let works = &self.app.activity;
        self.stopping.retain(|vm, _| works.contains_key(vm));
    }

    /// Closes what is open. A form whose work runs is kept, which opens again where that fails.
    fn put_away(&mut self) {
        if let Some(Overlay::Form(kind, f)) = self.app.overlay.take()
            && let Some((id, _)) = f.busy
        {
            self.app.closed_forms.insert(id, (kind, f));
        }
    }

    /// Opens the form that makes the VM `name`, whose work runs; whether there was one.
    fn open_making(&mut self, name: &str) -> bool {
        let app = &mut self.app;
        let Some(step) = app.activity.get(name).cloned() else {
            return false;
        };
        let made_by =
            |f: &(FormKind, Form)| matches!(f.0, FormKind::Create(_)) && f.1.text("name") == name;
        let Some(id) = (app.closed_forms.iter()).find_map(|(id, f)| made_by(f).then_some(*id))
        else {
            return false;
        };
        if let Some((kind, mut f)) = app.closed_forms.remove(&id) {
            f.busy = Some((id, step));
            app.overlay = Some(Overlay::Form(kind, f));
        }
        true
    }

    /// Goes on where the question whether to close the window took the place of something.
    fn go_back(&mut self) {
        match self.under.take() {
            // Its work may have ended meanwhile.
            Some(Overlay::Form(kind, f)) => match f.busy {
                Some((id, _)) => {
                    if let Some((kind, f)) = self.app.closed_forms.remove(&id) {
                        self.app.overlay = Some(Overlay::Form(kind, f));
                    }
                }
                None => self.app.overlay = Some(Overlay::Form(kind, f)),
            },
            other => self.app.overlay = other,
        }
    }

    /// Selects a VM just made once it is in the list, as the terminal interface does as it draws.
    fn select_made(&mut self) {
        if let Some(name) = self.app.pending_select.clone()
            && let Some(i) = self.app.rows.iter().position(|r| r.name == name)
        {
            self.app.table.select(Some(i));
            self.app.pending_select = None;
        }
    }

    fn ask(&mut self, ask: Ask) {
        match &ask {
            Ask::Focus(on) => {
                let came = *on && !self.focused;
                self.focused = *on;
                if came {
                    self.pictured = None;
                    self.reload();
                    // What was begun may go on yet, so it is looked at each time until it is done.
                    if self.mending && self.checks.is_some() {
                        self.check_host();
                    }
                    // A terminal may have renewed them meanwhile.
                    if self.services.is_some() {
                        self.look_at_services();
                    }
                    if self.app.overlay.is_none()
                        && !self.offered
                        && let Some(exe) = update::binary_replaced()
                    {
                        self.offered = true;
                        self.app.restart_offer(exe);
                    }
                }
                return;
            }
            Ask::Look if self.app.last_state.elapsed() > Duration::from_secs(1) => {
                return self.reload();
            }
            Ask::Reload => self.reload(),
            Ask::Create(_) | Ask::Downloads => self.put_away(),
            // The window asked to close again, while that is asked.
            Ask::Quit if self.asks_to_quit() => return,
            Ask::Quit if !self.app.activity.is_empty() && self.under.is_none() => {
                let open = self.app.overlay.take();
                if let Some(Overlay::Form(kind, f)) = &open
                    && let Some((id, _)) = f.busy
                {
                    self.app.closed_forms.insert(id, (kind.clone(), f.clone()));
                }
                self.under = open;
            }
            Ask::Select(name) if self.open_making(name) => return,
            _ => {}
        }
        let app = &mut self.app;
        match ask {
            Ask::Focus(_) | Ask::Look => {}
            Ask::Select(name) => {
                if let Some(i) = app.rows.iter().position(|r| r.name == name) {
                    app.table.select(Some(i));
                    app.read_problems();
                } else {
                    app.say(&format!("there is no VM named {name}"), Level::Error);
                }
            }
            Ask::Vm(name, VmCommand::View) => self.in_terminal(&["view", &name]),
            Ask::Vm(name, VmCommand::ViewLogs) => app.open_log(&name, false),
            Ask::Vm(name, c) => {
                app.menu_command(&name, c);
                if c == VmCommand::Stop
                    && app.activity.contains_key(&name)
                    && let Some(vm) = app.vm_named(&name)
                    && let Some(asked_for) = runtime::told_after(&vm)
                {
                    self.stopping.insert(name, (Instant::now(), asked_for));
                }
            }
            Ask::Shortcut(name) => self.shortcut(name),
            Ask::Eject(name) => self.eject(&name),
            Ask::Watch(sight) => {
                let vm = |s: &Option<Sight>| s.as_ref().map(|s| s.vm.clone());
                if vm(&sight) != vm(&self.sight) {
                    // The window let go of the picture it had.
                    (self.pictured, self.told) = (None, None);
                }
                self.sight = sight;
            }
            Ask::Picture(vm) => self.picture(vm, true),
            Ask::Sound { vm: name, heard } => {
                let Some(vm) = app.vm_named(&name) else {
                    return;
                };
                app.spawn(&name, "turning its audio on", move |_| {
                    let hear = |vm: &mut Vm| {
                        vm.config.audio.hear(Some(heard));
                        Ok(())
                    };
                    let (vm, ()) = Vm::change(&vm.dir, hear)?;
                    let from = match runtime::running(&vm) {
                        true => " from its next start",
                        false => "",
                    };
                    Ok(format!("{}'s audio is on{from}", vm.name()))
                });
            }
            // The one Ctrl-C the terminal interface has for it.
            Ask::StartNow => {
                crate::os::take_first_interrupt();
            }
            Ask::SaveScript => match app.overlay.take() {
                Some(Overlay::Text {
                    title,
                    lines,
                    scroll,
                    kind: kind @ TextKind::Command { .. },
                }) => app.text_key(KeyCode::Char('w').into(), title, lines, scroll, kind),
                other => app.overlay = other,
            },
            Ask::Create(kind) => {
                let profile = Profile::supported_on(app.host)
                    .iter()
                    .find(|p| p.id() == kind);
                match profile {
                    _ if app.offer_restart() => {}
                    Some(&p) => app.act(Action::Create(p)),
                    None => app.say(crate::host::UNSUPPORTED, Level::Error),
                }
            }
            Ask::Submit(form) => self.submit(form),
            Ask::Close => {
                // The name of a snapshot is asked over the list of them.
                let list = match &app.overlay {
                    Some(Overlay::Form(FormKind::Snapshot { vm, .. }, _)) => Some(vm.clone()),
                    _ => None,
                };
                self.put_away();
                self.go_back();
                if let Some(vm) = list.filter(|_| self.app.overlay.is_none()) {
                    self.app.open_snapshots_of(&vm);
                }
                self.app.open_waiting();
            }
            Ask::Answer(to, i) => {
                if let Some(Overlay::Confirm { title, options, .. }) = &app.overlay
                    && *title == to
                    && let Some((_, action)) = options.get(i).cloned()
                {
                    app.overlay = None;
                    app.act(action);
                    if self.app.overlay.is_none() {
                        self.go_back();
                    }
                    self.under = None;
                    self.app.open_waiting();
                }
            }
            // One that is no longer in the list, as it was pulled out or given meanwhile, is left:
            // the list says so by now.
            Ask::Give(key) => match app.overlay.take() {
                Some(Overlay::Usb { vm, devices, at }) => {
                    let mut rows = app.usb_rows(&vm, &devices).into_iter();
                    match rows.find(|r| r.key() == key) {
                        Some(r) => app.usb_key(KeyCode::Char(' ').into(), vm, devices, Some(r)),
                        None => app.overlay = Some(Overlay::Usb { vm, devices, at }),
                    }
                }
                Some(Overlay::Disks { vm, found, own, at }) => {
                    let mut rows = app.disks_rows(&vm, &found).into_iter();
                    match rows.find(|r| r.key() == key) {
                        Some(r) => {
                            app.disks_key(KeyCode::Char(' ').into(), vm, found, own, Some(r))
                        }
                        None => app.overlay = Some(Overlay::Disks { vm, found, own, at }),
                    }
                }
                other => app.overlay = other,
            },
            Ask::TakeSnapshot => self.snapshot_key(KeyCode::Char('t'), None),
            Ask::RestoreSnapshot(s) => self.snapshot_key(KeyCode::Enter, Some(&s)),
            Ask::RenameSnapshot(s) => self.snapshot_key(KeyCode::Char('n'), Some(&s)),
            Ask::DeleteSnapshot(s) => self.snapshot_key(KeyCode::Char('d'), Some(&s)),
            Ask::Downloads => app.open_downloads(),
            Ask::DeleteDownload(name) => {
                if let Some(Overlay::Downloads { items, .. }) = &app.overlay
                    && let Some(i) = items.iter().position(|i| i.name() == name)
                {
                    let items = items.clone();
                    app.overlay = None;
                    app.downloads_key(KeyCode::Char('d').into(), items, i);
                }
            }
            Ask::Hush => app.status = None,
            Ask::OtherLog => {
                if let Some(Overlay::Text {
                    kind: TextKind::Log { vm, serial },
                    ..
                }) = &app.overlay
                {
                    let (vm, serial) = (vm.clone(), !*serial);
                    app.open_log(&vm, serial);
                }
            }
            Ask::Reload => match &app.overlay {
                Some(Overlay::Snapshots { vm, .. }) => {
                    let vm = vm.clone();
                    app.open_snapshots_of(&vm);
                }
                Some(Overlay::Downloads { .. }) => app.open_downloads(),
                Some(Overlay::Text {
                    kind: TextKind::Log { vm, serial },
                    ..
                }) => {
                    let (vm, serial) = (vm.clone(), *serial);
                    app.open_log(&vm, serial);
                }
                _ => {}
            },
            Ask::Check => self.check_host(),
            Ask::TurnOn => self.turn_on(),
            Ask::Mend => self.mend(),
            Ask::RenewServices => self.renew_services(),
            Ask::ServicesLater => self.put_services_off(),
            Ask::Update => app.ask_update(),
            Ask::Quit => app.try_quit(),
        }
    }

    /// Submits the open form as `f` has it filled in, as the terminal interface does at its key.
    fn submit(&mut self, mut f: Form) {
        let app = &mut self.app;
        match app.overlay.take() {
            Some(Overlay::Form(kind, open)) if open.busy.is_none() => {
                f.error = None;
                // A name for a VM that was given none, by which its form is found again too.
                let unnamed = matches!(kind, FormKind::Create(_)) && f.text("name").is_empty();
                if unnamed {
                    let macos = match f.is_shown("macos") && f.choice("source") == "download" {
                        true => f.choice("macos"),
                        false => String::new(),
                    };
                    let base = if macos.is_empty() { UNNAMED } else { &macos };
                    f.set_text("name", &app.free_name(base));
                }
                match app.submit(&kind, &mut f) {
                    Ok(()) if f.busy.is_none() => {}
                    Ok(()) => app.overlay = Some(Overlay::Form(kind, f)),
                    Err(e) => {
                        if unnamed {
                            f.set_text("name", "");
                        }
                        f.error = Some(format!("{e:#}"));
                        app.overlay = Some(Overlay::Form(kind, f));
                    }
                }
                app.open_waiting();
            }
            other => app.overlay = other,
        }
    }

    /// The key `code` on the open list of snapshots, the one named `name` selected; nothing where
    /// it has none of that name.
    fn snapshot_key(&mut self, code: KeyCode, name: Option<&str>) {
        if let Some(Overlay::Snapshots { vm, items, .. }) = &self.app.overlay
            && let Some(i) = match name {
                Some(name) => items.iter().position(|(s, _)| s.name == name),
                None => Some(0),
            }
        {
            let (vm, items) = (vm.clone(), items.clone());
            self.app.overlay = None;
            self.app.snapshots_key(code.into(), vm, items, i);
        }
    }

    /// Whether the open question is the one that closing the window asks while work runs.
    fn asks_to_quit(&self) -> bool {
        matches!(&self.app.overlay, Some(Overlay::Confirm { options, .. })
            if options.iter().any(|(_, a)| matches!(a, Action::Quit)))
    }

    /// In how many seconds from its start the VM `name`'s shutdown no longer waits for what macOS
    /// asks of unsaved work, while that is to come.
    fn save_within(&self, name: &str) -> Option<u64> {
        let (began, after) = self.stopping.get(name)?;
        let asks = |step: &String| step != runtime::ENDING;
        (self.app.activity.get(name).is_some_and(asks) && began.elapsed() < *after)
            .then_some(after.as_secs())
    }

    fn eject(&mut self, name: &str) {
        let vm = name.to_string();
        self.app.spawn(name, "taking the installer out", move |p| {
            let mut vm = Registry::load()?.open(&vm)?;
            let offline = runtime::install_guide(&vm).is_some_and(|g| g.offline);
            let mut said = set_installer(&mut vm, None, p)?;
            if offline && !vm.config.network.enabled {
                Vm::change(&vm.dir, |vm| {
                    vm.config.network.enabled = true;
                    Ok(())
                })?;
                said.push_str("; its network is on again from its next start");
            }
            Ok(said)
        });
    }

    /// How long until the screen the window shows is to be looked at again: often while its VM
    /// starts, so that the window has macOS's desktop soon after it shows, and seldom from then on.
    /// Without the focus, which it often loses to the VM's own window, it follows the start alone.
    /// None where nothing is to be looked at.
    fn next_picture(&self) -> Option<Duration> {
        let (_, since) = self.seen.get(&self.sight.as_ref()?.vm)?;
        let every = match (since.elapsed() < STARTS_FOR, self.focused) {
            (true, _) => WHILE_IT_STARTS,
            (false, true) => ONCE_IT_RUNS,
            (false, false) => return None,
        };
        Some(
            self.pictured
                .map_or(Duration::ZERO, |t| every.saturating_sub(t.elapsed())),
        )
    }

    /// Looks at the screen the window shows where that is due. The thread wakes for the VMs' states
    /// already, each second at the most.
    fn picture_if_due(&mut self) {
        let runs = (self.app.rows.iter()).filter_map(|r| Some((r.name.clone(), r.pid?)));
        self.seen = runs
            .map(|(vm, pid)| {
                let was = self.seen.get(&vm).filter(|s| s.0 == pid);
                let since = was.map_or_else(Instant::now, |s| s.1);
                (vm, (pid, since))
            })
            .collect();
        if !self.picturing
            && self.next_picture().is_some_and(|t| t.is_zero())
            && let Some(vm) = self.sight.as_ref().map(|s| s.vm.clone())
        {
            self.picture(vm, false);
        }
    }

    /// Takes a picture of the VM's first display, on a thread of its own, unless one is being
    /// taken: then one that was `asked` for is taken after it.
    fn picture(&mut self, name: String, asked: bool) {
        let Some(vm) = self.app.vm_named(&name) else {
            return;
        };
        if !self.app.runs(&name) {
            return;
        }
        if self.picturing {
            if asked {
                self.picture_next = Some(name);
            }
            return;
        }
        self.picturing = true;
        self.pictured = Some(Instant::now());
        let (w, h) = self.sight.as_ref().map_or((1280, 800), |s| s.most);
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let cut = screen::Cut {
                area: None,
                max: (Some(w.max(1)), Some(h.max(1))),
            };
            let r = screen::FrameDir::new().and_then(|d| screen::picture(&vm, 0, &cut, &d));
            let r = r.map_err(|e| format!("{e:#}")).map(|p| Screen {
                vm: name.clone(),
                width: p.w,
                height: p.h,
                rgba: (p.rgb.as_chunks::<3>().0.iter())
                    .flat_map(|[r, g, b]| [*r, *g, *b, 255])
                    .collect(),
            });
            let _ = tx.send(Event::Picture(name, asked, r));
        });
    }

    /// Has a thread look at this computer as reims-ctl doctor does.
    fn check_host(&mut self) {
        self.checking = true;
        let (host, tx) = (self.app.host, self.tx.clone());
        std::thread::spawn(move || {
            let gpus = match host.os {
                Os::Linux | Os::Windows => crate::gpu::list(),
                _ => Vec::new(),
            };
            let lines = cli::doctor_checks(host, &gpus);
            let _ = tx.send(Event::Checks(checks::checks_of(host, &lines)));
        });
    }

    /// Sends the person to where the first check that says how is mended.
    fn mend(&mut self) {
        let mut checks = self.checks.iter().flatten();
        let Some(mend) = checks.find_map(|c| c.mend.clone()) else {
            return;
        };
        let (done, said) = match &mend {
            Mend::Install(command) => (
                terminal::brew(command),
                format!("{command} runs in a terminal window"),
            ),
            Mend::GetHomebrew => (
                terminal::homebrew_page(),
                "Homebrew's page is open in your browser".to_string(),
            ),
        };
        self.mending = done.is_ok();
        match done {
            Ok(()) => self.app.say(&said, Level::Info),
            Err(e) => self.app.say(&format!("{e:#}"), Level::Warn),
        }
    }

    /// Has a thread wait for Windows, which asks for an administrator first.
    fn turn_on(&mut self) {
        let offered = |c: &Check| c.can_turn_on;
        if self.turning_on || !self.checks.iter().flatten().any(offered) {
            return;
        }
        self.turning_on = true;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            #[cfg(windows)]
            let r = hypervisor::turn_on().map_err(|e| format!("{e:#}"));
            #[cfg(not(windows))]
            let r = Err("this isn't Windows".to_string());
            let _ = tx.send(Event::TurnedOn(r));
        });
    }

    /// Has a thread make a shortcut to the VM `name`: macOS may ask the person first whether
    /// reims-ctl may use the desktop.
    fn shortcut(&self, name: String) {
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = crate::app_entry::shortcut(&name)
                .map(|file| paths::tilde(&file))
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(Event::Shortcut(name, r));
        });
    }

    /// The QEMUs of the VMs that run.
    fn running(&self) -> Vec<i32> {
        self.app.rows.iter().filter_map(|r| r.pid).collect()
    }

    fn renewing(&self) -> bool {
        self.services.as_ref().is_some_and(|s| s.busy)
    }

    /// Has a thread look for services of an earlier reims-ctl on this computer.
    fn look_at_services(&mut self) {
        if self.app.host.os != Os::Linux || self.renewing() {
            return;
        }
        self.services_ran = self.running();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let services = bluetooth_sharing::renewal().map(|said| Services {
                said: out_of_date(&said),
                touches: bluetooth_sharing::renewal_touches()
                    .map(|t| format!("During the update: {}", plain(&t))),
                put_off: bluetooth_sharing::renewal_put_off(),
                busy: false,
            });
            let _ = tx.send(Event::Services(services));
        });
    }

    /// Has a thread install them again, for which the desktop asks for the person's password in a
    /// window of its own; where it can't, a terminal window does.
    fn renew_services(&mut self) {
        let Some(services) = self.services.as_mut().filter(|s| !s.busy) else {
            return;
        };
        services.busy = true;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = bluetooth_sharing::renew(bluetooth_sharing::Asks::Window);
            let why = |e: anyhow::Error| {
                (!e.is::<bluetooth_sharing::NoDialog>()).then(|| format!("{e:#}"))
            };
            let _ = tx.send(Event::Renewed(r.map_err(why)));
        });
    }

    fn put_services_off(&mut self) {
        let Some(services) = self.services.as_mut().filter(|s| !s.busy) else {
            return;
        };
        services.put_off = true;
        // One that can't be kept is asked about again when the window opens again.
        let _ = bluetooth_sharing::put_off_renewal();
        self.app.say(LATER, Level::Info);
    }

    /// Does what the App left for a terminal: a command that asks there, or shows its work there,
    /// runs in a terminal of its own, or is told, to run by hand, where none opens.
    fn on_no_terminal(&mut self) {
        let app = &mut self.app;
        let mut args: Option<Vec<&str>> = None;
        if std::mem::take(&mut app.update_requested) {
            app.quit = false;
            let mut a = vec!["update"];
            if let Some(c) = app.update_channel.take() {
                a.extend(["--channel", c.name()]);
            }
            args = Some(a);
        }
        if app.pending_sharing.take().is_some() {
            args = Some(vec!["bluetooth-sharing", "install"]);
        }
        app.pending_view = None;
        if let Some((vm, _)) = app.pending_page.take() {
            app.open_log(&vm, false);
        }
        if let Some(args) = args {
            self.in_terminal(&args);
        }
    }

    /// Runs `reims-ctl` with `args` in a terminal window, or shows what to run in one.
    fn in_terminal(&mut self, args: &[&str]) {
        let app = &mut self.app;
        let said = format!("reims-ctl {}", args.join(" "));
        match terminal::run(args) {
            Ok(()) => app.say(&format!("{said} runs in a terminal window"), Level::Info),
            Err(e) => {
                app.overlay = Some(Overlay::Text {
                    title: "Run this in a terminal".into(),
                    lines: vec![said, String::new(), format!("No terminal opened: {e:#}")],
                    scroll: 0,
                    kind: TextKind::Help,
                });
            }
        }
    }

    fn board(&self) -> Board {
        let app = &self.app;
        let selected = app.selected_name();
        let mut vms: Vec<Card> = (app.rows.iter())
            .map(|r| self.card(r, selected.as_ref() == Some(&r.name)))
            .collect();
        for (name, step) in &app.activity {
            if !app.rows.iter().any(|r| &r.name == name) {
                vms.push(Card {
                    name: name.clone(),
                    look: Look::Busy,
                    word: plain(step),
                    making: true,
                    ..Card::default()
                });
            }
        }
        let progress =
            |s: &str| (app.activity.iter()).any(|(vm, step)| s == format!("{vm}: {step}"));
        Board {
            host: app.host.os.to_string(),
            version: VERSION.to_string(),
            kinds: (Profile::supported_on(app.host).iter())
                .map(|p| {
                    let runs = crate::engine::known(*p, app.host);
                    Kind {
                        id: p.id(),
                        label: macos_of(*p),
                        how: runs.describe(*p, app.host),
                        slow: (runs.emulates(*p, app.host)).then(|| slow(*p, app.host)),
                        why_not: cannot_make(*p, app.host),
                    }
                })
                .collect(),
            vms,
            selected,
            status: (app.status.as_ref())
                .filter(|(s, _)| !progress(s))
                .map(|(s, level)| (plain(app.brief.as_ref().unwrap_or(s)), tone(*level))),
            dialog: self.dialog(),
            checks: self.checks.clone(),
            checking: self.checking,
            turning_on: self.turning_on,
            services: self.services.clone(),
            no_update: self.no_update.as_deref().map(plain),
        }
    }

    fn card(&self, r: &VmRow, selected: bool) -> Card {
        let app = &self.app;
        let step = app.activity.get(&r.name);
        let (look, word) = match (step, &r.vm) {
            (Some(step), _) => (Look::Busy, plain(step)),
            (None, Err(_)) if r.missing() => (Look::Broken, "missing".into()),
            (None, Err(_)) => (Look::Broken, "can't be read".into()),
            (None, Ok(vm)) => {
                let state = State::of(vm, r.pid.is_some(), r.paused.is_some());
                let word = match (state, &r.paused) {
                    (State::Paused, Some(why)) => why.short(),
                    (State::Running, _) if r.reset.is_some() => "waits for the GPU",
                    _ => state.word(),
                };
                let look = match state {
                    State::Suspending => Look::Busy,
                    State::Paused => Look::Paused,
                    State::Running => Look::Running,
                    State::Suspended => Look::Suspended,
                    State::Stopped => Look::Stopped,
                };
                (look, word.to_string())
            }
        };
        let config = r.vm.as_ref().ok().map(|vm| &vm.config);
        let mut menu = app.menu_of(r, false);
        // The menu of one in the list alone needs Delete's; the page of the selected one the rest.
        let mut blocked: Vec<(VmCommand, String)> = (menu.iter())
            .filter(|(c, _)| selected || *c != VmCommand::Suspend)
            .filter_map(|(c, _)| Some((*c, plain(&app.blocked(r, *c)?))))
            .collect();
        for (c, label, why) in app.at_another_time(r) {
            menu.push((c, label));
            blocked.push((c, why));
        }
        Card {
            name: r.name.clone(),
            look,
            word,
            making: false,
            save_within: self.save_within(&r.name),
            running: r.pid.is_some(),
            starting: step.is_some() && app.starting.contains_key(&r.name),
            start_now: step.is_some_and(|s| s.contains(crate::compact::NOW)),
            shown: self.began(r).is_some_and(|b| b.shown),
            cpus: config.map_or(0, |c| c.cpus),
            memory: config.map_or(String::new(), |c| format_mib(c.memory_mib)),
            menu: (menu.into_iter())
                .map(|(c, label)| (c, label.to_string()))
                .collect(),
            blocked,
            more: selected.then(|| self.more(r)),
        }
    }

    /// What the start of the QEMU that `r` runs in said, where it was started here.
    fn began(&self, r: &VmRow) -> Option<&Began> {
        (self.app.began.get(&r.name)).filter(|b| r.pid == Some(b.pid))
    }

    fn more(&self, r: &VmRow) -> More {
        let vm = match &r.vm {
            Ok(vm) => vm,
            Err(e) => {
                return More {
                    state: e.clone(),
                    facts: vec![("directory".into(), paths::tilde(&r.dir))],
                    problems: r.missing().then(|| MISSING.into()).into_iter().collect(),
                    ..More::default()
                };
            }
        };
        let mut facts = describe(vm, self.app.host, r.paused.as_ref());
        let state = plain(&facts.remove(0).1);
        let facts = facts.into_iter().filter_map(|(k, v)| fact(vm, k, v));
        let of_audio = vm.config.incompatibilities();
        let mut problems: Vec<Problem> = Vec::new();
        let began = self.began(r);
        for p in (r.reset.iter())
            .chain(r.problems.iter().flatten())
            .chain(began.iter().flat_map(|b| &b.heed))
            // Many a PC has no microphone, which is nothing to mend in the VM: This computer says it.
            .filter(|p| *p != crate::qemu::NO_MICROPHONE)
        {
            let no_sound = of_audio.contains(p);
            let said = match no_sound {
                true => NO_SOUND.to_string(),
                false => plain(p),
            };
            let p = Problem { said, no_sound };
            if !problems.contains(&p) {
                problems.push(p);
            }
        }
        if began.is_some_and(|b| b.cut.is_some()) {
            problems.push(CUT.into());
        }
        let saved = crate::suspend::since(vm).filter(|_| r.pid.is_none());
        let state = match &saved {
            Some(since) => {
                let since = when(since, &crate::os::now_stamp("%Y-%m-%d"));
                Words::new(
                    format!("suspended since {since}"),
                    "Resume VM brings it back where it was.",
                )
            }
            None => {
                let (state, heed) = state_in_words(&state, r.paused.is_some());
                // How the last run ended, and to start it again, is no word for one that starts.
                let starts = r.pid.is_none() && self.app.starting.contains_key(&r.name);
                if let Some(heed) = heed.filter(|_| !starts) {
                    problems.insert(0, heed.as_str().into());
                }
                state
            }
        };
        More {
            state: state.said,
            about: state.more,
            warn: saved.map(|_| crate::suspend::before_an_update_in_short(vm)),
            facts: facts.collect(),
            problems,
            looked: r.problems.is_some(),
            started: (began.iter())
                .flat_map(|b| b.done.iter().chain(&b.cut))
                .map(|s| plain(s))
                .collect(),
            guide: runtime::install_guide(vm),
        }
    }

    fn dialog(&self) -> Option<Dialog> {
        let app = &self.app;
        Some(match app.overlay.as_ref()? {
            Overlay::Form(kind, f) => {
                let mut form = f.clone();
                form.busy = None;
                form.error = None;
                for field in &mut form.fields {
                    field.help = plain(&field.help);
                    field.tip = field.tip.as_deref().map(plain);
                    if let Some((_, said)) = &mut field.over {
                        *said = plain(said);
                    }
                }
                Dialog::Form {
                    id: f.id,
                    purpose: match kind {
                        FormKind::Create(p) => Purpose::Create(p.id()),
                        FormKind::Edit(vm) => Purpose::Edit(vm.clone()),
                        FormKind::Snapshot { vm, rename } => Purpose::Snapshot {
                            vm: vm.clone(),
                            rename: rename.is_some(),
                        },
                    },
                    form: Box::new(form),
                    busy: f.busy.as_ref().map(|(_, step)| plain(step)),
                    error: f.error.as_deref().map(plain),
                }
            }
            Overlay::Text {
                title, lines, kind, ..
            } => Dialog::Text {
                title: title.split("  (").next().unwrap_or(title).to_string(),
                text: lines.join("\n"),
                kind: match kind {
                    TextKind::Command { .. } => TextOf::Command,
                    TextKind::Log { serial, .. } => TextOf::Log { serial: *serial },
                    TextKind::Help => TextOf::Note,
                },
            },
            Overlay::Confirm {
                title,
                body,
                options,
                ..
            } => {
                let shares = |(_, a): &(_, Action)| matches!(a, Action::InstallSharing(_));
                let words = match options.iter().any(shares) {
                    true => bluetooth_sharing::in_short_here(app.host),
                    false => Words::of(body),
                };
                let words = words.map(plain);
                Dialog::Question {
                    title: title.clone(),
                    body: words.said,
                    more: words.more,
                    answers: options.iter().map(|(l, a)| answer(l, a)).collect(),
                }
            }
            Overlay::Downloads { items, .. } => Dialog::Downloads {
                rows: (items.iter())
                    .map(|i| Download {
                        name: i.name(),
                        what: i.what.clone(),
                        known: i.what != crate::downloads::UNKNOWN,
                        size: crate::downloads::size(i.bytes).to_string(),
                        in_use: i.in_use.as_deref().map(plain),
                    })
                    .collect(),
                total: crate::downloads::size(items.iter().map(|i| i.bytes).sum()).to_string(),
            },
            Overlay::Usb { vm, devices, .. } => {
                let rows = app.usb_rows(vm, devices);
                let max = app.usb_most(vm);
                given(vm, false, usb_view(vm, max, app.runs(vm), &rows, devices))
            }
            Overlay::Disks { vm, found, own, at } => {
                let rows = app.disks_rows(vm, found);
                // What lets QEMU open each disk that this user can't, not the selected one's alone.
                let _ = at;
                let most = (app.vm_named(vm))
                    .and_then(|vm| vm.config.q35)
                    .map_or(0, |q| q.host_disk_ports().len());
                let running = app.runs(vm);
                let mut view = disks_view(vm, running, &rows, own, most, None);
                for i in 0..rows.len() {
                    let hint = disks_view(vm, running, &rows, own, most, Some(i)).hints;
                    let hint = hint.join("\n");
                    if !hint.is_empty() && !view.hints.contains(&hint) {
                        view.hints.push(hint);
                    }
                }
                given(vm, true, view)
            }
            Overlay::Snapshots { vm, items, .. } => Dialog::Snapshots {
                vm: vm.clone(),
                wait: app.snapshots_wait(vm).as_deref().map(plain),
                rows: (items.iter())
                    .map(|(s, held)| Shot {
                        name: s.name.clone(),
                        taken: s.taken.clone(),
                        space: held.describe(),
                    })
                    .collect(),
                left_out: (app.vm_named(vm).iter())
                    .flat_map(crate::snapshot::left_out)
                    .map(|o| format!("{} ({})", paths::tilde(&o.path), o.why))
                    .collect(),
            },
            // The window has menus of its own.
            Overlay::Menu { .. } => return None,
        })
    }
}

fn tone(level: Level) -> Tone {
    match level {
        Level::Info => Tone::Info,
        Level::Ok => Tone::Ok,
        Level::Warn => Tone::Warn,
        Level::Error => Tone::Error,
    }
}

fn given(vm: &str, disks: bool, v: GivenView) -> Dialog {
    Dialog::Given {
        vm: vm.to_string(),
        disks,
        intro: plain(&v.intro),
        none: v.none.as_deref().map(plain),
        rows: (v.rows.into_iter())
            .map(|r| Device {
                key: r.key,
                name: r.name,
                what: r.what,
                notes: (r.notes.iter())
                    .filter(|n| !r.why.as_ref().is_some_and(|w| repeats(&w.joined(" "), n)))
                    .map(|n| plain(n))
                    .collect(),
                given: r.given,
                here: r.here,
                why_not: r.why.as_ref().map(|w| w.map(plain)),
            })
            .collect(),
        hints: v.hints.iter().map(|h| plain(h)).collect(),
    }
}

/// Whether the note `n` of a device or a disk says what `why`, for which it can't be given, does.
fn repeats(why: &str, n: &str) -> bool {
    why.contains(n) || ["holds ", "no link in "].iter().any(|s| n.starts_with(s))
}

/// The name of a new VM that was given none, where its macOS is not named either, as of an IPSW or
/// a disk; [`App::free_name`] adds a number where a VM has it.
const UNNAMED: &str = "macos";

/// The answer `label` of a question, which does `action`.
fn answer(label: &str, action: &Action) -> Answer {
    Answer {
        label: label.to_string(),
        grave: matches!(
            action,
            Action::Delete {
                keep_files: false,
                ..
            } | Action::ForceStop(_)
                | Action::RestoreSnapshot { .. }
                | Action::DeleteSnapshot { .. }
                | Action::DeleteDownload(_)
        ),
        cancels: matches!(
            action,
            Action::None | Action::Snapshots(_) | Action::Downloads | Action::Usb { .. }
        ),
    }
}

/// How long after its start a VM's screen is looked at often: macOS shows its desktop, or asks for
/// the password, within a minute or two.
const STARTS_FOR: Duration = Duration::from_secs(180);
const WHILE_IT_STARTS: Duration = Duration::from_secs(3);
const ONCE_IT_RUNS: Duration = Duration::from_secs(20);

/// The picture `p` as a number, which another has another of.
fn number(p: &Screen) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    (&p.vm, p.width, p.height, &p.rgba).hash(&mut h);
    h.finish()
}

/// What the window says of a VM without sound devices ([`crate::vm::VmConfig::incompatibilities`]),
/// beside what gives it them.
const NO_SOUND: &str = "Audio is off, so Safari in this VM can't play streaming video, such as \
                        YouTube.";

/// What the window says of a VM that this computer's shutdown cuts the power of
/// ([`runtime::launch_note`]).
const CUT: &str = "Shut this VM down before this computer, or its unsaved work is lost.";

/// What is said once the person put an update of [`Services`] off.
const LATER: &str = "you can update them at any time under This computer";

/// That a VM of `p` is emulated on `host`, and why where that is known.
fn slow(p: Profile, host: Host) -> String {
    let why = crate::engine::why_slow(p, host).map_or(String::new(), |why| format!(" {why}"));
    format!(
        "{} is emulated here, and several times slower.{why}",
        macos_of(p)
    )
}

/// The macOS that a VM of `p` runs, as a person knows it.
fn macos_of(p: Profile) -> &'static str {
    match p {
        Profile::Q35X86_64 => "Intel macOS",
        Profile::VmappleArm64 => "Apple silicon macOS",
    }
}

/// `line`, a VM's state ([`runtime::state_line`]), and what explains it; and what is for the page
/// itself, where it says what to do about it: of one that stands still (`paused`), and of one that
/// ended by a fault.
fn state_in_words(line: &str, paused: bool) -> (Words, Option<String>) {
    let Some((state, why)) = line.split_once(": ") else {
        return (Words::new(line, ""), None);
    };
    let named = why.starts_with("macOS") || why.starts_with("reims-");
    let why = match named {
        true => format!("{}.", why.trim_end_matches('.')),
        false => crate::form::sentence(why),
    };
    match paused || why.contains(". ") {
        true => (Words::new(state, ""), Some(why)),
        // How one was turned off is nobody's question.
        false if state == "stopped" => (Words::new(state, ""), None),
        false => (Words::new(state, why), None),
    }
}

/// `stamp`, a "2026-12-25 09:14:03", by its time alone where it is of `today`, and without its
/// seconds.
fn when(stamp: &str, today: &str) -> String {
    let short = stamp.rsplit_once(':').map_or(stamp, |(minutes, _)| minutes);
    let time = short.strip_prefix(today).unwrap_or(short);
    time.trim().to_string()
}

/// The setting `k` of `vm` as the window lists it, its value `v` in fewer words; None for what the
/// page has at its top.
fn fact(vm: &Vm, k: String, v: String) -> Option<(String, String)> {
    let c = &vm.config;
    let same = |of: &str| v == of;
    let up_to = |end: &str| v.split(end).next().unwrap_or(&v).to_string();
    let v = match k.as_str() {
        "cpus" if same(&c.cpus.to_string()) => return None,
        "memory" => return None,
        "kind" => macos_of(c.profile).into(),
        "graphics" => up_to(","),
        "display" | "displays" => up_to(", whose "),
        "gpu" if v.starts_with("automatic: the only GPU") => "automatic".into(),
        // In the VM's own directory, which is a line of its own.
        "opencore" => match v.strip_prefix(paths::tilde(&vm.dir).as_str()) {
            Some(name) => name.trim_start_matches(['/', '\\']).into(),
            None => v,
        },
        _ => v,
    };
    Some((k, v))
}

/// What [`bluetooth_sharing::renewal`] says in a few words, without the command that a button stands
/// for.
fn out_of_date(said: &str) -> String {
    let what = said.split_once(": ").map_or(said, |(what, _)| what);
    let said = plain(what).replace("from an earlier version of reims-vgpu", "out of date");
    said.trim_start_matches("this computer's ").to_string()
}

/// What the terminal interface's texts say of its keys, and what a window says in its place.
const KEYED: &[(&str, &str)] = &[
    // The window has a button of its own for a suspended VM: Resume VM.
    (
        "until it is back. Start it first",
        "until it is back. Resume it first",
    ),
    (
        "is suspended. Start it, then",
        "is suspended. Resume it, then",
    ),
    (runtime::KEYS_SENT, "asked macOS to shut down"),
    (runtime::ENDING, "macOS is off; the VM is still closing"),
    (" (Ctrl-C starts the VM now)", ""),
    (" Ctrl-C starts the VM now, on its disk as it is", ""),
    ("; v shows its screen in this terminal", ""),
    (
        "(in the interface, clear Installer image in its edit form, e)",
        "(or clear Installer image in the VM's settings)",
    ),
    (
        "the build's output shows here",
        "the build's output shows in a terminal window",
    ),
    (" (Tab completes)", ""),
    (" · s starts it, and its first start", ". Its first start"),
    (" · s starts it", ". Start it when you're ready"),
    (": s starts it", ""),
    (": R resumes it", ": resume it"),
    (
        ": K powers it off, then s starts it again",
        ": power it off, then start it again",
    ),
    (
        "Esc stops nothing once it starts; quitting reims-ctl does, and leaves no snapshot.",
        "Closing this view stops nothing once it starts; quitting reims-ctl does, and leaves no \
         snapshot.",
    ),
    (
        "(D lists what's kept)",
        "(Downloads, in the menu, lists what's kept)",
    ),
    (
        "(after a change to it, U makes the image again)",
        "(after a change to it, Make a new OpenCore image, in the VM's menu, makes the image \
         again)",
    ),
    (
        "(b makes a bug report of them)",
        "(Write a bug report, in the VM's menu, takes them along)",
    ),
    (" (e changes it)", " (its settings change it)"),
];

/// The commands that the terminal interface's texts name for what a window has a place for, and
/// what it says in their place. `{}` stands for what each VM has its own of, its name first.
const COMMANDS: &[(&str, &str)] = &[
    ("with reims-ctl set {} --memory SIZE", "in its settings"),
    (
        "use reims-ctl set {} --gpu (reims-ctl gpus lists them)",
        "choose it in its settings",
    ),
    (
        "`reims-ctl gpus` lists the GPUs, and `reims-ctl set {} --gpu NUMBER` gives the VM the one \
         your screen is plugged into",
        "choose the one your screen is plugged into in its settings",
    ),
    (
        "`reims-ctl set {}` gives the VM that GPU",
        "choose it in its settings",
    ),
    (
        "run reims-ctl stop {}, then start it again",
        "stop it, then start it again",
    ),
    (
        "press U in reims-ctl or run reims-ctl update-opencore {}.",
        "make a New OpenCore image, under Advanced.",
    ),
    (
        "reims-ctl update-opencore {} makes it",
        "New OpenCore image, under Advanced, makes it",
    ),
    (" (reims-ctl eject {})", ""),
    (
        "reims-ctl start {} brings it back",
        "Resume VM brings it back",
    ),
    ("reims-ctl start {} finishes it", "Start VM finishes it"),
    (
        "reims-ctl view {} shows its screen",
        "this page shows its screen",
    ),
    (
        "reims-ctl report {} zips what a bug report needs",
        "Bug report, under Advanced, zips what one needs",
    ),
    (" (reims-ctl resume {}, or R in the interface)", ""),
    (" (reims-ctl stop {} --force)", ""),
    (
        "run reims-ctl usb, which offers to add it, or run this:",
        "to add it, run this:",
    ),
    (
        "reims-ctl doctor says why",
        "This computer, at the left, says why",
    ),
];

/// `s` with `said` in place of each `named`, whose `{}` stands for a few words.
fn in_place_of(s: &str, named: &str, said: &str) -> String {
    let (before, after) = named.split_once("{}").unwrap_or((named, ""));
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find(before) {
        let (head, tail) = rest.split_at(i);
        let tail = &tail[before.len()..];
        let few = |w: &str| w.len() <= 100 && !w.contains(['\n', ';']) && !w.contains(". ");
        let end = tail.find(after).filter(|e| few(&tail[..*e]));
        out.push_str(head);
        match end {
            Some(e) => {
                out.push_str(said);
                rest = &tail[e + after.len()..];
            }
            None => {
                out.push_str(before);
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}

/// `s`, a text of the terminal interface's, without the keys it names (`KEYED`), and without
/// one named by itself: "Stop (x) asks" is "Stop asks". A process's number is left out too, which
/// is of use at a terminal alone: "mac: running (pid 471)" is "mac is running".
pub fn plain(s: &str) -> String {
    let mut s = without_pid(s);
    for (keyed, said) in KEYED {
        if s.contains(keyed) {
            s = s.replace(keyed, said);
        }
    }
    for (named, said) in COMMANDS {
        s = in_place_of(&s, named, said);
    }
    s = s
        .replace("This host", "This computer")
        .replace("this host", "this computer");
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(i) = rest.find(" (") {
        let b = rest.as_bytes();
        let key = b.get(i + 2).is_some_and(u8::is_ascii_alphabetic) && b.get(i + 3) == Some(&b')');
        out.push_str(&rest[..i]);
        if key {
            rest = &rest[i + 4..];
        } else {
            out.push_str(" (");
            rest = &rest[i + 2..];
        }
    }
    out.push_str(rest);
    out
}

/// `s` without the QEMU process it names.
fn without_pid(s: &str) -> String {
    let named = s.split_once(" (pid ").and_then(|(before, rest)| {
        let (pid, after) = rest.split_once(')')?;
        pid.parse::<u32>().ok()?;
        Some(format!("{before}{after}").replacen(": running", " is running", 1))
    });
    named.unwrap_or_else(|| s.to_string())
}

/// The file of the window's own choices.
fn choices_file() -> PathBuf {
    paths::config_dir().join("gui.toml")
}

/// What the person chose of the window itself.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub struct Choices {
    /// It shows every option of a form.
    pub every_option: bool,
    /// The VMs whose audio is off and which it is no longer to say so of.
    pub silent: Vec<String>,
}

/// The [`Choices`], as they were last made ([`remember`]).
pub fn choices() -> Choices {
    (std::fs::read_to_string(choices_file()).ok())
        .and_then(|t| toml::from_str(&t).ok())
        .unwrap_or_default()
}

/// Keeps `choices`, from a thread of its own, as a write to a disk can take its time; what can't be
/// written is not kept. The threads of two choices made quickly write one after the other, each the
/// choices as they are then, so the file ends with the last ones, whichever thread ran first.
pub fn remember(choices: Choices) -> std::thread::JoinHandle<()> {
    static LAST: Mutex<Option<Choices>> = Mutex::new(None);
    static WRITING: Mutex<()> = Mutex::new(());
    *lock(&LAST) = Some(choices);
    let file = choices_file();
    std::thread::spawn(move || {
        let _one = lock(&WRITING);
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let last = lock(&LAST).clone().unwrap_or_default();
        if let Ok(text) = toml::to_string(&last) {
            let _ = crate::record::replace(&file, text.as_bytes());
        }
    })
}

/// Has the programs a window's program runs open no console window each: on Windows it gets a
/// console that nothing shows, which they share. Elsewhere there is nothing to do.
pub fn hide_consoles() {
    #[cfg(windows)]
    console::hidden();
}

mod checks;
#[cfg(windows)]
mod console;
#[cfg(windows)]
mod hypervisor;
#[cfg(any(test, feature = "samples"))]
pub mod samples;
mod terminal;

#[cfg(test)]
mod tests;
