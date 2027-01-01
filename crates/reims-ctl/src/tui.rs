//! The interactive interface: the VMs, their details, and what can be done with them.
//!
//! Slow work (starting, stopping, creating, a bug report) runs on a thread of its own, which
//! reports its steps; the list shows each VM's step until it ends. Each VM's state is read
//! again every second, so VMs started or stopped elsewhere (the CLI, a printed script, closing
//! a VM's window, the guest shutting down) show as they are, and a status line that states a
//! VM's state says it again once it is another.
//!
//! A form whose submit starts slow work (a new VM's create, an edit's new installer) stays open
//! while it runs, showing its step, and closes once it succeeds: a failure shows in it, to fix
//! and submit again. Esc closes it meanwhile, and it opens again if the work fails.

pub mod desktop;

use crate::cli::{self, delete_vm, describe, set_installer};
use crate::create::{self, DiskSource, ImportMode, Spec};
use crate::form::{self, Field, Form, Names, opts, sentence};
use crate::gpu::GpuInfo;
use crate::host::{Host, Os, Profile};
use crate::release::Kind;
use crate::runtime::{StartWindow, State};
use crate::update::Channel;
use crate::vm::{DiskController, Graphics, Registry, SILENT, Vm, format_mib, parse_size_mib};
use crate::webcam::Webcam;
use crate::words::Words;
use crate::{
    bluetooth_sharing, cells, disks, install, logs, opencore, paths, reims_util, runtime, update,
    usb,
};
use anyhow::{Context, Result, bail};
use ratatui::DefaultTerminal;
use ratatui::Frame;
use ratatui::crossterm::event::{
    self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
};
use ratatui::crossterm::execute;
use ratatui::crossterm::terminal::{EnterAlternateScreen, disable_raw_mode, enable_raw_mode};
use ratatui::layout::{Constraint, Layout, Margin, Position, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Cell, Clear, Paragraph, Row, Table, TableState, Wrap};
use std::collections::{BTreeMap, BTreeSet};
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

/// What reims-ctl says where it has no terminal to draw in.
const NO_TERMINAL: &str = "reims-ctl's interface draws in a terminal: run it in one (over ssh, \
                           with ssh -t), or see reims-ctl help for its commands";

pub fn run() -> Result<()> {
    // Not stdin: where that is no terminal, crossterm takes the keys from the process's own.
    if !std::io::stdout().is_terminal() {
        bail!(NO_TERMINAL);
    }
    let host = Host::current();
    // The first run after an update brings the VMs an older reims-ctl made up to date: what it
    // changed shows first.
    let mut updated = Vec::new();
    crate::migrate::run(&mut |s| updated.push(s.to_string()));
    let mut app = App::new(host)?;
    if !updated.is_empty() {
        app.overlay = Some(Overlay::Text {
            title: "reims-ctl is updated  (Esc close)".into(),
            lines: updated,
            scroll: 0,
            kind: TextKind::Help,
        });
    }
    // The console may be left writing escape sequences as text by what ran on it before, as the
    // update's install script, which this reims-ctl follows, left it on Windows.
    crate::os::console_for_drawing();
    // A terminal that closes ends the interface as a quit does, with what runs in it finished or
    // undone.
    let at_close = crate::os::at_close_while().context("watch for the terminal's close")?;
    let mut terminal = match ratatui::try_init() {
        Ok(t) => t,
        Err(e) => {
            let _ = disable_raw_mode();
            return Err(e).context(NO_TERMINAL);
        }
    };
    app.kitty_keys = ratatui::crossterm::terminal::supports_keyboard_enhancement().unwrap_or(false);
    let kitty_keys = app.kitty_keys;
    // ratatui's panic hook restores the terminal but leaves the mouse reported, and reports
    // would reach the shell as text; keys reported the kitty way would reach the next program
    // to use the alternate screen.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = report_mouse(false);
        if kitty_keys {
            let _ = report_keys(false);
        }
        hook(info);
    }));
    app.look_at_services();
    let result = app.run(&mut terminal);
    let _ = app.hand_over();
    crate::os::restore_terminal();
    crate::suspend::finish_all();
    stop_restores();
    stop_snapshots();
    stop_compactions();
    if terminal_closed(crate::os::closed(), &result) {
        // What the closed terminal failed is no error, and nothing starts again without it.
        return Ok(());
    }
    drop(at_close);
    result?;
    if app.update_requested {
        return run_update(app.update_channel);
    }
    if let Some(exe) = &app.restart {
        return restart(exe);
    }
    Ok(())
}

/// Whether the terminal closed under the interface, which ended with `result`: the signal of it came
/// (`closed`), or a draw failed as a closed terminal's does, which can be before the signal is
/// there. Each error the interface ends with is of its terminal: what its work fails, it shows.
fn terminal_closed(closed: bool, result: &Result<()>) -> bool {
    let of_terminal = |e: &(dyn std::error::Error + 'static)| {
        (e.downcast_ref::<std::io::Error>()).is_some_and(crate::os::says_closed)
    };
    closed || result.as_ref().is_err_and(|e| e.chain().any(of_terminal))
}

/// Stops the restores of arm64 VMs, and the copies and conversions of x86-64 VMs' disks and
/// installers, still running as the interface ends, and waits while each removes its VM's files, so
/// none is left half made.
fn stop_restores() {
    if crate::restore::RUNNING.now() == 0 {
        return;
    }
    crate::os::say(
        "Stopping the restore, disk copy or conversion of each VM being made, which removes its \
         files…",
    );
    crate::restore::cancel();
    if !crate::restore::RUNNING.wait(Duration::from_secs(120)) {
        crate::os::warn(
            "warning: a restore, copy or conversion did not stop within 2 minutes: its VM's \
             directory may be left, which the next create of the VM removes",
        );
    }
}

/// Stops the snapshots being taken or restored as the interface ends, and waits while each puts
/// its VM back as it was.
fn stop_snapshots() {
    if !crate::snapshot::stop_all(Duration::from_secs(120)) {
        crate::os::warn(
            "warning: a snapshot being taken or restored did not stop within 2 minutes: check its \
             VM with reims-ctl snapshot list before you start it",
        );
    }
}

/// Stops the compactions of VMs' disks that starts run as the interface ends, and waits while
/// each removes its copy, which leaves its disk as it was.
fn stop_compactions() {
    if !crate::compact::stop_all(Duration::from_secs(120)) {
        crate::os::warn(
            "warning: a compaction of a VM's disk did not stop within 2 minutes: its unfinished \
             copy beside the disk is removed at the VM's next start",
        );
    }
}

/// Runs the update in the plain terminal, then reims-ctl again in this process's place: the new
/// one, or the same where the install was already up to date.
fn run_update(channel: Option<Channel>) -> Result<()> {
    println!("Updating reims-ctl and its QEMU…\n");
    let exe = update::restart_path(std::env::current_exe()?);
    // The question before it said what it can lose.
    match update::update(channel, |_| true)? {
        update::Outcome::Updated => println!("\nUpdated. Starting the new reims-ctl…"),
        update::Outcome::Current => println!("\nStarting reims-ctl again…"),
    }
    let err = crate::os::exec(std::process::Command::new(&exe));
    Err(err).with_context(|| format!("run {}", exe.display()))
}

/// Runs `exe`, the reims-ctl an update from elsewhere installed over this one's binary since it
/// started ([`update::binary_replaced`]), in this process's place.
fn restart(exe: &std::path::Path) -> Result<()> {
    println!("Starting the new reims-ctl…");
    let err = crate::os::exec(std::process::Command::new(exe));
    Err(err).with_context(|| format!("run {}", exe.display()))
}

struct VmRow {
    name: String,
    dir: PathBuf,
    vm: Result<Vm, String>,
    pid: Option<i32>,
    /// Why the running VM's guest stands still, as its QMP socket last answered
    /// (`probe_paused`).
    paused: Option<runtime::Paused>,
    /// What the running VM's device's reset waits for, while it does ([`runtime::reset_waiting`]).
    reset: Option<String>,
    /// What is known to be wrong with it on this host ([`runtime::problems`]), as last read
    /// ([`App::read_problems`]); None until it was first selected, or where its settings do not
    /// read.
    problems: Option<Vec<String>>,
}

impl VmRow {
    /// Whether its directory is not there ([`crate::vm::gone`]).
    fn missing(&self) -> bool {
        self.vm.is_err() && crate::vm::gone(&self.dir)
    }

    /// Reads its QEMU's pid and what its device's reset waits for, and answers whether the QEMU
    /// it had has ended. Why its guest stands still is kept while the same QEMU runs.
    fn read(&mut self) -> bool {
        let had = self.pid;
        self.pid = self.vm.as_ref().ok().and_then(runtime::pid);
        if self.pid != had {
            self.paused = None;
        }
        self.reset = (self.vm.as_ref().ok())
            .filter(|_| self.pid.is_some())
            .and_then(runtime::reset_waiting);
        had.is_some() && self.pid.is_none()
    }
}

/// A VM's state as a status line states it: the VM, and its QEMU's pid, or None where it is
/// stopped, as [`VmRow::pid`] reads it.
struct Stated {
    vm: String,
    pid: Option<i32>,
}

/// What a work says as it succeeds: its line, and the state of a VM where the line states it.
struct Said {
    line: String,
    stated: Option<Stated>,
    began: Option<Began>,
    /// The work was to shut the VM down, whose macOS is not up yet: it asks whether to power it off.
    not_up: bool,
}

/// What a start says, apart, for the window (desktop.rs): the terminal interface has it in the
/// one line.
struct Began {
    /// QEMU's pid.
    pid: i32,
    /// That the VM runs, and nothing else.
    line: String,
    /// What asks something of the person.
    heed: Vec<String>,
    /// QEMU runs where a shutdown of the host cuts the VM's power ([`runtime::launch_note`]).
    cut: Option<String>,
    /// What the start did to the VM's settings first, and why.
    done: Vec<String>,
    /// The VM is up in its own window, with nothing left for reims-ctl to do.
    shown: bool,
}

impl Said {
    /// `line`, which states that `vm` runs as the QEMU of `pid`, or, with None, that it is
    /// stopped.
    fn stating(line: String, vm: &str, pid: Option<i32>) -> Said {
        let stated = Some(Stated {
            vm: vm.to_string(),
            pid,
        });
        Said {
            line,
            stated,
            began: None,
            not_up: false,
        }
    }
}

impl From<String> for Said {
    fn from(line: String) -> Said {
        Said {
            line,
            stated: None,
            began: None,
            not_up: false,
        }
    }
}

/// A work's messages carry its VM and the id `spawn` gave it.
enum Msg {
    Progress(String, u64, String),
    Done(String, u64, Result<Said, String>),
    Gpus(Vec<GpuInfo>),
    /// QEMU's version, or its path where it gives none.
    Qemu(String),
    /// QEMU gave its first answers, so what is wrong with a VM is known without a wait
    /// (ask_qemu).
    Looked,
    /// Apple's catalog of IPSWs, read as the interface starts on an arm64 host, and as the first
    /// arm64 VM's form opens on another (ask_ipsws).
    Ipsws(Result<Vec<reims_restore::catalog::Entry>, String>),
    /// Why the guest of a running VM, by its name and QEMU's pid, stands still, as its QMP socket
    /// answered, or why it did not answer (probe_paused).
    Paused(String, i32, Result<Option<runtime::Paused>, String>),
    /// A line of the wait on an arm64 VM's first boot (watch_first_boot), which leaves the VM
    /// free for other work, its stop among it.
    FirstBoot(Level, String),
}

enum Overlay {
    Form(FormKind, Form),
    Text {
        title: String,
        lines: Vec<String>,
        scroll: usize,
        kind: TextKind,
    },
    Confirm {
        title: String,
        body: String,
        options: Vec<(&'static str, Action)>,
        choice: usize,
    },
    /// What's downloaded for new VMs (downloads.rs): `choice` is the selected row.
    Downloads {
        items: Vec<crate::downloads::Item>,
        choice: usize,
    },
    /// The host's USB devices, to give the VM `vm` or take back (usb.rs): `at` is the selected
    /// row of [`usb::rows`], as it was when selected. The devices are read again each second, so
    /// it is the device that stays selected, wherever its row is by then; none is while it is
    /// gone.
    Usb {
        vm: String,
        devices: Vec<usb::HostDevice>,
        at: Option<usb::Row>,
    },
    /// The host's disks, to give the VM `vm` or take back (disks.rs): `found` as last read,
    /// `own` the devices that hold the VM's images, and `at` the selected row of
    /// [`disks::rows`], as the USB devices' is.
    Disks {
        vm: String,
        found: Vec<disks::HostDisk>,
        own: Vec<disks::Dev>,
        at: Option<disks::Row>,
    },
    /// A VM's snapshots (snapshot.rs), each with the space it takes, as last read: `choice` is
    /// the selected row.
    Snapshots {
        vm: String,
        items: Vec<(crate::snapshot::Snapshot, crate::snapshot::Held)>,
        choice: usize,
    },
    /// A VM's menu, hanging from a cell: the one right-clicked, or the VM's name in the list.
    /// `all` holds every command, as Ctrl with Enter or the right click opens it.
    Menu {
        vm: String,
        choice: VmCommand,
        at: Position,
        all: bool,
    },
}

#[derive(Clone)]
enum FormKind {
    /// A new VM of the profile.
    Create(Profile),
    Edit(String),
    /// A snapshot's name: a new one's for the VM, or, with Some, the new name of its snapshot
    /// of that name.
    Snapshot {
        vm: String,
        rename: Option<String>,
    },
}

#[derive(Clone)]
enum TextKind {
    Command { vm: String, script: String },
    Log { vm: String, serial: bool },
    Help,
}

#[derive(Clone)]
enum Action {
    None,
    Delete {
        vm: String,
        keep_files: bool,
    },
    ForceStop(String),
    UpdateOpencore(String),
    Update(Option<Channel>),
    /// Quits, then runs the reims-ctl installed at the path in this one's place
    /// ([`App::offer_restart`]).
    Restart(PathBuf),
    /// Deletes a download by its name, then shows the downloads again.
    DeleteDownload(String),
    /// Shows the downloads again.
    Downloads,
    /// Takes the device of a row of the VM's USB devices back, or gives it, then shows them again.
    ToggleUsb {
        vm: String,
        row: Box<usb::Row>,
    },
    /// Shows the VM's USB devices again, that of the row selected.
    Usb {
        vm: String,
        row: Box<usb::Row>,
    },
    /// Opens the form of a new VM of the profile.
    Create(Profile),
    /// Takes a snapshot of the VM, by the name given or the time; with `copy`, the full copy of
    /// its raw disks it makes on a file system that makes no reflink is agreed to.
    TakeSnapshot {
        vm: String,
        name: Option<String>,
        copy: bool,
    },
    /// Puts the VM back as it was in its snapshot of that name.
    RestoreSnapshot {
        vm: String,
        snapshot: String,
    },
    /// Deletes the VM's snapshot of that name.
    DeleteSnapshot {
        vm: String,
        snapshot: String,
    },
    /// Shows the VM's snapshots again.
    Snapshots(String),
    /// Installs the host's Bluetooth sharing service, for the VM ([`sharing_offer`]).
    InstallSharing(String),
    /// Puts this version's sharing services in the place of the older ones ([`services_offer`]).
    RenewServices,
    /// Keeps the older ones, and that these were asked about.
    PutOffServices,
    Quit,
}

/// What can be done with the selected VM: each has a key on the main screen, and an item in
/// the VM's menu, which shows the key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmCommand {
    Start,
    View,
    Stop,
    Suspend,
    Resume,
    PowerOff,
    Edit,
    Usb,
    Disks,
    Snapshots,
    ShowCommand,
    ToggleLogs,
    ViewLogs,
    Report,
    UpdateOpencore,
    Delete,
}

impl VmCommand {
    /// Each with its key, in the menu's order.
    const ALL: [(VmCommand, char); 16] = [
        (VmCommand::Start, 's'),
        (VmCommand::View, 'v'),
        (VmCommand::Stop, 'x'),
        (VmCommand::Suspend, 'z'),
        (VmCommand::Resume, 'R'),
        (VmCommand::PowerOff, 'K'),
        (VmCommand::Edit, 'e'),
        (VmCommand::Usb, 'p'),
        (VmCommand::Disks, 'P'),
        (VmCommand::Snapshots, 'S'),
        (VmCommand::ShowCommand, 'c'),
        (VmCommand::ToggleLogs, 'l'),
        (VmCommand::ViewLogs, 'L'),
        (VmCommand::Report, 'b'),
        (VmCommand::UpdateOpencore, 'U'),
        (VmCommand::Delete, 'd'),
    ];

    /// Its key in ALL, or a blank.
    fn key(self) -> char {
        Self::ALL.iter().find(|c| c.0 == self).map_or(' ', |c| c.1)
    }

    fn of_key(k: char) -> Option<VmCommand> {
        Self::ALL.iter().find(|c| c.1 == k).map(|c| c.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Level {
    Info,
    Ok,
    Warn,
    Error,
}

/// What the host answers of wireless as it is turned on for a VM; a test answers for it.
struct HostWireless {
    /// Refuses it where the VM can have none of it.
    check: fn(&Vm, Host) -> Result<(), crate::wireless::Refusal>,
    /// Whether to offer the Bluetooth sharing service.
    offers_service: fn(&Vm, Host) -> bool,
    /// Installs it, on the plain terminal.
    install_service: fn(Host) -> Result<String>,
}

/// What the host answers of its sharing services where they are an older install's; a test answers for
/// it.
#[derive(Clone, Copy)]
struct HostServices {
    /// The question whether to renew them; None where none is older.
    asked: fn() -> Option<String>,
    /// Whether the user said "not now" to it.
    put_off: fn() -> bool,
    /// Keeps that they did.
    keep_put_off: fn() -> Result<()>,
    /// Renews them, on the plain terminal.
    renew: fn() -> Result<String>,
}

struct App {
    host: Host,
    rows: Vec<VmRow>,
    table: TableState,
    overlay: Option<Overlay>,
    status: Option<(String, Level)>,
    /// The VM's state the status line states, where it states one: each read of the VMs' states
    /// says the state again once it is another (`restate`).
    stated: Option<Stated>,
    /// The window's line in place of `status`, where that is a start's ([`Began::line`]).
    brief: Option<String>,
    /// What the last start of each VM said.
    began: BTreeMap<String, Began>,
    activity: BTreeMap<String, String>,
    /// The VMs whose work under way is their start.
    starting: BTreeMap<String, Arc<AtomicBool>>,
    /// The last work `spawn` began of each VM: one before it, which a power-off took the VM from,
    /// says nothing more of it.
    last_work: BTreeMap<String, u64>,
    /// The VMs whose QMP socket a thread is asking whether QEMU paused them (probe_paused).
    probing: BTreeSet<String>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    gpus: Option<Vec<GpuInfo>>,
    qemu: Option<String>,
    /// QEMU's first answers are still to come, and what they say of a VM with them.
    asking_qemu: bool,
    last_state: Instant,
    last_registry: Instant,
    quit: bool,
    update_requested: bool,
    update_channel: Option<Channel>,
    /// The reims-ctl to run in this one's place once the interface ends (Action::Restart).
    restart: Option<PathBuf>,
    pending_select: Option<String>,
    /// A VM's logs for the run loop to show in less, which needs the terminal.
    pending_page: Option<(String, Vec<PathBuf>)>,
    /// A VM for the run loop to show in the terminal viewer, which needs the terminal.
    pending_view: Option<Vm>,
    /// The VM for whose Bluetooth the run loop is to install the host's sharing service, as sudo
    /// needs the terminal.
    pending_sharing: Option<String>,
    /// The VM whose wireless was just turned on, to offer that service for once no other view is
    /// open.
    wireless_on: Option<String>,
    host_wireless: HostWireless,
    host_services: HostServices,
    /// Whether the host's sharing services are an older install's, as the terminal interface alone
    /// looks ([`App::look_at_services`]): the window asks about them in its own way.
    old_services: bool,
    /// The question whether to renew them waits until no other view is open.
    ask_services: bool,
    /// The run loop is to renew them, as sudo needs the terminal.
    pending_services: bool,
    /// The macOS versions reims-util downloads, read when the first x86-64 VM's form opens.
    macos_versions: Option<Result<Vec<reims_util::Version>, String>>,
    /// Apple's catalog of IPSWs, once read.
    ipsw_catalog: Option<Result<Vec<reims_restore::catalog::Entry>, String>>,
    /// Whether Apple's catalog of IPSWs was asked for (ask_ipsws).
    ipsws_asked: bool,
    /// The works `spawn` started: the last one's id.
    spawned: u64,
    /// The settings that each edit form, by its id, shows, or saved itself.
    opened: BTreeMap<u64, crate::vm::VmConfig>,
    /// Saved preferences that QEMU has not acknowledged. Keep across form reopens.
    pending_clipboard: BTreeSet<String>,
    /// The forms closed while the work they started runs, by its id: one whose work fails
    /// opens again.
    closed_forms: BTreeMap<u64, (FormKind, Form)>,
    /// The forms whose work failed while another view was open, to open once none is.
    failed_forms: Vec<(FormKind, Form)>,
    /// The errors too long for the status line, each with its VM, to show whole once no other
    /// view is open.
    failed_errors: Vec<(String, String)>,
    /// The terminal reports the mouse (report_mouse).
    mouse_reported: bool,
    /// The terminal speaks kitty's keyboard protocol, which tells Ctrl-Enter from Enter, and
    /// reports keys its way (report_keys).
    kitty_keys: bool,
    keys_reported: bool,
    /// Where the last frame drew the VM list's rows, and the VM menu, for the mouse.
    list_rows: Rect,
    menu_area: Rect,
}

impl App {
    /// The interface with no VMs read yet.
    fn with(host: Host) -> App {
        let (tx, rx) = channel();
        App {
            host,
            rows: Vec::new(),
            table: TableState::default(),
            overlay: None,
            status: None,
            stated: None,
            brief: None,
            began: BTreeMap::new(),
            activity: BTreeMap::new(),
            starting: BTreeMap::new(),
            last_work: BTreeMap::new(),
            probing: BTreeSet::new(),
            tx,
            rx,
            gpus: None,
            qemu: None,
            asking_qemu: false,
            last_state: Instant::now(),
            last_registry: Instant::now(),
            quit: false,
            update_requested: false,
            update_channel: None,
            restart: None,
            pending_select: None,
            pending_page: None,
            pending_view: None,
            pending_sharing: None,
            wireless_on: None,
            host_wireless: HostWireless {
                check: crate::wireless::check_vm,
                offers_service: crate::wireless::can_install_the_service,
                install_service: |host| bluetooth_sharing::install(host, &|_| true),
            },
            host_services: HostServices {
                asked: bluetooth_sharing::renewal_asked,
                put_off: bluetooth_sharing::renewal_put_off,
                keep_put_off: bluetooth_sharing::put_off_renewal,
                renew: || bluetooth_sharing::renew(bluetooth_sharing::Asks::Terminal),
            },
            old_services: false,
            ask_services: false,
            pending_services: false,
            macos_versions: None,
            ipsw_catalog: None,
            ipsws_asked: false,
            spawned: 0,
            opened: BTreeMap::new(),
            pending_clipboard: BTreeSet::new(),
            closed_forms: BTreeMap::new(),
            failed_forms: Vec::new(),
            failed_errors: Vec::new(),
            mouse_reported: false,
            kitty_keys: false,
            keys_reported: false,
            list_rows: Rect::default(),
            menu_area: Rect::default(),
        }
    }

    fn new(host: Host) -> Result<App> {
        let mut app = App::with(host);
        let qemu = (host.default_profile()).and_then(|p| install::qemu_binary(p).ok());
        app.qemu = qemu.is_some().then(|| "QEMU".into());
        app.asking_qemu = qemu.is_some();
        app.reload()?;
        if !app.rows.is_empty() {
            app.table.select(Some(0));
        }
        if let Some(qemu) = qemu {
            app.ask_qemu(qemu);
        }
        if host.default_profile() == Some(Profile::VmappleArm64) {
            app.ask_ipsws();
        }
        if matches!(host.os, Os::Linux | Os::Windows) {
            let tx = app.tx.clone();
            std::thread::spawn(move || {
                let _ = tx.send(Msg::Gpus(crate::gpu::list()));
            });
        }
        if host.default_profile().is_none() {
            app.say(
                &format!("reims-ctl runs no VMs on {host} yet"),
                Level::Error,
            );
        } else if app.qemu.is_none() {
            app.say(
                &format!("QEMU is not installed: {}", install::run_install_again()),
                Level::Warn,
            );
        }
        Ok(app)
    }

    /// Has a thread ask `qemu` what the first screen does without: its version, and what it says
    /// of the selected VM's sound, which it is not asked again. The first run of a QEMU that was
    /// just downloaded can take many seconds, as Windows scans each of its files.
    fn ask_qemu(&self, qemu: PathBuf) {
        let vm = self.selected().and_then(|r| r.vm.clone().ok());
        let (host, tx) = (self.host, self.tx.clone());
        std::thread::spawn(move || {
            if let Some(vm) = vm {
                let _ = runtime::problems(&vm, host);
                let _ = crate::engine::installed_for(&vm, host);
            }
            // What runs an arm64 VM here, which the VM's details and the create's choice name.
            let arm = Profile::VmappleArm64;
            let runs = crate::engine::installed(arm, host).name;
            let _ = tx.send(Msg::Looked);
            // And of each macOS that a create offers, which can be one it doesn't run.
            if let (Some(_), Ok(qemu)) = (runs, install::qemu_binary(arm)) {
                for v in ipsw_offers(None).into_iter().filter_map(|o| o.version) {
                    let _ = crate::engine::found(arm, host, &qemu, Some(&v));
                }
                let _ = tx.send(Msg::Looked);
            }
            let version = install::qemu_version(&qemu)
                .map(|v| v.replace("QEMU emulator version ", "QEMU "))
                .unwrap_or_else(|_| paths::tilde(&qemu));
            let _ = tx.send(Msg::Qemu(version));
        });
    }

    fn say(&mut self, s: &str, level: Level) {
        self.status = Some((s.to_string(), level));
        self.stated = None;
        self.brief = None;
    }

    /// Says what a work for `vm` said as it succeeded.
    fn done(&mut self, vm: &str, said: Said) {
        self.say(&said.line, Level::Ok);
        self.stated = said.stated;
        if said.not_up && self.overlay.is_none() {
            self.ask_power_off(vm, NOT_UP);
        }
        if let Some(b) = said.began {
            self.brief = Some(b.line.clone());
            self.began.insert(vm.to_string(), b);
        }
    }

    /// `say`, for a line that states that `vm` runs as the QEMU of `pid`, or, with None, that
    /// it is stopped.
    fn say_state(&mut self, s: &str, level: Level, vm: &str, pid: Option<i32>) {
        self.say(s, level);
        self.stated = Some(Stated {
            vm: vm.to_string(),
            pid,
        });
    }

    /// Says a VM's state again where the status line states it and the VMs' states, as just
    /// read, have it another: the VM stopped, ran again as another QEMU, or was started. A
    /// stop by reims-vgpu's fatal error, or without a shutdown, as a crash's, says what to do, then
    /// why, and where the log is; another stop says why where the log tells
    /// ([`runtime::stopped`]): its guest shut down, its window was closed, QEMU was told to quit or
    /// ended on a signal. Work of this interface for the VM is left to say what it did as it
    /// ends, and a VM gone from the list, or whose settings do not read, is left as the line
    /// says.
    fn restate(&mut self) {
        let Some(stated) = &self.stated else { return };
        if self.activity.contains_key(&stated.vm) {
            return;
        }
        let Some(row) = self.rows.iter().find(|r| r.name == stated.vm) else {
            return;
        };
        let Ok(vm) = &row.vm else { return };
        if row.pid == stated.pid {
            return;
        }
        let (name, pid, log) = (stated.vm.clone(), row.pid, vm.qemu_log());
        if let Some(p) = pid {
            let s = format!("{name}: running (pid {p})");
            return self.say_state(&s, Level::Info, &name, pid);
        }
        let text = runtime::run_log(&log);
        if runtime::fatal_line(&text).is_none()
            && crate::first_boot::left(vm)
            && crate::first_boot::panic(vm).is_some()
        {
            let s = format!("{name}: {}", runtime::state_line(vm, None, None));
            return self.say(&s, Level::Error);
        }
        // The end of a first boot, and of a VM's run as it was suspended, is no crash, whatever the
        // log lacks.
        let planned = match runtime::fatal_line(&text) {
            Some(_) => None,
            None if crate::suspend::saved(vm) => Some("suspended"),
            None if crate::first_boot::left(vm) => Some("stopped, its first boot unfinished"),
            None => None,
        };
        let end = match planned {
            Some(_) => None,
            None => runtime::ended(vm, &text),
        };
        if let Some(end) = &end
            && let Some(next) = end.next(&name)
        {
            let log = paths::tilde(&log);
            let s = format!("{name}: stopped. {next}. {} (its QEMU log: {log})", end.why);
            // An error, which stays until another line replaces it.
            return self.say(&s, Level::Error);
        }
        let s = match (planned, end) {
            (Some(state), _) => format!("{name}: {state}"),
            (None, Some(end)) => format!("{name}: stopped: {}", end.why),
            (None, None) => format!("{name}: stopped"),
        };
        self.say_state(&s, Level::Info, &name, None)
    }

    /// Reads Apple's catalog of IPSWs in the background, once, for the arm64 form's choices
    /// (Msg::Ipsws): as the interface starts where arm64 VMs are the host's own, and as the first
    /// arm64 VM's form opens where they are its second profile.
    fn ask_ipsws(&mut self) {
        if self.ipsws_asked || self.ipsw_catalog.is_some() {
            return;
        }
        self.ipsws_asked = true;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let client = reims_restore::http::Client::apple();
            let r = reims_restore::catalog::fetch(&client, reims_restore::catalog::URL);
            let _ = tx.send(Msg::Ipsws(r.map_err(|e| format!("{e:#}"))));
        });
    }

    fn reload(&mut self) -> Result<()> {
        let reg = Registry::load()?;
        let selected = self.selected().map(|r| (r.name.clone(), r.dir.clone()));
        let mut ended = false;
        let rows = reg
            .vms
            .iter()
            .map(|e| {
                let before = self.rows.iter().find(|r| r.name == e.name);
                let mut row = VmRow {
                    name: e.name.clone(),
                    dir: e.dir.clone(),
                    vm: Vm::load(&e.dir).map_err(|err| format!("{err:#}")),
                    pid: before.and_then(|r| r.pid),
                    paused: before.and_then(|r| r.paused.clone()),
                    reset: None,
                    problems: before.and_then(|r| r.problems.clone()),
                };
                ended |= row.read();
                row
            })
            .collect();
        self.rows = rows;
        if ended {
            give_back_usb();
        }
        self.probe_paused();
        // By its directory first, where one that `reims-ctl rename` gave another name still is.
        let idx = selected.and_then(|(name, dir)| {
            let there = self.rows.iter().position(|r| r.dir == dir);
            there.or_else(|| self.rows.iter().position(|r| r.name == name))
        });
        self.table.select(match (idx, self.rows.is_empty()) {
            (_, true) => None,
            (Some(i), _) => Some(i),
            (None, _) => Some(self.table.selected().unwrap_or(0).min(self.rows.len() - 1)),
        });
        self.read_problems();
        if matches!(self.overlay, Some(Overlay::Form(FormKind::Create(_), _))) {
            let taken = self.taken();
            if let Some(Overlay::Form(_, f)) = &mut self.overlay {
                f.set_taken(taken);
            }
        }
        self.last_registry = Instant::now();
        self.last_state = Instant::now();
        self.restate();
        Ok(())
    }

    fn refresh_state(&mut self) {
        let mut ended = false;
        for r in &mut self.rows {
            ended |= r.read();
        }
        if ended {
            give_back_usb();
        }
        self.probe_paused();
        self.read_problems();
        self.restate();
        // Devices plugged in or out show as they are.
        if let Some(Overlay::Usb { devices, .. }) = &mut self.overlay {
            *devices = usb::with_disks();
        }
        if let Some(Overlay::Disks { found, .. }) = &mut self.overlay {
            *found = disks::host_disks();
        }
        self.last_state = Instant::now();
    }

    /// Reads what is known to be wrong with the selected VM, which its pane shows: at each read of
    /// the VMs or of their states, and as a VM is first selected. Not at each draw, of which there
    /// are four a second and one for each key: it lists the host's USB devices for a VM that is
    /// given some, through libusb on Windows, and its disks for one given a whole disk.
    fn read_problems(&mut self) {
        if self.asking_qemu {
            return;
        }
        let host = self.host;
        if let Some(r) = self.table.selected().and_then(|i| self.rows.get_mut(i)) {
            r.problems = (r.vm.as_ref().ok()).map(|vm| runtime::problems(vm, host));
        }
    }

    /// Asks each running VM's QMP socket, on a thread of its own, whether its guest stands still,
    /// and why (Msg::Paused): one ask at a time for a VM, and one whose
    /// socket does not answer, as while another program's client is connected to it (qmp.rs),
    /// keeps what it last answered.
    fn probe_paused(&mut self) {
        for r in &self.rows {
            let (Ok(vm), Some(pid)) = (&r.vm, r.pid) else {
                continue;
            };
            if !self.probing.insert(r.name.clone()) {
                continue;
            }
            let (vm, name, tx) = (vm.clone(), r.name.clone(), self.tx.clone());
            std::thread::spawn(move || {
                let answer =
                    runtime::paused(&vm, runtime::PAUSE_WAIT).map_err(|e| format!("{e:#}"));
                let _ = tx.send(Msg::Paused(name, pid, answer));
            });
        }
    }

    fn selected_name(&self) -> Option<String> {
        self.table
            .selected()
            .and_then(|i| self.rows.get(i))
            .map(|r| r.name.clone())
    }

    fn selected(&self) -> Option<&VmRow> {
        self.table.selected().and_then(|i| self.rows.get(i))
    }

    fn selected_vm(&mut self) -> Option<Vm> {
        let row = self.selected()?;
        match &row.vm {
            Ok(vm) => Some(vm.clone()),
            Err(e) => {
                let e = e.clone();
                self.say(&e, Level::Error);
                None
            }
        }
    }

    /// The VM named `name` as the list last read it, where its settings read.
    fn vm_named(&self, name: &str) -> Option<Vm> {
        self.rows
            .iter()
            .find(|r| r.name == name)
            .and_then(|r| r.vm.as_ref().ok())
            .cloned()
    }

    /// Whether the VM named `name` runs, as the list last read it.
    fn runs(&self, name: &str) -> bool {
        self.rows.iter().any(|r| r.name == name && r.pid.is_some())
    }

    /// Opens the selected VM's snapshots.
    fn open_snapshots(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        self.open_snapshots_of(vm.name());
    }

    /// Opens the snapshots of the VM named `vm`, each with the space it takes, read now.
    fn open_snapshots_of(&mut self, vm: &str) {
        let Some(v) = self.vm_named(vm) else { return };
        let items = match crate::snapshot::list(&v) {
            Ok(l) => l
                .into_iter()
                .map(|s| {
                    let h = crate::snapshot::held(&v, &s);
                    (s, h)
                })
                .collect(),
            Err(e) => return self.say(&format!("{vm}: {e:#}"), Level::Error),
        };
        self.overlay = Some(Overlay::Snapshots {
            vm: vm.to_string(),
            items,
            choice: 0,
        });
        // Enter on that snapshot runs the restore again.
        if let Some(m) = crate::snapshot::cut_off(&v) {
            self.say(&format!("{vm}: {m}"), Level::Warn);
        }
    }

    /// Whether the snapshots of the VM named `vm` wait ([`App::snapshots_wait`]), and says why.
    fn snapshots_held(&mut self, vm: &str) -> bool {
        let wait = self.snapshots_wait(vm);
        if let Some(why) = &wait {
            self.say(why, Level::Warn);
        }
        wait.is_some()
    }

    /// Takes a snapshot of the VM named `vm`, by `name` or the time it is taken. Where its raw
    /// disk is on a file system that makes no reflink, the full copy that takes is asked about
    /// first, unless `copy` agreed to it.
    fn take_snapshot(&mut self, vm: &str, name: Option<String>, copy: bool) {
        let Some(v) = self.vm_named(vm) else { return };
        if self.snapshots_held(vm) {
            return;
        }
        if !copy {
            match crate::snapshot::take_copy(&v) {
                Ok(None) => {}
                Ok(Some(c)) => {
                    self.overlay = Some(Overlay::Confirm {
                        title: format!("Copy {vm}'s disk in full?"),
                        body: format!(
                            "This disk's file system can't clone it, so the snapshot keeps a \
                             full copy of its data: {}.\n\nreims-ctl checks there's room \
                             first, and the copy shows how far it is. Esc stops nothing once \
                             it starts; quitting reims-ctl does, and leaves no snapshot.",
                            c.line
                        ),
                        options: vec![
                            ("Cancel", Action::Snapshots(vm.to_string())),
                            (
                                "Copy it",
                                Action::TakeSnapshot {
                                    vm: vm.to_string(),
                                    name,
                                    copy: true,
                                },
                            ),
                        ],
                        choice: 0,
                    });
                    return;
                }
                Err(e) => return self.say(&format!("{vm}: {e:#}"), Level::Error),
            }
        }
        self.spawn(vm, "taking a snapshot", move |p| {
            let s = crate::snapshot::take(&v, name.as_deref(), p, crate::snapshot::cancel_flag())?;
            Ok(format!(
                "{}: took the snapshot {:?}, which takes {}",
                v.name(),
                s.name,
                crate::snapshot::held(&v, &s).describe()
            ))
        });
    }

    fn snapshots_key(
        &mut self,
        k: KeyEvent,
        vm: String,
        items: Vec<(crate::snapshot::Snapshot, crate::snapshot::Held)>,
        choice: usize,
    ) {
        let choice = moved(k.code, choice, items.len());
        let selected = items.get(choice).map(|(s, _)| s.clone());
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return,
            KeyCode::Char('r') => return self.open_snapshots_of(&vm),
            KeyCode::Char('t') => {
                if !self.snapshots_held(&vm) {
                    let field = Field::text(
                        "name",
                        "Name",
                        "",
                        "What to call the snapshot, such as before the update. Left empty, it's \
                         named by the date and time it's taken.",
                    )
                    .tip("")
                    .placeholder("the date and time")
                    .names(Names::Snapshot, taken_by(&items, None));
                    let form =
                        Form::new(&format!("Take a snapshot of {vm}"), "Take it", vec![field]);
                    self.overlay =
                        Some(Overlay::Form(FormKind::Snapshot { vm, rename: None }, form));
                    return;
                }
            }
            KeyCode::Char('n') => {
                if let Some(s) = selected {
                    let field = Field::text("name", "Name", &s.name, "The snapshot's new name.")
                        .tip("")
                        .required()
                        .names(Names::Snapshot, taken_by(&items, Some(&s.name)));
                    let form = Form::new(&format!("Rename {:?}", s.name), "Rename it", vec![field]);
                    self.overlay = Some(Overlay::Form(
                        FormKind::Snapshot {
                            vm,
                            rename: Some(s.name),
                        },
                        form,
                    ));
                    return;
                }
            }
            KeyCode::Enter => {
                if let Some(s) = selected
                    && !self.snapshots_held(&vm)
                {
                    let copy = self
                        .vm_named(&vm)
                        .and_then(|v| crate::snapshot::restore_copy(&v, &s))
                        .map(|c| format!(" This takes a while: {}.", c.line))
                        .unwrap_or_default();
                    self.overlay = Some(Overlay::Confirm {
                        title: format!("Restore {vm} to {:?}?", s.name),
                        body: format!(
                            "What changed in {vm} since {} is lost, unless you take a snapshot \
                             first (t).{copy}\n\nIts disks, firmware variables and settings \
                             go back to what they were then. The snapshot stays, and so do the \
                             others.",
                            s.taken
                        ),
                        options: vec![
                            ("Cancel", Action::Snapshots(vm.clone())),
                            (
                                "Restore",
                                Action::RestoreSnapshot {
                                    vm,
                                    snapshot: s.name,
                                },
                            ),
                        ],
                        choice: 0,
                    });
                    return;
                }
            }
            KeyCode::Char('d') | KeyCode::Delete => {
                if let Some(s) = selected
                    && !self.snapshots_held(&vm)
                {
                    let held = items[choice].1.describe();
                    self.overlay = Some(Overlay::Confirm {
                        title: format!("Delete the snapshot {:?}?", s.name),
                        body: format!(
                            "It was taken {}, and takes {held}. Once it's deleted, {vm} can't go \
                             back to it.",
                            s.taken
                        ),
                        options: vec![
                            ("Cancel", Action::Snapshots(vm.clone())),
                            (
                                "Delete",
                                Action::DeleteSnapshot {
                                    vm,
                                    snapshot: s.name,
                                },
                            ),
                        ],
                        choice: 0,
                    });
                    return;
                }
            }
            _ => {}
        }
        self.overlay = Some(Overlay::Snapshots { vm, items, choice });
    }

    /// Runs `work` on a thread of its own and returns its id, or None, saying so, if the VM is
    /// busy.
    fn spawn<F, S>(&mut self, vm: &str, first: &str, work: F) -> Option<u64>
    where
        F: FnOnce(&mut dyn FnMut(&str)) -> Result<S> + Send + 'static,
        S: Into<Said>,
    {
        if self.activity.contains_key(vm) {
            self.say(&format!("{vm} is busy: {}", self.activity[vm]), Level::Warn);
            return None;
        }
        self.activity.insert(vm.to_string(), first.to_string());
        self.spawned += 1;
        let id = self.spawned;
        self.last_work.insert(vm.to_string(), id);
        let tx = self.tx.clone();
        let name = vm.to_string();
        std::thread::spawn(move || {
            let t = tx.clone();
            let n = name.clone();
            let mut progress = move |s: &str| {
                let _ = t.send(Msg::Progress(n.clone(), id, s.to_string()));
            };
            let r = work(&mut progress)
                .map(Into::into)
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Done(name, id, r));
        });
        Some(id)
    }

    /// Whether the VM named `vm` starts, and was stopped meanwhile.
    fn called_off(&self, vm: &str) -> bool {
        (self.starting.get(vm)).is_some_and(|off| off.load(Ordering::SeqCst))
    }

    /// Whether other work of `vm`'s began after the one of `id`.
    fn taken_over(&self, vm: &str, id: u64) -> bool {
        self.last_work.get(vm).is_some_and(|last| *last > id)
    }

    /// `spawn`, for a form's submit: the form shows the work's steps until it ends.
    fn spawn_for<F>(&mut self, f: &mut Form, vm: &str, first: &str, work: F) -> Result<()>
    where
        F: FnOnce(&mut dyn FnMut(&str)) -> Result<String> + Send + 'static,
    {
        let id = self
            .spawn(vm, first, work)
            .with_context(|| format!("{vm} is busy"))?;
        f.busy = Some((id, first.to_string()));
        Ok(())
    }

    fn run(&mut self, terminal: &mut DefaultTerminal) -> Result<()> {
        while !self.quit && !crate::os::closed() {
            // The main screen and the VM menu take the mouse. The views and forms leave it to
            // the terminal, whose selection copies their text.
            let mouse = matches!(self.overlay, None | Some(Overlay::Menu { .. }));
            if mouse != self.mouse_reported {
                report_mouse(mouse)?;
                self.mouse_reported = mouse;
            }
            if self.kitty_keys != self.keys_reported {
                report_keys(self.kitty_keys)?;
                self.keys_reported = self.kitty_keys;
            }
            terminal.draw(|f| self.draw(f))?;
            if event::poll(Duration::from_millis(250))? {
                match event::read()? {
                    Event::Key(k) if k.kind == KeyEventKind::Press => self.key(k),
                    Event::Mouse(m) => self.mouse(m),
                    _ => {}
                }
            }
            if let Some((vm, files)) = self.pending_page.take() {
                self.page(terminal, &vm, &files)?;
            }
            if let Some(vm) = self.pending_view.take() {
                self.show_screen(terminal, &vm)?;
            }
            if let Some(vm) = self.pending_sharing.take() {
                self.install_sharing(terminal, &vm)?;
            }
            if std::mem::take(&mut self.pending_services) {
                self.renew_services(terminal)?;
            }
            while let Ok(m) = self.rx.try_recv() {
                self.message(m);
            }
            if self.last_registry.elapsed() > Duration::from_secs(5) {
                let _ = self.reload();
            } else if self.last_state.elapsed() > Duration::from_secs(1) {
                self.refresh_state();
            }
        }
        Ok(())
    }

    /// Leaves the interface's screen for the plain terminal while `run` runs there.
    fn on_plain_terminal<T>(
        &mut self,
        terminal: &mut DefaultTerminal,
        run: impl FnOnce() -> T,
    ) -> Result<T> {
        self.hand_over()?;
        crate::os::restore_terminal();
        let result = run();
        enable_raw_mode()?;
        execute!(std::io::stdout(), EnterAlternateScreen)?;
        terminal.clear()?;
        Ok(result)
    }

    /// Shows a VM's logs in less, on the plain terminal: its own selection then copies their
    /// text, a long line whole. Without less, the QEMU log shows in a view of reims-ctl's own.
    fn page(&mut self, terminal: &mut DefaultTerminal, vm: &str, files: &[PathBuf]) -> Result<()> {
        match self.on_plain_terminal(terminal, || run_less(files))? {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => self.open_log(vm, false),
            Err(e) => self.say(&format!("less: {e}"), Level::Error),
        }
        Ok(())
    }

    /// Shows a running VM's screen in the terminal (view.rs) until its Control-].
    fn show_screen(&mut self, terminal: &mut DefaultTerminal, vm: &Vm) -> Result<()> {
        let view = || crate::view::run(vm, &crate::view::Options::default());
        match self.on_plain_terminal(terminal, view)? {
            // The viewer says something after only as the VM stops (view::run).
            Ok(Some(m)) => self.say_state(&m, Level::Info, vm.name(), None),
            Ok(None) => {}
            Err(e) => self.say(&format!("{}: {e:#}", vm.name()), Level::Error),
        }
        let _ = self.reload();
        Ok(())
    }

    /// Installs the host's Bluetooth sharing service on the plain terminal, where sudo asks for the
    /// password: [`sharing_offer`] had the yes to it.
    fn install_sharing(&mut self, terminal: &mut DefaultTerminal, vm: &str) -> Result<()> {
        let (host, install) = (self.host, self.host_wireless.install_service);
        match self.on_plain_terminal(terminal, || install(host))? {
            Ok(said) => self.say(&said, Level::Ok),
            Err(e) => self.failed(vm, format!("{e:#}")),
        }
        let _ = self.reload();
        self.open_waiting();
        Ok(())
    }

    /// Looks whether the host's sharing services are an older install's, as the terminal interface
    /// opens: it then asks once whether to renew them, unless the user said "not now" to these
    /// before, and offers it by a key for as long as they are.
    fn look_at_services(&mut self) {
        self.old_services = (self.host_services.asked)().is_some();
        self.ask_services = self.old_services && !(self.host_services.put_off)();
        self.open_waiting();
    }

    /// Opens the question whether to renew the host's older services, where they still are older.
    fn ask_services(&mut self) {
        match (self.host_services.asked)() {
            Some(asked) => self.overlay = Some(services_offer(asked)),
            None => {
                self.old_services = false;
                self.say("the services are this version's already", Level::Info);
            }
        }
    }

    /// Renews the host's older services on the plain terminal, where sudo asks for the password:
    /// [`services_offer`] had the yes to it.
    fn renew_services(&mut self, terminal: &mut DefaultTerminal) -> Result<()> {
        let HostServices { asked, renew, .. } = self.host_services;
        match self.on_plain_terminal(terminal, renew)? {
            Ok(said) => self.say(&said, Level::Ok),
            Err(e) => self.failed("services", format!("{e:#}")),
        }
        self.old_services = asked().is_some();
        let _ = self.reload();
        self.open_waiting();
        Ok(())
    }

    /// Says the error `e` of `vm`'s, which shows whole where the status line cuts it.
    fn failed(&mut self, vm: &str, e: String) {
        self.say(&format!("{vm}: {e}"), Level::Error);
        if cut_in_status(vm, &e) {
            self.failed_errors.push((vm.to_string(), e));
        }
    }

    fn message(&mut self, m: Msg) {
        match m {
            Msg::Paused(vm, pid, answer) => {
                self.probing.remove(&vm);
                if let Ok(paused) = answer
                    && let Some(r) = self
                        .rows
                        .iter_mut()
                        .find(|r| r.name == vm && r.pid == Some(pid))
                {
                    r.paused = paused;
                }
            }
            Msg::FirstBoot(level, line) => {
                self.say(&line, level);
                // Its QEMU ended, or runs again.
                let _ = self.reload();
            }
            Msg::Progress(vm, id, _) if self.taken_over(&vm, id) || self.called_off(&vm) => {}
            Msg::Progress(vm, id, s) => {
                self.say(&format!("{vm}: {s}"), Level::Info);
                if let Some(Overlay::Form(_, f)) = &mut self.overlay
                    && let Some((work, step)) = &mut f.busy
                    && *work == id
                {
                    *step = s.clone();
                }
                self.activity.insert(vm, s);
            }
            Msg::Done(vm, id, r) => {
                let over = self.taken_over(&vm, id);
                if !over {
                    self.activity.remove(&vm);
                    self.starting.remove(&vm);
                }
                // The form that started the work: open, or closed while it ran.
                let form = match self.overlay.take() {
                    Some(Overlay::Form(kind, f)) if matches!(f.busy, Some((w, _)) if w == id) => {
                        Some((kind, f))
                    }
                    other => {
                        self.overlay = other;
                        self.closed_forms.remove(&id)
                    }
                };
                match r {
                    _ if over && form.is_none() => {}
                    Ok(said) => {
                        self.done(&vm, said);
                        if let Some((FormKind::Create(_), f)) = &form
                            && f.is_shown("wireless")
                            && f.toggle("wireless")
                        {
                            self.wireless_on = Some(vm);
                        }
                    }
                    Err(e) => match form {
                        // It opens again as it was submitted, with the error to fix.
                        Some((kind, mut f)) => {
                            self.say(&format!("{vm}: {e}"), Level::Error);
                            f.busy = None;
                            f.error = Some(e);
                            // What failed may have changed the settings before it did.
                            if let FormKind::Edit(name) = &kind
                                && let Ok(vm) = Registry::load().and_then(|r| r.open(name))
                            {
                                self.opened.insert(f.id, vm.config);
                            }
                            self.failed_forms.push((kind, f));
                        }
                        None => self.failed(&vm, e),
                    },
                }
                let _ = self.reload();
            }
            Msg::Qemu(version) => self.qemu = Some(version),
            Msg::Looked => {
                self.asking_qemu = false;
                self.read_problems();
                // The question which VM to make says what runs each, which is known now.
                if let Some(Overlay::Confirm { body, options, .. }) = &mut self.overlay
                    && options.iter().any(|(_, a)| matches!(a, Action::Create(_)))
                {
                    *body = kinds_here(self.host);
                }
                self.say_of_ipsws();
            }
            Msg::Gpus(list) => {
                let options = gpu_options(&list);
                self.gpus = Some(list);
                if let Some(Overlay::Form(_, f)) = &mut self.overlay {
                    f.set_options("gpu", options);
                }
            }
            Msg::Ipsws(r) => {
                self.ipsw_catalog = Some(r);
                let options = ipsw_options(self.ipsw_catalog.as_ref());
                if let Some(Overlay::Form(FormKind::Create(p), f)) = &mut self.overlay
                    && *p == Profile::VmappleArm64
                    && f.is_shown("source")
                {
                    f.set_options("source", options);
                }
                self.say_of_ipsws();
            }
        }
        self.open_waiting();
    }

    // ------------------------------------------------------------ keys

    fn key(&mut self, k: KeyEvent) {
        if k.code == KeyCode::Char('c')
            && k.modifiers.contains(KeyModifiers::CONTROL)
            && self.overlay.is_none()
        {
            // The first while a start gives back its disk's space starts that VM at once.
            if !crate::os::take_first_interrupt() {
                self.try_quit();
            }
            return;
        }
        match self.overlay.take() {
            Some(Overlay::Form(kind, mut f)) => match f.handle_key(k) {
                form::Event::None => self.overlay = Some(Overlay::Form(kind, f)),
                form::Event::Cancel => {
                    if let Some((id, _)) = f.busy {
                        self.closed_forms.insert(id, (kind, f));
                    }
                }
                form::Event::Submit => match self.submit(&kind, &mut f) {
                    Ok(()) if f.busy.is_none() => {}
                    // The work it started runs: it stays open, until that succeeds.
                    Ok(()) => self.overlay = Some(Overlay::Form(kind, f)),
                    Err(e) => {
                        f.error = Some(format!("{e:#}"));
                        self.overlay = Some(Overlay::Form(kind, f));
                    }
                },
            },
            Some(Overlay::Text {
                title,
                lines,
                scroll,
                kind,
            }) => self.text_key(k, title, lines, scroll, kind),
            Some(Overlay::Confirm {
                title,
                body,
                options,
                choice,
            }) => self.confirm_key(k, title, body, options, choice),
            Some(Overlay::Menu {
                vm,
                choice,
                at,
                all,
            }) => self.menu_key(k, vm, choice, at, all),
            Some(Overlay::Usb { vm, devices, at }) => self.usb_key(k, vm, devices, at),
            Some(Overlay::Disks { vm, found, own, at }) => self.disks_key(k, vm, found, own, at),
            Some(Overlay::Downloads { items, choice }) => self.downloads_key(k, items, choice),
            Some(Overlay::Snapshots { vm, items, choice }) => {
                self.snapshots_key(k, vm, items, choice)
            }
            None => self.main_key(k),
        }
        self.open_waiting();
    }

    /// Opens a form whose work failed, shows an error the status line cut, offers the Bluetooth
    /// sharing service for a VM whose wireless was turned on, or asks about older services, once no
    /// other view is open.
    fn open_waiting(&mut self) {
        if self.overlay.is_some() {
            return;
        }
        if let Some((kind, f)) = self.failed_forms.pop() {
            self.overlay = Some(Overlay::Form(kind, f));
        } else if let Some((vm, e)) = self.failed_errors.pop() {
            self.overlay = Some(Overlay::Text {
                title: format!("{vm}: what went wrong  (Esc close)"),
                lines: e.lines().map(str::to_string).collect(),
                scroll: 0,
                kind: TextKind::Help,
            });
        } else if let Some(vm) = self.wireless_on.take()
            && (self.vm_named(&vm))
                .is_some_and(|v| (self.host_wireless.offers_service)(&v, self.host))
        {
            self.overlay = Some(sharing_offer(vm, bluetooth_sharing::what_here(self.host)));
        } else if std::mem::take(&mut self.ask_services) {
            self.ask_services();
        }
    }

    fn confirm_key(
        &mut self,
        k: KeyEvent,
        title: String,
        body: String,
        options: Vec<(&'static str, Action)>,
        choice: usize,
    ) {
        let n = options.len();
        let choice = match k.code {
            KeyCode::Left | KeyCode::Up | KeyCode::BackTab => (choice + n - 1) % n,
            KeyCode::Right | KeyCode::Down | KeyCode::Tab => (choice + 1) % n,
            KeyCode::Enter => return self.act(options[choice].1.clone()),
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('n') => {
                // Closed without an answer, the question about the services is put off too.
                if matches!(options[0].1, Action::PutOffServices) {
                    self.act(Action::PutOffServices);
                }
                return;
            }
            _ => choice,
        };
        self.overlay = Some(Overlay::Confirm {
            title,
            body,
            options,
            choice,
        });
    }

    fn menu_key(&mut self, k: KeyEvent, vm: String, choice: VmCommand, at: Position, all: bool) {
        let items = self.menu_items(&vm, all);
        if items.is_empty() {
            return;
        }
        let i = menu_index(&items, choice);
        let n = items.len();
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let choice = match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return,
            KeyCode::Char('c') if ctrl => return,
            KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab => items[(i + 1) % n].0,
            KeyCode::Up | KeyCode::Char('k') | KeyCode::BackTab => items[(i + n - 1) % n].0,
            KeyCode::Home => items[0].0,
            KeyCode::End => items[n - 1].0,
            KeyCode::Enter => return self.menu_command(&vm, items[i].0),
            KeyCode::Char(c) if !ctrl => match VmCommand::of_key(c) {
                Some(c) if items.iter().any(|it| it.0 == c) => return self.menu_command(&vm, c),
                _ => choice,
            },
            _ => choice,
        };
        self.overlay = Some(Overlay::Menu {
            vm,
            choice,
            at,
            all,
        });
    }

    fn mouse(&mut self, m: MouseEvent) {
        match self.overlay.take() {
            Some(Overlay::Menu {
                vm,
                choice,
                at,
                all,
            }) => self.menu_mouse(m, vm, choice, at, all),
            None => self.main_mouse(m),
            // The terminal reports the mouse only on the main screen and in the menu.
            other => self.overlay = other,
        }
    }

    /// A click selects a VM, a right click opens its menu there (with Ctrl, the menu of
    /// everything), and the wheel moves down and up the list, as the arrow keys do (as most
    /// terminals' wheels do on a screen of its own that leaves the mouse to them).
    fn main_mouse(&mut self, m: MouseEvent) {
        let at = Position::new(m.column, m.row);
        match m.kind {
            MouseEventKind::Down(b @ (MouseButton::Left | MouseButton::Right)) => {
                let Some(i) = self.row_at(at) else { return };
                self.table.select(Some(i));
                if b == MouseButton::Right {
                    self.open_menu(Some(at), m.modifiers.contains(KeyModifiers::CONTROL));
                }
            }
            MouseEventKind::ScrollDown => self.main_key(KeyCode::Down.into()),
            MouseEventKind::ScrollUp => self.main_key(KeyCode::Up.into()),
            _ => {}
        }
    }

    /// A click on an item does it, and one outside the menu closes it: a right click on
    /// another VM opens that VM's menu. The wheel moves through the items, as ↓ and ↑ do.
    fn menu_mouse(
        &mut self,
        m: MouseEvent,
        vm: String,
        choice: VmCommand,
        at: Position,
        all: bool,
    ) {
        let items = self.menu_items(&vm, all);
        let pos = Position::new(m.column, m.row);
        let inner = self.menu_area.inner(Margin::new(1, 1));
        let row = inner.contains(pos).then(|| usize::from(pos.y - inner.y));
        match (m.kind, row.and_then(|i| items.get(i))) {
            (MouseEventKind::Down(_), _) if !self.menu_area.contains(pos) => self.main_mouse(m),
            (MouseEventKind::Down(MouseButton::Left | MouseButton::Right), Some(&(c, _))) => {
                self.menu_command(&vm, c)
            }
            (MouseEventKind::ScrollDown, _) => {
                self.menu_key(KeyCode::Down.into(), vm, choice, at, all)
            }
            (MouseEventKind::ScrollUp, _) => self.menu_key(KeyCode::Up.into(), vm, choice, at, all),
            _ => {
                self.overlay = Some(Overlay::Menu {
                    vm,
                    choice,
                    at,
                    all,
                })
            }
        }
    }

    /// The VM whose row of the list holds the cell `at`.
    fn row_at(&self, at: Position) -> Option<usize> {
        let r = self.list_rows;
        let i = self.table.offset() + r.contains(at).then(|| usize::from(at.y - r.y))?;
        (i < self.rows.len()).then_some(i)
    }

    /// Opens the selected VM's menu, hanging from `at` or else from the VM's name in the list:
    /// with `all`, the menu of every command.
    fn open_menu(&mut self, at: Option<Position>, all: bool) {
        let Some(i) = self.table.selected() else {
            return;
        };
        let Some(row) = self.rows.get(i) else { return };
        let Some(&(first, _)) = self.menu_items(&row.name, all).first() else {
            return;
        };
        // The name shows on the VM's row, past the highlight symbol.
        let r = self.list_rows;
        let y = r.y + i.saturating_sub(self.table.offset()) as u16;
        self.overlay = Some(Overlay::Menu {
            vm: row.name.clone(),
            choice: first,
            at: at.unwrap_or(Position::new(r.x + 2, y.min(r.bottom().saturating_sub(1)))),
            all,
        });
    }

    /// The menu of the VM named `name`, with each item's label, of every command with `all`;
    /// empty when the list no longer has it.
    fn menu_items(&self, name: &str, all: bool) -> Vec<(VmCommand, &'static str)> {
        self.rows
            .iter()
            .find(|r| r.name == name)
            .map(|r| {
                let mut items = self.menu_of(r, all);
                items.retain(|(c, _)| all || self.blocked(r, *c).is_none());
                items
            })
            .unwrap_or_default()
    }

    /// [`vm_menu`], where a VM that starts can be stopped, and not started once more.
    fn menu_of(&self, r: &VmRow, all: bool) -> Vec<(VmCommand, &'static str)> {
        let mut items = vm_menu(r, all, self.host);
        if self.starting.contains_key(&r.name) && !all && r.pid.is_none() {
            items.retain(|(c, _)| *c != VmCommand::Start);
            items.insert(0, (VmCommand::Stop, STOP));
        }
        items
    }

    /// Does `c` to the VM named `vm`, the one a menu was opened on, which another VM may have
    /// replaced as the selected one since (a VM created selects itself when it appears).
    fn menu_command(&mut self, vm: &str, c: VmCommand) {
        let Some(i) = self.rows.iter().position(|r| r.name == vm) else {
            return;
        };
        self.table.select(Some(i));
        self.command(c);
    }

    fn text_key(
        &mut self,
        k: KeyEvent,
        title: String,
        lines: Vec<String>,
        scroll: usize,
        kind: TextKind,
    ) {
        // Scrolling counts the rows the lines wrap to in the terminal as it is now.
        let (w, h) = ratatui::crossterm::terminal::size().unwrap_or((120, 40));
        let (width, height) = text_inner(Rect::new(0, 0, w, h));
        let max = wrap_rows(&lines, width).len().saturating_sub(height);
        let page = height.max(1);
        let mut scroll = scroll.min(max);
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return,
            KeyCode::Down | KeyCode::Char('j') => scroll = (scroll + 1).min(max),
            KeyCode::Up | KeyCode::Char('k') => scroll = scroll.saturating_sub(1),
            KeyCode::PageDown | KeyCode::Char(' ') => scroll = (scroll + page).min(max),
            KeyCode::PageUp => scroll = scroll.saturating_sub(page),
            KeyCode::Home | KeyCode::Char('g') => scroll = 0,
            KeyCode::End | KeyCode::Char('G') => scroll = max,
            KeyCode::Char('w') => {
                if let TextKind::Command { vm, script } = &kind {
                    let r = self
                        .rows
                        .iter()
                        .find(|r| &r.name == vm)
                        .map(|r| r.dir.join(cli::SCRIPT_FILE));
                    if let Some(p) = r {
                        let res =
                            std::fs::write(&p, script).and_then(|_| crate::os::set_mode(&p, 0o755));
                        match res {
                            Ok(()) => self.say(&format!("wrote {}", paths::tilde(&p)), Level::Ok),
                            Err(e) => self.say(&format!("{}: {e}", p.display()), Level::Error),
                        }
                    }
                }
            }
            KeyCode::Char('y') => {
                if let TextKind::Command { script, .. } = &kind {
                    match copy_to_clipboard(script) {
                        Some(tool) => self.say(&format!("copied the command ({tool})"), Level::Ok),
                        None => {
                            let tools: Vec<_> = CLIPBOARD_TOOLS.iter().map(|t| t.0).collect();
                            self.say(
                                &format!(
                                    "no clipboard tool here took it ({}): press w to write it to a file",
                                    tools.join(", ")
                                ),
                                Level::Warn,
                            );
                        }
                    }
                }
            }
            KeyCode::Char('s') => {
                if let TextKind::Log { vm, serial } = &kind {
                    let vm = vm.clone();
                    let serial = !*serial;
                    self.open_log(&vm, serial);
                    return;
                }
            }
            KeyCode::Char('r') => {
                if let TextKind::Log { vm, serial } = &kind {
                    let (vm, serial) = (vm.clone(), *serial);
                    self.open_log(&vm, serial);
                    return;
                }
            }
            _ => {}
        }
        self.overlay = Some(Overlay::Text {
            title,
            lines,
            scroll,
            kind,
        });
    }

    /// The work under way, a line each: the VM or file it is for, and what it does.
    fn work(&self) -> String {
        (self.activity.iter())
            .map(|(k, v)| format!("{k}: {v}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Quits, after asking where work runs that quitting stops: a stop that only waits for QEMU to
    /// close ([`runtime::ENDING`]) is none.
    fn try_quit(&mut self) {
        if self.activity.values().all(|a| a == runtime::ENDING) {
            self.quit = true;
            return;
        }
        let busy = self.work();
        self.overlay = Some(Overlay::Confirm {
            title: "Quit while work is running?".into(),
            body: format!(
                "Quitting stops this work:\n{busy}\n\nA guest asked to shut down still does, but is \
                 not powered off if it does not. A VM being created is left unfinished; its download \
                 of macOS goes on when you create it again. A VM being restored or copied is removed. \
                 A snapshot under way leaves its VM as it was. A VM being suspended is saved first."
            ),
            options: vec![("Keep working", Action::None), ("Quit", Action::Quit)],
            choice: 0,
        });
    }

    fn main_key(&mut self, k: KeyEvent) {
        if let KeyCode::Char(c) = k.code
            && let Some(c) = VmCommand::of_key(c)
        {
            return self.command(c);
        }
        let n = self.rows.len();
        match k.code {
            KeyCode::Char('q') | KeyCode::Esc => self.try_quit(),
            KeyCode::Down | KeyCode::Char('j') if n > 0 => self
                .table
                .select(Some((self.table.selected().unwrap_or(0) + 1).min(n - 1))),
            KeyCode::Up | KeyCode::Char('k') if n > 0 => self
                .table
                .select(Some(self.table.selected().unwrap_or(0).saturating_sub(1))),
            KeyCode::Char('?') | KeyCode::Char('h') | KeyCode::F(1) => self.overlay = Some(help()),
            KeyCode::Char('n') => self.open_create(),
            KeyCode::Enter => self.open_menu(None, k.modifiers.contains(KeyModifiers::CONTROL)),
            KeyCode::Delete => self.ask_delete(),
            KeyCode::Char('u') => self.ask_update(),
            KeyCode::Char('B') if self.old_services => self.ask_services(),
            KeyCode::Char('D') => self.open_downloads(),
            KeyCode::Char('r') => {
                let _ = self.reload();
                self.say("reloaded", Level::Info);
            }
            _ => {}
        }
    }

    fn command(&mut self, c: VmCommand) {
        // What works on the VM says itself that it is busy.
        let busy = |r: &VmRow| self.activity.contains_key(&r.name);
        if let Some(why) = (self.selected())
            .filter(|r| c == VmCommand::Delete || !busy(r))
            .and_then(|r| self.blocked(r, c))
        {
            return self.say(&why, Level::Warn);
        }
        match c {
            VmCommand::Start => self.start(),
            VmCommand::View => self.view_screen(),
            VmCommand::Stop => self.stop(),
            VmCommand::Suspend => self.suspend(),
            VmCommand::Resume => self.resume(),
            VmCommand::PowerOff => self.ask_force_stop(),
            VmCommand::Edit => self.open_edit(),
            VmCommand::Usb => self.open_usb(),
            VmCommand::Disks => self.open_disks(),
            VmCommand::Snapshots => self.open_snapshots(),
            VmCommand::ShowCommand => self.show_command(),
            VmCommand::ToggleLogs => self.toggle_logs(),
            VmCommand::ViewLogs => self.view_logs(),
            VmCommand::Report => self.report(),
            VmCommand::UpdateOpencore => self.ask_update_opencore(),
            VmCommand::Delete => self.ask_delete(),
        }
    }

    /// Why `c` can't be done with the VM of `row` as it is now, though its state has it in its menu:
    /// what the command would be refused for, where that is known before it is asked for.
    fn blocked(&self, row: &VmRow, c: VmCommand) -> Option<String> {
        use VmCommand as C;
        let vm = row.vm.as_ref().ok()?;
        let name = &row.name;
        // reims-ctl does one thing with a VM at a time. A start can be stopped, once.
        if c == C::Stop && self.starting.contains_key(name) && !self.called_off(name) {
            return None;
        }
        let alone = matches!(
            c,
            C::Start | C::Stop | C::Suspend | C::Resume | C::Report | C::UpdateOpencore | C::Delete
        );
        if let Some(step) = self.activity.get(name).filter(|_| alone) {
            return Some(format!("{name} is busy: {step}"));
        }
        let state = State::of(vm, row.pid.is_some(), row.paused.is_some());
        match (state, c) {
            (State::Suspending, C::Stop | C::Suspend | C::Resume | C::Report) => Some(format!(
                "{name} is being suspended, and turns off by itself once it is saved."
            )),
            (State::Suspended, C::Edit | C::ToggleLogs | C::Usb | C::Disks | C::UpdateOpencore) => {
                Some(format!(
                    "{name} is suspended, and its settings can't change until it is back. Start it \
                 first."
                ))
            }
            (State::Running | State::Paused, C::Suspend) => {
                crate::suspend::known_refusal(vm, self.host, state == State::Paused)
            }
            (_, C::ViewLogs) if !vm.qemu_log().exists() && !vm.serial_log().exists() => {
                Some(format!("{name} has not run yet, so it has no logs."))
            }
            _ => None,
        }
    }

    /// What the menu of the VM of `row` has in another state than it is in now, each with why not
    /// in this one: the desktop interface shows it grey, so nothing comes and goes there.
    fn at_another_time(&self, row: &VmRow) -> Vec<(VmCommand, &'static str, String)> {
        use VmCommand as C;
        let Ok(vm) = &row.vm else { return Vec::new() };
        let name = &row.name;
        let now = self.menu_of(row, false);
        let why = match (row.pid.is_some(), crate::suspend::saved(vm)) {
            (true, _) => format!("{name} is running. Stop it first."),
            (false, true) => format!("{name} is suspended."),
            (false, false) => format!("{name} is not running."),
        };
        (vm_menu(row, true, self.host).into_iter())
            .filter(|(c, _)| match c {
                C::Suspend => crate::suspend::offered(vm.config.profile, self.host),
                C::UpdateOpencore => vm.config.q35.is_some(),
                C::PowerOff | C::Delete => true,
                _ => false,
            })
            .filter(|(c, _)| !now.iter().any(|n| n.0 == *c))
            .map(|(c, label)| (c, label, why.clone()))
            .collect()
    }

    /// Why the VM named `vm` can't be given a new snapshot now, or go back to one, or lose one.
    fn snapshots_wait(&self, vm: &str) -> Option<String> {
        let row = self.rows.iter().find(|r| r.name == vm)?;
        if let Some(step) = self.activity.get(vm) {
            return Some(format!("{vm} is busy: {step}"));
        }
        if row.pid.is_some() {
            return Some(format!(
                "{vm} is running. Stop it to take a snapshot, or to go back to one."
            ));
        }
        let of = row.vm.as_ref().ok()?;
        if crate::suspend::saved(of) {
            return Some(format!(
                "{vm} is suspended. Start it, then stop it, to take a snapshot or go back to one."
            ));
        }
        crate::first_boot::left(of).then(|| {
            format!(
                "{vm} has not finished its first start, and could not go back to before it. Start \
                 it once, and stop it when macOS is up."
            )
        })
    }

    /// Why reims-ctl can't update itself here.
    fn no_update() -> Option<String> {
        match update::Source::here() {
            Ok(update::Source::Package(p)) => Some(p.note()),
            Ok(update::Source::Checkout) => match install::Install::load() {
                Ok(None) => Some(format!(
                    "no install record: run {} in your reims-vgpu checkout once",
                    install::INSTALL_SCRIPT
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// Stops the mouse being reported, whatever the tracked state says, before less, the viewer
    /// or the shell takes the terminal. What the terminal reported before it stopped, such as a
    /// click's release or the wheel still turning, comes before its answer to where its cursor
    /// is, so it is read here, not by them. Keys reported the kitty way stop too.
    fn hand_over(&mut self) -> Result<()> {
        report_mouse(false)?;
        self.mouse_reported = false;
        if self.keys_reported {
            report_keys(false)?;
            self.keys_reported = false;
        }
        let _ = ratatui::crossterm::cursor::position();
        Ok(())
    }

    fn act(&mut self, a: Action) {
        match a {
            Action::None => {}
            Action::Downloads => self.open_downloads(),
            Action::DeleteDownload(name) => {
                match crate::downloads::delete(&name) {
                    Ok(s) => self.say(&s, Level::Ok),
                    Err(e) => self.say(&format!("{e:#}"), Level::Error),
                }
                self.open_downloads();
            }
            Action::ToggleUsb { vm, row } => {
                self.toggle_usb(&vm, &usb::host_devices(), &row);
                self.act(Action::Usb { vm, row });
            }
            Action::Usb { vm, row } => {
                self.overlay = Some(Overlay::Usb {
                    vm,
                    devices: usb::with_disks(),
                    at: Some(*row),
                })
            }
            Action::Quit => self.quit = true,
            Action::InstallSharing(vm) => self.pending_sharing = Some(vm),
            Action::RenewServices => self.pending_services = true,
            Action::PutOffServices => match (self.host_services.keep_put_off)() {
                Ok(()) => self.say("not now: B updates the services later", Level::Info),
                Err(e) => self.failed("services", format!("{e:#}")),
            },
            Action::Snapshots(vm) => self.open_snapshots_of(&vm),
            Action::TakeSnapshot { vm, name, copy } => self.take_snapshot(&vm, name, copy),
            Action::RestoreSnapshot { vm, snapshot } => {
                let Some(v) = self.vm_named(&vm) else { return };
                self.spawn(&vm, "restoring a snapshot", move |p| {
                    crate::snapshot::restore(&v, &snapshot, p, crate::snapshot::cancel_flag())
                });
            }
            Action::DeleteSnapshot { vm, snapshot } => {
                let Some(v) = self.vm_named(&vm) else { return };
                self.spawn(&vm, "deleting a snapshot", move |p| {
                    crate::snapshot::delete(&v, &snapshot, p)
                });
            }
            Action::Create(profile) => {
                if profile == Profile::VmappleArm64 {
                    self.ask_ipsws();
                }
                self.open_create_form(profile);
            }
            Action::Update(channel) => {
                self.update_requested = true;
                self.update_channel = channel;
                self.quit = true;
            }
            Action::Restart(exe) => {
                self.restart = Some(exe);
                self.quit = true;
            }
            Action::Delete { vm, keep_files } => match delete_vm(&vm, keep_files) {
                Ok(s) => {
                    self.say(&s, Level::Ok);
                    let _ = self.reload();
                }
                Err(e) => self.say(&format!("{e:#}"), Level::Error),
            },
            Action::UpdateOpencore(name) => {
                self.spawn(&name.clone(), "making a new OpenCore image", move |p| {
                    opencore::renew(&mut Registry::load()?.open(&name)?, None, p)
                });
            }
            Action::ForceStop(name) => {
                let Some(vm) = self.vm_named(&name) else {
                    return;
                };
                self.activity.remove(&name);
                if let Some(called_off) = self.starting.remove(&name) {
                    called_off.store(true, Ordering::SeqCst);
                }
                self.spawn(&name, "powering off", move |p| {
                    runtime::stop(&vm, true, None, |s| p(s))?;
                    let s = format!("{}: powered off", vm.name());
                    Ok(Said::stating(s, vm.name(), None))
                });
            }
        }
    }

    // ------------------------------------------------------------ actions

    fn start(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        if let Some(p) = runtime::pid(&vm) {
            let s = match self.selected().and_then(|r| r.paused.as_ref()) {
                Some(why) if why.resumes() => format!("{} is paused: R resumes it", vm.name()),
                Some(runtime::Paused::DiskWaits) => format!(
                    "{} waits for this computer's disk, and goes on by itself: K powers it off",
                    vm.name()
                ),
                Some(_) => format!(
                    "{} failed, and cannot be resumed: K powers it off, then s starts it again",
                    vm.name()
                ),
                None => format!("{} is already running", vm.name()),
            };
            return self.say_state(&s, Level::Info, vm.name(), Some(p));
        }
        if self.offer_restart() {
            return;
        }
        // What runtime::warnings finds shows in the VM's details, not here.
        let host = self.host;
        let tx = self.tx.clone();
        let name = vm.config.name.clone();
        let extras = runtime::StartExtras::default();
        let called_off = extras.called_off.clone();
        let work = self.spawn(&name, "starting", move |p| {
            // What the start did to its settings first, and why, follows the start's line.
            let mut said = Vec::new();
            let held = runtime::hold_to_start(&vm, p)?;
            // Its settings as they are now: the list's may be seconds old, and what the start
            // changes in them is saved.
            let mut vm = Vm::load(&vm.dir)?;
            let warned = runtime::prepare(&mut vm, &mut |s| said.push(s.to_string()));
            drop(held);
            // A start that fails still tells what was done to the VM first, as the move of its
            // disk to NVMe, which stays.
            let started = match runtime::start(&vm, host, false, &extras, p) {
                Ok(started) => started,
                Err(e) if e.is::<runtime::CalledOff>() => {
                    let how = match crate::suspend::saved(&vm) {
                        true => "still suspended, as you stopped it while it started",
                        false => "stopped before macOS was up",
                    };
                    let mut s = format!("{}: {how}", vm.name());
                    for n in &said {
                        s.push_str("; ");
                        s.push_str(n);
                    }
                    return Ok(Said::stating(s, vm.name(), None));
                }
                Err(e) if said.is_empty() => return Err(e),
                Err(e) => bail!("{e:#}; before that, {}", said.join("; ")),
            };
            if started.first_boot {
                watch_first_boot(vm.clone(), host, tx);
            }
            let mut s = started_line(vm.name(), started.pid, &started.window);
            let notes = started.launch_note.iter().chain(&started.notes);
            for n in said.iter().chain(&warned).chain(notes) {
                s.push_str("; ");
                s.push_str(n);
            }
            let mut heed = warned;
            heed.extend(started.notes);
            let shown = matches!(started.window, StartWindow::Open);
            let line = match started.window {
                StartWindow::Open => format!("{} is running", vm.name()),
                StartWindow::NotShown => {
                    format!("{} is running; its window has not shown yet", vm.name())
                }
                StartWindow::Headless | StartWindow::None(None) => {
                    format!("{} is running without a window", vm.name())
                }
                StartWindow::None(Some(why)) => {
                    heed.push(format!("It has no window: {why}."));
                    format!("{} is running without a window", vm.name())
                }
            };
            let began = Began {
                pid: started.pid,
                line,
                heed,
                cut: started.launch_note,
                done: said,
                shown: shown && !started.first_boot,
            };
            Ok(Said {
                began: Some(began),
                ..Said::stating(s, vm.name(), Some(started.pid))
            })
        });
        if work.is_some() {
            self.starting.insert(name, called_off);
        }
    }

    /// Says that the VM named `name` is not running.
    fn not_running(&mut self, name: &str) {
        self.say_state(&format!("{name} is not running"), Level::Info, name, None);
    }

    /// Stops the VM's start where the guest does not run yet, or can still be sent back to its
    /// saved state: nothing is lost then, and nobody is asked. Whether that is so.
    fn call_off(&mut self, vm: &Vm) -> bool {
        let Some(called_off) = self.starting.get(vm.name()) else {
            return false;
        };
        if runtime::pid(vm).is_some() && !crate::suspend::saved(vm) {
            return false;
        }
        called_off.store(true, Ordering::SeqCst);
        self.activity.insert(vm.name().into(), "stopping".into());
        self.say(&format!("{}: stopping", vm.name()), Level::Info);
        true
    }

    fn stop(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        if self.call_off(&vm) {
            return;
        }
        if self.starting.contains_key(vm.name()) {
            return self.ask_power_off(vm.name(), NOT_UP);
        }
        if !runtime::running(&vm) {
            return self.not_running(vm.name());
        }
        let timeout = vm.config.stop_timeout();
        self.spawn(&vm.config.name.clone(), "shutting down", move |p| {
            if runtime::no_macos_yet(&vm) {
                let s = format!("{}: macOS isn't up yet", vm.name());
                return Ok(Said {
                    not_up: true,
                    ..Said::stating(s, vm.name(), runtime::pid(&vm))
                });
            }
            let how = match runtime::stop(&vm, false, timeout, |s| p(s))? {
                runtime::Off::Shut => "stopped",
                runtime::Off::Cut => "powered off: macOS did not shut down",
            };
            let s = format!("{}: {how}", vm.name());
            Ok(Said::stating(s, vm.name(), None))
        });
    }

    /// Saves the VM to disk as it is and ends it (suspend::suspend), which says why where it does
    /// not.
    fn suspend(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        if !runtime::running(&vm) {
            return self.not_running(vm.name());
        }
        let host = self.host;
        self.spawn(&vm.config.name.clone(), "suspending", move |p| {
            let s = crate::suspend::suspend(&vm, host, p, crate::suspend::cancel_flag())?;
            Ok(Said::stating(s, vm.name(), None))
        });
    }

    /// Resumes the paused VM (runtime::resume), which says why where it does not.
    fn resume(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        self.spawn(&vm.config.name.clone(), "resuming", move |_| {
            let s = runtime::resume(&vm)?;
            Ok(Said::stating(s, vm.name(), runtime::pid(&vm)))
        });
    }

    fn ask_force_stop(&mut self) {
        let Some(row) = self.selected() else { return };
        if row.pid.is_none() {
            let n = row.name.clone();
            return self.not_running(&n);
        }
        let name = row.name.clone();
        let saving = (row.vm.as_ref()).is_ok_and(crate::suspend::under_way);
        let body = if saving {
            "It is being suspended, and turns off by itself once it is saved. Powered off now, it loses \
             what is unsaved in its open apps."
        } else {
            "What the guest has not written to its disk is lost. Stop VM (x) asks it to shut down first."
        };
        self.ask_power_off(&name, body);
    }

    fn ask_power_off(&mut self, name: &str, body: &str) {
        self.overlay = Some(Overlay::Confirm {
            title: format!("Power off {name}?"),
            body: body.into(),
            options: vec![
                ("Cancel", Action::None),
                ("Power off", Action::ForceStop(name.into())),
            ],
            choice: 0,
        });
    }

    fn ask_delete(&mut self) {
        let Some(row) = self.selected() else { return };
        let name = row.name.clone();
        if let Some(p) = row.pid {
            let s = format!("{name} is running: stop it first");
            return self.say_state(&s, Level::Warn, &name, Some(p));
        }
        if row.missing() {
            self.overlay = Some(Overlay::Confirm {
                title: format!("Take {name} off the list?"),
                body: crate::cli::gone_question(&row.dir).joined("\n\n"),
                options: vec![
                    ("Cancel", Action::None),
                    (
                        "Take it off the list",
                        Action::Delete {
                            vm: name,
                            keep_files: true,
                        },
                    ),
                ],
                choice: 0,
            });
            return;
        }
        let dir = paths::tilde(&row.dir);
        let keeping = (
            "Delete it, keep its files",
            Action::Delete {
                vm: name.clone(),
                keep_files: true,
            },
        );
        let title = format!("Delete {name}?");
        // Its files can't go where another VM's are among them.
        let (body, options) = match crate::cli::files_in_use(&name, &row.dir) {
            Some(why) => (
                format!("Its files stay: {why}. It only goes off this list."),
                vec![("Cancel", Action::None), keeping],
            ),
            None => (
                format!(
                    "{}Deleting its files removes {dir}, with its disks, for good.\n\nKeeping its files \
                     only takes it off this list. A disk used in place, outside that directory, \
                     stays either way.",
                    crate::cli::also_lost(&row.dir)
                ),
                vec![
                    ("Cancel", Action::None),
                    (
                        "Delete it and its files",
                        Action::Delete {
                            vm: name,
                            keep_files: false,
                        },
                    ),
                    keeping,
                ],
            ),
        };
        self.overlay = Some(Overlay::Confirm {
            title,
            body,
            options,
            choice: 0,
        });
    }

    fn ask_update_opencore(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        let name = vm.name().to_string();
        let Some(q) = &vm.config.q35 else {
            self.say(
                &format!("{name} boots no OpenCore: only x86-64 VMs do"),
                Level::Info,
            );
            return;
        };
        if let Some(p) = runtime::pid(&vm) {
            let s = format!("{name} is running: stop it first");
            return self.say_state(&s, Level::Warn, &name, Some(p));
        }
        if self.offer_restart() {
            return;
        }
        let image = vm.path(&q.opencore);
        let id = match opencore::Config::read(&image, q.opencore_format).and_then(|c| c.identity())
        {
            Ok(id) => id,
            Err(e) => {
                let image = paths::tilde(&image);
                self.say(
                    &format!("{name}: read the Mac {image} presents: {e:#}"),
                    Level::Error,
                );
                return;
            }
        };
        self.overlay = Some(Overlay::Confirm {
            title: format!("Make {name} a new OpenCore image?"),
            body: format!(
                "The image it has is deleted, with anything else changed in it.\n\nThe new one is for \
                 its graphics, {}, with the drivers this reims-ctl carries. It presents the same Mac, \
                 {}, with serial {}, and the VM keeps its OVMF variables, which hold its boot \
                 entries, and its boot selection (e changes it).",
                vm.config.graphics().id(),
                crate::reims_util::mac_named(&id.model),
                id.serial
            ),
            options: vec![
                ("Cancel", Action::None),
                ("Make it", Action::UpdateOpencore(name)),
            ],
            choice: 0,
        });
    }

    fn ask_update(&mut self) {
        if let Some(why) = App::no_update() {
            return self.say(&why, Level::Warn);
        }
        let source = match update::Source::here() {
            Ok(s) => s,
            Err(e) => return self.say(&format!("{e:#}"), Level::Error),
        };
        let running = self.rows.iter().filter(|r| r.pid.is_some()).count();
        let mut note = if running > 0 {
            format!(" {running} VM(s) running keep their current QEMU until they restart.")
        } else {
            String::new()
        };
        if let Some(slower) = update::slower_start(self.host) {
            note.push_str(&format!(" {slower}"));
        }
        let stops = self.restart_stops_work();
        match source.follows() {
            Ok(Some(kind)) => {
                self.overlay = Some(release_offer(
                    &source,
                    kind,
                    &note,
                    &stops,
                    source.loses_suspended(),
                ));
                return;
            }
            Ok(None) => {}
            Err(e) => return self.say(&format!("{e:#}"), Level::Error),
        }
        let i = match install::Install::load() {
            Ok(Some(i)) => i,
            // Said above.
            Ok(None) => return,
            Err(e) => {
                self.say(&format!("{e:#}"), Level::Error);
                return;
            }
        };
        let current = update::current_branch(&i.repo)
            .as_deref()
            .and_then(Channel::of);
        // __record-install installs reims-util where the host makes x86-64 VMs, or where one is
        // beside reims-ctl (cli.rs).
        let what = if self.host.default_profile() == Some(Profile::Q35X86_64)
            || reims_util::beside().is_some()
        {
            "reims-ctl, the library, QEMU and reims-util"
        } else {
            "reims-ctl, the library and QEMU"
        };
        let mut options = vec![("Cancel", Action::None), ("Update", Action::Update(None))];
        for c in Channel::BRANCHES
            .into_iter()
            .filter(|&c| Some(c) != current)
        {
            let label = match c {
                Channel::Stable => "Switch to stable",
                _ => "Switch to development",
            };
            options.push((label, Action::Update(Some(c))));
        }
        self.overlay = Some(Overlay::Confirm {
            title: "Update reims-ctl?".into(),
            body: format!(
                "This pulls {}, which follows {}, and rebuilds it (a few minutes; the build's output \
                 shows here), then restarts reims-ctl.{stops}\n\nIt rebuilds {what}. A switch checks \
                 out that channel's branch first, and later updates stay on it: stable is master, and \
                 development gets changes first.{note}",
                paths::tilde(&i.repo),
                update::following(&i.repo)
            ),
            options,
            choice: 1,
        });
    }

    /// What a restart of reims-ctl stops, where work runs: lines to end a question's first paragraph
    /// with, or nothing.
    fn restart_stops_work(&self) -> String {
        if self.activity.is_empty() {
            return String::new();
        }
        let busy = self.work();
        format!(
            "\nThe restart stops this work, as quitting does (a download of macOS picks up where it \
             stopped):\n{busy}"
        )
    }

    /// Where reims-ctl was updated from elsewhere since this one started
    /// ([`update::binary_replaced`]), what would start a VM, make one or its OpenCore image, or
    /// show its QEMU command is refused ([`update::refuse_replaced`]): offers to restart it
    /// instead, and says so.
    fn offer_restart(&mut self) -> bool {
        let Some(exe) = update::binary_replaced() else {
            return false;
        };
        self.restart_offer(exe);
        true
    }

    /// Asks whether to run `exe`, the reims-ctl installed over this one's binary, in its place.
    fn restart_offer(&mut self, exe: PathBuf) {
        self.overlay = Some(Overlay::Confirm {
            title: "reims-ctl was updated: restart it?".into(),
            body: format!(
                "{}.{}\n\nRestart quits this one and runs the new one. VMs that are running keep \
                 running.",
                update::replaced_note(&exe),
                self.restart_stops_work()
            ),
            options: vec![("Cancel", Action::None), ("Restart", Action::Restart(exe))],
            choice: 1,
        });
    }

    /// Opens the selected VM's USB devices, where its host passes them through.
    fn open_usb(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        if let Err(why) = usb_available(self.host, &vm) {
            return self.say(&why, Level::Warn);
        }
        let devices = usb::with_disks();
        self.overlay = Some(Overlay::Usb {
            vm: vm.config.name.clone(),
            at: self.usb_rows(vm.name(), &devices).into_iter().next(),
            devices,
        });
    }

    /// How many of the host's USB devices the VM named `vm` takes beside its webcam.
    fn usb_most(&self, vm: &str) -> usize {
        let vm = self.vm_named(vm);
        let max = usb::devices_max(vm.as_ref().map_or(Profile::Q35X86_64, |v| v.config.profile));
        max - usize::from(vm.is_some_and(|v| !v.config.webcam.is_off()))
    }

    /// The rows of the USB devices' view of the VM named `vm`: the host's `devices`, each
    /// with what of the VM's settings, as the list last read them, gives it.
    fn usb_rows(&self, vm: &str, devices: &[usb::HostDevice]) -> Vec<usb::Row> {
        let chosen = (self.vm_named(vm))
            .map(|vm| vm.config.usb)
            .unwrap_or_default();
        usb::rows(&chosen, devices)
    }

    fn open_downloads(&mut self) {
        self.overlay = Some(Overlay::Downloads {
            items: crate::downloads::list_in_use(),
            choice: 0,
        });
    }

    fn downloads_key(&mut self, k: KeyEvent, items: Vec<crate::downloads::Item>, choice: usize) {
        let choice = moved(k.code, choice, items.len());
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return,
            KeyCode::Char('r') => return self.open_downloads(),
            KeyCode::Char('d') | KeyCode::Delete => {
                if let Some(i) = items.get(choice) {
                    let name = i.name();
                    self.overlay = Some(Overlay::Confirm {
                        title: "Delete a download".into(),
                        body: format!(
                            "Delete {name}, {}? A later VM of its macOS downloads it again.",
                            crate::downloads::size(i.bytes)
                        ),
                        options: vec![
                            ("Delete", Action::DeleteDownload(name)),
                            ("Keep", Action::Downloads),
                        ],
                        choice: 1,
                    });
                    return;
                }
            }
            _ => {}
        }
        self.overlay = Some(Overlay::Downloads { items, choice });
    }

    fn usb_key(
        &mut self,
        k: KeyEvent,
        vm: String,
        mut devices: Vec<usb::HostDevice>,
        at: Option<usb::Row>,
    ) {
        let rows = self.usb_rows(&vm, &devices);
        let i = row_of(&rows, &at, usb::Row::same);
        let now = moved_from(k.code, i, rows.len()).and_then(|i| rows.get(i));
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return,
            KeyCode::Char('r') => {
                devices = usb::with_disks();
                self.say("rescanned this host's USB devices", Level::Info);
            }
            KeyCode::Char(' ') | KeyCode::Enter => {
                if let Some(row) = now {
                    if self.runs(&vm)
                        && let Some(ask) = usb::eject_first(&vm, row)
                    {
                        self.overlay = Some(ask_eject(vm, row.clone(), ask));
                        return;
                    }
                    self.toggle_usb(&vm, &devices, row);
                }
            }
            _ => {}
        }
        // One that is gone for now is selected again once it is back.
        let at = now.cloned().or(at);
        self.overlay = Some(Overlay::Usb { vm, devices, at });
    }

    /// Gives the VM named `name` the device of `row`, or takes it back: at once while it runs
    /// (usb::apply).
    fn toggle_usb(&mut self, name: &str, devices: &[usb::HostDevice], row: &usb::Row) {
        let Some(vm) = self.vm_named(name) else {
            return;
        };
        match usb::apply(&vm, |cur| usb::toggle(cur, devices, row)) {
            Ok((_, said)) => {
                let failed = said
                    .iter()
                    .any(|s| s.contains("failed") || s.contains("can't"));
                self.say(
                    &said.join("; "),
                    if failed { Level::Warn } else { Level::Ok },
                );
            }
            Err(e) => self.say(&format!("{e:#}"), Level::Error),
        }
        let _ = self.reload();
    }

    /// Opens the selected VM's host disks, where its host passes them through.
    fn open_disks(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        if let Err(why) = disks_available(self.host, &vm) {
            return self.say(&why, Level::Warn);
        }
        let own = disks::own_devs(&vm, &disks::HostUse::current());
        let found = disks::host_disks();
        self.overlay = Some(Overlay::Disks {
            vm: vm.config.name.clone(),
            at: self.disks_rows(vm.name(), &found).into_iter().next(),
            found,
            own,
        });
    }

    /// The rows of the disks' view of the VM named `vm`: the host's disks `found`, each with
    /// what of the VM's settings, as the list last read them, gives it.
    fn disks_rows(&self, vm: &str, found: &[disks::HostDisk]) -> Vec<disks::Row> {
        let chosen = (self.vm_named(vm))
            .map(|vm| vm.config.host_disks)
            .unwrap_or_default();
        disks::rows(&chosen, found)
    }

    fn disks_key(
        &mut self,
        k: KeyEvent,
        vm: String,
        mut found: Vec<disks::HostDisk>,
        own: Vec<disks::Dev>,
        at: Option<disks::Row>,
    ) {
        let rows = self.disks_rows(&vm, &found);
        let i = row_of(&rows, &at, disks::Row::same);
        let now = moved_from(k.code, i, rows.len()).and_then(|i| rows.get(i));
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return,
            KeyCode::Char('r') => {
                found = disks::host_disks();
                self.say("rescanned this host's disks", Level::Info);
            }
            KeyCode::Char(' ') | KeyCode::Enter => {
                if let Some(row) = now {
                    self.toggle_disk(&vm, row, &own);
                }
            }
            _ => {}
        }
        let at = now.cloned().or(at);
        self.overlay = Some(Overlay::Disks { vm, found, own, at });
    }

    /// Gives the VM named `name` the disk of `row`, or takes it back, from its next start
    /// (disks::apply): a disk the host uses is refused, saying why. `own` are the devices that
    /// hold the VM's images.
    fn toggle_disk(&mut self, name: &str, row: &disks::Row, own: &[disks::Dev]) {
        let Some(vm) = self.vm_named(name) else {
            return;
        };
        match disks::apply(&vm, |cur| disks::toggle(cur, row, own)) {
            Ok((_, said)) => self.say(&said.join("; "), Level::Ok),
            Err(e) => self.say(&format!("{e:#}"), Level::Error),
        }
        let _ = self.reload();
    }

    fn toggle_logs(&mut self) {
        let Some(vm) = self.selected_vm() else {
            return;
        };
        // As saved now, not as the list last read it.
        let toggled = Vm::change(&vm.dir, |vm| {
            let logs = &mut vm.config.logs;
            logs.enabled = !logs.enabled;
            Ok(logs.enabled)
        });
        match toggled {
            Ok((vm, on)) => {
                let when = if runtime::running(&vm) {
                    " from its next start"
                } else {
                    ""
                };
                self.say(
                    &format!(
                        "{}: logs {}{when}{}",
                        vm.name(),
                        if on { "on" } else { "off" },
                        if on {
                            " (b makes a bug report of them)"
                        } else {
                            ""
                        }
                    ),
                    Level::Ok,
                );
                let _ = self.reload();
            }
            Err(e) => self.say(&format!("{e:#}"), Level::Error),
        }
    }

    fn report(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        let host = self.host;
        let logs_on = vm.config.logs.enabled;
        let doing = if runtime::pid(&vm).is_some() {
            "watching it for 10 s, then checking the GPU and writing a bug report"
        } else {
            "checking the GPU and writing a bug report"
        };
        self.spawn(&vm.config.name.clone(), doing, move |_| {
            let p = logs::bundle(&vm, host)?;
            let mut s = format!("wrote {}. {}", paths::tilde(&p), logs::still_private(&vm));
            if !logs_on {
                s.push_str(
                    " · logs were off: turn them on (l), reproduce the problem, and report again",
                );
            }
            Ok(s)
        });
    }

    fn show_command(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        if self.offer_restart() {
            return;
        }
        match cli::start_script(&vm, self.host, false, None, &[]) {
            Ok(script) => {
                self.overlay = Some(Overlay::Text {
                    title: format!(
                        "{}: the QEMU command  (w write {} · y copy · Esc close)",
                        vm.name(),
                        cli::SCRIPT_FILE
                    ),
                    lines: script.lines().map(String::from).collect(),
                    scroll: 0,
                    kind: TextKind::Command {
                        vm: vm.config.name.clone(),
                        script,
                    },
                });
            }
            Err(e) => self.say(&format!("{e:#}"), Level::Error),
        }
    }

    /// Has the run loop show the selected VM's screen in this terminal, where it runs.
    fn view_screen(&mut self) {
        let Some(r) = self.selected() else { return };
        if r.pid.is_none() {
            let name = r.name.clone();
            let s = format!("{name} is not running: s starts it");
            return self.say_state(&s, Level::Warn, &name, None);
        }
        self.pending_view = self.selected_vm();
    }

    /// The selected VM's QEMU log, then its serial console, for the run loop to show in less.
    fn view_logs(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        let files: Vec<PathBuf> = [vm.qemu_log(), vm.serial_log()]
            .into_iter()
            .filter(|f| f.exists())
            .collect();
        if files.is_empty() {
            let p = paths::tilde(&vm.qemu_log());
            self.say(
                &format!("{}: {p} does not exist yet", vm.name()),
                Level::Info,
            );
            return;
        }
        self.pending_page = Some((vm.config.name.clone(), files));
    }

    fn open_log(&mut self, name: &str, serial: bool) {
        let Some(vm) = self.vm_named(name) else {
            return;
        };
        let file = if serial {
            vm.serial_log()
        } else {
            vm.qemu_log()
        };
        let text = if file.exists() {
            runtime::tail(&file, 2000)
        } else {
            format!("{} does not exist yet", paths::tilde(&file))
        };
        let lines: Vec<String> = text.lines().map(String::from).collect();
        // Its end: drawing and the keys clamp this to the last screenful.
        let scroll = usize::MAX;
        let which = if serial { "serial console" } else { "QEMU log" };
        self.overlay = Some(Overlay::Text {
            title: format!(
                "{name}: {which}  (s {} · r reload · Esc close)",
                if serial { "QEMU log" } else { "serial console" }
            ),
            lines,
            scroll,
            kind: TextKind::Log {
                vm: name.to_string(),
                serial,
            },
        });
    }

    // ------------------------------------------------------------ forms

    fn gpu_field(&self, current: &crate::vm::Gpu) -> Field {
        let mut options = gpu_options(self.gpus.as_deref().unwrap_or(&[]));
        let selected = gpu_id(current);
        if !options.iter().any(|o| o.0 == selected) {
            options.push((
                selected.clone(),
                current.name.clone().unwrap_or_else(|| selected.clone()),
            ));
        }
        let looks = self.gpus.is_none();
        let help = if looks {
            "Looking for the host's GPUs…".to_string()
        } else {
            format!(
                "The GPU the library draws on. Automatic takes the only GPU, or, of several, a \
                 discrete GPU before an integrated one. {}",
                crate::cli::CROSSING
            )
        };
        let field = Field::choice("gpu", "GPU", options, &selected, &help);
        match looks {
            true => field,
            false => field.tip(
                "Automatic takes a discrete GPU before an integrated one. Take the one your screen \
                 is plugged into: from another, every frame is copied across to it.",
            ),
        }
    }

    /// The form of a new VM, or, where the host runs VMs of two profiles (x86-64 and arm64 VMs on
    /// x86-64 Linux), first the choice of one.
    fn open_create(&mut self) {
        if self.offer_restart() {
            return;
        }
        let host = self.host;
        let profiles = Profile::supported_on(host);
        match profiles {
            [] => self.say(crate::host::UNSUPPORTED, Level::Error),
            [profile] => self.open_create_form(*profile),
            _ => {
                let mut options: Vec<(&'static str, Action)> = profiles
                    .iter()
                    .map(|&p| (profile_label(p), Action::Create(p)))
                    .collect();
                options.push(("Cancel", Action::None));
                self.overlay = Some(Overlay::Confirm {
                    title: "New VM".into(),
                    body: kinds_here(host),
                    options,
                    choice: 0,
                });
            }
        }
    }

    /// Has the open form of a new arm64 VM say of each macOS that is known to run emulated here,
    /// beside others that don't, that it does.
    fn say_of_ipsws(&mut self) {
        let Some(Overlay::Form(FormKind::Create(p), f)) = &mut self.overlay else {
            return;
        };
        let (p, host) = (*p, self.host);
        if p != Profile::VmappleArm64 || crate::engine::known(p, host).own().is_none() {
            return;
        }
        let slow = |o: IpswOffer| {
            let version = o.version?;
            let runs = crate::engine::known_with(p, host, &version);
            let major = version.split('.').next()?;
            let said = format!("macOS {major} is emulated: several times slower.");
            runs.emulates(p, host).then_some((o.id, said))
        };
        let says = ipsw_offers(self.ipsw_catalog.as_ref()).into_iter();
        f.set_says("source", says.filter_map(slow).collect());
    }

    /// The form of a new VM of `profile`, one the host runs.
    fn open_create_form(&mut self, profile: Profile) {
        if let Some(why) = cannot_make(profile, self.host) {
            return self.say(&why, Level::Error);
        }
        if profile == Profile::VmappleArm64 {
            let options = ipsw_options(self.ipsw_catalog.as_ref());
            let first = options[0].0.clone();
            let mut fields = vec![
                Field::text("name", "Name", "", NAME_HELP)
                    .tip("")
                    .names(Names::Vm, self.taken())
                    .optional(&format!("named {}", create::NAME_PLACEHOLDER)),
                Field::choice(
                    "source",
                    "macOS from",
                    options,
                    &first,
                    "The macOS restored onto the VM's new disk, with tickets Apple signs for \
                     this VM, as a Mac restores one. reims-ctl downloads the IPSW of the one you \
                     choose from Apple once and keeps it for the next VM (D lists what's kept); \
                     a stopped download continues. For a macOS not listed, give an IPSW of your \
                     own.",
                )
                .tip(
                    "reims-ctl downloads it from Apple once, as an IPSW, and keeps that for the next \
                     VM. For a macOS not listed, give an IPSW of your own.",
                ),
                Field::path(
                    "ipsw",
                    "IPSW",
                    "",
                    "A Mac's IPSW (Tab completes), such as \
                     UniversalMac_14.6.1_23G93_Restore.ipsw, read where it is.",
                )
                .required()
                .show_if("source", &["path"]),
                Field::path(
                    "vm_folder",
                    "VM to copy",
                    "",
                    "The folder of a VM with macOS 14 or later that Apple's Virtualization framework \
                     runs (Tab completes), such as UTM's Mac.utm. Shut it down first, with FileVault \
                     off. Its files are copied, and stay as they are.",
                )
                .required()
                .tip("UTM's Mac.utm, say. Shut it down first, with FileVault off.")
                .show_if("source", &["vm"]),
                Field::text(
                    "disk_size",
                    "Disk size",
                    &format_mib(create::DEFAULT_DISK_MIB),
                    DISK_SIZE_HELP,
                )
                .required()
                .hide_if("source", "vm"),
            ];
            fields.extend(place_fields(profile));
            let form = Form::new("New arm64 VM", "create", fields);
            self.overlay = Some(Overlay::Form(FormKind::Create(profile), form));
            self.say_of_ipsws();
            return;
        }
        let mut fields = vec![
            Field::text("name", "Name", "", NAME_HELP)
                .tip("")
                .names(Names::Vm, self.taken())
                .optional(&format!("named {}", create::NAME_PLACEHOLDER)),
        ];
        if !matches!(self.macos_versions, Some(Ok(_))) {
            self.macos_versions = Some(reims_util::versions().map_err(|e| format!("{e:#}")));
        }
        let (options, version_help) = match &self.macos_versions {
            Some(Ok(list)) if !list.is_empty() => (
                list.iter()
                    .map(|v| (v.slug.clone(), v.name.clone()))
                    .collect(),
                "The macOS to download from Apple. x86-64 macOS 26 is the one we've tested."
                    .to_string(),
            ),
            Some(Ok(_)) => (
                opts(&[("", "none")]),
                "reims-util lists no versions.".to_string(),
            ),
            Some(Err(_)) => (
                opts(&[("", "unavailable")]),
                "The macOS to download from Apple.".to_string(),
            ),
            None => (opts(&[("", "unavailable")]), String::new()),
        };
        // A create refuses them, as this computer's CPU can't run them.
        let refused: Vec<(String, String)> = (self.macos_versions.iter().flatten().flatten())
            .filter_map(|v| {
                let why = crate::host::without_avx2(reims_util::major(v.number()))?;
                Some((v.slug.clone(), sentence(&why)))
            })
            .collect();
        let refused = match &self.macos_versions {
            Some(Err(e)) => vec![(String::new(), sentence(e))],
            _ => refused,
        };
        let can = |o: &&(String, String)| !refused.iter().any(|r| r.0 == o.0);
        let first = (options.iter().find(can).or(options.first()))
            .map(|o| o.0.clone())
            .unwrap_or_default();
        fields.extend([
            Field::choice("source", "macOS from", opts(&[("download", "Download it from Apple"), ("installer", "An installer image of my own"), ("disk", "A disk that has macOS already")]), "download", "reims-ctl downloads the installer, makes the VM's OpenCore image and a new disk, and the VM boots into the installer.").tip(""),
            Field::choice("macos", "macOS version", options, &first, &version_help).refused(refused).show_if("source", &["download"]),
            Field::choice("installer_kind", "Installer", opts(&[("online", "Online, about 1 GB"), ("offline", "Offline, 13 to 20 GB")]), "online", "Online is Apple's recovery image: macOS downloads the newest release as it installs. Offline holds one release whole, and installs with no network. Either is kept for the next VM, and a stopped download picks up where it stopped.").show_if("source", &["download"]),
            Field::text("release", "Release", "", "Optional: an exact release of that macOS, such as 26.6.2; empty for the newest. reims-util offline-installer list lists them.").optional("newest").show_if("installer_kind", &["offline"]),
            Field::path("installer", "Installer image", "", "An installer to boot (Tab completes): a raw image, such as a recovery image's BaseSystem.img, or a DMG, converted to a raw image in the VM's directory. Once macOS is installed, eject it in the edit form (e), with the VM running or not: it goes at the VM's next start.").required().tip(INSTALLER_TIP).show_if("source", &["installer"]),
            Field::text("disk_size", "Disk size", &format_mib(create::DEFAULT_DISK_MIB), DISK_SIZE_HELP).required().show_if("source", &["download", "installer"]),
            Field::path("disk_path", "Disk image", "", "A disk image (Tab completes): qcow2 or raw, or another qemu-img reads, such as a VDI or VMDK, converted to qcow2 in the VM's directory.").required().show_if("source", &["disk"]),
            Field::choice("disk_mode", "Use the disk by", opts(&[("copy", "Copying it (instant where the file system reflinks)"), ("in-place", "Using it in place")]), "copy", "A copy leaves the image as it was; in place, the VM writes the image itself. A copy is instant where the image and the VM's directory are on one file system that makes reflinks, such as btrfs or XFS; else it is a full copy, which says so, with its size, before it starts. An image neither qcow2 nor raw is converted, in either case, and left as it was.")
                .show_if("source", &["disk"]),
        ]);
        fields.extend(place_fields(profile));
        fields.push(graphics_field(Graphics::default()));
        if profile.gpu_choice(self.host) {
            fields.push(
                self.gpu_field(&crate::vm::Gpu::default())
                    .show_if("graphics", LIBRARY),
            );
        }
        fields.extend([
            Field::text("resolution", "Resolution", "1920x1080", RESOLUTION_HELP)
                .tip(RESOLUTION_TIP)
                .required()
                .show_if("graphics", LIBRARY),
            Field::text("refresh_rate", "Refresh rate", "auto", REFRESH_RATE_HELP)
                .tip(REFRESH_RATE_TIP)
                .required()
                .show_if("graphics", LIBRARY),
            Field::toggle(
                "logs",
                "Logs",
                false,
                "Keep the library's log and the serial console, for bug reports.",
            )
            .tip(LOGS_TIP),
            Field::toggle(
                "network",
                "Network",
                true,
                "User-mode networking (NAT). Installing from an offline installer, turn it off: \
                 with a network, its installer can download an update as it installs, a second \
                 download of the release. Turn it on in the VM's edit form once macOS is set up.",
            )
            .tip(NETWORK_TIP),
        ]);
        fields.extend(bridged_field(false, self.host.os));
        fields.extend([Field::text(
            "ssh_port",
            "SSH port",
            "",
            "Optional: a port on 127.0.0.1 forwarded to the guest's SSH (Remote Login).",
        )
        .optional("none")
        .tip(SSH_PORT_TIP)
        .hide_if("bridged", "yes")
        .show_if("network", &["yes"])]);
        if crate::wireless::gives_wireless(profile, self.host.os) {
            fields.push(wireless_field(false, self.host.os));
        }
        // Last, as hardly anyone gives one.
        fields.push(
            Field::path(
                "opencore",
                "OpenCore image",
                "",
                "Empty makes one for this VM, with OVMF, presenting the Mac of the image beside \
                 an existing disk (opencore.qcow2, as a VM's directory holds them), unless the \
                 disk is copied from a VM reims-ctl has, else a Mac identity of its own. Or an \
                 OpenCore image of yours to copy, with OVMF_CODE.fd and OVMF_VARS.fd beside it, \
                 such as the one a disk of macOS booted from, which keeps its Mac's identity.",
            )
            .tip(
                "Left empty, reims-ctl makes one for this VM. Or give one of yours, with \
                 OVMF_CODE.fd and OVMF_VARS.fd beside it: the one that a disk of macOS booted \
                 from keeps its Mac's identity.",
            )
            .optional("made for you"),
        );
        let form = Form::new("New VM", "create", fields);
        self.overlay = Some(Overlay::Form(FormKind::Create(profile), form));
    }

    fn open_edit(&mut self) {
        let Some(vm) = self.selected_vm() else { return };
        let c = &vm.config;
        let layout = create::layout_of(c);
        let mut fields = vec![cores_field(c.profile, layout.cores)];
        fields.extend(threads_field(c.profile, layout.threads));
        fields.push(
            Field::text(
                "memory",
                "Memory",
                &format_mib(c.memory_mib),
                "Such as 8 GB.",
            )
            .tip("")
            .unit(&memory_unit())
            .ram_of(c.profile),
        );
        // The displays', the resolution's, borderless's, the refresh rate's and the GPU's fields
        // are reims-vgpu's. An arm64 VM runs on nothing else, so it has them with no graphics to
        // pick.
        let arm64 = c.profile == Profile::VmappleArm64;
        if !arm64 {
            fields.push(graphics_field(c.graphics()));
        }
        fields.extend([
            displays_field(c.display.count).show_if("graphics", LIBRARY),
            Field::text(
                "resolution",
                "Resolution",
                &c.display.resolution,
                RESOLUTION_HELP,
            )
            .tip(RESOLUTION_TIP)
            .show_if("graphics", LIBRARY),
            Field::toggle(
                "borderless",
                "Borderless",
                c.display.borderless,
                "Windows without borders that fill their screens, one for each display.",
            )
            .show_if("graphics", LIBRARY),
            Field::toggle(
                "clipboard",
                "Shared Clipboard",
                c.clipboard,
                "Share copied text, links and images while the VM has focus. Applies immediately.",
            )
            .show_if("graphics", LIBRARY),
            Field::text(
                "refresh_rate",
                "Refresh rate",
                &refresh_rate_named(c.display.refresh_rate),
                REFRESH_RATE_HELP,
            )
            .tip(REFRESH_RATE_TIP)
            .show_if("graphics", LIBRARY),
        ]);
        if c.profile.gpu_choice(self.host) {
            fields.push(self.gpu_field(&c.gpu).show_if("graphics", LIBRARY));
        }
        // Not where the VM has no sound devices either way (crate::qemu::has_sound).
        let engine = crate::engine::of(&vm, self.host);
        if crate::qemu::silent(c.profile, self.host, engine.as_deref()).is_none() {
            let devices = if self.host.os == Os::Mac {
                "Two virtio sound devices on the Mac's sound, a speaker and a microphone. When an \
                 app in the VM first records, macOS asks whether it may use the microphone. To \
                 allow it later: System Settings, Privacy & Security, Microphone."
            } else if arm64 {
                "Two virtio sound devices on the host's sound, a speaker and a microphone."
            } else {
                "Two virtio sound devices on the host's sound, a speaker and a microphone, and the \
                 HDA controller OpenCore's boot chime plays on."
            };
            let audio_tip = if self.host.os == Os::Mac {
                "Silent, macOS can still play video, and nothing is heard here or recorded. When an \
                 app in the VM first records, this Mac asks whether it may use the microphone."
            } else {
                "Silent, macOS can still play video, and nothing is heard here or recorded."
            };
            fields.push(
                Field::choice(
                    "audio",
                    "Audio",
                    [("on", "On"), ("silent", "On, but silent"), ("off", "Off")]
                        .map(|(id, label)| (id.to_string(), label.to_string()))
                        .to_vec(),
                    match &c.audio {
                        a if !a.enabled => "off",
                        a if a.backend.as_deref() == Some(SILENT) => "silent",
                        _ => "on",
                    },
                    &format!(
                        "{devices} Silent, macOS has them, and nothing of them is heard here or \
                     recorded."
                    ),
                )
                .tip(audio_tip),
            );
            // The rows are built for the backend the VM would have once Audio is On: its own, or,
            // where it is silent (backend "none") or on default, the host's default backend. So a
            // VM set to "On, but silent" on a Linux host still lists its pinnable devices, rather
            // than reading as a host that can't pin.
            let on_backend = match c.audio.backend.as_deref() {
                Some(crate::vm::SILENT) | None => None,
                Some(_) => c.audio.backend.clone(),
            };
            let can_pin = crate::qemu::host_can_pin(&on_backend, self.host);
            let devices = if can_pin {
                let backend = on_backend.unwrap_or_else(|| cli::host_audio_backend(self.host));
                crate::os::pinnable_devices(&backend)
            } else {
                crate::os::PinnableDevices::default()
            };
            let mic_help = if can_pin {
                "Off (the microphone records silence), System default (the host's default recording \
                 device), or a specific host device to pin it to. A pinned microphone whose \
                 device is away records silence, never another device, and records it again \
                 once the device is back."
            } else {
                "Off (the microphone records silence) or System default (the host's default \
                 recording device). Pinning a specific device needs a Linux host (PipeWire, \
                 PulseAudio or ALSA); this host uses the system default."
            };
            let speaker_help = if can_pin {
                "Off (the speaker plays silence), System default (the host's default output \
                 device), or a specific host device to pin it to. A pinned speaker whose device \
                 is away uses the host's default, as a desktop does."
            } else {
                "Off (the speaker plays silence) or System default (the host's default output \
                 device). Pinning a specific device needs a Linux host (PipeWire, PulseAudio or \
                 ALSA); this host uses the system default."
            };
            let can_list = can_pin && devices.missing_tool.is_none();
            fields.push(
                audio_stream_field(
                    "audio_input",
                    "Microphone",
                    &c.audio.input,
                    &devices.inputs,
                    can_pin,
                    can_list,
                    mic_help,
                )
                .tip(""),
            );
            fields.push(
                audio_stream_field(
                    "audio_output",
                    "Speaker",
                    &c.audio.output,
                    &devices.outputs,
                    can_pin,
                    can_list,
                    speaker_help,
                )
                .tip(""),
            );
        }
        // Not on a Mac, where no VM is given one.
        if crate::webcam::available(c.profile, self.host).is_ok() {
            fields.push(webcam_field(&c.webcam, &c.usb, &usb::host_devices()));
        }
        fields.extend([
            Field::toggle(
                "logs",
                "Logs",
                c.logs.enabled,
                "The library's full log and the serial console, in the VM's logs/. Off, QEMU's \
                 log still keeps the library's warnings.",
            )
            .tip(LOGS_TIP),
            Field::text(
                "log_level",
                "Log level",
                &c.logs.level,
                "REIMS_VGPU_LOG's filter: error, warn, info, debug, trace, or target=level pairs.",
            )
            .show_if("logs", &["yes"]),
            Field::toggle(
                "network",
                "Network",
                c.network.enabled,
                "User-mode networking (NAT).",
            )
            .tip(NETWORK_TIP),
        ]);
        fields.extend(bridged_field(c.network.bridged, self.host.os));
        fields.extend([
            Field::text(
                "ssh_port",
                "SSH port",
                &c.network
                    .ssh_port
                    .map(|p| p.to_string())
                    .unwrap_or_default(),
                "A port on 127.0.0.1 forwarded to the guest's SSH; empty or 0 for none.",
            )
            .tip(SSH_PORT_TIP)
            .placeholder("none")
            .hide_if("bridged", "yes")
            .show_if("network", &["yes"]),
            Field::text(
                "forwards",
                "Other ports",
                &forwards_shown(&c.network.forwards),
                "Host ports forwarded into the guest, with a comma between two; empty for none. \
                 tcp:127.0.0.1:8080-:80 takes this computer's port 8080 to the guest's port 80, \
                 for this computer alone; 0.0.0.0 in place of 127.0.0.1 lets others on its \
                 network in, and udp: is for UDP.",
            )
            .placeholder("none")
            .hide_if("bridged", "yes")
            .show_if("network", &["yes"]),
            Field::text(
                "stop_timeout",
                "Shutdown timeout",
                &c.stop_timeout_secs.to_string(),
                "Seconds Stop VM (x) waits for the guest to shut down before it powers the VM \
                 off; 0 for no limit: it waits until the guest shuts down, and only Power off \
                 (K) pulls the plug.",
            )
            .tip(
                "How long Stop VM waits for macOS to shut down before it powers the VM off. 0 is no \
                 limit.",
            )
            .unit("seconds"),
        ]);
        if let Some(v) = &c.vmapple {
            fields.push(
                Field::text(
                    "serial",
                    "Serial number",
                    v.serial.as_deref().unwrap_or_default(),
                    "The serial number macOS reads: 1 to 31 letters and digits, or new for a \
                     random one. With another, macOS and the apps in it take the VM for another \
                     Mac.",
                )
                .placeholder(crate::vm::QEMU_SERIAL),
            );
        }
        if crate::wireless::gives_wireless(c.profile, self.host.os) || c.wireless {
            fields.push(wireless_field(c.wireless, self.host.os));
        }
        if let Some(q) = &c.q35 {
            let options =
                DiskController::ALL.map(|d| (d.id().to_string(), d.describe().to_string()));
            fields.push(Field::choice(
                "disk_controller",
                "Disk controller",
                options.to_vec(),
                q.controller_at_start().id(),
                "SATA, NVMe or virtio. macOS's installers and macOS find the disk on SATA or \
                 NVMe. On virtio an installed macOS 26 starts; other releases and the installers \
                 have not been tried there. Once macOS is installed, eject the installer before \
                 a move, or OpenCore may start it instead. Both can change while the VM runs, \
                 and take effect at its next start. A VM made before NVMe was the default moves \
                 to NVMe by itself at its first start with no installer attached; pick SATA to \
                 keep it there.",
            )
            .tip(
                "macOS finds the disk on SATA and on NVMe. On virtio, only an installed macOS 26 has \
                 been tried. Take the installer out before you change it, or the VM may start that \
                 instead.",
            ));
            fields.push(
                Field::path(
                    "installer",
                    "Installer image",
                    &installer_shown(&vm),
                    "A raw image, or a DMG, converted to a raw image in the VM's directory (Tab completes). Empty to eject, with the VM running or not: the installer goes at its next start.",
                )
                .tip(INSTALLER_TIP)
                .placeholder("none (ejected)"),
            );
        }
        if let Some(on) = opencore::shows_picker(&vm) {
            let running = runtime::running(&vm);
            let picker = Field::toggle(
                "boot_selection",
                "Boot selection",
                on,
                "OpenCore's boot picker at each start, to pick Recovery or another disk. Off, it \
                 boots macOS's startup disk at once. A change makes the VM a new OpenCore image \
                 presenting the same Mac, so the VM must be stopped.",
            );
            fields.push(picker.fixed(running.then(|| "Stop the VM to change this.".into())));
        }
        let extra = c
            .extra_args
            .iter()
            .map(|a| crate::vm::quote_word(a))
            .collect::<Vec<_>>()
            .join(" ");
        let env = c
            .extra_env
            .iter()
            .map(|(k, v)| format!("{k}={}", crate::vm::quote_word(v)))
            .collect::<Vec<_>>()
            .join(" ");
        fields.extend([
            Field::text(
                "extra_args",
                "Extra QEMU args",
                &extra,
                "More arguments for QEMU, shell-quoted; one with a backslash, as a Windows path \
                 has, in '...'.",
            )
            .placeholder("none")
            .tip(""),
            Field::text(
                "extra_env",
                "Extra environment",
                &env,
                "KEY=VALUE pairs for QEMU's environment, shell-quoted; a KEY is letters, digits \
                 and _, not starting with a digit; a VALUE with a backslash in '...'.",
            )
            .placeholder("none"),
        ]);
        let note = if runtime::running(&vm) {
            " (most changes apply at its next start)"
        } else {
            ""
        };
        let form = Form::new(&format!("Edit {}{note}", c.name), "save", fields);
        self.opened.insert(form.id, c.clone());
        self.overlay = Some(Overlay::Form(FormKind::Edit(c.name.clone()), form));
    }

    fn submit(&mut self, kind: &FormKind, f: &mut Form) -> Result<()> {
        match kind {
            FormKind::Snapshot { vm, rename } => {
                let name = f.text("name");
                let v = self
                    .vm_named(vm)
                    .with_context(|| format!("no VM named {vm}"))?;
                match rename {
                    Some(old) => {
                        let said = crate::snapshot::rename(&v, old, &name)?;
                        self.say(&said, Level::Ok);
                        self.open_snapshots_of(vm);
                    }
                    None => {
                        let name = (!name.trim().is_empty())
                            .then(|| crate::snapshot::check_name(&name))
                            .transpose()?;
                        if let Some(n) = &name
                            && crate::snapshot::list(&v)?.iter().any(|s| &s.name == n)
                        {
                            bail!("{vm} already has a snapshot named {n:?}");
                        }
                        self.take_snapshot(vm, name, false);
                    }
                }
                Ok(())
            }
            FormKind::Create(profile) => {
                if let Some(first) = f.go_to_missing() {
                    bail!("{first}");
                }
                let spec = self.spec_from(*profile, f)?;
                let host = self.host;
                let name = spec.name.clone();
                self.spawn_for(f, &name, "creating", move |p| {
                    let mut finished = String::new();
                    let vm = create::create(spec, host, &mut |s| {
                        if s == create::FINISHED {
                            finished = format!(" · {s}");
                        }
                        p(s);
                    })?;
                    if vm.config.profile == Profile::VmappleArm64 {
                        let engine = crate::engine::installed_for(&vm, host).name;
                        let lacks =
                            crate::qemu::lacks_sound(vm.config.profile, host, engine.as_deref());
                        let sound = lacks.map_or(String::new(), |lacks| format!(" · {lacks}"));
                        return Ok(format!(
                            "created {} in {}: its macOS is restored · s starts it, and its \
                             first start makes its Data volume and starts it again{sound}{finished}",
                            vm.name(),
                            paths::tilde(&vm.dir)
                        ));
                    }
                    let next = if runtime::install_steps(&vm).is_some() {
                        "; its details say how to install macOS"
                    } else {
                        ""
                    };
                    Ok(format!(
                        "created {} in {} · s starts it{next}{finished}",
                        vm.name(),
                        paths::tilde(&vm.dir)
                    ))
                })?;
                // Select it once it appears.
                self.pending_select = Some(name);
                Ok(())
            }
            FormKind::Edit(name) => {
                let was = Registry::load()?.open(name)?;
                let held = crate::hold::to_save(name, &was.dir)?;
                let opened = self.opened.get(&f.id);
                let saved = Vm::change(&was.dir, |vm| {
                    // Each field is saved: one that a command changed meanwhile would go back.
                    if opened.is_some_and(|shown| *shown != vm.config) {
                        bail!(
                            "{name}'s settings changed since you opened them here: close this, and \
                             open them again"
                        );
                    }
                    let installer = installer_change(vm, f)?;
                    let picker = picker_change(vm, f)?;
                    let graphics = vm.config.graphics();
                    let wireless = vm.config.wireless;
                    apply_edit(vm, f, self.gpus.as_deref())?;
                    if vm.config.webcam != was.config.webcam {
                        crate::webcam::refuse_taken(vm)?;
                    }
                    // A device pin only works on a Linux backend (pipewire/pa/alsa); refuse saving
                    // one this save newly pins where this host can't honour it, so no one chooses a
                    // microphone and the guest records a different one. Only a pin this save
                    // changes is refused: a pin left as it was (its row may even be hidden, with
                    // the audio off, or absent on an arm64 VM under Windows) is the start's to
                    // handle, which turns the microphone off and the speaker to the default.
                    if !crate::qemu::host_can_pin(&vm.config.audio.backend, self.host) {
                        for (label, old, new) in [
                            (
                                "Microphone",
                                &was.config.audio.input,
                                &vm.config.audio.input,
                            ),
                            ("Speaker", &was.config.audio.output, &vm.config.audio.output),
                        ] {
                            if let Some(d) = new.pinned()
                                && new != old
                            {
                                bail!(
                                    "this host's audio backend can't pin a device, so {label} \
                                     {d:?} can't be saved: set it to off or default. Pinning a \
                                     device needs a Linux host with PipeWire, PulseAudio or ALSA."
                                );
                            }
                        }
                    }
                    let wireless = vm.config.wireless && !wireless;
                    if wireless {
                        (self.host_wireless.check)(vm, self.host)?;
                    }
                    // A change of graphics makes the OpenCore image for them, where the VM is
                    // stopped; while it runs, its next start makes one without reims-vgpu's kexts
                    // on another device, and warns of an image that lacks them on reims-vgpu.
                    let image = picker.is_some()
                        || (vm.config.graphics() != graphics
                            && !runtime::running(vm)
                            && opencore::made_for_other_graphics(vm));
                    if (installer.is_some() || image)
                        && let Some(a) = self.activity.get(name)
                    {
                        bail!("{name} is busy: {a}");
                    }
                    // Before the settings are saved: a VM changed to reims-vgpu would keep an image
                    // without its drivers where the image is refused after them.
                    if image {
                        update::refuse_replaced()?;
                    }
                    Ok((installer, picker, image, wireless))
                });
                let (mut vm, (installer, picker, image, wireless)) = match saved {
                    Ok(saved) => saved,
                    Err(e) => {
                        // So that one opened again shows what the settings are now.
                        let _ = self.reload();
                        return Err(e);
                    }
                };
                self.opened.insert(f.id, vm.config.clone());
                let clipboard = self.apply_sharing(
                    name,
                    vm.config.clipboard != was.config.clipboard && was.config.graphics().library(),
                    || runtime::apply_clipboard(&vm, Duration::from_secs(2)),
                );
                drop(held);
                if wireless {
                    self.wireless_on = Some(name.clone());
                }
                // The webcam and clipboard change now, the rest at the next start.
                let webcam = if vm.config.webcam != was.config.webcam {
                    crate::webcam::follow(&vm, self.host)
                        .unwrap_or_else(|e| vec![format!("{e:#}")])
                        .iter()
                        .map(|s| format!("; {}", s.strip_prefix(&format!("{name}: ")).unwrap_or(s)))
                        .collect()
                } else {
                    String::new()
                };
                let only_live = {
                    let mut before = was.config.clone();
                    before.clipboard = vm.config.clipboard;
                    before.webcam = vm.config.webcam.clone();
                    before == vm.config
                };
                let note = if runtime::running(&vm) && !only_live {
                    " (at its next start)"
                } else {
                    ""
                };
                // Where wireless was turned on, and no new image is made here.
                let driver = (wireless && !image)
                    .then(|| opencore::wifi_driver_note(&vm))
                    .flatten()
                    .map(|n| format!("; {n}"))
                    .unwrap_or_default();
                let forwards = &vm.config.network.forwards;
                let windows = self.host.os == crate::host::Os::Windows;
                let firewall = (*forwards != was.config.network.forwards)
                    .then(|| crate::cli::firewall_note(forwards, windows))
                    .flatten()
                    .map(|n| format!("; {n}"))
                    .unwrap_or_default();
                let bridge = (!was.config.network.is_bridged())
                    .then(|| crate::bridge::notes(&vm, self.host))
                    .into_iter()
                    .flatten()
                    .map(|n| format!("; {n}"))
                    .collect::<String>();
                if clipboard.is_ok() {
                    self.say(
                        &format!("{name}: saved{note}{webcam}{driver}{firewall}{bridge}"),
                        Level::Ok,
                    );
                }
                self.reload()?;
                // After the rest is saved: a DMG takes seconds to convert, and a new OpenCore image
                // about as long. The image first: the form, submitted again after a failure, finds
                // it made, where it would convert a DMG again.
                if installer.is_some() || image {
                    let first = if image {
                        "making a new OpenCore image"
                    } else {
                        "changing the installer"
                    };
                    self.spawn_for(f, name, first, move |p| {
                        let mut done = Vec::new();
                        if image {
                            done.push(opencore::renew_keeping(&mut vm, picker, p)?);
                        }
                        if let Some(path) = installer {
                            done.push(set_installer(&mut vm, path, p)?);
                        }
                        Ok(done.join("; "))
                    })?;
                }
                clipboard
            }
        }
    }

    fn apply_sharing(
        &mut self,
        name: &str,
        changed: bool,
        apply: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if changed {
            self.pending_clipboard.insert(name.to_owned());
        }
        if self.pending_clipboard.contains(name) {
            apply()?;
            self.pending_clipboard.remove(name);
        }
        Ok(())
    }

    fn spec_from(&self, profile: Profile, f: &Form) -> Result<Spec> {
        let mut name = f.text("name");
        if name.is_empty() {
            if f.is_shown("macos") {
                // Its error first: a version that cannot be had names nothing.
                self.download_from(f)?;
            }
            name = self.free_name(&f.base_name());
        }
        crate::vm::check_name(&name)?;
        if self.rows.iter().any(|r| r.name == name) {
            // Refused by the list, with what to do where that VM's directory is gone; by the row
            // where it has gone off the list just now.
            Registry::load()?.check_free(&name)?;
            bail!("a VM named {name} already exists");
        }
        let mut s = Spec::new(&name);
        s.profile = Some(profile);
        let dir = f.text("dir");
        create::check_dir(std::path::Path::new(&dir))?;
        s.dir = (!dir.is_empty()).then(|| paths::absolute(&dir));
        let (cpus, threads) = create::asked_of(profile, layout_from(f)?)?;
        s.cpus = Some(cpus);
        s.threads_per_core = threads;
        s.memory_mib = Some(parse_size_mib(&f.text("memory")).context("memory")?);
        if f.is_shown("gpu") {
            s.gpu = gpu_from_choice(&f.choice("gpu"), self.gpus.as_deref().unwrap_or(&[]));
        }
        let opt_path = |key: &str| {
            let t = f.text(key);
            (!t.is_empty()).then(|| paths::absolute(&t))
        };
        match profile {
            Profile::Q35X86_64 => {
                let size = || -> Result<DiskSource> {
                    Ok(DiskSource::New {
                        size_mib: parse_size_mib(&f.text("disk_size")).context("disk size")?,
                    })
                };
                match f.choice("source").as_str() {
                    "download" => {
                        s.macos = Some(self.download_from(f)?);
                        s.disk = Some(size()?);
                    }
                    "installer" => {
                        s.installer =
                            Some(opt_path("installer").context("give the installer image")?);
                        s.disk = Some(size()?);
                    }
                    _ => {
                        s.disk = Some(DiskSource::Existing {
                            path: opt_path("disk_path").context("give the disk image's path")?,
                            mode: ImportMode::parse(&f.choice("disk_mode"))?,
                        });
                    }
                }
                s.opencore = opt_path("opencore");
            }
            Profile::VmappleArm64 => {
                let source = f.choice("source");
                if source == "vm" {
                    s.disk = Some(DiskSource::Existing {
                        path: opt_path("vm_folder").context("give the VM to copy")?,
                        mode: ImportMode::Copy,
                    });
                } else {
                    s.ipsw = Some(match source.as_str() {
                        "path" => opt_path("ipsw")
                            .context("give the IPSW to restore")?
                            .display()
                            .to_string(),
                        // latest, an earlier release's build, or the path of an IPSW downloaded
                        // before
                        _ => source,
                    });
                    s.disk = Some(DiskSource::New {
                        size_mib: parse_size_mib(&f.text("disk_size")).context("disk size")?,
                    });
                }
            }
        }
        if f.is_shown("graphics") {
            s.graphics = Some(Graphics::parse(&f.choice("graphics"))?);
        }
        // Hidden on VMware SVGA, which opens at the firmware's resolution: the default.
        if f.is_shown("resolution") {
            s.display.resolution = f.text("resolution");
        }
        if f.is_shown("refresh_rate") {
            s.display.refresh_rate = crate::vm::parse_refresh_rate(&f.text("refresh_rate"))?;
        }
        s.display.check()?;
        // The arm64 form has neither: its VM takes the defaults.
        if f.is_shown("logs") {
            s.logs = f.toggle("logs");
        }
        if f.is_shown("network") {
            s.network = f.toggle("network");
            s.bridged = f.is_shown("bridged") && f.toggle("bridged");
            if f.is_shown("ssh_port") {
                s.ssh_port = ssh_port_field(f)?;
            }
        }
        if f.is_shown("wireless") {
            s.wireless = f.toggle("wireless");
        }
        Ok(s)
    }

    /// The names a new VM can't have, and why: those of VMs, of one that is being made, and of a
    /// folder that is in its way.
    fn taken(&self) -> Vec<form::Taken> {
        let taken = |name: &str, folder: bool, why: String| form::Taken {
            name: name.into(),
            why,
            folder,
        };
        let vms = self.rows.iter().map(|r| {
            let why = format!("There is a VM named {} already.", r.name);
            taken(&r.name, false, why)
        });
        let made = self.activity.keys().map(|n| {
            let why = format!("A VM named {n} is being made.");
            taken(n, false, why)
        });
        let held = create::held_names().into_iter().map(|n| {
            let why = format!(
                "The folder for a VM of this name, {}, has files in it.",
                paths::tilde(&create::default_dir(&n))
            );
            taken(&n, true, why)
        });
        vms.chain(made).chain(held).collect()
    }

    /// `base`, or `base-2`, `base-3`… where a VM has the name, or its default directory holds
    /// files (a VM deleted with its files kept, or one whose create stopped).
    fn free_name(&self, base: &str) -> String {
        form::free(base, |n| {
            self.rows.iter().any(|r| r.name == n)
                || self.activity.contains_key(n)
                || std::fs::read_dir(create::default_dir(n)).is_ok_and(|mut d| d.next().is_some())
        })
    }

    /// The download the form asks for: its version, and an offline installer's release.
    fn download_from(&self, f: &Form) -> Result<reims_util::Download> {
        let slug = f.choice("macos");
        let version = match &self.macos_versions {
            Some(Ok(list)) => list.iter().find(|v| v.slug == slug),
            Some(Err(e)) => bail!("{e}"),
            None => None,
        }
        .context("choose the macOS version")?;
        let offline = f.choice("installer_kind") == "offline";
        if !offline {
            return Ok(reims_util::Download {
                version: slug,
                offline,
            });
        }
        let release = f.text("release");
        if release.is_empty() {
            return Ok(reims_util::Download {
                version: slug,
                offline,
            });
        }
        if release.split('.').next() != Some(version.number()) {
            bail!(
                "Release: a release of {}, such as {}.1, or empty for the newest",
                version.name,
                version.number()
            );
        }
        Ok(reims_util::Download {
            version: release,
            offline,
        })
    }

    // ------------------------------------------------------------ drawing

    fn draw(&mut self, f: &mut Frame) {
        if let Some(name) = self.pending_select.clone()
            && let Some(i) = self.rows.iter().position(|r| r.name == name)
        {
            self.table.select(Some(i));
            self.pending_select = None;
        }
        if (self.selected()).is_some_and(|r| r.vm.is_ok() && r.problems.is_none()) {
            self.read_problems();
        }
        let area = f.area();
        let width = area.width as usize;
        // A row each, unless the status or the hints are wider than the terminal.
        let status_rows = match &self.status {
            Some((s, _)) if cells::width(s) + 1 > width => 2,
            _ => 1,
        };
        let hints = key_hints(self.old_services);
        let hint_rows = if hints.width() > width { 2 } else { 1 };
        let [header, body, status, keys] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Min(5),
            Constraint::Length(status_rows),
            Constraint::Length(hint_rows),
        ])
        .areas(area);
        self.draw_header(f, header);
        if area.width >= 100 {
            let [list, detail] =
                Layout::horizontal([Constraint::Percentage(45), Constraint::Percentage(55)])
                    .areas(body);
            self.draw_list(f, list);
            self.draw_detail(f, detail);
        } else {
            // A short list leaves its rows to the details below it: its borders and header row
            // are 3.
            let most = body.height * 45 / 100;
            let list = match self.rows.len() {
                0 => most,
                n => most.min(u16::try_from(n + 3).unwrap_or(u16::MAX)),
            };
            let [list, detail] =
                Layout::vertical([Constraint::Length(list), Constraint::Min(0)]).areas(body);
            self.draw_list(f, list);
            self.draw_detail(f, detail);
        }
        self.draw_status(f, status);
        f.render_widget(Paragraph::new(hints).wrap(Wrap { trim: false }), keys);
        match &self.overlay {
            Some(Overlay::Form(_, form)) => form.render(f, area),
            Some(Overlay::Text {
                title,
                lines,
                scroll,
                ..
            }) => draw_text(f, area, title, lines, *scroll),
            Some(Overlay::Confirm {
                title,
                body,
                options,
                choice,
            }) => draw_confirm(f, area, title, body, options, *choice),
            Some(Overlay::Usb { vm, devices, at }) => {
                let rows = self.usb_rows(vm, devices);
                let i = row_of(&rows, at, usb::Row::same);
                let running = self.runs(vm);
                let max = self.usb_most(vm);
                draw_given(f, area, usb_view(vm, max, running, &rows, devices), i);
            }
            Some(Overlay::Disks { vm, found, own, at }) => {
                let rows = self.disks_rows(vm, found);
                let i = row_of(&rows, at, disks::Row::same);
                let running = self.runs(vm);
                let most = (self.vm_named(vm))
                    .and_then(|vm| vm.config.q35)
                    .map_or(0, |q| q.host_disk_ports().len());
                let view = disks_view(vm, running, &rows, own, most, i);
                draw_given(f, area, view, i);
            }
            Some(Overlay::Downloads { items, choice }) => draw_downloads(f, area, items, *choice),
            Some(Overlay::Snapshots { vm, items, choice }) => {
                let wait = self.snapshots_wait(vm);
                let left_out = (self.vm_named(vm))
                    .map(|vm| crate::snapshot::left_out(&vm))
                    .unwrap_or_default();
                draw_snapshots(f, area, vm, wait.as_deref(), items, &left_out, *choice);
            }
            // A menu whose VM has left the list closes.
            Some(Overlay::Menu {
                vm,
                choice,
                at,
                all,
            }) => match self.menu_items(vm, *all) {
                items if items.is_empty() => self.overlay = None,
                items => self.menu_area = draw_menu(f, area, vm, &items, *choice, *at),
            },
            None => {}
        }
    }

    fn draw_header(&self, f: &mut Frame, area: Rect) {
        let profile = self
            .host
            .default_profile()
            .map(|p| p.describe(self.host).to_string())
            .unwrap_or_else(|| "no VMs on this host".into());
        let mut spans = vec![
            Span::styled(
                " reims-ctl ",
                Style::new().fg(Color::Black).bg(Color::Cyan).bold(),
            ),
            Span::raw(format!("  {} · {profile}", self.host)),
        ];
        if self.host.default_profile().is_some() {
            spans.push(Span::raw(" · "));
            spans.push(match &self.qemu {
                Some(q) => Span::styled(q.clone(), Style::new().fg(Color::Green)),
                None => Span::styled("QEMU not installed", Style::new().fg(Color::Red).bold()),
            });
        }
        f.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    fn draw_list(&mut self, f: &mut Frame, area: Rect) {
        // Its rows show inside the border, below the header row.
        let [_, list_rows] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)])
            .areas(area.inner(Margin::new(1, 1)));
        self.list_rows = list_rows;
        let mut rows: Vec<Row> = self
            .rows
            .iter()
            .map(|r| {
                let fg = |c| Style::new().fg(c);
                let (state, style) = match (self.activity.get(&r.name), &r.vm) {
                    (Some(a), _) => (a.as_str(), fg(Color::Yellow)),
                    (None, Err(_)) if r.missing() => ("missing", fg(Color::Red)),
                    (None, Err(_)) => ("broken", fg(Color::Red)),
                    (None, Ok(vm)) => {
                        let state = State::of(vm, r.pid.is_some(), r.paused.is_some());
                        match (state, &r.paused) {
                            (State::Paused, Some(why)) => (why.short(), fg(Color::Red)),
                            (State::Running, _) if r.reset.is_some() => {
                                ("reset: waits for GPU", fg(Color::Yellow))
                            }
                            (State::Running, _) => (state.word(), fg(Color::Green)),
                            (State::Suspending, _) => (state.word(), fg(Color::Yellow)),
                            (State::Suspended, _) => (state.word(), fg(Color::Cyan)),
                            _ => (state.word(), Style::new().dim()),
                        }
                    }
                };
                let (cpus, mem) = match &r.vm {
                    Ok(vm) => (vm.config.cpus.to_string(), format_mib(vm.config.memory_mib)),
                    Err(_) => (String::new(), String::new()),
                };
                Row::new(vec![
                    Cell::from(r.name.clone()),
                    Cell::from(state).style(style),
                    Cell::from(cpus),
                    Cell::from(mem),
                ])
            })
            .collect();
        for (name, a) in &self.activity {
            if !self.rows.iter().any(|r| &r.name == name) {
                rows.push(Row::new(vec![
                    Cell::from(name.clone()),
                    Cell::from(a.clone()).style(Style::new().fg(Color::Yellow)),
                    Cell::from(""),
                    Cell::from(""),
                ]));
            }
        }
        let empty = rows.is_empty();
        let table = Table::new(
            rows,
            [
                Constraint::Min(12),
                Constraint::Min(12),
                Constraint::Length(5),
                Constraint::Length(7),
            ],
        )
        .header(Row::new(vec!["NAME", "STATE", "CPUS", "MEMORY"]).style(Style::new().bold().dim()))
        .block(Block::bordered().title(" VMs "))
        .row_highlight_style(
            Style::new()
                .bg(Color::Indexed(237))
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("› ");
        f.render_stateful_widget(table, area, &mut self.table);
        if empty {
            let inner = Rect {
                x: area.x + 2,
                y: area.y + 3,
                width: area.width.saturating_sub(4),
                height: 2,
            };
            f.render_widget(
                Paragraph::new("No VMs yet. Press n to create one.").dim(),
                inner,
            );
        }
    }

    fn draw_detail(&self, f: &mut Frame, area: Rect) {
        let block = Block::bordered().title(match self.selected() {
            Some(r) => format!(" {} ", r.name),
            None => " details ".into(),
        });
        let lines: Vec<Line> = match self.selected() {
            None => vec![Line::from("")],
            Some(r) => match &r.vm {
                Err(e) => vec![
                    Line::from(Span::styled(e.clone(), Style::new().fg(Color::Red))),
                    match r.missing() {
                        true => Line::from(MISSING),
                        false => Line::from(format!("directory {}", paths::tilde(&r.dir))),
                    },
                ],
                Ok(vm) => {
                    let mut settings =
                        describe(vm, self.host, r.paused.as_ref())
                            .into_iter()
                            .map(|(k, v)| {
                                Line::from(vec![
                                    Span::styled(format!("{k:<13} "), Style::new().dim()),
                                    Span::raw(v),
                                ])
                            });
                    // Its state first, then what there is to do or to know, and its other
                    // settings last: a small terminal shows only the first lines.
                    let mut lines: Vec<Line> = settings.by_ref().take(1).collect();
                    if r.pid.is_some() {
                        lines.push(Line::from(Span::styled(
                            "v shows its screen here, in the terminal",
                            Style::new().dim(),
                        )));
                    }
                    if let (Some(_), Some(waits)) = (r.pid, &r.reset) {
                        lines.push(Line::from(""));
                        lines.push(Line::from(Span::styled(
                            waits.as_str(),
                            Style::new().fg(Color::Yellow),
                        )));
                    }
                    if let Some(steps) = runtime::install_steps(vm) {
                        lines.push(Line::from(""));
                        lines.push(Line::from(steps));
                    }
                    for w in r.problems.iter().flatten() {
                        lines.push(Line::from(""));
                        lines.push(Line::from(Span::styled(
                            w.as_str(),
                            Style::new().fg(Color::Yellow),
                        )));
                    }
                    if lines.len() > 1 {
                        lines.push(Line::from(""));
                    }
                    lines.extend(settings);
                    lines
                }
            },
        };
        f.render_widget(
            Paragraph::new(lines)
                .block(block)
                .wrap(Wrap { trim: false }),
            area,
        );
    }

    fn draw_status(&self, f: &mut Frame, area: Rect) {
        let Some((s, level)) = &self.status else {
            return;
        };
        let style = match level {
            Level::Info => Style::new(),
            Level::Ok => Style::new().fg(Color::Green),
            Level::Warn => Style::new().fg(Color::Yellow),
            Level::Error => Style::new().fg(Color::Red),
        };
        f.render_widget(
            Paragraph::new(Span::styled(format!(" {s}"), style)).wrap(Wrap { trim: true }),
            area,
        );
    }
}

/// Whether the status line may cut the error `e` of `vm`: it has two rows, each of 80 characters
/// in a common terminal, and shows no second line.
fn cut_in_status(vm: &str, e: &str) -> bool {
    e.contains('\n') || vm.chars().count() + e.chars().count() > 150
}

/// The main screen's key hints: the everyday keys, the VM's menu, B where the host's sharing
/// services are older ones (`old_services`), and the help, which lists the rest.
fn key_hints(old_services: bool) -> Line<'static> {
    let mut keys = vec![
        ("n", "new"),
        ("Enter", "menu"),
        ("s", "start"),
        ("x", "stop"),
        ("u", "update"),
        ("?", "help"),
    ];
    if old_services {
        keys.insert(5, ("B", "services"));
    }
    // Non-breaking spaces inside each hint, so a narrow terminal wraps between hints only.
    let mut spans = Vec::new();
    for (k, what) in keys {
        if !spans.is_empty() {
            spans.push(Span::raw("  "));
        }
        spans.push(Span::styled(
            format!("\u{a0}{k}\u{a0}"),
            Style::new().fg(Color::Black).bg(Color::DarkGray),
        ));
        spans.push(Span::raw(format!("\u{a0}{what}")));
    }
    Line::from(spans)
}

/// The offer to install the host's Bluetooth sharing service, as wireless is turned on for `vm`:
/// `what` `reims-ctl set --wireless` says before it asks ([`bluetooth_sharing::what`]), its lines
/// joined where a sentence goes on, for the view to wrap.
fn sharing_offer(vm: String, what: &str) -> Overlay {
    let mut body = String::new();
    let mut last = "";
    for line in what.lines() {
        // A row of the list starts with a space.
        let own = last.ends_with(['.', ':']) || last.starts_with(' ') || line.starts_with(' ');
        if !last.is_empty() {
            body.push(if own { '\n' } else { ' ' });
        }
        body.push_str(line);
        last = line;
    }
    Overlay::Confirm {
        title: bluetooth_sharing::QUESTION.into(),
        body,
        options: vec![
            ("Not now", Action::None),
            ("Install", Action::InstallSharing(vm)),
        ],
        choice: 0,
    }
}

/// The question whether to renew the host's older sharing services, which `asked` puts
/// ([`bluetooth_sharing::renewal_asked`]).
fn services_offer(asked: String) -> Overlay {
    Overlay::Confirm {
        title: "Update the services you installed?".into(),
        body: format!("{asked}\n\nIf not now, B asks this again."),
        options: vec![
            ("Not now", Action::PutOffServices),
            ("Update", Action::RenewServices),
        ],
        choice: 1,
    }
}

/// The question before an update of an install that follows the releases of `kind`, with `note`,
/// what the update does to what runs now, and the work it `stops` and what it `loses`.
fn release_offer(
    source: &update::Source,
    kind: Kind,
    note: &str,
    stops: &str,
    loses: Option<String>,
) -> Overlay {
    let (switch, other) = match kind {
        Kind::Weekly => ("Switch to nightly", Channel::Nightly),
        Kind::Nightly => ("Switch to weekly", Channel::Stable),
    };
    let what = match source {
        update::Source::System(p, _) => format!(
            "This updates this system and reims-ctl with it, as {} does, then restarts reims-ctl. It \
             asks before it changes anything",
            p.update
        ),
        _ => "This downloads the newest release, puts it in place of this one, and restarts reims-ctl"
            .into(),
    };
    Overlay::Confirm {
        title: "Update reims-ctl?".into(),
        body: format!(
            "{what}.{}{stops}\n\nThis is reims-ctl {}, which follows the {} releases. A switch \
             changes which it follows from now on: a nightly one is made each day reims-vgpu changes, \
             and a weekly one each Monday. Neither puts back an older build than this one.{note}",
            (loses.as_ref()).map_or(String::new(), |l| format!("\n{l}")),
            crate::release::VERSION,
            kind.noun(),
        ),
        options: vec![
            ("Cancel", Action::None),
            ("Update", Action::Update(None)),
            (switch, Action::Update(Some(other))),
        ],
        choice: usize::from(loses.is_none()),
    }
}

/// What there is to do about a VM whose directory is not there.
const MISSING: &str =
    "Attach the drive it is on, or put the folder back. Or take the VM off the list.";

/// The label of [`VmCommand::Stop`], beside [`VmCommand::Start`]'s "Start VM".
const STOP: &str = "Stop VM";

/// What the question whether to power off a VM says where its macOS is not up yet.
const NOT_UP: &str = "macOS isn't up yet, so it can't shut down. What the guest has not written to its \
                      disk is lost.";

/// A VM's menu: what can be done with it as it is now, each with its label. A VM whose
/// settings do not load can only be deleted. With `all`, every command, whatever the VM's
/// state: one that cannot be done now says why on the status line.
fn vm_menu(row: &VmRow, all: bool, host: Host) -> Vec<(VmCommand, &'static str)> {
    let vm = row.vm.as_ref().ok();
    let delete = match row.missing() {
        true => "Take off the list…",
        false => "Delete…",
    };
    if vm.is_none() && !all {
        return vec![(VmCommand::Delete, delete)];
    }
    let running = row.pid.is_some();
    let x86_64 = vm.is_some_and(|vm| vm.config.q35.is_some());
    VmCommand::ALL
        .into_iter()
        .filter_map(|(c, _)| {
            let (label, now) = match c {
                VmCommand::Start => ("Start VM", !running),
                VmCommand::View => ("View screen in terminal", running),
                VmCommand::Stop => (STOP, running),
                VmCommand::Suspend => (
                    "Suspend to disk",
                    running
                        && vm.is_some_and(|vm| crate::suspend::offered(vm.config.profile, host)),
                ),
                VmCommand::Resume => (
                    "Resume",
                    running && row.paused.as_ref().is_some_and(|why| why.resumes()),
                ),
                VmCommand::PowerOff => ("Power off…", running),
                VmCommand::Edit => ("Edit settings…", true),
                VmCommand::Usb => (
                    "USB devices…",
                    vm.is_some_and(|vm| usb_available(host, vm).is_ok()),
                ),
                VmCommand::Disks => (
                    "Host disks…",
                    vm.is_some_and(|vm| disks_available(host, vm).is_ok()),
                ),
                VmCommand::Snapshots => ("Snapshots…", true),
                VmCommand::ShowCommand => ("Show QEMU command", true),
                VmCommand::ToggleLogs => match vm.map(|vm| vm.config.logs.enabled) {
                    Some(true) => ("Turn logs off", true),
                    Some(false) => ("Turn logs on", true),
                    None => ("Turn logs on or off", true),
                },
                VmCommand::ViewLogs => ("View logs", true),
                VmCommand::Report => ("Write a bug report", true),
                VmCommand::UpdateOpencore => ("Make a new OpenCore image…", !running && x86_64),
                VmCommand::Delete => (delete, !running),
            };
            (all || now).then_some((c, label))
        })
        .collect()
}

/// Whether the VM can be given the host's USB devices: any VM on a Linux host, and an x86-64
/// VM on a Windows one ([`crate::usb::available`]). Else why not, to say.
fn usb_available(host: Host, vm: &Vm) -> Result<(), String> {
    crate::usb::available(host)?;
    if vm.config.profile == Profile::VmappleArm64 && host.os != Os::Linux {
        return Err(format!("{}: {}", vm.name(), crate::usb::ONLY));
    }
    Ok(())
}

/// Whether the VM can be given the host's disks: an x86-64 VM on a Linux host. Else why not,
/// to say.
fn disks_available(host: Host, vm: &Vm) -> Result<(), String> {
    if host.os != Os::Linux
        || host.default_profile() != Some(Profile::Q35X86_64)
        || vm.config.q35.is_none()
    {
        return Err(disks::ONLY.into());
    }
    Ok(())
}

fn gpu_id(g: &crate::vm::Gpu) -> String {
    let id = match (&g.driver_file, g.device_id) {
        (None, _) => return "auto".into(),
        (Some(f), Some(id)) => format!("{}#{id}", f.display()),
        (Some(f), None) => f.display().to_string(),
    };
    // Two GPUs of one manifest and the same IDs differ by their addresses alone.
    match &g.pci {
        Some(pci) => format!("{id}@{pci}"),
        None => id,
    }
}

fn gpu_options(list: &[GpuInfo]) -> Vec<(String, String)> {
    let mut v = vec![("auto".to_string(), "Automatic (discrete first)".to_string())];
    for g in list {
        v.push((gpu_id(&g.to_config()), g.label()));
    }
    v
}

fn gpu_from_choice(id: &str, list: &[GpuInfo]) -> crate::vm::Gpu {
    if id == "auto" {
        return crate::vm::Gpu::default();
    }
    if let Some(g) = list.iter().find(|g| gpu_id(&g.to_config()) == id) {
        return g.to_config();
    }
    let (id, pci) = match id.rsplit_once('@') {
        Some((i, p)) => (i, Some(p.to_string())),
        None => (id, None),
    };
    let (file, dev) = match id.split_once('#') {
        Some((f, d)) => (f, d.parse().ok()),
        None => (id, None),
    };
    crate::vm::Gpu {
        driver_file: Some(file.into()),
        device_id: dev,
        select: None,
        pci,
        name: None,
    }
}

const RESOLUTION_HELP: &str = "The size each window opens at, WIDTHxHEIGHT in the desktop's \
     points, shrunk to fit the screen, or the shape it keeps, WIDTH:HEIGHT: one for every \
     display, or one for each display, comma-separated (2560x1440,16:9). The guest takes the \
     window's size in pixels, and follows it as you resize it. It starts a HiDPI desktop by \
     itself on a display whose window is at least 3840 pixels wide. A shape (16:9, 16:10, 4:3, \
     21:9) keeps every size you drag the window to a whole number of the shape's steps (16:9 \
     steps by 32x18 pixels), so the image fills the window, opening at the largest size of whole \
     steps at most 1080 pixels high (16:9 at 1920x1080); a shape whose step is more than 256 \
     pixels either way is refused. On a headless start (reims-ctl start NAME --headless) it is \
     each display's mode.";

const RESOLUTION_TIP: &str = "The size the VM's window opens at, such as 1920x1080. A shape, such as \
     16:9, is one the window keeps as you resize it. For each display its own, put a comma between: \
     2560x1440,16:9.";

/// The webcam a VM has, of the host's `devices`: off, the first one free, or one of them, and the
/// one it is pinned to where that is not plugged in.
fn webcam_field(
    current: &Webcam,
    given: &[crate::vm::UsbDevice],
    devices: &[usb::HostDevice],
) -> Field {
    let mut options = opts(&[("off", "Off"), ("default", "The first one free")]);
    let mut refused = Vec::new();
    for d in crate::webcam::cameras(devices) {
        let u = usb::choice_of(&d, devices);
        let label = match &u.port {
            Some(p) => format!("{} (port {p})", d.name),
            None => d.name.clone(),
        };
        let id = Webcam::Device(u).to_string();
        // QEMU would be told to take it twice.
        if given.iter().any(|g| d.is(g)) {
            let why = "It is among the VM's USB devices already. Take it back there first.";
            refused.push((id.clone(), why.to_string()));
        }
        options.push((id, label));
    }
    let selected = current.to_string();
    if !options.iter().any(|o| o.0 == selected) {
        options.push((selected.clone(), format!("{selected}, not plugged in")));
    }
    Field::choice(
        "webcam",
        "Webcam",
        options,
        &selected,
        "A USB webcam of this host's. The VM has it alone while it runs, and hears the microphone \
         built into it, even with Microphone off. It changes at once in a running VM.",
    )
    .tip(
        "The VM has it alone while it runs, and hears its microphone, even with Microphone off. It \
         changes at once in a running VM.",
    )
    .refused(refused)
}

/// A microphone or speaker field: Off, System default, then each host device of `devices` by the
/// name a person knows it by ([`crate::os::PinnableDevice::label`]), the technical name stored as
/// the value. A pinned device not in the list is kept and marked, so the person sees what is set:
/// "(not connected)" where the host was listed and has no such device (`can_list`), or "(not
/// checked here)" where the host's devices could not be listed (no pactl), which is not the same as
/// absent. On a host that can't pin, only Off and System default are offered, and a device the
/// saved config still names is shown marked.
fn audio_stream_field(
    key: &'static str,
    label: &str,
    current: &crate::vm::AudioStream,
    devices: &[crate::os::PinnableDevice],
    can_pin: bool,
    can_list: bool,
    help: &str,
) -> Field {
    use crate::vm::AudioStream;
    let mut options = opts(&[("off", "Off"), ("default", "System default")]);
    if can_pin {
        for d in devices {
            // Two devices of one model share a description; where it isn't unique, add the
            // technical name so the person can tell them apart and never pick the wrong one (the
            // set command likewise refuses an ambiguous description and asks for the name).
            let ambiguous = !d.description.is_empty()
                && devices
                    .iter()
                    .filter(|o| o.description == d.description)
                    .count()
                    > 1;
            let shown = if ambiguous {
                format!("{} ({})", d.description, d.name)
            } else {
                d.label().to_string()
            };
            options.push((d.name.clone(), shown));
        }
        if let AudioStream::Device(name) = current
            && !options.iter().any(|o| o.0 == *name)
        {
            let mark = if can_list {
                format!("{name} (not connected)")
            } else {
                format!("{name} (not checked here; install pactl to list the host's devices)")
            };
            options.push((name.clone(), mark));
        }
    } else if let AudioStream::Device(name) = current {
        options.push((
            name.clone(),
            format!("{name} (this host can't pin a device)"),
        ));
    }
    Field::choice(key, label, options, &current.to_string(), help).show_if("audio", &["on"])
}

/// Bridge, whether the VM is on the host's own network ([`crate::bridge`]): on a host whose VMs can
/// be, and where a VM of such a host's came from there, to turn it off.
fn bridged_field(on: bool, os: Os) -> Option<Field> {
    let help = "Gives the VM its own address on your network.";
    (on || os == Os::Linux).then(|| {
        (Field::toggle("bridged", "Bridge", on, help).tip(help)).show_if("network", &["yes"])
    })
}

/// Whether the VM has the host's Wi-Fi and Bluetooth ([`crate::wireless`]).
fn wireless_field(on: bool, os: Os) -> Field {
    let help = match os {
        Os::Windows => {
            "This host's Wi-Fi, which the host goes on using, in macOS 15 and 26. Windows may ask \
             whether QEMU, which runs the VM, may use your location: without a yes, macOS finds no \
             networks. Bluetooth stays the host's own."
        }
        _ => {
            "This host's Wi-Fi and Bluetooth, which the host goes on using: Wi-Fi in macOS 11 to \
             15 and 26, or in an arm64 VM's 14.6.1, 15.6.1 and 26.6.2, where NetworkManager runs \
             it, and in x86-64 VMs Bluetooth through a sharing service, which reims-ctl offers to \
             install where it is missing, and with it AirDrop in macOS 11.7.11, 12.7.6, 13.7.8, \
             14.8.9, 14.8.10, 15.8.2, 15.8.5, 26.6.2 and 26.7.2, where the Wi-Fi \
             card can do it."
        }
    };
    let tip = match os {
        Os::Windows => {
            "macOS 15 and 26 share this computer's Wi-Fi. Windows may ask whether QEMU may use your \
             location: without a yes, macOS finds no networks. Bluetooth stays this computer's own."
        }
        _ => {
            "macOS shares this computer's Wi-Fi, where NetworkManager runs it, and an Intel macOS \
             its Bluetooth too, through a service reims-ctl offers to install. AirDrop works in \
             some macOS releases, with some Wi-Fi cards."
        }
    };
    Field::toggle("wireless", "Wireless", on, help).tip(tip)
}

const REFRESH_RATE_TIP: &str = "auto is the rate of the screen the window is on. A number, such as 60 \
     or 59.94, is the one rate macOS is offered.";

const REFRESH_RATE_HELP: &str = "The one refresh rate, in Hz, such as 60 or 59.94, that each \
     display offers the guest every size at, titled or borderless; auto, the rate of the screen a \
     titled window opens on, and the rates of the screen a borderless window fills. A rate above \
     the screen's is lowered to the screen's, which the VM's logs/qemu.log says. On a headless \
     start (reims-ctl start NAME --headless) it is 60 Hz.";

/// The names that a snapshot can't have beside those of `items`, but for the one it has.
fn taken_by(
    items: &[(crate::snapshot::Snapshot, crate::snapshot::Held)],
    own: Option<&str>,
) -> Vec<form::Taken> {
    (items.iter().map(|(s, _)| &s.name))
        .filter(|n| Some(n.as_str()) != own)
        .map(|n| form::Taken {
            name: n.clone(),
            why: "Another snapshot has this name.".into(),
            folder: false,
        })
        .collect()
}

/// Why no VM of `profile` can be made on `host`, where no update of it mends that.
fn cannot_make(profile: Profile, host: Host) -> Option<String> {
    (profile == Profile::VmappleArm64)
        .then(|| crate::host::arm64_cpu_problem(host))
        .flatten()
}

/// The question before `row`'s drive, one of the running VM `vm`'s USB devices, is taken back: `ask` says why ([`usb::eject_first`]). Either answer shows the devices again.
fn ask_eject(vm: String, row: usb::Row, ask: String) -> Overlay {
    let row = Box::new(row);
    let keep = Action::Usb {
        vm: vm.clone(),
        row: row.clone(),
    };
    Overlay::Confirm {
        title: "Take back a drive".into(),
        body: ask,
        options: vec![("Take back", Action::ToggleUsb { vm, row }), ("Keep", keep)],
        choice: 1,
    }
}

/// Gives the host back the USB devices of a VM that ended, where its QEMU did not
/// ([`usb::let_go`]): on a thread of its own, as a driver can take its time over a device.
fn give_back_usb() {
    std::thread::spawn(|| usb::let_go(&[]));
}

/// A VM's refresh rate as its edit form shows it: its hertz, or auto where it has none.
fn refresh_rate_named(rate: Option<f64>) -> String {
    rate.map_or_else(|| "auto".into(), |hz| hz.to_string())
}

/// The choice of a VM's displays on reims-vgpu, at `current`.
fn displays_field(current: u32) -> Field {
    let options = (1..=crate::vm::DISPLAYS_MAX)
        .map(|n| (n.to_string(), n.to_string()))
        .collect();
    Field::choice(
        "displays",
        "Displays",
        options,
        &current.to_string(),
        "How many displays the guest has, each in a window of its own, where macOS shows its \
         desktop; closing any of the windows powers the VM off. VMware SVGA has one.",
    )
    .tip("Each is in a window of its own. Closing any of them powers the VM off.")
}

/// The graphics field's values that show a field of the library's.
const LIBRARY: &[&str] = &["reims-vgpu"];

/// The cores of a VM of `profile`, at `now`.
fn cores_field(profile: Profile, now: u32) -> Field {
    Field::text(
        "cores",
        "CPU cores",
        &now.to_string(),
        &create::cores_help(profile),
    )
    .tip("")
    .unit(&create::cores_unit(profile))
    .over(create::cores_over(profile))
    .most(profile.cpus_max())
}

/// The threads of each of an x86-64 VM's cores, at `now`; an arm64 VM's cores have one each.
fn threads_field(profile: Profile, now: u32) -> Option<Field> {
    (profile == Profile::Q35X86_64).then(|| {
        Field::choice(
            "threads_per_core",
            "Threads per core",
            opts(&[("1", "1"), ("2", "2")]),
            &now.to_string(),
            &create::threads_help(),
        )
    })
}

/// The layout that a create or edit form's CPUs are filled in with.
fn layout_from(f: &Form) -> Result<create::CpuLayout> {
    f.layout().context(match f.wrong("cores") {
        Some(why) => format!("CPU cores: {why}"),
        None => "CPU cores: a number".into(),
    })
}

/// A new VM's directory, CPUs and memory: the create forms' fields.
fn place_fields(profile: Profile) -> Vec<Field> {
    let cpus = create::default_layout(profile);
    let runs = crate::engine::known(profile, Host::current());
    let of_name = paths::tilde(&create::default_dir(create::NAME_PLACEHOLDER));
    let mut fields = vec![
        Field::path(
            "dir",
            "Storage directory",
            "",
            &format!(
                "Where its disks and settings go (Tab completes). Empty for the default, {of_name}."
            ),
        )
        .optional(&of_name)
        .tip(""),
        cores_field(profile, cpus.cores).required(),
    ];
    fields.extend(threads_field(profile, cpus.threads));
    fields.push(
        Field::text(
            "memory",
            "Memory",
            &format_mib(create::default_memory_mib(profile, runs.own())),
            &format!(
                "Such as 8 GB; this host has {}.",
                format_mib(create::host_memory_mib() / 1024 * 1024)
            ),
        )
        .tip("")
        .unit(&memory_unit())
        .ram_of(profile)
        .required(),
    );
    fields
}

/// The host's memory, as what a VM's is of.
fn memory_unit() -> String {
    format!(
        "up to {}",
        format_mib(create::host_memory_mib() / 1024 * 1024)
    )
}

/// The rule of a VM's name ([`crate::vm::NAME_IS`]), and what an empty one does.
const NAME_HELP: &str = "1 to 64 letters, digits, '-', '_' and '.', not starting with '-' or '.'. Empty \
                         names it after its macOS.";

/// What the forms and the window say of a VM's logs.
pub const LOGS_TIP: &str = "All that the graphics library and macOS's serial console say, for a \
                                   bug report. Off, QEMU's own log still has the library's warnings.";

/// What the forms say of the network, and of the port to it.
const NETWORK_TIP: &str = "Off, an offline installer installs its own release. With a network, it can \
                           download an update as well.";
const SSH_PORT_TIP: &str = "A port on 127.0.0.1 forwarded to the guest's SSH (Remote Login).";

const INSTALLER_TIP: &str = "A raw image, or a DMG, converted to a raw image in the VM's directory. Once \
                             macOS is installed, empty this to eject it.";

const DISK_SIZE_HELP: &str = "The most the new disk can grow to. It takes only what macOS writes, and \
                              reims-ctl resize can make an x86-64 VM's larger later.";

/// The graphics choice of a VM, at `current`.
fn graphics_field(current: Graphics) -> Field {
    let options = Graphics::ALL.map(|g| (g.id().to_string(), g.describe().to_string()));
    Field::choice(
        "graphics",
        "Graphics",
        options.to_vec(),
        current.id(),
        "reims-vgpu is its own GPU device, which macOS drives with the drivers reims-ctl puts in \
         the VM's OpenCore image (after a change to it, U makes the image again): one to four \
         displays, each in a window whose size the guest follows. VMware SVGA is QEMU's: one \
         display at the firmware's resolution, with no GPU acceleration (macOS has no driver \
         for it), in QEMU's own window.",
    )
    .tip(
        "reims-vgpu is its own GPU device: one to four displays, each in a window whose size macOS \
         follows. VMware SVGA is QEMU's: one display, with no GPU acceleration. After a change, make \
         the VM a new OpenCore image, under Advanced on its page.",
    )
}

/// The VM's installer as the edit form shows it: its full path, or empty.
fn installer_shown(vm: &Vm) -> String {
    vm.config
        .q35
        .as_ref()
        .and_then(|q| q.installer.as_ref())
        .map(|p| vm.path(p).to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The installer the edit form changes the VM's to, if it changes it; `Some(None)` ejects it.
fn installer_change(vm: &Vm, f: &Form) -> Result<Option<Option<PathBuf>>> {
    if !f.is_shown("installer") {
        return Ok(None);
    }
    let t = f.text("installer");
    if t == installer_shown(vm) {
        return Ok(None);
    }
    let path = (!t.is_empty()).then(|| paths::absolute(&t));
    if let Some(p) = &path {
        create::check_installer(p)?;
    }
    Ok(Some(path))
}

/// The boot selection the edit form changes the VM's OpenCore image to, if it changes it: the
/// image is made again, which the VM must be stopped for.
fn picker_change(vm: &Vm, f: &Form) -> Result<Option<bool>> {
    let on = f.toggle("boot_selection");
    if !f.is_shown("boot_selection") || opencore::shows_picker(vm) == Some(on) {
        return Ok(None);
    }
    if runtime::running(vm) {
        bail!(
            "{} is running: stop it to change its boot selection, which makes it a new OpenCore \
             image",
            vm.name()
        );
    }
    Ok(Some(on))
}

fn apply_edit(vm: &mut Vm, f: &Form, gpus: Option<&[GpuInfo]>) -> Result<()> {
    let c = &mut vm.config;
    create::lay_out(c, layout_from(f)?)?;
    c.memory_mib = parse_size_mib(&f.text("memory")).context("memory")?;
    if f.is_shown("graphics") {
        c.graphics = Some(Graphics::parse(&f.choice("graphics"))?);
    }
    // The form shows the controller the next start puts the disk on, and only a choice changed
    // from it is saved: a VM whose settings name none keeps naming none, and moves to NVMe at a
    // start as it would without the edit (Q35::moves_to_nvme), while SATA picked is saved.
    if f.is_shown("disk_controller")
        && let Some(q) = &mut c.q35
    {
        let picked = DiskController::parse(&f.choice("disk_controller"))?;
        if picked != q.controller_at_start() {
            q.disk_controller = Some(picked);
        }
    }
    // Hidden on VMware SVGA, which has one display, the displays, the resolution, the windows'
    // first size, borderless and the refresh rate stay as they were.
    if f.is_shown("displays") {
        c.display.count = f.choice("displays").parse().context("displays: a number")?;
    }
    if f.is_shown("resolution") {
        c.display.resolution = f.text("resolution");
        c.display.check()?;
    }
    if f.is_shown("clipboard") {
        c.clipboard = f.toggle("clipboard");
    }
    if f.is_shown("borderless") {
        c.display.borderless = f.toggle("borderless");
    }
    if f.is_shown("refresh_rate") {
        c.display.refresh_rate = crate::vm::parse_refresh_rate(&f.text("refresh_rate"))?;
    }
    if f.is_shown("gpu") {
        let id = f.choice("gpu");
        if id != gpu_id(&c.gpu) {
            c.gpu = gpu_from_choice(&id, gpus.unwrap_or(&[]));
        }
    }
    // Hidden where an arm64 VM has no sound (open_edit).
    if f.is_shown("audio") {
        c.audio.hear(match f.choice("audio").as_str() {
            "off" => None,
            "silent" => Some(false),
            _ => Some(true),
        });
    }
    // The choice's value is the stream's own text ("off", "default" or a device name), which
    // AudioStream::from_str reads back infallibly.
    if f.is_shown("audio_input") {
        c.audio.input = f.choice("audio_input").parse().unwrap();
    }
    if f.is_shown("audio_output") {
        c.audio.output = f.choice("audio_output").parse().unwrap();
    }
    // Hidden on a Mac.
    if f.is_shown("webcam") {
        let picked = f.choice("webcam");
        if picked != c.webcam.to_string() {
            c.webcam = Webcam::parse(&picked)?;
            let pinned: Vec<_> = c.webcam.pinned().into_iter().collect();
            usb::refuse_in_use_here(&pinned)?;
        }
    }
    c.logs.enabled = f.toggle("logs");
    if f.is_shown("log_level") && !f.text("log_level").is_empty() {
        c.logs.level = f.text("log_level");
    }
    c.network.enabled = f.toggle("network");
    if f.is_shown("bridged") {
        c.network.bridged = f.toggle("bridged");
    }
    if f.is_shown("ssh_port") {
        c.network.ssh_port = ssh_port_field(f)?;
    }
    if f.is_shown("forwards") {
        c.network.forwards =
            crate::vm::parse_forwards(&f.text("forwards")).context("other ports")?;
    }
    if f.is_shown("wireless") {
        c.wireless = f.toggle("wireless");
    }
    c.stop_timeout_secs = f
        .text("stop_timeout")
        .parse()
        .context("shutdown timeout: seconds")?;
    c.extra_args = crate::vm::split_args(&f.text("extra_args"), "extra QEMU args")?;
    // Only one changed is set: a VM with none saved keeps none, and one its extra arguments give
    // stays theirs.
    let had = c.vmapple.as_ref().and_then(|v| v.serial.clone());
    let serial = f.text("serial");
    if f.is_shown("serial") && serial != had.unwrap_or_default() {
        c.set_serial(&serial)?;
    }
    c.extra_env = crate::vm::parse_env(&f.text("extra_env"))?;
    c.check()
}

/// The forwards of a VM as its edit form lists them and reads them back: as `--forward` spells
/// each, a comma between two.
fn forwards_shown(forwards: &[crate::vm::Forward]) -> String {
    let shown: Vec<_> = forwards.iter().map(|f| f.hostfwd()).collect();
    shown.join(", ")
}

/// The SSH port field's forward: none where it is empty or 0, as `set --ssh-port 0` has it.
fn ssh_port_field(f: &Form) -> Result<Option<u16>> {
    let p = f.text("ssh_port");
    if p.is_empty() {
        return Ok(None);
    }
    let p = p.parse().context("SSH port: a number")?;
    Ok(crate::vm::ssh_port(p))
}

/// Waits on the first boot of `vm`, which the interface's start just started, on a thread of its
/// own, as the command line's start does ([`crate::first_boot::wait`]), telling the interface each
/// line. The VM is not busy meanwhile, so it can be stopped; where the interface quits first, the
/// VM's next start finishes it.
fn watch_first_boot(vm: Vm, host: Host, tx: Sender<Msg>) {
    std::thread::spawn(move || {
        let name = vm.name().to_string();
        let say = |level, line: String| {
            let _ = tx.send(Msg::FirstBoot(level, line));
        };
        let extras = runtime::StartExtras::default();
        let waited = crate::first_boot::wait(&vm, host, false, &extras, &mut |s| {
            say(Level::Info, format!("{name}: {s}"))
        });
        match waited {
            // The status line shows one line, so the finish's word on updates stands with the last.
            Ok(Some(started)) => say(
                Level::Ok,
                format!(
                    "{}; {}",
                    started_line(&name, started.pid, &started.window),
                    crate::first_boot::NO_UPDATES
                ),
            ),
            Ok(None) => {}
            Err(e) => say(Level::Error, format!("{name}: {e:#}")),
        }
    });
}

/// The line a start from this interface ends with: QEMU's pid, and that the VM's window is open
/// once it shows the VM's screen ([`runtime::Started::window`]); else that it runs without one, as
/// on a host where no window can open, with why where reims-vgpu said (as for a GPU that presents
/// to no window system of the desktop), or that its window has not shown yet, and the key that
/// shows its screen in this terminal.
fn started_line(name: &str, pid: i32, window: &StartWindow) -> String {
    let view = VmCommand::View.key();
    match window {
        StartWindow::Open => format!("{name}: running (pid {pid}); its window is open"),
        StartWindow::Headless => format!(
            "{name}: running headless (pid {pid}), with no window; {view} shows its screen in \
             this terminal"
        ),
        StartWindow::None(None) => format!(
            "{name}: running (pid {pid}) without a window; {view} shows its screen in this terminal"
        ),
        StartWindow::None(Some(why)) => format!(
            "{name}: running (pid {pid}) without a window ({why}); {view} shows its screen in this \
             terminal"
        ),
        StartWindow::NotShown => format!(
            "{name}: running (pid {pid}); its window has not shown yet; {view} shows its screen in \
             this terminal"
        ),
    }
}

/// Runs less on `files`, each at its end, in the terminal ([`crate::os::run_in_terminal`]).
fn run_less(files: &[PathBuf]) -> std::io::Result<std::process::ExitStatus> {
    let mut cmd = std::process::Command::new("less");
    cmd.arg("++G").args(files);
    crate::os::run_in_terminal(cmd)
}

/// Has the terminal report the mouse's buttons and wheel, or stop: X11's reports (mode 1000)
/// in SGR's form (1006), which holds any column. Not the mouse moving, which nothing here
/// reads.
#[cfg(unix)]
fn report_mouse(on: bool) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout();
    out.write_all(if on {
        b"\x1b[?1000h\x1b[?1006h"
    } else {
        b"\x1b[?1006l\x1b[?1000l"
    })?;
    out.flush()
}

/// Has the console report the mouse, or stop: on Windows crossterm reads the mouse from the
/// console's mouse records, which come only while its mouse input is on (crossterm's mouse
/// capture), the mouse moving among them. A stop where it was never on fails, which is no
/// matter.
#[cfg(windows)]
fn report_mouse(on: bool) -> std::io::Result<()> {
    use ratatui::crossterm::event::{DisableMouseCapture, EnableMouseCapture};
    if on {
        execute!(std::io::stdout(), EnableMouseCapture)
    } else {
        let _ = execute!(std::io::stdout(), DisableMouseCapture);
        Ok(())
    }
}

/// Has a terminal that speaks kitty's keyboard protocol report keys its way, or stop: pushes
/// its flag 1 (disambiguate escape codes), which only tells keys apart, as Ctrl-Enter from
/// Enter; or pops it. Plain keys still come as they did, and text as text.
fn report_keys(on: bool) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout();
    out.write_all(if on { b"\x1b[>1u" } else { b"\x1b[<1u" })?;
    out.flush()
}

/// The programs that put their standard input on the clipboard, each with its arguments, in the
/// order they are tried: on Windows its own, clip.exe.
const CLIPBOARD_TOOLS: &[(&str, &[&str])] = if cfg!(windows) {
    &[("clip", &[])]
} else {
    &[
        ("pbcopy", &[]),
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["-b", "-i"]),
    ]
};

/// `s` as a clipboard program reads it: UTF-8, but for Windows' clip.exe, which takes bytes that
/// are not UTF-16 for the console's code page.
fn clipboard_input(windows: bool, s: &str) -> Vec<u8> {
    if windows {
        s.encode_utf16().flat_map(u16::to_le_bytes).collect()
    } else {
        s.as_bytes().to_vec()
    }
}

/// How long a clipboard program may take, while the interface stands still: each ends at once, as
/// the ones that go on holding the text do so in a process of their own.
const CLIPBOARD_WAIT: Duration = Duration::from_secs(3);

/// Gives `s` to the clipboard by the first of [`CLIPBOARD_TOOLS`] that takes it: its name.
fn copy_to_clipboard(s: &str) -> Option<&'static str> {
    copy_by(CLIPBOARD_TOOLS, s, CLIPBOARD_WAIT)
}

/// [`copy_to_clipboard`], by `tools`, each within `limit`. One waits for a desktop that stands
/// still, or for a display that is gone.
fn copy_by<'a>(tools: &[(&'a str, &[&str])], s: &str, limit: Duration) -> Option<&'a str> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    for (tool, args) in tools {
        let Ok(mut child) = Command::new(tool)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let input = clipboard_input(cfg!(windows), s);
            // One that reads nothing would hold a write of more than its pipe takes.
            std::thread::spawn(move || stdin.write_all(&input));
        }
        if crate::ask::end_within(&mut child, limit).is_some_and(|st| st.success()) {
            return Some(tool);
        }
    }
    None
}

const HELP: &str = "\
reims-ctl runs x86-64 macOS VMs on QEMU with reims-vgpu: each of a VM's displays opens in a window
of its own. A VM runs reims-vgpu's own GPU device unless its settings choose another (e, graphics).

  ↑ ↓ / j k   choose a VM, or click it
  Enter       open its menu: what can be done with it now, each with its key. A right
              click on a VM opens its menu too. Hold Ctrl as you press Enter or right click
              for a menu of everything, whether it can be done now or not (Ctrl-Enter needs
              a terminal that tells it from Enter, such as kitty, foot or Ghostty on a Mac)
  n           create a VM. Choose a macOS version: reims-ctl downloads its
              installer from Apple and makes the VM's OpenCore image and disk, and the VM
              boots into the installer; its details then say how to install macOS. The form
              stays open until the VM is made, and shows what failed, to fix and create again;
              Esc closes it meanwhile, and it opens again if the create fails. On an arm64
              Mac or arm64 Linux, it makes an arm64 VM: from the current macOS or an earlier
              one, which reims-ctl downloads from Apple (15 to 26 GB) and keeps for the next,
              or an IPSW you have, restored onto its new disk, or as a copy of a VM you have in
              UTM or a similar app. On x86-64 Linux and Windows,
              which run both, it asks which first, and says where an arm64 VM is emulated, which
              is several times slower
  s           start it. An x86-64 VM's About This Mac names this host's processor family,
              Core i3 to i9 or Xeon (a Core Ultra 7 or a Ryzen 7 as Core i7), its cores
              the VM's rounded up to a power of two (reims-ctl start --help says more).
              reims-ctl start NAME --headless starts it with no window, for a VM used
              through v alone (reims-ctl help start)
  x           stop it: the guest is asked to shut down, and powered off if it has not
              when its shutdown timeout ends (edit e to change it). Before macOS is up there
              is nothing to ask: a VM that has not begun to run stops at once, and one that
              has is powered off once you say so
  z           suspend it (on an x86-64 Linux host): save it to disk as it is, its open
              apps with it, and end it; s brings it back where it was. Start it again before
              you update this computer's graphics driver
  R           resume it, where its state says it is paused, and why: where this host's disk
              is full, free space on it first; its guest carries on from where it stopped
  K           kill it: power it off at once
  e           edit its settings: CPUs, memory, displays, resolution, borderless, refresh
              rate, GPU, audio, network, logs, extra QEMU arguments (they apply at its next
              start), its disk controller (SATA, NVMe or virtio), its installer image, its
              boot selection (OpenCore's picker, which makes it a new OpenCore image) and
              graphics: reims-vgpu, its own GPU device, on one to four displays, each in a
              window whose size the guest follows, with the macOS drivers reims-ctl puts in
              its OpenCore image (made again on a change); or QEMU's VMware SVGA, one display
              with no GPU acceleration, in QEMU's own window. Displays, resolution,
              borderless, refresh rate and GPU are reims-vgpu's
  p           give it this host's USB devices: Space gives the selected one to
              the guest or takes it back, at once while the VM runs; a device you gave it
              joins the guest when it is plugged in. More in reims-ctl usb --help
  P           give it whole disks of this host's: Space gives the selected one to the
              guest or takes it back, from the VM's next start; a disk this host uses can't
              be given. More in reims-ctl disks --help
  S           its snapshots: keep its disks, firmware variables and settings under a
              name, and go back to them later. t takes one, Enter restores the selected
              one, n renames it and d deletes it. Take and restore them with the VM shut
              down; restoring loses whatever changed since, so take a snapshot first if
              you want to keep it. A restore cut off part way (a power cut, say) holds
              the VM until Enter on that snapshot finishes it. More in reims-ctl
              snapshot --help
  c           show a script that starts it as start does, with the QEMU command it
              runs, to write into the VM's folder (w) or copy (y)
  v           show a running VM's screen here, in the terminal, and use its keyboard and
              mouse from here: for a host with no screen or a VM started headless, over SSH
              too. Ctrl-] comes back
  l           turn its logs on or off
  L           view its QEMU log in less: :n shows the serial console, / searches,
              F follows the log as it grows, q comes back
  b           write a bug report: its logs, settings, command, this host's details and
              all vulkaninfo says of its Vulkan drivers, zipped into your Downloads folder.
              A running VM is watched for 10 s first, for what holds a slow app back:
              keep the app going meanwhile (reims-ctl help report says how to read it)
  d           delete it
  U           make it a new OpenCore image with the installed reims-util, presenting the
              same Mac, for its graphics: on reims-vgpu with the macOS drivers of its GPU
              device that this reims-ctl carries, which an image of your own lacks (a start
              makes one an older reims-ctl made again by itself). Where its macOS ran drivers
              of another build, or an older build's Metal bundle, and so drew without Metal,
              its details say so with what to do
  D           downloads: the macOS installers and IPSWs kept for new VMs, and the space
              each takes; d deletes the selected one (a later VM of its macOS downloads it
              again). Also reims-ctl downloads
  u           update reims-ctl and QEMU: to the newest release, or from your reims-vgpu
              checkout where you built it from one. If you update it from another terminal
              while this one is open, s, n, c and U offer to restart it first: until it
              restarts, it would give VMs macOS drivers that don't match the new QEMU
  B           update the services that share this host's Bluetooth and Wi-Fi card with VMs,
              where the ones you installed are older than this reims-ctl. reims-ctl update
              does it too
  r           reload the list
  ?           this help
  q           quit; running VMs keep running

The main screen takes the mouse: to select text on it, hold Shift as you drag (Option in
iTerm2; in Terminal, ⌘R turns its mouse reporting off and on).

The same from a shell: reims-ctl help.";

fn help() -> Overlay {
    Overlay::Text {
        title: "help  (Esc close)".into(),
        lines: HELP.lines().map(String::from).collect(),
        scroll: 0,
        kind: TextKind::Help,
    }
}

/// The columns and rows of a text view's text: the whole screen below its title row, with no
/// border or margin beside the text, so the terminal's selection copies the text alone.
fn text_inner(area: Rect) -> (usize, usize) {
    (
        area.width.max(1) as usize,
        area.height.saturating_sub(1) as usize,
    )
}

/// `lines` cut into rows of at most `width` characters, so a long line (a command's drive
/// paths, a log's message) shows whole rather than past the screen's edge.
fn wrap_rows(lines: &[String], width: usize) -> Vec<&str> {
    let mut rows = Vec::new();
    for l in lines {
        let mut rest = l.as_str();
        loop {
            match rest.char_indices().nth(width) {
                Some((i, _)) => {
                    rows.push(&rest[..i]);
                    rest = &rest[i..];
                }
                None => {
                    rows.push(rest);
                    break;
                }
            }
        }
    }
    rows
}

fn draw_text(f: &mut Frame, area: Rect, title: &str, lines: &[String], scroll: usize) {
    f.render_widget(Clear, area);
    let [top, body] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(area);
    f.render_widget(
        Paragraph::new(format!(" {title}")).style(Style::new().fg(Color::Black).bg(Color::Cyan)),
        top,
    );
    let (width, height) = text_inner(area);
    let rows = wrap_rows(lines, width);
    let start = scroll.min(rows.len().saturating_sub(height));
    let shown: Vec<Line> = rows
        .into_iter()
        .skip(start)
        .take(height)
        .map(Line::from)
        .collect();
    f.render_widget(Paragraph::new(shown), body);
}

/// Draws a question, its answers in a row below it, or one a row where the terminal is too narrow
/// for that, the chosen one marked `›`: its colours alone would not tell it where the terminal
/// shows none (`NO_COLOR`).
fn draw_confirm(
    f: &mut Frame,
    area: Rect,
    title: &str,
    body: &str,
    options: &[(&str, Action)],
    choice: usize,
) {
    let width = area.width.saturating_sub(4).min(76);
    let body_lines = body
        .lines()
        .map(|l| {
            (cells::width(l) as u16)
                .div_ceil(width.saturating_sub(4).max(10))
                .max(1)
        })
        .sum::<u16>();
    let answer = |(i, (label, _)): (usize, &(&str, Action))| {
        if i == choice {
            let chosen = Style::new().fg(Color::Black).bg(Color::Yellow).bold();
            Span::styled(format!("› {label} "), chosen)
        } else {
            Span::raw(format!("  {label} "))
        }
    };
    let answers: Vec<Span> = options.iter().enumerate().map(answer).collect();
    let row = Line::from_iter(answers.iter().cloned().flat_map(|a| [a, Span::raw(" ")]));
    // Its last space may go.
    let answers: Vec<Line> = if row.width() <= usize::from(width.saturating_sub(2)) + 1 {
        vec![row]
    } else {
        answers.into_iter().map(Line::from).collect()
    };
    let answer_rows = answers.len() as u16;
    let popup = area.centered(
        Constraint::Length(width),
        Constraint::Length((body_lines + 4 + answer_rows).min(area.height)),
    );
    f.render_widget(Clear, popup);
    let block = Block::bordered()
        .title(Line::from(format!(" {title} ")).bold())
        .border_style(Style::new().fg(Color::Yellow));
    let inner = block.inner(popup);
    f.render_widget(block, popup);
    let [b, o] =
        Layout::vertical([Constraint::Min(1), Constraint::Length(answer_rows)]).areas(inner);
    f.render_widget(Paragraph::new(body).wrap(Wrap { trim: false }), b);
    f.render_widget(Paragraph::new(answers), o);
}

/// Where the key `k` takes the choice in a list of `len` rows: a row down or up, or to an end of it;
/// any other key leaves it, within the list.
fn moved(k: KeyCode, choice: usize, len: usize) -> usize {
    let last = len.saturating_sub(1);
    let choice = choice.min(last);
    match k {
        KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab => (choice + 1).min(last),
        KeyCode::Up | KeyCode::Char('k') | KeyCode::BackTab => choice.saturating_sub(1),
        KeyCode::Home => 0,
        KeyCode::End => last,
        _ => choice,
    }
}

/// Where in `rows` the row `at` is, of an earlier read of them, by what tells that two rows are the
/// same thing's; None where it is gone.
fn row_of<R>(rows: &[R], at: &Option<R>, same: fn(&R, &R) -> bool) -> Option<usize> {
    let at = at.as_ref()?;
    rows.iter().position(|r| same(r, at))
}

/// [`moved`], in a list whose choice may have left it: a key that moves takes one of its ends then,
/// and any other chooses nothing.
fn moved_from(k: KeyCode, choice: Option<usize>, len: usize) -> Option<usize> {
    match (choice, k) {
        _ if len == 0 => None,
        (Some(i), _) => Some(moved(k, i, len)),
        (None, KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab | KeyCode::Home) => Some(0),
        (None, KeyCode::Up | KeyCode::Char('k') | KeyCode::BackTab | KeyCode::End) => Some(len - 1),
        (None, _) => None,
    }
}

/// A list's row: highlighted where it is the choice, else dim where it stands for something not
/// here.
fn row_line(text: String, chosen: bool, dim: bool) -> Line<'static> {
    let line = Line::from(text);
    match (chosen, dim) {
        (true, _) => line.style(Style::new().fg(Color::Black).bg(Color::Cyan)),
        (false, true) => line.dim(),
        (false, false) => line,
    }
}

/// Draws a list's popup titled `title`, `width` wide and as high as its `lines` need, counted as
/// wrapped to `inner_w`, or as the screen has: scrolled so that line `chosen` stays in sight.
fn list_popup(
    f: &mut Frame,
    area: Rect,
    width: u16,
    inner_w: usize,
    title: &str,
    lines: Vec<Line>,
    chosen: usize,
) {
    let rows_of = |l: &Line| (l.width().max(1)).div_ceil(inner_w.max(1)) as u16;
    let need: u16 = lines.iter().map(rows_of).sum::<u16>() + 2;
    let height = need.min(area.height);
    let popup = area.centered(Constraint::Length(width), Constraint::Length(height));
    f.render_widget(Clear, popup);
    let block = Block::bordered()
        .title(Line::from(format!(" {title} ")).bold())
        .border_style(Style::new().fg(Color::Cyan));
    let body = block.inner(popup);
    let above: u16 = lines[..chosen].iter().map(rows_of).sum();
    let scroll = (above + 1).saturating_sub(body.height);
    f.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false })
            .scroll((scroll, 0)),
        popup,
    );
}

/// The view of what a VM is given of this host's, its USB devices or its disks ([`draw_given`]).
struct GivenView {
    title: String,
    /// What the list is, and what giving the VM one of it does.
    intro: String,
    /// What is said where nothing is listed, or not all of it.
    none: Option<String>,
    rows: Vec<GivenRow>,
    /// What lets QEMU open what this user can't.
    hints: Vec<String>,
    /// What the keys do.
    keys: String,
}

/// A row of [`GivenView`]: a device's or a disk's name, its IDs or its file, what to say of it,
/// whether the VM has it, and whether this host does.
struct GivenRow {
    /// What the row is told from every other by, in another read of the list too.
    key: String,
    name: String,
    what: String,
    notes: Vec<String>,
    given: bool,
    here: bool,
    /// Why the VM can't be given it now.
    why: Option<Words>,
}

/// The USB devices' view of the VM `vm`, whose machine takes `max` of them.
fn usb_view(
    vm: &str,
    max: usize,
    running: bool,
    rows: &[usb::Row],
    devices: &[usb::HostDevice],
) -> GivenView {
    let when = if running {
        "at once, while it runs"
    } else {
        "from its next start"
    };
    let has = rows.iter().filter(|r| r.chosen.is_some()).count();
    // Why none is listed, where QEMU's libusb, which lists them on Windows, can't be loaded.
    let unlisted = devices.is_empty().then(usb::unlisted).flatten();
    let closed = usb::closed_note(rows.iter().filter_map(|r| r.device.as_ref()));
    GivenView {
        title: format!("{vm}: USB devices"),
        intro: format!(
            "This host's USB devices. One you give {vm} is the guest's, {when}, until the VM \
             stops or you take it back; one not plugged in joins the guest when it is."
        ),
        none: (rows.is_empty() || unlisted.is_some()).then(|| usb::none_listed(unlisted)),
        rows: (rows.iter())
            .map(|r| GivenRow {
                key: r.key(),
                name: r.name().into(),
                what: r.id(),
                notes: r.notes(devices),
                given: r.chosen.is_some(),
                here: r.device.is_some(),
                why: usb::not_given(r, has, max),
            })
            .collect(),
        hints: closed.into_iter().collect(),
        keys: format!(
            "Space give or take back · r rescan · Esc close · up to {max} devices for {vm}"
        ),
    }
}

/// The disks' view of the VM `vm`, `choice` the selected one of `rows`, where one is. `own` are the
/// devices that hold the VM's images, and `most` the disks it takes.
fn disks_view(
    vm: &str,
    running: bool,
    rows: &[disks::Row],
    own: &[disks::Dev],
    most: usize,
    choice: Option<usize>,
) -> GivenView {
    let when = if running {
        "from its next start (until it stops, it keeps the ones it started with)"
    } else {
        "from its next start"
    };
    let has = rows.iter().filter(|r| r.chosen.is_some()).count();
    // What lets QEMU open the selected disk, where this user can't and the host leaves it be.
    let closed = (choice.and_then(|i| rows.get(i)))
        .and_then(|r| r.disk.as_ref())
        .filter(|d| !d.usable() && disks::refusal(d, own).is_none())
        .map(|d| format!("A VM can't use what you can't open: {}", disks::fix(d)));
    GivenView {
        title: format!("{vm}: host disks"),
        intro: format!(
            "This host's disks. One you give {vm} is the guest's, whole, {when}. A disk this \
             host uses can't be given: a guest writing it would destroy it."
        ),
        none: (rows.is_empty()).then(|| "This host has no disks to list.".into()),
        rows: (rows.iter())
            .map(|r| GivenRow {
                key: r.key(),
                name: r.name(),
                what: r.path().display().to_string(),
                notes: r.notes(own),
                given: r.chosen.is_some(),
                here: r.disk.is_some(),
                why: disks::not_given(r, own, has, most),
            })
            .collect(),
        hints: (closed.iter().flat_map(|c| c.lines()))
            .map(String::from)
            .collect(),
        keys: format!("Space give or take back · r rescan · Esc close · up to {most} disks a VM"),
    }
}

/// Draws `v`: a box before each row, checked where the VM has it, and `choice`, where there is one,
/// highlighted.
fn draw_given(f: &mut Frame, area: Rect, v: GivenView, choice: Option<usize>) {
    let width = area.width.saturating_sub(4).min(100);
    let inner_w = width.saturating_sub(4) as usize;
    let mut lines = vec![Line::from(v.intro).dim(), Line::from("")];
    let first_row = lines.len();
    lines.extend(v.none.map(Line::from));
    let name_w = (v.rows.iter())
        .map(|r| cells::width(&r.name))
        .max()
        .unwrap_or(0)
        .min(inner_w.saturating_sub(24).clamp(12, 44));
    for (i, r) in v.rows.iter().enumerate() {
        let name = cells::pad(&cells::cut(&r.name, name_w), name_w);
        let text = format!(
            "{} [{}] {name}  {}{}",
            if Some(i) == choice { "›" } else { " " },
            if r.given { "x" } else { " " },
            r.what,
            if r.notes.is_empty() {
                String::new()
            } else {
                format!("  {}", r.notes.join(", "))
            }
        );
        lines.push(row_line(
            text,
            Some(i) == choice,
            !r.here || r.why.is_some(),
        ));
    }
    lines.push(Line::from(""));
    let yellow = Style::new().fg(Color::Yellow);
    let why = choice.and_then(|i| v.rows.get(i)?.why.as_ref());
    lines.extend(why.map(|w| Line::from(w.joined(" ")).style(yellow)));
    let hints = v.hints.iter().flat_map(|h| h.lines());
    lines.extend(hints.map(|h| Line::from(h.to_string()).style(yellow)));
    lines.push(Line::from(v.keys).dim());
    let chosen = first_row + choice.unwrap_or(0);
    list_popup(f, area, width, inner_w, &v.title, lines, chosen);
}

/// A profile's choice in the new VM's question (open_create).
fn profile_label(p: Profile) -> &'static str {
    match p {
        Profile::Q35X86_64 => "x86-64 macOS",
        Profile::VmappleArm64 => "arm64 macOS",
    }
}

/// What the question which VM to make says: what `host` runs and on what, as far as that is known
/// now, and how slow it is where TCG runs one.
fn kinds_here(host: Host) -> String {
    let mut body = String::from("This host runs:");
    let mut slow = false;
    for &p in Profile::supported_on(host) {
        let runs = crate::engine::known(p, host);
        body += &format!("\n- {}", runs.describe(p, host));
        slow |= runs.emulates(p, host);
    }
    if slow {
        body += "\n\nTCG, QEMU's emulation, runs an arm64 guest several times slower than an arm64 \
                 host does.";
        for why in
            (Profile::supported_on(host).iter()).filter_map(|p| crate::engine::why_slow(*p, host))
        {
            body += &format!(" {why}");
        }
    }
    body
}

/// The arm64 form's choices of macOS: the newest that's supported (`latest`), by its name once
/// Apple's catalog is read, first; then, newest first, the other releases to download
/// (reims-restore's releases.rs), each by its build, and the IPSWs downloaded, each by its path;
/// then an IPSW of the user's own (`path`), and another app's VM (`vm`). A release downloaded
/// already is offered once, as downloaded, and one a create refuses to download isn't offered.
fn ipsw_options(
    catalog: Option<&Result<Vec<reims_restore::catalog::Entry>, String>>,
) -> Vec<(String, String)> {
    let offers = ipsw_offers(catalog).into_iter();
    offers.map(|o| (o.id, o.label)).collect()
}

/// One of [`ipsw_options`].
struct IpswOffer {
    id: String,
    label: String,
    /// The macOS it is, where that is known.
    version: Option<String>,
}

fn ipsw_offers(
    catalog: Option<&Result<Vec<reims_restore::catalog::Entry>, String>>,
) -> Vec<IpswOffer> {
    let offer =
        |id: String, label: String, version: Option<String>| IpswOffer { id, label, version };
    use reims_restore::{catalog, releases};
    let have = crate::ipsw::on_disk();
    let listed = catalog
        .and_then(|c| c.as_ref().ok())
        .map_or(&[][..], Vec::as_slice);
    let mut offers = catalog::offered(listed, &releases::entries());
    offers.retain(|e| releases::check_display(&e.version).is_ok());
    let newest = (offers.iter())
        .find(|e| !listed.is_empty() && releases::works(&e.version))
        .map(|e| e.build.clone());
    let mut latest = Vec::new();
    if newest.is_none() {
        let label = "The newest supported macOS, to download";
        latest.push(offer("latest".into(), label.into(), None));
    }
    let mut rest = Vec::new();
    for e in offers {
        if have.iter().any(|o| o.build == e.build) {
            continue;
        }
        let size = e
            .size
            .map_or(String::new(), |s| format!(" ({:.1} GB)", s as f64 / 1e9));
        if newest.as_ref() == Some(&e.build) {
            let which = match listed[0].build == e.build {
                true => "the current one",
                false => "the newest supported",
            };
            let label = format!("macOS {}, {which}, to download{size}", e.release());
            latest.push(offer("latest".into(), label, Some(e.version)));
        } else {
            let label = format!("macOS {}, to download{size}", e.release());
            let of = offer(e.build.clone(), label, Some(e.version.clone()));
            rest.push((e.version, e.build, of));
        }
    }
    for o in have {
        let label = format!("macOS {} ({}), downloaded", o.version, o.build);
        let of = offer(o.path.display().to_string(), label, Some(o.version.clone()));
        rest.push((o.version, o.build, of));
    }
    rest.sort_by(|a, b| catalog::newer(&b.0, &b.1, &a.0, &a.1));
    let mut v = latest;
    v.extend(rest.into_iter().map(|r| r.2));
    v.push(offer("path".into(), "An IPSW of my own".into(), None));
    let other = "A VM I have in UTM or a similar app";
    v.push(offer("vm".into(), other.into(), None));
    v
}

/// Draws what's downloaded for new VMs: each of `items` with the space it takes and what it is,
/// `choice` highlighted, and the space they take in all.
fn draw_downloads(f: &mut Frame, area: Rect, items: &[crate::downloads::Item], choice: usize) {
    let width = area.width.saturating_sub(4).min(110);
    let inner_w = width.saturating_sub(2) as usize;
    let mut lines: Vec<Line> = vec![
        Line::from(
            "What reims-ctl keeps downloaded for new VMs: macOS installers, and IPSWs for arm64 \
             VMs. Each is used by the next VM of its macOS; a deleted one is downloaded again \
             when a VM needs it.",
        )
        .dim(),
        Line::from(""),
    ];
    let first_row = lines.len();
    if items.is_empty() {
        lines.push(Line::from("Nothing is downloaded."));
    }
    let name_w = items
        .iter()
        .map(|i| cells::width(&i.name()))
        .max()
        .unwrap_or(0)
        .min(inner_w.saturating_sub(14).max(12));
    for (n, i) in items.iter().enumerate() {
        let name = cells::pad(&cells::cut(&i.name(), name_w), name_w);
        let text = format!(
            "{} {name}  {:>8}  {}",
            if n == choice { "›" } else { " " },
            crate::downloads::size(i.bytes),
            i.what
        );
        // A row a line, cut where it is too long.
        lines.push(row_line(cells::cut(&text, inner_w), n == choice, false));
    }
    lines.push(Line::from(""));
    let total: u64 = items.iter().map(|i| i.bytes).sum();
    lines.push(
        Line::from(format!(
            "{} in all · d delete · r rescan · Esc close",
            crate::downloads::size(total)
        ))
        .dim(),
    );
    let chosen = first_row + choice.min(items.len().saturating_sub(1));
    list_popup(f, area, width, inner_w, "Downloads", lines, chosen);
}

/// Draws the snapshots of the VM `vm`, which `wait`, or don't: each one's name, when it was taken and
/// the space it takes, and what its snapshots leave out.
fn draw_snapshots(
    f: &mut Frame,
    area: Rect,
    vm: &str,
    wait: Option<&str>,
    items: &[(crate::snapshot::Snapshot, crate::snapshot::Held)],
    left_out: &[crate::snapshot::LeftOut],
    choice: usize,
) {
    let width = area.width.saturating_sub(4).min(110);
    let inner_w = width.saturating_sub(2) as usize;
    let intro = format!(
        "A snapshot keeps {vm}'s disks, firmware variables and settings as they are, to go back \
         to later. Take and restore them with the VM stopped."
    );
    let mut lines: Vec<Line> = vec![Line::from(intro).dim(), Line::from("")];
    if let Some(wait) = wait {
        lines.extend([Line::from(wait.to_string()).yellow(), Line::from("")]);
    }
    let first_row = lines.len();
    if items.is_empty() {
        lines.push(Line::from("No snapshots yet: t takes one."));
    }
    let name_w = (items.iter())
        .map(|(s, _)| cells::width(&s.name))
        .max()
        .unwrap_or(0)
        .min(inner_w.saturating_sub(40).max(12));
    for (n, (s, held)) in items.iter().enumerate() {
        let name = cells::pad(&cells::cut(&s.name, name_w), name_w);
        let text = format!(
            "{} {name}  {}  {}",
            if n == choice { "›" } else { " " },
            s.taken,
            held.describe()
        );
        // A row a line, cut where it is too long.
        lines.push(row_line(cells::cut(&text, inner_w), n == choice, false));
    }
    lines.push(Line::from(""));
    for o in left_out {
        lines.push(
            Line::from(format!(
                "Not in snapshots: {} ({})",
                paths::tilde(&o.path),
                o.why
            ))
            .dim(),
        );
    }
    lines.push(
        Line::from("t take · Enter restore · n rename · d delete · r reload · Esc close").dim(),
    );
    let chosen = first_row + choice.min(items.len().saturating_sub(1));
    list_popup(
        f,
        area,
        width,
        inner_w,
        &format!("{vm}'s snapshots"),
        lines,
        chosen,
    );
}

/// Draws a VM's menu below the cell `at`, or above it where the screen has no room below,
/// and as far left or up as the screen needs; returns where. Each item shows its key at its
/// right, and the chosen one is marked `›`, as an answer is ([`draw_confirm`]).
fn draw_menu(
    f: &mut Frame,
    area: Rect,
    vm: &str,
    items: &[(VmCommand, &str)],
    choice: VmCommand,
    at: Position,
) -> Rect {
    let label_w = items
        .iter()
        .map(|it| it.1.chars().count())
        .max()
        .unwrap_or(0);
    // The mark, a space, the label, two spaces, the key and a space; or the title, in its border.
    let inner_w = (label_w + 6).max(vm.chars().count() + 4);
    let width = (inner_w as u16 + 2).min(area.width);
    let height = (items.len() as u16 + 2).min(area.height);
    let y = if at.y + 1 + height <= area.bottom() {
        at.y + 1
    } else if at.y >= area.y + height {
        at.y - height
    } else {
        area.bottom() - height
    };
    let popup = Rect {
        x: at.x.min(area.right() - width),
        y: y.min(area.bottom() - height),
        width,
        height,
    };
    f.render_widget(Clear, popup);
    let block = Block::bordered()
        .title(Line::from(format!(" {vm} ")).bold())
        .border_style(Style::new().fg(Color::Cyan));
    let chosen = menu_index(items, choice);
    let key_w = inner_w - 3 - label_w;
    let lines: Vec<Line> = items
        .iter()
        .enumerate()
        .map(|(i, &(c, label))| {
            let mark = if i == chosen { "›" } else { " " };
            let label = format!("{mark} {label:<label_w$}");
            let key = format!("{:>key_w$} ", c.key());
            if i == chosen {
                Line::from(label + &key).style(Style::new().fg(Color::Black).bg(Color::Cyan))
            } else {
                Line::from(vec![
                    Span::raw(label),
                    Span::styled(key, Style::new().dim()),
                ])
            }
        })
        .collect();
    f.render_widget(Paragraph::new(lines).block(block), popup);
    popup
}

/// Where `choice` is in a menu's `items`: at its first item where it is no longer one, as when
/// the VM has started or stopped since.
fn menu_index(items: &[(VmCommand, &str)], choice: VmCommand) -> usize {
    items.iter().position(|it| it.0 == choice).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::Arch;

    fn press(app: &mut App, codes: impl IntoIterator<Item = KeyCode>) {
        for code in codes {
            app.key(KeyEvent::new(code, KeyModifiers::NONE));
        }
    }

    fn form(app: &App) -> &Form {
        match &app.overlay {
            Some(Overlay::Form(_, f)) => f,
            _ => panic!("no form is open"),
        }
    }

    /// Without a terminal (`ssh host reims-ctl`, cron, a launcher's icon) the interface ends with
    /// a sentence that says what it needs, not in a panic, and before it changes anything. The
    /// test runs itself again, its output a pipe's.
    #[test]
    fn the_interface_without_a_terminal_says_what_it_needs() {
        const CHILD: &str = "REIMS_CTL_TEST_NO_TERMINAL";
        if std::env::var_os(CHILD).is_some() {
            println!("ended: {:#}", run().unwrap_err());
            return;
        }
        let name = "tui::tests::the_interface_without_a_terminal_says_what_it_needs";
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(said.contains(&format!("ended: {NO_TERMINAL}\n")), "{said}");
        assert!(out.status.success(), "{said}");
    }

    /// The test `name` run again, with `var` set to `dir`, on a terminal of its own, 100 columns by
    /// 30 rows: its process, and what it shows there, where what is written is typed.
    #[cfg(unix)]
    fn on_a_terminal(
        name: &str,
        var: &str,
        dir: &std::path::Path,
    ) -> (std::process::Child, std::fs::File) {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::process::CommandExt;
        use std::ptr::null_mut;
        let (mut ours, mut theirs) = (-1, -1);
        // SAFETY: openpty fills the two descriptors, which these then own; the names, modes and
        // size are optional.
        let (ours, theirs) = unsafe {
            let made = libc::openpty(&mut ours, &mut theirs, null_mut(), null_mut(), null_mut());
            assert_eq!(made, 0, "{}", std::io::Error::last_os_error());
            // The child's copy of ours would keep the terminal open.
            libc::fcntl(ours, libc::F_SETFD, libc::FD_CLOEXEC);
            libc::fcntl(theirs, libc::F_SETFD, libc::FD_CLOEXEC);
            let size = libc::winsize {
                ws_row: 30,
                ws_col: 100,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            assert_eq!(libc::ioctl(theirs, libc::TIOCSWINSZ, &size), 0);
            (OwnedFd::from_raw_fd(ours), OwnedFd::from_raw_fd(theirs))
        };
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(var, dir)
            .env("TERM", "xterm-256color");
        let fd = theirs.as_raw_fd();
        // SAFETY: login_tty makes the terminal the new process's own and its stdin, stdout and
        // stderr, with system calls alone.
        unsafe {
            child.pre_exec(move || match libc::login_tty(fd) {
                0 => Ok(()),
                _ => Err(std::io::Error::last_os_error()),
            });
        }
        (child.spawn().unwrap(), std::fs::File::from(ours))
    }

    /// A terminal that closed is known by the signal, and by a draw's EIO where the signal is not
    /// there yet; another error is one.
    #[cfg(unix)]
    #[test]
    fn a_draw_can_tell_of_the_closed_terminal_before_the_signal() {
        let failed = |code| Err(std::io::Error::from_raw_os_error(code).into());
        assert!(terminal_closed(false, &failed(libc::EIO)));
        assert!(terminal_closed(
            false,
            &failed(libc::EIO).context("draw the interface")
        ));
        assert!(terminal_closed(true, &Ok(())));
        assert!(terminal_closed(true, &failed(libc::ENOSPC)));
        assert!(!terminal_closed(false, &Ok(())));
        assert!(!terminal_closed(false, &failed(libc::ENOSPC)));
    }

    /// The interface whose terminal closes ends as at a quit, its work undone first, and neither
    /// dies of the signal nor reads the dead terminal for ever. The test runs itself again on a
    /// terminal of its own, with a restore that waits to be stopped.
    #[cfg(unix)]
    #[test]
    fn a_closed_terminal_ends_the_interface_as_a_quit_does() {
        use std::io::Read;
        const CHILD: &str = "REIMS_CTL_TEST_CLOSED_TERMINAL";
        if let Some(dir) = std::env::var_os(CHILD) {
            let dir = PathBuf::from(dir);
            let restore = crate::restore::RUNNING.one();
            let undone = dir.join("undone");
            std::thread::spawn(move || {
                while !crate::restore::cancel_flag().load(std::sync::atomic::Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(20));
                }
                // The word of the terminal's close is printed first, and must not end the process.
                std::thread::sleep(Duration::from_millis(200));
                std::fs::write(undone, "").unwrap();
                drop(restore);
            });
            std::fs::write(dir.join("ended"), format!("{:?}", run())).unwrap();
            // Not by a return: the test harness would print to the closed terminal, and end with
            // 101 where that fails.
            std::process::exit(0);
        }
        let env = crate::testenv::Env::new("tui-closed");
        let name = "tui::tests::a_closed_terminal_ends_the_interface_as_a_quit_does";
        let (mut child, mut screen) = on_a_terminal(name, CHILD, &env.root);
        let mut said = Vec::new();
        let mut some = [0; 4096];
        // Drawn: "No VMs yet. Press n to create one."
        while !String::from_utf8_lossy(&said).contains("Press") {
            match screen.read(&mut some) {
                Ok(n) if n > 0 => said.extend_from_slice(&some[..n]),
                _ => break,
            }
        }
        drop(screen);
        let end = Instant::now() + Duration::from_secs(30);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() > end {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("it still runs");
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let said = String::from_utf8_lossy(&said);
        let ended = std::fs::read_to_string(env.root.join("ended"));
        assert_eq!(ended.ok().as_deref(), Some("Ok(())"), "{status}: {said}");
        assert!(env.root.join("undone").is_file(), "{said}");
        assert!(status.success(), "{status}: {said}");
    }

    /// D shows the downloads; d asks, and Delete deletes the selected one, and the view shows
    /// what is left.
    #[test]
    fn the_downloads_view_deletes_what_is_chosen() {
        let _env = crate::testenv::Env::new("tui-downloads");
        let dir = paths::installers_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let a = "UniversalMac_14.6.1_23G93_Restore.ipsw";
        let b = "UniversalMac_27.2.1_26B131_Restore.ipsw";
        std::fs::write(dir.join(a), b"a").unwrap();
        std::fs::write(dir.join(b), b"b").unwrap();
        let mut app = App::with(Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        });
        press(
            &mut app,
            [KeyCode::Char('D'), KeyCode::Down, KeyCode::Char('d')],
        );
        assert!(matches!(app.overlay, Some(Overlay::Confirm { .. })));
        // Keep, the default, goes back to the list
        press(&mut app, [KeyCode::Enter]);
        assert!(matches!(app.overlay, Some(Overlay::Downloads { .. })));
        press(
            &mut app,
            [
                KeyCode::Down,
                KeyCode::Char('d'),
                KeyCode::Left,
                KeyCode::Enter,
            ],
        );
        let Some(Overlay::Downloads { items, .. }) = &app.overlay else {
            panic!("the downloads view closed");
        };
        let left: Vec<_> = items.iter().map(|i| i.name()).collect();
        assert_eq!(left, [a]);
        assert!(!dir.join(b).exists());
        assert!(
            app.status
                .as_ref()
                .unwrap()
                .0
                .starts_with(&format!("deleted {b}"))
        );
    }

    /// S shows a VM's snapshots: t takes one by the name typed (asking first where the disk is
    /// copied in full), n renames the selected one, and d deletes it once asked.
    #[test]
    fn the_snapshots_view_takes_renames_and_deletes() {
        let env = crate::testenv::Env::new("tui-snapshots");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        vm.config.disk = "disk.img".into();
        vm.config.disk_format = crate::vm::ImageFormat::Raw;
        for f in ["disk.img", "OVMF_VARS.fd", "opencore.qcow2"] {
            std::fs::write(dir.join(f), f).unwrap();
        }
        vm.save().unwrap();
        Registry {
            vms: vec![crate::vm::Entry {
                name: "t".into(),
                dir,
            }],
        }
        .save()
        .unwrap();
        let mut app = App::with(LINUX);
        app.reload().unwrap();
        app.table.select(Some(0));
        let done = |app: &mut App| {
            loop {
                let m = app.rx.recv_timeout(Duration::from_secs(30)).unwrap();
                let last = matches!(m, Msg::Done(..));
                app.message(m);
                if last {
                    break;
                }
            }
        };
        let names = |app: &App| match &app.overlay {
            Some(Overlay::Snapshots { items, .. }) => items
                .iter()
                .map(|(s, _)| s.name.clone())
                .collect::<Vec<_>>(),
            _ => panic!("the snapshots view is not open"),
        };
        press(&mut app, [KeyCode::Char('S')]);
        assert!(names(&app).is_empty());
        press(&mut app, [KeyCode::Char('t')]);
        press(&mut app, "first".chars().map(KeyCode::Char));
        app.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        // Where the temporary directory makes no reflink (tmpfs), the copy is asked about.
        if let Some(Overlay::Confirm { title, .. }) = &app.overlay {
            assert_eq!(title, "Copy t's disk in full?");
            press(&mut app, [KeyCode::Right, KeyCode::Enter]);
        }
        done(&mut app);
        assert!(
            app.status
                .as_ref()
                .unwrap()
                .0
                .starts_with("t: took the snapshot \"first\""),
            "{:?}",
            app.status
        );
        press(&mut app, [KeyCode::Char('S')]);
        assert_eq!(names(&app), ["first"]);
        press(&mut app, [KeyCode::Char('n')]);
        press(&mut app, [KeyCode::Backspace; 5]);
        press(&mut app, "second".chars().map(KeyCode::Char));
        app.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        assert_eq!(names(&app), ["second"]);
        // Cancel, the default, goes back to the list; Delete deletes.
        press(&mut app, [KeyCode::Char('d'), KeyCode::Enter]);
        assert_eq!(names(&app), ["second"]);
        press(
            &mut app,
            [KeyCode::Char('d'), KeyCode::Right, KeyCode::Enter],
        );
        done(&mut app);
        press(&mut app, [KeyCode::Char('S')]);
        assert!(names(&app).is_empty());
        // A restore of t's cut off part way: the view says so, and the question before a delete
        // names it first.
        std::fs::write(
            env.root.join("vms/t/snapshots/.restoring"),
            "id = \"0123456789abcdef\"\nname = \"second\"\nstep = \"swap\"\n",
        )
        .unwrap();
        let cut = "a restore of \"second\" was cut off; run it again to finish it: reims-ctl \
                   snapshot restore t \"second\"";
        press(&mut app, [KeyCode::Esc, KeyCode::Char('S')]);
        assert_eq!(app.status.as_ref().unwrap().0, format!("t: {cut}"));
        press(&mut app, [KeyCode::Esc, KeyCode::Char('d')]);
        match &app.overlay {
            Some(Overlay::Confirm { title, body, .. }) => {
                assert_eq!(title, "Delete t?");
                assert!(
                    body.starts_with(&format!(
                        "{cut}. Deleting its files loses the VM as it was before it. Deleting \
                         its files removes "
                    )),
                    "{body}"
                );
            }
            _ => panic!("no question before the delete"),
        }
        // Suspended, what it was doing goes too.
        std::fs::remove_file(env.root.join("vms/t/snapshots/.restoring")).unwrap();
        crate::suspend::suspended_on(&env.root.join("vms/t"), &[]);
        press(&mut app, [KeyCode::Esc, KeyCode::Char('d')]);
        match &app.overlay {
            Some(Overlay::Confirm { body, .. }) => assert!(
                body.starts_with(
                    "It is suspended: deleting its files also loses what was unsaved in its open \
                     apps. Deleting its files removes "
                ),
                "{body}"
            ),
            _ => panic!("no question before the delete"),
        }
    }

    /// The arm64 form offers the newest supported macOS, by its name once Apple's catalog is
    /// read, the other releases to download, each IPSW downloaded, and an IPSW of the user's own;
    /// one downloaded already, or in both Apple's catalog and the table, is there once, and a
    /// current one that isn't supported yet isn't there.
    #[test]
    fn the_arm64_form_offers_apples_macos_releases_and_those_downloaded() {
        let _env = crate::testenv::Env::new("tui-ipsws");
        let dir = paths::installers_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let entry = |v: &str, b: &str| reims_restore::catalog::Entry {
            version: v.into(),
            build: b.into(),
            url: format!("https://updates.cdn-apple.com/x/UniversalMac_{v}_{b}_Restore.ipsw"),
            sha1: None,
            size: None,
        };
        let older = reims_restore::releases::entries();
        let to_download = |build: &str| {
            let e = older.iter().find(|e| e.build == build).unwrap();
            let gb = e.size.unwrap() as f64 / 1e9;
            format!("macOS {}, to download ({gb:.1} GB)", e.release())
        };
        let mut table: Vec<String> = older.iter().map(|e| to_download(&e.build)).collect();
        fn labels(
            read: Option<&Result<Vec<reims_restore::catalog::Entry>, String>>,
        ) -> Vec<String> {
            ipsw_options(read).into_iter().map(|o| o.1).collect()
        }
        let expect = |first: &[&str], rest: &[String]| {
            let mut v: Vec<String> = first.iter().map(|s| s.to_string()).collect();
            v.extend_from_slice(rest);
            v.push("An IPSW of my own".into());
            v.push("A VM I have in UTM or a similar app".into());
            v
        };
        assert_eq!(
            labels(None),
            expect(&["The newest supported macOS, to download"], &table)
        );
        // 14.6.1 here: offered as downloaded, in its place
        std::fs::write(dir.join("UniversalMac_14.6.1_23G93_Restore.ipsw"), b"a").unwrap();
        *table.last_mut().unwrap() = "macOS 14.6.1 (23G93), downloaded".into();
        let newest = |which: &str| {
            let gb = older[0].size.unwrap() as f64 / 1e9;
            let release = older[0].release();
            format!("macOS {release}, {which}, to download ({gb:.1} GB)")
        };
        let read = Ok(vec![entry("99.1", "80B5")]);
        assert_eq!(
            labels(Some(&read)),
            expect(&[&newest("the newest supported")], &table[1..])
        );
        // the table's newest is the current one: offered once, as latest
        let first = reims_restore::catalog::Entry {
            size: None,
            ..older[0].clone()
        };
        let read = Ok(vec![first]);
        assert_eq!(
            labels(Some(&read)),
            expect(&[&newest("the current one")], &table[1..])
        );
        assert_eq!(ipsw_options(Some(&read))[0].0, "latest");
        // the newest supported one here already: no latest, and it is the first choice
        let here = dir.join(older[0].file_name());
        std::fs::write(&here, b"a").unwrap();
        let downloaded = format!("macOS {}, downloaded", older[0].release());
        for read in [read, Ok(vec![entry("99.1", "80B5")])] {
            assert_eq!(labels(Some(&read)), expect(&[&downloaded], &table[1..]));
        }
        std::fs::remove_file(&here).unwrap();

        let mut app = App::with(Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        });
        app.open_create();
        assert_eq!(form(&app).choice("source"), "latest");
        app.message(Msg::Ipsws(Ok(vec![entry("99.1", "80B5")])));
        assert_eq!(form(&app).choice("source"), "latest");
        // an earlier release is asked for by its build, which no path is taken for
        let build = &ipsw_options(None)[1].0;
        assert_eq!(build, &older[0].build);
        assert!(!crate::ipsw::is_path(build));
    }

    /// On x86-64 Linux, which runs x86-64 VMs and arm64 ones, n asks which to make: x86-64 opens
    /// its form, and arm64 the form of an arm64 VM restored from an IPSW, as on an arm64 host,
    /// whose create makes an arm64 VM. An arm64 Mac, with one profile, opens its form at once.
    #[test]
    fn a_host_of_two_profiles_asks_which_vm_to_create() {
        let _env = crate::testenv::Env::new("tui-profiles");
        let x86 = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let mut app = App::with(x86);
        app.macos_versions = Some(Ok(Vec::new()));
        press(&mut app, [KeyCode::Char('n')]);
        let Some(Overlay::Confirm { body, options, .. }) = &app.overlay else {
            panic!("n asks nothing");
        };
        let labels: Vec<_> = options.iter().map(|o| o.0).collect();
        assert_eq!(labels, ["x86-64 macOS", "arm64 macOS", "Cancel"]);
        assert!(
            body.contains("\n- arm64 macOS guest (vmapple and Ambrosia)") && !body.contains("TCG"),
            "{body}"
        );
        press(&mut app, [KeyCode::Esc]);
        assert!(app.overlay.is_none());

        let created = |app: &App| match &app.overlay {
            Some(Overlay::Form(FormKind::Create(p), f)) => Some((*p, f.title.clone())),
            _ => None,
        };
        press(&mut app, [KeyCode::Char('n'), KeyCode::Enter]);
        let x86_form = (Profile::Q35X86_64, "New VM".to_string());
        assert_eq!(created(&app), Some(x86_form));
        press(&mut app, [KeyCode::Esc]);

        // The catalog read, as the form's first opening reads it.
        app.ipsw_catalog = Some(Ok(vec![reims_restore::catalog::Entry {
            version: "27.2.1".into(),
            build: "26B131".into(),
            url: "https://updates.cdn-apple.com/x.ipsw".into(),
            sha1: None,
            size: None,
        }]));
        press(
            &mut app,
            [KeyCode::Char('n'), KeyCode::Right, KeyCode::Enter],
        );
        let arm64_form = (Profile::VmappleArm64, "New arm64 VM".to_string());
        assert_eq!(created(&app), Some(arm64_form));
        assert!(!app.ipsws_asked);
        assert_eq!(form(&app).choice("source"), "latest");
        assert!(!form(&app).is_shown("ipsw"));
        press(&mut app, "arm".chars().map(KeyCode::Char));
        let spec = app.spec_from(Profile::VmappleArm64, form(&app)).unwrap();
        assert_eq!(spec.profile, Some(Profile::VmappleArm64));
        assert_eq!(spec.ipsw.as_deref(), Some("latest"));

        let mut mac = App::with(Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        });
        mac.ipsws_asked = true;
        press(&mut mac, [KeyCode::Char('n')]);
        assert_eq!(created(&mac).map(|c| c.0), Some(Profile::VmappleArm64));
    }

    /// An arm64 form that makes the VM of another app's asks for its folder, and for no disk size.
    #[test]
    fn the_arm64_form_takes_another_apps_vm() {
        let _env = crate::testenv::Env::new("tui-another-apps-vm");
        let mut app = App::with(Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        });
        app.ipsw_catalog = Some(Ok(Vec::new()));
        app.open_create();
        let mut f = form(&app).clone();
        assert!(f.is_shown("disk_size") && !f.is_shown("vm_folder"));
        f.choose("source", "vm");
        assert!(!f.is_shown("disk_size") && f.is_shown("vm_folder"));
        f.set_text("vm_folder", "/files/Mac.utm");
        let spec = app.spec_from(Profile::VmappleArm64, &f).unwrap();
        assert_eq!(spec.ipsw, None);
        let Some(DiskSource::Existing { path, mode }) = spec.disk else {
            panic!("{:?}", spec.disk);
        };
        assert_eq!(
            (path, mode),
            (paths::absolute("/files/Mac.utm"), ImportMode::Copy)
        );
    }

    /// The question before an update to a release names the releases followed, offers the others,
    /// and says what the update does: a download, or the system's own update, which is what a
    /// package gets.
    #[test]
    fn the_update_of_a_release_offers_the_other_releases() {
        let tree = crate::release::archive::Tree {
            root: "/r".into(),
            version: "2026-12-05.c5bc54c".into(),
            platform: "linux-x86_64".into(),
            committed: None,
        };
        let system = install::Packaged {
            update: "sudo pacman -Syu".into(),
            channels: Some("/c".into()),
        };
        let archive = update::Source::Archive(tree);
        let system = update::Source::System(system, "/c".into());
        for (source, kind, says, switch, to) in [
            (
                &archive,
                Kind::Weekly,
                "downloads the newest",
                "Switch to nightly",
                Channel::Nightly,
            ),
            (
                &system,
                Kind::Nightly,
                "as sudo pacman -Syu does",
                "Switch to weekly",
                Channel::Stable,
            ),
        ] {
            let Overlay::Confirm {
                body,
                options,
                choice,
                ..
            } = release_offer(source, kind, "!", "", None)
            else {
                panic!("no question");
            };
            let follows = format!("follows the {} releases", kind.noun());
            assert!(body.contains(&follows) && body.contains(says), "{body}");
            assert!(body.ends_with('!'), "{body}");
            assert!(matches!(options[choice], ("Update", Action::Update(None))));
            assert_eq!(options[2].0, switch);
            assert!(matches!(options[2].1, Action::Update(Some(c)) if c == to));
        }
        // With a VM suspended, the question says what the update can lose, and Cancel is chosen.
        let suspended = Some("Suspended: mac.".into());
        let lost = release_offer(&system, Kind::Weekly, "", "", suspended);
        let Overlay::Confirm { body, choice, .. } = lost else {
            panic!("no question");
        };
        let first = body.split("\n\n").next().unwrap();
        assert!(
            first.ends_with("\nSuspended: mac.") && choice == 0,
            "{body}"
        );
    }

    /// Where reims-ctl was updated from elsewhere since this one started, the offer to restart
    /// it says why, and which running work the restart stops. Cancel leaves it open as it was;
    /// Restart, the default, quits so that the new reims-ctl, at the binary's path, runs in its
    /// place.
    #[test]
    fn the_offer_to_restart_runs_the_reims_ctl_an_update_installed() {
        let mut app = App::with(LINUX);
        let exe = PathBuf::from("/opt/bin/reims-ctl");
        app.restart_offer(exe.clone());
        let Some(Overlay::Confirm {
            body,
            options,
            choice,
            ..
        }) = &app.overlay
        else {
            panic!("nothing offers the restart");
        };
        assert!(body.starts_with(&update::replaced_note(&exe)), "{body}");
        assert!(!body.contains("stops this work"), "{body}");
        let labels: Vec<_> = options.iter().map(|o| o.0).collect();
        assert_eq!(
            (labels.as_slice(), *choice),
            (["Cancel", "Restart"].as_slice(), 1)
        );
        press(&mut app, [KeyCode::Left, KeyCode::Enter]);
        assert_eq!(
            (app.overlay.is_none(), app.quit, app.restart.clone()),
            (true, false, None)
        );

        app.activity.insert("t".into(), runtime::ENDING.into());
        app.try_quit();
        assert!(app.quit && app.overlay.is_none(), "nothing is left to stop");
        app.quit = false;
        app.activity.insert("t".into(), "creating".into());
        app.try_quit();
        assert!(!app.quit && app.overlay.take().is_some(), "work runs");
        app.restart_offer(exe.clone());
        let Some(Overlay::Confirm { body, .. }) = &app.overlay else {
            panic!("nothing offers the restart");
        };
        assert!(
            body.contains("picks up where it stopped):\nt: creating\n\n"),
            "{body}"
        );
        press(&mut app, [KeyCode::Enter]);
        assert_eq!((app.quit, app.restart), (true, Some(exe)));
    }

    /// The create form's macOS versions are those reims-ctl downloads, macOS 11 and later, of
    /// reims-util's list, newest first and chosen: one below 11 is not offered.
    #[test]
    fn the_create_form_offers_macos_11_and_later() {
        let env = crate::testenv::Env::new("tui-versions");
        let list = r#"{"event":"done","result":[{"name":"macOS Tahoe 26","slug":"tahoe"},{"name":"macOS Big Sur 11","slug":"big-sur"},{"name":"macOS Catalina 10.15","slug":"catalina"},{"name":"macOS High Sierra 10.13","slug":"high-sierra"}]}"#;
        let util = crate::testenv::program(
            &env.root.join("reims-util"),
            &format!("#!/bin/sh\necho '{list}'\n"),
        );
        env.set("REIMS_CTL_UTIL", &util);
        let mut app = App::with(Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        });
        // x86-64, the first of the host's two
        press(&mut app, [KeyCode::Char('n'), KeyCode::Enter]);
        let f = form(&app);
        let field = f.fields.iter().find(|f| f.key == "macos").unwrap();
        let form::Value::Choice { options, .. } = &field.value else {
            panic!("the macOS version is no choice");
        };
        let offered: Vec<_> = options
            .iter()
            .map(|(slug, name)| (slug.as_str(), name.as_str()))
            .collect();
        assert_eq!(
            offered,
            [("tahoe", "macOS Tahoe 26"), ("big-sur", "macOS Big Sur 11")]
        );
        assert_eq!(f.choice("macos"), "tahoe");
    }

    #[test]
    fn a_create_that_fails_keeps_its_form_open_with_the_error() {
        // The create and the list it reads again use these VMs, not the user's.
        let _env = crate::testenv::Env::new("tui-create");
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let mut app = App::with(host);
        app.macos_versions = Some(Ok(Vec::new()));
        // x86-64, the first of the host's two
        press(&mut app, [KeyCode::Char('n'), KeyCode::Enter]);
        let name = format!("form-test-{}", std::process::id());
        let disk = std::env::temp_dir().join(&name).join("disk.qcow2");
        let disk = disk.to_string_lossy().into_owned();
        press(&mut app, name.chars().map(KeyCode::Char));
        press(
            &mut app,
            [KeyCode::Down, KeyCode::Right, KeyCode::Right, KeyCode::Down],
        );
        press(&mut app, disk.chars().map(KeyCode::Char));
        app.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        assert_eq!(form(&app).busy.as_ref().unwrap().1, "creating");
        // The create fails on the disk, before any slow step.
        let m = app.rx.recv_timeout(Duration::from_secs(30)).unwrap();
        app.message(m);
        let f = form(&app);
        assert_eq!(f.busy, None);
        assert_eq!(f.error, Some(format!("the disk {disk} does not exist")));
        assert_eq!((f.text("name"), f.text("disk_path")), (name, disk));
    }

    /// A create that finds its VM made by one that was stopped says so in the interface too: in the
    /// line it ends with, and in the form where it was asked for another VM than the one there.
    #[test]
    fn a_create_says_that_a_stopped_one_had_made_its_vm() {
        use create::tests::{Making, spec_of, unlist};
        for other in [false, true] {
            let env = crate::testenv::Env::new("tui-create-finished");
            let (_, host) = spec_of(Making::New, &env);
            let mut app = App::with(host);
            app.macos_versions = Some(Ok(Vec::new()));
            press(
                &mut app,
                [KeyCode::Char('n'), KeyCode::Enter, KeyCode::Char('t')],
            );
            press(
                &mut app,
                [KeyCode::Down, KeyCode::Right, KeyCode::Right, KeyCode::Down],
            );
            let disk = env.root.join("theirs.img").to_string_lossy().into_owned();
            press(&mut app, disk.chars().map(KeyCode::Char));
            let mut spec = app.spec_from(Profile::Q35X86_64, form(&app)).unwrap();
            if other {
                spec.cpus = Some(spec.cpus.unwrap_or_default() + 2);
            }
            create::create(spec.clone(), host, &mut |_| {}).unwrap();
            unlist(&spec, None);
            app.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
            assert_eq!(form(&app).busy.as_ref().unwrap().1, "creating");
            let ended = loop {
                match app.rx.recv_timeout(Duration::from_secs(30)).unwrap() {
                    Msg::Done(_, _, ended) => break ended,
                    m => app.message(m),
                }
            };
            match ended {
                Ok(said) => assert!(
                    !other && said.line.contains(create::FINISHED),
                    "{}",
                    said.line
                ),
                Err(e) => assert!(other && e.contains("reims-ctl delete t deletes"), "{e}"),
            }
        }
    }

    /// The create form says as a name is typed that a VM has it, that one of it is being made, that
    /// its folder is in the way, or that no VM can be called that, and is told of a VM that came
    /// while it was open. A VM whose folder is put elsewhere can have the name of a folder.
    #[test]
    fn a_name_in_use_is_refused_as_it_is_typed() {
        let env = crate::testenv::Env::new("tui-taken");
        let dirs = |names: &[&str]| {
            for n in names {
                let d = create::default_dir(n);
                std::fs::create_dir_all(&d).unwrap();
                std::fs::write(d.join("disk.qcow2"), b"").unwrap();
            }
        };
        dirs(&["kept"]);
        std::fs::create_dir_all(create::default_dir("empty")).unwrap();
        let register = |name: &str| {
            Registry::change(&mut |_| {}, |r| r.add(name, &env.root.join(name))).unwrap();
        };
        register("tahoe");
        let mut app = App::with(Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        });
        app.macos_versions = Some(Ok(Vec::new()));
        app.reload().unwrap();
        app.activity.insert("made".into(), "creating".into());
        app.open_create_form(Profile::Q35X86_64);
        let wrong = |app: &mut App, name: &str| {
            let Some(Overlay::Form(_, f)) = &mut app.overlay else {
                panic!("no form is open");
            };
            f.set_text("name", name);
            assert_eq!(f.any_wrong(), f.wrong("name").is_some(), "{name}");
            f.wrong("name").unwrap_or_default()
        };
        assert_eq!(
            wrong(&mut app, " tahoe "),
            "There is a VM named tahoe already. Try tahoe-2."
        );
        assert!(wrong(&mut app, "made").contains("is being made"));
        let kept = wrong(&mut app, "kept");
        assert!(
            kept.contains("kept, has files in it. Try kept-2."),
            "{kept}"
        );
        let long = "v".repeat(65);
        let short = format!("No more than 64 characters. Try {}.", "v".repeat(60));
        for (name, said) in [
            ("my vm", "No spaces. Try my-vm."),
            ("a / b", "No spaces. Try a-b."),
            ("tahoe!", "No !. Try tahoe-2."),
            ("-x", "Not with - at its start. Try x."),
            ("été", "No é. Try t."),
            ("-", "Not with - at its start."),
            (&*long, &*short),
        ] {
            assert_eq!(wrong(&mut app, name), said);
        }
        for free in ["", "empty", "work", "tahoe-2"] {
            assert_eq!(wrong(&mut app, free), "", "{free}");
        }
        if let Some(Overlay::Form(_, f)) = &mut app.overlay {
            f.set_text("dir", "/elsewhere");
        }
        assert_eq!(wrong(&mut app, "kept"), "");
        assert_ne!(wrong(&mut app, "tahoe"), "");

        register("work");
        register("work-2");
        app.reload().unwrap();
        for name in ["work-2", "work"] {
            let said = wrong(&mut app, name);
            assert!(said.ends_with(" already. Try work-3."), "{said}");
        }

        // The terminal says it below the fields.
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 40)).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let shown = terminal.backend().to_string();
        assert!(
            shown.contains("There is a VM named work already."),
            "{shown}"
        );
    }

    /// What a create is refused without, and nothing else, says that it is required: on each host,
    /// for each kind of VM and wherever its macOS comes from. Every other field that can be empty
    /// says what it stands for then. A form as it opens lacks nothing.
    #[test]
    fn a_create_form_says_what_it_needs() {
        let _env = crate::testenv::Env::new("tui-required");
        let mut asked = std::collections::BTreeSet::new();
        for (os, arch) in [
            (Os::Linux, Arch::X86_64),
            (Os::Linux, Arch::Aarch64),
            (Os::Windows, Arch::X86_64),
            (Os::Mac, Arch::Aarch64),
        ] {
            let host = Host { os, arch };
            for &profile in Profile::supported_on(host) {
                let mut app = App::with(host);
                app.gpus = Some(Vec::new());
                app.ipsw_catalog = Some(Ok(Vec::new()));
                app.macos_versions = Some(Ok(vec![reims_util::Version {
                    name: "macOS Tahoe 26".into(),
                    slug: "tahoe".into(),
                }]));
                app.open_create_form(profile);
                let opened = form(&app).clone();
                assert_eq!(opened.lacks(), None);
                for (source, kind) in [
                    ("download", "online"),
                    ("download", "offline"),
                    ("installer", ""),
                    ("disk", ""),
                    ("path", ""),
                    ("vm", ""),
                ] {
                    let mut f = opened.clone();
                    f.choose("source", source);
                    f.choose("installer_kind", kind);
                    let missing: Vec<_> = (f.fields.iter())
                        .filter(|x| f.is_missing(x))
                        .map(|x| (x.key, x.label.clone()))
                        .collect();
                    for (key, label) in missing {
                        assert!(app.spec_from(profile, &f).is_err(), "{key}");
                        f.set_text(key, "/files/macos");
                        asked.insert(label);
                    }
                    if let Err(e) = app.spec_from(profile, &f) {
                        panic!("{host:?} {profile:?} {source}: {e:#}");
                    }
                    for field in f.fields.iter().filter(|x| f.is_shown(x.key)) {
                        if !matches!(field.value, crate::form::Value::Text { .. }) {
                            assert_eq!(field.empty, None, "{}", field.key);
                            continue;
                        }
                        let mut without = f.clone();
                        without.set_text(field.key, "");
                        let refused = app.spec_from(profile, &without).is_err();
                        let shown = without.while_empty(field);
                        if !refused {
                            let what = shown.strip_prefix(form::OPTIONAL);
                            assert!(what.is_some_and(|w| !w.is_empty()), "{}", field.key);
                            assert_eq!(without.wrong(field.key), None);
                            continue;
                        }
                        assert_eq!(shown, form::REQUIRED, "{}", field.key);
                        let said = app.submit(&FormKind::Create(profile), &mut without);
                        let said = said.unwrap_err().to_string();
                        assert_eq!(said, format!("Required: {}", field.label));
                        assert_eq!(without.focused_key(), field.key);
                        assert_eq!(without.busy, None);
                    }
                }
            }
        }
        // What is asked for, by the choice that asks for it.
        assert!(
            (asked.iter()).eq(["Disk image", "IPSW", "Installer image", "VM to copy"]),
            "{asked:?}"
        );
    }

    /// The create form's storage directory typed in as its help shows it, `<name>` and all, is
    /// refused in the form, which says to name the folder or leave the field empty
    #[test]
    fn a_storage_directory_that_still_says_name_is_refused_in_the_form() {
        let _env = crate::testenv::Env::new("tui-placeholder");
        let mut app = App::with(Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        });
        app.macos_versions = Some(Ok(Vec::new()));
        press(&mut app, [KeyCode::Char('n'), KeyCode::Enter]);
        press(&mut app, "mac".chars().map(KeyCode::Char));
        for _ in 0..20 {
            if form(&app).focused_key() == "dir" {
                break;
            }
            press(&mut app, [KeyCode::Down]);
        }
        assert_eq!(form(&app).focused_key(), "dir");
        let dir = form(&app).fields.iter().find(|f| f.key == "dir").unwrap();
        // In the host's own form.
        let end = format!("{}mac", std::path::MAIN_SEPARATOR);
        let shown = form(&app).while_empty(dir);
        assert!(shown.ends_with(&end), "{shown}");
        press(&mut app, "~/vms/<name>".chars().map(KeyCode::Char));
        app.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        let f = form(&app);
        assert_eq!(f.busy, None);
        assert_eq!(
            f.error.as_deref(),
            Some(
                "the storage directory still says <name>: replace <name> with a name for the \
                 folder, or leave it empty for the default"
            )
        );
    }

    #[test]
    fn a_busy_form_closes_once_its_work_succeeds_and_opens_again_if_it_fails() {
        // The list each work's end reads again is of these VMs, not the user's.
        let _env = crate::testenv::Env::new("tui-busy");
        let mut app = App::with(LINUX);
        let busy = |app: &mut App, id| {
            let mut f = Form::new("t", "save", Vec::new());
            f.busy = Some((id, "working".into()));
            app.overlay = Some(Overlay::Form(FormKind::Create(Profile::Q35X86_64), f));
        };
        let done = |app: &mut App, id, r: Result<&str, &str>| {
            let r = r.map(|s| Said::from(s.to_string())).map_err(String::from);
            app.message(Msg::Done("vm".into(), id, r));
        };
        let shown = |app: &App| match &app.overlay {
            Some(Overlay::Form(_, f)) => Some((f.busy.as_ref().map(|b| b.0), f.error.clone())),
            _ => None,
        };
        busy(&mut app, 1);
        done(&mut app, 1, Ok("done"));
        assert_eq!(shown(&app), None);
        // Another work's end leaves it be; its own failure shows in it.
        busy(&mut app, 2);
        done(&mut app, 3, Err("other"));
        assert_eq!(shown(&app), Some((Some(2), None)));
        done(&mut app, 2, Err("boom"));
        assert_eq!(shown(&app), Some((None, Some("boom".into()))));
        // Closed while its work runs, it opens again if that fails, once no other view is open.
        busy(&mut app, 4);
        press(&mut app, [KeyCode::Esc, KeyCode::Char('?')]);
        done(&mut app, 4, Err("bang"));
        assert!(matches!(app.overlay, Some(Overlay::Text { .. })));
        press(&mut app, [KeyCode::Esc]);
        assert_eq!(shown(&app), Some((None, Some("bang".into()))));
    }

    #[test]
    fn wrap_rows_cuts_at_the_width() {
        let lines = vec!["abcdef".to_string(), String::new(), "ééé".to_string()];
        assert_eq!(wrap_rows(&lines, 3), ["abc", "def", "", "ééé"]);
        assert_eq!(wrap_rows(&lines, 2), ["ab", "cd", "ef", "", "éé", "é"]);
    }

    #[test]
    fn key_hints_fit_an_80_column_terminal() {
        assert!([false, true].map(key_hints).iter().all(|h| h.width() <= 80));
    }

    /// The interface opens before QEMU, whose first run can take long, answers: what that says of
    /// the VM and of itself comes after.
    #[test]
    fn the_interface_opens_before_qemu_answers() {
        let env = crate::testenv::Env::new("tui-slow-qemu");
        let go = env.root.join("go");
        let waits = format!(
            "#!/bin/sh\nwhile [ ! -e {} ]; do sleep 0.1; done\necho QEMU emulator version 11.2.0\n",
            crate::testenv::sh(&go)
        );
        let qemu = crate::testenv::program(&env.root.join("qemu"), &waits);
        env.set("REIMS_CTL_QEMU", &qemu);
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let config = vm_row("mac").vm.unwrap().config;
        let text = toml::to_string(&config).unwrap();
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), text).unwrap();
        let mut reg = Registry::load().unwrap();
        reg.add("mac", &dir).unwrap();
        reg.save().unwrap();

        let mut app = App::new(Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        })
        .unwrap();
        assert_eq!(app.qemu.as_deref(), Some("QEMU"));
        assert_eq!(app.selected_name().as_deref(), Some("mac"));
        assert_eq!(app.rows[0].problems, None);
        std::fs::write(&go, "").unwrap();
        while app.qemu.as_deref() == Some("QEMU") {
            let m = app.rx.recv_timeout(Duration::from_secs(60)).unwrap();
            app.message(m);
        }
        assert_eq!(app.qemu.as_deref(), Some("QEMU 11.2.0"));
        assert!(app.rows[0].problems.is_some());
    }

    /// A stopped VM's row, whose files do not exist.
    pub(super) fn vm_row(name: &str) -> VmRow {
        let config = format!(
            r#"
            name = "{name}"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#
        );
        let dir = std::env::temp_dir().join(format!("reims-ctl-tui-{}-{name}", std::process::id()));
        let vm = Vm {
            dir: dir.clone(),
            config: toml::from_str(&config).unwrap(),
        };
        VmRow {
            name: name.into(),
            dir,
            vm: Ok(vm),
            pid: None,
            paused: None,
            reset: None,
            problems: None,
        }
    }

    /// The app of a Linux host, whatever host the test runs on, as the forms differ by it: a test of
    /// another host sets `app.host`.
    fn test_app(rows: Vec<VmRow>) -> App {
        let mut app = App::with(LINUX);
        app.rows = rows;
        app.table.select(Some(0));
        app.gpus = Some(Vec::new());
        app
    }

    /// Where `s` first shows inside `area`, row by row.
    fn find(buf: &ratatui::buffer::Buffer, area: Rect, s: &str) -> Option<Position> {
        area.positions().find(|p| {
            s.chars().enumerate().all(|(i, c)| {
                let x = p.x + i as u16;
                x < area.right() && buf[(x, p.y)].symbol() == c.to_string()
            })
        })
    }

    fn mouse(kind: MouseEventKind, at: Position) -> MouseEvent {
        MouseEvent {
            kind,
            column: at.x,
            row: at.y,
            modifiers: KeyModifiers::NONE,
        }
    }

    #[test]
    fn each_vm_command_has_a_key_of_its_own() {
        for (c, k) in VmCommand::ALL {
            assert_eq!((c.key(), VmCommand::of_key(k)), (k, Some(c)));
            // The main screen's other keys.
            assert!(!"nqjkh?ur".contains(k), "{c:?}");
        }
    }

    const LINUX: Host = Host {
        os: Os::Linux,
        arch: Arch::X86_64,
    };

    /// The text of `area`, its rows joined and its runs of blanks one space.
    fn text_of(buf: &ratatui::buffer::Buffer, area: Rect) -> String {
        let text: String = area
            .rows()
            .flat_map(|row| {
                let cells = row.positions().map(|p| buf[p].symbol());
                cells.chain([" "]).collect::<Vec<_>>()
            })
            .collect();
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// In a terminal of 80 x 24, a new VM's view shows its state and the whole of how to install
    /// macOS in it, of an installer that holds the whole release too, whose steps are the
    /// longest. The settings follow as far as they fit.
    #[test]
    fn how_to_install_macos_shows_whole_in_a_small_terminal() {
        for installer in ["installer.img", "macos-offline-installer.img"] {
            let mut row = vm_row("mac");
            let vm = row.vm.as_mut().unwrap();
            vm.config.q35.as_mut().unwrap().installer = Some(installer.into());
            let steps = runtime::install_steps(vm).unwrap();
            let mut app = test_app(vec![row]);
            let mut terminal =
                ratatui::Terminal::new(ratatui::backend::TestBackend::new(80, 24)).unwrap();
            terminal.draw(|f| app.draw(f)).unwrap();
            let buf = terminal.backend().buffer();
            let inside = buf.area.inner(Margin::new(1, 1));
            let shown = text_of(buf, inside);
            assert!(shown.contains("state stopped"), "{shown}");
            assert!(shown.contains(&steps), "{steps}\nis not in\n{shown}");
        }
    }

    /// A start uses the VM's settings as they are saved, not as the list read them seconds ago:
    /// one changed meanwhile, as by reims-ctl set, is kept where the start saves the settings,
    /// as it does to move a disk to NVMe. (The VM has no disk, so the start then fails.)
    #[test]
    fn a_start_keeps_what_was_saved_since_the_list_was_read() {
        let env = crate::testenv::Env::new("tui-start-settings");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        vm.save().unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let mut app = App::with(LINUX);
        app.reload().unwrap();
        app.table.select(Some(0));
        vm.config.memory_mib = 6144;
        vm.save().unwrap();
        press(&mut app, [KeyCode::Char('s')]);
        loop {
            let m = app.rx.recv_timeout(Duration::from_secs(30)).unwrap();
            if let Msg::Done(_, _, r) = m {
                assert!(r.is_err());
                break;
            }
        }
        let saved = Vm::load(&dir).unwrap().config;
        assert_eq!(saved.memory_mib, 6144);
        let controller = saved.q35.unwrap().disk_controller;
        assert_eq!(controller, Some(DiskController::Nvme));
    }

    /// The edit form shows how a VM's CPUs are laid out now: saved untouched, it leaves the VM's
    /// file as it was. Two threads a core keep its cores and double its CPUs, and one halves them,
    /// each with what macOS then has beside it.
    #[test]
    fn an_edit_sets_the_cores_and_their_threads() {
        let env = crate::testenv::Env::new("tui-edit-threads");
        let eight = create::HostCores {
            performance: 8,
            efficiency: 0,
        };
        create::on_a_host_of(eight, 16, 64 << 10);
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        vm.config.cpus = 8;
        // As a create names them.
        vm.config.graphics = Some(Graphics::ReimsVgpu);
        vm.save().unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let file = || std::fs::read_to_string(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let mut app = App::with(LINUX);
        // Opens the form, which shows `now`, fills in what is `set`, and saves it.
        let mut edit = |now: (&str, &str, &str), set: &[(&str, &str)]| {
            app.reload().unwrap();
            app.table.select(Some(0));
            app.open_edit();
            let Some(Overlay::Form(kind, mut f)) = app.overlay.take() else {
                panic!("no form");
            };
            let field = |f: &Form| {
                let threads = f.fields.iter().find(|f| f.key == "threads_per_core");
                f.unit_of(threads.unwrap())
            };
            let shown = (f.text("cores"), f.choice("threads_per_core"), field(&f));
            assert_eq!(shown, (now.0.into(), now.1.into(), now.2.into()));
            for (key, to) in set {
                match *key {
                    "cores" => f.set_text(key, to),
                    _ => f.choose(key, to),
                }
            }
            app.submit(&kind, &mut f).map(|_| ())
        };
        let was = file();
        assert!(!was.contains("threads"), "{was}");
        edit(("8", "1", "8 CPUs in macOS"), &[]).unwrap();
        assert_eq!(file(), was);
        let two = [("threads_per_core", "2")];
        edit(("8", "1", "8 CPUs in macOS"), &two).unwrap();
        let has = |lines: &[&str]| {
            let file = file();
            assert!(
                lines.iter().all(|&l| file.lines().any(|f| f == l)),
                "{file}"
            );
        };
        has(&["cpus = 16", "threads_per_core = 2"]);
        let most = edit(("8", "2", "16 CPUs in macOS"), &[("cores", "129")]);
        let e = format!("{:#}", most.unwrap_err());
        assert!(e.contains("a number of cores, from 1 to 128"), "{e}");
        edit(("8", "2", "16 CPUs in macOS"), &[("cores", "4")]).unwrap();
        has(&["cpus = 8", "threads_per_core = 2"]);
        let one = [("threads_per_core", "1")];
        edit(("4", "2", "8 CPUs in macOS"), &one).unwrap();
        has(&["cpus = 4", "threads_per_core = 1"]);
    }

    /// The create form's cores and threads are the host's defaults, and what it makes of them has
    /// the threads only where they were changed. An arm64 VM's form asks for its cores alone.
    #[test]
    fn a_create_form_has_the_hosts_cores_and_threads() {
        let _env = crate::testenv::Env::new("tui-create-threads");
        let eight = create::HostCores {
            performance: 8,
            efficiency: 0,
        };
        for (logical, threads, cpus) in [(16, "2", 16), (8, "1", 8)] {
            create::on_a_host_of(eight, logical, 64 << 10);
            let mut app = test_app(Vec::new());
            app.open_create_form(Profile::Q35X86_64);
            let Some(Overlay::Form(_, mut f)) = app.overlay.take() else {
                panic!("no form");
            };
            let shown = (f.text("cores"), f.choice("threads_per_core"));
            assert_eq!(shown, ("8".into(), threads.into()));
            f.choose("source", "disk");
            f.set_text("disk_path", "/mac.qcow2");
            let of = |f: &Form| {
                let s = app.spec_from(Profile::Q35X86_64, f).unwrap();
                (s.cpus, s.threads_per_core)
            };
            assert_eq!(of(&f), (Some(cpus), None));
            f.choose("threads_per_core", if threads == "2" { "1" } else { "2" });
            let other = if threads == "2" { (8, 1) } else { (16, 2) };
            assert_eq!(of(&f), (Some(other.0), Some(other.1)));
        }
        create::on_a_host_of(eight, 16, 64 << 10);
        let mut app = test_app(Vec::new());
        app.open_create_form(Profile::VmappleArm64);
        let mut f = form(&app).clone();
        assert_eq!(f.text("cores"), "8");
        assert!(f.fields.iter().all(|f| f.key != "threads_per_core"));
        f.set_text("cores", "16");
        assert_eq!(f.wrong("cores"), None);
        assert!(f.layout().is_some());
        f.set_text("cores", "17");
        let said = f.said_of("cores").unwrap();
        assert_eq!(said, "Give a number of cores, from 1 to 16.");
        assert!(f.layout().is_none());
    }

    /// A form says of the memory that is filled in what it leaves the computer, where that is too
    /// little: a create's as it is typed, an edit's as it opens, and either takes it.
    #[test]
    fn a_form_says_what_its_memory_leaves_the_computer() {
        let eight = create::HostCores {
            performance: 8,
            efficiency: 0,
        };
        create::on_a_host_of(eight, 16, 31_950);
        let note = |f: &Form| {
            let memory = f.fields.iter().find(|f| f.key == "memory");
            f.note_of(memory.unwrap())
        };
        let left = |gb| Some(format!("That leaves {gb} GB for everything else."));
        for profile in [Profile::Q35X86_64, Profile::VmappleArm64] {
            let mut app = test_app(Vec::new());
            app.open_create_form(profile);
            let Some(Overlay::Form(_, mut f)) = app.overlay.take() else {
                panic!("no form");
            };
            assert_eq!((f.text("memory"), note(&f)), ("15 GB".into(), None));
            for (typed, said) in [
                ("16", left(15)),
                ("24 GB", left(7)),
                ("8G", None),
                ("", None),
            ] {
                f.set_text("memory", typed);
                assert_eq!(note(&f), said, "{typed}");
            }
            f.set_text("memory", "24");
            assert_eq!(f.wrong("memory"), None);
        }
        let mut row = vm_row("t");
        row.vm.as_mut().unwrap().config.memory_mib = 20 << 10;
        let mut app = test_app(vec![row]);
        app.table.select(Some(0));
        app.open_edit();
        assert_eq!(note(form(&app)), left(11));
    }

    /// An edit form left open while a command changes the VM's settings saves nothing over them,
    /// and says so; one opened after it saves.
    #[test]
    fn an_edit_puts_back_nothing_that_changed_meanwhile() {
        let env = crate::testenv::Env::new("tui-edit-meanwhile");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        vm.save().unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let mut app = App::with(LINUX);
        app.reload().unwrap();
        app.table.select(Some(0));
        app.open_edit();
        let Some(Overlay::Form(kind, mut f)) = app.overlay.take() else {
            panic!("no form");
        };
        vm.config.memory_mib = 6144;
        vm.save().unwrap();
        f.set_text("cores", "3");
        let e = app.submit(&kind, &mut f).unwrap_err().to_string();
        assert!(e.contains("changed since you opened them"), "{e}");
        assert_ne!(Vm::load(&dir).unwrap().config.cpus, 3);

        // The refusal read them again, so that the next form shows them.
        app.open_edit();
        let Some(Overlay::Form(kind, mut f)) = app.overlay.take() else {
            panic!("no form");
        };
        f.set_text("cores", "3");
        app.submit(&kind, &mut f).unwrap();
        let saved = Vm::load(&dir).unwrap().config;
        assert_eq!((saved.cpus, saved.memory_mib), (3, 6144));

        // Submitted again, as after a failure of what followed, it saves over its own changes, and
        // over no other's.
        app.submit(&kind, &mut f).unwrap();
        vm.config.memory_mib = 5120;
        vm.save().unwrap();
        assert!(app.submit(&kind, &mut f).is_err());
    }

    /// A start of a paused VM says that R resumes it, but where the hypervisor failed on it,
    /// which no resume ends: there it says how to start it again.
    #[test]
    fn a_start_of_a_paused_vm_says_the_way_on() {
        let env = crate::testenv::Env::new("tui-start-paused");
        let mut row = vm_row("t");
        let vm = row.vm.as_mut().unwrap();
        vm.dir = env.root.join("vms/t");
        std::fs::create_dir_all(vm.pidfile().parent().unwrap()).unwrap();
        let mut qemu = runtime::test_qemu(&vm.pidfile());
        row.pid = runtime::pid(vm);
        assert!(row.pid.is_some());
        let mut app = test_app(vec![row]);
        for (paused, says) in [
            (None, "t is already running"),
            (Some(runtime::Paused::CutOff), "t is paused: R resumes it"),
            (
                Some(runtime::Paused::Failed),
                "t failed, and cannot be resumed: K powers it off, then s starts it again",
            ),
            (
                Some(runtime::Paused::DiskWaits),
                "t waits for this computer's disk, and goes on by itself: K powers it off",
            ),
        ] {
            app.rows[0].paused = paused;
            press(&mut app, [KeyCode::Char('s')]);
            assert_eq!(app.status.as_ref().unwrap().0, says);
        }
        let _ = qemu.kill();
        let _ = qemu.wait();
    }

    /// A start's error ends in what to do about it, past what the status line shows: it opens
    /// whole, once the view the user is in is closed. A short one stays on the status line.
    #[test]
    fn an_error_the_status_line_cuts_opens_whole() {
        let text = |app: &App| match &app.overlay {
            Some(Overlay::Text { lines, .. }) => lines.join("\n"),
            _ => String::new(),
        };
        let log = "qemu-system-x86_64: a line of its log\n".repeat(15);
        let _env = crate::testenv::Env::new("tui-long-error");
        let error = format!("QEMU exited:\n{log}Port 2222 of this host is in use.");
        let mut app = test_app(vec![vm_row("t")]);
        app.message(Msg::Done("t".into(), 1, Err("no such disk".into())));
        assert!(app.overlay.is_none());
        app.message(Msg::Done("t".into(), 2, Err(error.clone())));
        assert_eq!(text(&app), error);
        press(&mut app, [KeyCode::Esc]);
        assert!(app.overlay.is_none());

        press(&mut app, [KeyCode::Char('?')]);
        let help = text(&app);
        app.message(Msg::Done("t".into(), 3, Err(error.clone())));
        assert_eq!(text(&app), help);
        press(&mut app, [KeyCode::Esc]);
        assert_eq!(text(&app), error);
    }

    #[test]
    fn a_vms_menu_holds_what_can_be_done_with_it_now() {
        use VmCommand::*;
        let commands = |r: &VmRow| {
            vm_menu(r, false, LINUX)
                .iter()
                .map(|it| it.0)
                .collect::<Vec<_>>()
        };
        let every = [ShowCommand, ToggleLogs, ViewLogs, Report];
        let stopped = [
            &[Start, Edit, Usb, Disks, Snapshots][..],
            &every,
            &[UpdateOpencore, Delete],
        ]
        .concat();
        assert_eq!(commands(&vm_row("t")), stopped);
        let mut running = vm_row("t");
        running.pid = Some(1);
        let running_menu = [
            &[View, Stop, Suspend, PowerOff, Edit, Usb, Disks, Snapshots][..],
            &every,
        ]
        .concat();
        assert_eq!(commands(&running), running_menu);
        // A paused one can be resumed.
        let mut paused = vm_row("t");
        paused.pid = Some(1);
        paused.paused = Some(runtime::Paused::CutOff);
        let paused_menu = [
            &[
                View, Stop, Suspend, Resume, PowerOff, Edit, Usb, Disks, Snapshots,
            ][..],
            &every,
        ]
        .concat();
        assert_eq!(commands(&paused), paused_menu);
        // One the hypervisor failed on can't.
        paused.paused = Some(runtime::Paused::Failed);
        assert_eq!(commands(&paused), running_menu);
        // A Mac passes no USB device or disk through.
        let mac = Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        };
        assert!(
            !vm_menu(&vm_row("t"), false, mac)
                .iter()
                .any(|it| it.0 == Usb || it.0 == Disks)
        );
        // A suspend is in the menu wherever the command takes the VM, whatever runs its CPU.
        let mut arm64 = vm_row("a");
        arm64.pid = Some(1);
        arm64.vm.as_mut().unwrap().config = crate::qemu::tests::arm64_vm().config;
        for (os, arch) in [
            (Os::Linux, Arch::X86_64),
            (Os::Windows, Arch::X86_64),
            (Os::Linux, Arch::Aarch64),
            (Os::Mac, Arch::Aarch64),
        ] {
            let host = Host { os, arch };
            for row in [&running, &arm64] {
                let vm = row.vm.as_ref().unwrap();
                if !Profile::supported_on(host).contains(&vm.config.profile) {
                    continue;
                }
                let has = vm_menu(row, false, host).iter().any(|it| it.0 == Suspend);
                let takes = crate::suspend::supported(vm, host).is_ok();
                assert_eq!(has, takes, "{} on {os}", vm.config.profile);
                assert_eq!(has, host == LINUX, "{} on {os}", vm.config.profile);
            }
        }
        let mut broken = VmRow {
            vm: Err("parse vm.toml".into()),
            ..vm_row("t")
        };
        assert_eq!(commands(&broken), [Delete]);
        // Its directory is not there, as it is not for any row a test makes.
        assert_eq!(
            vm_menu(&broken, false, LINUX),
            [(Delete, "Take off the list…")]
        );
        broken.dir = std::env::temp_dir();
        assert_eq!(vm_menu(&broken, false, LINUX), [(Delete, "Delete…")]);

        let mut row = vm_row("t");
        assert!(vm_menu(&row, false, LINUX).contains(&(ToggleLogs, "Turn logs on")));
        row.vm.as_mut().unwrap().config.logs.enabled = true;
        assert!(vm_menu(&row, false, LINUX).contains(&(ToggleLogs, "Turn logs off")));

        // The menu of everything holds every command, whatever the VM's state.
        let each = VmCommand::ALL.map(|c| c.0);
        for row in [&vm_row("t"), &running, &broken] {
            let all = vm_menu(row, true, LINUX);
            assert_eq!(all.iter().map(|it| it.0).collect::<Vec<_>>(), each);
            // Each item is labelled as in the menu of what can be done now.
            for it in vm_menu(row, false, LINUX) {
                assert!(all.contains(&it), "{it:?}");
            }
        }
        assert!(vm_menu(&broken, true, LINUX).contains(&(ToggleLogs, "Turn logs on or off")));
    }

    /// p opens a VM's USB devices: a device it was given that is not plugged in shows checked,
    /// after the host's devices, and Space takes it back, in its settings as they are now. A
    /// Mac host says why it has none.
    #[test]
    fn the_usb_view_takes_back_a_device_not_plugged_in() {
        let env = crate::testenv::Env::new("tui-usb");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        vm.config.usb = vec![crate::vm::UsbDevice {
            id: "fffe:0001".into(),
            port: None,
            name: "Gadget Away".into(),
            serial: None,
        }];
        vm.save().unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();

        let mut app = App::with(Host {
            os: Os::Mac,
            arch: Arch::X86_64,
        });
        app.reload().unwrap();
        press(&mut app, [KeyCode::Char('p')]);
        assert!(app.overlay.is_none());
        assert_eq!(app.status.as_ref().unwrap().0, crate::host::UNSUPPORTED);
        // An arm64 Mac makes arm64 VMs, which take USB devices on Linux hosts alone.
        let mut app = App::with(Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        });
        app.reload().unwrap();
        press(&mut app, [KeyCode::Char('p')]);
        assert!(app.overlay.is_none());
        let said = &app.status.as_ref().unwrap().0;
        assert_eq!(said, crate::usb::ONLY);

        let mut app = App::with(LINUX);
        app.reload().unwrap();
        press(&mut app, [KeyCode::Char('p')]);
        let Some(Overlay::Usb { devices, .. }) = &app.overlay else {
            panic!("no USB view");
        };
        let devices = devices.clone();
        let rows = app.usb_rows("t", &devices);
        let away = rows.len() - 1;
        assert_eq!(rows[away].name(), "Gadget Away");
        assert!(rows[away].chosen.is_some() && rows[away].device.is_none());
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 30)).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf = terminal.backend().buffer().clone();
        let at = find(&buf, buf.area, "[x] Gadget Away").expect("the device's row");
        let row: String = (at.x..buf.area.right())
            .map(|x| buf[(x, at.y)].symbol().to_string())
            .collect();
        assert!(row.contains("fffe:0001  not plugged in"), "{row}");

        // Edited meanwhile, as by reims-ctl set: the change keeps it.
        let mut now = Vm::load(&dir).unwrap();
        now.config.cpus = 3;
        now.save().unwrap();
        press(&mut app, [KeyCode::End, KeyCode::Char(' ')]);
        let saved = Vm::load(&dir).unwrap().config;
        assert!(saved.usb.is_empty(), "{:?}", saved.usb);
        assert_eq!(saved.cpus, 3);
        assert!(
            app.status
                .as_ref()
                .unwrap()
                .0
                .contains("Gadget Away is no longer chosen"),
            "{:?}",
            app.status.as_ref().map(|s| &s.0)
        );
        assert!(matches!(app.overlay, Some(Overlay::Usb { .. })));
        press(&mut app, [KeyCode::Esc]);
        assert!(app.overlay.is_none());
    }

    /// The view reads the host's devices again each second: the device highlighted stays so where
    /// another is plugged in or pulled out above it, and Space gives the VM that one. While it is
    /// pulled out itself, none is highlighted and Space gives none; back in, it is highlighted
    /// again. An arrow key takes another meanwhile.
    #[cfg(unix)]
    #[test]
    fn the_usb_view_s_highlight_stays_on_its_device() {
        let env = crate::testenv::Env::new("tui-usb-highlight");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        vm.save().unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let plugged = |product: u16, port: &str, name: &str| usb::HostDevice {
            vendor: 0xfffe,
            product,
            port: port.into(),
            bus: 9,
            address: product.into(),
            name: name.into(),
            kinds: Vec::new(),
            held: false,
            serial: None,
            holds: None,
        };
        let mouse = plugged(1, "9-1", "Mouse");
        let keyboard = plugged(2, "9-2", "Keyboard");
        let gadget = plugged(3, "9-3", "Gadget");
        let mut app = App::with(LINUX);
        app.reload().unwrap();
        app.overlay = Some(Overlay::Usb {
            vm: "t".into(),
            devices: vec![keyboard.clone(), gadget.clone()],
            at: None,
        });
        press(&mut app, [KeyCode::Down, KeyCode::Down]);
        // What the read of each second does, and which device is then marked.
        let read = |app: &mut App, now: &[&usb::HostDevice]| -> Vec<&'static str> {
            let Some(Overlay::Usb { devices, .. }) = &mut app.overlay else {
                panic!("no USB view");
            };
            *devices = now.iter().map(|d| (*d).clone()).collect();
            let mut terminal =
                ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 30)).unwrap();
            terminal.draw(|f| app.draw(f)).unwrap();
            let buf = terminal.backend().buffer();
            (["Mouse", "Keyboard", "Gadget"].into_iter())
                .filter(|n| find(buf, buf.area, &format!("› [ ] {n}")).is_some())
                .collect()
        };
        let given = || -> Vec<String> {
            let usb = Vm::load(&dir).unwrap().config.usb;
            usb.into_iter().map(|u| u.name).collect()
        };
        assert_eq!(read(&mut app, &[&keyboard, &gadget]), ["Gadget"]);
        assert_eq!(read(&mut app, &[&mouse, &keyboard, &gadget]), ["Gadget"]);
        assert!(read(&mut app, &[&mouse, &keyboard]).is_empty());
        press(&mut app, [KeyCode::Char(' ')]);
        assert!(given().is_empty(), "{:?}", given());
        // Another device at its port is not it.
        let other = plugged(4, "9-3", "Other");
        assert!(read(&mut app, &[&keyboard, &other]).is_empty());
        assert_eq!(read(&mut app, &[&keyboard, &gadget]), ["Gadget"]);
        assert_eq!(read(&mut app, &[&gadget]), ["Gadget"]);
        press(&mut app, [KeyCode::Char(' ')]);
        assert_eq!(given(), ["Gadget"]);
        assert!(read(&mut app, &[&mouse, &keyboard]).is_empty());
        press(&mut app, [KeyCode::Home]);
        assert_eq!(read(&mut app, &[&mouse, &keyboard]), ["Mouse"]);
    }

    /// The disks' view keeps its highlight on a disk as the USB devices' does: one attached above
    /// it moves its row, not the highlight, and a disk that took a name of the kernel's from
    /// another is not that one.
    #[test]
    fn the_disks_view_s_highlight_stays_on_its_disk() {
        let mut app = App::with(LINUX);
        app.rows = vec![vm_row("t")];
        app.table.select(Some(0));
        let disk = |kernel: &str, name: &str| disks::HostDisk {
            kernel: kernel.into(),
            path: format!("/dev/{kernel}").into(),
            bytes: 1 << 40,
            name: name.into(),
            loop_file: None,
            devs: Vec::new(),
            uses: Vec::new(),
        };
        app.overlay = Some(Overlay::Disks {
            vm: "t".into(),
            found: vec![disk("rvga", "First"), disk("rvgb", "Second")],
            own: Vec::new(),
            at: None,
        });
        press(&mut app, [KeyCode::End]);
        let mut read = |now: Vec<disks::HostDisk>| -> Vec<&'static str> {
            let Some(Overlay::Disks { found, .. }) = &mut app.overlay else {
                panic!("no disks view");
            };
            *found = now;
            let mut terminal =
                ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 30)).unwrap();
            terminal.draw(|f| app.draw(f)).unwrap();
            let buf = terminal.backend().buffer();
            (["New", "First", "Second"].into_iter())
                .filter(|n| find(buf, buf.area, &format!("› [ ] {n}")).is_some())
                .collect()
        };
        let (first, second) = (disk("rvga", "First"), disk("rvgb", "Second"));
        let new = disk("rvg0", "New");
        assert_eq!(read(vec![new.clone(), first, second]), ["Second"]);
        assert!(read(vec![new, disk("rvgb", "First")]).is_empty());
    }

    /// Space on a drive that a running VM has asks first, with Keep selected, which leaves the
    /// drive with the VM and shows the devices again.
    #[cfg(unix)]
    #[test]
    fn a_running_vms_drive_is_taken_back_only_once_asked() {
        let env = crate::testenv::Env::new("tui-usb-drive");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        let stick = usb::HostDevice {
            vendor: 0xfffe,
            product: 2,
            port: "9-1".into(),
            bus: 9,
            address: 2,
            name: "Stick".into(),
            kinds: vec!["storage"],
            held: false,
            serial: None,
            holds: None,
        };
        vm.config.usb = vec![usb::choice_of(&stick, &[])];
        vm.save().unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let mut qemu = crate::runtime::test_qemu(&vm.pidfile());
        let mut app = App::with(LINUX);
        app.reload().unwrap();
        app.overlay = Some(Overlay::Usb {
            vm: "t".into(),
            at: app.usb_rows("t", std::slice::from_ref(&stick)).pop(),
            devices: vec![stick],
        });
        press(&mut app, [KeyCode::Char(' ')]);
        let asked = matches!(
            &app.overlay,
            Some(Overlay::Confirm { body, options, choice, .. })
                if body.contains("Eject it in macOS first.") && options[*choice].0 == "Keep"
        );
        press(&mut app, [KeyCode::Enter]);
        let _ = qemu.kill();
        let _ = qemu.wait();
        assert!(asked);
        assert!(matches!(app.overlay, Some(Overlay::Usb { .. })));
        assert_eq!(Vm::load(&dir).unwrap().config.usb.len(), 1);
    }

    /// P opens a VM's host disks, on a Linux host alone: a disk it was given that is not
    /// attached shows checked, after the host's disks, and Space takes it back, in its settings
    /// as they are now.
    #[test]
    fn the_disks_view_takes_back_a_disk_not_attached() {
        let env = crate::testenv::Env::new("tui-disks");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        vm.config.host_disks = vec![crate::vm::HostDiskChoice {
            path: "/dev/disk/by-id/ata-Away_Disk_0001".into(),
            name: "Away Disk, 2 TB".into(),
        }];
        vm.save().unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();

        let mut app = App::with(Host {
            os: Os::Mac,
            arch: Arch::X86_64,
        });
        app.reload().unwrap();
        press(&mut app, [KeyCode::Char('P')]);
        assert!(app.overlay.is_none());
        assert_eq!(app.status.as_ref().unwrap().0, disks::ONLY);

        let mut app = App::with(LINUX);
        app.reload().unwrap();
        press(&mut app, [KeyCode::Char('P'), KeyCode::End]);
        let Some(Overlay::Disks { found, .. }) = &app.overlay else {
            panic!("no disks view");
        };
        let found = found.clone();
        let rows = app.disks_rows("t", &found);
        let away = rows.len() - 1;
        assert_eq!(rows[away].name(), "Away Disk, 2 TB");
        assert!(rows[away].chosen.is_some() && rows[away].disk.is_none());
        assert_eq!(rows[away].notes(&[]), ["not attached"]);
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 30)).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf = terminal.backend().buffer().clone();
        assert!(find(&buf, buf.area, "[x] Away Disk, 2 TB").is_some());
        assert!(find(&buf, buf.area, "t: host disks").is_some());

        // Edited meanwhile, as by reims-ctl set: the change keeps it.
        let mut now = Vm::load(&dir).unwrap();
        now.config.cpus = 3;
        now.save().unwrap();
        press(&mut app, [KeyCode::Char(' ')]);
        let saved = Vm::load(&dir).unwrap().config;
        assert!(saved.host_disks.is_empty(), "{:?}", saved.host_disks);
        assert_eq!(saved.cpus, 3);
        assert!(
            app.status
                .as_ref()
                .unwrap()
                .0
                .contains("Away Disk, 2 TB is no longer the VM's"),
            "{:?}",
            app.status.as_ref().map(|s| &s.0)
        );
        assert!(matches!(app.overlay, Some(Overlay::Disks { .. })));
        press(&mut app, [KeyCode::Esc]);
        assert!(app.overlay.is_none());
    }

    /// A draw of `app`, after a refresh of the VMs' states where `refresh`: whether its VM pane
    /// tells that the VM's OpenCore image lacks reims-vgpu's macOS drivers, and the reads of the
    /// image the two made, and the bytes they read.
    fn draw_lacks(
        terminal: &mut ratatui::Terminal<ratatui::backend::TestBackend>,
        app: &mut App,
        refresh: bool,
    ) -> (bool, (u64, u64)) {
        let (reads, bytes) = opencore::tests::READS.get();
        if refresh {
            app.refresh_state();
        }
        terminal.draw(|f| app.draw(f)).unwrap();
        let (now_reads, now_bytes) = opencore::tests::READS.get();
        let buf = terminal.backend().buffer();
        let lacks = find(buf, buf.area, "Its OpenCore image lacks").is_some();
        (lacks, (now_reads - reads, now_bytes - bytes))
    }

    /// The VM pane tells what a VM's OpenCore image lacks as the last refresh of the VMs' states
    /// read it: a draw, of which there are a few a second and one for each key, reads none of it,
    /// changed or not. A refresh reads the image again only once it may have changed: unchanged,
    /// it reads none of it, and the first after a rewrite tells what the image then holds, whether
    /// another program rewrote it in place or reims-ctl made it a new one (U), of the same length
    /// and time of last write.
    #[test]
    fn the_vm_pane_reads_the_opencore_image_again_only_once_it_changes() {
        use opencore::tests::{carried_a, enabled, image_loading, on_reims_vgpu, qcow2};
        let env = crate::testenv::Env::new("tui-opencore-reads");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        // config.plist loading A.kext then B.kext, or C.kext alone, padded to the same length: an
        // image holding the guest's kexts, and one lacking them, of one length.
        let both = enabled("A.kext") + &enabled("B.kext");
        let b_alone = format!("{:<1$}", enabled("C.kext"), both.len());
        let holding = qcow2(&image_loading(&both, carried_a(), &[]));
        let lacking = qcow2(&image_loading(&b_alone, carried_a(), &[]));
        assert_eq!(holding.len(), lacking.len());
        on_reims_vgpu(&dir, &lacking, crate::vm::ImageFormat::Qcow2);
        let image = dir.join("opencore.qcow2");
        // Last written an hour ago, as a VM's image is by the time the pane shows it.
        let an_hour_ago = std::time::SystemTime::now() - Duration::from_secs(3600);
        let written_long_ago = |p: &std::path::Path| {
            let f = std::fs::File::options().write(true).open(p).unwrap();
            f.set_modified(an_hour_ago).unwrap();
        };
        written_long_ago(&image);
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let mut app = App::with(Host {
            os: Os::Mac,
            arch: Arch::X86_64,
        });
        let (reads, bytes) = opencore::tests::READS.get();
        app.reload().unwrap();
        let (now_reads, now_bytes) = opencore::tests::READS.get();
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(200, 50)).unwrap();
        let read_lacking = (
            draw_lacks(&mut terminal, &mut app, false).0,
            (now_reads - reads, now_bytes - bytes),
        );
        assert!(read_lacking.0 && read_lacking.1.0 > 0, "{read_lacking:?}");
        // Unchanged, the next refresh reads none of it, and tells the same.
        let kept = draw_lacks(&mut terminal, &mut app, true);
        assert_eq!(kept, (true, (0, 0)));

        // Rewritten in place by another program, holding the drivers, of the same length.
        std::fs::write(&image, &holding).unwrap();
        press(&mut app, [KeyCode::Down]);
        assert_eq!(draw_lacks(&mut terminal, &mut app, false), (true, (0, 0)));
        let read_holding = draw_lacks(&mut terminal, &mut app, true);
        assert!(!read_holding.0 && read_holding.1.0 > 0, "{read_holding:?}");
        eprintln!(
            "a refresh's reads of the image, and bytes read: {:?} lacking the kexts and {:?} holding \
             the set where it may have changed, {:?} where it has not",
            read_lacking.1, read_holding.1, kept.1
        );
        // Its time of last write set back to the hour before: read again, then kept.
        written_long_ago(&image);
        assert!(!draw_lacks(&mut terminal, &mut app, true).0);
        let kept = draw_lacks(&mut terminal, &mut app, true);
        assert_eq!(kept, (false, (0, 0)));

        // reims-ctl makes it a new image (U), here one lacking the kexts, of the same length and
        // time of last write as the image it replaces.
        let made = env.root.join("made.qcow2");
        std::fs::write(&made, &lacking).unwrap();
        written_long_ago(&made);
        let util = crate::testenv::program(
            &env.root.join("reims-util"),
            &format!(
                "#!/bin/sh\nwhile [ \"$1\" != -o ]; do shift; done\ncp -p {} \"$2\"\n\
                 echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
                crate::testenv::sh(&made)
            ),
        );
        env.set("REIMS_CTL_UTIL", &util);
        let mut vm = Registry::load().unwrap().open("t").unwrap();
        opencore::renew(&mut vm, None, &mut |_| {}).unwrap();
        assert!(draw_lacks(&mut terminal, &mut app, true).0);
    }

    /// The forms offer wireless on Linux and Windows hosts alone, but for a VM that has it on, as
    /// one brought from there: its edit form can turn it off.
    #[test]
    fn the_forms_offer_wireless_where_hosts_give_it() {
        for (os, on) in [
            (Os::Linux, false),
            (Os::Windows, false),
            (Os::Mac, false),
            (Os::Mac, true),
        ] {
            let mut row = vm_row("t");
            row.vm.as_mut().unwrap().config.wireless = on;
            let mut app = test_app(vec![row]);
            app.host.os = os;
            app.open_edit();
            let shown = os != Os::Mac || on;
            assert_eq!(form(&app).is_shown("wireless"), shown, "{os:?}, {on}");
            if !shown {
                continue;
            }
            assert_eq!(form(&app).toggle("wireless"), on);
            for _ in 0..form(&app).fields.len() {
                if form(&app).focused_key() == "wireless" {
                    break;
                }
                press(&mut app, [KeyCode::Down]);
            }
            press(&mut app, [KeyCode::Char(' ')]);
            let mut vm = vm_row("t").vm.unwrap();
            apply_edit(&mut vm, form(&app), None).unwrap();
            assert_eq!(vm.config.wireless, !on);
        }
    }

    /// The offer of the Bluetooth sharing service, and of AirDrop's with it, says what
    /// `reims-ctl set --wireless` does, whole in a small terminal, with its answers.
    #[test]
    fn the_sharing_offer_shows_whole_in_a_small_terminal() {
        for airdrop in [false, true] {
            let what = bluetooth_sharing::what(airdrop);
            let mut app = test_app(vec![vm_row("t")]);
            app.overlay = Some(sharing_offer("t".into(), what));
            let mut terminal =
                ratatui::Terminal::new(ratatui::backend::TestBackend::new(80, 24)).unwrap();
            terminal.draw(|f| app.draw(f)).unwrap();
            let buf = terminal.backend().buffer();
            // Inside the question's border: it is 76 columns wide, in the middle.
            let shown = text_of(buf, Rect::new(3, 0, 74, 24));
            let words: Vec<_> = what.split_whitespace().collect();
            assert!(shown.contains(&words.join(" ")), "{shown}");
            assert!(shown.contains(bluetooth_sharing::QUESTION), "{shown}");
            assert!(shown.contains("› Not now Install"), "{shown}");
        }
    }

    /// An app whose one VM, t, is on disk, on a host that gives it wireless but for the sharing
    /// service, which it lacks where `lacks`.
    fn app_without_sharing(env: &crate::testenv::Env, lacks: bool) -> App {
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vm = vm_row("t").vm.unwrap();
        vm.dir = dir.clone();
        vm.save().unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let mut app = App::with(LINUX);
        app.gpus = Some(Vec::new());
        app.host_wireless = HostWireless {
            check: |_, _| Ok(()),
            offers_service: if lacks { |_, _| true } else { |_, _| false },
            install_service: |_| bail!("a test installs nothing"),
        };
        app.reload().unwrap();
        app.table.select(Some(0));
        app
    }

    /// Whether the question about the sharing service is open.
    fn asks_of_sharing(app: &App) -> bool {
        matches!(&app.overlay, Some(Overlay::Confirm { title, .. })
            if title == bluetooth_sharing::QUESTION)
    }

    /// An edit that turns wireless on asks about the sharing service once it is saved, where the
    /// host lacks it alone; a yes has the run loop install it, a no does nothing, and a save that
    /// leaves wireless on asks no more.
    #[test]
    fn turning_wireless_on_offers_the_sharing_service_once() {
        let env = crate::testenv::Env::new("tui-sharing-edit");
        crate::testenv::no_host_tools(&env);
        let save = |app: &mut App, turn: bool| {
            app.open_edit();
            while turn && form(app).focused_key() != "wireless" {
                press(app, [KeyCode::Down]);
            }
            if turn {
                press(app, [KeyCode::Char(' ')]);
            }
            app.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        };
        for (lacks, yes) in [(false, false), (true, false), (true, true)] {
            let mut app = app_without_sharing(&env, lacks);
            save(&mut app, true);
            assert!(app.rows[0].vm.as_ref().unwrap().config.wireless);
            assert_eq!(asks_of_sharing(&app), lacks);
            if yes {
                press(&mut app, [KeyCode::Right]);
            }
            press(&mut app, [KeyCode::Enter]);
            assert_eq!(app.pending_sharing.take(), yes.then(|| "t".to_string()));
            app.overlay = None;
            save(&mut app, false);
            assert!(app.overlay.is_none());
        }
    }

    /// A new VM made with wireless on asks it too, once no other view is open.
    #[test]
    fn a_vm_made_with_wireless_offers_the_sharing_service() {
        let env = crate::testenv::Env::new("tui-sharing-create");
        for on in [true, false] {
            let mut app = app_without_sharing(&env, true);
            let mut f = Form::new("t", "create", vec![wireless_field(on, Os::Linux)]);
            f.busy = Some((1, "creating".into()));
            app.overlay = Some(Overlay::Form(FormKind::Create(Profile::Q35X86_64), f));
            press(&mut app, [KeyCode::Esc, KeyCode::Char('?')]);
            app.message(Msg::Done("t".into(), 1, Ok("created t".to_string().into())));
            assert!(matches!(app.overlay, Some(Overlay::Text { .. })));
            press(&mut app, [KeyCode::Esc]);
            assert_eq!(asks_of_sharing(&app), on);
        }
    }

    /// A yes to the sharing service leaves the interface's screen for the plain terminal, where the
    /// install's program asks for the password and has what is typed, and comes back to say how it
    /// went; Ctrl-C there ends that program alone. A shell that asks for a password stands in for
    /// the install and its sudo. The test runs itself again on a terminal of its own.
    #[cfg(unix)]
    #[test]
    fn the_sharing_service_is_installed_on_the_plain_terminal() {
        use std::io::{Read, Write};
        const CHILD: &str = "REIMS_CTL_TEST_SHARING_TERMINAL";
        if let Some(dir) = std::env::var_os(CHILD) {
            let ended = || -> Result<()> {
                let mut terminal = ratatui::try_init()?;
                let mut app = App::with(LINUX);
                app.host_wireless.install_service = |_| {
                    let asks = "printf 'stand-in-password:'; read -r p; [ \"$p\" = made-up ]";
                    let mut sh = std::process::Command::new("/bin/sh");
                    sh.args(["-c", asks]);
                    match crate::os::run_in_terminal(sh)?.success() {
                        true => Ok("stand-in-agreed".into()),
                        false => bail!("stand-in-refused"),
                    }
                };
                for _ in 0..2 {
                    app.quit = false;
                    let what = bluetooth_sharing::what(false);
                    app.overlay = Some(sharing_offer("t".into(), what));
                    terminal.clear()?;
                    app.run(&mut terminal)?;
                }
                app.hand_over()
            };
            let ended = format!("{:?}", ended());
            crate::os::restore_terminal();
            std::fs::write(PathBuf::from(dir).join("ended"), ended).unwrap();
            return;
        }
        let env = crate::testenv::Env::new("tui-sharing-terminal");
        let name = "tui::tests::the_sharing_service_is_installed_on_the_plain_terminal";
        let (mut child, mut keys) = on_a_terminal(name, CHILD, &env.root);
        let mut screen = keys.try_clone().unwrap();
        let (tx, shown) = channel();
        // Where the interface asks where the cursor is, the terminal answers, as each does.
        std::thread::spawn(move || {
            const ASKS: &[u8] = b"\x1b[6n";
            let mut some = [0; 4096];
            let mut unread = Vec::new();
            while let Ok(n @ 1..) = screen.read(&mut some) {
                unread.extend_from_slice(&some[..n]);
                while let Some(at) = unread.windows(ASKS.len()).position(|w| w == ASKS) {
                    unread.drain(..at + ASKS.len());
                    let _ = screen.write_all(b"\x1b[1;1R");
                }
                if tx.send(some[..n].to_vec()).is_err() {
                    break;
                }
            }
        });
        // Types `keys` once the terminal has shown `word`, and gives what it showed until then. The
        // interface draws no blanks, so it is one word.
        let mut said = String::new();
        let mut once = |word: &str, typed: &[u8]| -> String {
            while !said.contains(word) {
                match shown.recv_timeout(Duration::from_secs(30)) {
                    Ok(some) => said.push_str(&String::from_utf8_lossy(&some)),
                    Err(e) => panic!("no {word}: {e}: {said:?}"),
                }
            }
            keys.write_all(typed).unwrap();
            std::mem::take(&mut said)
        };
        const LEAVES: &str = "\x1b[?1049l";
        const COMES_BACK: &str = "\x1b[?1049h";
        for (typed, says) in [
            (&b"made-up\n"[..], "stand-in-agreed"),
            (b"\x03", "stand-in-refused"),
        ] {
            // Right, to Install, and Enter.
            once("trust.", b"\x1b[C\r");
            assert!(once("stand-in-password:", typed).contains(LEAVES));
            assert!(once(says, b"q").contains(COMES_BACK));
        }
        // Its end closes the terminal.
        let end = loop {
            if let Err(e) = shown.recv_timeout(Duration::from_secs(30)) {
                break e;
            }
        };
        if end == std::sync::mpsc::RecvTimeoutError::Timeout {
            child.kill().unwrap();
        }
        let status = child.wait().unwrap();
        let ended = std::fs::read_to_string(env.root.join("ended"));
        assert_eq!(ended.ok().as_deref(), Some("Ok(())"), "{status}");
        assert!(status.success(), "{status}");
    }

    /// A host whose sharing services are an older install's, of which the user put off none.
    const OLDER: HostServices = HostServices {
        asked: || Some("Older ones.".into()),
        put_off: || false,
        keep_put_off: || Ok(()),
        renew: || bail!("a test renews nothing"),
    };

    /// Whether the question about older services is open.
    fn asks_of_services(app: &App) -> bool {
        matches!(&app.overlay, Some(Overlay::Confirm { body, .. })
            if body == "Older ones.\n\nIf not now, B asks this again.")
    }

    /// The terminal interface asks about older services as it opens, whatever its VMs have on: Enter
    /// has the run loop renew them, and any other end of the question keeps them and that they were
    /// asked about. B asks again, for as long as they are older.
    #[test]
    fn older_services_are_asked_about_as_the_interface_opens() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static KEPT: AtomicUsize = AtomicUsize::new(0);
        let open = || {
            let mut app = test_app(Vec::new());
            app.host_services = HostServices {
                keep_put_off: || {
                    KEPT.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
                ..OLDER
            };
            app.look_at_services();
            assert!(asks_of_services(&app));
            app
        };
        let mut app = open();
        press(&mut app, [KeyCode::Enter]);
        assert!(app.pending_services && app.overlay.is_none());
        assert_eq!(KEPT.load(Ordering::Relaxed), 0);
        let ends = [
            vec![KeyCode::Left, KeyCode::Enter],
            vec![KeyCode::Esc],
            vec![KeyCode::Char('n')],
        ];
        for (before, keys) in ends.into_iter().enumerate() {
            let mut app = open();
            press(&mut app, keys);
            assert!(!app.pending_services && app.overlay.is_none());
            assert_eq!(KEPT.load(Ordering::Relaxed), before + 1);
            press(&mut app, [KeyCode::Char('B')]);
            assert!(asks_of_services(&app));
        }
        // Renewed meanwhile, as by an update in another terminal.
        let mut app = open();
        press(&mut app, [KeyCode::Esc]);
        app.host_services.asked = || None;
        press(&mut app, [KeyCode::Char('B')]);
        assert!(app.overlay.is_none() && !app.old_services);
    }

    /// Services the user put off before are not asked about again, but B does; this version's own
    /// neither are nor have the key. What is open as the interface opens comes first.
    #[test]
    fn services_put_off_or_not_older_are_not_asked_about() {
        let hints = |app: &App| key_hints(app.old_services).to_string();
        let mut app = test_app(Vec::new());
        app.host_services = HostServices {
            put_off: || true,
            ..OLDER
        };
        app.look_at_services();
        assert!(app.overlay.is_none() && hints(&app).contains("services"));
        press(&mut app, [KeyCode::Char('B')]);
        assert!(asks_of_services(&app));

        let mut app = test_app(Vec::new());
        app.host_services = HostServices {
            asked: || None,
            ..OLDER
        };
        app.look_at_services();
        press(&mut app, [KeyCode::Char('B')]);
        assert!(app.overlay.is_none() && !hints(&app).contains("services"));

        let mut app = test_app(Vec::new());
        app.host_services = OLDER;
        app.overlay = Some(help());
        app.look_at_services();
        assert!(matches!(app.overlay, Some(Overlay::Text { .. })));
        press(&mut app, [KeyCode::Esc]);
        assert!(asks_of_services(&app));
    }

    /// The window, which has a card of its own for older services, shares this App and never opens the
    /// question: none waits until the terminal interface looks for it.
    #[test]
    fn the_window_never_opens_the_terminals_question() {
        let mut app = test_app(vec![vm_row("t")]);
        app.host_services = OLDER;
        app.open_waiting();
        press(&mut app, [KeyCode::Char('?'), KeyCode::Esc]);
        app.message(Msg::Done("t".into(), 1, Ok("done".to_string().into())));
        assert!(app.overlay.is_none() && !app.old_services);
    }

    /// The edit form's extra QEMU args and extra environment refuse a backslash typed outside
    /// single quotes, which the shell's quoting would drop from a Windows path.
    #[test]
    fn the_edit_form_refuses_a_backslash_outside_single_quotes() {
        for (key, typed) in [
            ("extra_args", r"-qmp unix:D:\vms\fe.sock"),
            ("extra_env", r"VK_DRIVER_FILES=C:\icd\a.json"),
        ] {
            let mut app = test_app(vec![vm_row("t")]);
            app.open_edit();
            for _ in 0..form(&app).fields.len() {
                if form(&app).focused_key() == key {
                    break;
                }
                press(&mut app, [KeyCode::Down]);
            }
            press(&mut app, typed.chars().map(KeyCode::Char));
            assert_eq!(form(&app).text(key), typed);
            let mut vm = vm_row("t").vm.unwrap();
            let e = apply_edit(&mut vm, form(&app), None).unwrap_err();
            assert!(
                format!("{e:#}").contains("backslash outside single quotes"),
                "{key}: {e:#}"
            );
        }
    }

    /// A VM's edit form lists the host ports it forwards beyond SSH's, and saves the list typed:
    /// one added, one changed and one taken out. It refuses what `set --forward` refuses, in its
    /// words, and with the network off keeps them, unseen.
    #[test]
    fn the_edit_form_edits_the_forwards() {
        let forward = |s| crate::vm::Forward::parse(s).unwrap();
        let smb = forward("tcp:0.0.0.0:1445-:445");
        let mdns = forward("udp:127.0.0.1:5353-:5353");
        let mut row = vm_row("t");
        let n = &mut row.vm.as_mut().unwrap().config.network;
        n.ssh_port = Some(2222);
        n.forwards = vec![smb, mdns];
        let vm = row.vm.as_ref().unwrap().clone();
        let mut app = test_app(vec![row]);
        app.open_edit();
        assert_eq!(
            form(&app).text("forwards"),
            "tcp:0.0.0.0:1445-:445, udp:127.0.0.1:5353-:5353"
        );
        let saved = |app: &App| {
            let mut vm = vm.clone();
            apply_edit(&mut vm, form(app), None).map(|()| vm.config.network.forwards)
        };
        assert_eq!(saved(&app).unwrap(), [smb, mdns], "saved unchanged");
        for _ in 0..form(&app).fields.len() {
            if form(&app).focused_key() == "forwards" {
                break;
            }
            press(&mut app, [KeyCode::Down]);
        }
        let clear = |app: &mut App| {
            let typed = form(app).text("forwards").chars().count();
            press(app, vec![KeyCode::Backspace; typed]);
        };
        let web = forward("tcp:127.0.0.1:8080-:80");
        for (typed, want) in [
            (
                "tcp:0.0.0.0:1445-:445,udp:127.0.0.1:5353-:5353, 127.0.0.1:8080-:80",
                Ok(vec![smb, mdns, web]),
            ),
            (
                "tcp:0.0.0.0:1446-:445",
                Ok(vec![forward("tcp:0.0.0.0:1446-:445")]),
            ),
            ("", Ok(Vec::new())),
            (
                "tcp:0.0.0.0:2222-:22",
                Err("host port tcp:2222 is forwarded twice"),
            ),
            (
                "tcp:127.0.0.1:80-:80, tcp:0.0.0.0:80-:81",
                Err("host port tcp:80 is forwarded twice"),
            ),
            (
                "tcp:0.0.0.0:0-:22",
                Err("other ports: a forward's host port is 1 to 65535"),
            ),
            (
                "tcp:0.0.0.0:70000-:22",
                Err("other ports: a forward's host port, in"),
            ),
            (
                "tcp:10.0.2.2:6000-:22",
                Err("a forward binds 127.0.0.1 (this host only)"),
            ),
        ] {
            clear(&mut app);
            press(&mut app, typed.chars().map(KeyCode::Char));
            match (saved(&app), want) {
                (Ok(got), Ok(want)) => assert_eq!(got, want, "{typed}"),
                (Err(e), Err(want)) => {
                    let e = format!("{e:#}");
                    assert!(e.contains(want), "{typed}: {e}");
                }
                (got, want) => panic!("{typed}: {got:?}, not {want:?}"),
            }
        }
        // Bridged, a VM has no forwards of this computer's ports.
        press(&mut app, [KeyCode::Up, KeyCode::Up]);
        assert_eq!(form(&app).focused_key(), "bridged");
        press(&mut app, [KeyCode::Char('y')]);
        assert!(!form(&app).is_shown("forwards") && !form(&app).is_shown("ssh_port"));
        assert_eq!(saved(&app).unwrap(), [smb, mdns], "kept while bridged");
        press(&mut app, [KeyCode::Char('n')]);
        press(&mut app, [KeyCode::Up]);
        assert_eq!(form(&app).focused_key(), "network");
        press(&mut app, [KeyCode::Char('n')]);
        assert!(!form(&app).is_shown("forwards") && !form(&app).is_shown("bridged"));
        assert_eq!(
            saved(&app).unwrap(),
            [smb, mdns],
            "kept with the network off"
        );
    }

    /// The edit form shows a VM's saved QEMU args and environment so that saving it unchanged
    /// keeps them: a word with a backslash, or with quotes of both kinds, shows between single
    /// quotes, which the form reads back as written.
    #[test]
    fn the_edit_form_keeps_saved_words_with_backslashes() {
        let args = [r"unix:D:\vms\fe.sock", r#"it's "x""#, "a b", r"\\srv\share"];
        let mut row = vm_row("t");
        let c = &mut row.vm.as_mut().unwrap().config;
        c.extra_args = args.map(String::from).to_vec();
        c.extra_env = [("VK_DRIVER_FILES".to_string(), r"C:\icd\a.json".to_string())].into();
        let mut app = test_app(vec![row]);
        app.open_edit();
        let mut vm = vm_row("t").vm.unwrap();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.extra_args, args);
        let driver = vm.config.extra_env.get("VK_DRIVER_FILES");
        assert_eq!(driver.map(String::as_str), Some(r"C:\icd\a.json"));
    }

    /// A VM's edit form offers its disk's controller as its next start has it, and saves the one
    /// picked where it differs: a VM whose settings name none, made before NVMe was the default,
    /// shows NVMe, which the start moves it to, with no installer attached, and SATA with one,
    /// and keeps naming none unless another is picked; SATA picked is saved.
    #[test]
    fn the_edit_form_picks_a_vms_disk_controller() {
        let mut nvme = vm_row("n");
        let q = nvme.vm.as_mut().unwrap().config.q35.as_mut().unwrap();
        q.disk_controller = Some(DiskController::Nvme);
        let mut installer = vm_row("i");
        let q = installer.vm.as_mut().unwrap().config.q35.as_mut().unwrap();
        q.installer = Some("/isos/BaseSystem.img".into());
        let mut app = test_app(vec![vm_row("t"), nvme, installer]);
        app.table.select(Some(1));
        app.open_edit();
        assert_eq!(form(&app).choice("disk_controller"), "nvme");
        // With its installer attached, it shows SATA, and an edit keeps it naming none.
        app.overlay = None;
        app.table.select(Some(2));
        app.open_edit();
        assert_eq!(form(&app).choice("disk_controller"), "ahci");
        let mut vm = app.selected_vm().unwrap();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.q35.unwrap().disk_controller, None);
        // With none, it shows NVMe, and an edit keeps it naming none.
        app.overlay = None;
        app.table.select(Some(0));
        app.open_edit();
        assert_eq!(form(&app).choice("disk_controller"), "nvme");
        let mut vm = vm_row("t").vm.unwrap();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.q35.unwrap().disk_controller, None);
        for _ in 0..form(&app).fields.len() {
            if form(&app).focused_key() == "disk_controller" {
                break;
            }
            press(&mut app, [KeyCode::Down]);
        }
        // virtio is the next, then SATA, each saved as picked.
        press(&mut app, [KeyCode::Right]);
        assert_eq!(form(&app).choice("disk_controller"), "virtio");
        let mut vm = vm_row("t").vm.unwrap();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(
            vm.config.q35.unwrap().disk_controller,
            Some(DiskController::Virtio)
        );
        press(&mut app, [KeyCode::Right]);
        assert_eq!(form(&app).choice("disk_controller"), "ahci");
        let mut vm = vm_row("t").vm.unwrap();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(
            vm.config.q35.unwrap().disk_controller,
            Some(DiskController::Ahci)
        );
        // NVMe again names none still: the start moves it.
        press(&mut app, [KeyCode::Right]);
        assert_eq!(form(&app).choice("disk_controller"), "nvme");
        let mut vm = vm_row("t").vm.unwrap();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.q35.unwrap().disk_controller, None);
    }

    /// A VM's edit form shows its refresh rate, auto where it has none, and saves what is typed
    /// there: a number of hertz, or auto for none; 0 is refused with the rate's own message.
    #[test]
    fn the_edit_form_takes_a_refresh_rate() {
        let mut row = vm_row("t");
        let c = &mut row.vm.as_mut().unwrap().config;
        c.graphics = None;
        c.display.refresh_rate = Some(59.94);
        let mut app = test_app(vec![row]);
        app.open_edit();
        assert_eq!(form(&app).text("refresh_rate"), "59.94");
        let mut vm = app.rows[0].vm.as_ref().unwrap().clone();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.display.refresh_rate, Some(59.94));
        let mut typed = |rate: &str| {
            let Some(Overlay::Form(_, f)) = &mut app.overlay else {
                unreachable!()
            };
            let field = (f.fields.iter_mut()).find(|f| f.key == "refresh_rate");
            if let Some(form::Value::Text { text, .. }) = field.map(|f| &mut f.value) {
                *text = rate.into();
            }
            apply_edit(&mut vm, form(&app), None).map(|()| vm.config.display.refresh_rate)
        };
        assert_eq!(typed("120").unwrap(), Some(120.0));
        assert_eq!(typed("auto").unwrap(), None);
        let e = typed("0").unwrap_err().to_string();
        assert!(e.contains("a refresh rate is 1 to 1000 Hz, not 0"), "{e}");
    }

    #[test]
    fn clipboard_retry_applies_even_when_the_saved_value_is_unchanged() {
        let mut app = test_app(vec![vm_row("t")]);
        assert!(app.apply_sharing("t", true, || bail!("QMP busy")).is_err());
        let mut retried = false;
        app.apply_sharing("t", false, || {
            retried = true;
            Ok(())
        })
        .unwrap();
        assert!(retried);
        app.apply_sharing("t", false, || bail!("already applied"))
            .unwrap();
    }

    #[test]
    fn clipboard_can_be_disabled_in_the_shared_settings_form() {
        let mut app = test_app(vec![vm_row("t")]);
        app.open_edit();
        let mut vm = app.rows[0].vm.as_ref().unwrap().clone();
        let Some(Overlay::Form(_, f)) = &mut app.overlay else {
            unreachable!()
        };
        f.choose("clipboard", "no");
        apply_edit(&mut vm, f, None).unwrap();
        assert!(!vm.config.clipboard);
    }

    /// A VM's edit form shows the resolution and borderless on reims-vgpu, and hides them on
    /// VMware SVGA, whose settings keep them as they were.
    #[test]
    fn the_edit_form_shows_reims_vgpu_its_display_settings() {
        let mut row = vm_row("t");
        let c = &mut row.vm.as_mut().unwrap().config;
        c.graphics = None;
        c.display.resolution = "3840x2160".into();
        let mut app = test_app(vec![row]);
        app.open_edit();
        assert_eq!(form(&app).choice("graphics"), "reims-vgpu");
        assert!(form(&app).is_shown("clipboard"));
        assert!(form(&app).toggle("clipboard"));
        assert!(form(&app).is_shown("borderless") && form(&app).is_shown("resolution"));
        assert!(form(&app).is_shown("refresh_rate"));
        assert_eq!(form(&app).text("refresh_rate"), "auto");
        let mut vm = app.rows[0].vm.as_ref().unwrap().clone();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.graphics, Some(Graphics::ReimsVgpu));
        assert_eq!(vm.config.display.refresh_rate, None, "auto keeps none");
        for _ in 0..form(&app).fields.len() {
            if form(&app).focused_key() == "graphics" {
                break;
            }
            press(&mut app, [KeyCode::Down]);
        }
        press(&mut app, [KeyCode::Right]);
        assert_eq!(form(&app).choice("graphics"), "vmware-svga");
        assert!(!form(&app).is_shown("clipboard"));
        assert!(!form(&app).is_shown("borderless") && !form(&app).is_shown("resolution"));
        vm.config.display.resolution = "1280x720".into();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.graphics, Some(Graphics::VmwareSvga));
        assert_eq!(
            vm.config.display.resolution, "1280x720",
            "a hidden field changes nothing"
        );
    }

    /// The webcam's choices are off, the first one free, and each of the host's cameras by its
    /// name, with its port where two are alike; one the VM is pinned to that is not plugged in
    /// stays, and stays chosen.
    #[test]
    fn the_webcam_field_lists_the_hosts_cameras() {
        let camera = |port: &str, id: (u16, u16), name: &str, kind| usb::HostDevice {
            vendor: id.0,
            product: id.1,
            port: port.into(),
            bus: 1,
            address: 2,
            name: name.into(),
            kinds: vec![kind],
            #[cfg(not(windows))]
            held: false,
            #[cfg(not(windows))]
            serial: None,
            #[cfg(windows)]
            openable: true,
            holds: None,
        };
        let devices = [
            camera("1-1", (0x1050, 0x0407), "YubiKey", "keyboard"),
            camera("1-4", (0x5986, 0x1193), "FHD Camera", "camera"),
            camera("3-1", (0x046d, 0x0825), "Desk Webcam", "camera"),
            camera("3-2", (0x046d, 0x0825), "Desk Webcam", "camera"),
        ];
        let shown = |w: &str| {
            // The camera at 1-4 is among the VM's USB devices.
            let given = [usb::choice_of(&devices[1], &devices)];
            let f = webcam_field(&Webcam::parse(w).unwrap(), &given, &devices);
            assert_eq!(f.refused.len(), 1, "{:?}", f.refused);
            let f = Form::new("t", "save", vec![f]);
            assert_eq!(f.choice("webcam"), w);
            match &f.fields[0].value {
                form::Value::Choice { options, .. } => options.clone(),
                _ => unreachable!(),
            }
        };
        let of_host = opts(&[
            ("off", "Off"),
            ("default", "The first one free"),
            ("5986:1193", "FHD Camera"),
            ("046d:0825@3-1", "Desk Webcam (port 3-1)"),
            ("046d:0825@3-2", "Desk Webcam (port 3-2)"),
        ]);
        assert_eq!(shown("off"), of_host);
        assert_eq!(shown("5986:1193"), of_host);
        let mut absent = of_host.clone();
        absent.extend(opts(&[("0c45:6366", "0c45:6366, not plugged in")]));
        assert_eq!(shown("0c45:6366"), absent);
    }

    /// An arm64 VM's edit form has what `reims-ctl set` takes for one: no graphics, disk
    /// controller, installer or boot selection, a GPU where the host lets it pick one, Audio under
    /// KVM and HVF, where the VM has sound, and Wireless on Linux. A save changes what was edited
    /// and keeps the rest, Audio where the form does not show it too.
    #[test]
    fn an_arm64_vm_s_edit_form_has_what_an_arm64_vm_has() {
        let mut arm = vm_row("a");
        let c = &mut arm.vm.as_mut().unwrap().config;
        c.profile = Profile::VmappleArm64;
        c.q35 = None;
        c.vmapple = Some(crate::vm::Vmapple {
            aux: "aux.img".into(),
            ecid: 0x9e35_f01e_dc0c_5536,
            serial: None,
            sip_off: false,
        });
        c.audio.enabled = true;
        c.network.ssh_port = Some(2222);
        c.extra_args = vec!["-snapshot".into()];
        let mut app = test_app(vec![arm]);
        let vm = app.rows[0].vm.clone().unwrap();
        let host = |os, arch| Host { os, arch };
        for (host, gpu, audio, wireless) in [
            (host(Os::Mac, Arch::Aarch64), false, true, false),
            (host(Os::Linux, Arch::Aarch64), true, true, true),
            (host(Os::Linux, Arch::X86_64), true, false, true),
        ] {
            app.host = host;
            app.overlay = None;
            app.open_edit();
            let f = form(&app);
            let keys: Vec<_> = f.fields.iter().map(|f| f.key).collect();
            let all = [
                "cores",
                "memory",
                "displays",
                "resolution",
                "borderless",
                "clipboard",
                "refresh_rate",
                "gpu",
                "audio",
                "audio_input",
                "audio_output",
                "webcam",
                "logs",
                "log_level",
                "network",
                "bridged",
                "ssh_port",
                "forwards",
                "stop_timeout",
                "serial",
                "wireless",
                "extra_args",
                "extra_env",
            ];
            let want = all.into_iter().filter(|k| match *k {
                "gpu" => gpu,
                "audio" | "audio_input" | "audio_output" => audio,
                "wireless" => wireless,
                "webcam" | "bridged" => host.os == Os::Linux,
                _ => true,
            });
            assert_eq!(keys, want.collect::<Vec<_>>(), "{host:?}");
            assert!(f.is_shown("displays") && f.is_shown("resolution"));
            // The Microphone and Speaker rows show only with Audio on (the VM has it on). The
            // audio choice's ids are "on"/"silent"/"off", so a rename of them would hide the rows,
            // as one did; this checks what is shown, not only that the fields are present.
            assert_eq!(f.is_shown("audio_input"), audio, "{host:?}");
            assert_eq!(f.is_shown("audio_output"), audio, "{host:?}");
            let mut saved = vm.clone();
            apply_edit(&mut saved, f, None).unwrap();
            assert_eq!(saved.config, vm.config, "{host:?}");
        }
        // Audio off or silent hides the two rows; on shows them; a pick on them is saved.
        app.host = host(Os::Mac, Arch::Aarch64);
        app.overlay = None;
        app.open_edit();
        let mut af = form(&app).clone();
        for v in ["off", "silent"] {
            af.choose("audio", v);
            assert!(
                !af.is_shown("audio_input") && !af.is_shown("audio_output"),
                "audio {v}"
            );
        }
        af.choose("audio", "on");
        assert!(af.is_shown("audio_input") && af.is_shown("audio_output"));
        af.choose("audio_input", "off");
        let mut saved = vm.clone();
        apply_edit(&mut saved, &af, None).unwrap();
        assert_eq!(saved.config.audio.input, crate::vm::AudioStream::Off);
        for _ in 0..form(&app).fields.len() {
            if form(&app).focused_key() == "displays" {
                break;
            }
            press(&mut app, [KeyCode::Down]);
        }
        press(&mut app, [KeyCode::Right]);
        let mut saved = vm.clone();
        apply_edit(&mut saved, form(&app), None).unwrap();
        assert_eq!(saved.config.display.count, 2);
        // The serial number, none of its own so far, is the one typed.
        for _ in 0..form(&app).fields.len() {
            if form(&app).focused_key() == "serial" {
                break;
            }
            press(&mut app, [KeyCode::Down]);
        }
        press(&mut app, "MYMAC01".chars().map(KeyCode::Char));
        let mut saved = vm.clone();
        apply_edit(&mut saved, form(&app), None).unwrap();
        let serial = saved.config.vmapple.unwrap().serial;
        assert_eq!(serial.as_deref(), Some("MYMAC01"));
    }

    /// The microphone and speaker fields offer Off and System default, then each host device by
    /// the name a person knows it by; a pinned device the host no longer lists is kept, marked; and
    /// a host that can't pin offers only Off and System default.
    #[test]
    fn the_audio_fields_list_the_host_devices_by_their_descriptions() {
        use crate::os::PinnableDevice;
        use crate::vm::AudioStream;
        let dev = |name: &str, description: &str| PinnableDevice {
            name: name.into(),
            description: description.into(),
        };
        let devices = [
            dev("alsa_input.pci.analog", "Built-in Audio Analog Stereo"),
            dev("usb_mic", ""),
        ];
        let options = |f: &Field| match &f.value {
            crate::form::Value::Choice { options, .. } => options.clone(),
            _ => panic!("not a choice"),
        };

        // A pinning host: Off, System default, then each device by its description, the name
        // stored as the value; a device without a description falls back to its name.
        let pinned = AudioStream::Device("alsa_input.pci.analog".into());
        let f = audio_stream_field(
            "audio_input",
            "Microphone",
            &pinned,
            &devices,
            true,
            true,
            "h",
        );
        assert_eq!(
            options(&f),
            opts(&[
                ("off", "Off"),
                ("default", "System default"),
                ("alsa_input.pci.analog", "Built-in Audio Analog Stereo"),
                ("usb_mic", "usb_mic"),
            ])
        );

        // Two devices of one model share a description: each gets its technical name added, so the
        // person can tell them apart.
        let twins = [
            dev("alsa_input.usb-a", "USB Microphone"),
            dev("alsa_input.usb-b", "USB Microphone"),
        ];
        let f = audio_stream_field(
            "audio_input",
            "Microphone",
            &AudioStream::Default,
            &twins,
            true,
            true,
            "h",
        );
        assert_eq!(
            options(&f),
            opts(&[
                ("off", "Off"),
                ("default", "System default"),
                ("alsa_input.usb-a", "USB Microphone (alsa_input.usb-a)"),
                ("alsa_input.usb-b", "USB Microphone (alsa_input.usb-b)"),
            ])
        );

        // A pinned device the host lists but no longer has is kept at the end, marked not
        // connected.
        let gone = AudioStream::Device("unplugged_mic".into());
        let f = audio_stream_field(
            "audio_input",
            "Microphone",
            &gone,
            &devices,
            true,
            true,
            "h",
        );
        assert_eq!(
            options(&f).last().unwrap(),
            &(
                "unplugged_mic".to_string(),
                "unplugged_mic (not connected)".to_string()
            )
        );

        // Where the host's devices can't be listed (no pactl, can_list false), a pin is marked not
        // checked rather than not connected: it is not known to be absent.
        let f = audio_stream_field("audio_input", "Microphone", &gone, &[], true, false, "h");
        assert_eq!(
            options(&f).last().unwrap(),
            &(
                "unplugged_mic".to_string(),
                "unplugged_mic (not checked here; install pactl to list the host's devices)"
                    .to_string()
            )
        );

        // A host that can't pin offers only Off and System default.
        let f = audio_stream_field(
            "audio_input",
            "Microphone",
            &AudioStream::Default,
            &[],
            false,
            false,
            "h",
        );
        assert_eq!(
            options(&f),
            opts(&[("off", "Off"), ("default", "System default")])
        );

        // But a saved device on such a host is shown, marked, so the person sees what is set.
        let f = audio_stream_field("audio_output", "Speaker", &gone, &[], false, false, "h");
        assert_eq!(
            options(&f).last().unwrap(),
            &(
                "unplugged_mic".to_string(),
                "unplugged_mic (this host can't pin a device)".to_string()
            )
        );
    }

    /// A VM's edit form shows reims-vgpu's displays, 1 to 4, and saves the one chosen; on
    /// VMware SVGA, which has one display, it hides them, and the count stays as it was.
    #[test]
    fn the_edit_form_sets_reims_vgpu_s_displays() {
        let mut row = vm_row("t");
        let c = &mut row.vm.as_mut().unwrap().config;
        c.graphics = None;
        c.display.count = 2;
        let mut app = test_app(vec![row]);
        app.open_edit();
        assert!(form(&app).is_shown("displays"));
        assert_eq!(form(&app).choice("displays"), "2");
        let focus = |app: &mut App, key: &str| {
            for _ in 0..form(app).fields.len() {
                if form(app).focused_key() == key {
                    return;
                }
                press(app, [KeyCode::Down]);
            }
            panic!("no field {key}");
        };
        focus(&mut app, "displays");
        press(&mut app, [KeyCode::Right]);
        assert_eq!(form(&app).choice("displays"), "3");
        let mut vm = app.rows[0].vm.as_ref().unwrap().clone();
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.display.count, 3);
        press(&mut app, [KeyCode::Right]);
        press(&mut app, [KeyCode::Right]);
        assert_eq!(form(&app).choice("displays"), "1");
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.display.count, 1);
        focus(&mut app, "graphics");
        press(&mut app, [KeyCode::Right]);
        assert_eq!(form(&app).choice("graphics"), "vmware-svga");
        assert!(!form(&app).is_shown("displays"));
        vm.config.display.count = 2;
        apply_edit(&mut vm, form(&app), None).unwrap();
        assert_eq!(vm.config.graphics, Some(Graphics::VmwareSvga));
        assert_eq!(vm.config.display.count, 2, "a hidden field changes nothing");
    }

    #[test]
    fn ctrl_with_enter_or_a_right_click_opens_the_menu_of_everything() {
        let mut app = test_app(vec![vm_row("alpha"), vm_row("beta")]);
        app.rows[0].pid = Some(1);
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 30)).unwrap();
        let mut draw = |app: &mut App| {
            terminal.draw(|f| app.draw(f)).unwrap();
            terminal.backend().buffer().clone()
        };
        let screen = draw(&mut app);
        let beta = find(&screen, app.list_rows, "beta").unwrap();

        // Ctrl-Enter: a running VM's menu holds Start too, shown chosen, and Delete, whose key
        // says why it cannot be done now and closes the menu.
        app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::CONTROL));
        assert!(matches!(&app.overlay, Some(Overlay::Menu { vm, all: true, .. }) if vm == "alpha"));
        let screen = draw(&mut app);
        let start = find(&screen, app.menu_area, "Start").unwrap();
        assert_eq!(screen[start].bg, Color::Cyan);
        app.key(KeyEvent::from(KeyCode::Char('d')));
        assert!(app.overlay.is_none());
        let said = app.status.as_ref().map(|s| s.0.as_str());
        assert_eq!(said, Some("alpha is running: stop it first"));

        // A Ctrl right click: a stopped VM's menu holds a running VM's items too. A right click
        // without Ctrl, on the same VM, opens its menu of what can be done now.
        let mut ctrl_click = mouse(MouseEventKind::Down(MouseButton::Right), beta);
        ctrl_click.modifiers = KeyModifiers::CONTROL;
        app.mouse(ctrl_click);
        assert!(matches!(&app.overlay, Some(Overlay::Menu { vm, all: true, .. }) if vm == "beta"));
        let screen = draw(&mut app);
        assert!(find(&screen, app.menu_area, "View screen in terminal").is_some());
        app.mouse(mouse(MouseEventKind::Down(MouseButton::Right), beta));
        assert!(matches!(&app.overlay, Some(Overlay::Menu { vm, all: false, .. }) if vm == "beta"));
        let screen = draw(&mut app);
        assert_eq!(
            find(&screen, app.menu_area, "View screen in terminal"),
            None
        );
    }

    /// A command that would be refused for what is known already is not in the menu of what can be
    /// done now, and its key says why: a suspended VM's settings stay as they are, and its snapshots
    /// wait; one that never ran has no logs; and a VM that reims-ctl works on is left alone.
    #[test]
    fn what_would_be_refused_is_not_offered() {
        use VmCommand as C;
        let env = crate::testenv::Env::new("tui-blocked");
        let mut row = vm_row("alpha");
        row.dir = env.root.join("alpha");
        if let Ok(vm) = &mut row.vm {
            vm.dir.clone_from(&row.dir);
        }
        std::fs::create_dir_all(row.dir.join("logs")).unwrap();
        let mut app = test_app(vec![row]);
        let blocked = |app: &App, of: &[C]| -> Vec<bool> {
            let items = app.menu_items("alpha", false);
            of.iter()
                .map(|c| {
                    let why = app.blocked(&app.rows[0], *c);
                    let listed = items.iter().any(|(i, _)| i == c);
                    assert!(why.is_none() || !listed, "{c:?}: {why:?}");
                    why.is_some()
                })
                .collect()
        };
        assert_eq!(blocked(&app, &[C::ViewLogs, C::Edit]), [true, false]);
        let vm = app.rows[0].vm.clone().unwrap();
        std::fs::write(vm.qemu_log(), "").unwrap();
        assert_eq!(blocked(&app, &[C::ViewLogs]), [false]);
        assert_eq!(app.snapshots_wait("alpha"), None);

        std::fs::create_dir_all(vm.dir.join("suspended")).unwrap();
        let settings = [C::Edit, C::ToggleLogs, C::UpdateOpencore];
        assert_eq!(blocked(&app, &settings), [true; 3]);
        assert_eq!(blocked(&app, &[C::Start, C::Delete]), [false; 2]);
        app.command(C::Edit);
        assert!(app.overlay.is_none());
        let said = app.status.clone().unwrap().0;
        assert!(said.starts_with("alpha is suspended"), "{said}");
        let wait = app.snapshots_wait("alpha").unwrap();
        assert!(wait.starts_with("alpha is suspended"), "{wait}");
        std::fs::remove_dir(vm.dir.join("suspended")).unwrap();

        app.activity.insert("alpha".into(), "starting".into());
        assert_eq!(blocked(&app, &[C::Delete, C::Edit]), [true, false]);
        app.command(C::Delete);
        assert!(app.overlay.is_none());
        let said = app.status.clone().unwrap().0;
        assert_eq!(said, "alpha is busy: starting");
        assert_eq!(app.snapshots_wait("alpha"), Some(said));
    }

    /// A VM that starts can be stopped, once: at once and unasked while no guest runs, and by a
    /// power-off, which is asked about first, once its QEMU runs. What the start says after that is
    /// not told of the VM.
    #[test]
    fn a_vm_that_starts_can_be_stopped() {
        use VmCommand as C;
        let env = crate::testenv::Env::new("tui-stop-starting");
        let mut row = vm_row("alpha");
        row.dir = env.root.join("alpha");
        if let Ok(vm) = &mut row.vm {
            vm.dir.clone_from(&row.dir);
        }
        std::fs::create_dir_all(&row.dir).unwrap();
        let vm = row.vm.clone().unwrap();
        let mut app = test_app(vec![row]);
        let starts = |app: &mut App| {
            let off = Arc::new(AtomicBool::new(false));
            app.activity.insert("alpha".into(), "starting".into());
            app.starting.insert("alpha".into(), off.clone());
            off
        };
        let off = starts(&mut app);
        let first = |app: &App| app.menu_items("alpha", false)[0].0;
        assert_eq!(first(&app), C::Stop);
        app.command(C::Stop);
        assert!(off.load(Ordering::SeqCst));
        assert!(app.overlay.is_none());
        assert_eq!(app.activity["alpha"], "stopping");
        // The start says its steps until it ends.
        app.message(Msg::Progress("alpha".into(), 0, "a step".into()));
        assert_eq!(app.activity["alpha"], "stopping");
        assert_ne!(first(&app), C::Stop);

        let off = starts(&mut app);
        let mut qemu = crate::runtime::test_qemu(&vm.pidfile());
        app.command(C::Stop);
        assert!(!off.load(Ordering::SeqCst));
        let Some(Overlay::Confirm { title, body, .. }) = &app.overlay else {
            panic!("it did not ask");
        };
        assert_eq!(title, "Power off alpha?");
        assert_eq!(body, NOT_UP);
        app.spawned = 7;
        app.act(Action::ForceStop("alpha".into()));
        assert!(off.load(Ordering::SeqCst));
        assert_eq!(app.activity["alpha"], "powering off");
        app.status = None;
        app.message(Msg::Done(
            "alpha".into(),
            7,
            Ok("it started".to_string().into()),
        ));
        app.message(Msg::Progress("alpha".into(), 7, "a step".into()));
        assert_eq!(app.activity["alpha"], "powering off");
        assert!(app.status.is_none());
        let _ = qemu.kill();
        let _ = qemu.wait();
    }

    /// A stop of a VM whose macOS is not up yet asks whether to power it off, as nothing in it could
    /// shut it down.
    #[test]
    fn a_stop_before_macos_is_up_asks_to_power_off() {
        let mut app = test_app(vec![vm_row("alpha")]);
        let said = Said {
            not_up: true,
            ..Said::stating("alpha: macOS isn't up yet".into(), "alpha", Some(1))
        };
        app.done("alpha", said);
        let Some(Overlay::Confirm { body, options, .. }) = &app.overlay else {
            panic!("it did not ask");
        };
        assert_eq!(body, NOT_UP);
        assert!(matches!(&options[1].1, Action::ForceStop(n) if n == "alpha"));
    }

    /// A VM whose folder holds another's files is offered no delete of them.
    #[test]
    fn a_folder_with_another_vms_files_is_not_offered_to_go() {
        let env = crate::testenv::Env::new("tui-shared");
        let mut rows = vec![vm_row("alpha"), vm_row("beta")];
        for r in &mut rows {
            r.dir = env.root.join(&r.name);
            let vm = r.vm.as_mut().unwrap();
            vm.dir.clone_from(&r.dir);
            std::fs::create_dir_all(&r.dir).unwrap();
        }
        let disk = rows[0].dir.join("beta.qcow2");
        std::fs::write(&disk, "").unwrap();
        rows[1].vm.as_mut().unwrap().config.disk = disk;
        for r in &rows {
            r.vm.as_ref().unwrap().save().unwrap();
            Registry::change(&mut |_| {}, |reg| reg.add(&r.name, &r.dir)).unwrap();
        }
        let mut app = test_app(rows);
        for (name, answers) in [("alpha", 2), ("beta", 3)] {
            app.menu_command(name, VmCommand::Delete);
            let Some(Overlay::Confirm { options, body, .. }) = app.overlay.take() else {
                panic!("{name}: no question");
            };
            assert_eq!(options.len(), answers, "{body}");
            assert_eq!(body.contains("is beta's"), name == "alpha", "{body}");
        }
    }

    /// The selected VM stays selected as `reims-ctl rename` gives it another name, which moves it in
    /// the list: a key pressed next goes to it, not to the VM that has its place.
    #[test]
    fn a_vm_renamed_elsewhere_stays_selected() {
        let env = crate::testenv::Env::new("tui-renamed");
        for name in ["alpha", "beta", "gamma"] {
            let mut vm = vm_row(name).vm.unwrap();
            vm.dir = env.root.join(name);
            std::fs::create_dir_all(&vm.dir).unwrap();
            vm.save().unwrap();
            Registry::change(&mut |_| {}, |r| r.add(name, &vm.dir)).unwrap();
        }
        let mut app = test_app(Vec::new());
        app.reload().unwrap();
        app.table.select(Some(0));
        crate::rename::rename("alpha", "zeta").unwrap();
        app.reload().unwrap();
        assert_eq!(app.selected_name().as_deref(), Some("zeta"));
        assert_eq!(app.table.selected(), Some(2));
    }

    #[test]
    fn a_right_click_or_enter_opens_a_vms_menu_whose_items_do_their_commands() {
        let mut app = test_app(vec![vm_row("alpha"), vm_row("beta")]);
        // A running VM's menu has no OpenCore image item.
        app.rows[1].pid = Some(1);
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 30)).unwrap();
        let mut draw = |app: &mut App| {
            terminal.draw(|f| app.draw(f)).unwrap();
            terminal.backend().buffer().clone()
        };
        let screen = draw(&mut app);
        let list = app.list_rows;

        // A right click selects the VM and opens its menu below the cell clicked, each item
        // with its key at its right.
        let beta = find(&screen, list, "beta").unwrap();
        app.mouse(mouse(MouseEventKind::Down(MouseButton::Right), beta));
        assert!(matches!(&app.overlay, Some(Overlay::Menu { vm, .. }) if vm == "beta"));
        assert_eq!(app.selected_name().as_deref(), Some("beta"));
        let screen = draw(&mut app);
        let menu = app.menu_area;
        assert_eq!((menu.x, menu.y), (beta.x, beta.y + 1));
        assert_eq!(find(&screen, menu, "Make a new OpenCore"), None);
        let edit = find(&screen, menu, "Edit settings…").unwrap();
        assert_eq!(screen[(menu.right() - 3, edit.y)].symbol(), "e");

        // A click outside closes it; the wheel moves up the list.
        app.mouse(mouse(
            MouseEventKind::Down(MouseButton::Left),
            Position::new(0, 0),
        ));
        assert!(app.overlay.is_none());
        app.mouse(mouse(MouseEventKind::ScrollUp, beta));
        assert_eq!(app.selected_name().as_deref(), Some("alpha"));

        // Enter opens the selected VM's menu below its name. Power off is a running VM's: its
        // key leaves the menu open, and Esc closes it.
        app.key(KeyEvent::from(KeyCode::Enter));
        let screen = draw(&mut app);
        let alpha = find(&screen, list, "alpha").unwrap();
        assert_eq!((app.menu_area.x, app.menu_area.y), (alpha.x, alpha.y + 1));
        assert!(find(&screen, app.menu_area, "Make a new OpenCore image…").is_some());
        app.key(KeyEvent::from(KeyCode::Char('K')));
        assert!(matches!(&app.overlay, Some(Overlay::Menu { vm, .. }) if vm == "alpha"));
        app.key(KeyEvent::from(KeyCode::Esc));
        assert!(app.overlay.is_none());

        // Once the VM runs, Start leaves its menu, and Enter does the item shown chosen instead.
        app.key(KeyEvent::from(KeyCode::Enter));
        app.rows[0].pid = Some(1);
        let screen = draw(&mut app);
        let view = find(&screen, app.menu_area, "View screen in terminal").unwrap();
        assert_eq!(screen[view].bg, Color::Cyan);
        app.key(KeyEvent::from(KeyCode::Enter));
        assert!(app.overlay.is_none() && app.pending_view.is_some());

        // A click on an item does it, to the VM the menu is of.
        app.mouse(mouse(MouseEventKind::Down(MouseButton::Right), beta));
        let screen = draw(&mut app);
        let edit = find(&screen, app.menu_area, "Edit settings…").unwrap();
        app.table.select(Some(0));
        app.mouse(mouse(MouseEventKind::Down(MouseButton::Left), edit));
        assert!(matches!(&app.overlay, Some(Overlay::Form(FormKind::Edit(n), _)) if n == "beta"));
        assert_eq!(app.selected_name().as_deref(), Some("beta"));
        // So does its key.
        app.overlay = None;
        app.key(KeyEvent::from(KeyCode::Enter));
        app.key(KeyEvent::from(KeyCode::Char('e')));
        assert!(matches!(&app.overlay, Some(Overlay::Form(FormKind::Edit(n), _)) if n == "beta"));
    }

    #[test]
    fn a_menu_near_the_screens_edges_stays_on_the_screen() {
        let items = [
            (VmCommand::Start, "Start VM"),
            (VmCommand::Edit, "Edit settings…"),
            (VmCommand::Delete, "Delete…"),
        ];
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(40, 12)).unwrap();
        let mut at = |p: Position| {
            let mut r = Rect::default();
            terminal
                .draw(|f| {
                    let area = f.area();
                    r = draw_menu(f, area, "t", &items, VmCommand::Start, p);
                })
                .unwrap();
            r
        };
        // Below the cell, from it.
        assert_eq!(at(Position::new(2, 1)), Rect::new(2, 2, 22, 5));
        // Above it where there is no room below, and left where there is none to the right.
        assert_eq!(at(Position::new(35, 10)), Rect::new(18, 5, 22, 5));
        // Up where the cell is below the screen, as when the terminal shrinks.
        assert_eq!(at(Position::new(35, 20)), Rect::new(18, 7, 22, 5));
    }

    /// The chosen answer of a question and the chosen item of a menu show in their text, which a
    /// terminal without colours (NO_COLOR) shows too: one `›`, before the chosen one.
    #[test]
    fn the_chosen_answer_and_menu_item_are_marked_without_colours() {
        let mut app = test_app(vec![vm_row("alpha")]);
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 30)).unwrap();
        let mut marked = |app: &mut App, all: &[&str]| -> Vec<String> {
            terminal.draw(|f| app.draw(f)).unwrap();
            let buf = terminal.backend().buffer();
            (all.iter())
                .filter(|s| find(buf, buf.area, &format!("› {s} ")).is_some())
                .map(|s| s.to_string())
                .collect()
        };
        let answers = [
            "Cancel",
            "Delete it and its files",
            "Delete it, keep its files",
        ];
        press(&mut app, [KeyCode::Char('d')]);
        assert_eq!(marked(&mut app, &answers), answers[..1]);
        press(&mut app, [KeyCode::Right]);
        assert_eq!(marked(&mut app, &answers), answers[1..2]);
        press(&mut app, [KeyCode::Right]);
        assert_eq!(marked(&mut app, &answers), answers[2..]);
        press(&mut app, [KeyCode::Esc, KeyCode::Enter]);
        let items = app.menu_items("alpha", false);
        let labels: Vec<&str> = items.iter().map(|it| it.1).collect();
        assert_eq!(marked(&mut app, &labels), labels[..1]);
        press(&mut app, [KeyCode::Down]);
        assert_eq!(marked(&mut app, &labels), labels[1..2]);
    }

    /// A question's answers show whole in a narrow terminal too, each on a row of its own where one
    /// row does not hold them, and so does what the question says.
    #[test]
    fn a_question_shows_all_its_answers_in_a_narrow_terminal() {
        let mut app = test_app(vec![vm_row("alpha")]);
        press(&mut app, [KeyCode::Delete, KeyCode::Down]);
        for (width, height, rows) in [(80, 24, 1), (45, 20, 3), (36, 24, 3)] {
            let mut terminal =
                ratatui::Terminal::new(ratatui::backend::TestBackend::new(width, height)).unwrap();
            terminal.draw(|f| app.draw(f)).unwrap();
            let buf = terminal.backend().buffer();
            let at = |s: &str| find(buf, buf.area, s).unwrap_or_else(|| panic!("{width}: no {s}"));
            let answers = [
                at("  Cancel "),
                at("› Delete it and its files "),
                at("  Delete it, keep its files "),
            ];
            let on: BTreeSet<u16> = answers.iter().map(|p| p.y).collect();
            assert_eq!(on.len(), rows, "{width}: {answers:?}");
            // The end of what it says.
            at("way.");
        }
    }

    /// The logs toggle saves the VM's settings as they are saved now, not as the list last read
    /// them (it reads them every 5 seconds): a reims-ctl set from a shell just before stays.
    #[test]
    fn toggling_logs_keeps_what_was_saved_since_the_list_was_read() {
        let env = crate::testenv::Env::new("tui-logs");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
        "#;
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let mut app = App::with(LINUX);
        app.reload().unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        vm.config.memory_mib = 8192;
        vm.save().unwrap();
        press(&mut app, [KeyCode::Char('l')]);
        let saved = Vm::load(&dir).unwrap().config;
        assert!(saved.logs.enabled);
        assert_eq!(saved.memory_mib, 8192);
    }

    /// A start's line says the VM's window is open only once it shows the VM's screen, and
    /// otherwise that it runs headless or without one, with reims-vgpu's reason where it gave
    /// one, or that its window has not shown yet, and which key shows its screen here.
    #[test]
    fn a_start_says_whether_its_window_opened() {
        assert_eq!(
            started_line("t", 42, &StartWindow::Open),
            "t: running (pid 42); its window is open"
        );
        assert_eq!(
            started_line("t", 42, &StartWindow::Headless),
            "t: running headless (pid 42), with no window; v shows its screen in this terminal"
        );
        assert_eq!(
            started_line("t", 42, &StartWindow::None(None)),
            "t: running (pid 42) without a window; v shows its screen in this terminal"
        );
        let why = "this GPU cannot show a window on this desktop: it presents to neither its \
                   Wayland compositor nor its X server";
        assert_eq!(
            started_line("t", 42, &StartWindow::None(Some(why.into()))),
            format!(
                "t: running (pid 42) without a window ({why}); v shows its screen in this terminal"
            )
        );
        assert_eq!(
            started_line("t", 42, &StartWindow::NotShown),
            "t: running (pid 42); its window has not shown yet; v shows its screen in this terminal"
        );
    }

    /// A running VM whose device's reset waits for the GPU work the guest committed before it,
    /// as reims-vgpu's line in its QEMU log since the start says (docs/api.md, "The reset's
    /// lines"), shows so in the VMs' list and its pane, while QEMU holds its guest, until a line
    /// says the reset waited that work out; a line of an earlier start, before the `----`, does
    /// not count.
    #[test]
    fn a_vm_whose_reset_waits_for_its_gpu_shows_it() {
        let env = crate::testenv::Env::new("tui-reset-waits");
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#;
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
        let mut reg = Registry::default();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let t = Vm::load(&dir).unwrap();
        let mut app = App::with(LINUX);
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(200, 30)).unwrap();
        let mut shows = |app: &mut App, text: &str| {
            terminal.draw(|f| app.draw(f)).unwrap();
            let buf = terminal.backend().buffer();
            find(buf, buf.area, text).is_some()
        };
        let waits = "for the GPU work committed before it, 3 command buffers, 2 s on";
        let started = "reims-ctl 0.1.0 started t at 2026-12-02 00:00:00 +0000\n\
                       qemu-system-x86_64 \\\n  -name t\n";
        let earlier = format!("reims-vgpu: reset waiting: {waits}\n");
        let waiting = format!("{started}{earlier}----\nreims-vgpu: reset waiting: {waits}\n");
        std::fs::write(t.qemu_log(), &waiting).unwrap();

        // Stopped, its last start's line is not read.
        app.reload().unwrap();
        assert!(app.rows[0].reset.is_none());
        assert!(!shows(&mut app, "reset: waits for GPU"));

        // Suspended, its row and its details say so, and the way back.
        assert!(!shows(&mut app, "suspended"));
        std::fs::create_dir(t.dir.join("suspended")).unwrap();
        assert!(shows(&mut app, "suspended since"));
        assert!(shows(&mut app, "reims-ctl start t brings it back"));
        std::fs::remove_dir(t.dir.join("suspended")).unwrap();
        assert!(!shows(&mut app, "suspended"));

        let mut qemu = crate::runtime::test_qemu(&t.pidfile());
        app.refresh_state();
        assert!(shows(&mut app, "reset: waits for GPU"));
        assert!(shows(&mut app, "Its device's reset waits for the GPU work"));
        app.reload().unwrap();
        assert!(shows(&mut app, "reset: waits for GPU"));
        // reims-ctl show says it too, after the VM's state.
        let shown = crate::cli::shown(&t, LINUX, None);
        assert_eq!(shown[0].0, "state");
        assert_eq!(
            shown[1],
            (
                "warning".to_owned(),
                format!("Its device's reset waits {waits}: the VM is frozen until that work ends")
            )
        );

        // Its reset waited the work out.
        let waited = format!(
            "{waiting}reims-vgpu: reset waited: 4.1 s for the GPU work committed before it\n"
        );
        std::fs::write(t.qemu_log(), &waited).unwrap();
        app.refresh_state();
        assert!(app.rows[0].reset.is_none());
        assert!(!shows(&mut app, "reset: waits for GPU"));
        assert!(!shows(&mut app, "Its device's reset waits"));
        assert_ne!(crate::cli::shown(&t, LINUX, None)[1].0, "warning");

        // A line of an earlier start, before the start's `----`, is not this run's.
        std::fs::write(t.qemu_log(), format!("{started}{earlier}----\n")).unwrap();
        app.refresh_state();
        assert!(app.rows[0].reset.is_none());

        // It stops while its reset waits: the line is gone with its QEMU.
        std::fs::write(t.qemu_log(), &waiting).unwrap();
        app.refresh_state();
        assert!(app.rows[0].reset.is_some());
        let _ = qemu.kill();
        let _ = qemu.wait();
        app.refresh_state();
        assert!(app.rows[0].reset.is_none());
    }

    /// A status line that states a VM's state says it again once each read of the VMs' states
    /// finds it another: a start's "running" line says the VM stopped once its QEMU ends by
    /// itself (the guest shut down, or its window was closed), with reims-vgpu's fatal error and
    /// where the log is where QEMU's log since the start holds one; a line that it is not
    /// running says it runs once it is started elsewhere. A line about another VM, an error, and
    /// a VM this interface's work runs for stay as they are.
    #[test]
    fn a_line_stating_a_vms_state_says_it_again_once_the_state_changes() {
        let env = crate::testenv::Env::new("tui-restate");
        let mut reg = Registry::default();
        let mut vms = Vec::new();
        for name in ["t", "u"] {
            let dir = env.root.join("vms").join(name);
            std::fs::create_dir_all(dir.join("logs")).unwrap();
            let config = format!(
                r#"
                name = "{name}"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "disk.qcow2"
                [q35]
                opencore = "opencore.qcow2"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#
            );
            std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
            reg.add(name, &dir).unwrap();
            vms.push(Vm::load(&dir).unwrap());
        }
        reg.save().unwrap();
        let (t, u) = (&vms[0], &vms[1]);
        let mut app = App::with(LINUX);
        let said = |app: &App| app.status.clone().unwrap();
        let select = |app: &mut App, name: &str| {
            let i = app.rows.iter().position(|r| r.name == name);
            app.table.select(i);
        };

        // t runs, as its start says, until its QEMU ends by itself.
        let mut qemu = crate::runtime::test_qemu(&t.pidfile());
        let pid = qemu.id() as i32;
        app.reload().unwrap();
        let running = format!("t: running (pid {pid}); its window is open");
        let start = Said::stating(running.clone(), "t", Some(pid));
        app.message(Msg::Done("t".into(), 1, Ok(start)));
        app.refresh_state();
        assert_eq!(said(&app), (running, Level::Ok));
        let _ = qemu.kill();
        let _ = qemu.wait();
        app.refresh_state();
        assert_eq!(said(&app), ("t: stopped".into(), Level::Info));

        // Started elsewhere, as by the CLI: the line says it runs, and, said again, it stopped.
        let mut qemu = crate::runtime::test_qemu(&t.pidfile());
        let pid = qemu.id() as i32;
        app.refresh_state();
        let now = (format!("t: running (pid {pid})"), Level::Info);
        assert_eq!(said(&app), now);
        let _ = qemu.kill();
        let _ = qemu.wait();
        app.reload().unwrap();
        assert_eq!(said(&app), ("t: stopped".into(), Level::Info));

        // While this interface's work runs for t, its end says what happened.
        app.activity.insert("t".into(), "starting".into());
        let mut qemu = crate::runtime::test_qemu(&t.pidfile());
        app.refresh_state();
        assert_eq!(said(&app).0, "t: stopped");
        app.activity.clear();

        // A line about u stays as t's state changes.
        select(&mut app, "u");
        press(&mut app, [KeyCode::Char('x')]);
        let u_line = ("u is not running".to_string(), Level::Info);
        assert_eq!(said(&app), u_line);
        let _ = qemu.kill();
        let _ = qemu.wait();
        app.refresh_state();
        assert_eq!(said(&app), u_line);

        // A line that u is not running says it runs once it does.
        let mut other = crate::runtime::test_qemu(&u.pidfile());
        app.refresh_state();
        let now = (format!("u: running (pid {})", other.id()), Level::Info);
        assert_eq!(said(&app), now);
        let _ = other.kill();
        let _ = other.wait();

        // A stop QEMU traced the cause of says why: here its window was closed.
        let mut qemu = crate::runtime::test_qemu(&t.pidfile());
        app.refresh_state();
        select(&mut app, "t");
        press(&mut app, [KeyCode::Char('d')]);
        assert_eq!(said(&app).0, "t is running: stop it first");
        let log = "reims-ctl 0.1.0 started t at 2026-11-24 00:00:00 +0000\n\
                   qemu-system-x86_64 \\\n  -name t \\\n  \
                   -trace qemu_system_shutdown_request\n----\n\
                   qemu_system_shutdown_request reason=5\n";
        std::fs::write(t.qemu_log(), log).unwrap();
        let _ = qemu.kill();
        let _ = qemu.wait();
        app.refresh_state();
        assert_eq!(
            said(&app),
            ("t: stopped: its window was closed".into(), Level::Info)
        );
        std::fs::write(t.qemu_log(), "").unwrap();

        // reims-vgpu's fatal error in QEMU's log since the start is named, with where the log
        // is: an error, which stays as the VM's state changes.
        let mut qemu = crate::runtime::test_qemu(&t.pidfile());
        app.refresh_state();
        select(&mut app, "t");
        press(&mut app, [KeyCode::Char('d')]);
        assert_eq!(said(&app).0, "t is running: stop it first");
        let log = "reims-ctl 0.1.0 started t at 2026-11-24 00:00:00 +0000\n\
                   qemu-system-x86_64 \\\n  -name t\n----\n\
                   reims-vgpu: fatal: display.pipeline.no_library\n";
        std::fs::write(t.qemu_log(), log).unwrap();
        let _ = qemu.kill();
        let _ = qemu.wait();
        app.refresh_state();
        let fatal = format!(
            "t: stopped. Start it again; if it happens again, reims-ctl report t zips what a bug \
             report needs. reims-vgpu: fatal: display.pipeline.no_library (its QEMU log: {})",
            paths::tilde(&t.qemu_log())
        );
        assert_eq!(said(&app), (fatal.clone(), Level::Error));
        let mut qemu = crate::runtime::test_qemu(&t.pidfile());
        app.refresh_state();
        let _ = qemu.kill();
        let _ = qemu.wait();
        assert_eq!(said(&app), (fatal, Level::Error));

        // One that QEMU ended without a shutdown, killed or crashed, is an error too.
        app.refresh_state();
        let mut qemu = crate::runtime::test_qemu(&t.pidfile());
        app.refresh_state();
        press(&mut app, [KeyCode::Char('d')]);
        assert_eq!(said(&app).0, "t is running: stop it first");
        let log = "reims-ctl 0.1.0 started t at 2026-11-24 00:00:00 +0000\n\
                   qemu-system-x86_64 \\\n  -name t \\\n  \
                   -trace qemu_system_shutdown_request\n----\n";
        std::fs::write(t.qemu_log(), log).unwrap();
        let _ = qemu.kill();
        let _ = qemu.wait();
        app.refresh_state();
        let (line, level) = said(&app);
        assert_eq!(level, Level::Error);
        assert!(line.starts_with("t: stopped. Start it again; "), "{line}");
        assert!(
            line.contains("needs. QEMU ended without shutting it down"),
            "{line}"
        );
    }

    /// A clipboard program that does not end, as one waiting for a desktop that stands still, holds
    /// the interface for its limit alone, however much it was given, and the next takes the text.
    #[test]
    fn a_clipboard_program_that_never_ends_holds_the_interface_for_a_moment() {
        let env = crate::testenv::Env::new("tui-clipboard");
        let took = env.root.join("took");
        let stuck = crate::testenv::program(&env.root.join("stuck"), "#!/bin/sh\nexec sleep 60\n");
        let script = format!("#!/bin/sh\ncat > {}\n", crate::testenv::sh(&took));
        let takes = crate::testenv::program(&env.root.join("takes"), &script);
        let [stuck, takes] = [&stuck, &takes].map(|p| p.to_str().unwrap());
        let text = "a command ".repeat(100_000);
        let began = Instant::now();
        let copied = copy_by(
            &[(stuck, &[]), (takes, &[])],
            &text,
            Duration::from_secs(10),
        );
        assert_eq!(copied, Some(takes));
        assert!(began.elapsed() < Duration::from_secs(30));
        let input = clipboard_input(cfg!(windows), &text);
        assert!(std::fs::read(&took).unwrap() == input);
    }

    /// What the copy key gives Windows' clip.exe is UTF-16, which it takes whatever the console's
    /// code page, and what it gives the other hosts' programs UTF-8.
    #[test]
    fn a_copied_command_reaches_clip_exe_as_utf_16() {
        assert_eq!(clipboard_input(true, "aé"), [b'a', 0, 0xe9, 0]);
        assert_eq!(clipboard_input(false, "aé"), "aé".as_bytes());
        let clip = CLIPBOARD_TOOLS.iter().any(|t| t.0 == "clip");
        assert_eq!(clip, cfg!(windows));
    }
}
